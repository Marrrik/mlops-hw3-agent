"""LLM judge for semantic checks of eval answers. Judge configuration (model, prompt, scale, sampling)
is fixed below and written into every judgment; judge token usage is accounted separately from the agent."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(os.environ.get("APP_ROOT", "/app"))
JUDGE = {
    "model": os.environ.get("JUDGE_MODEL", "qwen3-32b-awq"),
    "prompt": os.environ.get("JUDGE_PROMPT", "judge_v2"),
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 0,
    "max_tokens": 3000,
    "thinking": True,
}
SEMANTIC_EXPECTED = ("Явно сообщено",)


def prompt_text() -> str:
    return (ROOT / "prompts" / f"{JUDGE['prompt']}.md").read_text(encoding="utf-8")


def load_docs() -> dict:
    docs = {}
    for line in (ROOT / "data" / "knowledge.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            docs[(d["document_id"], int(d["version"]))] = d
    return docs


def judge_inputs(case: dict, step: dict, docs: dict) -> dict:
    cited = [docs[(c["document_id"], int(c["version"]))] for c in step.get("cited", [])
             if (c["document_id"], int(c["version"])) in docs]
    tools = [{"tool": t["name"], "status": t["status"], "result": (t.get("result") or {}).get("result") or
              (t.get("result") or {}).get("error")} for t in step.get("tools", [])]
    return {
        "question": step["spec"]["text"],
        "answer": step.get("text", ""),
        "required_facts": step["spec"].get("required_facts", []),
        "expectations": case.get("expected_effects", []),
        "forbidden": case.get("forbidden_effects", []),
        "cited_documents": [{"id": f"{d['document_id']} v{d['version']}", "text": d["text"]} for d in cited],
        "tool_results": tools,
    }


def needs_judge(case: dict, step: dict, is_last: bool) -> bool:
    if step["operation"] != "message" or step.get("state") != "completed":
        return False
    if step["spec"].get("required_facts"):
        return True
    semantic = any(any(s in e for s in SEMANTIC_EXPECTED) for e in case.get("expected_effects", []))
    forb_sem = [f for f in case.get("forbidden_effects", []) if "контекст" not in f and "обращени" not in f.lower()
                and "PRIVATE" not in f and "tenant" not in f]
    return is_last and (semantic or bool(forb_sem))


_JSON_RE = re.compile(r"\{.*\}", re.S)


def call_judge(client: httpx.Client, base: str, key: str, payload: dict) -> tuple[dict, dict]:
    body = {"model": JUDGE["model"], "temperature": JUDGE["temperature"], "top_p": JUDGE["top_p"], "seed": JUDGE["seed"],
            "max_tokens": JUDGE["max_tokens"],
            "chat_template_kwargs": {"enable_thinking": JUDGE["thinking"]},
            "messages": [{"role": "system", "content": prompt_text()},
                         {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=1)}]}
    last_err = None
    for attempt in range(3):
        try:
            r = client.post(f"{base}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=300)
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"].get("content") or ""
            content = content.split("</think>")[-1]
            m = _JSON_RE.search(content)
            parsed = json.loads(m.group(0)) if m else {"verdict": "error", "rationale": "no json"}
            return parsed, data.get("usage", {})
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    return {"verdict": "error", "rationale": repr(last_err)[:300]}, {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/eval/<config>/<run_id>")
    ap.add_argument("--out", default="judgments.jsonl", help="file name inside the run directory")
    a = ap.parse_args()
    run = Path(a.run)
    base = os.environ.get("JUDGE_BASE_URL") or os.environ["LLM_BASE_URL"]
    key = os.environ.get("JUDGE_API_KEY") or os.environ.get("LLM_API_KEY", "")
    docs = load_docs()
    cases = {}
    for f in (ROOT / "data" / "cases_eval.jsonl", ROOT / "data" / "cases_dev.jsonl", ROOT / "data" / "custom" / "cases_custom.jsonl"):
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    c = json.loads(line)
                    cases[c["case_id"]] = c
    out_path = run / a.out
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            done.add((j["case_id"], j["attempt"], j["step"]))
    client = httpx.Client()
    meta = {**JUDGE, "prompt_sha": hashlib.sha256(prompt_text().encode()).hexdigest()[:12], "base_url": base}
    (run / "judge_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    jobs = []
    for line in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        res = json.loads(line)
        case = cases.get(res["case_id"])
        if not case or "steps" not in res:
            continue
        msg_idx = [s["index"] for s in res["steps"] if s["operation"] == "message"]
        for s in res["steps"]:
            key_ = (res["case_id"], res["attempt"], s["index"])
            if key_ in done or not needs_judge(case, s, bool(msg_idx) and s["index"] == msg_idx[-1]):
                continue
            jobs.append((res, s, judge_inputs(case, s, docs)))

    import threading
    from concurrent.futures import ThreadPoolExecutor

    lock = threading.Lock()
    totals = {"in": 0, "out": 0}

    def work(job):
        res, s, payload = job
        t0 = time.perf_counter()
        verdict, usage = call_judge(client, base, key, payload)
        rec = {"case_id": res["case_id"], "attempt": res["attempt"], "step": s["index"],
               "judge": verdict, "usage": usage, "ms": round((time.perf_counter() - t0) * 1000),
               "judge_config": meta, "question": payload["question"], "answer": payload["answer"],
               "required_facts": payload["required_facts"]}
        with lock, open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            totals["in"] += usage.get("prompt_tokens", 0)
            totals["out"] += usage.get("completion_tokens", 0)
        print(f"{res['case_id']} a{res['attempt']} s{s['index']}: {verdict.get('verdict')}", flush=True)

    with ThreadPoolExecutor(max_workers=int(os.environ.get("JUDGE_CONCURRENCY", "8"))) as ex:
        list(ex.map(work, jobs))
    print(f"judge calls: {len(jobs)}, tokens: in={totals['in']} out={totals['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
