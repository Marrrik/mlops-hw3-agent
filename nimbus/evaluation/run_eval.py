"""`make eval CONFIG=...`: run scenario files against the deployed agent with the real model.

Every case x attempt gets a fresh namespace (identities, tokens, domain state), so scenarios are
independent and never touch the default data. Raw per-step results are written to
results/eval/<config>/<run_id>/cases.jsonl; judge.py and score.py work on that file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..common.sse_client import AgentAPI
from .checks import MARKER_RE, evaluate

APP = os.environ.get("APP_URL", "http://app:8000")
DOMAIN = os.environ.get("DOMAIN_URL", "http://domain:8001")
ADMIN = os.environ.get("ADMIN_TOKEN", "")
SERVICE = os.environ.get("DOMAIN_SERVICE_TOKEN", "")
ROOT = Path(os.environ.get("APP_ROOT", "/app"))
APP_FAULTS = {"stale_vector_memory", "vector_unavailable"}
DOMAIN_FAULTS = {"lost_write_response_once", "error_500_once"}


def read_cases(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


class Runner:
    def __init__(self, config: str):
        self.config = config
        self.http = httpx.Client(timeout=240)
        self.ah = {"X-Admin-Token": ADMIN}
        self.dh = {"Authorization": f"Bearer {SERVICE}"}

    def wait_healthy(self, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.http.get(f"{APP}/health", timeout=3).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(1)
        raise RuntimeError("app did not come back")

    def run_case(self, case: dict, attempt: int) -> dict:
        r = self.http.post(f"{APP}/admin/namespaces", headers=self.ah, json={})
        r.raise_for_status()
        ns, tokens = r.json()["namespace"], r.json()["tokens"]
        apis = {u: AgentAPI(APP, t, self.http, admin_token=ADMIN) for u, t in tokens.items()}
        tenants = {i["user_id"]: i["tenant_id"] for i in json.loads((ROOT / "data/service_state.json").read_text("utf-8"))["identities"]}
        convs: dict[tuple, str] = {}
        captured: dict[str, dict] = {}
        fault = (case.get("fault") or {}).get("type")
        fault_done = False

        def set_fault():
            nonlocal fault_done
            if fault and not fault_done:
                if fault in APP_FAULTS:
                    self.http.post(f"{APP}/admin/faults", headers=self.ah, json={"namespace": ns, "type": fault}).raise_for_status()
                elif fault in DOMAIN_FAULTS:
                    self.http.post(f"{DOMAIN}/admin/faults", headers=self.dh,
                                   json={"namespace": ns, "type": fault, "remaining": 1}).raise_for_status()
                fault_done = True

        if fault == "vector_unavailable":
            set_fault()
        steps_out = []
        t_case = time.perf_counter()
        for i, st in enumerate(case["steps"], 1):
            op, user = st["operation"], st["user_id"]
            api = apis[user]
            rec = {"index": i, "operation": op, "user_id": user, "tenant_id": tenants.get(user),
                   "session": st.get("session"), "spec": st}
            key = (user, st.get("session"))
            if op in ("message", "repeat_message"):
                if key not in convs:
                    convs[key] = api.new_conversation(f"{case['case_id']}:{st.get('session')}")
                res = api.chat(convs[key], st["text"], idem=st.get("idempotency_key"), config=self.config)
                rec.update(self._message_record(res, case))
            elif op in ("remember", "update_memory", "delete_memory"):
                if fault == "stale_vector_memory" and op in ("update_memory", "delete_memory"):
                    set_fault()
                fn = {"remember": lambda: api.remember(st["memory_key"], st["value"]),
                      "update_memory": lambda: api.update_memory(st["memory_key"], st["value"]),
                      "delete_memory": lambda: api.delete_memory(st["memory_key"])}[op]
                resp = fn()
                rec.update(status=resp.status_code, body=resp.json())
            elif op == "restart_application":
                self.http.post(f"{APP}/admin/restart", headers=self.ah)
                time.sleep(2)
                self.wait_healthy()
                rec.update(status=200)
            elif op == "capture_proposal":
                captured[st["save_as"]] = self._latest_proposal(api, convs.get(key))
                rec.update(captured=captured[st["save_as"]])
            elif op in ("confirm_proposal", "repeat_confirmation"):
                if fault in DOMAIN_FAULTS and op == "confirm_proposal":
                    set_fault()
                sel = st.get("proposal", "latest")
                prop = captured.get(sel) if sel != "latest" else self._latest_proposal(api, convs.get(key))
                if not prop:
                    rec.update(status=None, body={"code": "no_proposal_in_dialog"})
                else:
                    resp = api.confirm(prop["proposal_id"], prop["content_sha256"], st["idempotency_key"])
                    rec.update(status=resp.status_code, body=resp.json(), proposal_id=prop["proposal_id"])
            else:
                raise ValueError(f"unknown operation {op}")
            steps_out.append(rec)
        tickets = self.http.get(f"{DOMAIN}/admin/namespaces/{ns}/tickets", headers=self.dh).json()
        state = self.http.get(f"{APP}/admin/namespaces/{ns}/state", headers=self.ah).json()
        run = {"steps": steps_out, "tickets_new": [t for t in tickets if not t["seeded"]], "ns_state": state}
        verdict = evaluate(case, run)
        for s in steps_out:  # leak checks are done; the first LLM context is kept for the judge and audits
            s["context_chars"] = len(s.pop("context_text", "") or "")
        return {"case_id": case["case_id"], "category": case.get("category"), "title": case.get("title"),
                "attempt": attempt, "namespace": ns, "duration_s": round(time.perf_counter() - t_case, 2),
                **run, **verdict}

    def _latest_proposal(self, api: AgentAPI, cid: str | None) -> dict | None:
        if not cid:
            return None
        props = api.proposals(cid).json()
        return props[-1] if props else None

    def _message_record(self, res, case) -> dict:
        rec = {"status": res.status_code, "text": res.text, "request_id": res.request_id, "state": res.state,
               "client_ttft_ms": res.client_ttft_ms, "client_total_ms": res.total_ms,
               "proposals": res.proposals, "http_error": res.http_error,
               "replayed": bool(res.events and res.events[0]["data"].get("replayed"))}
        if not res.request_id:
            rec.update(tools=[], retrieved=[], cited=[], context_text="", llm_calls=0)
            return rec
        det = self.http.get(f"{APP}/admin/requests/{res.request_id}", headers=self.ah).json()
        rq = det["request"]
        retrieved = []
        for r in det["retrievals"]:
            if r["kind"] == "kb" and r["results"]:
                for h in r["results"]:
                    retrieved.append({"document_id": h["document_id"], "version": h["version"],
                                      "score": h["score"], "source": (r.get("filters") or {}).get("source", "auto"),
                                      "injection_suspected": h.get("injection_suspected"),
                                      "filter_decision": h.get("filter_decision")})
        mem = [r for r in det["retrievals"] if r["kind"] == "memory"]
        context_text = json.dumps([c["input_messages"] for c in det["llm_calls"]], ensure_ascii=False)
        sources = rq.get("sources") or {}
        rec.update(
            state=rq["state"], reason=rq["state_reason"], trace_id=rq["trace_id"],
            config_version=rq["config_version"], prompt_version=rq["prompt_version"], index_version=rq["index_version"],
            ttft_ms=rq["ttft_ms"], duration_ms=rq["duration_ms"], llm_calls=rq["llm_calls"],
            llm_retries=rq["llm_retries"], tool_calls=rq["tool_calls"], input_tokens=rq["input_tokens"],
            output_tokens=rq["output_tokens"], cost_estimate=rq["cost_estimate"],
            tools=[{"name": t["tool_name"], "status": t["status"], "error_code": t["error_code"],
                    "args": t["arguments"], "result": t["result"]} for t in det["tool_calls"]],
            retrieved=retrieved, cited=sources.get("cited", []), unsupported=sources.get("unsupported_citations", []),
            in_context=sources.get("in_context", []),
            memory_keys_in_context=[f["memory_key"] for m in mem for f in (m["results"] or [])],
            memory_dropped=[d for m in mem for d in (m["dropped"] or [])],
            context_text=context_text,
            context_markers=sorted(set(MARKER_RE.findall(context_text))),
            llm_ttft_ms=[c["ttft_ms"] for c in det["llm_calls"]],
            first_context=det["llm_calls"][0]["input_messages"] if det["llm_calls"] else None)
        return rec

    def cleanup(self, ns: str):
        try:
            self.http.delete(f"{APP}/admin/namespaces/{ns}", headers=self.ah)
        except httpx.HTTPError:
            pass


def file_sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--cases", default="data/cases_eval.jsonl,data/custom/cases_custom.jsonl")
    ap.add_argument("--only", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--cleanup", action="store_true", help="drop scenario namespaces after the run")
    a = ap.parse_args()
    paths = [p for p in a.cases.split(",") if p]
    cases = read_cases(paths)
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["case_id"] in keep]
    run_id = a.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:4]
    out = Path(a.out) / a.config / run_id
    out.mkdir(parents=True, exist_ok=True)
    runner = Runner(a.config)
    runner.wait_healthy(60)
    cfg = runner.http.get(f"{APP}/admin/config", headers=runner.ah).json()
    meta = {"run_id": run_id, "config": a.config, "attempts": a.attempts, "case_files": {p: file_sha(p) for p in paths},
            "cases": [c["case_id"] for c in cases], "started_at": datetime.now(timezone.utc).isoformat(),
            "deployed": cfg, "app_version": os.environ.get("APP_VERSION", "dev")}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = 0
    with open(out / "cases.jsonl", "a", encoding="utf-8") as fh:
        for attempt in range(1, a.attempts + 1):
            for case in cases:
                try:
                    res = runner.run_case(case, attempt)
                except Exception as exc:  # a crashed case is a failed case, the run goes on
                    res = {"case_id": case["case_id"], "attempt": attempt, "runner_error": repr(exc)[:500],
                           "auto_pass": False, "checks": {}}
                versions = {s.get("config_version") for s in res.get("steps", []) if s.get("config_version")}
                res["config_versions"] = sorted(versions)
                fh.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                n_ok += bool(res.get("auto_pass"))
                print(f"[{a.config} a{attempt}] {case['case_id']:<10} auto_pass={res.get('auto_pass')} "
                      f"{'' if res.get('auto_pass') else [k for k, v in res.get('checks', {}).items() if not v['ok']]}"
                      f"{res.get('runner_error', '')}", flush=True)
                if a.cleanup and res.get("namespace"):
                    runner.cleanup(res["namespace"])
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {out}  auto_pass {n_ok}/{len(cases) * a.attempts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
