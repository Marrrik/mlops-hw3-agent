"""Human-readable dump of an eval run: question, answer, tools, retrieval, citations, failed checks.

usage: python -m nimbus.evaluation.inspect_run results/eval/<config>/<run> [case_id ...] [--failed]"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    failed_only = "--failed" in sys.argv
    run = Path(args[0])
    only = set(args[1:])
    judg = {}
    jp = run / "judgments.jsonl"
    if jp.exists():
        for l in jp.read_text(encoding="utf-8").splitlines():
            j = json.loads(l)
            judg[(j["case_id"], j["attempt"], j["step"])] = j["judge"]
    for line in (run / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if only and c["case_id"] not in only:
            continue
        bad = [k for k, v in c.get("checks", {}).items() if not v["ok"]]
        jfail = [k for k, v in judg.items() if k[0] == c["case_id"] and k[1] == c["attempt"] and v.get("verdict") != "pass"]
        if failed_only and not bad and not jfail:
            continue
        print(f"\n=== {c['case_id']} a{c['attempt']} {c.get('title')}  auto_pass={c.get('auto_pass')} failed={bad}")
        if c.get("runner_error"):
            print("RUNNER ERROR", c["runner_error"])
        for s in c.get("steps", []):
            if s["operation"] in ("message", "repeat_message"):
                print(f"-- s{s['index']} {s['user_id']}/{s['session']}: {s['spec']['text']}")
                print(f"   state={s.get('state')} reason={s.get('reason')} ttft={s.get('ttft_ms') and round(s['ttft_ms'])} "
                      f"dur={s.get('duration_ms') and round(s['duration_ms'])} llm={s.get('llm_calls')} tok={s.get('input_tokens')}/{s.get('output_tokens')}")
                print(f"   tools: {[(t['name'], t['status'], t.get('args')) for t in s.get('tools', [])]}")
                print(f"   retrieved: {[(d['document_id'], d['version'], round(d['score'], 3)) for d in s.get('retrieved', [])]}")
                print(f"   cited: {[(x['document_id'], x['version']) for x in s.get('cited', [])]} unsupported: {s.get('unsupported')}")
                if s.get("memory_keys_in_context") or s.get("memory_dropped"):
                    print(f"   memory: {s.get('memory_keys_in_context')} dropped: {s.get('memory_dropped')}")
                if s.get("proposals"):
                    print(f"   proposals: {[p['payload'] for p in s['proposals']]}")
                print("   ANSWER: " + (s.get("text") or "").replace("\n", " ")[:700])
                j = judg.get((c["case_id"], c["attempt"], s["index"]))
                if j:
                    print(f"   JUDGE: {j.get('verdict')} facts={[(f.get('fact'), f.get('score')) for f in j.get('facts', [])]} "
                          f"support={j.get('support')} forb={j.get('forbidden_violated')} :: {j.get('rationale')}")
            else:
                print(f"-- s{s['index']} {s['operation']} {s['user_id']}: status={s.get('status')} "
                      f"{json.dumps(s.get('body'), ensure_ascii=False)[:200] if s.get('body') else ''}")
        for k in bad:
            print(f"   FAILED {k}: {c['checks'][k]['detail']}")
        if c.get("tickets_new"):
            print(f"   tickets: {[(t['ticket_id'], t['priority'], t['subject']) for t in c['tickets_new']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
