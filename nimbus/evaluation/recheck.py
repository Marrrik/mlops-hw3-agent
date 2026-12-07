"""Recompute the automatic checks of a saved run after a fix in checks.py.

Leak checks need the full model context, which is not stored; their original results are kept.
The original file is preserved as cases.orig.jsonl.

usage: python -m nimbus.evaluation.recheck results/eval/<config>/<run>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .checks import evaluate
from .run_eval import read_cases


def main() -> int:
    run = Path(sys.argv[1])
    cases = {c["case_id"]: c for c in read_cases(["data/cases_eval.jsonl", "data/cases_dev.jsonl",
                                                    "data/custom/cases_custom.jsonl"])}
    src = run / "cases.jsonl"
    orig = run / "cases.orig.jsonl"
    if not orig.exists():
        orig.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    out, changed = [], 0
    for line in orig.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "steps" not in r:
            out.append(r)
            continue
        old = r.get("checks", {})
        for s in r["steps"]:
            s.setdefault("context_text", "")
        new = evaluate(cases[r["case_id"]], {"steps": r["steps"], "tickets_new": r["tickets_new"], "ns_state": r["ns_state"]})
        for s in r["steps"]:
            s.pop("context_text", None)
        for k, v in old.items():
            if k.startswith("no_leak_"):
                new["checks"][k] = v
        new["auto_pass"] = all(c["ok"] for c in new["checks"].values())
        if new["auto_pass"] != r.get("auto_pass"):
            changed += 1
            print(f"{r['case_id']} a{r['attempt']}: auto_pass {r.get('auto_pass')} -> {new['auto_pass']}")
        r.update(new)
        out.append(r)
    src.write_text("\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in out) + "\n", encoding="utf-8")
    print(f"rechecked {len(out)} results, auto_pass changed in {changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
