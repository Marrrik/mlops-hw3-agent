"""Compact dump of judge verdicts for manual review (question, answer, facts with evidence/conflict).

usage: python -m nimbus.evaluation.judge_review <run> [<run> ...]"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    for run in sys.argv[1:]:
        p = Path(run) / "judgments.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows.sort(key=lambda r: (r["case_id"], r["attempt"], r["step"]))
        print(f"######## {run}: {len(rows)} judgments")
        for r in rows:
            j = r["judge"]
            print(f"\n[{r['case_id']} a{r['attempt']} s{r['step']}] verdict={j.get('verdict')} support={j.get('support')} "
                  f"no_answer_ok={j.get('no_answer_ok')} forbidden={j.get('forbidden_violated')}")
            print(f"  Q: {r['question']}")
            print(f"  A: {r['answer'][:600]}")
            for f in j.get("facts", []) or []:
                print(f"  - [{f.get('score')}] {f.get('fact')} | ev: {str(f.get('evidence'))[:160]} | conflict: {str(f.get('conflict'))[:160]}")
            print(f"  why: {str(j.get('rationale'))[:300]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
