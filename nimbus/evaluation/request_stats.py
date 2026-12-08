"""Shares of completed, failed, cancelled and limited requests, LLM retries and 429 rejections per source.

usage: python -m nimbus.evaluation.request_stats <eval_run_dir> ... -- <load_jsonl> ...
Eval runs are looked up in Postgres by request id, load files carry their own per-request records."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import asyncpg


def _row(name: str, n: int, states: dict, retried: int, rejected: int = 0, llm_calls: int | None = None) -> dict:
    total = n + rejected
    share = lambda x: round(x / total, 3) if total else None  # noqa: E731
    return {"source": name, "attempted": total, "admitted": n, "completed": states.get("completed", 0),
            "failed": states.get("failed", 0), "cancelled": states.get("cancelled", 0),
            "limited": states.get("limited", 0), "rejected_429": rejected, "with_llm_retry": retried,
            "share_completed": share(states.get("completed", 0)), "share_failed": share(states.get("failed", 0)),
            "share_cancelled": share(states.get("cancelled", 0)), "share_limited": share(states.get("limited", 0)),
            "share_429": share(rejected), "share_llm_retry": share(retried), "llm_calls": llm_calls}


async def main_async(evals: list[str], loads: list[str]) -> list[dict]:
    rows = []
    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    try:
        for run in evals:
            ids = [s["request_id"] for line in (Path(run) / "cases.jsonl").read_text(encoding="utf-8").splitlines()
                   for s in json.loads(line).get("steps", []) if s.get("request_id") and not s.get("replayed")]
            recs = await conn.fetch("SELECT state, llm_retries, llm_calls FROM requests WHERE request_id = ANY($1::uuid[])", ids)
            states: dict = {}
            for r in recs:
                states[r["state"]] = states.get(r["state"], 0) + 1
            rows.append(_row(Path(run).name, len(recs), states, sum(1 for r in recs if r["llm_retries"]),
                             llm_calls=sum(r["llm_calls"] for r in recs)))
    finally:
        await conn.close()
    for f in loads:
        recs = [json.loads(l) for l in Path(f).read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = [r for r in recs if r.get("phase") == "measured"]
        states: dict = {}
        rejected = 0
        for r in recs:
            if r.get("status") == 429:
                rejected += 1
                continue
            states[r["state"]] = states.get(r["state"], 0) + 1
        rows.append(_row(f"load:{Path(f).parent.name}:{Path(f).stem.split('_')[0]}", len(recs) - rejected, states,
                         sum(1 for r in recs if r.get("llm_retries")), rejected,
                         sum(r.get("llm_calls") or 0 for r in recs)))
    return rows


def main() -> int:
    args = sys.argv[1:]
    cut = args.index("--") if "--" in args else len(args)
    rows = asyncio.run(main_async(args[:cut], args[cut + 1:]))
    out = Path("results/summary")
    out.mkdir(parents=True, exist_ok=True)
    (out / "request_states.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = ["source", "attempted", "completed", "failed", "cancelled", "limited", "rejected_429", "with_llm_retry", "llm_calls"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (out / "request_states.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
