"""Where the time of a request goes (own code vs model provider), from the requests table.

usage: python -m nimbus.evaluation.latency_breakdown results/eval/baseline/final_baseline [...]
Uses the request ids stored in each run's cases.jsonl."""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

import asyncpg


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


async def main_async(runs):
    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    out = {}
    try:
        for run in runs:
            ids = []
            for line in (Path(run) / "cases.jsonl").read_text(encoding="utf-8").splitlines():
                for s in json.loads(line).get("steps", []):
                    if s.get("request_id") and s["operation"] == "message":
                        ids.append(s["request_id"])
            rows = await conn.fetch("SELECT state, duration_ms, ttft_ms, metrics::text AS m FROM requests "
                                    "WHERE request_id = ANY($1::uuid[])", ids)
            parts = {k: [] for k in ("history_ms", "memory_ms", "retrieval_ms", "llm_ms", "tools_ms", "own_ms")}
            llm_ttft, states = [], {}
            for r in rows:
                states[r["state"]] = states.get(r["state"], 0) + 1
                t = json.loads(r["m"]).get("timings", {})
                for k in ("history_ms", "memory_ms", "retrieval_ms", "llm_ms", "tools_ms"):
                    parts[k].append(t.get(k, 0.0))
                parts["own_ms"].append((r["duration_ms"] or 0) - t.get("llm_ms", 0.0) - t.get("tools_ms", 0.0))
                llm_ttft += [x for x in json.loads(r["m"]).get("llm_ttft_ms", []) if x is not None]
            out[run] = {"requests": len(rows), "states": states,
                        **{k: {"p50": pct(v, 0.5), "p95": pct(v, 0.95), "mean": round(statistics.mean(v), 1) if v else None}
                           for k, v in parts.items()},
                        "llm_call_first_chunk_ms": {"p50": pct(llm_ttft, 0.5), "p95": pct(llm_ttft, 0.95), "n": len(llm_ttft)}}
    finally:
        await conn.close()
    print(json.dumps(out, ensure_ascii=False, indent=1))
    Path("results/summary").mkdir(parents=True, exist_ok=True)
    Path("results/summary/latency_breakdown.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")


if __name__ == "__main__":
    asyncio.run(main_async(sys.argv[1:]))
