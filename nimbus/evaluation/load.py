"""`make load CONFIG=... CONCURRENCY=N`: fixed request mix, separate warm-up, N concurrent clients,
30 measured requests that either complete or end with an explicit error. Client-side timings."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..common.sse_client import asend_message

APP = os.environ.get("APP_URL", "http://app:8000")
ADMIN = os.environ.get("ADMIN_TOKEN", "")

# Fixed mix: 3 knowledge-base questions, 3 tool questions (one of them needs two tools).
MIX = [
    ("rag_upload", "alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("tool_plan", "alice", "Какой у моей организации сейчас тариф?"),
    ("tool_status", "boris", "Сейчас вход в нашей организации вообще работает?"),
    ("rag_trash", "alice", "Сколько дней хранится корзина на Team?"),
    ("rag_versions", "alice", "На Team история файла — 30 дней или 30 версий?"),
    ("tool_ticket", "olga", "Покажи статус T101."),
]


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (k - lo), 1)


async def one(client, tokens, idx, item, config, phase):
    qid, user, text = item
    tok = tokens[user]
    h = {"Authorization": f"Bearer {tok}"}
    r = await client.post(f"{APP}/v1/conversations", json={"title": f"load-{phase}-{idx}"}, headers=h)
    cid = r.json()["conversation_id"]
    t_start = time.time()
    try:
        res = await asend_message(client, APP, tok, cid, text,
                                  headers={"X-Agent-Config": config, "X-Admin-Token": ADMIN}, timeout=300)
    except Exception as exc:  # transport failure is an explicit error, not a silent drop
        return {"idx": idx, "phase": phase, "query": qid, "user": user, "status": None, "state": "client_error",
                "error": repr(exc)[:200], "t_start": t_start, "t_end": time.time()}
    d = res.done or res.error or {}
    return {"idx": idx, "phase": phase, "query": qid, "user": user, "status": res.status_code, "state": res.state,
            "reason": d.get("reason"), "http_error": (res.http_error or {}).get("code"),
            "client_ttft_ms": res.client_ttft_ms, "client_total_ms": res.total_ms, "server_ttft_ms": d.get("ttft_ms"),
            "server_duration_ms": d.get("duration_ms"), "llm_calls": d.get("llm_calls"),
            "llm_retries": d.get("llm_retries"), "tool_calls": d.get("tool_calls"),
            "input_tokens": d.get("input_tokens"), "output_tokens": d.get("output_tokens"),
            "cost_estimate": d.get("cost_estimate"), "answer_chars": len(res.text), "request_id": res.request_id,
            "t_start": t_start, "t_end": time.time()}


async def run_phase(client, tokens, n, conc, config, phase, offset=0):
    sem = asyncio.Semaphore(conc)
    results = []

    async def worker(i):
        async with sem:
            results.append(await one(client, tokens, i, MIX[(i + offset) % len(MIX)], config, phase))

    t0 = time.time()
    await asyncio.gather(*(worker(i) for i in range(n)))
    return results, time.time() - t0


async def main_async(a) -> int:
    async with httpx.AsyncClient(timeout=300, limits=httpx.Limits(max_connections=64)) as client:
        r = await client.post(f"{APP}/admin/namespaces", headers={"X-Admin-Token": ADMIN}, json={})
        r.raise_for_status()
        ns, tokens = r.json()["namespace"], r.json()["tokens"]
        cfg = (await client.get(f"{APP}/admin/config", headers={"X-Admin-Token": ADMIN})).json()
        warm, warm_s = await run_phase(client, tokens, a.warmup or max(2, a.concurrency), a.concurrency, a.config, "warmup")
        meas, wall = await run_phase(client, tokens, a.requests, a.concurrency, a.config, "measured", offset=1)
    ok = [x for x in meas if x["state"] == "completed"]
    summary = {
        "config": a.config, "concurrency": a.concurrency, "namespace": ns, "deployed": cfg,
        "started_at": datetime.now(timezone.utc).isoformat(), "requests": len(meas), "successes": len(ok),
        "errors": {k: sum(1 for x in meas if x["state"] == k) for k in {x["state"] for x in meas} if k != "completed"},
        "http_codes": {str(k): sum(1 for x in meas if x["status"] == k) for k in {x["status"] for x in meas}},
        "success_rate": round(len(ok) / len(meas), 3) if meas else None,
        "client_ttft_ms_p50": pct([x["client_ttft_ms"] for x in ok], 0.5),
        "client_ttft_ms_p95": pct([x["client_ttft_ms"] for x in ok], 0.95),
        "client_total_ms_p50": pct([x["client_total_ms"] for x in meas], 0.5),
        "client_total_ms_p95": pct([x["client_total_ms"] for x in meas], 0.95),
        "server_ttft_ms_p50": pct([x["server_ttft_ms"] for x in ok], 0.5),
        "server_ttft_ms_p95": pct([x["server_ttft_ms"] for x in ok], 0.95),
        "throughput_rps": round(len(ok) / wall, 3) if wall else None,
        "wall_s": round(wall, 1), "warmup_requests": len(warm), "warmup_wall_s": round(warm_s, 1),
        "mean_output_tokens": round(statistics.mean([x["output_tokens"] or 0 for x in ok]), 1) if ok else None,
        "mean_input_tokens": round(statistics.mean([x["input_tokens"] or 0 for x in ok]), 1) if ok else None,
        "total_cost_usd": round(sum(x["cost_estimate"] or 0 for x in meas), 6),
        "p95_note": f"p95 from n={len(meas)} is the 2nd-3rd largest value; treat as indicative only",
    }
    out = Path("results/load") / a.config
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with open(out / f"c{a.concurrency}_{stamp}.jsonl", "w", encoding="utf-8") as fh:
        for x in warm + meas:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    (out / f"c{a.concurrency}_{stamp}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--requests", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=0)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
