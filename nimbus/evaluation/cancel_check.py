"""Does a client disconnect stop generation in the model server? Starts a long answer through the agent,
drops the client after a few events and samples vLLM metrics (running requests, generated tokens).

usage: python -m nimbus.evaluation.cancel_check [vllm_metrics_url]"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import httpx

from ..common.sse_client import AgentAPI

APP = os.environ.get("APP_URL", "http://app:8000")
ADMIN = os.environ.get("ADMIN_TOKEN", "")


def metrics(url: str) -> dict:
    t = httpx.get(url, timeout=5).text

    def g(name):
        m = re.search(r"^vllm:%s(?:\{[^}]*\})? ([0-9.e+]+)" % name, t, re.M)
        return float(m.group(1)) if m else None

    return {"running": g("num_requests_running"), "gen_tokens": g("generation_tokens_total")}


def main() -> int:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://host.docker.internal:8100/metrics"
    ns = httpx.post(f"{APP}/admin/namespaces", headers={"X-Admin-Token": ADMIN}, json={}, timeout=30).json()
    api = AgentAPI(APP, ns["tokens"]["alice"], admin_token=ADMIN)
    before = metrics(url)
    q = ("Напиши очень подробную инструкцию из 40 пунктов: как команде на тарифе Team организовать работу с файлами, "
         "версиями, корзиной, публичными ссылками и API, с примерами для каждого пункта.")
    t0 = time.time()
    res = api.chat(api.new_conversation("cancel-check"), q, stop_after_events=12)
    cut = time.time()
    samples = []
    for _ in range(12):
        samples.append({"t_after_cut_s": round(time.time() - cut, 2), **metrics(url)})
        time.sleep(0.25)
    time.sleep(1)
    st = httpx.get(f"{APP}/admin/requests/{res.request_id}", headers={"X-Admin-Token": ADMIN}, timeout=30).json()["request"]
    out = {"request_id": res.request_id, "client_read_s": round(cut - t0, 2), "client_saw_chars": len(res.text),
           "state": st["state"], "reason": st["state_reason"], "partial_chars": len(st.get("partial_text") or ""),
           "before": before, "after_cut": samples,
           "tokens_generated_after_cut": (samples[-1]["gen_tokens"] - samples[0]["gen_tokens"])
           if samples[0]["gen_tokens"] is not None else None}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    os.makedirs("results/traces", exist_ok=True)
    with open("results/traces/cancel_check.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
