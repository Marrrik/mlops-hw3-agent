"""Produce the four requests analysed in the report (real model, isolated namespace) and export their traces.

1. plain answer from the knowledge base
2. several tools in one request
3. recovery after an error: the domain commits a ticket and drops the connection; the agent retries with
   the same Idempotency-Key and gets the same ticket
4. cancellation: the client disconnects in the middle of a streamed answer"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import httpx

from ..common.sse_client import AgentAPI

APP = os.environ.get("APP_URL", "http://app:8000")
DOMAIN = os.environ.get("DOMAIN_URL", "http://domain:8001")
ADMIN = os.environ.get("ADMIN_TOKEN", "")
SERVICE = os.environ.get("DOMAIN_SERVICE_TOKEN", "")


def main() -> int:
    config = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    http = httpx.Client(timeout=240)
    ns = http.post(f"{APP}/admin/namespaces", headers={"X-Admin-Token": ADMIN}, json={}).json()
    tok = ns["tokens"]
    alice = AgentAPI(APP, tok["alice"], http, ADMIN)
    boris = AgentAPI(APP, tok["boris"], http, ADMIN)
    out = {"namespace": ns["namespace"], "config": config}

    r1 = alice.chat(alice.new_conversation("trace-1"), "Сколько дней хранится корзина на Team?", config=config)
    out["t1_plain"] = {"request_id": r1.request_id, "state": r1.state, "text": r1.text}

    r2 = boris.chat(boris.new_conversation("trace-2"), "Сейчас вход в нашей организации вообще работает?", config=config)
    out["t2_tools"] = {"request_id": r2.request_id, "state": r2.state, "text": r2.text}

    cid = alice.new_conversation("trace-3")
    r3 = alice.chat(cid, "Подготовь обращение: поиск не находит файл report.csv.", config=config)
    props = alice.proposals(cid).json()
    out["t3_proposal_request"] = {"request_id": r3.request_id, "state": r3.state, "text": r3.text}
    if props:
        http.post(f"{DOMAIN}/admin/faults", headers={"Authorization": f"Bearer {SERVICE}"},
                  json={"namespace": ns["namespace"], "type": "lost_write_response_once", "remaining": 1})
        p = props[-1]
        c1 = alice.confirm(p["proposal_id"], p["content_sha256"], "trace-demo-1")
        c2 = alice.confirm(p["proposal_id"], p["content_sha256"], "trace-demo-1")
        tickets = http.get(f"{DOMAIN}/admin/namespaces/{ns['namespace']}/tickets",
                           headers={"Authorization": f"Bearer {SERVICE}"}).json()
        out["t3_confirm"] = {"first": [c1.status_code, c1.json()], "repeat": [c2.status_code, c2.json()],
                             "new_tickets": [t["ticket_id"] for t in tickets if not t["seeded"]]}

    r4 = alice.chat(alice.new_conversation("trace-4"),
                    "Подробно, по пунктам, перечисли все ограничения и сроки для тарифов Starter, Team и Business "
                    "по всем документам: файлы, квота, корзина, версии, ссылки, API.",
                    config=config, stop_after_events=8)
    time.sleep(3)
    st = http.get(f"{APP}/admin/requests/{r4.request_id}", headers={"X-Admin-Token": ADMIN}).json()["request"]
    out["t4_cancel"] = {"request_id": r4.request_id, "state": st["state"], "reason": st["state_reason"],
                        "partial_chars": len(st.get("partial_text") or ""), "client_saw": r4.text}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    os.makedirs("results/traces", exist_ok=True)
    with open("results/traces/trace_demos.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    time.sleep(2)  # let the span processor flush
    pairs = [f"t1_plain={r1.request_id}", f"t2_tools={r2.request_id}", f"t4_cancel={r4.request_id}"]
    if r3.request_id:
        pairs.append(f"t3_proposal={r3.request_id}")
    subprocess.run([sys.executable, "-m", "nimbus.evaluation.export_traces", *pairs], check=False)
    if props:  # the confirmation is its own trace (proposal.confirm span), found by proposal id
        from .export_traces import SPANS

        pid = props[-1]["proposal_id"]
        spans = [json.loads(l) for l in SPANS.read_text(encoding="utf-8").splitlines() if l.strip()]
        conf = [s for s in spans if s["name"] == "proposal.confirm" and s["attributes"].get("proposal.id") == pid]
        with open("results/traces/t3_confirm.json", "w", encoding="utf-8") as fh:
            json.dump({"proposal_id": pid, "spans": conf, "result": out.get("t3_confirm")}, fh, ensure_ascii=False, indent=1)
        print(f"t3_confirm: {len(conf)} spans -> results/traces/t3_confirm.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
