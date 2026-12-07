"""Minimal CLI client.

  python -m nimbus.client.cli --user alice chat              interactive dialog (new conversation)
  python -m nimbus.client.cli --user alice chat --conv <id>  continue a conversation
  python -m nimbus.client.cli --user alice ask "вопрос"      one message, prints events
  python -m nimbus.client.cli --user alice remember answer_style "инструкции для Linux"
  python -m nimbus.client.cli --user alice update answer_style "..." | forget answer_style | memory
  python -m nimbus.client.cli --user alice proposals <conv>
  python -m nimbus.client.cli --user alice confirm <proposal_id> <content_sha256> <idempotency_key>

Inside `chat`: /confirm [idempotency_key] confirms the latest proposal shown in this dialog,
/remember key value, /forget key, /memory, /quit. Plain «да» is NOT a confirmation."""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid

from ..common.sse_client import AgentAPI


def token_for(user: str) -> str:
    tok = os.environ.get(f"TOKEN_{user.upper()}")
    if not tok:
        sys.exit(f"set TOKEN_{user.upper()} (see .env)")
    return tok


def show(ev, data):
    if ev == "delta":
        print(data.get("text", ""), end="", flush=True)
    elif ev in ("status", "tool_call", "tool_result"):
        print(f"\n  · {ev}: {json.dumps(data, ensure_ascii=False)}", file=sys.stderr, flush=True)
    elif ev == "proposal":
        p = data["payload"]
        print(f"\n  [предложение обращения {data['proposal_id']}]\n  {p['priority']} {p['service_id']}: {p['subject']}\n"
              f"  {p['description']}\n  подтвердить: /confirm", file=sys.stderr, flush=True)
    elif ev in ("done", "error"):
        src = (data.get("sources") or {}).get("cited")
        print(f"\n  [{data.get('state')}{' / ' + data['reason'] if data.get('reason') else ''}] "
              f"ttft={data.get('ttft_ms') and round(data['ttft_ms'])}ms sources={src}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("APP_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--user", required=True)
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--conv")
    a = ap.parse_args()
    api = AgentAPI(a.url, token_for(a.user))
    if a.cmd == "ask":
        cid = a.conv or api.new_conversation()
        print(f"conversation {cid}", file=sys.stderr)
        api.chat(cid, " ".join(a.args), on_event=show)
        return 0
    if a.cmd == "chat":
        cid = a.conv or api.new_conversation()
        print(f"conversation {cid}  (/confirm, /remember k v, /forget k, /memory, /quit)", file=sys.stderr)
        last = None
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                return 0
            if not line:
                continue
            if line == "/quit":
                return 0
            if line.startswith("/confirm"):
                if not last:
                    print("нет предложения для подтверждения")
                    continue
                key = line.split(maxsplit=1)[1] if " " in line else f"cli-{uuid.uuid4().hex[:8]}"
                r = api.confirm(last["proposal_id"], last["content_sha256"], key)
                print(r.status_code, r.json())
                continue
            if line.startswith("/remember "):
                _, k, v = line.split(maxsplit=2)
                print(api.remember(k, v).json())
                continue
            if line.startswith("/forget "):
                print(api.delete_memory(line.split()[1]).json())
                continue
            if line == "/memory":
                print(json.dumps(api.memory().json(), ensure_ascii=False, indent=1))
                continue
            res = api.chat(cid, line, on_event=show)
            if res.proposals:
                last = res.proposals[-1]
    if a.cmd == "remember":
        print(api.remember(a.args[0], a.args[1]).json())
    elif a.cmd == "update":
        print(api.update_memory(a.args[0], a.args[1]).json())
    elif a.cmd == "forget":
        print(api.delete_memory(a.args[0]).json())
    elif a.cmd == "memory":
        print(json.dumps(api.memory().json(), ensure_ascii=False, indent=1))
    elif a.cmd == "proposals":
        print(json.dumps(api.proposals(a.args[0]).json(), ensure_ascii=False, indent=1))
    elif a.cmd == "confirm":
        r = api.confirm(a.args[0], a.args[1], a.args[2])
        print(r.status_code, r.json())
    else:
        ap.error(f"unknown command {a.cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
