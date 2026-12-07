"""`make seed`: index the supplied corpus and load the initial domain state for namespace "default".
Idempotent: chunk ids are deterministic (document:version:chunk), identities/accounts/statuses are
upserted, seed tickets are inserted only if absent, tickets created later are never touched."""
from __future__ import annotations

import json
import os
import sys

import httpx


def main() -> int:
    app = os.environ.get("APP_URL", "http://app:8000")
    domain = os.environ.get("DOMAIN_URL", "http://domain:8001")
    corpus = sys.argv[1] if len(sys.argv) > 1 else None
    r = httpx.post(f"{app}/admin/seed", headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]},
                   json={"corpus_path": corpus} if corpus else {}, timeout=600)
    print("knowledge base:", json.dumps(r.json(), ensure_ascii=False))
    if r.status_code != 200:
        return 1
    d = httpx.post(f"{domain}/admin/namespaces/default/seed",
                   headers={"Authorization": f"Bearer {os.environ['DOMAIN_SERVICE_TOKEN']}"}, timeout=60)
    print("domain state:  ", json.dumps(d.json(), ensure_ascii=False))
    return 0 if d.status_code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
