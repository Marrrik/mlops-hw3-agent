"""`make health`: application and required dependencies; LLM availability is shown separately."""
from __future__ import annotations

import os
import sys

import httpx


def main() -> int:
    app = os.environ.get("APP_URL", "http://app:8000")
    try:
        r = httpx.get(f"{app}/health/deps", timeout=15)
        body = r.json()
    except Exception as exc:
        print(f"app            DOWN  ({type(exc).__name__}: {exc})")
        return 1
    print(f"app            {'OK' if r.status_code == 200 else 'DEGRADED'}  config={body.get('config_version')} "
          f"app_version={body.get('app_version')}")
    for name, st in body["required"].items():
        extra = {k: v for k, v in st.items() if k != "ok"}
        print(f"{name:<14} {'OK' if st['ok'] else 'DOWN'}  {extra if extra else ''}")
    try:
        ph = httpx.get("http://phoenix:6006/", timeout=5).status_code
        print(f"{'phoenix':<14} {'OK' if ph < 500 else 'DOWN'}  (trace viewer, optional for serving)")
    except Exception as exc:
        print(f"{'phoenix':<14} DOWN  ({type(exc).__name__}, optional for serving)")
    llm = body["llm"]
    print("-" * 60)
    print(f"{'llm':<14} {'OK' if llm.get('ok') else 'UNAVAILABLE'}  base_url={llm.get('base_url')} "
          f"model={llm.get('model')} served={llm.get('served_models')} {llm.get('error', '')}")
    return 0 if r.status_code == 200 else 1


if __name__ == "__main__":
    sys.exit(main())
