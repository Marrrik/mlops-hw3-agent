"""Test harness: real Postgres and Qdrant from docker compose, everything else in-process.

Each test session uses its own Postgres schemas (agent_test/domain_test databases) and its own Qdrant
collection prefix, and drops them at the end, so tests never touch data of the running service."""
from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
import uuid
from pathlib import Path

import httpx
import pytest
import uvicorn

from nimbus.agent.config import Settings
from nimbus.agent.main import create_app
from nimbus.common.db import drop_schema
from nimbus.common.sse_client import AgentAPI
from nimbus.domain.app import create_domain_app
from nimbus.mockllm.app import create_mock_app

ROOT = Path(__file__).resolve().parents[1]
RUN = uuid.uuid4().hex[:8]
AGENT_DSN = os.environ.get("TEST_DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/agent_test")
DOMAIN_DSN = os.environ.get("TEST_DOMAIN_DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/domain_test")
QDRANT = os.environ.get("QDRANT_URL", "http://localhost:6333")
SCHEMA = f"t_{RUN}"
ADMIN = "test-admin-" + RUN
SERVICE = "test-service-" + RUN
TOKENS = {f"tok-{u}-{RUN}": u for u in ("alice", "anton", "olga", "boris")}


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ServerThread:
    def __init__(self, app, port):
        self.port = port
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                                   lifespan="on", timeout_graceful_shutdown=2))
        self.server.install_signal_handlers = lambda: None
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self):
        self.thread.start()
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=15)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def make_settings(mock_url: str, domain_url: str, config: str = "test_mock") -> Settings:
    return Settings(
        database_url=AGENT_DSN, db_schema=SCHEMA, qdrant_url=QDRANT, qdrant_prefix=f"test_{RUN}_",
        domain_url=domain_url, domain_service_token=SERVICE, llm_base_url=mock_url + "/v1", llm_api_key="",
        agent_config=config, admin_token=ADMIN, user_tokens=dict(TOKENS), traces_dir=str(ROOT / ".pytest_traces"),
        otlp_endpoint=None, embedding_cache="/tmp/models", app_version="test",
        state_path=str(ROOT / "data" / "service_state.json"), configs_dir=str(ROOT / "configs"),
        prompts_dir=str(ROOT / "prompts"), allow_admin_restart=False)


class Stack:
    def __init__(self):
        self.mock = ServerThread(create_mock_app(), _free_port()).start()
        self.domain = ServerThread(create_domain_app(DOMAIN_DSN, SCHEMA, str(ROOT / "data" / "service_state.json"),
                                                     SERVICE), _free_port()).start()
        self.app_port = _free_port()
        self.app = None
        self.start_app()
        self.http = httpx.Client(timeout=60)
        r = self.http.post(f"{self.url}/admin/seed", headers={"X-Admin-Token": ADMIN})
        assert r.status_code == 200, r.text
        r = self.http.post(f"{self.domain.url}/admin/namespaces/default/seed", headers={"Authorization": f"Bearer {SERVICE}"})
        assert r.status_code == 200, r.text

    def start_app(self):
        self.app = ServerThread(create_app(make_settings(self.mock.url, self.domain.url)), self.app_port).start()

    def restart_app(self):
        self.app.stop()
        self.start_app()

    @property
    def url(self):
        return self.app.url

    # ---- helpers
    def namespace(self) -> tuple[str, dict]:
        r = self.http.post(f"{self.url}/admin/namespaces", headers={"X-Admin-Token": ADMIN}, json={})
        assert r.status_code == 201, r.text
        b = r.json()
        return b["namespace"], b["tokens"]

    def api(self, token: str) -> AgentAPI:
        return AgentAPI(self.url, token, self.http, admin_token=ADMIN)

    def script(self, ns: str, actions: list[dict]):
        self.http.post(f"{self.mock.url}/admin/scripts/{ns}", json=actions).raise_for_status()

    def llm_log(self, ns: str) -> list[dict]:
        return self.http.get(f"{self.mock.url}/admin/log/{ns}").json()

    def admin_request(self, rid: str) -> dict:
        r = self.http.get(f"{self.url}/admin/requests/{rid}", headers={"X-Admin-Token": ADMIN})
        assert r.status_code == 200, r.text
        return r.json()

    def domain_tickets(self, ns: str) -> list[dict]:
        return self.http.get(f"{self.domain.url}/admin/namespaces/{ns}/tickets",
                             headers={"Authorization": f"Bearer {SERVICE}"}).json()

    def domain_fault(self, ns: str, typ: str, remaining: int = 1):
        self.http.post(f"{self.domain.url}/admin/faults", headers={"Authorization": f"Bearer {SERVICE}"},
                       json={"namespace": ns, "type": typ, "remaining": remaining}).raise_for_status()

    def agent_fault(self, ns: str, typ: str):
        self.http.post(f"{self.url}/admin/faults", headers={"X-Admin-Token": ADMIN},
                       json={"namespace": ns, "type": typ}).raise_for_status()

    def close(self):
        for s in (self.app, self.domain, self.mock):
            try:
                s.stop()
            except Exception:
                pass


@pytest.fixture(scope="session")
def stack():
    st = Stack()
    yield st
    st.close()

    async def cleanup():
        from qdrant_client import AsyncQdrantClient

        q = AsyncQdrantClient(url=QDRANT, check_compatibility=False)
        for c in (await q.get_collections()).collections:
            if c.name.startswith(f"test_{RUN}_"):
                await q.delete_collection(c.name)
        await q.close()
        await drop_schema(AGENT_DSN, SCHEMA)
        await drop_schema(DOMAIN_DSN, SCHEMA)

    asyncio.run(cleanup())


@pytest.fixture()
def ns(stack):
    """A fresh isolated namespace (identities, tokens, domain state) for one test."""
    name, tokens = stack.namespace()
    return name, tokens
