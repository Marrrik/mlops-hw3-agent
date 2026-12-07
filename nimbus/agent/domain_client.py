"""HTTP client for the NimbusDesk domain service. Identity is passed by trusted code as delegation
headers; the service token never reaches the model or the traces."""
from __future__ import annotations

import asyncio
import time

import httpx

from .auth import Principal

RETRYABLE_EXC = (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout,
                 httpx.RemoteProtocolError, httpx.ReadError)


class DomainError(Exception):
    def __init__(self, code: str, status: int | None, message: str = "", retryable: bool = False):
        super().__init__(f"{code}: {message}")
        self.code, self.status, self.message, self.retryable = code, status, message, retryable


class DomainClient:
    def __init__(self, base_url: str, service_token: str, timeout: float = 4.0, retries: int = 2,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._token = service_token
        self.retries = retries
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=httpx.Timeout(timeout, connect=2.0),
                                        transport=transport)

    def _headers(self, p: Principal, idem: str | None = None) -> dict:
        h = {"Authorization": f"Bearer {self._token}", "X-Acting-User": p.user_id, "X-Namespace": p.namespace}
        if idem:
            h["Idempotency-Key"] = idem
        return h

    async def _call(self, method: str, path: str, p: Principal, *, json: dict | None = None,
                    idem: str | None = None, deadline: float | None = None) -> tuple[dict, dict]:
        """Returns (body, meta). GETs are always safe to retry; the POST is retried only because it
        carries an Idempotency-Key, so a lost response cannot create a second ticket."""
        attempts = []
        for attempt in range(self.retries + 1):
            if deadline is not None and time.monotonic() > deadline:
                raise DomainError("deadline_exceeded", None, "request deadline reached", False)
            t0 = time.perf_counter()
            try:
                r = await self.client.request(method, path, headers=self._headers(p, idem), json=json)
            except RETRYABLE_EXC as exc:
                attempts.append({"attempt": attempt, "error": type(exc).__name__,
                                 "ms": round((time.perf_counter() - t0) * 1000, 1)})
                if attempt < self.retries:
                    await asyncio.sleep(0.2 * (2 ** attempt))
                    continue
                raise DomainError("upstream_unavailable", None, type(exc).__name__, True) from exc
            attempts.append({"attempt": attempt, "status": r.status_code,
                             "ms": round((time.perf_counter() - t0) * 1000, 1)})
            if r.status_code in (502, 503, 504) and attempt < self.retries:
                await asyncio.sleep(0.2 * (2 ** attempt))
                continue
            body = {}
            try:
                body = r.json()
            except ValueError:
                pass
            meta = {"status": r.status_code, "attempts": attempts,
                    "replayed": r.headers.get("Idempotent-Replay") == "true"}
            if r.status_code >= 400:
                err = (body or {}).get("detail") or {}
                code = err.get("code") if isinstance(err, dict) else None
                raise DomainError(code or f"http_{r.status_code}", r.status_code,
                                  (err.get("message") if isinstance(err, dict) else str(err)) or "",
                                  r.status_code >= 500)
            return body, meta
        raise DomainError("upstream_unavailable", None, "retries exhausted", True)

    async def get_account(self, p: Principal, deadline=None):
        return await self._call("GET", "/v1/account", p, deadline=deadline)

    async def get_service_status(self, p: Principal, service_id: str, deadline=None):
        return await self._call("GET", f"/v1/services/{service_id}/status", p, deadline=deadline)

    async def get_ticket(self, p: Principal, ticket_id: str, deadline=None):
        return await self._call("GET", f"/v1/tickets/{ticket_id}", p, deadline=deadline)

    async def create_ticket(self, p: Principal, payload: dict, idem: str, deadline=None):
        return await self._call("POST", "/v1/tickets", p, json=payload, idem=idem, deadline=deadline)

    async def health(self) -> bool:
        try:
            r = await self.client.get("/health")
            return r.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self.client.aclose()
