"""Namespace-scoped fault injection for the agent process (tests and eval only)."""
from __future__ import annotations

AGENT_FAULTS = {"stale_vector_memory", "vector_unavailable"}


class Faults:
    def __init__(self, pool):
        self.pool = pool

    async def set(self, namespace: str, fault_type: str, remaining: int = 1_000_000) -> None:
        if fault_type not in AGENT_FAULTS:
            raise ValueError(f"unknown agent fault {fault_type}")
        if namespace == "default":
            raise ValueError("faults are allowed only in test namespaces")
        await self.pool.execute(
            """INSERT INTO faults (namespace, fault_type, remaining) VALUES ($1,$2,$3)
               ON CONFLICT (namespace, fault_type) DO UPDATE SET remaining = EXCLUDED.remaining""",
            namespace, fault_type, remaining)

    async def clear(self, namespace: str) -> None:
        await self.pool.execute("DELETE FROM faults WHERE namespace=$1", namespace)

    async def active(self, namespace: str, fault_type: str) -> bool:
        if namespace == "default":
            return False
        return bool(await self.pool.fetchval(
            "SELECT remaining > 0 FROM faults WHERE namespace=$1 AND fault_type=$2", namespace, fault_type))
