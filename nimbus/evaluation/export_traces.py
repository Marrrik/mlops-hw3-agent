"""Export the spans of selected requests from the OTel JSONL stream (the same spans Phoenix shows).

usage: python -m nimbus.evaluation.export_traces label=request_id [label=request_id ...]"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

APP = os.environ.get("APP_URL", "http://app:8000")
ADMIN = os.environ.get("ADMIN_TOKEN", "")
SPANS = Path(os.environ.get("TRACES_DIR", "/data/traces")) / "spans.jsonl"


def tree(spans: list[dict]) -> list[str]:
    by_parent: dict[str | None, list] = {}
    ids = {s["context"]["span_id"] for s in spans}
    for s in spans:
        p = s.get("parent_id")
        by_parent.setdefault(p if p in ids else None, []).append(s)
    lines = []

    def walk(parent, depth):
        for s in sorted(by_parent.get(parent, []), key=lambda x: x["start_time"]):
            a = s.get("attributes", {})
            info = {k: a[k] for k in ("tool.name", "tool.status", "llm.status", "llm.token_count.prompt",
                                       "llm.token_count.completion", "llm.ttft_ms", "llm.attempt", "request.state",
                                       "request.state_reason", "request.ttft_ms", "retrieval.status", "memory.status")
                    if k in a}
            lines.append("  " * depth + f"{s['name']} {info}")
            walk(s["context"]["span_id"], depth + 1)

    walk(None, 0)
    return lines


def main() -> int:
    pairs = [a.split("=", 1) for a in sys.argv[1:]]
    out = Path("results/traces")
    out.mkdir(parents=True, exist_ok=True)
    spans = [json.loads(l) for l in SPANS.read_text(encoding="utf-8").splitlines() if l.strip()]
    for label, rid in pairs:
        det = httpx.get(f"{APP}/admin/requests/{rid}", headers={"X-Admin-Token": ADMIN}, timeout=30).json()
        tid = "0x" + det["request"]["trace_id"]
        mine = [s for s in spans if s["context"]["trace_id"] == tid]
        doc = {"label": label, "request_id": rid, "trace_id": det["request"]["trace_id"], "request": det["request"],
               "span_tree": tree(mine), "spans": mine, "tool_calls": det["tool_calls"], "retrievals": det["retrievals"],
               "llm_calls": det["llm_calls"]}
        (out / f"{label}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f"{label}: {len(mine)} spans -> results/traces/{label}.json")
        print("\n".join(doc["span_tree"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
