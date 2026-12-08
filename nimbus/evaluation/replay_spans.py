"""Export the spans of selected eval runs from the JSONL span log, and replay saved spans into any
Phoenix (or other OTLP/HTTP collector) so the traces can be browsed there.

  python -m nimbus.evaluation.replay_spans export <out.jsonl.gz> <run_dir> [<run_dir> ...]
  python -m nimbus.evaluation.replay_spans replay <spans.jsonl.gz> [http://phoenix:6006/v1/traces]

The JSONL lines are OpenTelemetry ReadableSpan.to_json() dicts written by the app (TRACES_DIR/spans.jsonl)."""
from __future__ import annotations

import gzip
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import httpx

SPANS = Path(os.environ.get("TRACES_DIR", "/data/traces")) / "spans.jsonl"


def _trace_ids(run_dirs: list[str]) -> set[str]:
    ids = set()
    for run in run_dirs:
        for line in (Path(run) / "cases.jsonl").read_text(encoding="utf-8").splitlines():
            for s in json.loads(line).get("steps", []):
                if s.get("trace_id"):
                    ids.add("0x" + s["trace_id"])
    return ids


def export(out: str, run_dirs: list[str]) -> int:
    wanted = _trace_ids(run_dirs)
    n = 0
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for line in SPANS.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            if s["context"]["trace_id"] in wanted:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
                n += 1
    print(f"exported {n} spans of {len(wanted)} traces -> {out}")
    return 0


def _ns(ts: str) -> int:
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1_000_000_000)


def _any(v):
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, ArrayValue

    if isinstance(v, bool):
        return AnyValue(bool_value=v)
    if isinstance(v, int):
        return AnyValue(int_value=v)
    if isinstance(v, float):
        return AnyValue(double_value=v)
    if isinstance(v, (list, tuple)):
        return AnyValue(array_value=ArrayValue(values=[_any(x) for x in v]))
    return AnyValue(string_value=str(v))


def _kv(d: dict):
    from opentelemetry.proto.common.v1.common_pb2 import KeyValue

    return [KeyValue(key=k, value=_any(v)) for k, v in (d or {}).items()]


KINDS = {"SpanKind.INTERNAL": 1, "SpanKind.SERVER": 2, "SpanKind.CLIENT": 3, "SpanKind.PRODUCER": 4,
         "SpanKind.CONSUMER": 5}
STATUS = {"UNSET": 0, "OK": 1, "ERROR": 2}


def _to_proto(spans: list[dict]):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import InstrumentationScope
    from opentelemetry.proto.resource.v1.resource_pb2 import Resource
    from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span, Status

    pb = []
    for s in spans:
        st = s.get("status") or {}
        pb.append(Span(
            trace_id=bytes.fromhex(s["context"]["trace_id"][2:]),
            span_id=bytes.fromhex(s["context"]["span_id"][2:]),
            parent_span_id=bytes.fromhex(s["parent_id"][2:]) if s.get("parent_id") else b"",
            name=s["name"], kind=KINDS.get(s.get("kind"), 1),
            start_time_unix_nano=_ns(s["start_time"]), end_time_unix_nano=_ns(s["end_time"]),
            attributes=_kv(s.get("attributes")),
            status=Status(code=STATUS.get(st.get("status_code"), 0), message=st.get("description") or "")))
    res = Resource(attributes=_kv((spans[0].get("resource") or {}).get("attributes")))
    return ExportTraceServiceRequest(resource_spans=[ResourceSpans(
        resource=res, scope_spans=[ScopeSpans(scope=InstrumentationScope(name="nimbus.agent.replay"), spans=pb)])])


def replay(path: str, endpoint: str) -> int:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        spans = [json.loads(l) for l in fh if l.strip()]
    sent = 0
    with httpx.Client(timeout=30) as c:
        for i in range(0, len(spans), 200):
            batch = spans[i:i + 200]
            r = c.post(endpoint, content=_to_proto(batch).SerializeToString(),
                       headers={"Content-Type": "application/x-protobuf"})
            if r.status_code >= 300:
                print(f"batch {i}: HTTP {r.status_code} {r.text[:200]}")
                return 1
            sent += len(batch)
    print(f"replayed {sent} spans -> {endpoint}")
    return 0


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    if sys.argv[1] == "export":
        return export(sys.argv[2], sys.argv[3:])
    if sys.argv[1] == "replay":
        return replay(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "http://phoenix:6006/v1/traces")
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
