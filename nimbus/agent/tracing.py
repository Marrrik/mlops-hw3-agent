"""OpenTelemetry setup: spans go to Phoenix (OTLP/HTTP) and to a local JSONL file for export.
Attribute names follow OpenInference so Phoenix renders LLM/tool/retriever spans."""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import Status, StatusCode

_setup_done = False
_lock = threading.Lock()
SENSITIVE_KEYS = ("authorization", "api_key", "token", "password", "secret")


class JsonlSpanExporter(SpanExporter):
    def __init__(self, directory: str):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans):
        with self._lock, open(self.dir / "spans.jsonl", "a", encoding="utf-8") as fh:
            for s in spans:
                fh.write(json.dumps(json.loads(s.to_json()), ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        return None


def setup(service_name: str, traces_dir: str | None, otlp_endpoint: str | None) -> None:
    global _setup_done
    with _lock:
        if _setup_done:
            return
        provider = TracerProvider(resource=Resource.create({
            "service.name": service_name, "openinference.project.name": "nimbus-agent"}))
        if traces_dir:
            provider.add_span_processor(BatchSpanProcessor(JsonlSpanExporter(traces_dir), schedule_delay_millis=500))
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint, timeout=3)))
        trace.set_tracer_provider(provider)
        _setup_done = True


def flush() -> None:
    p = trace.get_tracer_provider()
    if hasattr(p, "force_flush"):
        p.force_flush(3000)


tracer = trace.get_tracer("nimbus.agent")


def _clean(v):
    if isinstance(v, (str, bool, int, float)):
        return v
    return json.dumps(v, ensure_ascii=False, default=str)


def redact(obj):
    if isinstance(obj, dict):
        return {k: ("[redacted]" if any(s in k.lower() for s in SENSITIVE_KEYS) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    return obj


@contextmanager
def span(name: str, kind: str = "CHAIN", **attrs):
    with tracer.start_as_current_span(name) as sp:
        sp.set_attribute("openinference.span.kind", kind)
        for k, v in attrs.items():
            if v is not None:
                sp.set_attribute(k, _clean(v))
        try:
            yield sp
        except BaseException as exc:
            sp.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"[:300]))
            raise


def set_attrs(sp, **attrs):
    for k, v in attrs.items():
        if v is not None:
            sp.set_attribute(k, _clean(v))


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx and ctx.trace_id else None


def traces_dir_default() -> str:
    return os.environ.get("TRACES_DIR", "/data/traces")
