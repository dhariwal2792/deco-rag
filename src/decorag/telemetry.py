"""Lightweight OpenTelemetry / Arize Phoenix tracing and latency instrumentation."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from decorag.config import Settings

_TRACER = None


def init_telemetry(settings: Settings) -> None:
    """Initialize OTLP tracing to Arize Phoenix when enabled and installed."""
    global _TRACER
    if not settings.decorag_enable_telemetry:
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "deco-rag"}))
        exporter = OTLPSpanExporter(endpoint=settings.phoenix_collector_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _TRACER = trace.get_tracer("decorag")
    except (ImportError, RuntimeError):
        # Telemetry is optional; gracefully degrade if OTel packages are not installed.
        _TRACER = None


@contextmanager
def trace_stage(name: str, timings: dict[str, float]) -> Iterator[None]:
    """Record wall-clock stage duration in milliseconds and emit OTel span if active."""
    start = time.perf_counter()
    if _TRACER is not None:
        with _TRACER.start_as_current_span(name):
            try:
                yield
            finally:
                timings[name] = (time.perf_counter() - start) * 1000.0
    else:
        try:
            yield
        finally:
            timings[name] = (time.perf_counter() - start) * 1000.0
