import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import SecretStr

from app.core import observability as obs
from app.core.config import settings
from app.main import app


def test_missing_config_or_backend_failure_disables_export(monkeypatch):
    monkeypatch.setattr(settings, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", None)
    assert obs.start_tracing() is None
    monkeypatch.setattr(settings, "LANGFUSE_PUBLIC_KEY", SecretStr("public-test"))
    monkeypatch.setattr(settings, "LANGFUSE_SECRET_KEY", SecretStr("secret-test"))
    monkeypatch.setattr(settings, "LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(obs, "Langfuse", Mock(side_effect=RuntimeError("offline")))
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        response = client.post("/api/v1/chat", json={})
        assert response.status_code == 422 and "x-trace-id" not in response.headers


def test_redaction_cost_and_api_error_trace(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    lf = Langfuse(
        public_key="pk-lf-unit-test", secret_key="sk-lf-unit-test", base_url="http://127.0.0.1:1",
        tracer_provider=provider, span_exporter=exporter,
        mask=lambda **_: None, mask_otel_spans=obs._export_attributes, should_export_span=obs._safe_span,
    )
    monkeypatch.setattr(obs, "start_tracing", lambda: (lf, provider.get_tracer("folio"), "pk-lf-unit-test"))
    try:
        with TestClient(app) as client:
            response = client.post("/api/v1/chat", json={"question": "private-test"})
            assert response.status_code == 422
            assert "x-trace-id" not in client.get("/api/v1/health").headers
            with lf.start_as_current_observation(
                name="test", as_type="generation", model="openai/gpt-oss-20b",
                input="private-test", output="private-result",
                usage_details={"input": 100, "input_cache_read": 20, "output": 10, "output_reasoning": 5},
            ):
                pass
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["folio.chat"].status.status_code == StatusCode.ERROR
        assert int(response.headers["x-trace-id"], 16) == spans["folio.chat"].context.trace_id
        attrs = spans["test"].attributes
        assert "private-test" not in str(attrs) and "private-result" not in str(attrs)
        cost = json.loads(attrs[obs.Attr.OBSERVATION_COST_DETAILS])
        assert cost["total"] == pytest.approx((100 * .17 + 20 * .09 + 15 * .36) / 1_000_000)
    finally:
        lf.shutdown()


def test_preserve_provider_cost():
    attrs = {obs.Attr.OBSERVATION_MODEL: "openai/gpt-oss-20b",
             obs.Attr.OBSERVATION_COST_DETAILS: '{"total":0.001}'}
    result = obs._export_attributes(params=SimpleNamespace(spans={1: SimpleNamespace(attributes=attrs)}))
    assert not result.span_patches
