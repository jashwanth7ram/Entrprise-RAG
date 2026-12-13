"""Metadata-only Langfuse traces for Folio's two model-backed HTTP routes."""

import json
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar

from fastapi import FastAPI, Request
from langfuse import Langfuse, LangfuseOtelSpanAttributes as Attr, MaskOtelSpansResult, OtelSpanPatch
from langfuse.langchain import CallbackHandler
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import StatusCode

from app.core.config import settings

logger = logging.getLogger(__name__)
_routes = {"/api/v1/chat": "folio.chat", "/api/v1/documents": "folio.upload"}
_active_key = ContextVar("folio_langfuse_key", default=None)


def _export_attributes(*, params):
    """Keep provider costs when available. Estimate Groq costs from exclusive token buckets."""
    patches = {}
    for identifier, span in params.spans.items():
        attrs = span.attributes
        if (attrs.get(Attr.OBSERVATION_MODEL) != "openai/gpt-oss-20b"
                or attrs.get(Attr.OBSERVATION_COST_DETAILS)):
            continue
        try:
            usage = json.loads(attrs[Attr.OBSERVATION_USAGE_DETAILS])
            cached = usage.get("input_cache_read", usage.get("input_cached_tokens", 0))
            reasoning = usage.get("output_reasoning", usage.get("output_reasoning_tokens", 0))
            # USD per million tokens, https://console.groq.com/docs/model/openai/gpt-oss-20b
            prompt = (usage["input"] * 0.17 + cached * 0.09) / 1_000_000
            completion = (usage["output"] + reasoning) * 0.36 / 1_000_000
        except (KeyError, TypeError, ValueError):
            continue
        patches[identifier] = OtelSpanPatch(set_attributes={
            Attr.OBSERVATION_COST_DETAILS: json.dumps({
                "input": prompt, "output": completion, "total": prompt + completion,
            }),
            "langfuse.observation.metadata.cost_source": json.dumps("Groq list price estimate"),
        })
    return MaskOtelSpansResult(span_patches=patches)


def _safe_span(span):
    # Error descriptions and exception events may contain raw provider responses.
    # The parent HTTP span records failure by status code only.
    return not span.status.description and not span.events


def start_tracing():
    if not settings.LANGFUSE_ENABLED or not all((
        settings.LANGFUSE_PUBLIC_KEY, settings.LANGFUSE_SECRET_KEY, settings.LANGFUSE_BASE_URL
    )):
        return None
    try:
        provider = TracerProvider()
        key = settings.LANGFUSE_PUBLIC_KEY.get_secret_value()
        client = Langfuse(
            public_key=key, secret_key=settings.LANGFUSE_SECRET_KEY.get_secret_value(),
            base_url=settings.LANGFUSE_BASE_URL, timeout=5,
            tracer_provider=provider, should_export_span=_safe_span,
            mask=lambda **_: None, mask_otel_spans=_export_attributes,
        )
        # Langfuse's OpenAI integration also instruments OpenRouter's embedding calls.
        from langfuse import openai  # noqa: F401
        return client, provider.get_tracer("folio"), key
    except Exception as error:
        logger.warning("Tracing unavailable (%s)", type(error).__name__)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tracing = start_tracing()
    try:
        yield
    finally:
        if app.state.tracing:
            try:
                app.state.tracing[0].flush()
            except Exception as error:
                logger.warning("Failed to flush traces (%s)", type(error).__name__)


def graph_config(name: str) -> dict:
    # A LangChain handler keeps state per run. Never share one across requests.
    key = _active_key.get()
    if key:
        try:
            return {"run_name": name, "callbacks": [CallbackHandler(public_key=key)]}
        except Exception as error:
            logger.warning("Graph tracing unavailable (%s)", type(error).__name__)
    return {}


def record_counts(**counts: int) -> None:
    if _active_key.get():
        span = trace.get_current_span()
        for key, value in counts.items():
            span.set_attribute("langfuse.observation.metadata." + key, value)


async def trace_request(request: Request, call_next):
    tracing = getattr(request.app.state, "tracing", None)
    name = _routes.get(request.url.path)
    if not tracing or not name or request.method != "POST":
        return await call_next(request)

    _, tracer, key = tracing
    with tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False,
        attributes={"langfuse.trace.name": name, "langfuse.observation.type": "span"},
    ) as span:
        token = _active_key.set(key)
        try:
            response = await call_next(request)
            record_counts(http_status=response.status_code)
            if response.status_code >= 400:
                span.set_status(StatusCode.ERROR)
                span.set_attribute("langfuse.observation.level", "ERROR")
            response.headers["X-Trace-Id"] = trace.format_trace_id(span.get_span_context().trace_id)
            return response
        except Exception:
            record_counts(http_status=500)
            span.set_status(StatusCode.ERROR)
            span.set_attribute("langfuse.observation.level", "ERROR")
            raise
        finally:
            _active_key.reset(token)
