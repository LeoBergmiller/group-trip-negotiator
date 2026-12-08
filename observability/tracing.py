"""Langfuse tracing for negotiations.

init_langfuse() is called by core.settings.configure_tracing when LANGFUSE_* keys are
set. Then every Agents SDK run is exported through OpenInference to Langfuse, and
negotiation_trace() wraps one negotiation in a root span named "negotiate" so the
mediator and traveler generations nest under it. Without keys, everything here is a
no-op and trace_url is None.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_client: Any = None  # langfuse.Langfuse once initialized


def init_langfuse(release: str | None = None) -> None:
    """Create the Langfuse client (reads LANGFUSE_* env) and instrument the Agents SDK.

    The instrumentor replaces the SDK's other trace processors (the OpenAI exporter),
    so nothing is sent to OpenAI. Safe to call more than once.
    """
    global _client
    if _client is not None:
        return
    from langfuse import Langfuse
    from openinference.instrumentation.openai_agents import OpenAIAgentsInstrumentor

    _client = Langfuse(release=release)  # sets the global OTel tracer provider
    OpenAIAgentsInstrumentor().instrument()
    logger.info("Langfuse tracing enabled (release=%s)", release)


def enabled() -> bool:
    return _client is not None


@dataclass
class RunTrace:
    """Handle for one negotiation's root span; inert when Langfuse is off."""

    url: str | None = None
    _span: Any = field(default=None, repr=False)

    def set_output(self, output: dict[str, Any]) -> None:
        if self._span is not None:
            self._span.update(output=output)


async def _trace_url(trace_id: str | None) -> str | None:
    if not trace_id:
        return None
    try:
        # First call fetches the project id over HTTP; keep it off the event loop.
        return await asyncio.to_thread(_client.get_trace_url, trace_id=trace_id)
    except Exception:
        logger.warning("could not build Langfuse trace URL", exc_info=True)
        return None


@asynccontextmanager
async def negotiation_trace(
    scenario_id: str | None, *, public: bool = False
) -> AsyncIterator[RunTrace]:
    """Root span "negotiate" for one run. input = scenario id or "custom";
    session = the same value. Call set_output() with the final summary.

    public=True makes the trace viewable by anyone with its link (graders without a
    Langfuse account). Pass it ONLY for preset scenarios: a custom group's trace holds
    real people's private fields, and anyone who gets the link while it is public can
    read them."""
    if _client is None:
        yield RunTrace()
        return
    from langfuse import propagate_attributes

    label = scenario_id or "custom"
    with (
        _client.start_as_current_observation(name="negotiate", input=label) as span,
        propagate_attributes(session_id=label, trace_name="negotiate"),
    ):
        if public:
            span.set_trace_as_public()
        yield RunTrace(url=await _trace_url(_client.get_current_trace_id()), _span=span)


def flush() -> None:
    """Send buffered spans now (scripts call this before exiting)."""
    if _client is not None:
        _client.flush()


async def flush_before_response_ends() -> None:
    """Send this request's spans while the request is still open.

    Cloud Run only gives a container CPU during a request, so spans left in the
    background exporter can be lost when the instance is shut down. Never raises.
    """
    if _client is None:
        return
    try:
        await asyncio.to_thread(_client.flush)
    except Exception:
        logger.warning("Langfuse flush failed", exc_info=True)
