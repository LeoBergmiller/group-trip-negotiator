"""FastAPI entrypoint: static page, presets, catalog, the negotiation SSE stream,
plus the SSE demo and Vertex Gemini ping."""

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Runner
from agents.extensions.models.litellm_model import LitellmModel
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from catalog.catalog import load_catalog
from constraints.checker import feasible_set
from core.schemas import (
    Catalog,
    FeasibleSet,
    GroupRequest,
    NegotiationEvent,
    NegotiationResult,
    Scenario,
)
from core.state import NegotiationContext, visible_profile
from devtools.fake_negotiate import fake_negotiate
from negotiator import negotiation
from presets.scenarios import load_scenarios

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("MODEL_NAME", "vertex_ai/gemini-3.5-flash-lite")
    vertex_location: str = os.getenv("VERTEX_LOCATION", "global")
    model_timeout_s: int = int(os.getenv("MODEL_TIMEOUT_S", "90"))
    model_num_retries: int = int(os.getenv("MODEL_NUM_RETRIES", "2"))
    demo_event_count: int = int(os.getenv("DEMO_EVENT_COUNT", "5"))
    demo_interval_s: float = float(os.getenv("DEMO_INTERVAL_S", "1.0"))
    # Dev only: replace negotiate() with a scripted fake. Never on by default.
    fake_negotiate: bool = os.getenv("FAKE_NEGOTIATE", "0") == "1"
    fake_step_s: float = float(os.getenv("FAKE_STEP_S", "1.0"))
    sse_keepalive_s: float = float(os.getenv("SSE_KEEPALIVE_S", "15"))
    negotiate_timeout_s: float = float(os.getenv("NEGOTIATE_TIMEOUT_S", "270"))


settings = Settings()
app = FastAPI(title="Group Trip Negotiator")


class TripSuggestion(BaseModel):
    destination: str
    reason: str


class PingModelResponse(BaseModel):
    suggestion: TripSuggestion
    latency_ms: int
    input_tokens: int
    output_tokens: int


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, bool]:
    return {"ok": True}


def _sse(data: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


async def _demo_events() -> AsyncIterator[str]:
    for i in range(1, settings.demo_event_count + 1):
        await asyncio.sleep(settings.demo_interval_s)
        yield _sse({"n": i, "ts": time.time()})
    yield _sse({"done": True}, event="done")


@app.get("/api/demo-stream")
async def demo_stream() -> StreamingResponse:
    return StreamingResponse(
        _demo_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ------------------------------------------------------------ presets + catalog

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@cache
def _catalog() -> Catalog:
    return load_catalog()


@cache
def _scenarios() -> dict[str, Scenario]:
    return {s.id: s for s in load_scenarios()}


async def _no_emit(_: NegotiationEvent) -> None:
    return None


def _public_travelers(group: GroupRequest) -> list[dict[str, Any]]:
    """Each traveler as the UI may see them, via the shared privacy filter."""
    ctx = NegotiationContext(
        group=group,
        catalog=_catalog(),
        feasible=FeasibleSet(destinations={}),
        emit=_no_emit,
    )
    return [visible_profile(ctx, t.id, viewer_id="ui") for t in group.travelers]


@app.get("/api/scenarios")
async def scenarios() -> list[dict[str, Any]]:
    return [
        {
            "id": s.id,
            "title": s.title,
            "description": s.description,
            "nights_min": s.group.nights_min,
            "nights_max": s.group.nights_max,
            "travelers": _public_travelers(s.group),
        }
        for s in _scenarios().values()
    ]


@app.get("/api/catalog")
async def catalog() -> dict[str, Any]:
    return _catalog().model_dump(mode="json")


# ---------------------------------------------------------------- negotiation

NegotiateFn = Callable[..., Awaitable[NegotiationResult]]
_DONE = object()


def _negotiate_fn() -> NegotiateFn:
    if settings.fake_negotiate:

        async def fake(group: GroupRequest, catalog: Catalog, emit, **kw: Any):
            return await fake_negotiate(
                group, catalog, emit, step_s=settings.fake_step_s, **kw
            )

        return fake
    return negotiation.negotiate  # looked up per call, so tests can patch it


def _event(kind: str, rnd: int, payload: dict[str, Any]) -> NegotiationEvent:
    return NegotiationEvent(type=kind, round=rnd, payload=payload, ts=time.time())


def _sse_event(ev: NegotiationEvent) -> str:
    return f"data: {ev.model_dump_json()}\n\n"


def _log_run(scenario_id: str, payload: dict[str, Any]) -> None:
    usage = payload.get("usage") or []
    logger.info(
        "negotiate scenario=%s rounds=%s deadlock=%s wall_ms=%s calls=%d in=%d out=%d",
        scenario_id,
        payload.get("rounds"),
        payload.get("deadlock"),
        payload.get("wall_ms"),
        len(usage),
        sum(u.get("input_tokens", 0) for u in usage),
        sum(u.get("output_tokens", 0) for u in usage),
    )


async def _run(
    scenario_id: str, group: GroupRequest, queue: asyncio.Queue
) -> None:
    """Run one negotiation, pushing every event onto `queue`, then _DONE."""
    start = time.perf_counter()
    sent_final = False

    async def emit(ev: NegotiationEvent) -> None:
        nonlocal sent_final
        if ev.type == "final":
            sent_final = True
            _log_run(scenario_id, ev.payload)
        await queue.put(ev)

    try:
        catalog = _catalog()
        feasible = feasible_set(group, catalog)
        if feasible.is_empty:
            # Hard constraints already rule everything out: no model calls.
            result = NegotiationResult(
                itinerary=None, check=None, rounds=0, deadlock=True, verdicts=[],
                usage=[], wall_ms=round((time.perf_counter() - start) * 1000),
            )
            await emit(_event("final", 0, result.model_dump(mode="json")
                              | {"binding_constraint": feasible.binding_constraint}))
            return
        result = await _negotiate_fn()(group, catalog, emit)
        if not sent_final:
            await emit(_event("final", result.rounds, result.model_dump(mode="json")))
    except asyncio.CancelledError:
        raise
    except Exception as e:  # surfaced to the UI as an event, never a mid-stream 500
        logger.exception("negotiate failed for scenario=%s", scenario_id)
        await queue.put(_event("error", 0, {"message": f"{type(e).__name__}: {e}"}))
    finally:
        await queue.put(_DONE)


async def _negotiation_stream(scenario_id: str, group: GroupRequest) -> AsyncIterator[str]:
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(_run(scenario_id, group, queue))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.negotiate_timeout_s
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning("negotiate timed out for scenario=%s", scenario_id)
                yield _sse_event(_event("error", 0, {
                    "message": f"Timed out after {settings.negotiate_timeout_s:.0f} s."
                }))
                return
            try:
                item = await asyncio.wait_for(
                    queue.get(), timeout=min(settings.sse_keepalive_s, remaining)
                )
            except TimeoutError:
                if loop.time() < deadline:
                    yield ": keepalive\n\n"
                continue
            if item is _DONE:
                return
            yield _sse_event(item)
    finally:
        if not task.done():
            task.cancel()


@app.get("/api/negotiate")
async def negotiate_stream(scenario_id: str) -> StreamingResponse:
    scenario = _scenarios().get(scenario_id)
    if scenario is None:
        raise HTTPException(status_code=404, detail=f"unknown scenario {scenario_id!r}")
    return StreamingResponse(
        _negotiation_stream(scenario_id, scenario.group),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


# ------------------------------------------------------------------ model ping


def _build_ping_agent() -> Agent:
    return Agent(
        name="TripPinger",
        instructions="You suggest short trips. Answer concisely.",
        model=LitellmModel(model=settings.model, api_key="unused"),
        model_settings=ModelSettings(
            extra_args={
                "vertex_location": settings.vertex_location,
                "timeout": settings.model_timeout_s,
                "num_retries": settings.model_num_retries,
            }
        ),
        output_type=TripSuggestion,
    )


@app.get("/api/ping-model")
async def ping_model() -> PingModelResponse:
    agent = _build_ping_agent()
    start = time.perf_counter()
    result = await Runner.run(agent, "Suggest one weekend trip from NYC.")
    latency_ms = round((time.perf_counter() - start) * 1000)
    usage = result.context_wrapper.usage
    logger.info(
        "ping-model latency=%dms in=%d out=%d",
        latency_ms,
        usage.input_tokens,
        usage.output_tokens,
    )
    return PingModelResponse(
        suggestion=result.final_output_as(TripSuggestion, raise_if_incorrect_type=True),
        latency_ms=latency_ms,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
