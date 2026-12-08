"""FastAPI entrypoint: static page, presets, catalog, the negotiation SSE stream,
free-text intake, trip rooms, plus the SSE demo and Vertex Gemini ping."""

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import cache
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Runner
from agents.extensions.models.litellm_model import LitellmModel
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from catalog.catalog import load_catalog
from constraints.checker import feasible_set
from constraints.public_text import public_payload
from core.schemas import (
    Catalog,
    FeasibleSet,
    GroupRequest,
    IntakeResult,
    NegotiationEvent,
    NegotiationResult,
    Scenario,
    TravelerProfile,
)
from core.settings import configure_tracing, litellm_route, settings
from core.state import NegotiationContext, visible_profile
from devtools.fake_negotiate import fake_negotiate
from negotiator import negotiation
from negotiator.intake import MAX_TEXT_CHARS, parse_traveler
from observability.tracing import flush_before_response_ends, negotiation_trace
from presets.scenarios import load_scenarios
from rooms.store import Room, RoomError, RoomStore

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


configure_tracing(settings)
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
    # no-cache: browsers revalidate, so a new deploy shows up without a hard refresh.
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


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
                group, catalog, emit, step_s=settings.fake_step_s,
                stop_reason=settings.fake_stop_reason, **kw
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


# What the page says for each stop_reason when there is an itinerary to show.
_NO_AGREEMENT = "No full agreement, showing the fairest option checked."
STOP_MESSAGES: dict[str, tuple[str, str]] = {  # stop_reason -> (kind, message)
    "agreed": ("agreed", "Everyone agreed."),
    "no_improvement": ("partial", _NO_AGREEMENT),
    "max_rounds": ("partial", _NO_AGREEMENT),
    "time": ("partial", _NO_AGREEMENT),
    "error": ("error", "The agents had a problem, showing the best option found so far."),
    "fallback": ("fallback", (
        "The agents couldn't settle on a valid plan, so this is a basic valid plan "
        "built by code (not negotiated)."
    )),
}
INFEASIBLE_MESSAGE = "No trip is possible."
EMPTY_MESSAGES = {  # no itinerary, but the group was feasible
    "problem": "The agents had a problem before finding a valid trip. "
               "Please run it again.",
    "none": "The agents didn't find a trip that passes everyone's hard limits. "
            "Please run it again.",
}


def outcome(payload: dict[str, Any]) -> dict[str, str]:
    """{"kind", "message"} for a final payload, so the page never shows a blank
    result. kind: agreed | partial | error | fallback | infeasible | empty."""
    reason = payload.get("stop_reason")
    if reason == "infeasible" or payload.get("binding_constraint"):
        return {"kind": "infeasible", "message": INFEASIBLE_MESSAGE}
    if not payload.get("itinerary"):
        key = "problem" if reason in ("error", "fallback") else "none"
        return {"kind": "empty", "message": EMPTY_MESSAGES[key]}
    if reason not in STOP_MESSAGES:  # missing or new: fall back on deadlock
        reason = "max_rounds" if payload.get("deadlock") else "agreed"
    kind, message = STOP_MESSAGES[reason]
    return {"kind": kind, "message": message}


def _final_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Root-span output: what was decided and what it cost, no private values."""
    usage = payload.get("usage") or []
    it = payload.get("itinerary") or {}
    return {
        "destination_id": it.get("destination_id"),
        "lodging_id": it.get("lodging_id"),
        "start_date": it.get("start_date"),
        "nights": it.get("nights"),
        "rounds": payload.get("rounds"),
        "deadlock": payload.get("deadlock"),
        "stop_reason": payload.get("stop_reason"),
        "binding_constraint": payload.get("binding_constraint"),
        "model_calls": len(usage),
        "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
        "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
        "wall_ms": payload.get("wall_ms"),
    }


async def _run(
    scenario_id: str | None, group: GroupRequest, queue: asyncio.Queue
) -> None:
    """Run one negotiation, pushing every event onto `queue`, then _DONE.

    scenario_id is None for a custom group. Every event is scrubbed of private
    values before it is queued; the final one also carries trace_url when Langfuse
    is on.
    """
    start = time.perf_counter()
    sent_final = False
    label = scenario_id or "custom"
    catalog = _catalog()

    try:
        # Only preset traces are public (graders open them without an account);
        # custom groups carry real people's private fields and stay private.
        public = scenario_id is not None and scenario_id in _scenarios()
        async with negotiation_trace(scenario_id, public=public) as trace:

            async def emit(ev: NegotiationEvent) -> None:
                nonlocal sent_final
                payload = public_payload(ev.type, ev.payload, group, catalog)
                if ev.type == "final":
                    sent_final = True
                    payload = payload | {"outcome": outcome(payload)}
                    if trace.url:
                        payload = payload | {"trace_url": trace.url}
                    _log_run(label, payload)
                    trace.set_output(_final_summary(payload))
                if payload is not ev.payload:
                    ev = ev.model_copy(update={"payload": payload})
                await queue.put(ev)

            try:
                feasible = feasible_set(group, catalog)
                if feasible.is_empty:
                    # Hard constraints rule everything out: no model calls. An
                    # infeasible group is not a deadlock: nothing was negotiated.
                    result = NegotiationResult(
                        itinerary=None, check=None, rounds=0, deadlock=False,
                        verdicts=[], usage=[],
                        wall_ms=round((time.perf_counter() - start) * 1000),
                    )
                    await emit(_event("final", 0, result.model_dump(mode="json")
                                      | {"binding_constraint": feasible.binding_constraint,
                                         "stop_reason": "infeasible"}))
                    return
                result = await _negotiate_fn()(group, catalog, emit)
                if not sent_final:
                    await emit(_event("final", result.rounds, result.model_dump(mode="json")))
            except asyncio.CancelledError:
                raise
            except Exception as e:  # surfaced to the UI as an event, never a mid-stream 500
                # The exception text can quote private values (a checker detail, a
                # model output), so the browser and the trace get only its class name.
                logger.exception("negotiate failed for scenario=%s", label)
                trace.set_output({"error": type(e).__name__})
                await queue.put(_event("error", 0, {
                    "message": f"The negotiation failed on the server ({type(e).__name__}). "
                               "Please run it again."
                }))
    finally:
        # Before the stream closes: Cloud Run may drop spans sent after the response.
        await flush_before_response_ends()
        await queue.put(_DONE)


async def _negotiation_stream(
    scenario_id: str | None, group: GroupRequest
) -> AsyncIterator[str]:
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(_run(scenario_id, group, queue))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.negotiate_timeout_s
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning("negotiate timed out for scenario=%s", scenario_id or "custom")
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


@app.post("/api/negotiate")
async def negotiate_custom(group: GroupRequest) -> StreamingResponse:
    """Custom group: the GroupRequest comes in the JSON body, never in the URL, so
    budgets and dealbreakers stay out of request logs. Same SSE events as GET."""
    return StreamingResponse(
        _negotiation_stream(None, group),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


# ----------------------------------------------------------------- trip rooms
# One group, each traveler on their own device. Tokens travel in headers, never in
# URLs, so they stay out of request logs (like custom-group bodies above).

rooms = RoomStore()


class RoomCreate(BaseModel):
    nights_min: int = 2
    nights_max: int = 4


def _room(room_id: str) -> Room:
    room = rooms.get(room_id)
    if room is None:
        raise HTTPException(status_code=404, detail="This trip room doesn't exist or has expired.")
    return room


def _room_view(room: Room, host: str | None, member: str | None) -> dict[str, Any]:
    me = room.member(member)
    return room.public() | {"is_host": room.is_host(host), "you": me.profile.id if me else None}


@app.post("/api/rooms")
async def create_room(req: RoomCreate) -> dict[str, Any]:
    try:
        room = rooms.create(req.nights_min, req.nights_max)
    except RoomError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    logger.info("room created id=%s", room.id)
    return {"room_id": room.id, "host_token": room.host_token}


@app.get("/api/rooms/{room_id}")
async def get_room(
    room_id: str,
    x_host_token: str | None = Header(default=None),
    x_member_token: str | None = Header(default=None),
) -> dict[str, Any]:
    return _room_view(_room(room_id), x_host_token, x_member_token)


@app.get("/api/rooms/{room_id}/me")
async def get_my_profile(
    room_id: str, x_member_token: str | None = Header(default=None)
) -> dict[str, Any]:
    """Your own saved profile (private fields included), for reloading the page."""
    me = _room(room_id).member(x_member_token)
    if me is None:
        raise HTTPException(status_code=404, detail="You haven't joined this room yet.")
    return me.profile.model_dump(mode="json")


@app.put("/api/rooms/{room_id}/me")
async def save_my_profile(
    room_id: str,
    profile: TravelerProfile,
    x_member_token: str | None = Header(default=None),
) -> dict[str, Any]:
    """Join, or update your own profile. The body's id is ignored."""
    room = _room(room_id)
    try:
        member = room.save_member(x_member_token, profile)
    except RoomError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    logger.info("room %s: %d travelers", room.id, len(room.members))
    return {"member_token": member.token, "traveler_id": member.profile.id}


@app.delete("/api/rooms/{room_id}/me")
async def leave_room(room_id: str, x_member_token: str | None = Header(default=None)) -> dict:
    room = _room(room_id)
    me = room.member(x_member_token)
    if me is None:
        raise HTTPException(status_code=404, detail="You haven't joined this room.")
    try:
        room.remove_traveler(me.profile.id)
    except RoomError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    return {"ok": True}


@app.delete("/api/rooms/{room_id}/travelers/{traveler_id}")
async def remove_traveler(
    room_id: str, traveler_id: str, x_host_token: str | None = Header(default=None)
) -> dict:
    room = _room(room_id)
    if not room.is_host(x_host_token):
        raise HTTPException(status_code=403, detail="Only the host can remove travelers.")
    try:
        found = room.remove_traveler(traveler_id)
    except RoomError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    if not found:
        raise HTTPException(status_code=404, detail="No such traveler in this room.")
    return {"ok": True}


async def _room_run(room: Room, group: GroupRequest) -> None:
    """Run the negotiation once and publish every (already scrubbed) event to the
    room. Runs on its own, so viewers can come and go without stopping it."""
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(_run(None, group, queue))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + settings.negotiate_timeout_s
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning("room %s negotiate timed out", room.id)
                room.publish(_sse_event(_event("error", 0, {
                    "message": f"Timed out after {settings.negotiate_timeout_s:.0f} s."
                })))
                return
            try:
                item = await asyncio.wait_for(queue.get(), timeout=remaining)
            except TimeoutError:
                continue
            if item is _DONE:
                return
            room.publish(_sse_event(item))
    finally:
        if not task.done():
            task.cancel()
        room.finish_run()


@app.post("/api/rooms/{room_id}/run")
async def run_room(room_id: str, x_host_token: str | None = Header(default=None)) -> dict:
    room = _room(room_id)
    if not room.is_host(x_host_token):
        raise HTTPException(status_code=403, detail="Only the host can start the negotiation.")
    try:
        group = room.group() if len(room.members) >= 2 else None
        run_id = room.start_run()
    except (RoomError, ValueError) as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    room.task = asyncio.create_task(_room_run(room, group))
    logger.info("room %s run %d started with %d travelers", room.id, run_id, len(room.members))
    return {"run_id": run_id}


async def _room_stream(room: Room) -> AsyncIterator[str]:
    """Everything the latest run has sent so far, then live events until it ends."""
    backlog = list(room.events)
    queue: asyncio.Queue | None = None
    if room.status == "running":
        queue = asyncio.Queue()
        room.listeners.add(queue)  # no await since the snapshot: nothing is missed
    try:
        for line in backlog:
            yield line
        while queue is not None:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=settings.sse_keepalive_s)
            except TimeoutError:
                yield ": keepalive\n\n"
                continue
            if item is None:
                return
            yield item
    finally:
        if queue is not None:
            room.listeners.discard(queue)


@app.get("/api/rooms/{room_id}/stream")
async def room_stream(room_id: str) -> StreamingResponse:
    room = _room(room_id)
    if room.run_id == 0:
        raise HTTPException(status_code=409, detail="The negotiation hasn't started yet.")
    return StreamingResponse(_room_stream(room), media_type="text/event-stream",
                             headers=SSE_HEADERS)


# --------------------------------------------------------------------- intake


class IntakeRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


@app.post("/api/intake")
async def intake(req: IntakeRequest) -> IntakeResult:
    """One traveler's free text -> a parsed profile, or questions to answer first."""
    try:
        return await parse_traveler(req.name, req.text)
    except Exception as e:  # model/API failure: the text itself is never logged
        logger.exception("intake call failed")
        raise HTTPException(status_code=502, detail="The intake model call failed.") from e
    finally:
        await flush_before_response_ends()


# ------------------------------------------------------------------ model ping


def _build_ping_agent() -> Agent:
    return Agent(
        name="TripPinger",
        instructions="You suggest short trips. Answer concisely.",
        model=LitellmModel(model=litellm_route(settings.model)[0], api_key="unused"),
        model_settings=ModelSettings(
            extra_args={
                "custom_llm_provider": litellm_route(settings.model)[1],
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
