"""Tests for the FastAPI app, presets and the fake negotiate. No model calls."""

import asyncio
import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from catalog.catalog import load_catalog
from constraints.checker import check_itinerary, feasible_set
from core.schemas import Itinerary, NegotiationEvent, NegotiationResult
from devtools.fake_negotiate import fake_negotiate
from negotiator import negotiation
from presets.scenarios import load_scenarios

PRIVATE_KEYS = {
    "budget_max_usd", "dealbreaker_tags", "dealbreaker_destination_ids",
    "persona", "private_fields",
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(app_module.app)


@pytest.fixture
def fast(monkeypatch: pytest.MonkeyPatch):
    """Patch settings; returns a setter for overrides."""

    def set_(**kw: object) -> None:
        new = dataclasses.replace(app_module.settings, **kw)
        monkeypatch.setattr(app_module, "settings", new)

    set_(fake_negotiate=True, fake_step_s=0.0)
    return set_


def _stream(client: TestClient, scenario_id: str) -> tuple[list[dict], list[str]]:
    """Return (parsed data events, raw comment lines)."""
    events, comments = [], []
    with client.stream("GET", f"/api/negotiate?scenario_id={scenario_id}") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        assert r.headers["x-accel-buffering"] == "no"
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
            elif line.startswith(":"):
                comments.append(line)
    return events, comments


# ------------------------------------------------------------------ presets


def test_scenario_files_validate() -> None:
    scenarios = load_scenarios()
    assert [s.id for s in scenarios] == ["easy", "conflict", "impossible"]
    sizes = {s.id: len(s.group.travelers) for s in scenarios}
    assert sizes == {"easy": 3, "conflict": 4, "impossible": 3}


def test_feasibility_of_presets() -> None:
    cat = load_catalog()
    by_id = {s.id: s for s in load_scenarios()}
    assert not feasible_set(by_id["easy"].group, cat).is_empty
    conflict = feasible_set(by_id["conflict"].group, cat)
    assert not conflict.is_empty
    assert "san-juan" not in conflict.destinations  # tight budget rules out the beach
    lodgings = {x for fd in conflict.destinations.values() for x in fd.lodging_ids}
    # Transport + lodging share for 3 nights is over Sam's budget (740 and 668 > 650):
    # never sent to the mediator. new-orleans-cottage is 503, so it stays.
    assert not {"asheville-spa-inn", "new-orleans-garden-hotel"} & lodgings
    assert {"asheville-mountain-cabin", "new-orleans-cottage", "philadelphia-inn"} <= lodgings
    impossible = feasible_set(by_id["impossible"].group, cat)
    assert impossible.is_empty
    assert impossible.binding_constraint == (
        "Dates: Ava (Mar 1–5) and Cleo (Mar 20–24) don't overlap"
    )


# ------------------------------------------------------------- /api/scenarios


def test_scenarios_endpoint_hides_private_fields(client: TestClient) -> None:
    r = client.get("/api/scenarios")
    assert r.status_code == 200
    body = r.json()
    assert [s["id"] for s in body] == ["easy", "conflict", "impossible"]
    raw = r.text
    for s, scenario in zip(body, load_scenarios(), strict=True):
        assert len(s["travelers"]) == len(scenario.group.travelers)
        for view in s["travelers"]:
            assert not PRIVATE_KEYS & set(view), view
        for t in scenario.group.travelers:
            assert str(t.budget_max_usd) not in raw
            for d in t.dealbreaker_destination_ids:
                assert d not in raw
    # Sam's nightlife dealbreaker must not reach the browser in any form.
    assert "nightlife" not in raw


def test_catalog_endpoint(client: TestClient) -> None:
    body = client.get("/api/catalog").json()
    assert len(body["destinations"]) == 8
    assert {"lodgings", "activities"} <= set(body)


def test_index_and_demo_still_work(client: TestClient, fast) -> None:
    fast(demo_event_count=2, demo_interval_s=0.0)
    assert "Group Trip Negotiator" in client.get("/").text
    assert client.get("/api/health").json() == {"ok": True}
    with client.stream("GET", "/api/demo-stream") as r:
        assert "done" in "".join(r.iter_lines())


# ------------------------------------------------------------- /api/negotiate


@pytest.mark.parametrize("scenario_id", ["easy", "conflict"])
def test_negotiate_fake_streams_to_final(client: TestClient, fast, scenario_id: str) -> None:
    events, _ = _stream(client, scenario_id)
    types = [e["type"] for e in events]
    n = len(load_scenarios()[0 if scenario_id == "easy" else 1].group.travelers)
    assert types == ["round_start", "proposal", *["verdict"] * n, "critic", "final"]
    for e in events:
        NegotiationEvent.model_validate(e)
    final = events[-1]["payload"]
    assert final["itinerary"] is not None and final["deadlock"] is False
    assert final["check"]["ok"] is True
    assert len(events[1]["payload"]["options"]) == 2


def test_impossible_stops_without_calling_negotiate(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False)

    async def boom(*a, **k):
        raise AssertionError("negotiate must not be called")

    monkeypatch.setattr(negotiation, "negotiate", boom)
    events, _ = _stream(client, "impossible")
    assert [e["type"] for e in events] == ["final"]
    p = events[0]["payload"]
    # Infeasible is not a deadlock: nothing was negotiated.
    assert p["itinerary"] is None and p["deadlock"] is False and p["usage"] == []
    assert p["stop_reason"] == "infeasible"
    assert p["binding_constraint"].startswith("Dates: Ava")
    assert "trace_url" not in p  # Langfuse is off in tests


def test_exception_becomes_error_event(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False)

    async def broken(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(negotiation, "negotiate", broken)
    events, _ = _stream(client, "easy")
    assert [e["type"] for e in events] == ["error"]
    message = events[0]["payload"]["message"]
    # Only the class name: the exception text could quote private values.
    assert "RuntimeError" in message and "model exploded" not in message


def test_timeout_and_keepalive(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False, negotiate_timeout_s=0.5, sse_keepalive_s=0.1)

    async def slow(*a, **k):
        await asyncio.sleep(10)

    monkeypatch.setattr(negotiation, "negotiate", slow)
    events, comments = _stream(client, "easy")
    assert ": keepalive" in comments
    assert [e["type"] for e in events] == ["error"]
    assert "Timed out" in events[0]["payload"]["message"]


def test_final_added_when_negotiate_does_not_emit_one(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False)

    async def quiet(group, catalog, emit, **k):
        return await fake_negotiate(group, catalog, _drop_final(emit), step_s=0)

    monkeypatch.setattr(negotiation, "negotiate", quiet)
    events, _ = _stream(client, "easy")
    assert events[-1]["type"] == "final"
    assert sum(e["type"] == "final" for e in events) == 1


def _drop_final(emit):
    async def wrapped(ev: NegotiationEvent) -> None:
        if ev.type != "final":
            await emit(ev)

    return wrapped


def test_unknown_scenario_404(client: TestClient) -> None:
    assert client.get("/api/negotiate?scenario_id=nope").status_code == 404


def test_fake_options_pass_checker() -> None:
    cat = load_catalog()
    for s in load_scenarios()[:2]:
        seen: list[NegotiationEvent] = []

        async def emit(ev: NegotiationEvent) -> None:
            seen.append(ev)

        result = asyncio.run(fake_negotiate(s.group, cat, emit, step_s=0))
        proposal = next(e for e in seen if e.type == "proposal")
        for opt in proposal.payload["options"]:
            assert check_itinerary(Itinerary.model_validate(opt), s.group, cat).ok
        assert result.itinerary is not None


# ---------------------------------------------------------------- privacy in events


def _leaky_negotiate(group, catalog, emit, **k):
    """Emits what the real negotiator might: owner names and amounts in reasons."""
    over = Itinerary.model_validate({
        "destination_id": "chicago", "start_date": "2027-04-16", "nights": 4,
        "lodging_id": "chicago-gold-coast", "days": [], "rationale": "x",
    })
    check = check_itinerary(over, group, catalog)
    assert {v.kind for v in check.violations} == {"budget"}

    async def run():
        await emit(NegotiationEvent(type="proposal", round=1, ts=0, payload={
            "round": 1, "options": [],
            "rejected": [{"itinerary": over.model_dump(mode="json"),
                          "violations": ["over budget for Sam"]},
                         {"itinerary": {"bad": 1},
                          "violations": ["includes a hard no for Sam", "over Sam's budget"]}],
        }))
        await emit(NegotiationEvent(type="critic", round=1, ts=0, payload={
            "check": check.model_dump(mode="json"), "fairness_score": None,
            "verdict": "revise", "feedback": ["Option 1 is over budget for Sam",
                                              "dates don't fit Theo"],
        }))
        return await fake_negotiate(group, catalog, emit, step_s=0)

    return run()


def test_events_hide_budget_and_dealbreaker_owners(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False)
    monkeypatch.setattr(negotiation, "negotiate", _leaky_negotiate)
    with client.stream("GET", "/api/negotiate?scenario_id=conflict") as r:
        raw = "".join(r.iter_lines())
    events = [json.loads(x) for x in raw.split("data: ")[1:]]
    proposal = next(e for e in events if e["type"] == "proposal")
    assert proposal["payload"]["rejected"][0]["violations"] == ["over one traveler's budget"]
    assert proposal["payload"]["rejected"][1]["violations"] == [
        "conflicts with someone's dealbreaker", "over one traveler's budget",
    ]
    critic = next(e for e in events if e["type"] == "critic")
    assert critic["payload"]["feedback"] == [
        "Option 1 is over one traveler's budget", "dates don't fit Theo",
    ]
    for v in critic["payload"]["check"]["violations"]:
        assert v["traveler_id"] is None and v["detail"] == "over one traveler's budget"
    assert "Sam" not in raw.replace('"name": "Sam"', "")
    for t in load_scenarios()[1].group.travelers:
        assert f"${t.budget_max_usd}" not in raw and f"{t.name}'s budget" not in raw


def test_index_is_not_cached(client: TestClient) -> None:
    assert client.get("/").headers["cache-control"] == "no-cache"


# ------------------------------------------------------------------- tracing


def test_final_carries_trace_url_and_summary(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    from observability.tracing import RunTrace

    seen: dict = {}

    class Span:
        def update(self, **kw):
            seen.update(kw)

    @asynccontextmanager
    async def fake_trace(scenario_id, *, public=False):
        seen["input"] = scenario_id
        seen["public"] = public
        yield RunTrace(url="https://langfuse.example/trace/abc", _span=Span())

    monkeypatch.setattr(app_module, "negotiation_trace", fake_trace)
    events, _ = _stream(client, "easy")
    final = events[-1]["payload"]
    assert final["trace_url"] == "https://langfuse.example/trace/abc"
    assert seen["input"] == "easy"
    assert seen["public"] is True  # presets are public so graders can open the trace
    out = seen["output"]
    assert out["destination_id"] == final["itinerary"]["destination_id"]
    assert out["model_calls"] == len(final["usage"]) and out["deadlock"] is False


def test_custom_group_trace_is_not_public(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    from observability.tracing import RunTrace

    seen: dict = {}

    @asynccontextmanager
    async def fake_trace(scenario_id, *, public=False):
        seen.update(input=scenario_id, public=public)
        yield RunTrace()

    monkeypatch.setattr(app_module, "negotiation_trace", fake_trace)
    body = load_scenarios()[0].group.model_dump(mode="json")
    with client.stream("POST", "/api/negotiate", json=body) as r:
        assert "final" in "".join(r.iter_lines())
    assert seen == {"input": None, "public": False}


# ------------------------------------------------------------- stop reasons

NO_AGREEMENT = "No full agreement, showing the fairest option checked."


@pytest.mark.parametrize(("reason", "kind", "message"), [
    ("agreed", "agreed", "Everyone agreed."),
    ("no_improvement", "partial", NO_AGREEMENT),
    ("max_rounds", "partial", NO_AGREEMENT),
    ("time", "partial", NO_AGREEMENT),
    ("error", "error", "The agents had a problem, showing the best option found so far."),
    ("fallback", "fallback",
     "The agents couldn't settle on a valid plan, so this is a basic valid plan built "
     "by code (not negotiated)."),
])
def test_each_stop_reason_gets_its_message(
    client: TestClient, fast, reason: str, kind: str, message: str
) -> None:
    fast(fake_stop_reason=reason)
    events, _ = _stream(client, "conflict")
    final = events[-1]["payload"]
    assert events[-1]["type"] == "final"
    assert final["stop_reason"] == reason
    assert final["deadlock"] is (reason != "agreed")
    assert final["itinerary"] is not None
    assert final["outcome"] == {"kind": kind, "message": message}


def test_infeasible_keeps_no_trip_message(client: TestClient, fast) -> None:
    events, _ = _stream(client, "impossible")
    p = events[-1]["payload"]
    assert p["outcome"] == {"kind": "infeasible", "message": "No trip is possible."}
    assert p["binding_constraint"]  # shown under the message


def _final_only(payload: dict):
    """A negotiate() that emits just one final event with `payload`."""

    async def negotiate(group, catalog, emit, **k):
        result = NegotiationResult(itinerary=None, check=None, rounds=2, deadlock=True,
                                   verdicts=[], usage=[], wall_ms=1)
        await emit(NegotiationEvent(type="final", round=2, ts=0,
                                    payload=result.model_dump(mode="json") | payload))
        return result

    return negotiate


@pytest.mark.parametrize(("reason", "words"), [
    ("max_rounds", "didn't find a trip"),
    ("no_improvement", "didn't find a trip"),
    ("error", "had a problem"),
    ("fallback", "had a problem"),
    (None, "didn't find a trip"),
])
def test_final_without_itinerary_is_never_blank(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch, reason, words: str
) -> None:
    fast(fake_negotiate=False)
    monkeypatch.setattr(negotiation, "negotiate",
                        _final_only({} if reason is None else {"stop_reason": reason}))
    events, _ = _stream(client, "easy")
    o = events[-1]["payload"]["outcome"]
    assert o["kind"] == "empty" and words in o["message"]
    assert "run it again" in o["message"]


@pytest.mark.parametrize(("payload", "kind"), [
    ({"itinerary": {"x": 1}, "deadlock": False}, "agreed"),  # stop_reason missing
    ({"itinerary": {"x": 1}, "deadlock": True}, "partial"),
    ({"itinerary": {"x": 1}, "deadlock": True, "stop_reason": "something_new"}, "partial"),
    ({"itinerary": None, "binding_constraint": "Dates: ..."}, "infeasible"),
])
def test_outcome_falls_back_on_deadlock(payload: dict, kind: str) -> None:
    assert app_module.outcome(payload)["kind"] == kind


def test_page_renders_the_outcome_banner(client: TestClient) -> None:
    html = client.get("/").text
    assert "r.outcome" in html and "data-outcome" in html
    assert "Deadlock after" not in html  # old blank-ish no-itinerary text is gone
