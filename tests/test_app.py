"""Tests for the FastAPI app, presets and the fake negotiate. No model calls."""

import asyncio
import dataclasses
import json

import pytest
from fastapi.testclient import TestClient

import app as app_module
from catalog.catalog import load_catalog
from constraints.checker import check_itinerary, feasible_set
from core.schemas import Itinerary, NegotiationEvent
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
    assert len(body["destinations"]) == 5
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
    assert p["deadlock"] is True and p["usage"] == []
    assert p["binding_constraint"].startswith("Dates: Ava")


def test_exception_becomes_error_event(
    client: TestClient, fast, monkeypatch: pytest.MonkeyPatch
) -> None:
    fast(fake_negotiate=False)

    async def broken(*a, **k):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(negotiation, "negotiate", broken)
    events, _ = _stream(client, "easy")
    assert [e["type"] for e in events] == ["error"]
    assert "model exploded" in events[0]["payload"]["message"]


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
