"""Intake agent, /api/intake, the custom-group POST stream, and the gold set file.
No real model calls: Runner.run is monkeypatched."""

import asyncio
import json
import re
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents.exceptions import ModelBehaviorError
from fastapi.testclient import TestClient

import app as app_module
from core.schemas import IntakeResult, ParsedTraveler
from evals.intake_eval import expected_fields, load_gold, score_item
from negotiator import intake
from presets.scenarios import load_scenarios

TODAY = date(2026, 12, 3)


def _fake_runner(monkeypatch, output=None, exc=None, seen=None):
    async def run(agent, text, **kw):
        if seen is not None:
            seen.update(instructions=agent.instructions, text=text, output_type=agent.output_type)
        if exc:
            raise exc
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        return SimpleNamespace(
            final_output_as=lambda cls, raise_if_incorrect_type=False: output,
            context_wrapper=SimpleNamespace(usage=usage),
        )

    monkeypatch.setattr(intake.Runner, "run", run)


def _parsed(**kw) -> ParsedTraveler:
    base = {"name": "Model", "budget_max_usd": 800, "available_start": date(2027, 3, 1),
            "available_end": date(2027, 3, 7)}
    return ParsedTraveler(**(base | kw))


def test_no_budget_returns_questions(monkeypatch) -> None:
    q = IntakeResult(questions=["What is your maximum budget?"])
    seen: dict = {}
    _fake_runner(monkeypatch, output=q, seen=seen)
    r = asyncio.run(intake.parse_traveler("Isla", "Beach trip, free the last week of April.",
                                          today=TODAY))
    assert r.parsed is None and r.questions == ["What is your maximum budget?"]
    assert "Today is 2026-12-03" in seen["instructions"]
    assert seen["output_type"] is IntakeResult


def test_invented_budget_is_refused(monkeypatch) -> None:
    # The model "parsed" a budget, but the text has no number in it at all.
    _fake_runner(monkeypatch, output=IntakeResult(parsed=_parsed()))
    r = asyncio.run(intake.parse_traveler("Isla", "Beach trip, free the last week of April.",
                                          today=TODAY))
    assert r.parsed is None and r.questions == [intake.NO_BUDGET_QUESTION]


def test_parsed_is_cleaned(monkeypatch) -> None:
    out = IntakeResult(parsed=_parsed(dealbreaker_destination_ids=["chicago", "atlantis"]))
    _fake_runner(monkeypatch, output=out)
    r = asyncio.run(intake.parse_traveler("Dana", "$800 max, March 1-7, not Chicago", today=TODAY))
    assert r.parsed.name == "Dana"  # the given name wins over the model's
    assert r.parsed.dealbreaker_destination_ids == ["chicago"]  # unknown ids dropped


@pytest.mark.parametrize("exc", [ModelBehaviorError("bad json"), TimeoutError()])
def test_model_failures_become_a_question(monkeypatch, exc) -> None:
    _fake_runner(monkeypatch, exc=exc)
    r = asyncio.run(intake.parse_traveler("Dana", "$800, March 1-7", today=TODAY))
    assert r.parsed is None and r.questions == [intake.RETRY_QUESTION]


def test_empty_text_asks_without_model(monkeypatch) -> None:
    _fake_runner(monkeypatch, exc=AssertionError("must not call the model"))
    assert asyncio.run(intake.parse_traveler("Dana", "   ")).questions


# ---------------------------------------------------------------- endpoints


@pytest.fixture
def client() -> TestClient:
    return TestClient(app_module.app)


def test_intake_endpoint(client, monkeypatch) -> None:
    _fake_runner(monkeypatch, output=IntakeResult(parsed=_parsed()))
    r = client.post("/api/intake", json={"name": "Dana", "text": "$800 max, March 1-7"})
    assert r.status_code == 200
    assert r.json()["parsed"]["budget_max_usd"] == 800
    assert client.post("/api/intake", json={"name": "", "text": "x"}).status_code == 422


def _custom_group() -> dict:
    group = load_scenarios()[0].group.model_dump(mode="json")  # "easy", as a custom body
    return group


def test_post_negotiate_streams_to_final(client, monkeypatch) -> None:
    import dataclasses

    monkeypatch.setattr(app_module, "settings", dataclasses.replace(
        app_module.settings, fake_negotiate=True, fake_step_s=0.0))
    with client.stream("POST", "/api/negotiate", json=_custom_group()) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_lines())
    events = [json.loads(x) for x in raw.split("data: ")[1:]]
    assert events[0]["type"] == "round_start" and events[-1]["type"] == "final"
    assert events[-1]["payload"]["itinerary"] is not None
    for t in load_scenarios()[0].group.travelers:
        assert f'"budget_max_usd": {t.budget_max_usd}' not in raw


def test_post_negotiate_rejects_bad_group(client) -> None:
    bad = _custom_group() | {"nights_min": 5, "nights_max": 2}
    assert client.post("/api/negotiate", json=bad).status_code == 422


def test_custom_requests_never_use_a_query_string() -> None:
    page = (Path(app_module.STATIC_DIR) / "index.html").read_text()
    calls = re.findall(
        r'(?:fetch\(|startRun\(\s*\w+\s*,)\s*([`"\'])(/api/(?:intake|negotiate)[^`"\']*)\1\s*,\s*\{([^}]*)',
        page,
    )
    by_url = {(url, "POST" in opts) for _, url, opts in calls}
    # Intake and the custom run are POSTs to bare paths: the body carries the data.
    assert ("/api/intake", True) in by_url
    assert ("/api/negotiate", True) in by_url
    assert not [u for u, post in by_url if post and "?" in u]
    # The only query-string negotiate call is the preset one, which sends just an id.
    assert re.findall(r"/api/negotiate\?(\w+)=", page) == ["scenario_id"]


# ------------------------------------------------------------------ gold set


def test_gold_set_shape() -> None:
    gold = load_gold()
    assert len(gold) == 18 and len({g["id"] for g in gold}) == 18
    asks = [g for g in gold if g["expect"].get("questions")]
    assert 3 <= len(asks) <= 6
    texts = " ".join(g["text"] for g in gold).lower()
    for phrase in ("$800 max", "no more than 800 bucks", "next month", "can't stand",
                   "not really into", "absolutely no"):
        assert phrase in texts
    for g in gold:
        if not g["expect"].get("questions"):
            ParsedTraveler(name=g["name"], **expected_fields(g["expect"]))  # valid profile


def test_score_item() -> None:
    item = {"expect": {"budget_max_usd": 800, "available_start": "2027-03-01",
                       "available_end": "2027-03-07", "must_do_tags": ["food", "art"]}}
    good = IntakeResult(parsed=_parsed(must_do_tags=["art", "food"]))
    assert all(score_item(item, good).values())
    off = score_item(item, IntakeResult(parsed=_parsed(budget_max_usd=900)))
    assert off["budget_max_usd"] is False and off["must_do_tags"] is False
    assert score_item(item, IntakeResult(questions=["?"]))["outcome"] is False
    assert score_item({"expect": {"questions": True}}, IntakeResult(questions=["?"])) == {
        "outcome": True}
