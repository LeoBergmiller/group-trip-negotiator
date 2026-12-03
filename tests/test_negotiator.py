"""Negotiator tests: prompt privacy, feasible-set scoping and the loop. No model calls.

The checker is replaced with simple fakes so these tests do not depend on its
implementation.
"""

from __future__ import annotations

import asyncio
import functools
import json
from datetime import date
from types import SimpleNamespace

import pytest
from agents import Runner, RunContextWrapper

from catalog.catalog import STUB_CATALOG, load_catalog
from constraints import checker
from core.schemas import (
    CheckResult,
    CostBreakdown,
    DayPlan,
    FeasibleDestination,
    FeasibleSet,
    GroupRequest,
    Itinerary,
    NegotiationEvent,
    OptionScore,
    Proposal,
    StayWindow,
    Tag,
    TravelerProfile,
    TravelerVerdict,
    Violation,
)
from core.state import NegotiationContext
from negotiator.mediator import make_mediator_agent, mediator_instructions
from negotiator.negotiation import negotiate
from negotiator.traveler import make_traveler_agent, traveler_instructions

CATALOG = load_catalog(str(STUB_CATALOG))


def sync(fn):
    """Run an async test with asyncio.run (no pytest-asyncio dependency)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper

# Distinctive private values that cannot appear in the catalog or in dates.
PRIVATE = {
    "ana": {"budget": 1777, "dest": "atlantis-ana"},
    "ben": {"budget": 2333, "dest": "lemuria-ben"},
    "cat": {"budget": 1913, "dest": "mu-cat"},
}


def _traveler(tid: str, **kw: object) -> TravelerProfile:
    base = {
        "id": tid,
        "name": tid.title(),
        "budget_max_usd": PRIVATE[tid]["budget"],
        "available_start": date(2027, 3, 1),
        "available_end": date(2027, 3, 10),
        "dealbreaker_tags": [Tag.SPORTS],
        "dealbreaker_destination_ids": [PRIVATE[tid]["dest"]],
        "soft_preferences": f"{tid}-secret-soft-pref",
    }
    return TravelerProfile(**(base | kw))


def _group() -> GroupRequest:
    return GroupRequest(
        travelers=[
            _traveler("ana", must_do_tags=[Tag.BEACH], persona="assertive"),
            _traveler("ben", must_do_tags=[Tag.MUSEUMS]),
            _traveler("cat", must_do_tags=[Tag.FOOD]),
        ],
        nights_min=2,
        nights_max=3,
    )


def _feasible() -> FeasibleSet:
    windows = [StayWindow(start_date=date(2027, 3, d), nights=3) for d in (1, 2, 3, 5)]
    return FeasibleSet(
        destinations={
            "montreal": FeasibleDestination(
                lodging_ids=["montreal-apartment"],
                activity_ids=["montreal-fine-arts", "montreal-food-tour"],
                windows=windows,
            )
        }
    )


def _montreal() -> Itinerary:
    return Itinerary(
        destination_id="montreal",
        start_date=date(2027, 3, 2),
        nights=3,
        lodging_id="montreal-apartment",
        days=[DayPlan(day_index=1, activity_ids=["montreal-fine-arts", "montreal-food-tour"])],
        rationale="museums and food",
    )


def _miami() -> Itinerary:
    return Itinerary(
        destination_id="miami",
        start_date=date(2027, 3, 2),
        nights=3,
        lodging_id="miami-hotel",
        days=[DayPlan(day_index=0, activity_ids=["miami-beach-day"])],
        rationale="beach",
    )


async def _noop_emit(_: NegotiationEvent) -> None:
    return None


def _ctx(**kw: object) -> NegotiationContext:
    return NegotiationContext(
        group=_group(), catalog=CATALOG, feasible=_feasible(), emit=_noop_emit, **kw
    )


def _fake_cost_for(it, traveler, catalog, group_size) -> CostBreakdown:
    return CostBreakdown(transport=260, lodging_share=150, activities=100, total=510)


def _fake_check(it: Itinerary, group: GroupRequest, catalog) -> CheckResult:
    costs = {t.id: _fake_cost_for(it, t, catalog, 3) for t in group.travelers}
    if it.destination_id == "miami":
        # Details deliberately contain private values; they must never leak.
        violations = [
            Violation(kind="budget", traveler_id="cat", detail="total 2100 > budget 1913"),
            Violation(
                kind="dealbreaker", traveler_id="ben", detail="lemuria-ben is a hard no"
            ),
        ]
        return CheckResult(ok=False, violations=violations, cost_per_traveler=costs)
    return CheckResult(ok=True, violations=[], cost_per_traveler=costs)


@pytest.fixture(autouse=True)
def fake_checker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(checker, "cost_for", _fake_cost_for)
    monkeypatch.setattr(checker, "check_itinerary", _fake_check)
    monkeypatch.setattr(checker, "feasible_set", lambda group, catalog: _feasible())


def _private_strings(tid: str) -> list[str]:
    return [str(PRIVATE[tid]["budget"]), PRIVATE[tid]["dest"]]


# --------------------------------------------------------------- traveler


def test_traveler_instructions_only_own_private_values() -> None:
    ctx = _ctx(round=2, proposals=[Proposal(round=2, options=[_montreal()])])
    text = traveler_instructions(ctx, "ana")
    for s in _private_strings("ana"):
        assert s in text
    assert "ana-secret-soft-pref" in text
    for other in ("ben", "cat"):
        for s in _private_strings(other):
            assert s not in text
        assert f"{other}-secret-soft-pref" not in text
        assert other.title() not in text
    # Proposal rendered with names, dates, days and this traveler's cost.
    assert "Montreal" in text and "Museum of Fine Arts" in text
    assert "2027-03-02" in text and "Day 1" in text and "$510" in text
    assert "round 2" in text
    assert "rarely concede" in text  # ana is assertive


def test_traveler_persona_neutral() -> None:
    text = traveler_instructions(_ctx(round=1), "ben")
    assert "willing to trade" in text and "rarely concede" not in text


# --------------------------------------------------------------- mediator


def _mediator_ctx() -> NegotiationContext:
    verdicts = [
        TravelerVerdict(
            traveler_id=tid,
            scores=[OptionScore(option_index=0, score=s, objections=[f"{tid} obj"])],
            concessions=[f"{tid} concedes"],
        )
        for tid, s in (("ana", 3), ("ben", 8), ("cat", 6))
    ]
    return _ctx(
        round=2,
        proposals=[Proposal(round=1, options=[_montreal()])],
        verdicts=[verdicts],
    )


def test_mediator_instructions_hide_private_fields_and_persona() -> None:
    rejected = [(_miami(), _fake_check(_miami(), _group(), CATALOG).violations)]
    text = mediator_instructions(_mediator_ctx(), rejected)
    for tid in PRIVATE:
        for s in _private_strings(tid):
            assert s not in text
    for word in ("assertive", "neutral", "persona", "private_fields", "budget_max_usd"):
        assert word not in text
    # Last round's feedback and safe violation text are there.
    assert "Ana: 3/10" in text and "ben concedes" in text
    assert "over budget for Cat" in text and "hard no for Ben" in text


def test_mediator_instructions_only_feasible_ids() -> None:
    text = mediator_instructions(_mediator_ctx())
    fd = _feasible().destinations["montreal"]
    allowed = {"montreal", *fd.lodging_ids, *fd.activity_ids}
    all_ids = (
        [d.id for d in CATALOG.destinations]
        + [x.id for x in CATALOG.lodgings]
        + [a.id for a in CATALOG.activities]
    )
    for cid in all_ids:
        if cid in allowed:
            assert cid in text
        else:
            assert cid not in text, cid
    assert "3 nights, start 2027-03-01..2027-03-03, 2027-03-05" in text


@sync
async def test_agents_build_with_dynamic_instructions() -> None:
    ctx = _mediator_ctx()
    wrapper = RunContextWrapper(ctx)
    med = make_mediator_agent()
    trav = make_traveler_agent("ana")
    assert "# Feasible set" in await med.get_system_prompt(wrapper)
    assert "1777" in await trav.get_system_prompt(wrapper)
    assert med.output_type is Proposal and trav.output_type is TravelerVerdict


# --------------------------------------------------------------- the loop


def _result(output: object) -> SimpleNamespace:
    return SimpleNamespace(
        final_output_as=lambda cls, raise_if_incorrect_type=False: output,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(input_tokens=100, output_tokens=20)
        ),
    )


class FakeRunner:
    """Mediator proposes [montreal, miami]; miami fails the fake checker.

    Travelers' scores per round come from `scores[round]`.
    """

    def __init__(self, scores: dict[int, dict[str, int]], fail: dict[str, int] | None = None):
        self.scores = scores
        self.fail = dict(fail or {})
        self.calls: list[str] = []

    async def run(self, agent, input, context=None, **kw):  # noqa: A002
        self.calls.append(agent.name)
        # Exercise the dynamic instructions exactly like the SDK does.
        await agent.get_system_prompt(RunContextWrapper(context))
        if agent.name == "mediator":
            return _result(Proposal(round=99, options=[_montreal(), _miami()]))
        tid = agent.name.split(":")[1]
        if self.fail.get(tid, 0) > 0:
            self.fail[tid] -= 1
            raise TimeoutError("fake timeout")
        score = self.scores[context.round][tid]
        return _result(
            TravelerVerdict(
                traveler_id="wrong-id",
                scores=[OptionScore(option_index=0, score=score, objections=[])],
                concessions=[],
            )
        )


async def _run(monkeypatch, runner: FakeRunner, **kw):
    monkeypatch.setattr(Runner, "run", runner.run)
    events: list[NegotiationEvent] = []

    async def emit(e: NegotiationEvent) -> None:
        events.append(e)

    result = await negotiate(_group(), CATALOG, emit, **kw)
    return result, events


@sync
async def test_negotiate_infeasible_makes_no_model_calls(monkeypatch) -> None:
    empty = FeasibleSet(destinations={}, binding_constraint="Dates: Ana and Ben don't overlap")
    monkeypatch.setattr(checker, "feasible_set", lambda group, catalog: empty)

    async def boom(*a, **kw):
        raise AssertionError("Runner.run must not be called")

    monkeypatch.setattr(Runner, "run", boom)
    events: list[NegotiationEvent] = []

    async def emit(e: NegotiationEvent) -> None:
        events.append(e)

    result = await negotiate(_group(), CATALOG, emit)
    assert result.itinerary is None and result.deadlock is False
    assert result.usage == [] and result.rounds == 0
    assert [e.type for e in events] == ["error", "final"]
    assert events[0].payload["binding_constraint"] == "Dates: Ana and Ben don't overlap"


@sync
async def test_negotiate_agrees_and_drops_invalid_option(monkeypatch) -> None:
    runner = FakeRunner({1: {"ana": 4, "ben": 7, "cat": 7}, 2: {"ana": 6, "ben": 7, "cat": 8}})
    result, events = await _run(monkeypatch, runner)
    assert result.rounds == 2 and result.deadlock is False
    assert result.itinerary == _montreal()
    assert {v.traveler_id for v in result.verdicts} == {"ana", "ben", "cat"}
    assert len(result.usage) == 2 + 6  # 2 mediator calls, 3 travelers x 2 rounds
    types = [e.type for e in events]
    assert types[:2] == ["round_start", "proposal"] and types[-1] == "final"
    assert types.count("verdict") == 6
    proposal = next(e for e in events if e.type == "proposal")
    assert proposal.payload["round"] == 1  # LLM said 99
    assert len(proposal.payload["options"]) == 1
    assert proposal.payload["rejected"][0]["violations"] == [
        "over budget for Cat",
        "includes a hard no for Ben",
    ]
    # Private values never reach any event.
    dump = json.dumps([e.model_dump(mode="json") for e in events])
    for tid in PRIVATE:
        for s in _private_strings(tid):
            assert s not in dump


@sync
async def test_negotiate_deadlock_returns_best_maxmin(monkeypatch) -> None:
    scores = {1: {"ana": 5, "ben": 9, "cat": 9}, 2: {"ana": 2, "ben": 2, "cat": 2}}
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=2)
    assert result.deadlock is True and result.rounds == 2
    assert result.itinerary == _montreal()
    assert [v.scores[0].score for v in result.verdicts] == [5, 9, 9]  # round 1's


@sync
async def test_traveler_failure_retries_then_skips(monkeypatch) -> None:
    scores = {1: {"ana": 7, "ben": 7, "cat": 7}}
    # ben fails once (retried), cat fails twice (left out with an error event).
    runner = FakeRunner(scores, fail={"ben": 1, "cat": 2})
    result, events = await _run(monkeypatch, runner)
    assert result.deadlock is False and result.rounds == 1
    assert {v.traveler_id for v in result.verdicts} == {"ana", "ben"}
    errors = [e for e in events if e.type == "error"]
    assert len(errors) == 1 and errors[0].payload["traveler_id"] == "cat"
