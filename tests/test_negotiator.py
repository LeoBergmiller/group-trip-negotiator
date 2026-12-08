"""Negotiator tests: prompt privacy, feasible-set scoping, effort, tool and the loop.

No model calls.

The checker is replaced with simple fakes so these tests do not depend on its
implementation.
"""

from __future__ import annotations

import asyncio
import dataclasses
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
    CriticReport,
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
from negotiator import negotiation
from negotiator.mediator import make_mediator_agent, mediator_instructions
from negotiator.negotiation import negotiate
from negotiator.privacy import scrub_verdict
from negotiator.reasoning import choose_effort
from negotiator.tools import ANSWER_NOW, CheckLimiter, check_drafts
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
    assert "over budget for Cat" in text and "violates a dealbreaker for Ben" in text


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
    # Windows summarized, not listed one by one.
    assert (
        "dates: earliest start 2027-03-01, latest end 2027-03-08, allowed nights 3"
        in text
    )
    assert "windows:" not in text


@sync
async def test_agents_build_with_dynamic_instructions() -> None:
    ctx = _mediator_ctx()
    wrapper = RunContextWrapper(ctx)
    med = make_mediator_agent()
    trav = make_traveler_agent("ana")
    assert "# Feasible set" in await med.get_system_prompt(wrapper)
    assert "1777" in await trav.get_system_prompt(wrapper)
    assert med.output_type is Proposal and trav.output_type is TravelerVerdict


# --------------------------------------------------------------- mediator v2


def test_mediator_instructions_rationale_rule_and_do_not_propose() -> None:
    text = mediator_instructions(
        _mediator_ctx(), do_not_propose=[("montreal", "montreal-apartment")]
    )
    assert "Never name whose budget or dealbreaker drove a choice" in text
    assert "# Do not propose again" in text
    assert "- montreal + montreal-apartment (Plateau Walk-Up Apartment)" in text
    assert "check_options" not in text  # tool rule only when the tool is given
    with_tool = mediator_instructions(_mediator_ctx(), with_tool=True)
    assert "call check_options once" in with_tool


def test_mediator_agent_effort_and_tool() -> None:
    med = make_mediator_agent(effort="low")
    assert med.name == "mediator[low]"
    assert med.model_settings.reasoning.effort == "low"
    assert [t.name for t in med.tools] == ["check_options"]
    assert make_mediator_agent(with_tool=False).tools == []


def test_model_names_read_at_build_time(monkeypatch) -> None:
    from core import settings as settings_module

    patched = dataclasses.replace(
        settings_module.settings,
        mediator_model="vertex_ai/test-mediator",
        traveler_model="vertex_ai/test-traveler",
    )
    monkeypatch.setattr(settings_module, "settings", patched)
    # The provider prefix moves to custom_llm_provider so Langfuse can price calls.
    mediator, traveler = make_mediator_agent(), make_traveler_agent("ana")
    assert mediator.model.model == "test-mediator"
    assert traveler.model.model == "test-traveler"
    for agent in (mediator, traveler):
        assert agent.model_settings.extra_args["custom_llm_provider"] == "vertex_ai"


def test_check_options_has_no_budget_digits() -> None:
    out = check_drafts(_ctx(round=1), [_miami(), _montreal()])
    # The fake checker's detail strings contain budget figures; none may leak.
    assert not any(ch.isdigit() for ch in out), out
    parsed = json.loads(out)
    assert [p["passes"] for p in parsed] == [False, True]
    assert parsed[0]["reasons"] == ["over budget for Cat", "violates a dealbreaker for Ben"]


# --------------------------------------------------------------- reasoning


def _verdicts(round_scores: dict[str, list[int]]) -> list[TravelerVerdict]:
    return [
        TravelerVerdict(
            traveler_id=tid,
            scores=[
                OptionScore(option_index=i, score=s, objections=[])
                for i, s in enumerate(scores)
            ],
            concessions=[],
        )
        for tid, scores in round_scores.items()
    ]


def test_choose_effort_rules() -> None:
    good = _verdicts({"ana": [5, 2], "ben": [7, 9]})  # best min 5
    bad = _verdicts({"ana": [3, 1], "ben": [9, 9]})  # best min 3
    assert choose_effort(_ctx(round=1)) == "low"
    assert choose_effort(_ctx(round=2, verdicts=[good])) == "low"
    assert choose_effort(_ctx(round=2, verdicts=[bad])) == "medium"
    assert choose_effort(_ctx(round=2, verdicts=[[]])) == "medium"  # all rejected
    assert choose_effort(_ctx(round=3, verdicts=[good, bad])) == "medium"
    assert choose_effort(_ctx(round=3, verdicts=[bad, good])) == "low"


def test_choose_effort_never_high() -> None:
    cases = [[], _verdicts({"ana": [0]}), _verdicts({"ana": [3]}), _verdicts({"ana": [9]})]
    for rnd in range(1, 6):
        for history in (cases, [[]] * 4, [cases[1]] * 4):
            ctx = _ctx(round=rnd, verdicts=list(history[: rnd - 1]))
            assert choose_effort(ctx) in ("low", "medium")


# --------------------------------------------------------------- privacy


def test_scrub_verdict_removes_own_budget_only() -> None:
    profile = _traveler("cat", budget_max_usd=750)
    v = TravelerVerdict(
        traveler_id="cat",
        scores=[
            OptionScore(
                option_index=0,
                score=4,
                objections=["This busts my $750 limit", "but the $95 tour is fine"],
            )
        ],
        concessions=["I could stretch to $800", "or 700 bucks", "not $1,200"],
        follow_up_answer="My cap is $750.",
    )
    out = scrub_verdict(v, profile)
    assert out.scores[0].objections == ["This busts my [private] limit", "but the $95 tour is fine"]
    assert out.concessions == ["I could stretch to [private]", "or [private]", "not $1,200"]
    assert out.follow_up_answer == "My cap is [private]."


@pytest.mark.parametrize(("text", "expected"), [
    ("Over my 750 limit.", "Over my [private] limit."),  # bare figure, exact
    ("750, really", "[private], really"),
    ("0.75k is my cap", "[private] is my cap"),
    ("about 0.75 grand", "about [private]"),
    ("Arrive 2027-03-04, day 2, 3 nights", "Arrive 2027-03-04, day 2, 3 nights"),
    ("a 760 rating", "a 760 rating"),  # bare figures must match exactly
])
def test_scrub_text_bare_figures(text: str, expected: str) -> None:
    from negotiator.privacy import scrub_text

    assert scrub_text(text, 750) == expected


# --------------------------------------------------------------- the loop


def _result(output: object) -> SimpleNamespace:
    return SimpleNamespace(
        final_output_as=lambda cls, raise_if_incorrect_type=False: output,
        context_wrapper=SimpleNamespace(
            usage=SimpleNamespace(input_tokens=100, output_tokens=20)
        ),
    )


def _montreal_b() -> Itinerary:
    return _montreal().model_copy(update={"start_date": date(2027, 3, 3)})


class FakeRunner:
    """Mediator proposes `options` (default [montreal, miami]; miami fails the fake
    checker). Traveler scores come from `scores[round][traveler]`: an int for every
    option or a list per valid option. Each objection quotes the traveler's budget,
    which the fan-out must scrub.
    """

    def __init__(
        self,
        scores: dict[int, dict[str, int | list[int]]],
        fail: dict[str, int] | None = None,
        options: list[Itinerary] | None = None,
        traveler_delay_s: float = 0.0,
        mediator_delay_s: dict[int, float] | None = None,
    ):
        self.scores = scores
        self.fail = dict(fail or {})
        self.options = options or [_montreal(), _miami()]
        self.traveler_delay_s = traveler_delay_s
        self.mediator_delay_s = mediator_delay_s or {}
        self.calls: list[str] = []

    async def run(self, agent, input, context=None, **kw):  # noqa: A002
        self.calls.append(agent.name)
        # Exercise the dynamic instructions exactly like the SDK does.
        await agent.get_system_prompt(RunContextWrapper(context))
        if agent.name.startswith("mediator"):
            await asyncio.sleep(self.mediator_delay_s.get(context.round, 0))
            return _result(Proposal(round=99, options=self.options))
        await asyncio.sleep(self.traveler_delay_s)
        tid = agent.name.split(":")[1]
        if self.fail.get(tid, 0) > 0:
            self.fail[tid] -= 1
            raise TimeoutError("fake timeout")
        n = len(context.proposals[-1].options)
        raw = self.scores[context.round][tid]
        scores = raw if isinstance(raw, list) else [raw] * n
        budget = PRIVATE[tid]["budget"]
        return _result(
            TravelerVerdict(
                traveler_id="wrong-id",
                scores=[
                    OptionScore(option_index=i, score=s, objections=[f"near my ${budget} cap"])
                    for i, s in enumerate(scores)
                ],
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
    final = events[1].payload
    assert final["deadlock"] is False and final["itinerary"] is None
    assert final["binding_constraint"] == "Dates: Ana and Ben don't overlap"


@sync
async def test_negotiate_agrees_and_drops_invalid_option(monkeypatch) -> None:
    runner = FakeRunner({1: {"ana": 4, "ben": 7, "cat": 7}, 2: {"ana": 6, "ben": 7, "cat": 8}})
    result, events = await _run(monkeypatch, runner)
    assert result.rounds == 2 and result.deadlock is False
    assert result.itinerary == _montreal()
    assert {v.traveler_id for v in result.verdicts} == {"ana", "ben", "cat"}
    assert len(result.usage) == 2 + 6  # 2 mediator calls, 3 travelers x 2 rounds
    assert [u.agent for u in result.usage if u.agent.startswith("mediator")] == [
        "mediator[low]",
        "mediator[low]",  # round 1 best min was 4, not < 4
    ]
    types = [e.type for e in events]
    assert types[:3] == ["round_start", "proposal", "critic"] and types[-1] == "final"
    assert types.count("verdict") == 6
    proposal = next(e for e in events if e.type == "proposal")
    assert proposal.payload["round"] == 1  # LLM said 99
    assert proposal.payload["effort"] == "low"
    assert len(proposal.payload["options"]) == 1
    # Browser-facing reasons do not name whose budget or dealbreaker it is.
    assert proposal.payload["rejected"][0]["violations"] == [
        "over one traveler's budget",
        "conflicts with someone's dealbreaker",
    ]
    # Private values (budgets in objections included) never reach any event.
    dump = json.dumps([e.model_dump(mode="json") for e in events])
    for tid in PRIVATE:
        for s in _private_strings(tid):
            assert s not in dump
    assert "near my [private] cap" in dump


@sync
async def test_critic_event_every_round(monkeypatch) -> None:
    scores = {1: {"ana": 5, "ben": 9, "cat": 9}, 2: {"ana": 2, "ben": 2, "cat": 2}}
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=2)
    critics = [e for e in events if e.type == "critic"]
    assert [e.round for e in critics] == [1, 2]
    report = CriticReport.model_validate(critics[0].payload)
    assert report.verdict == "pass" and report.fairness_score is None
    assert report.feedback == [
        "Miami / Biscayne Bay Suites: over one traveler's budget; "
        "conflicts with someone's dealbreaker"
    ]
    assert all(v.traveler_id is None for v in report.check.violations)
    assert "Cat" not in json.dumps(critics[0].payload)


@sync
async def test_all_rejected_round_critic_revises_and_bans_pair(monkeypatch) -> None:
    runner = FakeRunner({}, options=[_miami()])
    result, events = await _run(monkeypatch, runner, max_rounds=3)
    critics = [CriticReport.model_validate(e.payload) for e in events if e.type == "critic"]
    assert [c.verdict for c in critics] == ["revise", "revise"]
    # Effort: low in round 1, medium after everything was rejected. Round 2 is no
    # better than round 1 (nothing scored), so it stops early. No round produced a
    # valid option, so the result is the code-built fallback plan.
    assert [u.agent for u in result.usage] == ["mediator[low]", "mediator[medium]"]
    assert result.deadlock is True and result.verdicts == []
    assert result.itinerary is not None and "not negotiated" in result.itinerary.rationale
    assert events[-1].payload["stop_reason"] == "fallback"


@sync
async def test_tie_on_min_breaks_by_mean(monkeypatch) -> None:
    # Both options have min 7; option 1 has the higher mean.
    scores = {1: {"ana": [7, 7], "ben": [7, 9], "cat": [8, 9]}}
    runner = FakeRunner(scores, options=[_montreal(), _montreal_b()])
    result, _ = await _run(monkeypatch, runner)
    assert result.itinerary == _montreal_b()


@sync
async def test_no_new_round_when_time_check_fails(monkeypatch) -> None:
    # Round 1 takes ~0.2 s; before round 2, 0.2 elapsed + 0.2 last round >= 0.3.
    scores = {1: {"ana": 2, "ben": 2, "cat": 2}, 2: {"ana": 9, "ben": 9, "cat": 9}}
    runner = FakeRunner(scores, traveler_delay_s=0.2)
    result, events = await _run(monkeypatch, runner, time_budget_s=0.3)
    assert result.rounds == 1 and result.deadlock is True
    assert [e.type for e in events].count("round_start") == 1


@sync
async def test_mediator_timeout_ends_with_best_so_far(monkeypatch) -> None:
    _short_timeouts(monkeypatch)
    scores = {1: {"ana": 5, "ben": 9, "cat": 9}}
    runner = FakeRunner(scores, mediator_delay_s={2: 1.0})
    result, events = await _run(monkeypatch, runner)
    assert result.deadlock is True and result.itinerary == _montreal()
    assert result.rounds == 2
    assert any(e.type == "error" and "timed out" in e.payload["message"] for e in events)
    assert events[-1].type == "final"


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
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    # cat never scored the option, so 7/7 from the others is not agreement.
    assert result.deadlock is True and result.rounds == 1
    assert _stop_reason(events) == "max_rounds"
    assert {v.traveler_id for v in result.verdicts} == {"ana", "ben"}
    errors = [e for e in events if e.type == "error"]
    assert len(errors) == 1 and errors[0].payload["traveler_id"] == "cat"
    # Failed calls are counted too, with 0 tokens.
    cat_calls = [u for u in result.usage if u.agent == "traveler:cat"]
    assert len(cat_calls) == 2 and all(u.output_tokens == 0 for u in cat_calls)
    assert len([u for u in result.usage if u.agent == "traveler:ben"]) == 2


@sync
async def test_all_travelers_scoring_can_still_agree(monkeypatch) -> None:
    scores = {1: {"ana": 7, "ben": 7, "cat": 7}}
    result, events = await _run(monkeypatch, FakeRunner(scores, fail={"ben": 1}), max_rounds=1)
    assert result.deadlock is False and _stop_reason(events) == "agreed"


class StallingTraveler(FakeRunner):
    """Like FakeRunner, but the first `stalls[tid]` calls for a traveler hang."""

    def __init__(self, *a, stalls: dict[str, int], **kw):
        super().__init__(*a, **kw)
        self.stalls = dict(stalls)

    async def run(self, agent, input, context=None, **kw):  # noqa: A002
        if not agent.name.startswith("mediator"):
            tid = agent.name.split(":")[1]
            if self.stalls.get(tid, 0) > 0:
                self.stalls[tid] -= 1
                self.calls.append(agent.name)
                await asyncio.sleep(10)
        return await super().run(agent, input, context=context, **kw)


def _short_traveler_timeouts(monkeypatch, timeout: float, hedge: float | None) -> None:
    from negotiator import fanout

    monkeypatch.setattr(fanout, "TRAVELER_CALL_TIMEOUT_S", timeout)
    monkeypatch.setattr(fanout, "TRAVELER_HEDGE_AFTER_S", hedge)


@sync
async def test_traveler_backup_call_answers_when_first_stalls(monkeypatch) -> None:
    _short_traveler_timeouts(monkeypatch, timeout=0.5, hedge=0.05)
    runner = StallingTraveler({1: {"ana": 7, "ben": 7, "cat": 7}}, stalls={"ana": 1})
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    assert _stop_reason(events) == "agreed"
    assert not any(e.type == "error" for e in events)
    ana = {u.agent: u for u in result.usage if u.agent.startswith("traveler:ana")}
    assert ana["traveler:ana"].output_tokens == 0  # the stalled call, cancelled
    assert ana["traveler:ana[hedge]"].output_tokens > 0


@sync
async def test_stalled_traveler_is_cut_off_at_the_call_timeout(monkeypatch) -> None:
    _short_traveler_timeouts(monkeypatch, timeout=0.1, hedge=None)
    runner = StallingTraveler({1: {"ana": 7, "ben": 7, "cat": 7}}, stalls={"ana": 5})
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    errors = [e for e in events if e.type == "error"]
    assert len(errors) == 1 and errors[0].payload["traveler_id"] == "ana"
    assert "TimeoutError" in errors[0].payload["message"]
    assert result.wall_ms < 2000 and result.deadlock is True


def test_check_options_call_cap() -> None:
    ctx = _ctx(round=1)
    limiter = CheckLimiter()
    first = limiter(ctx, [_miami(), _montreal()])
    assert "Give your answer now" not in first  # failures to fix
    second = limiter(ctx, [_miami()])
    assert second.endswith("Last check: drop any failing option and give your answer now.")
    assert limiter(ctx, [_montreal()]) == ANSWER_NOW
    assert CheckLimiter()(ctx, [_montreal()]).endswith("All options pass. Give your answer now.")
    # Each mediator agent gets its own counter.
    assert make_mediator_agent().tools[0] is not make_mediator_agent().tools[0]


@sync
async def test_default_mediator_has_no_tool(monkeypatch) -> None:
    seen: list[list[str]] = []
    runner = FakeRunner({1: {"ana": 7, "ben": 7, "cat": 7}})
    original = runner.run

    async def run(agent, input, context=None, **kw):  # noqa: A002
        if agent.name.startswith("mediator"):
            seen.append([t.name for t in agent.tools])
        return await original(agent, input, context=context, **kw)

    runner.run = run
    await _run(monkeypatch, runner, max_rounds=1)
    assert seen == [[]]



# ------------------------------------------------- v4: no agreement in round 1


@sync
async def test_round_one_agreement_explores_a_second_round(monkeypatch) -> None:
    # Everyone likes round 1 (9s); round 2 is worse (7s). Round 2 still runs, and
    # the result is round 1's option and verdicts, as an agreement.
    scores = {1: {"ana": 9, "ben": 9, "cat": 9}, 2: {"ana": 7, "ben": 7, "cat": 7}}
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=3)
    assert result.rounds == 2 and result.deadlock is False
    assert _stop_reason(events) == "agreed"
    assert [v.scores[0].score for v in result.verdicts] == [9, 9, 9]


@sync
async def test_single_round_run_can_still_agree(monkeypatch) -> None:
    scores = {1: {"ana": 7, "ben": 7, "cat": 7}}
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=1)
    assert result.rounds == 1 and _stop_reason(events) == "agreed"


@sync
async def test_earlier_accepted_option_counts_as_agreement(monkeypatch) -> None:
    # Round 1 accepted (min 6); round 2 fails to score at all -> no improvement.
    scores = {1: {"ana": 6, "ben": 8, "cat": 8}}
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=3)
    assert _stop_reason(events) == "agreed" and result.deadlock is False


@sync
async def test_mediator_sees_best_so_far_in_round_two(monkeypatch) -> None:
    prompts: list[str] = []
    scores = {1: {"ana": 7, "ben": 9, "cat": 9}, 2: {"ana": 7, "ben": 7, "cat": 7}}
    runner = FakeRunner(scores)
    original = runner.run

    async def run(agent, input, context=None, **kw):  # noqa: A002
        if agent.name.startswith("mediator"):
            prompts.append(await agent.get_system_prompt(RunContextWrapper(context)))
        return await original(agent, input, context=context, **kw)

    runner.run = run
    await _run(monkeypatch, runner, max_rounds=2)
    assert "Best option so far" not in prompts[0]
    assert "lowest traveler score 7/10" in prompts[1]
    assert "Already scored (do not repeat):" in prompts[1]
    for tid in PRIVATE:  # the new section must not leak anything private
        for secret in _private_strings(tid):
            assert secret not in prompts[1].split("# Best option so far")[1]


# --------------------------------------------------------------- v3: stopping


def _stop_reason(events: list[NegotiationEvent]) -> str:
    assert events[-1].type == "final"
    return events[-1].payload["stop_reason"]


@sync
async def test_early_stop_when_min_does_not_improve(monkeypatch) -> None:
    # Round 2's best min (4) does not beat round 1's (5): stop before round 3,
    # return round 1's option.
    scores = {
        1: {"ana": 5, "ben": 9, "cat": 9},
        2: {"ana": 4, "ben": 9, "cat": 9},
        3: {"ana": 9, "ben": 9, "cat": 9},
    }
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=3)
    assert result.rounds == 2 and result.deadlock is True
    assert [v.scores[0].score for v in result.verdicts] == [5, 9, 9]
    assert _stop_reason(events) == "no_improvement"
    assert [e.type for e in events].count("round_start") == 2


@sync
async def test_no_early_stop_when_min_improves(monkeypatch) -> None:
    scores = {
        1: {"ana": 3, "ben": 9, "cat": 9},
        2: {"ana": 4, "ben": 9, "cat": 9},
        3: {"ana": 5, "ben": 9, "cat": 9},
    }
    result, events = await _run(monkeypatch, FakeRunner(scores), max_rounds=3)
    assert result.rounds == 3 and result.deadlock is True
    assert _stop_reason(events) == "max_rounds"


@sync
async def test_stop_reason_on_every_path(monkeypatch) -> None:
    agree = {1: {"ana": 7, "ben": 7, "cat": 7}}
    _, events = await _run(monkeypatch, FakeRunner(agree))
    assert _stop_reason(events) == "agreed"

    low = {1: {"ana": 2, "ben": 2, "cat": 2}, 2: {"ana": 9, "ben": 9, "cat": 9}}
    _, events = await _run(monkeypatch, FakeRunner(low, traveler_delay_s=0.2), time_budget_s=0.3)
    assert _stop_reason(events) == "time"

    _short_timeouts(monkeypatch)
    slow = FakeRunner({1: {"ana": 5, "ben": 9, "cat": 9}}, mediator_delay_s={2: 1.0})
    result, events = await _run(monkeypatch, slow)
    assert _stop_reason(events) == "time"
    # Round 2 timed out, was retried once at low effort, and timed out again. Both
    # calls are counted, with latency and zero tokens.
    timed_out = [u for u in result.usage if u.agent in ("mediator[low]", "mediator[low,retry]")
                 and u.output_tokens == 0]
    assert [u.agent for u in timed_out] == ["mediator[low]", "mediator[low,retry]"]
    assert all(u.latency_ms >= 100 and u.input_tokens == 0 for u in timed_out)

    class Broken(FakeRunner):
        async def run(self, agent, input, context=None, **kw):  # noqa: A002
            if agent.name.startswith("mediator"):
                raise RuntimeError("model down")
            return await super().run(agent, input, context=context, **kw)

    # Broken from round 1: nothing valid ever came back, so the fallback plan.
    result, events = await _run(monkeypatch, Broken({}))
    assert _stop_reason(events) == "fallback" and result.itinerary is not None

    class BrokenLater(FakeRunner):
        async def run(self, agent, input, context=None, **kw):  # noqa: A002
            if agent.name.startswith("mediator") and context.round >= 2:
                raise RuntimeError("model down")
            return await super().run(agent, input, context=context, **kw)

    # Broken from round 2: round 1's best option, stop_reason "error".
    result, events = await _run(monkeypatch, BrokenLater({1: {"ana": 5, "ben": 9, "cat": 9}}))
    assert _stop_reason(events) == "error" and result.itinerary == _montreal()

    empty = FeasibleSet(destinations={}, binding_constraint="Dates: no overlap")
    monkeypatch.setattr(checker, "feasible_set", lambda group, catalog: empty)
    _, events = await _run(monkeypatch, FakeRunner({}))
    assert _stop_reason(events) == "infeasible"


# ------------------------------------------------------- v4: reliability


class _RateLimitError(Exception):
    """Stands in for litellm.RateLimitError (matched by class name / status)."""

    status_code = 429


def _short_timeouts(monkeypatch, s: float = 0.1, hedge: float | None = None) -> None:
    """Every mediator call times out after `s` seconds, whatever its effort.
    Hedging is off unless `hedge` (a fraction of `s`) is given, so the retry tests
    count only the calls they script."""
    monkeypatch.setattr(negotiation, "MEDIATOR_TIMEOUT_S", s)
    monkeypatch.setattr(negotiation, "MEDIATOR_TIMEOUT_MEDIUM_S", s)
    monkeypatch.setattr(negotiation, "MEDIATOR_HEDGE_AFTER_FRACTION", hedge)


class ScriptedMediator(FakeRunner):
    """Mediator call n (1-based, across the run) does `script[n]`: "429", "hang",
    "boom", or anything else = answer normally."""

    def __init__(self, scores, script: dict[int, str], **kw):
        super().__init__(scores, **kw)
        self.script = script
        self.mediator_calls = 0

    async def run(self, agent, input, context=None, **kw):  # noqa: A002
        if agent.name.startswith("mediator"):
            self.mediator_calls += 1
            step = self.script.get(self.mediator_calls)
            if step == "429":
                raise _RateLimitError("RESOURCE_EXHAUSTED")
            if step == "hang":
                await asyncio.sleep(10)
            if step == "boom":
                raise RuntimeError("model down")
        return await super().run(agent, input, context=context, **kw)


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    waited: list[float] = []

    async def fake_sleep(s: float) -> None:
        waited.append(s)

    monkeypatch.setattr(negotiation, "_sleep", fake_sleep)
    return waited


def _mediator_usage(result) -> list[str]:
    return [u.agent for u in result.usage if u.agent.startswith("mediator")]


@sync
async def test_rate_limit_retries_with_backoff(monkeypatch, sleeps) -> None:
    runner = ScriptedMediator({1: {"ana": 7, "ben": 7, "cat": 7}}, {1: "429", 2: "429"})
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    assert sleeps == [3, 8]
    assert _mediator_usage(result) == ["mediator[low]", "mediator[low,retry]", "mediator[low,retry]"]
    assert [u.output_tokens for u in result.usage[:2]] == [0, 0]  # failed attempts counted
    assert _stop_reason(events) == "agreed" and result.itinerary == _montreal()
    assert not any(e.type == "error" for e in events)  # recovered: nothing to show


@sync
async def test_rate_limit_gives_up_after_two_retries(monkeypatch, sleeps) -> None:
    runner = ScriptedMediator({}, {1: "429", 2: "429", 3: "429"})
    result, events = await _run(monkeypatch, runner)
    assert sleeps == [3, 8] and runner.mediator_calls == 3
    errors = [e.payload["message"] for e in events if e.type == "error"]
    assert errors == ["Mediator failed: _RateLimitError (3 attempts)."]
    assert _stop_reason(events) == "fallback"  # round 1 gave nothing


@sync
async def test_timeout_retries_once_at_low_effort(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch)
    # Round 1 scores low, so round 2 runs at medium; its first call hangs.
    scores = {1: {"ana": 2, "ben": 9, "cat": 9}, 2: {"ana": 8, "ben": 8, "cat": 8}}
    runner = ScriptedMediator(scores, {2: "hang"})
    result, events = await _run(monkeypatch, runner)
    assert _mediator_usage(result) == ["mediator[low]", "mediator[medium]", "mediator[low,retry]"]
    hung = [u for u in result.usage if u.agent == "mediator[medium]"][0]
    assert hung.output_tokens == 0 and hung.latency_ms >= 100
    assert sleeps == [0]
    assert _stop_reason(events) == "agreed"


@sync
async def test_timeout_twice_in_round_one_returns_fallback(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch)
    runner = ScriptedMediator({}, {1: "hang", 2: "hang"})
    result, events = await _run(monkeypatch, runner)
    assert runner.mediator_calls == 2
    final = events[-1].payload
    assert final["stop_reason"] == "fallback" and final["negotiated"] is False
    assert "Not negotiated" in final["fallback_note"]
    assert final["itinerary"] is not None and final["verdicts"] == []
    assert result.deadlock is True
    assert any(e.type == "error" and "timed out" in e.payload["message"] for e in events)
    # The fallback itself makes no model calls: only the two mediator attempts ran.
    assert [u.agent for u in result.usage] == ["mediator[low]", "mediator[low,retry]"]


@sync
async def test_no_retry_past_the_deadline(monkeypatch, sleeps) -> None:
    runner = ScriptedMediator({}, {1: "429", 2: "429"})
    result, events = await _run(monkeypatch, runner, time_budget_s=2)  # 3 s backoff won't fit
    assert sleeps == [] and runner.mediator_calls == 1
    assert _stop_reason(events) == "fallback"


def test_mediator_settings_own_retries_and_cap_output() -> None:
    from negotiator.mediator import MEDIATOR_MAX_OUTPUT_TOKENS

    ms = make_mediator_agent(effort="medium").model_settings
    assert ms.max_tokens == MEDIATOR_MAX_OUTPUT_TOKENS == 10_000
    assert ms.extra_args["num_retries"] == 0 and ms.extra_args["max_retries"] == 0
    assert make_mediator_agent(effort="low", retry=True).name == "mediator[low,retry]"
    # Travelers keep the default retries and no output cap.
    ts = make_traveler_agent("ana").model_settings
    assert ts.max_tokens is None and "max_retries" not in ts.extra_args


def test_mediator_timeouts_per_effort() -> None:
    from negotiator.mediator import mediator_call_timeout_s

    assert mediator_call_timeout_s("low") == 30
    assert mediator_call_timeout_s(None) == 30
    assert mediator_call_timeout_s("medium") == 40
    assert mediator_call_timeout_s("high") == 40
    assert negotiation._call_timeout_s("low") == negotiation.MEDIATOR_TIMEOUT_S == 30
    assert negotiation._call_timeout_s("medium") == negotiation.MEDIATOR_TIMEOUT_MEDIUM_S == 40
    # The HTTP-level timeout sits 5 s above our own wait, so ours fires first.
    for effort, s in (("low", 30), ("medium", 40)):
        ms = make_mediator_agent(effort=effort).model_settings
        assert ms.extra_args["timeout"] == s + 5
        assert ms.max_tokens == 10_000


@sync
async def test_final_round_hang_with_valid_option_is_not_retried(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch)
    # Rounds 1-2 give valid but low-scored options (round 2 improves, so no early
    # stop); round 3's call (mediator call 3) hangs.
    scores = {1: {"ana": 3, "ben": 9, "cat": 9}, 2: {"ana": 4, "ben": 9, "cat": 9}}
    runner = ScriptedMediator(scores, {3: "hang", 4: "hang"})
    result, events = await _run(monkeypatch, runner, max_rounds=3)
    assert runner.mediator_calls == 3  # no retry of the hung call
    assert sleeps == []
    assert _stop_reason(events) == "time"
    assert result.itinerary is not None and result.deadlock is True
    errors = [e.payload["message"] for e in events if e.type == "error"]
    assert len(errors) == 1 and "timed out" in errors[0] and "(1 attempt)" in errors[0]


@sync
async def test_final_round_hang_without_valid_option_is_retried(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch)
    # max_rounds=1: the only round is the last, but nothing valid exists yet.
    runner = ScriptedMediator({1: {"ana": 7, "ben": 7, "cat": 7}}, {1: "hang"})
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    assert runner.mediator_calls == 2 and sleeps == [0]
    assert _stop_reason(events) == "agreed"


@sync
async def test_earlier_round_hang_is_still_retried(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch)
    scores = {1: {"ana": 3, "ben": 9, "cat": 9}, 2: {"ana": 8, "ben": 8, "cat": 8}}
    runner = ScriptedMediator(scores, {2: "hang"})  # round 2 of 3, valid option in hand
    result, events = await _run(monkeypatch, runner, max_rounds=3)
    assert runner.mediator_calls == 3 and sleeps == [0]
    assert _stop_reason(events) == "agreed"


# ------------------------------------------------------- hedged mediator calls


@sync
async def test_hedge_answers_when_first_call_stalls(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch, s=0.3, hedge=0.3)  # hedge starts after 0.09 s
    runner = ScriptedMediator({1: {"ana": 7, "ben": 7, "cat": 7}}, {1: "hang"})
    result, events = await _run(monkeypatch, runner, max_rounds=1)
    assert runner.mediator_calls == 2
    assert _stop_reason(events) == "agreed" and result.itinerary == _montreal()
    assert not any(e.type == "error" for e in events)  # the user never sees the stall
    stalled, hedge = (
        [u for u in result.usage if u.agent == name][0]
        for name in ("mediator[low]", "mediator[low,hedge]")
    )
    assert stalled.output_tokens == 0 and stalled.latency_ms >= 80  # cancelled, counted
    assert hedge.output_tokens > 0
    assert sleeps == []  # no retry was needed


@sync
async def test_hedge_both_stall_then_retry_is_hedged_too(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch, s=0.1, hedge=0.5)
    runner = ScriptedMediator({}, {1: "hang", 2: "hang", 3: "hang", 4: "hang"})
    result, events = await _run(monkeypatch, runner)
    assert runner.mediator_calls == 4
    assert sorted(_mediator_usage(result)) == sorted([
        "mediator[low]", "mediator[low,hedge]",
        "mediator[low,retry]", "mediator[low,retry,hedge]",
    ])
    errors = [e.payload["message"] for e in events if e.type == "error"]
    assert len(errors) == 1 and "timed out" in errors[0] and "(2 attempts)" in errors[0]
    assert _stop_reason(events) == "fallback"


@sync
async def test_no_hedge_when_first_call_answers_or_fails_fast(monkeypatch, sleeps) -> None:
    _short_timeouts(monkeypatch, s=0.3, hedge=0.3)
    ok = FakeRunner({1: {"ana": 7, "ben": 7, "cat": 7}})
    result, _ = await _run(monkeypatch, ok, max_rounds=1)
    assert not any(",hedge" in a for a in _mediator_usage(result))

    boom = ScriptedMediator({1: {"ana": 7, "ben": 7, "cat": 7}}, {1: "boom"})
    result, events = await _run(monkeypatch, boom, max_rounds=1)
    assert _mediator_usage(result) == ["mediator[low]", "mediator[low,retry]"]
    assert _stop_reason(events) == "agreed"


def test_misnumbered_scores_are_renumbered_in_order() -> None:
    from core.schemas import OptionScore, TravelerVerdict
    from negotiator.fanout import _validated

    def verdict(*indexes: int) -> TravelerVerdict:
        return TravelerVerdict(
            traveler_id="x", concessions=[],
            scores=[OptionScore(option_index=i, score=s, objections=[])
                    for i, s in zip(indexes, (3, 9, 5))],
        )

    fixed = _validated(verdict(0, 9), "ana", 2)  # seen live: score copied into index
    assert [(s.option_index, s.score) for s in fixed.scores] == [(0, 3), (1, 9)]
    assert fixed.traveler_id == "ana"
    assert _validated(verdict(1, 0), "ana", 2).scores[0].option_index == 1  # valid: kept
    with pytest.raises(ValueError, match="one score per option"):
        _validated(verdict(0, 1, 2), "ana", 2)  # wrong count: still rejected
    with pytest.raises(ValueError, match="one score per option"):
        _validated(verdict(0), "ana", 2)
