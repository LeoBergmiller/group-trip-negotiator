"""Single-agent baseline tests. No model calls: Runner.run and the checker are faked."""

from __future__ import annotations

import asyncio
from datetime import date
from types import SimpleNamespace

import pytest
from agents import Runner

from catalog.catalog import STUB_CATALOG, load_catalog
from constraints import checker
from core.schemas import (
    CheckResult,
    DayPlan,
    FeasibleDestination,
    FeasibleSet,
    GroupRequest,
    Itinerary,
    StayWindow,
    Tag,
    TravelerProfile,
    Violation,
)
from evals.single_agent import single_agent_plan

CATALOG = load_catalog(str(STUB_CATALOG))
BUDGETS = {"ana": 1777, "ben": 2333, "cat": 1913}


def _group() -> GroupRequest:
    return GroupRequest(
        travelers=[
            TravelerProfile(
                id=tid,
                name=tid.title(),
                budget_max_usd=b,
                available_start=date(2027, 3, 1),
                available_end=date(2027, 3, 10),
                dealbreaker_tags=[Tag.SPORTS],
                dealbreaker_destination_ids=[f"nowhere-{tid}"],
                persona="assertive" if tid == "ana" else "neutral",
            )
            for tid, b in BUDGETS.items()
        ],
        nights_min=2,
        nights_max=3,
    )


FEASIBLE = FeasibleSet(
    destinations={
        "montreal": FeasibleDestination(
            lodging_ids=["montreal-apartment"],
            activity_ids=["montreal-fine-arts"],
            windows=[StayWindow(start_date=date(2027, 3, 2), nights=3)],
        )
    }
)

PLAN = Itinerary(
    destination_id="montreal",
    start_date=date(2027, 3, 2),
    nights=3,
    lodging_id="montreal-apartment",
    days=[DayPlan(day_index=0, activity_ids=["montreal-fine-arts"])],
    rationale="museums",
)


class FakeRunner:
    def __init__(self) -> None:
        self.instructions: list[str] = []
        self.prompts: list[str] = []

    async def run(self, agent, input, **kw):  # noqa: A002
        self.instructions.append(agent.instructions)
        self.prompts.append(input)
        return SimpleNamespace(
            final_output_as=lambda cls, raise_if_incorrect_type=False: PLAN,
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=1000, output_tokens=200)
            ),
        )


def _check(ok: bool):
    def check(it, group, catalog) -> CheckResult:
        violations = [] if ok else [
            Violation(kind="budget", traveler_id="cat", detail="total 2500 > 1913")
        ]
        return CheckResult(ok=ok, violations=violations, cost_per_traveler={})

    return check


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> FakeRunner:
    r = FakeRunner()
    monkeypatch.setattr(Runner, "run", r.run)
    monkeypatch.setattr(checker, "feasible_set", lambda group, catalog: FEASIBLE)
    return r


def test_prompt_has_every_travelers_full_profile(runner, monkeypatch) -> None:
    monkeypatch.setattr(checker, "check_itinerary", _check(True))
    it, usage = asyncio.run(single_agent_plan(_group(), CATALOG))
    assert it == PLAN
    assert [u.agent for u in usage] == ["single_agent[low]"]
    text = runner.instructions[0]
    for tid, budget in BUDGETS.items():
        assert str(budget) in text
        assert f"nowhere-{tid}" in text  # dealbreaker destinations too
    assert "montreal-apartment" in text and "Museum of Fine Arts" in text
    assert "assertive" not in text  # persona is role-play only, not a preference


def test_returns_none_after_two_failed_checks(runner, monkeypatch) -> None:
    monkeypatch.setattr(checker, "check_itinerary", _check(False))
    it, usage = asyncio.run(single_agent_plan(_group(), CATALOG))
    assert it is None
    assert len(usage) == 2
    # The retry gets the generic reason, never the amount.
    assert "over budget for Cat" in runner.prompts[1]
    assert "2500" not in runner.prompts[1]


def test_infeasible_makes_no_call(runner, monkeypatch) -> None:
    monkeypatch.setattr(
        checker, "feasible_set", lambda group, catalog: FeasibleSet(destinations={})
    )
    it, usage = asyncio.run(single_agent_plan(_group(), CATALOG))
    assert it is None and usage == [] and runner.prompts == []


def test_wrong_output_type_is_retried_not_raised(monkeypatch) -> None:
    def bad(cls, raise_if_incorrect_type=False):
        raise TypeError("final output is a str, not Itinerary")

    async def run(agent, input, **kw):  # noqa: A002
        return SimpleNamespace(
            final_output_as=bad,
            context_wrapper=SimpleNamespace(
                usage=SimpleNamespace(input_tokens=10, output_tokens=5)
            ),
        )

    monkeypatch.setattr(Runner, "run", run)
    monkeypatch.setattr(checker, "feasible_set", lambda group, catalog: FEASIBLE)
    it, usage = asyncio.run(single_agent_plan(_group(), CATALOG))
    assert it is None and len(usage) == 2  # both attempts made, nothing raised
