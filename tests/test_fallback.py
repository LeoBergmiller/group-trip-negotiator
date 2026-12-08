"""Fallback plan and the mediator's cost table, with the real checker and catalog.

No model calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from agents import Runner

from catalog.catalog import load_catalog
from constraints.checker import check_itinerary, feasible_set
from core.schemas import GroupRequest, Tag
from negotiator.fallback import RATIONALE, fallback_itinerary, soft_tags
from negotiator.render import feasible_set_lines
from presets.scenarios import load_scenarios

ROOT = Path(__file__).resolve().parent.parent
CATALOG = load_catalog()


def _groups() -> list[tuple[str, GroupRequest]]:
    out = [(s.id, s.group) for s in load_scenarios()]
    for f in sorted((ROOT / "evals/data/custom_groups").glob("*.json")):
        out.append((f.stem, GroupRequest.model_validate(json.loads(f.read_text()))))
    for line in (ROOT / "evals/data/groups_v1.jsonl").read_text().splitlines():
        row = json.loads(line)
        out.append((f"synth-{row['seed']}", GroupRequest.model_validate(row["group"])))
    return out


GROUPS = _groups()


@pytest.fixture(autouse=True)
def no_model_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    async def boom(*a, **k):
        raise AssertionError("the fallback must not call a model")

    monkeypatch.setattr(Runner, "run", boom)


@pytest.mark.parametrize(("gid", "group"), GROUPS, ids=[g for g, _ in GROUPS])
def test_fallback_passes_checker_for_every_feasible_group(gid: str, group: GroupRequest) -> None:
    feasible = feasible_set(group, CATALOG)
    plan = fallback_itinerary(group, CATALOG, feasible)
    if feasible.is_empty:
        assert plan is None
        return
    assert plan is not None
    assert check_itinerary(plan, group, CATALOG).ok
    assert plan.rationale == RATIONALE and "not negotiated" in plan.rationale
    assert plan == fallback_itinerary(group, CATALOG, feasible)  # deterministic


def test_fallback_covers_must_dos_when_it_can() -> None:
    group = dict(GROUPS)["nora-ike-wen"]  # food+music, history+museums, art+food
    plan = fallback_itinerary(group, CATALOG, feasible_set(group, CATALOG))
    tags = set(CATALOG.destination(plan.destination_id).tags)
    for d in plan.days:
        for a in d.activity_ids:
            tags |= set(CATALOG.activity(a).tags)
    wanted = {t for tr in group.travelers for t in tr.must_do_tags}
    assert len(wanted & tags) >= 4 and plan.days



@pytest.mark.parametrize(("gid", "group"), GROUPS, ids=[g for g, _ in GROUPS])
def test_fallback_lists_every_day(gid: str, group: GroupRequest) -> None:
    plan = fallback_itinerary(group, CATALOG, feasible_set(group, CATALOG))
    if plan is not None:
        assert [d.day_index for d in plan.days] == list(range(plan.nights + 1))


def test_fallback_fills_days_when_wants_are_few() -> None:
    # Nobody names a want: before, the plan had no days at all.
    group = dict(GROUPS)["nora-ike-wen"]
    group = group.model_copy(update={"travelers": [
        t.model_copy(update={"must_do_tags": [], "soft_preferences": ""}) for t in group.travelers
    ]})
    plan = fallback_itinerary(group, CATALOG, feasible_set(group, CATALOG))
    assert plan is not None and check_itinerary(plan, group, CATALOG).ok
    assert sum(1 for d in plan.days if d.activity_ids) >= 2

def test_soft_tags_skip_dislikes() -> None:
    assert soft_tags("Loves slow mornings at the beach and good restaurants.") == {
        Tag.BEACH, Tag.FOOD}
    assert soft_tags("Not really into museums or the beach.") == set()
    assert soft_tags("Nightlife isn't really my thing, but a spa day sounds great.") == {Tag.WELLNESS}


# ------------------------------------------------------ mediator cost table


def test_feasible_set_shows_per_nights_costs_and_no_budget() -> None:
    group = next(s.group for s in load_scenarios() if s.id == "conflict")
    feasible = feasible_set(group, CATALOG)
    lines = feasible_set_lines(feasible, CATALOG, len(group.travelers))
    text = "\n".join(lines)
    assert "transport + lodging per person, by nights" in text
    # Every lodging row lists one "<n>n $<cost>" per allowed nights value.
    for dest_id, fd in feasible.destinations.items():
        nights = sorted({w.nights for w in fd.windows})
        for lid in fd.lodging_ids:
            row = next(line for line in lines if line.startswith(f"{lid} |"))
            assert re.findall(r"(\d+)n \$\d+", row) == [str(n) for n in nights]
    # Budgets are never an input: other budgets, same feasible set -> same table.
    # (Gold Coast for 3 nights costs exactly $650, which happens to be Sam's budget,
    # so "no number equals a budget" cannot hold for this group.)
    richer = group.model_copy(update={"travelers": [
        t.model_copy(update={"budget_max_usd": t.budget_max_usd + 777}) for t in group.travelers
    ]})
    assert feasible_set_lines(feasible, CATALOG, len(richer.travelers)) == lines


def test_feasible_set_has_no_budget_figure() -> None:
    group = dict(GROUPS)["nora-ike-wen"]
    text = "\n".join(feasible_set_lines(feasible_set(group, CATALOG), CATALOG, 3))
    numbers = {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", text)}
    assert not numbers & {t.budget_max_usd for t in group.travelers}


def test_per_nights_cost_matches_checker() -> None:
    group = dict(GROUPS)["nora-ike-wen"]
    feasible = feasible_set(group, CATALOG)
    lines = feasible_set_lines(feasible, CATALOG, len(group.travelers))
    dest_id, fd = next(iter(feasible.destinations.items()))
    lid = fd.lodging_ids[0]
    w = fd.windows[0]
    row = next(line for line in lines if line.startswith(f"{lid} |"))
    shown = int(re.search(rf"{w.nights}n \$(\d+)", row).group(1))
    from core.schemas import Itinerary

    it = Itinerary(destination_id=dest_id, start_date=w.start_date, nights=w.nights,
                   lodging_id=lid, days=[], rationale="x")
    cost = check_itinerary(it, group, CATALOG).cost_per_traveler
    assert shown == next(iter(cost.values())).total


def test_cost_column_only_with_group_size() -> None:
    group = dict(GROUPS)["nora-ike-wen"]
    text = "\n".join(feasible_set_lines(feasible_set(group, CATALOG), CATALOG))
    assert "by nights" not in text
