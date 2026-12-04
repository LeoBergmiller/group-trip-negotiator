"""Tests for evals.satisfaction and evals.oracle. No model calls."""

import random
import time
from datetime import date
from itertools import combinations, combinations_with_replacement

import pytest

from catalog.catalog import STUB_CATALOG, load_catalog
from constraints.checker import check_itinerary, feasible_set
from core.schemas import (
    Catalog,
    DayPlan,
    GroupRequest,
    Itinerary,
    LodgingTier,
    Tag,
    TravelerProfile,
    TravelerUtility,
)
from evals.oracle import best_maxmin
from evals.satisfaction import group_scores, satisfaction


@pytest.fixture(scope="module")
def stub() -> Catalog:
    return load_catalog(str(STUB_CATALOG))


@pytest.fixture(scope="module")
def real() -> Catalog:
    return load_catalog()


def _traveler(tid: str, **kw: object) -> TravelerProfile:
    base = {
        "id": tid,
        "name": tid.title(),
        "budget_max_usd": 5000,
        "available_start": date(2027, 4, 1),
        "available_end": date(2027, 4, 30),
    }
    return TravelerProfile(**(base | kw))


def _random_utility(rng: random.Random, tid: str, catalog: Catalog) -> TravelerUtility:
    return TravelerUtility(
        traveler_id=tid,
        tag_weights={t: round(rng.uniform(-1, 1), 3) for t in Tag},
        tier_weights={t: round(rng.uniform(-1, 1), 3) for t in LodgingTier},
        destination_weights={
            d.id: round(rng.uniform(-1, 1), 3) for d in catalog.destinations
        },
    )


# --------------------------------------------------------------- satisfaction


def test_satisfaction_formula_by_hand(stub: Catalog) -> None:
    # 2 nights -> 2*(2+1) = 6 half-day slots.
    # montreal-food-tour (half, [food]) -> 1 slot of 1.0
    # montreal-fine-arts (half, [museums, art]) -> 1 slot of (0.5 - 0.5)/2 = 0.0
    # montreal-mont-royal (full, [hiking, nature]) -> 2 slots of (0.5 + 0)/2 = 0.25
    it = Itinerary(
        destination_id="montreal",
        start_date=date(2027, 4, 1),
        nights=2,
        lodging_id="montreal-hotel",  # upscale
        days=[
            DayPlan(day_index=0, activity_ids=["montreal-food-tour"]),
            DayPlan(day_index=1, activity_ids=["montreal-fine-arts"]),
            DayPlan(day_index=2, activity_ids=["montreal-mont-royal"]),
        ],
        rationale="",
    )
    u = TravelerUtility(
        traveler_id="a",
        tag_weights={Tag.FOOD: 1.0, Tag.MUSEUMS: 0.5, Tag.ART: -0.5, Tag.HIKING: 0.5},
        tier_weights={LodgingTier.UPSCALE: -1.0},
        destination_weights={"montreal": 0.5},
    )
    a = (1.0 + 0.0 + 2 * 0.25) / 6  # = 0.25
    raw = 0.6 * a + 0.2 * -1.0 + 0.2 * 0.5  # = 0.05
    assert satisfaction(it, u, stub) == pytest.approx((raw + 1) / 2)
    assert satisfaction(it, u, stub) == pytest.approx(0.525)


def test_satisfaction_bounds_and_empty_days(stub: Catalog) -> None:
    # 1 night -> 4 slots, all filled: a full-day, then two half-days.
    it = Itinerary(
        destination_id="miami",
        start_date=date(2027, 4, 1),
        nights=1,
        lodging_id="miami-hotel",
        days=[
            DayPlan(day_index=0, activity_ids=["miami-beach-day"]),
            DayPlan(
                day_index=1,
                activity_ids=["miami-wynwood-walls", "miami-little-havana-food"],
            ),
        ],
        rationale="",
    )
    best = TravelerUtility(
        traveler_id="a",
        tag_weights=dict.fromkeys(Tag, 1.0),
        tier_weights=dict.fromkeys(LodgingTier, 1.0),
        destination_weights={"miami": 1.0},
    )
    worst = TravelerUtility(
        traveler_id="a",
        tag_weights=dict.fromkeys(Tag, -1.0),
        tier_weights=dict.fromkeys(LodgingTier, -1.0),
        destination_weights={"miami": -1.0},
    )
    assert satisfaction(it, best, stub) == pytest.approx(1.0)
    assert satisfaction(it, worst, stub) == pytest.approx(0.0)
    # Doing less is not rewarded: half the slots empty halves A.
    half = it.model_copy(update={"days": it.days[:1]})
    assert satisfaction(half, best, stub) == pytest.approx((0.6 * 0.5 + 0.4 + 1) / 2)
    no_acts = it.model_copy(update={"days": []})
    neutral = TravelerUtility(traveler_id="a")
    assert satisfaction(no_acts, neutral, stub) == pytest.approx(0.5)


def test_group_scores_zeroes_min_when_hard_constraints_fail(stub: Catalog) -> None:
    group = GroupRequest(
        travelers=[_traveler("a"), _traveler("b", budget_max_usd=100)],
        nights_min=2,
        nights_max=3,
    )
    it = Itinerary(
        destination_id="miami",
        start_date=date(2027, 4, 1),
        nights=2,
        lodging_id="miami-hostel",
        days=[DayPlan(day_index=0, activity_ids=["miami-beach-day"])],
        rationale="",
    )
    us = [
        TravelerUtility(traveler_id="a", destination_weights={"miami": 1.0}),
        TravelerUtility(traveler_id="b", destination_weights={"miami": -1.0}),
    ]
    s = group_scores(it, group, us, stub)
    assert s == {  # b's budget fails, so everyone counts as 0 everywhere
        "per_traveler": {"a": 0.0, "b": 0.0},
        "min": 0.0,
        "mean": 0.0,
        "max": 0.0,
        "spread": 0.0,
        "hard_ok": False,
    }

    ok_group = group.model_copy(update={"travelers": [_traveler("a"), _traveler("b")]})
    s = group_scores(it, ok_group, us, stub)
    assert s["hard_ok"] is True
    assert s["per_traveler"] == {"a": pytest.approx(0.6), "b": pytest.approx(0.4)}
    assert s["min"] == pytest.approx(0.4)
    assert s["mean"] == pytest.approx(0.5)
    assert s["max"] == pytest.approx(0.6)
    assert s["spread"] == pytest.approx(0.2)


def test_group_scores_unknown_ids_score_zero(stub: Catalog) -> None:
    group = GroupRequest(
        travelers=[_traveler("a"), _traveler("b")], nights_min=2, nights_max=3
    )
    it = Itinerary(
        destination_id="miami",
        start_date=date(2027, 4, 1),
        nights=2,
        lodging_id="miami-hostel",
        days=[DayPlan(day_index=0, activity_ids=["made-up-activity"])],
        rationale="",
    )
    us = [TravelerUtility(traveler_id="a"), TravelerUtility(traveler_id="b")]
    s = group_scores(it, group, us, stub)
    assert s == {
        "per_traveler": {"a": 0.0, "b": 0.0},
        "min": 0.0,
        "mean": 0.0,
        "max": 0.0,
        "spread": 0.0,
        "hard_ok": False,
    }


# --------------------------------------------------------------------- oracle


def _naive_best(
    group: GroupRequest, catalog: Catalog, utilities: list[TravelerUtility]
) -> tuple[float, float]:
    """Independent brute force over exactly what the checker allows: every window
    (all start dates), lodging, and every multiset of nights + 1 day blocks, where
    a block is an empty day, one activity, or two half-day activities. Scored with
    group_scores, so invalid combos (repeats, budget) drop out. Small inputs only."""
    best = (-1.0, -1.0)
    fs = feasible_set(group, catalog)
    for dest_id, fd in fs.destinations.items():
        acts = [catalog.activity(a) for a in fd.activity_ids]
        halves = [a.id for a in acts if a.duration == "half_day"]
        blocks = [(), *((a.id,) for a in acts), *combinations(halves, 2)]
        for w in fd.windows:
            for lodging_id in fd.lodging_ids:
                for days in combinations_with_replacement(blocks, w.nights + 1):
                    flat = [a for d in days for a in d]
                    if len(flat) != len(set(flat)):
                        continue
                    it = Itinerary(
                        destination_id=dest_id,
                        start_date=w.start_date,
                        nights=w.nights,
                        lodging_id=lodging_id,
                        days=[
                            DayPlan(day_index=i, activity_ids=list(d))
                            for i, d in enumerate(days)
                        ],
                        rationale="",
                    )
                    s = group_scores(it, group, utilities, catalog)
                    if s["hard_ok"]:
                        best = max(best, (s["min"], s["mean"]))
    return best


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_matches_naive_brute_force(stub: Catalog, seed: int) -> None:
    rng = random.Random(seed)
    # Narrow shared window (Apr 1-5) keeps the naive search small; one tight
    # budget and a dealbreaker make pruning and filtering matter.
    group = GroupRequest(
        travelers=[
            _traveler("a", available_end=date(2027, 4, 5)),
            _traveler("b", budget_max_usd=900, dealbreaker_tags=[Tag.NIGHTLIFE]),
            _traveler("c", min_lodging_tier=LodgingTier.MID),
        ],
        nights_min=2,
        nights_max=3,
    )
    us = [_random_utility(rng, t.id, stub) for t in group.travelers]
    it, value = best_maxmin(group, stub, us)

    s = group_scores(it, group, us, stub)
    assert s["hard_ok"]
    assert value == pytest.approx(s["min"])
    assert len(it.days) <= it.nights + 1

    naive_min, naive_mean = _naive_best(group, stub, us)
    assert value == pytest.approx(naive_min)
    assert s["mean"] == pytest.approx(naive_mean)


def test_oracle_raises_when_infeasible(stub: Catalog) -> None:
    group = GroupRequest(
        travelers=[_traveler("a"), _traveler("b", budget_max_usd=50)],
        nights_min=2,
        nights_max=3,
    )
    us = [TravelerUtility(traveler_id="a"), TravelerUtility(traveler_id="b")]
    with pytest.raises(ValueError, match="no feasible itinerary"):
        best_maxmin(group, stub, us)


@pytest.mark.parametrize("seed", [0, 1])
def test_oracle_five_travelers_real_catalog_under_10s(real: Catalog, seed: int) -> None:
    # Worst case: generous budgets and a month of shared dates, so nothing prunes.
    rng = random.Random(seed)
    group = GroupRequest(
        travelers=[_traveler(f"t{i}") for i in range(5)], nights_min=1, nights_max=6
    )
    us = [_random_utility(rng, t.id, real) for t in group.travelers]
    t0 = time.perf_counter()
    it, value = best_maxmin(group, real, us)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10, f"oracle took {elapsed:.1f}s"
    assert check_itinerary(it, group, real).ok
    assert value == pytest.approx(group_scores(it, group, us, real)["min"])


@pytest.mark.parametrize("seed", [3, 4])
def test_oracle_matches_naive_on_real_catalog(real: Catalog, seed: int) -> None:
    # 2 nights and a single shared start date keep the naive search tractable on
    # the full catalog (all destinations, ~40 day blocks each, 3-day multisets).
    rng = random.Random(seed)
    group = GroupRequest(
        travelers=[
            _traveler("a", available_end=date(2027, 4, 3)),
            _traveler("b", budget_max_usd=1100),
            _traveler("c", dealbreaker_tags=[Tag.SHOPPING]),
        ],
        nights_min=2,
        nights_max=2,
    )
    us = [_random_utility(rng, t.id, real) for t in group.travelers]
    _, value = best_maxmin(group, real, us)
    naive_min, _ = _naive_best(group, real, us)
    assert value == pytest.approx(naive_min)
