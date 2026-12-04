"""Tests for evals.satisfaction and constraints.oracle. No model calls."""

import random
import time
from datetime import date
from itertools import permutations, product

import pytest

from catalog.catalog import STUB_CATALOG, load_catalog
from constraints.checker import check_itinerary, feasible_set
from constraints.oracle import best_maxmin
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
    # montreal-food-tour [food], montreal-fine-arts [museums, art]; montreal-hotel upscale
    it = Itinerary(
        destination_id="montreal",
        start_date=date(2027, 4, 1),
        nights=2,
        lodging_id="montreal-hotel",
        days=[
            DayPlan(day_index=0, activity_ids=["montreal-food-tour"]),
            DayPlan(day_index=1, activity_ids=["montreal-fine-arts"]),
        ],
        rationale="",
    )
    u = TravelerUtility(
        traveler_id="a",
        tag_weights={Tag.FOOD: 1.0, Tag.MUSEUMS: 0.5, Tag.ART: -0.5},
        tier_weights={LodgingTier.UPSCALE: -1.0},
        destination_weights={"montreal": 0.5},
    )
    a = (1.0 + (0.5 - 0.5) / 2) / 2  # mean of activity scores 1.0 and 0.0
    raw = 0.6 * a + 0.2 * -1.0 + 0.2 * 0.5
    assert satisfaction(it, u, stub) == pytest.approx((raw + 1) / 2)
    assert satisfaction(it, u, stub) == pytest.approx(0.6)


def test_satisfaction_bounds_and_empty_days(stub: Catalog) -> None:
    it = Itinerary(
        destination_id="miami",
        start_date=date(2027, 4, 1),
        nights=2,
        lodging_id="miami-hotel",
        days=[DayPlan(day_index=0, activity_ids=["miami-beach-day"])],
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
    assert s["hard_ok"] is False  # b's budget
    assert s["min"] == 0.0
    assert s["per_traveler"] == {"a": pytest.approx(0.6), "b": pytest.approx(0.4)}
    assert s["max"] == pytest.approx(0.6)
    assert s["spread"] == pytest.approx(0.2)

    ok_group = group.model_copy(update={"travelers": [_traveler("a"), _traveler("b")]})
    s = group_scores(it, ok_group, us, stub)
    assert s["hard_ok"] is True
    assert s["min"] == pytest.approx(0.4)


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
        "max": 0.0,
        "spread": 0.0,
        "hard_ok": False,
    }


# --------------------------------------------------------------------- oracle


def _naive_best(
    group: GroupRequest, catalog: Catalog, utilities: list[TravelerUtility]
) -> tuple[float, float]:
    """Independent brute force: every window (all start dates), lodging, and every
    ORDERED schedule of day blocks, scored with group_scores. Small inputs only."""
    best = (-1.0, -1.0)
    fs = feasible_set(group, catalog)
    for dest_id, fd in fs.destinations.items():
        acts = [catalog.activity(a) for a in fd.activity_ids]
        blocks = [(a.id,) for a in acts]  # any single activity is a valid day
        halves = [a.id for a in acts if a.duration == "half_day"]
        blocks += list(permutations(halves, 2))
        for w in fd.windows:
            for lodging_id in fd.lodging_ids:
                for days in product(blocks, repeat=w.nights):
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
                    if not s["hard_ok"]:
                        continue
                    mean = sum(s["per_traveler"].values()) / len(s["per_traveler"])
                    best = max(best, (s["min"], mean))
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
    assert len(it.days) == it.nights
    assert all(d.activity_ids for d in it.days)

    naive_min, naive_mean = _naive_best(group, stub, us)
    assert value == pytest.approx(naive_min)
    mean = sum(s["per_traveler"].values()) / len(s["per_traveler"])
    assert mean == pytest.approx(naive_mean)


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
    # 2 nights and a single shared start date keep the ordered naive search
    # tractable on the full catalog (all destinations, ~80 day blocks each).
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
