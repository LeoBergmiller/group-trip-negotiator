"""Tests for constraints.checker. Pure code, no model calls."""

import time
from datetime import date

import pytest

from catalog.catalog import load_catalog
from constraints.checker import check_itinerary, cost_for, feasible_set
from core.schemas import (
    Catalog,
    DayPlan,
    GroupRequest,
    Itinerary,
    LodgingTier,
    StayWindow,
    Tag,
    TravelerProfile,
)

# A tiny hand-checkable catalog, independent of the real one.
CAT = Catalog.model_validate(
    {
        "destinations": [
            {"id": "beach", "name": "Beach Town", "region": "X", "transport_rt_usd": 400,
             "tags": ["beach"], "min_nights": 2, "max_nights": 5},
            {"id": "city", "name": "Big City", "region": "X", "transport_rt_usd": 100,
             "tags": ["museums"], "min_nights": 1, "max_nights": 4},
        ],
        "lodgings": [
            {"id": "beach-hut", "destination_id": "beach", "name": "Hut", "tier": "budget",
             "price_per_night_usd": 150, "sleeps": 2, "tags": ["nightlife"]},
            {"id": "beach-resort", "destination_id": "beach", "name": "Resort",
             "tier": "upscale", "price_per_night_usd": 600, "sleeps": 4, "tags": ["wellness"]},
            {"id": "city-hotel", "destination_id": "city", "name": "Hotel", "tier": "mid",
             "price_per_night_usd": 260, "sleeps": 2, "tags": []},
        ],
        "activities": [
            {"id": "beach-surf", "destination_id": "beach", "name": "Surf", "tags": ["sports"],
             "cost_pp_usd": 120, "duration": "full_day"},
            {"id": "beach-bar", "destination_id": "beach", "name": "Bar", "tags": ["nightlife"],
             "cost_pp_usd": 40, "duration": "half_day"},
            {"id": "beach-yoga", "destination_id": "beach", "name": "Yoga", "tags": ["wellness"],
             "cost_pp_usd": 30, "duration": "half_day"},
            {"id": "city-museum", "destination_id": "city", "name": "Museum",
             "tags": ["museums"], "cost_pp_usd": 25, "duration": "half_day"},
            {"id": "city-tour", "destination_id": "city", "name": "Tour", "tags": ["history"],
             "cost_pp_usd": 60, "duration": "full_day"},
        ],
    }
)


def _t(tid: str, **kw: object) -> TravelerProfile:
    base = {
        "id": tid,
        "name": tid.title(),
        "budget_max_usd": 2000,
        "available_start": date(2027, 3, 1),
        "available_end": date(2027, 3, 10),
    }
    return TravelerProfile(**(base | kw))


def _group(*travelers: TravelerProfile, nights=(2, 4)) -> GroupRequest:
    ts = travelers or (_t("ana"), _t("ben"), _t("cy"))
    return GroupRequest(travelers=list(ts), nights_min=nights[0], nights_max=nights[1])


def _it(**kw: object) -> Itinerary:
    """Default: a valid 2-night city trip, $532 per person for a group of 3."""
    base = {
        "destination_id": "city",
        "start_date": date(2027, 3, 2),
        "nights": 2,
        "lodging_id": "city-hotel",
        "days": [
            DayPlan(day_index=0, activity_ids=["city-museum"]),
            DayPlan(day_index=1, activity_ids=["city-tour"]),
        ],
        "rationale": "test",
    }
    return Itinerary(**(base | kw))


def _days(*days: list[str]) -> list[DayPlan]:
    return [DayPlan(day_index=i, activity_ids=a) for i, a in enumerate(days)]


def _kinds(res) -> list[str]:
    return [v.kind for v in res.violations]


# ----------------------------------------------------------------------- cost_for


def test_cost_even_group_one_room() -> None:
    # 2 people, resort sleeps 4 -> 1 room; 600 * 3 nights / 2 = 900.
    it = _it(destination_id="beach", lodging_id="beach-resort", nights=3,
             days=_days(["beach-surf"], ["beach-yoga", "beach-bar"]))
    c = cost_for(it, _t("ana"), CAT, group_size=2)
    assert (c.transport, c.lodging_share, c.activities, c.total) == (400, 900, 190, 1490)


def test_cost_odd_group_rooms_round_up() -> None:
    # 3 people, sleeps 2 -> 2 rooms; 260 * 2 nights * 2 rooms / 3 = 346.67 -> 347.
    c = cost_for(_it(), _t("ana"), CAT, group_size=3)
    assert (c.transport, c.lodging_share, c.activities, c.total) == (100, 347, 85, 532)


def test_cost_five_people_three_rooms() -> None:
    # 5 people, sleeps 2 -> 3 rooms; 150 * 2 * 3 / 5 = 180.
    it = _it(destination_id="beach", lodging_id="beach-hut", days=[])
    c = cost_for(it, _t("ana"), CAT, group_size=5)
    assert (c.lodging_share, c.total) == (180, 580)


# ---------------------------------------------------------------- check_itinerary


def test_valid_itinerary_passes() -> None:
    g = _group()
    res = check_itinerary(_it(), g, CAT)
    assert res.ok, res.violations
    assert res.violations == []
    assert set(res.cost_per_traveler) == {"ana", "ben", "cy"}
    assert res.cost_per_traveler["ana"].total == 532


def test_two_half_days_and_empty_day_ok() -> None:
    it = _it(destination_id="beach", lodging_id="beach-resort",
             days=_days(["beach-yoga", "beach-bar"], [], ["beach-surf"]))
    assert check_itinerary(it, _group(), CAT).ok


@pytest.mark.parametrize(
    ("kw", "fragment"),
    [
        ({"lodging_id": "nope"}, "unknown lodging"),
        ({"lodging_id": "beach-hut"}, "is not in 'city'"),
        ({"days": _days(["city-museum", "ghost"])}, "unknown activity"),
        ({"days": _days(["beach-yoga"])}, "is not in 'city'"),
        ({"destination_id": "atlantis"}, "unknown destination"),
    ],
)
def test_catalog_violations(kw: dict, fragment: str) -> None:
    res = check_itinerary(_it(**kw), _group(), CAT)
    assert not res.ok
    assert any(v.kind == "catalog" and fragment in v.detail for v in res.violations)
    assert set(res.cost_per_traveler) == {"ana", "ben", "cy"}  # filled even when bad


@pytest.mark.parametrize(
    ("days", "fragment"),
    [
        (_days(["city-tour", "city-museum"]), "must be the only activity"),
        (_days(["city-museum"], [], [], []), "4 days planned for 2 nights"),
        ([DayPlan(day_index=0, activity_ids=[]), DayPlan(day_index=0, activity_ids=[])],
         "appears more than once"),
        ([DayPlan(day_index=3, activity_ids=[])], "outside 0..2"),
        (_days(["city-museum"], ["city-museum"]), "scheduled more than once"),
    ],
)
def test_structure_violations(days: list[DayPlan], fragment: str) -> None:
    res = check_itinerary(_it(days=days), _group(), CAT)
    assert not res.ok
    assert any(v.kind == "structure" and fragment in v.detail for v in res.violations)


def test_dates_violations() -> None:
    late = _t("ben", available_start=date(2027, 3, 3))
    early = _t("cy", available_end=date(2027, 3, 3))
    res = check_itinerary(_it(), _group(_t("ana"), late, early), CAT)
    date_vs = [v for v in res.violations if v.kind == "dates"]
    assert {v.traveler_id for v in date_vs} == {"ben", "cy"}


def test_checkout_on_last_available_day_ok() -> None:
    t = _t("ben", available_end=date(2027, 3, 4))  # Mar 2 + 2 nights = Mar 4
    assert check_itinerary(_it(), _group(_t("ana"), t), CAT).ok


def test_nights_outside_group_and_destination_limits() -> None:
    days = _days(["city-museum"])
    res = check_itinerary(_it(nights=5, days=days), _group(nights=(2, 4)), CAT)
    details = [v.detail for v in res.violations if v.kind == "dates"]
    assert any("group's 2-4" in d for d in details)
    assert any("Big City's 1-4" in d for d in details)


def test_budget_violation_only_for_that_traveler() -> None:
    res = check_itinerary(_it(), _group(_t("ana", budget_max_usd=500), _t("ben"), _t("cy")),
                          CAT)
    assert _kinds(res) == ["budget"]
    assert res.violations[0].traveler_id == "ana"
    assert res.cost_per_traveler["ana"].total == 532


@pytest.mark.parametrize(
    ("traveler", "it_kw", "fragment"),
    [
        (_t("ana", dealbreaker_destination_ids=["city"]), {}, "destination 'city'"),
        (_t("ana", dealbreaker_tags=[Tag.HISTORY]), {}, "activity 'city-tour'"),
        (_t("ana", dealbreaker_tags=[Tag.NIGHTLIFE]),
         {"destination_id": "beach", "lodging_id": "beach-hut", "days": []},
         "lodging 'beach-hut' has dealbreaker tags"),
        (_t("ana", min_lodging_tier=LodgingTier.UPSCALE), {}, "below Ana's minimum"),
    ],
)
def test_dealbreaker_violations(traveler: TravelerProfile, it_kw: dict, fragment: str) -> None:
    res = check_itinerary(_it(**it_kw), _group(traveler, _t("ben")), CAT)
    db = [v for v in res.violations if v.kind == "dealbreaker"]
    assert db and all(v.traveler_id == "ana" for v in db)
    assert any(fragment in v.detail for v in db)


def test_garbage_itinerary_never_raises() -> None:
    it = _it(destination_id="x", lodging_id="y", nights=9,
             days=_days(["a", "b"], ["a"]))
    res = check_itinerary(it, _group(), CAT)
    assert not res.ok
    assert {"catalog", "structure", "dates"} <= set(_kinds(res))
    assert res.cost_per_traveler["ana"].total == 0


def test_check_is_fast() -> None:
    g, it = _group(), _it()
    start = time.perf_counter()
    for _ in range(100):
        check_itinerary(it, g, CAT)
    assert (time.perf_counter() - start) / 100 < 0.01


# ------------------------------------------------------------------- feasible_set


def test_feasible_set_filters() -> None:
    g = _group(
        _t("ana", available_start=date(2027, 3, 2), available_end=date(2027, 3, 6)),
        _t("ben", dealbreaker_tags=[Tag.NIGHTLIFE]),
        nights=(2, 3),
    )
    fs = feasible_set(g, CAT)
    assert fs.binding_constraint is None
    assert set(fs.destinations) == {"beach", "city"}
    beach = fs.destinations["beach"]
    assert beach.lodging_ids == ["beach-resort"]  # hut has nightlife tag
    assert beach.activity_ids == ["beach-surf", "beach-yoga"]  # bar has nightlife tag
    assert beach.windows == [
        StayWindow(start_date=date(2027, 3, 2), nights=2),
        StayWindow(start_date=date(2027, 3, 2), nights=3),
        StayWindow(start_date=date(2027, 3, 3), nights=2),
        StayWindow(start_date=date(2027, 3, 3), nights=3),
        StayWindow(start_date=date(2027, 3, 4), nights=2),
    ]


def test_feasible_set_excludes_dealbreaker_destination_and_min_tier() -> None:
    g = _group(_t("ana", dealbreaker_destination_ids=["beach"]),
               _t("ben", min_lodging_tier=LodgingTier.MID))
    fs = feasible_set(g, CAT)
    assert set(fs.destinations) == {"city"}
    assert fs.destinations["city"].lodging_ids == ["city-hotel"]


def test_feasible_set_hides_private_fields() -> None:
    g = _group(_t("ana", budget_max_usd=1234, dealbreaker_destination_ids=["beach"]),
               _t("ben"))
    dumped = feasible_set(g, CAT).model_dump_json()
    assert "1234" not in dumped and "ana" not in dumped.lower()


def test_empty_on_dates_conflict() -> None:
    g = _group(
        _t("sam", available_start=date(2027, 3, 3), available_end=date(2027, 3, 6)),
        _t("ana", available_start=date(2027, 3, 10), available_end=date(2027, 3, 14)),
    )
    fs = feasible_set(g, CAT)
    assert fs.is_empty
    assert fs.binding_constraint == "Dates: Sam (Mar 3–6) and Ana (Mar 10–14) don't overlap"


def test_empty_on_overlap_too_short() -> None:
    g = _group(
        _t("sam", available_start=date(2027, 3, 3), available_end=date(2027, 3, 6)),
        _t("ana", available_start=date(2027, 3, 5), available_end=date(2027, 3, 14)),
        nights=(2, 4),
    )
    fs = feasible_set(g, CAT)
    assert fs.binding_constraint == (
        "Dates: everyone is free only Mar 5–6 (1 night), shorter than the 2-night minimum"
    )


def test_empty_on_budget_conflict() -> None:
    # Cheapest: city, 2 nights, 3 people, 2 rooms -> 100 + 347 = 447 > 300.
    g = _group(_t("ji", budget_max_usd=300), _t("ana"), _t("ben"))
    fs = feasible_set(g, CAT)
    assert fs.is_empty
    assert fs.binding_constraint == (
        "Budget: at least one traveler's budget rules out every destination."
    )
    assert "Ji" not in fs.binding_constraint and "300" not in fs.binding_constraint


def test_budget_floor_is_exact() -> None:
    g = _group(_t("ji", budget_max_usd=447), _t("ana"), _t("ben"))
    assert set(feasible_set(g, CAT).destinations) == {"city"}


def test_empty_on_mixed_reasons() -> None:
    g = _group(_t("ji", budget_max_usd=500), _t("ana", dealbreaker_destination_ids=["city"]))
    fs = feasible_set(g, CAT)
    assert fs.binding_constraint == (
        "No destination works for everyone: Beach Town (budget); Big City (dealbreaker)."
    )


def test_empty_on_dealbreakers_names_no_one() -> None:
    g = _group(_t("ana", dealbreaker_destination_ids=["beach", "city"]), _t("ben"))
    fs = feasible_set(g, CAT)
    assert fs.binding_constraint == (
        "Dealbreakers: every destination is ruled out by someone's dealbreakers."
    )


def test_feasible_set_drops_individually_unaffordable_lodging() -> None:
    # Beach, 2 nights, 2 people: hut 400 + 150 = 550; resort 400 + 600 = 1000.
    g = _group(_t("ji", budget_max_usd=600), _t("ana"))
    fs = feasible_set(g, CAT)
    assert fs.destinations["beach"].lodging_ids == ["beach-hut"]
    g = _group(_t("ji", budget_max_usd=1000), _t("ana"))
    assert feasible_set(g, CAT).destinations["beach"].lodging_ids == [
        "beach-hut", "beach-resort",
    ]


def test_feasible_set_fast_on_real_catalog() -> None:
    cat = load_catalog()
    ts = [_t(f"t{i}", available_start=date(2027, 1, 1), available_end=date(2027, 12, 31))
          for i in range(5)]
    g = GroupRequest(travelers=ts, nights_min=1, nights_max=7)
    start = time.perf_counter()
    feasible_set(g, cat)
    assert time.perf_counter() - start < 1.0


def test_dates_conflict_hides_private_ranges() -> None:
    private = ["budget_max_usd", "available_start", "available_end"]
    g = _group(
        _t("sam", available_start=date(2027, 3, 3), available_end=date(2027, 3, 6),
           private_fields=private),
        _t("ana", available_start=date(2027, 3, 10), available_end=date(2027, 3, 14)),
    )
    assert feasible_set(g, CAT).binding_constraint == (
        "Dates: Sam and Ana (Mar 10–14) don't overlap"
    )
    g = _group(
        _t("sam", available_start=date(2027, 3, 3), available_end=date(2027, 3, 6),
           private_fields=private),
        _t("ana", available_start=date(2027, 3, 5), available_end=date(2027, 3, 14)),
    )
    msg = feasible_set(g, CAT).binding_constraint
    assert msg == "Dates: the time everyone is free is shorter than the 2-night minimum"


def test_dates_one_shared_day_is_not_called_no_overlap() -> None:
    g = _group(
        _t("ava", available_start=date(2027, 3, 1), available_end=date(2027, 3, 5)),
        _t("cleo", available_start=date(2027, 3, 5), available_end=date(2027, 3, 9)),
    )
    assert feasible_set(g, CAT).binding_constraint == (
        "Dates: the only day everyone is free is Mar 5, shorter than the 2-night minimum"
    )
