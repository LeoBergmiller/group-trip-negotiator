"""Tests for evals.synth, evals.baselines and slot-based scoring. No model calls."""

import random
import re
from datetime import date

import pytest

from catalog.catalog import load_catalog
from constraints.checker import check_itinerary
from core.schemas import Catalog, DayPlan, Itinerary, Tag, TravelerUtility
from evals.baselines import random_feasible
from evals.oracle import best_maxmin
from evals.satisfaction import group_scores, satisfaction
from evals.synth import TAG_WORDS, generate_group

SIZES = (2, 3, 4, 5)


@pytest.fixture(scope="module")
def real() -> Catalog:
    return load_catalog()


# --------------------------------------------------------------------- synth


def test_planted_passes_checker_for_100_seeds(real: Catalog) -> None:
    failed = []
    for seed in range(100):
        sg = generate_group(seed, SIZES[seed % 4], real)
        check = check_itinerary(sg.planted, sg.group, real)
        if not check.ok:
            failed.append((seed, [v.detail for v in check.violations]))
    assert not failed


def test_same_seed_same_group(real: Catalog) -> None:
    a = generate_group(7, 4, real, persona_for=None)
    b = generate_group(7, 4, real, persona_for=None)
    assert a == b
    assert generate_group(8, 4, real) != a


def test_synth_ranges_and_persona(real: Catalog) -> None:
    for seed in range(40):
        size = SIZES[seed % 4]
        first = generate_group(seed, size, real).group.travelers[0].id
        sg = generate_group(seed, size, real, persona_for=first)
        g, p = sg.group, sg.planted
        assert len(g.travelers) == size
        assert 2 <= g.nights_min <= p.nights <= g.nights_max <= 4
        assert [t.persona for t in g.travelers].count("assertive") == 1
        assert g.travelers[0].persona == "assertive"
        for t, u in zip(g.travelers, sg.utilities, strict=True):
            assert t.budget_max_usd % 25 == 0
            assert u.traveler_id == t.id
            likes = [w for w in u.tag_weights.values() if w >= 0.6]
            dislikes = [w for w in u.tag_weights.values() if w <= -0.4]
            assert 2 <= len(likes) <= 3 and 1 <= len(dislikes) <= 2
            assert all(-0.5 <= w <= 0.5 for w in u.tier_weights.values())
            assert len(t.dealbreaker_tags) <= 1
    with pytest.raises(ValueError):
        generate_group(0, 3, real, persona_for="nobody")


@pytest.mark.parametrize("seed", range(10))
def test_oracle_beats_planted_and_random(real: Catalog, seed: int) -> None:
    sg = generate_group(seed, SIZES[seed % 4], real)
    _, oracle_min = best_maxmin(sg.group, real, sg.utilities)
    planted = group_scores(sg.planted, sg.group, sg.utilities, real)
    assert planted["hard_ok"]
    assert oracle_min >= planted["min"] - 1e-12

    rng = random.Random(seed)
    for _ in range(20):
        it = random_feasible(sg.group, real, rng)
        assert it is not None
        s = group_scores(it, sg.group, sg.utilities, real)
        assert s["hard_ok"]
        assert oracle_min >= s["min"] - 1e-12


def test_random_feasible_is_seeded(real: Catalog) -> None:
    sg = generate_group(3, 3, real)
    a = random_feasible(sg.group, real, random.Random(1))
    b = random_feasible(sg.group, real, random.Random(1))
    assert a == b


# ---------------------------------------------------------------- slot-based A


def test_slot_based_a_hand_case(real: Catalog) -> None:
    # philadelphia-valley-forge is a full_day activity; the others are half_day.
    acts = {a.id: a for a in real.activities_for("philadelphia")}
    full = acts["philadelphia-valley-forge"]
    half = acts["philadelphia-reading-terminal"]
    assert full.duration == "full_day" and half.duration == "half_day"
    weights = dict.fromkeys(Tag, 0.0)
    for t in full.tags:
        weights[t] = 1.0
    u = TravelerUtility(traveler_id="a", tag_weights=weights)
    full_score = 1.0
    half_score = sum(weights[t] for t in half.tags) / len(half.tags)
    it = Itinerary(
        destination_id="philadelphia",
        start_date=date(2027, 4, 1),  # satisfaction ignores dates
        nights=3,  # 8 slots
        lodging_id="philadelphia-inn",
        days=[
            DayPlan(day_index=0, activity_ids=[full.id]),
            DayPlan(day_index=1, activity_ids=[half.id]),
        ],
        rationale="",
    )
    a = (2 * full_score + half_score) / 8
    assert satisfaction(it, u, real) == pytest.approx((0.6 * a + 1) / 2)


@pytest.mark.parametrize("seed", range(20))
def test_adding_an_empty_day_never_raises_a_score(real: Catalog, seed: int) -> None:
    sg = generate_group(seed, SIZES[seed % 4], real)
    p = sg.planted
    if len(p.days) > p.nights:
        p = p.model_copy(update={"days": p.days[: p.nights]})
    padded = p.model_copy(
        update={"days": [*p.days, DayPlan(day_index=len(p.days), activity_ids=[])]}
    )
    for u in sg.utilities:
        assert satisfaction(padded, u, real) <= satisfaction(p, u, real)


# ---------------------------------------------------------------------- text


def _tag_pattern(tag: Tag) -> re.Pattern[str]:
    forms = {tag.value, tag.value.replace("_", " "), TAG_WORDS[tag]}
    return re.compile(
        r"\b(" + "|".join(re.escape(f) for f in sorted(forms)) + r")\b", re.IGNORECASE
    )


@pytest.mark.parametrize("seed", range(60))
def test_soft_preferences_and_descriptions_leak_nothing(
    real: Catalog, seed: int
) -> None:
    sg = generate_group(seed, SIZES[seed % 4], real)
    for t in sg.group.travelers:
        sp = t.soft_preferences
        assert sp
        assert not re.search(r"\d", sp), sp
        for tag in t.dealbreaker_tags:
            assert not _tag_pattern(tag).search(sp), (tag, sp)

        # Descriptions may state the budget and dates and nothing else numeric, so
        # no hidden weight (all are decimals) can appear.
        desc = sg.descriptions[t.id]
        allowed = {
            f"{t.budget_max_usd:,}",
            str(t.available_start.day),
            str(t.available_end.day),
            str(t.available_end.year),
        }
        numbers = re.findall(r"\d[\d,.]*\d|\d", desc)
        assert set(numbers) <= allowed, (numbers, desc)
