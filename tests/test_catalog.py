"""Tests for the real catalog (catalog/data/catalog.json). No model calls."""

from catalog.catalog import REAL_CATALOG, load_catalog
from core.schemas import Tag


def test_default_loads_real_catalog() -> None:
    assert REAL_CATALOG.exists()
    cat = load_catalog()
    assert len(cat.destinations) == 8


def test_each_destination_has_two_lodging_tiers_and_enough_activities() -> None:
    cat = load_catalog()
    for d in cat.destinations:
        tiers = {x.tier for x in cat.lodgings_for(d.id)}
        assert len(tiers) >= 2, d.id
        assert 2 <= len(cat.lodgings_for(d.id)) <= 3, d.id
        assert 8 <= len(cat.activities_for(d.id)) <= 10, d.id


def test_every_tag_used() -> None:
    cat = load_catalog()
    used = {t for item in (*cat.destinations, *cat.lodgings, *cat.activities) for t in item.tags}
    assert used == set(Tag)


def test_mix_of_durations() -> None:
    durations = {a.duration for a in load_catalog().activities}
    assert durations == {"half_day", "full_day"}


def test_no_lodging_has_nightlife_tag() -> None:
    # A nightlife dealbreaker should rule out bars, not every budget room.
    cat = load_catalog()
    assert not [x.id for x in cat.lodgings if "nightlife" in x.tags]
    assert any("nightlife" in a.tags for a in cat.activities)
