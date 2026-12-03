"""Contract tests for core.schemas, core.state and the catalog loader. No model calls."""

from datetime import date

import pytest
from agents import AgentOutputSchema
from pydantic import BaseModel, ValidationError

from catalog.catalog import STUB_CATALOG, load_catalog
from core.schemas import (
    DayPlan,
    FeasibleSet,
    GroupRequest,
    IntakeResult,
    Itinerary,
    LodgingTier,
    OptionScore,
    ParsedTraveler,
    Proposal,
    Tag,
    TravelerProfile,
    TravelerVerdict,
)
from core.state import NegotiationContext, visible_profile

PRIVATE = ("budget_max_usd", "dealbreaker_tags", "dealbreaker_destination_ids")


def _parsed(name: str = "Ana") -> ParsedTraveler:
    return ParsedTraveler(
        name=name,
        budget_max_usd=1500,
        available_start=date(2027, 3, 1),
        available_end=date(2027, 3, 10),
        must_do_tags=[Tag.FOOD],
        dealbreaker_tags=[Tag.NIGHTLIFE],
        dealbreaker_destination_ids=["miami"],
    )


def _profile(tid: str, **kw: object) -> TravelerProfile:
    base = {
        "id": tid,
        "name": tid.title(),
        "budget_max_usd": 1200,
        "available_start": date(2027, 3, 1),
        "available_end": date(2027, 3, 10),
    }
    return TravelerProfile(**(base | kw))


def _group() -> GroupRequest:
    return GroupRequest(
        travelers=[_parsed().to_profile("ana"), _profile("ben")],
        nights_min=2,
        nights_max=4,
    )


async def _noop_emit(_: object) -> None:
    return None


def test_stub_catalog_loads() -> None:
    cat = load_catalog(str(STUB_CATALOG))
    assert len(cat.destinations) == 3
    for d in cat.destinations:
        assert len(cat.lodgings_for(d.id)) == 2
        assert len(cat.activities_for(d.id)) == 4
    assert cat.lodging("miami-hostel").tier is LodgingTier.BUDGET


def test_lodging_tier_order() -> None:
    assert LodgingTier.UPSCALE.meets(LodgingTier.MID)
    assert not LodgingTier.BUDGET.meets(LodgingTier.MID)
    assert LodgingTier.BUDGET.meets(None)


def test_intake_result_exactly_one() -> None:
    IntakeResult(parsed=_parsed())
    IntakeResult(questions=["What is your budget?"])
    with pytest.raises(ValidationError):
        IntakeResult()
    with pytest.raises(ValidationError):
        IntakeResult(parsed=_parsed(), questions=["Dates?"])


def test_day_plan_rules() -> None:
    DayPlan(day_index=0, activity_ids=["a", "b"])
    with pytest.raises(ValidationError):
        DayPlan(day_index=0, activity_ids=["a", "b", "c"])
    with pytest.raises(ValidationError):
        DayPlan(day_index=0, activity_ids=["a", "a"])


@pytest.mark.parametrize(
    "kw",
    [
        {"budget_max_usd": 0},
        {"available_start": date(2027, 4, 1), "available_end": date(2027, 3, 1)},
        {"private_fields": ["budget_max_usd", "not_a_field"]},
    ],
)
def test_traveler_profile_rejects(kw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _profile("ana", **kw)


def test_group_request_rejects() -> None:
    with pytest.raises(ValidationError):  # too few travelers
        GroupRequest(travelers=[_profile("a")], nights_min=2, nights_max=3)
    with pytest.raises(ValidationError):  # too many travelers
        GroupRequest(
            travelers=[_profile(f"t{i}") for i in range(6)], nights_min=2, nights_max=3
        )
    with pytest.raises(ValidationError):  # duplicate ids
        GroupRequest(
            travelers=[_profile("a"), _profile("a")], nights_min=2, nights_max=3
        )
    with pytest.raises(ValidationError):
        GroupRequest(
            travelers=[_profile("a"), _profile("b")], nights_min=0, nights_max=3
        )
    with pytest.raises(ValidationError):
        GroupRequest(
            travelers=[_profile("a"), _profile("b")], nights_min=4, nights_max=3
        )


def test_to_profile_defaults() -> None:
    p = _parsed().to_profile("ana")
    assert p.id == "ana"
    assert p.private_fields == list(PRIVATE)
    assert p.persona == "neutral"


@pytest.mark.parametrize("viewer", ["ben", "mediator", "critic"])
def test_visible_profile_hides_private_fields(viewer: str) -> None:
    ctx = NegotiationContext(
        group=_group(),
        catalog=load_catalog(),
        feasible=FeasibleSet(destinations={}),
        emit=_noop_emit,
    )
    view = visible_profile(ctx, "ana", viewer)
    for f in PRIVATE:
        assert f not in view
    assert "persona" not in view
    assert view["name"] == "Ana"
    assert "1500" not in str(view) and "miami" not in str(view)


def test_visible_profile_shows_self() -> None:
    ctx = NegotiationContext(
        group=_group(),
        catalog=load_catalog(),
        feasible=FeasibleSet(destinations={}),
        emit=_noop_emit,
    )
    view = visible_profile(ctx, "ana", "ana")
    assert view["budget_max_usd"] == 1500
    assert view["dealbreaker_destination_ids"] == ["miami"]
    assert view["dealbreaker_tags"] == ["nightlife"]


LLM_FILLED: list[type[BaseModel]] = [
    ParsedTraveler,
    IntakeResult,
    Proposal,
    Itinerary,
    DayPlan,
    TravelerVerdict,
    OptionScore,
]


@pytest.mark.parametrize("model", LLM_FILLED, ids=lambda m: m.__name__)
def test_llm_models_build_strict_schema(model: type[BaseModel]) -> None:
    schema = AgentOutputSchema(model).json_schema()
    assert schema["type"] == "object"
