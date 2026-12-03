"""Shared data contract for every module: catalog, travelers, plans, checks, events.

Models marked `# LLM-filled` are used as Agents SDK `output_type`s. They must stay
strict-JSON-schema friendly: no sets, no dict fields, no free-form `Any`.
"""

from __future__ import annotations

import json
from datetime import date
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

_FROZEN = ConfigDict(frozen=True, extra="forbid")


# ---------------------------------------------------------------- vocabulary


class Tag(StrEnum):
    BEACH = "beach"
    HIKING = "hiking"
    NATURE = "nature"
    MUSEUMS = "museums"
    HISTORY = "history"
    ART = "art"
    FOOD = "food"
    NIGHTLIFE = "nightlife"
    LIVE_MUSIC = "live_music"
    SHOPPING = "shopping"
    ADVENTURE = "adventure"
    RELAXATION = "relaxation"
    WELLNESS = "wellness"
    SPORTS = "sports"


class LodgingTier(StrEnum):
    """Ordered: budget < mid < upscale. Compare with `rank` / `meets`."""

    BUDGET = "budget"
    MID = "mid"
    UPSCALE = "upscale"

    @property
    def rank(self) -> int:
        return _TIER_ORDER.index(self)

    def meets(self, minimum: LodgingTier | None) -> bool:
        """True if this tier is at least `minimum` (None means no minimum)."""
        return minimum is None or self.rank >= minimum.rank


_TIER_ORDER: tuple[LodgingTier, ...] = (
    LodgingTier.BUDGET,
    LodgingTier.MID,
    LodgingTier.UPSCALE,
)


# ------------------------------------------------------------------- catalog


class Destination(BaseModel):
    model_config = _FROZEN

    id: str
    name: str
    region: str
    transport_rt_usd: int = Field(ge=0)
    tags: list[Tag]
    min_nights: int = Field(ge=1)
    max_nights: int = Field(ge=1)

    @model_validator(mode="after")
    def _nights_order(self) -> Self:
        if self.min_nights > self.max_nights:
            raise ValueError("min_nights must be <= max_nights")
        return self


class Lodging(BaseModel):
    model_config = _FROZEN

    id: str
    destination_id: str
    name: str
    tier: LodgingTier
    price_per_night_usd: int = Field(ge=0)
    sleeps: int = Field(ge=1)
    tags: list[Tag]


class Activity(BaseModel):
    model_config = _FROZEN

    id: str
    destination_id: str
    name: str
    tags: list[Tag]
    cost_pp_usd: int = Field(ge=0)
    duration: Literal["half_day", "full_day"]


class Catalog(BaseModel):
    """The only source of venues and prices. Ids are unique across each list."""

    model_config = ConfigDict(frozen=True)  # extra keys (e.g. "_note") are ignored

    destinations: list[Destination]
    lodgings: list[Lodging]
    activities: list[Activity]

    _dest: dict[str, Destination] = PrivateAttr(default_factory=dict)
    _lodg: dict[str, Lodging] = PrivateAttr(default_factory=dict)
    _act: dict[str, Activity] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _index(self) -> Self:
        for name, items in (
            ("destination", self.destinations),
            ("lodging", self.lodgings),
            ("activity", self.activities),
        ):
            ids = [i.id for i in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {name} ids")
        self._dest = {d.id: d for d in self.destinations}
        self._lodg = {x.id: x for x in self.lodgings}
        self._act = {a.id: a for a in self.activities}
        for item in (*self.lodgings, *self.activities):
            if item.destination_id not in self._dest:
                raise ValueError(
                    f"{item.id}: unknown destination {item.destination_id}"
                )
        return self

    def destination(self, destination_id: str) -> Destination:
        return self._dest[destination_id]

    def lodging(self, lodging_id: str) -> Lodging:
        return self._lodg[lodging_id]

    def activity(self, activity_id: str) -> Activity:
        return self._act[activity_id]

    def has_destination(self, destination_id: str) -> bool:
        return destination_id in self._dest

    def has_lodging(self, lodging_id: str) -> bool:
        return lodging_id in self._lodg

    def has_activity(self, activity_id: str) -> bool:
        return activity_id in self._act

    def lodgings_for(self, destination_id: str) -> list[Lodging]:
        return [x for x in self.lodgings if x.destination_id == destination_id]

    def activities_for(self, destination_id: str) -> list[Activity]:
        return [a for a in self.activities if a.destination_id == destination_id]


# ----------------------------------------------------------------- travelers

DEFAULT_PRIVATE_FIELDS: tuple[str, ...] = (
    "budget_max_usd",
    "dealbreaker_tags",
    "dealbreaker_destination_ids",
)


def _check_budget_and_dates(budget: int, start: date, end: date) -> None:
    if budget <= 0:
        raise ValueError("budget_max_usd must be > 0")
    if start > end:
        raise ValueError("available_start must be <= available_end")


class TravelerProfile(BaseModel):
    model_config = _FROZEN

    id: str
    name: str
    budget_max_usd: int
    available_start: date
    available_end: date
    must_do_tags: list[Tag] = Field(default_factory=list)
    must_do_notes: list[str] = Field(default_factory=list)
    dealbreaker_tags: list[Tag] = Field(default_factory=list)
    dealbreaker_destination_ids: list[str] = Field(default_factory=list)
    min_lodging_tier: LodgingTier | None = None
    soft_preferences: str = ""
    private_fields: list[str] = Field(
        default_factory=lambda: list(DEFAULT_PRIVATE_FIELDS)
    )
    persona: Literal["neutral", "assertive"] = "neutral"  # eval-only

    @model_validator(mode="after")
    def _validate(self) -> Self:
        _check_budget_and_dates(
            self.budget_max_usd, self.available_start, self.available_end
        )
        unknown = set(self.private_fields) - set(type(self).model_fields)
        if unknown:
            raise ValueError(
                f"private_fields not on TravelerProfile: {sorted(unknown)}"
            )
        return self


class ParsedTraveler(BaseModel):  # LLM-filled
    """What intake extracts from free text. Code sets id, private_fields, persona."""

    model_config = _FROZEN

    name: str
    budget_max_usd: int
    available_start: date
    available_end: date
    must_do_tags: list[Tag] = Field(default_factory=list)
    must_do_notes: list[str] = Field(default_factory=list)
    dealbreaker_tags: list[Tag] = Field(default_factory=list)
    dealbreaker_destination_ids: list[str] = Field(default_factory=list)
    min_lodging_tier: LodgingTier | None = None
    soft_preferences: str = ""

    @model_validator(mode="after")
    def _validate(self) -> Self:
        _check_budget_and_dates(
            self.budget_max_usd, self.available_start, self.available_end
        )
        return self

    def to_profile(self, traveler_id: str) -> TravelerProfile:
        """Default private_fields and persona="neutral" come from TravelerProfile."""
        return TravelerProfile(id=traveler_id, **self.model_dump())


class IntakeResult(BaseModel):  # LLM-filled
    """Either a parsed traveler, or clarifying questions. Never both, never neither."""

    model_config = _FROZEN

    parsed: ParsedTraveler | None = None
    questions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _exactly_one(self) -> Self:
        if (self.parsed is None) == (not self.questions):
            raise ValueError("exactly one of parsed / questions must be non-empty")
        return self


class GroupRequest(BaseModel):
    model_config = _FROZEN

    travelers: list[TravelerProfile] = Field(min_length=2, max_length=5)
    nights_min: int
    nights_max: int

    @model_validator(mode="after")
    def _validate(self) -> Self:
        ids = [t.id for t in self.travelers]
        if len(ids) != len(set(ids)):
            raise ValueError("traveler ids must be unique")
        if not 1 <= self.nights_min <= self.nights_max:
            raise ValueError("need 1 <= nights_min <= nights_max")
        return self

    def traveler(self, traveler_id: str) -> TravelerProfile:
        for t in self.travelers:
            if t.id == traveler_id:
                return t
        raise KeyError(traveler_id)


class Scenario(BaseModel):
    """A preset group for the UI's one-click demos."""

    model_config = _FROZEN

    id: str
    title: str
    description: str
    group: GroupRequest


class TravelerUtility(BaseModel):
    """Hidden ground truth for evals and the oracle. Never shown to any agent."""

    model_config = _FROZEN

    traveler_id: str
    tag_weights: dict[Tag, float] = Field(default_factory=dict)
    tier_weights: dict[LodgingTier, float] = Field(default_factory=dict)
    destination_weights: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _tag_range(self) -> Self:
        bad = {k: v for k, v in self.tag_weights.items() if not -1.0 <= v <= 1.0}
        if bad:
            raise ValueError(f"tag_weights must be in [-1, 1]: {bad}")
        return self


# --------------------------------------------------------------------- plans


class DayPlan(BaseModel):  # LLM-filled
    """Half/full-day duration rules need catalog data; the checker enforces them."""

    model_config = _FROZEN

    day_index: int = Field(ge=0)
    activity_ids: list[str] = Field(max_length=2)

    @model_validator(mode="after")
    def _no_dupes(self) -> Self:
        if len(self.activity_ids) != len(set(self.activity_ids)):
            raise ValueError("duplicate activity ids in a day")
        return self


class Itinerary(BaseModel):  # LLM-filled
    model_config = _FROZEN

    destination_id: str
    start_date: date
    nights: int = Field(ge=1)
    lodging_id: str
    days: list[DayPlan]
    rationale: str


class Proposal(BaseModel):  # LLM-filled
    model_config = _FROZEN

    round: int = Field(ge=1)
    options: list[Itinerary] = Field(min_length=1, max_length=3)


class OptionScore(BaseModel):  # LLM-filled
    model_config = _FROZEN

    option_index: int = Field(ge=0)
    score: int = Field(ge=0, le=10)
    objections: list[str]


class TravelerVerdict(BaseModel):  # LLM-filled
    model_config = _FROZEN

    traveler_id: str
    scores: list[OptionScore]
    concessions: list[str]
    follow_up_answer: str | None = None


# -------------------------------------------------------------------- checks


class Violation(BaseModel):
    model_config = _FROZEN

    kind: Literal["budget", "dates", "dealbreaker", "catalog", "structure"]
    traveler_id: str | None = None
    detail: str


class CostBreakdown(BaseModel):
    """USD per person."""

    model_config = _FROZEN

    transport: int
    lodging_share: int
    activities: int
    total: int


class CheckResult(BaseModel):
    model_config = _FROZEN

    ok: bool
    violations: list[Violation]
    cost_per_traveler: dict[str, CostBreakdown]


class StayWindow(BaseModel):
    model_config = _FROZEN

    start_date: date
    nights: int = Field(ge=1)


class FeasibleDestination(BaseModel):
    model_config = _FROZEN

    lodging_ids: list[str]
    activity_ids: list[str]
    windows: list[StayWindow]


class FeasibleSet(BaseModel):
    """Keyed by destination id. `binding_constraint` explains why it is empty."""

    model_config = _FROZEN

    destinations: dict[str, FeasibleDestination]
    binding_constraint: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.destinations


class CriticReport(BaseModel):
    model_config = _FROZEN

    check: CheckResult
    fairness_score: float | None = None
    verdict: Literal["pass", "revise"]
    feedback: list[str]


# ------------------------------------------------------------ run telemetry


class Usage(BaseModel):
    model_config = _FROZEN

    agent: str
    input_tokens: int
    output_tokens: int
    latency_ms: int


class NegotiationEvent(BaseModel):
    """Streamed to the UI. Build `payload` with `model.model_dump(mode="json")`."""

    model_config = _FROZEN

    type: Literal[
        "round_start",
        "proposal",
        "verdict",
        "clarification",
        "critic",
        "final",
        "error",
    ]
    round: int
    payload: dict[str, Any]
    ts: float

    @model_validator(mode="after")
    def _json_payload(self) -> Self:
        try:
            json.dumps(self.payload)
        except TypeError as e:
            raise ValueError(f"payload is not JSON-serializable: {e}") from e
        return self


class NegotiationResult(BaseModel):
    model_config = _FROZEN

    itinerary: Itinerary | None
    check: CheckResult | None
    rounds: int
    deadlock: bool
    verdicts: list[TravelerVerdict]
    usage: list[Usage]
    wall_ms: int
