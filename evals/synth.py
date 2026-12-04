"""Synthetic traveler groups with hidden utilities and a planted feasible itinerary.

Seeded and deterministic. Every random draw comes from an ordered list (never a set),
so the same seed gives the same group in any process.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

from constraints.checker import cost_for
from core.schemas import (
    Activity,
    Catalog,
    DayPlan,
    Destination,
    GroupRequest,
    Itinerary,
    LodgingTier,
    Tag,
    TravelerProfile,
    TravelerUtility,
)

NAMES = [
    "Ana", "Ben", "Cleo", "Dev", "Eli", "Farah", "Gus", "Hana", "Ivan", "June",
    "Kai", "Lena", "Marco", "Nia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Theo",
]  # fmt: skip

TAG_WORDS: dict[Tag, str] = {
    Tag.BEACH: "the beach",
    Tag.HIKING: "hiking",
    Tag.NATURE: "nature",
    Tag.MUSEUMS: "museums",
    Tag.HISTORY: "history",
    Tag.ART: "art",
    Tag.FOOD: "good food",
    Tag.NIGHTLIFE: "nightlife",
    Tag.LIVE_MUSIC: "live music",
    Tag.SHOPPING: "shopping",
    Tag.ADVENTURE: "adventure stuff",
    Tag.RELAXATION: "relaxing",
    Tag.WELLNESS: "spa and wellness",
    Tag.SPORTS: "sports",
}

TIER_WORDS: dict[LodgingTier, str] = {
    LodgingTier.BUDGET: "happy with simple, cheap places",
    LodgingTier.MID: "prefers mid-range places",
    LodgingTier.UPSCALE: "likes nicer, upscale places",
}

PLANT_START = date(2027, 3, 1)
PLANT_START_SPREAD_DAYS = 180
STRONG_LIKE = 0.8  # likes at or above this read as "loves"
TIER_MENTION = 0.25  # a tier weight at or above this is mentioned
DEST_MENTION = 0.35  # a destination weight at or above this is mentioned
DEALBREAKER_P = 0.4


@dataclass(frozen=True)
class SynthGroup:
    group: GroupRequest
    utilities: list[TravelerUtility]
    planted: Itinerary
    descriptions: dict[str, str]  # traveler_id -> what they'd type at intake


def _join(words: list[str]) -> str:
    if len(words) <= 2:
        return " and ".join(words)
    return ", ".join(words[:-1]) + f", and {words[-1]}"


def _fmt_date(d: date, with_year: bool) -> str:
    return f"{d:%B} {d.day}, {d.year}" if with_year else f"{d:%B} {d.day}"


# ------------------------------------------------------------------- planted


def _schedule(rng: random.Random, acts: list[Activity], nights: int) -> list[DayPlan]:
    """A random valid schedule: nights or nights + 1 planned days, each one full-day
    or one or two half-day activities, no repeats."""
    fulls = [a for a in acts if a.duration == "full_day"]
    halves = [a for a in acts if a.duration == "half_day"]
    rng.shuffle(fulls)
    rng.shuffle(halves)
    days: list[DayPlan] = []
    for k in range(rng.randint(nights, nights + 1)):
        if fulls and (not halves or rng.random() < 0.3):
            ids = [fulls.pop().id]
        elif halves:
            take = 2 if len(halves) >= 2 and rng.random() < 0.6 else 1
            ids = [halves.pop().id for _ in range(take)]
        else:
            break
        days.append(DayPlan(day_index=k, activity_ids=ids))
    return days


def _plant(rng: random.Random, catalog: Catalog) -> tuple[Destination, Itinerary]:
    dest = rng.choice(catalog.destinations)
    lo, hi = max(2, dest.min_nights), min(4, dest.max_nights)
    if lo > hi:
        raise ValueError(f"{dest.id} allows no stay of 2-4 nights")
    nights = rng.randint(lo, hi)
    lodging = rng.choice(catalog.lodgings_for(dest.id))
    start = PLANT_START + timedelta(days=rng.randint(0, PLANT_START_SPREAD_DAYS))
    it = Itinerary(
        destination_id=dest.id,
        start_date=start,
        nights=nights,
        lodging_id=lodging.id,
        days=_schedule(rng, catalog.activities_for(dest.id), nights),
        rationale="planted",
    )
    return dest, it


def _used_tags(it: Itinerary, catalog: Catalog) -> list[Tag]:
    tags = list(catalog.lodging(it.lodging_id).tags)
    for d in it.days:
        for a in d.activity_ids:
            tags += catalog.activity(a).tags
    return tags


# ----------------------------------------------------------------- utilities


def _utility(
    rng: random.Random,
    tid: str,
    shared: list[Tag],
    catalog: Catalog,
    planted_tags: list[Tag],
) -> tuple[TravelerUtility, list[Tag], list[Tag], list[Tag]]:
    """Likes: one of the group's two shared tags + 1-2 own tags (so likes overlap
    only partly). Dislikes: 1-2 other tags. Noise everywhere else.

    With probability DEALBREAKER_P the first dislike is drawn from tags the planted
    itinerary does not use, weighted strongly (-1.0 to -0.7), and becomes the
    traveler's dealbreaker. Returns (utility, likes, dislikes, dealbreakers).
    """
    tags = list(Tag)
    own = [t for t in tags if t not in shared]
    likes = [rng.choice(shared), *rng.sample(own, rng.randint(1, 2))]
    n_dislikes = rng.randint(1, 2)
    dealbreakers: list[Tag] = []
    if rng.random() < DEALBREAKER_P:
        unused = [t for t in tags if t not in likes and t not in planted_tags]
        if unused:
            dealbreakers = [rng.choice(unused)]
    rest = [t for t in tags if t not in likes and t not in dealbreakers]
    dislikes = dealbreakers + rng.sample(rest, n_dislikes - len(dealbreakers))
    weights: dict[Tag, float] = {}
    for t in tags:
        if t in dealbreakers:
            w = rng.uniform(-1.0, -0.7)
        elif t in likes:
            w = rng.uniform(0.6, 1.0)
        elif t in dislikes:
            w = rng.uniform(-1.0, -0.4)
        else:
            w = rng.uniform(-0.2, 0.2)
        weights[t] = round(w, 3)
    util = TravelerUtility(
        traveler_id=tid,
        tag_weights=weights,
        tier_weights={t: round(rng.uniform(-0.5, 0.5), 3) for t in LodgingTier},
        destination_weights={
            d.id: round(rng.uniform(-0.5, 0.5), 3) for d in catalog.destinations
        },
    )
    return util, likes, dislikes, dealbreakers


def _top(weights: dict, threshold: float):
    """The key with the highest weight, if that weight reaches `threshold`."""
    best = max(weights, key=lambda k: weights[k])
    return best if weights[best] >= threshold else None


# ---------------------------------------------------------------------- text


def _soft_preferences(
    util: TravelerUtility,
    likes: list[Tag],
    open_dislikes: list[Tag],
    catalog: Catalog,
) -> str:
    """Shared with the group: likes, non-dealbreaker dislikes, lodging and place
    leanings. No numbers, no budget, no dealbreakers."""
    loves = [t for t in likes if util.tag_weights[t] >= STRONG_LIKE]
    fond = [t for t in likes if t not in loves]
    parts = []
    if loves:
        parts.append("loves " + _join([TAG_WORDS[t] for t in loves]))
    if fond:
        parts.append("likes " + _join([TAG_WORDS[t] for t in fond]))
    if open_dislikes:
        parts.append("not into " + _join([TAG_WORDS[t] for t in open_dislikes]))
    if (tier := _top(util.tier_weights, TIER_MENTION)) is not None:
        parts.append(TIER_WORDS[tier])
    if (dest := _top(util.destination_weights, DEST_MENTION)) is not None:
        parts.append(f"would love to see {catalog.destination(dest).name}")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:]


def _description(
    rng: random.Random,
    profile: TravelerProfile,
    util: TravelerUtility,
    likes: list[Tag],
    open_dislikes: list[Tag],
    catalog: Catalog,
) -> str:
    """What the traveler would type into their private intake chat."""
    with_year = rng.random() < 0.5
    start = _fmt_date(profile.available_start, with_year=False)
    end = _fmt_date(profile.available_end, with_year)
    b = f"${profile.budget_max_usd:,}"
    loves = [TAG_WORDS[t] for t in likes if util.tag_weights[t] >= STRONG_LIKE]
    fond = [TAG_WORDS[t] for t in likes if util.tag_weights[t] < STRONG_LIKE]

    s = [
        rng.choice(
            [
                f"Hi! I'm {profile.name}.",
                f"Hey, {profile.name} here.",
                f"{profile.name} here!",
            ]
        ),
        rng.choice(
            [
                f"I can spend up to {b} total.",
                f"My budget is about {b} all in, that's my max.",
                f"I don't want to go over {b} for the whole trip.",
            ]
        ),
        rng.choice(
            [
                f"I'm free from {start} to {end}.",
                f"I can travel between {start} and {end}.",
                f"My calendar is open {start} through {end}.",
            ]
        ),
    ]
    if loves:
        s.append(f"I really love {_join(loves)}.")
    if fond:
        s.append(f"I'd also like {_join(fond)}." if loves else f"I like {_join(fond)}.")
    if open_dislikes:
        s.append(f"I'm not really into {_join([TAG_WORDS[t] for t in open_dislikes])}.")
    for t in profile.dealbreaker_tags:
        s.append(
            rng.choice(
                [
                    f"Absolutely no {TAG_WORDS[t]} for me.",
                    f"Hard no on {TAG_WORDS[t]}.",
                    f"I won't do anything with {TAG_WORDS[t]}, that's a dealbreaker.",
                ]
            )
        )
    if (tier := _top(util.tier_weights, TIER_MENTION)) is not None:
        s.append(
            {
                LodgingTier.BUDGET: "Cheap and simple places are totally fine.",
                LodgingTier.MID: "Somewhere mid-range to stay is ideal.",
                LodgingTier.UPSCALE: "I'd love a nicer place to stay.",
            }[tier]
        )
    if (dest := _top(util.destination_weights, DEST_MENTION)) is not None:
        s.append(f"I've always wanted to go to {catalog.destination(dest).name}.")
    return " ".join(s)


# ---------------------------------------------------------------------- main


def generate_group(
    seed: int,
    n_travelers: int,
    catalog: Catalog,
    persona_for: str | None = None,
) -> SynthGroup:
    """A synthetic group of `n_travelers` (2-5) that has at least one feasible trip.

    Planted itinerary first (random destination, lodging, 2-4 nights, valid
    schedule), then travelers built around it: every availability contains the
    planted window plus 0-6 extra days on each side, every budget is the planted
    per-person cost x uniform(1.05, 1.40) rounded to $25 (never below the cost),
    and a dealbreaker (probability 0.4) is only ever a strongly disliked tag
    (weight -1.0 to -0.7) that the planted itinerary does not use. Group nights
    range is within 2-4 and contains the planted nights. persona_for: a traveler id
    that gets persona="assertive".
    """
    rng = random.Random(seed)
    _, planted = _plant(rng, catalog)
    cost = cost_for(planted, None, catalog, n_travelers).total  # type: ignore[arg-type]
    plant_end = planted.start_date + timedelta(days=planted.nights)
    used = _used_tags(planted, catalog)

    names = rng.sample(NAMES, n_travelers)
    ids = [n.lower() for n in names]
    if persona_for is not None and persona_for not in ids:
        raise ValueError(f"persona_for={persona_for!r} is not one of {ids}")
    shared = rng.sample(list(Tag), 2)

    travelers, utilities, descriptions = [], [], {}
    for name, tid in zip(names, ids, strict=True):
        util, likes, dislikes, dealbreakers = _utility(rng, tid, shared, catalog, used)
        open_dislikes = [t for t in dislikes if t not in dealbreakers]

        budget = round(cost * rng.uniform(1.05, 1.40) / 25) * 25
        while budget < cost:
            budget += 25
        profile = TravelerProfile(
            id=tid,
            name=name,
            budget_max_usd=budget,
            available_start=planted.start_date - timedelta(days=rng.randint(0, 6)),
            available_end=plant_end + timedelta(days=rng.randint(0, 6)),
            dealbreaker_tags=dealbreakers,
            soft_preferences=_soft_preferences(util, likes, open_dislikes, catalog),
            persona="assertive" if tid == persona_for else "neutral",
        )
        travelers.append(profile)
        utilities.append(util)
        descriptions[tid] = _description(
            rng, profile, util, likes, open_dislikes, catalog
        )

    group = GroupRequest(
        travelers=travelers,
        nights_min=rng.randint(2, planted.nights),
        nights_max=rng.randint(planted.nights, 4),
    )
    return SynthGroup(group, utilities, planted, descriptions)
