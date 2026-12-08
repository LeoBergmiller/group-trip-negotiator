"""Fallback plan: a valid itinerary built by code when the mediator produced none.

Used by negotiate() when no round yielded a checker-valid option (e.g. the round-1
mediator call failed after its retries). No model calls. Picks the destination +
lodging + nights that covers the most of the travelers' must-do and soft-preference
tags, fills the days with the best-matching affordable activities (then the
cheapest other ones, so no day is left empty when the budget allows), and returns
it only if check_itinerary passes. Every day from 0 to nights is listed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from constraints import checker
from core.schemas import (
    Activity,
    Catalog,
    DayPlan,
    FeasibleSet,
    GroupRequest,
    Itinerary,
    StayWindow,
    Tag,
)

RATIONALE = (
    "Basic plan built by code from the checked options, not negotiated by the "
    "agents. It covers as many of the group's must-dos and preferences as fit "
    "everyone's limits."
)
MUST_WEIGHT = 2  # a must-do tag counts double a soft-preference tag

# Words in a soft-preferences sentence that point to a tag.
_TAG_WORDS: dict[Tag, tuple[str, ...]] = {
    Tag.BEACH: ("beach",),
    Tag.HIKING: ("hike", "hiking"),
    Tag.NATURE: ("nature", "outdoors"),
    Tag.MUSEUMS: ("museum",),
    Tag.HISTORY: ("history", "historic"),
    Tag.ART: ("art", "galler"),
    Tag.FOOD: ("food", "eats", "restaurant", "dining", "cuisine"),
    Tag.NIGHTLIFE: ("nightlife", "bars", "clubs"),
    Tag.LIVE_MUSIC: ("live music", "concert"),
    Tag.SHOPPING: ("shopping",),
    Tag.ADVENTURE: ("adventure", "kayak", "zipline"),
    Tag.RELAXATION: ("relax", "chill", "slow pace"),
    Tag.WELLNESS: ("spa", "wellness", "yoga"),
    Tag.SPORTS: ("sports", "game"),
}
# A clause with one of these is a dislike ("not really into museums"): no tag.
_NEGATION = re.compile(
    r"\b(not|no|never|without|avoid|skip|hate|dislike|rather not)\b|n't", re.IGNORECASE
)


def soft_tags(text: str) -> set[Tag]:
    """Tags a soft-preferences text asks for, ignoring negated clauses."""
    out: set[Tag] = set()
    for clause in re.split(r"[.;!?]|,| but ", text.lower()):
        if not clause.strip() or _NEGATION.search(clause):
            continue
        for tag, words in _TAG_WORDS.items():
            if any(re.search(rf"\b{re.escape(w)}", clause) for w in words):
                out.add(tag)
    return out


@dataclass(frozen=True)
class _Wants:
    must: set[Tag]
    soft: set[Tag]

    def value(self, tags: set[str]) -> int:
        return MUST_WEIGHT * len(self.must & tags) + len((self.soft - self.must) & tags)


def _pack(
    ranked: list[Activity], fillers: list[Activity], n_days: int, money_pp: int
) -> tuple[list[DayPlan], int]:
    """Greedy: best activities first, one full_day or up to two half_days per day,
    at most `n_days` days, total $/person within `money_pp`. Days still empty
    after that get the cheapest affordable `fillers`. Returns all n_days days;
    a day nothing fits is listed with no activities (free time)."""
    days: list[list[Activity]] = []
    spent = 0
    for a in ranked:
        if spent + a.cost_pp_usd > money_pp:
            continue
        if a.duration == "full_day":
            if len(days) >= n_days:
                continue
            days.append([a])
        else:
            open_day = next(
                (d for d in days if len(d) == 1 and d[0].duration == "half_day"), None
            )
            if open_day is not None:
                open_day.append(a)
            elif len(days) < n_days:
                days.append([a])
            else:
                continue
        spent += a.cost_pp_usd
    used = {a.id for d in days for a in d}
    for a in sorted(fillers, key=lambda a: (a.cost_pp_usd, a.id)):
        if len(days) >= n_days:
            break
        if a.id in used or spent + a.cost_pp_usd > money_pp:
            continue
        days.append([a])
        used.add(a.id)
        spent += a.cost_pp_usd
    days += [[] for _ in range(n_days - len(days))]
    plans = [DayPlan(day_index=i, activity_ids=[a.id for a in d]) for i, d in enumerate(days)]
    return plans, spent


def fallback_itinerary(
    group: GroupRequest, catalog: Catalog, feasible: FeasibleSet
) -> Itinerary | None:
    """The best-covering valid itinerary from `feasible`, or None if none passes
    check_itinerary (or the set is empty). Deterministic, no model calls."""
    wants = [_Wants(set(t.must_do_tags), soft_tags(t.soft_preferences)) for t in group.travelers]
    n = len(group.travelers)
    tightest = min(t.budget_max_usd for t in group.travelers)

    candidates: list[tuple[tuple, Itinerary]] = []
    for dest_id, fd in feasible.destinations.items():
        dest = catalog.destination(dest_id)
        # One window per nights value: the earliest start.
        by_nights: dict[int, StayWindow] = {}
        for w in sorted(fd.windows, key=lambda w: w.start_date):
            by_nights.setdefault(w.nights, w)
        acts = [catalog.activity(a) for a in fd.activity_ids]
        for lid in fd.lodging_ids:
            lodging = catalog.lodging(lid)
            base_tags = set(dest.tags) | set(lodging.tags)
            for nights, w in sorted(by_nights.items()):
                base = dest.transport_rt_usd + checker.lodging_share(lodging, nights, n)
                if base > tightest:
                    continue

                def gain(a: Activity) -> int:
                    return sum(x.value(set(a.tags)) for x in wants)

                ranked = sorted(
                    (a for a in acts if gain(a) > 0), key=lambda a: (-gain(a), a.cost_pp_usd, a.id)
                )
                fillers = [a for a in acts if gain(a) == 0]  # no dealbreakers: feasible set
                # Days 0..nights, as the mediator plans them (the checker allows nights + 1).
                days, spent = _pack(ranked, fillers, nights + 1, tightest - base)
                tags = base_tags | {
                    t for d in days for aid in d.activity_ids for t in catalog.activity(aid).tags
                }
                coverage = sum(x.value(tags) for x in wants)
                it = Itinerary(
                    destination_id=dest_id,
                    start_date=w.start_date,
                    nights=nights,
                    lodging_id=lid,
                    days=days,
                    rationale=RATIONALE,
                )
                # Most coverage, then cheapest per person, then earliest and stable ids.
                candidates.append(((-coverage, base + spent, w.start_date, dest_id, lid), it))

    for _, it in sorted(candidates, key=lambda c: c[0]):
        if checker.check_itinerary(it, group, catalog).ok:
            return it
    return None
