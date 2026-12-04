"""Hidden-utility scoring: how satisfied a synthetic traveler is with an itinerary.

Eval-only. TravelerUtility is ground truth that no agent or UI may ever see.
"""

from __future__ import annotations

from typing import TypedDict

from constraints.checker import check_itinerary
from core.schemas import Activity, Catalog, GroupRequest, Itinerary, TravelerUtility


class GroupScores(TypedDict):
    per_traveler: dict[str, float]
    min: float
    mean: float
    max: float
    spread: float
    hard_ok: bool


def activity_score(activity: Activity, utility: TravelerUtility) -> float:
    """Mean of utility.tag_weights.get(tag, 0) over the activity's tags (0 if none)."""
    if not activity.tags:
        return 0.0
    return sum(utility.tag_weights.get(t, 0.0) for t in activity.tags) / len(
        activity.tags
    )


def slots(activity: Activity) -> int:
    """Half-day slots an activity fills: 1 for half_day, 2 for full_day."""
    return 2 if activity.duration == "full_day" else 1


def slot_count(nights: int) -> int:
    """Half-day slots in a trip: 2 per day, nights + 1 days."""
    return 2 * (nights + 1)


def satisfaction_from_parts(a: float, lodging: float, dest: float) -> float:
    """(0.6*A + 0.2*L + 0.2*D + 1) / 2, clamped to [0, 1]. Shared with the oracle."""
    raw = 0.6 * a + 0.2 * lodging + 0.2 * dest
    return (min(1.0, max(-1.0, raw)) + 1.0) / 2.0


def satisfaction(it: Itinerary, utility: TravelerUtility, catalog: Catalog) -> float:
    """Deterministic satisfaction of one traveler with `it`, in [0, 1].

    - activity score = mean of utility.tag_weights.get(tag, 0) over the activity's
      tags (0 for an untagged activity)
    - the trip has 2*(nights+1) half-day slots. A half_day activity fills 1 slot
      with its activity score, a full_day activity fills 2 slots, each with its
      score; empty slots score 0. A = (sum over filled slots) / (2*(nights+1)).
      So doing less is never rewarded: dropping an activity or leaving a day empty
      only moves A toward 0. An activity scheduled twice counts twice.
    - L = utility.tier_weights.get(lodging tier, 0)
    - D = utility.destination_weights.get(destination id, 0)
    - raw = 0.6*A + 0.2*L + 0.2*D, in [-1, 1] for any checker-valid itinerary
      (clamped for over-filled invalid ones); result = (raw + 1) / 2

    Day order, day grouping and dates do not affect the score. Raises KeyError for
    ids that are not in the catalog (group_scores handles that case).
    """
    acts = [catalog.activity(a) for day in it.days for a in day.activity_ids]
    filled = sum(slots(x) * activity_score(x, utility) for x in acts)
    a = filled / slot_count(it.nights)
    lodging = utility.tier_weights.get(catalog.lodging(it.lodging_id).tier, 0.0)
    dest = utility.destination_weights.get(it.destination_id, 0.0)
    return satisfaction_from_parts(a, lodging, dest)


def group_scores(
    it: Itinerary,
    group: GroupRequest,
    utilities: list[TravelerUtility],
    catalog: Catalog,
) -> GroupScores:
    """Per-traveler satisfaction plus min, mean, max, spread (max - min), hard_ok.

    hard_ok is check_itinerary(...).ok. When it is False, every traveler counts as
    0.0 everywhere: per_traveler, min, mean, max and spread are all 0.0.
    """
    check = check_itinerary(it, group, catalog)
    if check.ok:
        by_id = {u.traveler_id: u for u in utilities}
        per = {t.id: satisfaction(it, by_id[t.id], catalog) for t in group.travelers}
    else:
        per = dict.fromkeys((t.id for t in group.travelers), 0.0)
    lo, hi = min(per.values()), max(per.values())
    return GroupScores(
        per_traveler=per,
        min=lo,
        mean=sum(per.values()) / len(per),
        max=hi,
        spread=hi - lo,
        hard_ok=check.ok,
    )
