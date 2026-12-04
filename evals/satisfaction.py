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


def satisfaction_from_parts(a: float, lodging: float, dest: float) -> float:
    """(0.6*A + 0.2*L + 0.2*D + 1) / 2. Shared by satisfaction() and the oracle."""
    return (0.6 * a + 0.2 * lodging + 0.2 * dest + 1.0) / 2.0


def satisfaction(it: Itinerary, utility: TravelerUtility, catalog: Catalog) -> float:
    """Deterministic satisfaction of one traveler with `it`, in [0, 1].

    - activity score = mean of utility.tag_weights.get(tag, 0) over the activity's
      tags (0 for an untagged activity)
    - A = mean activity score over every scheduled activity (0 if there are none);
      an activity scheduled twice counts twice
    - L = utility.tier_weights.get(lodging tier, 0)
    - D = utility.destination_weights.get(destination id, 0)
    - raw = 0.6*A + 0.2*L + 0.2*D, in [-1, 1]; result = (raw + 1) / 2

    Day order, day grouping and dates do not affect the score. Raises KeyError for
    ids that are not in the catalog (group_scores handles that case).
    """
    acts = [catalog.activity(a) for day in it.days for a in day.activity_ids]
    a = sum(activity_score(x, utility) for x in acts) / len(acts) if acts else 0.0
    lodging = utility.tier_weights.get(catalog.lodging(it.lodging_id).tier, 0.0)
    dest = utility.destination_weights.get(it.destination_id, 0.0)
    return satisfaction_from_parts(a, lodging, dest)


def group_scores(
    it: Itinerary,
    group: GroupRequest,
    utilities: list[TravelerUtility],
    catalog: Catalog,
) -> GroupScores:
    """Per-traveler satisfaction plus min, max, spread (max - min) and hard_ok.

    hard_ok is check_itinerary(...).ok. When it is False, `min` is 0.0 (every
    traveler counts as 0 for the min); per_traveler, max and spread still report
    the raw scores. If the itinerary uses ids missing from the catalog, raw scores
    can't be computed, so every per-traveler score is 0.0.
    """
    by_id = {u.traveler_id: u for u in utilities}
    check = check_itinerary(it, group, catalog)
    unknown_ids = not (
        catalog.has_lodging(it.lodging_id)
        and all(catalog.has_activity(a) for d in it.days for a in d.activity_ids)
    )
    per = {
        t.id: 0.0 if unknown_ids else satisfaction(it, by_id[t.id], catalog)
        for t in group.travelers
    }
    lo, hi = min(per.values()), max(per.values())
    return GroupScores(
        per_traveler=per,
        min=lo if check.ok else 0.0,
        max=hi,
        spread=hi - lo,
        hard_ok=check.ok,
    )
