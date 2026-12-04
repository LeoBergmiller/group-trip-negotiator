"""Brute-force best itinerary for the least satisfied traveler (eval ground truth)."""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import date
from itertools import combinations

from constraints.checker import check_itinerary, cost_for, feasible_set
from core.schemas import (
    Activity,
    Catalog,
    DayPlan,
    GroupRequest,
    Itinerary,
    TravelerUtility,
)
from evals.satisfaction import activity_score, satisfaction, satisfaction_from_parts

logger = logging.getLogger(__name__)

# (min satisfaction, mean satisfaction, destination, start, nights, lodging,
#  full-day activities, half-day activities)
_Candidate = tuple[
    float, float, str, date, int, str, tuple[Activity, ...], tuple[Activity, ...]
]


def _activity_sets(
    fulls: Sequence[Activity], halves: Sequence[Activity], nights: int
) -> Iterator[tuple[tuple[Activity, ...], tuple[Activity, ...]]]:
    """Every activity set that fills exactly `nights` days, each day being one
    full-day activity or one or two half-day ones, with no repeats.

    f full-day and h half-day activities fit iff f <= nights and the remaining
    d = nights - f days hold them: d <= h <= 2d.
    """
    for f in range(min(len(fulls), nights) + 1):
        d = nights - f
        for h in range(d, min(2 * d, len(halves)) + 1):
            for fc in combinations(fulls, f):
                for hc in combinations(halves, h):
                    yield fc, hc


def _days(
    fulls: Sequence[Activity], halves: Sequence[Activity], nights: int
) -> list[DayPlan]:
    """Canonical schedule: one day per full-day activity, then the half-day
    activities with the first (h - d) days doubled up."""
    groups = [[a.id] for a in fulls]
    d = nights - len(fulls)
    doubled = len(halves) - d
    i = 0
    for k in range(d):
        take = 2 if k < doubled else 1
        groups.append([a.id for a in halves[i : i + take]])
        i += take
    return [DayPlan(day_index=k, activity_ids=g) for k, g in enumerate(groups)]


def _itinerary(c: _Candidate) -> Itinerary:
    _, _, dest, start, nights, lodging, fc, hc = c
    return Itinerary(
        destination_id=dest,
        start_date=start,
        nights=nights,
        lodging_id=lodging,
        days=_days(fc, hc, nights),
        rationale="oracle: max-min satisfaction",
    )


def best_maxmin(
    group: GroupRequest, catalog: Catalog, utilities: list[TravelerUtility]
) -> tuple[Itinerary, float]:
    """Return the feasible itinerary maximizing the minimum utility, and that value.

    Called only by evals. Enumerates the feasible set exhaustively; pure code, no
    model calls, should finish within a few seconds per group. Uses the hidden
    TravelerUtility ground truth, so neither its inputs nor its output may ever be
    passed to an agent or the UI.

    Search, exact over feasible_set(group, catalog): every destination x allowed
    lodging x nights value (the first valid start date for that many nights;
    satisfaction does not depend on the date) x every activity set that fills
    exactly `nights` days (each day 1 full-day or 1-2 half-day activities, no
    repeats). Day order and grouping change neither satisfaction nor
    check_itinerary, so one canonical schedule per set covers every schedule.
    Safe pruning: skip a lodging when transport + lodging share is already over
    the smallest budget, and a set when its total cost is.

    Candidates are ranked by (min satisfaction, mean satisfaction), highest first,
    and check_itinerary is run top-down; the first one that passes is returned.
    Ties beyond that keep catalog order. The float is min satisfaction as
    computed by evals.satisfaction.satisfaction. Raises ValueError if the feasible
    set is empty or no candidate passes check_itinerary.
    """
    t0 = time.perf_counter()
    fs = feasible_set(group, catalog)
    if fs.is_empty:
        raise ValueError(f"no feasible itinerary: {fs.binding_constraint}")

    by_id = {u.traveler_id: u for u in utilities}
    us = [by_id[t.id] for t in group.travelers]
    n = len(group.travelers)
    min_budget = min(t.budget_max_usd for t in group.travelers)

    candidates: list[_Candidate] = []
    per_dest: Counter[str] = Counter()
    for dest_id, fd in fs.destinations.items():
        acts = [catalog.activity(a) for a in fd.activity_ids]
        fulls = [a for a in acts if a.duration == "full_day"]
        halves = [a for a in acts if a.duration == "half_day"]
        score = {a.id: [activity_score(a, u) for u in us] for a in acts}
        dest_w = [u.destination_weights.get(dest_id, 0.0) for u in us]

        starts: dict[int, date] = {}
        for w in fd.windows:
            starts.setdefault(w.nights, w.start_date)

        for nights, start in sorted(starts.items()):
            # Per set: activity cost and per-traveler activity-score sums, summed
            # in schedule order so the value matches satisfaction() exactly.
            sets = []
            for fc, hc in _activity_sets(fulls, halves, nights):
                chosen = fc + hc
                sums = [sum(score[a.id][i] for a in chosen) for i in range(len(us))]
                cost = sum(a.cost_pp_usd for a in chosen)
                sets.append((fc, hc, cost, sums, len(chosen)))

            for lodging_id in fd.lodging_ids:
                shell = Itinerary(
                    destination_id=dest_id,
                    start_date=start,
                    nights=nights,
                    lodging_id=lodging_id,
                    days=[],
                    rationale="",
                )
                base = cost_for(shell, group.travelers[0], catalog, n).total
                if base > min_budget:
                    continue
                tier = catalog.lodging(lodging_id).tier
                tier_w = [u.tier_weights.get(tier, 0.0) for u in us]
                for fc, hc, cost, sums, k in sets:
                    if base + cost > min_budget:
                        continue
                    sats = [
                        satisfaction_from_parts(s / k, lw, dw)
                        for s, lw, dw in zip(sums, tier_w, dest_w, strict=True)
                    ]
                    candidates.append(
                        (
                            min(sats),
                            sum(sats) / n,
                            dest_id,
                            start,
                            nights,
                            lodging_id,
                            fc,
                            hc,
                        )
                    )
                    per_dest[dest_id] += 1

    candidates.sort(key=lambda c: (-c[0], -c[1]))  # stable: catalog order on ties
    for checked, c in enumerate(candidates, start=1):
        it = _itinerary(c)
        if check_itinerary(it, group, catalog).ok:
            value = min(satisfaction(it, u, catalog) for u in us)
            logger.info(
                "oracle: %d candidates %s, checked %d, best min=%.4f in %.2fs",
                len(candidates),
                dict(per_dest),
                checked,
                value,
                time.perf_counter() - t0,
            )
            return it, value
    raise ValueError(
        f"no candidate passes check_itinerary ({len(candidates)} tried: {dict(per_dest)})"
    )
