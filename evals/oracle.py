"""Brute-force best itinerary for the least satisfied traveler (eval ground truth).

Also exposes the candidate enumeration shared with evals.baselines.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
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
from evals.satisfaction import (
    activity_score,
    satisfaction,
    satisfaction_from_parts,
    slot_count,
    slots,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    """One (destination, lodging, nights, activity set). `starts` lists every valid
    start date for that many nights; satisfaction does not depend on the date."""

    destination_id: str
    lodging_id: str
    nights: int
    starts: tuple[date, ...]
    fulls: tuple[Activity, ...]
    halves: tuple[Activity, ...]

    def itinerary(self, start: date | None = None, rationale: str = "") -> Itinerary:
        return Itinerary(
            destination_id=self.destination_id,
            start_date=start or self.starts[0],
            nights=self.nights,
            lodging_id=self.lodging_id,
            days=canonical_days(self.fulls, self.halves),
            rationale=rationale,
        )


def fits(n_full: int, n_half: int, nights: int) -> bool:
    """f full-day + h half-day activities fit in nights + 1 days (one full-day or up
    to two half-day activities per day, empty days allowed) iff f + ceil(h/2) <=
    nights + 1."""
    return n_full + -(-n_half // 2) <= nights + 1


def activity_sets(
    fulls: Sequence[Activity], halves: Sequence[Activity], nights: int
) -> Iterator[tuple[tuple[Activity, ...], tuple[Activity, ...]]]:
    """Every activity set (including the empty one) that fits in nights + 1 days."""
    days = nights + 1
    for f in range(min(len(fulls), days) + 1):
        for h in range(min(len(halves), 2 * (days - f)) + 1):
            for fc in combinations(fulls, f):
                for hc in combinations(halves, h):
                    yield fc, hc


def canonical_days(
    fulls: Sequence[Activity], halves: Sequence[Activity]
) -> list[DayPlan]:
    """One day per full-day activity, then half-day activities two per day. Uses the
    fewest days; trailing days of the trip stay unplanned (empty is allowed)."""
    groups = [[a.id] for a in fulls]
    groups += [[a.id for a in halves[i : i + 2]] for i in range(0, len(halves), 2)]
    return [DayPlan(day_index=k, activity_ids=g) for k, g in enumerate(groups)]


def enumerate_candidates(group: GroupRequest, catalog: Catalog) -> list[Candidate]:
    """Every candidate in the feasible set that the budget pre-filter keeps.

    Covers every destination x allowed lodging x nights value x activity set that
    fits (see `fits`). Day order and grouping change neither satisfaction nor
    check_itinerary, so one canonical schedule per set stands for all schedules.
    Safe pruning only: a lodging is skipped when transport + lodging share (the
    checker's cost_for) is already over the smallest budget, and a set when its
    total cost is. Candidates are not yet run through check_itinerary.
    """
    fs = feasible_set(group, catalog)
    n = len(group.travelers)
    min_budget = min(t.budget_max_usd for t in group.travelers)
    out: list[Candidate] = []
    for dest_id, fd in fs.destinations.items():
        acts = [catalog.activity(a) for a in fd.activity_ids]
        fulls = [a for a in acts if a.duration == "full_day"]
        halves = [a for a in acts if a.duration == "half_day"]
        starts: dict[int, list[date]] = {}
        for w in fd.windows:
            starts.setdefault(w.nights, []).append(w.start_date)
        for nights in sorted(starts):
            sets = [
                (fc, hc, sum(a.cost_pp_usd for a in fc + hc))
                for fc, hc in activity_sets(fulls, halves, nights)
            ]
            for lodging_id in fd.lodging_ids:
                shell = Itinerary(
                    destination_id=dest_id,
                    start_date=starts[nights][0],
                    nights=nights,
                    lodging_id=lodging_id,
                    days=[],
                    rationale="",
                )
                base = cost_for(shell, group.travelers[0], catalog, n).total
                if base > min_budget:
                    continue
                out.extend(
                    Candidate(
                        dest_id, lodging_id, nights, tuple(starts[nights]), fc, hc
                    )
                    for fc, hc, cost in sets
                    if base + cost <= min_budget
                )
    return out


def best_maxmin(
    group: GroupRequest, catalog: Catalog, utilities: list[TravelerUtility]
) -> tuple[Itinerary, float]:
    """Return the feasible itinerary maximizing the minimum utility, and that value.

    Called only by evals. Enumerates the feasible set exhaustively; pure code, no
    model calls, should finish within a few seconds per group. Uses the hidden
    TravelerUtility ground truth, so neither its inputs nor its output may ever be
    passed to an agent or the UI.

    Exact search over enumerate_candidates(): everything the checker allows (up to
    nights + 1 days, empty days allowed, each day 1 full-day or up to 2 half-day
    activities, no repeats), one start date per nights value. Candidates are ranked
    by (min satisfaction, mean satisfaction), highest first, and check_itinerary
    runs top-down; the first that passes is returned. Remaining ties keep catalog
    order. The float is the min of evals.satisfaction.satisfaction. Raises
    ValueError if the feasible set is empty or no candidate passes the checker.
    """
    t0 = time.perf_counter()
    fs = feasible_set(group, catalog)
    if fs.is_empty:
        raise ValueError(f"no feasible itinerary: {fs.binding_constraint}")
    by_id = {u.traveler_id: u for u in utilities}
    us = [by_id[t.id] for t in group.travelers]
    n = len(us)

    act_score: dict[str, list[float]] = {}
    ranked: list[tuple[float, float, int]] = []
    candidates = enumerate_candidates(group, catalog)
    for idx, c in enumerate(candidates):
        lodging_tier = catalog.lodging(c.lodging_id).tier
        denom = slot_count(c.nights)
        sats = []
        for i, u in enumerate(us):
            # Same terms, same order as satisfaction(), so values match exactly.
            filled = 0.0
            for a in c.fulls + c.halves:
                if a.id not in act_score:
                    act_score[a.id] = [activity_score(a, v) for v in us]
                filled += slots(a) * act_score[a.id][i]
            sats.append(
                satisfaction_from_parts(
                    filled / denom,
                    u.tier_weights.get(lodging_tier, 0.0),
                    u.destination_weights.get(c.destination_id, 0.0),
                )
            )
        ranked.append((min(sats), sum(sats) / n, idx))

    ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
    per_dest = Counter(c.destination_id for c in candidates)
    for checked, (_, _, idx) in enumerate(ranked, start=1):
        it = candidates[idx].itinerary(rationale="oracle: max-min satisfaction")
        if check_itinerary(it, group, catalog).ok:
            value = min(satisfaction(it, u, catalog) for u in us)
            logger.debug(
                "oracle: %d candidates %s, checked %d, best min=%.4f in %.2fs",
                len(candidates),
                dict(per_dest),
                checked,
                value,
                time.perf_counter() - t0,
            )
            return it, value
    raise ValueError(
        f"no candidate passes check_itinerary ({len(candidates)} tried: "
        f"{dict(per_dest)})"
    )
