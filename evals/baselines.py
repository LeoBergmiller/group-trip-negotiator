"""Non-agent baselines for comparing negotiation results against."""

from __future__ import annotations

import random

from constraints.checker import check_itinerary
from core.schemas import Catalog, GroupRequest, Itinerary
from evals.oracle import Candidate, enumerate_candidates

# Enumeration is the slow part and random_feasible is called many times per group.
_CACHE: dict[tuple[str, int], list[Candidate]] = {}
_CACHE_MAX = 64


def _candidates(group: GroupRequest, catalog: Catalog) -> list[Candidate]:
    key = (group.model_dump_json(), id(catalog))
    if key not in _CACHE:
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.clear()
        _CACHE[key] = enumerate_candidates(group, catalog)
    return _CACHE[key]


def random_feasible(
    group: GroupRequest, catalog: Catalog, rng: random.Random
) -> Itinerary | None:
    """A uniformly random checker-valid itinerary from the feasible set, or None.

    Same space and schedule rules as the oracle (evals.oracle.enumerate_candidates):
    uniform over distinct (destination, lodging, nights, activity set) candidates,
    then a uniformly random valid start date for that many nights. Candidates that
    fail check_itinerary are discarded and redrawn. Deterministic given `rng`.
    """
    pool = list(_candidates(group, catalog))
    while pool:
        i = rng.randrange(len(pool))
        c = pool[i]
        it = c.itinerary(start=rng.choice(c.starts), rationale="random baseline")
        if check_itinerary(it, group, catalog).ok:
            return it
        pool[i] = pool[-1]
        pool.pop()
    return None
