"""Brute-force best itinerary for the least satisfied traveler (eval ground truth)."""

from __future__ import annotations

from core.schemas import Catalog, GroupRequest, Itinerary, TravelerUtility


def best_maxmin(
    group: GroupRequest, catalog: Catalog, utilities: list[TravelerUtility]
) -> tuple[Itinerary, float]:
    """Return the feasible itinerary maximizing the minimum utility, and that value.

    Called only by evals. Enumerates the feasible set exhaustively; pure code, no
    model calls, should finish within a few seconds per group. Uses the hidden
    TravelerUtility ground truth, so neither its inputs nor its output may ever be
    passed to an agent or the UI.
    """
    raise NotImplementedError
