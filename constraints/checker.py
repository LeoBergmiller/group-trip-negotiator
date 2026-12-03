"""Deterministic hard-constraint checks: budget, dates, dealbreakers, catalog ids."""

from __future__ import annotations

from core.schemas import (
    Catalog,
    CheckResult,
    CostBreakdown,
    FeasibleSet,
    GroupRequest,
    Itinerary,
    TravelerProfile,
)


def cost_for(
    it: Itinerary, traveler: TravelerProfile, catalog: Catalog, group_size: int
) -> CostBreakdown:
    """Per-person USD cost of `it` for one traveler.

    Called by check_itinerary, the oracle and the UI. Pure code, no model calls,
    microseconds. Lodging is split evenly across `group_size`. Must never read
    prices from anywhere but `catalog`.
    """
    raise NotImplementedError


def check_itinerary(
    it: Itinerary, group: GroupRequest, catalog: Catalog
) -> CheckResult:
    """Check every hard constraint for every traveler; collect all violations.

    Called by the critic each round, by negotiate() on the final pick, and by evals.
    Pure code, no model calls, must run in well under 10 ms. Enforces catalog ids,
    half/full-day duration rules, nights vs. group and destination limits,
    lodging capacity, dates, budgets, dealbreakers and min_lodging_tier. Never
    raises on a bad itinerary: report it as a Violation (kind="catalog" or
    "structure" for unknown ids or malformed days).
    """
    raise NotImplementedError


def feasible_set(group: GroupRequest, catalog: Catalog) -> FeasibleSet:
    """Everything that satisfies all travelers' hard constraints, per destination.

    Called once by negotiate() before round 1 (step 2 of the design); if empty,
    negotiation stops and binding_constraint explains why. Pure code, no model
    calls, must finish in under 1 s for the full catalog. Its output may reach the
    mediator's prompt, so it must contain ids only, never any traveler's budget or
    dealbreakers.
    """
    raise NotImplementedError
