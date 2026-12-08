"""Deterministic hard-constraint checks: budget, dates, dealbreakers, catalog ids."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

from core.schemas import (
    Activity,
    Catalog,
    CheckResult,
    CostBreakdown,
    Destination,
    FeasibleDestination,
    FeasibleSet,
    GroupRequest,
    Itinerary,
    Lodging,
    StayWindow,
    TravelerProfile,
    Violation,
)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _lodging_share(lodging: Lodging, nights: int, group_size: int) -> int:
    rooms = _ceil_div(group_size, lodging.sleeps)
    return _ceil_div(lodging.price_per_night_usd * nights * rooms, group_size)


def lodging_share(lodging: Lodging, nights: int, group_size: int) -> int:
    """Per-person share of `lodging` for `nights`, as check_itinerary computes it."""
    return _lodging_share(lodging, nights, group_size)


def _breakdown(transport: int, lodging_share: int, activities: int) -> CostBreakdown:
    return CostBreakdown(
        transport=transport,
        lodging_share=lodging_share,
        activities=activities,
        total=transport + lodging_share + activities,
    )


def _activity_ids(it: Itinerary) -> list[str]:
    return [a for day in it.days for a in day.activity_ids]


def cost_for(
    it: Itinerary, traveler: TravelerProfile, catalog: Catalog, group_size: int
) -> CostBreakdown:
    """Per-person USD cost of `it` for one traveler.

    Called by the traveler agents' prompts, the oracle and the eval dataset builder
    (check_itinerary uses the lenient twin below). Pure code, no model calls,
    microseconds. Lodging is split evenly across `group_size`. Must never read
    prices from anywhere but `catalog`.

    rooms = ceil(group_size / sleeps); lodging_share = ceil(price * nights * rooms /
    group_size). Everyone pays the same, so `traveler` does not change the result.
    Raises KeyError for an id that is not in the catalog.
    """
    lodging = catalog.lodging(it.lodging_id)
    return _breakdown(
        catalog.destination(it.destination_id).transport_rt_usd,
        _lodging_share(lodging, it.nights, group_size),
        sum(catalog.activity(a).cost_pp_usd for a in _activity_ids(it)),
    )


def _cost_lenient(it: Itinerary, catalog: Catalog, group_size: int) -> CostBreakdown:
    """Like cost_for, but unknown ids count as $0 (they are reported as violations)."""
    transport = (
        catalog.destination(it.destination_id).transport_rt_usd
        if catalog.has_destination(it.destination_id)
        else 0
    )
    share = (
        _lodging_share(catalog.lodging(it.lodging_id), it.nights, group_size)
        if catalog.has_lodging(it.lodging_id)
        else 0
    )
    acts = sum(
        catalog.activity(a).cost_pp_usd
        for a in _activity_ids(it)
        if catalog.has_activity(a)
    )
    return _breakdown(transport, share, acts)


# ---------------------------------------------------------------- check_itinerary


def _catalog_violations(it: Itinerary, catalog: Catalog) -> list[Violation]:
    out: list[Violation] = []

    def bad(detail: str) -> None:
        out.append(Violation(kind="catalog", detail=detail))

    if not catalog.has_destination(it.destination_id):
        bad(f"unknown destination {it.destination_id!r}")
    if not catalog.has_lodging(it.lodging_id):
        bad(f"unknown lodging {it.lodging_id!r}")
    elif catalog.lodging(it.lodging_id).destination_id != it.destination_id:
        bad(f"lodging {it.lodging_id!r} is not in {it.destination_id!r}")
    for a in dict.fromkeys(_activity_ids(it)):
        if not catalog.has_activity(a):
            bad(f"unknown activity {a!r}")
        elif catalog.activity(a).destination_id != it.destination_id:
            bad(f"activity {a!r} is not in {it.destination_id!r}")
    return out


def _structure_violations(it: Itinerary, catalog: Catalog) -> list[Violation]:
    out: list[Violation] = []

    def bad(detail: str) -> None:
        out.append(Violation(kind="structure", detail=detail))

    if len(it.days) > it.nights + 1:
        bad(f"{len(it.days)} days planned for {it.nights} nights (max {it.nights + 1})")

    seen_idx: set[int] = set()
    for day in it.days:
        if day.day_index in seen_idx:
            bad(f"day_index {day.day_index} appears more than once")
        seen_idx.add(day.day_index)
        if day.day_index > it.nights:
            bad(f"day_index {day.day_index} is outside 0..{it.nights}")

        acts = [catalog.activity(a) for a in day.activity_ids if catalog.has_activity(a)]
        full = [a for a in acts if a.duration == "full_day"]
        if full and len(day.activity_ids) > 1:
            bad(
                f"day {day.day_index}: full-day activity {full[0].id!r} "
                "must be the only activity that day"
            )

    seen_act: set[str] = set()
    reported: set[str] = set()
    for a in _activity_ids(it):
        if a in seen_act and a not in reported:
            bad(f"activity {a!r} is scheduled more than once")
            reported.add(a)
        seen_act.add(a)
    return out


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _fmt_day(d: date) -> str:
    return f"{d:%b} {d.day}"


def _date_violations(
    it: Itinerary, group: GroupRequest, catalog: Catalog
) -> list[Violation]:
    out: list[Violation] = []
    end = it.start_date + timedelta(days=it.nights)
    for t in group.travelers:
        if it.start_date < t.available_start:
            out.append(
                Violation(
                    kind="dates",
                    traveler_id=t.id,
                    detail=f"starts {it.start_date} before {t.name} is available",
                )
            )
        if end > t.available_end:
            out.append(
                Violation(
                    kind="dates",
                    traveler_id=t.id,
                    detail=f"ends {end} after {t.name} is available",
                )
            )
    if not group.nights_min <= it.nights <= group.nights_max:
        out.append(
            Violation(
                kind="dates",
                detail=(
                    f"{it.nights} nights is outside the group's "
                    f"{group.nights_min}-{group.nights_max}"
                ),
            )
        )
    if catalog.has_destination(it.destination_id):
        d = catalog.destination(it.destination_id)
        if not d.min_nights <= it.nights <= d.max_nights:
            out.append(
                Violation(
                    kind="dates",
                    detail=(
                        f"{it.nights} nights is outside {d.name}'s "
                        f"{d.min_nights}-{d.max_nights}"
                    ),
                )
            )
    return out


def _bad_tags(tags: Iterable[str], dealbreakers: Iterable[str]) -> list[str]:
    db = set(dealbreakers)
    return sorted(t for t in tags if t in db)


def _dealbreaker_violations(
    it: Itinerary, group: GroupRequest, catalog: Catalog
) -> list[Violation]:
    out: list[Violation] = []
    lodging = catalog.lodging(it.lodging_id) if catalog.has_lodging(it.lodging_id) else None
    acts = [
        catalog.activity(a)
        for a in dict.fromkeys(_activity_ids(it))
        if catalog.has_activity(a)
    ]
    for t in group.travelers:

        def bad(detail: str, tid: str = t.id) -> None:
            out.append(Violation(kind="dealbreaker", traveler_id=tid, detail=detail))

        if it.destination_id in t.dealbreaker_destination_ids:
            bad(f"destination {it.destination_id!r} is a dealbreaker for {t.name}")
        if lodging is not None:
            tags = _bad_tags(lodging.tags, t.dealbreaker_tags)
            if tags:
                bad(f"lodging {lodging.id!r} has dealbreaker tags {tags} for {t.name}")
            if not lodging.tier.meets(t.min_lodging_tier):
                bad(
                    f"lodging {lodging.id!r} is {lodging.tier}, below {t.name}'s "
                    f"minimum {t.min_lodging_tier}"
                )
        for a in acts:
            tags = _bad_tags(a.tags, t.dealbreaker_tags)
            if tags:
                bad(f"activity {a.id!r} has dealbreaker tags {tags} for {t.name}")
    return out


def check_itinerary(
    it: Itinerary, group: GroupRequest, catalog: Catalog
) -> CheckResult:
    """Check every hard constraint for every traveler; collect all violations.

    Called by the critic each round, by negotiate() on the final pick, and by evals.
    Pure code, no model calls, must run in well under 10 ms. Enforces catalog ids,
    half/full-day duration rules, nights vs. group and destination limits, dates,
    budgets, dealbreakers and min_lodging_tier. Never
    raises on a bad itinerary: report it as a Violation (kind="catalog" or
    "structure" for unknown ids or malformed days).

    Lodging capacity is handled by booking ceil(group_size / sleeps) rooms (see
    cost_for), so it shows up as cost, not as a violation.
    """
    n = len(group.travelers)
    cost = _cost_lenient(it, catalog, n)
    violations = [
        *_catalog_violations(it, catalog),
        *_structure_violations(it, catalog),
        *_date_violations(it, group, catalog),
    ]
    for t in group.travelers:
        if cost.total > t.budget_max_usd:
            violations.append(
                Violation(
                    kind="budget",
                    traveler_id=t.id,
                    detail=f"${cost.total} per person is over {t.name}'s budget",
                )
            )
    violations += _dealbreaker_violations(it, group, catalog)
    return CheckResult(
        ok=not violations,
        violations=violations,
        cost_per_traveler={t.id: cost for t in group.travelers},
    )


# ------------------------------------------------------------------ feasible_set


def _fmt_range(start: date, end: date) -> str:
    if (start.year, start.month) == (end.year, end.month):
        return f"{_fmt_day(start)}–{end.day}"
    return f"{_fmt_day(start)}–{_fmt_day(end)}"


def _dates_private(t: TravelerProfile) -> bool:
    return bool({"available_start", "available_end"} & set(t.private_fields))


def _who_free(t: TravelerProfile) -> str:
    """'Ava (Mar 1–5)', or just 'Ava' when Ava marked their dates private."""
    if _dates_private(t):
        return t.name
    return f"{t.name} ({_fmt_range(t.available_start, t.available_end)})"


def _dates_conflict(group: GroupRequest) -> str | None:
    """A message if no stay of at least nights_min fits everyone's availability.

    Names people (dates aren't private by default), but never prints the range of a
    traveler who marked their dates private.
    """
    ts = group.travelers
    latest = max(ts, key=lambda t: t.available_start)
    earliest = min(ts, key=lambda t: t.available_end)
    start, end = latest.available_start, earliest.available_end
    if start + timedelta(days=group.nights_min) <= end:
        return None
    if latest is earliest:
        if _dates_private(latest):
            return (
                f"Dates: {latest.name}'s free time is shorter than the "
                f"{group.nights_min}-night minimum"
            )
        return (
            f"Dates: {latest.name} is only free "
            f"{_fmt_range(latest.available_start, latest.available_end)}, shorter "
            f"than the {group.nights_min}-night minimum"
        )
    if start > end:
        return f"Dates: {_who_free(earliest)} and {_who_free(latest)} don't overlap"
    if _dates_private(latest) or _dates_private(earliest):
        return (
            "Dates: the time everyone is free is shorter than the "
            f"{group.nights_min}-night minimum"
        )
    if start == end:
        return (
            f"Dates: the only day everyone is free is {_fmt_day(start)}, shorter than "
            f"the {group.nights_min}-night minimum"
        )
    return (
        f"Dates: everyone is free only {_fmt_range(start, end)} "
        f"({_plural((end - start).days, 'night')}), shorter than the "
        f"{group.nights_min}-night minimum"
    )


def _windows(group: GroupRequest, dest: Destination) -> list[StayWindow]:
    start = max(t.available_start for t in group.travelers)
    end = min(t.available_end for t in group.travelers)
    lo = max(group.nights_min, dest.min_nights)
    hi = min(group.nights_max, dest.max_nights)
    out: list[StayWindow] = []
    day = start
    while day + timedelta(days=lo) <= end:
        for n in range(lo, hi + 1):
            if day + timedelta(days=n) <= end:
                out.append(StayWindow(start_date=day, nights=n))
        day += timedelta(days=1)
    return out


def _lodging_ok(lodging: Lodging, group: GroupRequest) -> bool:
    return all(
        lodging.tier.meets(t.min_lodging_tier)
        and not _bad_tags(lodging.tags, t.dealbreaker_tags)
        for t in group.travelers
    )


def _activity_ok(activity: Activity, group: GroupRequest) -> bool:
    return all(not _bad_tags(activity.tags, t.dealbreaker_tags) for t in group.travelers)


# One reason per excluded destination: (kind, travelers involved).
_Reason = tuple[str, list[TravelerProfile]]


def _explain(
    group: GroupRequest, catalog: Catalog, reasons: dict[str, _Reason]
) -> str:
    if not reasons:
        return "Catalog: there are no destinations to choose from"
    # Only dates may name people; budgets, dealbreakers and lodging requirements are private.
    kinds = {kind for kind, _ in reasons.values()}
    if len(kinds) == 1:
        kind = kinds.pop()
        if kind == "budget":
            return "Budget: at least one traveler's budget rules out every destination."
        if kind == "dealbreaker":
            return "Dealbreakers: every destination is ruled out by someone's dealbreakers."
        if kind == "lodging":
            return (
                "Lodging: no destination has lodging that meets everyone's tier and "
                "tag requirements."
            )
        if kind == "nights":
            return (
                f"Nights: the group's {group.nights_min}-{group.nights_max} nights "
                "don't fit any destination's stay limits."
            )
    parts = [f"{catalog.destination(d).name} ({kind})" for d, (kind, _) in reasons.items()]
    return "No destination works for everyone: " + "; ".join(parts) + "."


def feasible_set(group: GroupRequest, catalog: Catalog) -> FeasibleSet:
    """Everything that satisfies all travelers' hard constraints, per destination.

    Called once by negotiate() before round 1 (step 2 of the design); if empty,
    negotiation stops and binding_constraint explains why. Pure code, no model
    calls, must finish in under 1 s for the full catalog. Its output may reach the
    mediator's prompt, so it must contain ids only, never any traveler's budget or
    dealbreakers.

    A lodging is dropped when transport + its share for the shortest valid window
    already exceeds some traveler's budget.

    `binding_constraint` is set only when the set is empty (so negotiation never
    starts). Only a dates conflict names travelers; it never states a budget or a
    dealbreaker. Still, keep it out of agents' prompts.
    """
    conflict = _dates_conflict(group)
    if conflict:
        return FeasibleSet(destinations={}, binding_constraint=conflict)

    n = len(group.travelers)
    result: dict[str, FeasibleDestination] = {}
    reasons: dict[str, _Reason] = {}
    for dest in catalog.destinations:
        blockers = [t for t in group.travelers if dest.id in t.dealbreaker_destination_ids]
        if blockers:
            reasons[dest.id] = ("dealbreaker", blockers)
            continue
        windows = _windows(group, dest)
        if not windows:
            reasons[dest.id] = ("nights", [])
            continue
        lodgings = [x for x in catalog.lodgings_for(dest.id) if _lodging_ok(x, group)]
        if not lodgings:
            fails = [
                t
                for t in group.travelers
                if any(
                    not x.tier.meets(t.min_lodging_tier)
                    or _bad_tags(x.tags, t.dealbreaker_tags)
                    for x in catalog.lodgings_for(dest.id)
                )
            ]
            reasons[dest.id] = ("lodging", fails)
            continue
        shortest = min(w.nights for w in windows)
        floor = {
            x.id: dest.transport_rt_usd + _lodging_share(x, shortest, n) for x in lodgings
        }
        tightest = min(t.budget_max_usd for t in group.travelers)
        affordable = [x for x in lodgings if floor[x.id] <= tightest]
        if not affordable:
            cheapest = min(floor.values())
            reasons[dest.id] = (
                "budget", [t for t in group.travelers if cheapest > t.budget_max_usd]
            )
            continue
        lodgings = affordable
        result[dest.id] = FeasibleDestination(
            lodging_ids=[x.id for x in lodgings],
            activity_ids=[
                a.id for a in catalog.activities_for(dest.id) if _activity_ok(a, group)
            ],
            windows=windows,
        )

    if result:
        return FeasibleSet(destinations=result)
    return FeasibleSet(destinations={}, binding_constraint=_explain(group, catalog, reasons))
