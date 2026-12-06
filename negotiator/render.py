"""Plain-text renderings of catalog items and itineraries for agent prompts."""

from __future__ import annotations

from datetime import timedelta

from core.schemas import Activity, Catalog, FeasibleSet, Itinerary, Lodging
from constraints.checker import lodging_share


def activity_line(a: Activity) -> str:
    tags = ", ".join(a.tags)
    return f"{a.name} [{a.duration}, ${a.cost_pp_usd}/person, tags: {tags}]"


def lodging_line(lg: Lodging) -> str:
    tags = ", ".join(lg.tags)
    return (
        f"{lg.name} [{lg.tier}, ${lg.price_per_night_usd}/night, sleeps {lg.sleeps}, "
        f"tags: {tags}]"
    )


def itinerary_lines(it: Itinerary, catalog: Catalog) -> list[str]:
    """Names, dates and day-by-day activities. Unknown ids are shown as such."""
    dest = (
        catalog.destination(it.destination_id).name
        if catalog.has_destination(it.destination_id)
        else f"unknown destination {it.destination_id}"
    )
    end = it.start_date + timedelta(days=it.nights)
    lodging = (
        lodging_line(catalog.lodging(it.lodging_id))
        if catalog.has_lodging(it.lodging_id)
        else f"unknown lodging {it.lodging_id}"
    )
    lines = [
        f"{dest}, {it.start_date.isoformat()} to {end.isoformat()} ({it.nights} nights)",
        f"  Lodging: {lodging}",
    ]
    for day in sorted(it.days, key=lambda d: d.day_index):
        acts = [
            activity_line(catalog.activity(aid))
            if catalog.has_activity(aid)
            else f"unknown activity {aid}"
            for aid in day.activity_ids
        ]
        lines.append(f"  Day {day.day_index}: " + ("; ".join(acts) or "free day"))
    return lines


def _base_costs(transport: int, lg: Lodging, nights: list[int], group_size: int) -> str:
    """"3n $503, 4n $560": transport + lodging share per person for each nights value."""
    return ", ".join(
        f"{n}n ${transport + lodging_share(lg, n, group_size)}" for n in nights
    )


def feasible_set_lines(
    feasible: FeasibleSet, catalog: Catalog, group_size: int | None = None
) -> list[str]:
    """Compact table of the feasible set: each destination's dates, lodgings and
    activities with names, prices, durations and tags. Ids only from `feasible`.

    With `group_size`, each lodging row also gives the per-person transport +
    lodging share for every allowed nights value (activities' $/person come on
    top). Costs only: no traveler's budget appears here.
    """
    lines: list[str] = []
    for dest_id, fd in feasible.destinations.items():
        d = catalog.destination(dest_id)
        lines.append(
            f"## {dest_id}: {d.name} ({d.region}), round-trip transport "
            f"${d.transport_rt_usd}/person, tags: {', '.join(d.tags)}"
        )
        if fd.windows:
            earliest = min(w.start_date for w in fd.windows)
            latest_end = max(w.start_date + timedelta(days=w.nights) for w in fd.windows)
            nights = sorted({w.nights for w in fd.windows})
            lines.append(
                f"dates: earliest start {earliest.isoformat()}, latest end "
                f"{latest_end.isoformat()}, allowed nights {', '.join(map(str, nights))}"
            )
        all_nights = sorted({w.nights for w in fd.windows})
        header = "lodging id | name | tier | $/night | sleeps | tags"
        if group_size:
            header += " | transport + lodging per person, by nights"
        lines.append(header)
        for lid in fd.lodging_ids:
            lg = catalog.lodging(lid)
            row = (
                f"{lid} | {lg.name} | {lg.tier} | {lg.price_per_night_usd} | "
                f"{lg.sleeps} | {', '.join(lg.tags)}"
            )
            if group_size:
                row += " | " + _base_costs(d.transport_rt_usd, lg, all_nights, group_size)
            lines.append(row)
        lines.append("activity id | name | duration | $/person | tags")
        for aid in fd.activity_ids:
            a = catalog.activity(aid)
            lines.append(
                f"{aid} | {a.name} | {a.duration} | {a.cost_pp_usd} | "
                f"{', '.join(a.tags)}"
            )
        lines.append("")
    return lines
