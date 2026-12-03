"""Plain-text renderings of catalog items and itineraries for agent prompts."""

from __future__ import annotations

from datetime import timedelta

from core.schemas import Activity, Catalog, Itinerary, Lodging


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
