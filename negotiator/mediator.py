"""Mediator agent: proposes 2-3 itinerary options from the feasible set only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date, timedelta

from agents import Agent, RunContextWrapper

from core.schemas import GroupRequest, Itinerary, Proposal, Violation
from core.state import NegotiationContext, visible_profile
from negotiator.render import itinerary_lines
from negotiator.vertex import MEDIATOR_MODEL, vertex_model, vertex_model_settings

Rejected = Sequence[tuple[Itinerary, Sequence[Violation]]]

RULES = """Rules:
- Use ONLY destination, lodging and activity ids from the feasible set above, and only
  the activities and lodgings listed under the chosen destination.
- start_date and nights must be one of that destination's windows.
- day_index runs from 0 to nights. Each day has exactly 1 full_day activity, or up to
  2 half_day activities. Never repeat an activity across days. Empty days are allowed.
- Propose 2 or 3 options that differ meaningfully (destination, lodging tier or the
  kind of activities), not small variations of one plan.
- Aim to raise the LOWEST traveler's score, not the average. Use the last round's
  objections and concessions to fix what the least happy traveler disliked.
- Give each option a short rationale saying who it is for and what it trades off."""


def _date_ranges(dates: list[date]) -> str:
    """'2027-03-01..2027-03-04, 2027-03-07' for a sorted list of dates."""
    out: list[str] = []
    run: list[date] = []
    for d in sorted(set(dates)):
        if run and d - run[-1] != timedelta(days=1):
            out.append(_fmt_run(run))
            run = []
        run.append(d)
    if run:
        out.append(_fmt_run(run))
    return ", ".join(out)


def _fmt_run(run: list[date]) -> str:
    if len(run) == 1:
        return run[0].isoformat()
    return f"{run[0].isoformat()}..{run[-1].isoformat()}"


def _feasible_lines(ctx: NegotiationContext) -> list[str]:
    cat = ctx.catalog
    lines: list[str] = []
    for dest_id, fd in ctx.feasible.destinations.items():
        d = cat.destination(dest_id)
        lines.append(
            f"## {dest_id}: {d.name} ({d.region}), round-trip transport "
            f"${d.transport_rt_usd}/person, tags: {', '.join(d.tags)}"
        )
        by_nights: dict[int, list[date]] = {}
        for w in fd.windows:
            by_nights.setdefault(w.nights, []).append(w.start_date)
        for nights in sorted(by_nights):
            lines.append(
                f"windows: {nights} nights, start {_date_ranges(by_nights[nights])}"
            )
        lines.append("lodging id | name | tier | $/night | sleeps | tags")
        for lid in fd.lodging_ids:
            lg = cat.lodging(lid)
            lines.append(
                f"{lid} | {lg.name} | {lg.tier} | {lg.price_per_night_usd} | "
                f"{lg.sleeps} | {', '.join(lg.tags)}"
            )
        lines.append("activity id | name | duration | $/person | tags")
        for aid in fd.activity_ids:
            a = cat.activity(aid)
            lines.append(
                f"{aid} | {a.name} | {a.duration} | {a.cost_pp_usd} | "
                f"{', '.join(a.tags)}"
            )
        lines.append("")
    return lines


def _traveler_lines(ctx: NegotiationContext) -> list[str]:
    return [
        json.dumps(visible_profile(ctx, t.id, viewer_id="mediator"))
        for t in ctx.group.travelers
    ]


def public_violation_text(group: GroupRequest, v: Violation) -> str:
    """Violation text safe for the mediator and the UI.

    Budget, date and dealbreaker details can carry a traveler's private values, so
    only the kind and who it affects are shown.
    """
    who = group.traveler(v.traveler_id).name if v.traveler_id else "the group"
    match v.kind:
        case "budget":
            return f"over budget for {who}"
        case "dates":
            return f"dates do not work for {who}"
        case "dealbreaker":
            return f"includes a hard no for {who}"
        case _:
            return f"{v.kind}: {v.detail}"


def _last_round_lines(ctx: NegotiationContext, rejected: Rejected) -> list[str]:
    if not ctx.verdicts:
        return ["This is the first round; there is no feedback yet."]
    lines = [f"Feedback from round {len(ctx.verdicts)}:"]
    verdicts = ctx.verdicts[-1]
    if verdicts:
        names = {t.id: t.name for t in ctx.group.travelers}
        for i, it in enumerate(ctx.proposals[-1].options):
            lines.append(f"Option {i}: " + "\n".join(itinerary_lines(it, ctx.catalog)))
            for v in verdicts:
                for s in v.scores:
                    if s.option_index == i:
                        objections = "; ".join(s.objections) or "none"
                        lines.append(
                            f"  {names.get(v.traveler_id, v.traveler_id)}: "
                            f"{s.score}/10, objections: {objections}"
                        )
        for v in verdicts:
            if v.concessions:
                lines.append(
                    f"{names.get(v.traveler_id, v.traveler_id)} would concede: "
                    + "; ".join(v.concessions)
                )
    else:
        lines.append("No option passed the hard-constraint checks, so none was scored.")
    if rejected:
        lines.append("Options rejected by the hard-constraint checker:")
        for it, violations in rejected:
            where = (
                ctx.catalog.destination(it.destination_id).name
                if ctx.catalog.has_destination(it.destination_id)
                else "an unknown destination"
            )
            lines.append(f"- {where}, start {it.start_date}, {it.nights} nights:")
            lines += [f"    {public_violation_text(ctx.group, v)}" for v in violations]
    return lines


def mediator_instructions(ctx: NegotiationContext, rejected: Rejected = ()) -> str:
    """The mediator's full prompt: feasible set, public profiles, last round, rules."""
    return "\n".join(
        [
            f"You are the mediator of a group trip negotiation. It is round {ctx.round}.",
            "Every option you propose must come from this feasible set, which already "
            "satisfies everyone's hard constraints (budgets, dates, hard noes) per item. "
            "Total cost still matters: prefer cheaper lodging when someone says an "
            "option is too expensive.",
            "",
            "# Feasible set",
            *_feasible_lines(ctx),
            "# Travelers (public profiles)",
            *_traveler_lines(ctx),
            "",
            "# Last round",
            *_last_round_lines(ctx, rejected),
            "",
            RULES,
        ]
    )


def make_mediator_agent(rejected: Rejected = ()) -> Agent[NegotiationContext]:
    """`rejected`: last round's options the checker dropped, with their violations."""

    def instructions(
        wrapper: RunContextWrapper[NegotiationContext], _agent: Agent
    ) -> str:
        return mediator_instructions(wrapper.context, rejected)

    return Agent[NegotiationContext](
        name="mediator",
        instructions=instructions,
        model=vertex_model(MEDIATOR_MODEL),
        model_settings=vertex_model_settings(),
        output_type=Proposal,
    )
