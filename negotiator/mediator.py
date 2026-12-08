"""Mediator agent: proposes 2-3 itinerary options from the feasible set only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from agents import Agent, RunContextWrapper

from core.schemas import Itinerary, Proposal, Violation
from core.state import NegotiationContext, visible_profile
from negotiator.privacy import generic_reason
from negotiator.render import feasible_set_lines, itinerary_lines
from negotiator.tools import make_check_options_tool
from negotiator.vertex import mediator_model_name, vertex_model, vertex_model_settings

Rejected = Sequence[tuple[Itinerary, Sequence[Violation]]]
Pair = tuple[str, str]  # (destination_id, lodging_id)

# Per-call limits. Retries are done by negotiation._propose, never inside LiteLLM, so
# a 429 or a hang is visible and bounded. Medium effort has used ~5.3k output tokens
# (thinking included); a call past this cap fails fast instead of running on.
# Measured: medium calls reach ~7.1k output tokens and ~28.5 s, and two normal calls
# went past 8k, hence 10k and a longer wait for medium (and high) effort.
MEDIATOR_CALL_TIMEOUT_S = 30  # low effort / provider default
MEDIATOR_CALL_TIMEOUT_MEDIUM_S = 40  # medium and high effort
MEDIATOR_MAX_OUTPUT_TOKENS = 10_000


def mediator_call_timeout_s(effort: str | None) -> int:
    """Per-call timeout for a mediator call at `effort`."""
    if effort in ("medium", "high"):
        return MEDIATOR_CALL_TIMEOUT_MEDIUM_S
    return MEDIATOR_CALL_TIMEOUT_S

RULES = """Rules:
- Use ONLY destination, lodging and activity ids from the feasible set above, and only
  the activities and lodgings listed under the chosen destination.
- start_date must be on or after the destination's earliest start, nights must be
  one of its allowed nights, and start_date + nights must not pass its latest end.
- day_index runs from 0 to nights. Each day has exactly 1 full_day activity, or up to
  2 half_day activities. Never repeat an activity across days.
- Fill the days: give every day activities the travelers want, as far as the budgets
  allow. Leave a day or half day free only when no suitable activity fits or the
  budget is tight.
- Propose 2 or 3 options that differ meaningfully (destination, lodging tier or the
  kind of activities), not small variations of one plan.
- Aim to raise the LOWEST traveler's score, not the average. Use the last round's
  objections and concessions to fix what the least happy traveler disliked.
- Never propose a destination + lodging pair from the "do not propose again" list.
- Give each option a short rationale saying what it offers and what it trades off.
  Never name whose budget or dealbreaker drove a choice in the rationale (not "keeps
  costs minimal for Sam"; say "keeps costs low"). You may still use that knowledge
  to build the options."""

TOOL_RULE = """Before answering, call check_options once with all your draft options. Replace
any option that fails with one that avoids the stated reasons (you may call it once
more to confirm the replacements). Then give your answer."""


def _traveler_lines(ctx: NegotiationContext) -> list[str]:
    return [
        json.dumps(visible_profile(ctx, t.id, viewer_id="mediator"))
        for t in ctx.group.travelers
    ]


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
            lines += [
                f"    {generic_reason(ctx.group, v, name_people=True)}"
                for v in violations
            ]
    return lines


def _best_so_far_lines(ctx: NegotiationContext) -> list[str]:
    """Best scored option over all rounds (by lowest traveler score), plus every
    option already scored, so a later round explores instead of repeating."""
    best: tuple[int, float, Itinerary] | None = None
    tried: list[Itinerary] = []
    for proposal, verdicts in zip(ctx.proposals, ctx.verdicts):
        if not verdicts:
            continue
        for i, it in enumerate(proposal.options):
            tried.append(it)
            scores = [s.score for v in verdicts for s in v.scores if s.option_index == i]
            if not scores:
                continue
            key = (min(scores), sum(scores) / len(scores), it)
            if best is None or key[:2] > best[:2]:
                best = key
    if best is None:
        return []
    low, _, it = best
    name = (
        ctx.catalog.destination(it.destination_id).name
        if ctx.catalog.has_destination(it.destination_id)
        else it.destination_id
    )
    lines = [
        "",
        f"# Best option so far: {name}, start {it.start_date}, {it.nights} nights "
        f"(lowest traveler score {low}/10). It is kept, so propose options that could "
        "beat it for the least happy traveler: try other destinations, lodgings or "
        "activity mixes, not copies of what was already scored.",
        "Already scored (do not repeat):",
    ]
    for t in tried:
        lines.append(
            f"- {t.destination_id} + {t.lodging_id}, start {t.start_date}, {t.nights} nights"
        )
    return lines


def _do_not_propose_lines(ctx: NegotiationContext, pairs: Sequence[Pair]) -> list[str]:
    if not pairs:
        return ["(none yet)"]
    cat = ctx.catalog
    out = []
    for dest_id, lodging_id in dict.fromkeys(pairs):
        lodging = cat.lodging(lodging_id).name if cat.has_lodging(lodging_id) else "?"
        out.append(f"- {dest_id} + {lodging_id} ({lodging})")
    return out


def mediator_instructions(
    ctx: NegotiationContext,
    rejected: Rejected = (),
    do_not_propose: Sequence[Pair] = (),
    with_tool: bool = False,
) -> str:
    """The mediator's full prompt: feasible set, public profiles, last round, rules."""
    return "\n".join(
        [
            f"You are the mediator of a group trip negotiation. It is round {ctx.round}.",
            "Every option you propose must come from this feasible set, which already "
            "satisfies everyone's hard constraints (budgets, dates, hard noes) per item. "
            "Total cost still matters: prefer cheaper lodging when someone says an "
            "option is too expensive.",
            "Each person's total = the lodging row's 'transport + lodging per person' "
            "for the chosen nights + the $/person of every activity in the plan. When "
            "an option was rejected for budget, lower that total: fewer nights, a "
            "cheaper lodging or cheaper activities.",
            "",
            "# Feasible set",
            *feasible_set_lines(ctx.feasible, ctx.catalog, len(ctx.group.travelers)),
            "# Travelers (public profiles)",
            *_traveler_lines(ctx),
            "",
            "# Last round",
            *_last_round_lines(ctx, rejected),
            *_best_so_far_lines(ctx),
            "",
            "# Do not propose again (rejected by the checker in earlier rounds)",
            *_do_not_propose_lines(ctx, do_not_propose),
            "",
            RULES,
            *([TOOL_RULE] if with_tool else []),
        ]
    )


def make_mediator_agent(
    rejected: Rejected = (),
    *,
    do_not_propose: Sequence[Pair] = (),
    effort: str | None = None,
    with_tool: bool = True,
    retry: bool = False,
) -> Agent[NegotiationContext]:
    """`rejected`: last round's options the checker dropped, with their violations.
    `do_not_propose`: every destination + lodging pair rejected so far.
    `effort`: low/medium/high reasoning (None = provider default).
    `with_tool`: give the mediator check_options (cap the run with max_turns).
    `retry`: this is a retry of a failed call; only changes the name ("mediator[low,retry]").
    """

    def instructions(
        wrapper: RunContextWrapper[NegotiationContext], _agent: Agent
    ) -> str:
        return mediator_instructions(wrapper.context, rejected, do_not_propose, with_tool)

    return Agent[NegotiationContext](
        name=f"mediator[{effort or 'default'}{',retry' if retry else ''}]",
        instructions=instructions,
        model=vertex_model(mediator_model_name()),
        model_settings=vertex_model_settings(
            effort,
            num_retries=0,
            timeout_s=mediator_call_timeout_s(effort) + 5,  # our wait_for fires first
            max_tokens=MEDIATOR_MAX_OUTPUT_TOKENS,
        ),
        tools=[make_check_options_tool()] if with_tool else [],
        output_type=Proposal,
    )
