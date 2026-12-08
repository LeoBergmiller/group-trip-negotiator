"""Traveler agent: scores each proposed option for one traveler, from their own profile."""

from __future__ import annotations

from agents import Agent, RunContextWrapper

from constraints import checker
from core.schemas import TravelerVerdict
from core.state import NegotiationContext, visible_profile
from negotiator.render import itinerary_lines
from negotiator.vertex import traveler_model_name, vertex_model, vertex_model_settings

PERSONA_STYLE = {
    "assertive": (
        "You argue hard for your own preferences and rarely concede. Score options "
        "that miss your must-dos or soft preferences low, and only offer a concession "
        "when you get something clear in return."
    ),
    "neutral": (
        "You are fair and willing to trade. Score honestly, and offer concessions "
        "where giving up something minor gets the group closer to agreement."
    ),
}


def _profile_lines(profile: dict) -> list[str]:
    skip = {"id", "persona", "private_fields"}
    return [f"- {k}: {v}" for k, v in profile.items() if k not in skip]


def traveler_instructions(ctx: NegotiationContext, traveler_id: str) -> str:
    """The traveler's full prompt. Only this traveler's own profile appears in it."""
    profile = visible_profile(ctx, traveler_id, viewer_id=traveler_id)
    traveler = ctx.group.traveler(traveler_id)
    group_size = len(ctx.group.travelers)
    lines = [
        f"You represent {profile['name']} (traveler id \"{traveler_id}\") in a group "
        f"trip negotiation with {group_size} travelers. It is round {ctx.round}.",
        PERSONA_STYLE[traveler.persona],
        "",
        f"{profile['name']}'s profile (private fields: "
        f"{', '.join(traveler.private_fields) or 'none'}):",
        *_profile_lines(profile),
        "",
    ]
    if not ctx.proposals:
        lines.append("No proposal has been made yet.")
    else:
        proposal = ctx.proposals[-1]
        lines.append("The mediator's current proposal:")
        for i, it in enumerate(proposal.options):
            cost = checker.cost_for(it, traveler, ctx.catalog, group_size)
            lines.append(f"Option {i}: " + "\n".join(itinerary_lines(it, ctx.catalog)))
            lines.append(
                f"  Your cost per person: ${cost.total} (transport ${cost.transport}, "
                f"lodging share ${cost.lodging_share}, activities ${cost.activities})"
            )
            lines.append(f"  Mediator's rationale: {it.rationale}")
    lines += [
        "",
        "Score every option from 0 to 10 for this traveler, one OptionScore per option "
        "with option_index matching the numbers above (option_index is the option's "
        "number, never its score). 6 means you would accept it; "
        "below 6 means you would not. List concrete objections per option.",
        "In concessions, list what you are willing to give up to reach agreement.",
        "Your objections and concessions are shown to the mediator. Do not state your "
        "exact budget figure or list your private fields verbatim; say e.g. 'too "
        "expensive for me' or 'not something I will do'.",
        f'Set traveler_id to "{traveler_id}" and follow_up_answer to null.',
    ]
    return "\n".join(lines)


def make_traveler_agent(traveler_id: str) -> Agent[NegotiationContext]:
    def instructions(
        wrapper: RunContextWrapper[NegotiationContext], _agent: Agent
    ) -> str:
        return traveler_instructions(wrapper.context, traveler_id)

    return Agent[NegotiationContext](
        name=f"traveler:{traveler_id}",
        instructions=instructions,
        model=vertex_model(traveler_model_name()),
        model_settings=vertex_model_settings(),
        output_type=TravelerVerdict,
    )
