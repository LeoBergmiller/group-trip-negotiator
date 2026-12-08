"""Single-agent baseline: one agent that sees every traveler's full profile.

The multi-agent negotiation is compared against this. One model call (the mediator
model at reasoning effort "low", output_type=Itinerary) plans the trip from the
feasible set and every traveler's private fields. If the call fails or the checker
rejects the plan, one retry is given the reasons; if that fails too, the result is
None.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from agents import Agent, Runner

from constraints import checker
from core.schemas import Catalog, FeasibleSet, GroupRequest, Itinerary, Usage
from negotiator.privacy import generic_reason
from negotiator.render import feasible_set_lines
from negotiator.vertex import mediator_model_name, vertex_model, vertex_model_settings

logger = logging.getLogger(__name__)

EFFORT = "low"
CALL_TIMEOUT_S = 60
AGENT_NAME = f"single_agent[{EFFORT}]"
# Meta fields, not preferences: how the multi-agent run hides or role-plays them.
_META_FIELDS = {"private_fields", "persona"}

RULES = """Rules:
- Use ONLY destination, lodging and activity ids from the feasible set above, and only
  the activities and lodgings listed under the chosen destination.
- start_date must be on or after the destination's earliest start, nights must be
  one of its allowed nights, and start_date + nights must not pass its latest end.
- day_index runs from 0 to nights. Each day has exactly 1 full_day activity, or up to
  2 half_day activities. Never repeat an activity across days. Empty days are allowed.
- Every traveler's total cost (round-trip transport + an even share of the lodging
  + their activities) must stay within their budget, and nothing may hit anyone's
  dealbreakers or fall below anyone's minimum lodging tier.
- Aim to make the LEAST happy traveler as happy as possible, not the average.
- Give a short rationale."""


def single_agent_instructions(
    group: GroupRequest, catalog: Catalog, feasible: FeasibleSet
) -> str:
    """Full profiles (private fields included) + the same feasible-set table the
    mediator sees."""
    profiles = [
        json.dumps(t.model_dump(mode="json", exclude=_META_FIELDS))
        for t in group.travelers
    ]
    return "\n".join(
        [
            f"You plan one group trip for {len(group.travelers)} travelers. You can see "
            "everything about every traveler, including their budgets and "
            "dealbreakers. Lodging is shared: rooms needed = group size / sleeps, "
            "rounded up, and the cost is split evenly.",
            f"The group wants {group.nights_min} to {group.nights_max} nights.",
            "",
            "# Feasible set",
            *feasible_set_lines(feasible, catalog),
            "# Travelers (full profiles)",
            *profiles,
            "",
            RULES,
        ]
    )


def _agent(instructions: str) -> Agent:
    return Agent(
        name=AGENT_NAME,
        instructions=instructions,
        model=vertex_model(mediator_model_name()),
        model_settings=vertex_model_settings(EFFORT),
        output_type=Itinerary,
    )


async def _call(agent: Agent, prompt: str, usage: list[Usage]) -> Itinerary | None:
    start = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            Runner.run(agent, prompt), timeout=CALL_TIMEOUT_S
        )
    except Exception as e:  # timeout, ModelBehaviorError, API errors
        logger.warning("single agent call failed: %r", e)
        usage.append(
            Usage(
                agent=f"single_agent[{'timeout' if isinstance(e, TimeoutError) else 'error'}]",
                input_tokens=0,
                output_tokens=0,
                latency_ms=round((time.perf_counter() - start) * 1000),
            )
        )
        return None
    u = result.context_wrapper.usage
    usage.append(
        Usage(
            agent=AGENT_NAME,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            latency_ms=round((time.perf_counter() - start) * 1000),
        )
    )
    try:
        return result.final_output_as(Itinerary, raise_if_incorrect_type=True)
    except TypeError as e:  # wrong output type: treat like an invalid answer
        logger.warning("single agent returned a non-Itinerary: %r", e)
        return None


async def single_agent_plan(
    group: GroupRequest, catalog: Catalog
) -> tuple[Itinerary | None, list[Usage]]:
    """Plan with one all-seeing agent; (None, usage) if it can't pass the checker
    in two tries or the feasible set is empty (no model calls then)."""
    usage: list[Usage] = []
    feasible = checker.feasible_set(group, catalog)
    if feasible.is_empty:
        return None, usage
    agent = _agent(single_agent_instructions(group, catalog, feasible))

    prompt = "Plan the trip."
    for attempt in (1, 2):
        it = await _call(agent, prompt, usage)
        if it is None:
            reasons = ["the previous answer was missing or invalid"]
        else:
            check = checker.check_itinerary(it, group, catalog)
            if check.ok:
                return it, usage
            reasons = list(
                dict.fromkeys(
                    generic_reason(group, v, name_people=True) for v in check.violations
                )
            )
        logger.info("single agent attempt %d failed: %s", attempt, reasons)
        prompt = (
            "Your previous plan failed the hard-constraint check: "
            + "; ".join(reasons)
            + ". Plan the trip again and fix these problems."
        )
    return None, usage
