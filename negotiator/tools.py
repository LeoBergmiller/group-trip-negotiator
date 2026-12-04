"""Mediator tool: check draft itineraries against the hard constraints before answering."""

from __future__ import annotations

import json

from agents import FunctionTool, RunContextWrapper, function_tool

from constraints import checker
from core.schemas import Itinerary
from core.state import NegotiationContext
from negotiator.privacy import generic_reason

# One check plus one confirm of the replacements; later calls just say "answer now".
MAX_CHECKS = 2
ANSWER_NOW = "Check limit reached. Do not call check_options again; give your answer now."


def check_drafts(ctx: NegotiationContext, drafts: list[Itinerary]) -> str:
    """Pass/fail per draft with generic reasons only: no amounts or budget figures."""
    results = []
    for it in drafts:
        check = checker.check_itinerary(it, ctx.group, ctx.catalog)
        reasons = list(
            dict.fromkeys(
                generic_reason(ctx.group, v, name_people=True) for v in check.violations
            )
        )
        results.append(
            {
                "destination_id": it.destination_id,
                "lodging_id": it.lodging_id,
                "passes": check.ok,
                "reasons": reasons,
            }
        )
    return json.dumps(results)


class CheckLimiter:
    """Counts check_options calls for one mediator run."""

    def __init__(self, max_checks: int = MAX_CHECKS):
        self.max_checks = max_checks
        self.calls = 0

    def __call__(self, ctx: NegotiationContext, drafts: list[Itinerary]) -> str:
        self.calls += 1
        if self.calls > self.max_checks:
            return ANSWER_NOW
        result = check_drafts(ctx, drafts)
        if all(r["passes"] for r in json.loads(result)):
            return result + "\nAll options pass. Give your answer now."
        if self.calls == self.max_checks:
            return result + "\nLast check: drop any failing option and give your answer now."
        return result


def make_check_options_tool() -> FunctionTool:
    """A fresh check_options tool with its own call counter (one per mediator run)."""
    limiter = CheckLimiter()

    @function_tool
    def check_options(
        wrapper: RunContextWrapper[NegotiationContext], drafts: list[Itinerary]
    ) -> str:
        """Check draft itinerary options against every traveler's hard constraints.

        Returns, in the same order as `drafts`, whether each option passes and generic
        reasons for any failure. Replace failing options before giving your answer.
        """
        return limiter(wrapper.context, drafts)

    return check_options
