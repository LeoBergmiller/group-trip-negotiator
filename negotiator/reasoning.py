"""Pick the mediator's reasoning effort from how the negotiation is going."""

from __future__ import annotations

from typing import Literal

from core.schemas import TravelerVerdict
from core.state import NegotiationContext

Effort = Literal["low", "medium"]
STRUGGLING_BELOW = 4


def round_best_min(verdicts: list[TravelerVerdict]) -> int | None:
    """Highest per-option min score in one round; None if nothing was scored."""
    if not verdicts:
        return None
    mins: dict[int, int] = {}
    for v in verdicts:
        for s in v.scores:
            mins[s.option_index] = min(mins.get(s.option_index, 10), s.score)
    return max(mins.values()) if mins else None


def choose_effort(ctx: NegotiationContext) -> Effort:
    """Effort for the mediator call of round ctx.round. Never "high": in the
    measured "conflict" runs it cost the most tokens with no quality gain.

    low in round 1; medium if the previous round's best min was < 4 or every option
    was rejected (nothing scored); otherwise low.
    """
    if ctx.round <= 1 or not ctx.verdicts:
        return "low"
    last = round_best_min(ctx.verdicts[-1])
    if last is None or last < STRUGGLING_BELOW:
        return "medium"
    return "low"
