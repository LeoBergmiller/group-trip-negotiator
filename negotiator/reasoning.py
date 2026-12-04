"""Pick the mediator's reasoning effort from how the negotiation is going."""

from __future__ import annotations

from typing import Literal

from core.schemas import TravelerVerdict
from core.state import NegotiationContext

Effort = Literal["low", "medium", "high"]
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


def choose_effort(ctx: NegotiationContext, max_rounds: int = 3) -> Effort:
    """Effort for the mediator call of round ctx.round.

    low in round 1; high only in the final round if no option so far has reached a
    min score of 4; medium if the previous round's best min was < 4 or every option
    was rejected (no verdicts); otherwise low.
    """
    if ctx.round <= 1 or not ctx.verdicts:
        return "low"
    best_each_round = [round_best_min(vs) for vs in ctx.verdicts]
    best_so_far = max((b for b in best_each_round if b is not None), default=None)
    if ctx.round >= max_rounds and (best_so_far is None or best_so_far < STRUGGLING_BELOW):
        return "high"
    last = best_each_round[-1]
    if last is None or last < STRUGGLING_BELOW:
        return "medium"
    return "low"
