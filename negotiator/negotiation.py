"""Multi-agent negotiation loop: mediator proposes, travelers score, critic judges."""

from __future__ import annotations

from core.schemas import Catalog, GroupRequest, NegotiationResult
from core.state import EmitFn


async def negotiate(
    group: GroupRequest,
    catalog: Catalog,
    emit: EmitFn,
    *,
    max_rounds: int = 3,
    time_budget_s: float = 150,
) -> NegotiationResult:
    """Run the full negotiation for one group and return the final pick.

    Called by the FastAPI SSE endpoint and by evals. Computes the feasible set
    first and stops with deadlock if it is empty. Emits a NegotiationEvent for every
    step. Must finish within `time_budget_s` (Cloud Run tasks must finish in under
    5 minutes overall); when the budget or `max_rounds` runs out, it returns the
    best checked option so far. Must never put another traveler's private fields in
    any prompt or event: build every profile view with core.state.visible_profile.
    Every model call's tokens and latency go into `usage`.
    """
    raise NotImplementedError
