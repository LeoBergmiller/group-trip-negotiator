"""Multi-agent negotiation loop: mediator proposes, travelers score, critic judges."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from agents import Runner

from constraints import checker
from core.schemas import (
    Catalog,
    GroupRequest,
    Itinerary,
    NegotiationEvent,
    NegotiationResult,
    Proposal,
    TravelerVerdict,
    Usage,
    Violation,
)
from core.state import EmitFn, NegotiationContext
from negotiator.fanout import evaluate
from negotiator.mediator import make_mediator_agent, public_violation_text
from negotiator.vertex import model_timeout_s

logger = logging.getLogger(__name__)

ACCEPT_MIN_SCORE = 6


@dataclass
class _Best:
    min_score: int
    itinerary: Itinerary
    verdicts: list[TravelerVerdict]
    round: int


async def _emit(ctx: NegotiationContext, type_: str, payload: dict[str, Any]) -> None:
    await ctx.emit(
        NegotiationEvent(type=type_, round=ctx.round, payload=payload, ts=time.time())
    )


async def _propose(
    ctx: NegotiationContext, rejected: list[tuple[Itinerary, list[Violation]]]
) -> Proposal | None:
    """One mediator call with one retry. None (after an "error" event) if both fail."""
    for attempt in (1, 2):
        agent = make_mediator_agent(rejected)
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                Runner.run(agent, f"Propose options for round {ctx.round}.", context=ctx),
                timeout=model_timeout_s(),
            )
            usage = result.context_wrapper.usage
            ctx.usage.append(
                Usage(
                    agent=agent.name,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    latency_ms=round((time.perf_counter() - start) * 1000),
                )
            )
            proposal = result.final_output_as(Proposal, raise_if_incorrect_type=True)
            # The LLM's round number is not trusted.
            return proposal.model_copy(update={"round": ctx.round})
        except Exception as e:
            logger.warning("mediator attempt %d failed: %r", attempt, e)
            last = e
    await _emit(
        ctx,
        "error",
        {"message": f"mediator failed twice: {type(last).__name__}"},
    )
    return None


def _min_scores(n_options: int, verdicts: list[TravelerVerdict]) -> list[int]:
    """Per option, the lowest score any responding traveler gave it."""
    mins = [10] * n_options
    for v in verdicts:
        for s in v.scores:
            mins[s.option_index] = min(mins[s.option_index], s.score)
    return mins


def _rejected_payload(
    group: GroupRequest, rejected: list[tuple[Itinerary, list[Violation]]]
) -> list[dict[str, Any]]:
    return [
        {
            "itinerary": it.model_dump(mode="json"),
            "violations": [public_violation_text(group, v) for v in vs],
        }
        for it, vs in rejected
    ]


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

    Each round's "proposal" event carries only the options that passed the checker
    in "options" (verdict option_index values refer to these), plus "rejected" with
    the dropped options and their privacy-safe violation texts. ctx.proposals holds
    the same checked options; when none pass, it holds the raw proposal and that
    round's verdict list is empty.
    """
    start = time.perf_counter()
    ctx = NegotiationContext(
        group=group,
        catalog=catalog,
        feasible=checker.feasible_set(group, catalog),
        emit=emit,
    )

    def result(best: _Best | None, deadlock: bool) -> NegotiationResult:
        return NegotiationResult(
            itinerary=best.itinerary if best else None,
            check=(
                checker.check_itinerary(best.itinerary, group, catalog) if best else None
            ),
            rounds=ctx.round,
            deadlock=deadlock,
            verdicts=best.verdicts if best else [],
            usage=ctx.usage,
            wall_ms=round((time.perf_counter() - start) * 1000),
        )

    if ctx.feasible.is_empty:
        await _emit(
            ctx,
            "error",
            {
                "binding_constraint": ctx.feasible.binding_constraint,
                "message": "No trip satisfies everyone's hard constraints.",
            },
        )
        final = result(None, deadlock=False)
        await _emit(ctx, "final", final.model_dump(mode="json"))
        return final

    best: _Best | None = None
    rejected: list[tuple[Itinerary, list[Violation]]] = []
    agreed = False
    for r in range(1, max_rounds + 1):
        if time.perf_counter() - start > time_budget_s:
            logger.info("time budget %.0fs used up before round %d", time_budget_s, r)
            break
        ctx.round = r
        await _emit(ctx, "round_start", {"round": r})

        proposal = await _propose(ctx, rejected)
        if proposal is None:
            break

        valid: list[Itinerary] = []
        rejected = []
        for it in proposal.options:
            check = checker.check_itinerary(it, group, catalog)
            if check.ok:
                valid.append(it)
            else:
                rejected.append((it, check.violations))
        await _emit(
            ctx,
            "proposal",
            {
                "round": r,
                "options": [it.model_dump(mode="json") for it in valid],
                "rejected": _rejected_payload(group, rejected),
            },
        )
        if not valid:
            ctx.proposals.append(proposal)
            ctx.verdicts.append([])
            continue

        scored = Proposal(round=r, options=valid)
        ctx.proposals.append(scored)
        verdicts = await evaluate(ctx, scored)
        ctx.verdicts.append(verdicts)
        if not verdicts:
            continue

        mins = _min_scores(len(valid), verdicts)
        pick = max(range(len(valid)), key=lambda i: mins[i])
        if best is None or mins[pick] > best.min_score:
            best = _Best(mins[pick], valid[pick], verdicts, r)
        if mins[pick] >= ACCEPT_MIN_SCORE:
            agreed = True
            break

    final = result(best, deadlock=not agreed)
    logger.info(
        "negotiation done: rounds=%d deadlock=%s min_score=%s picked_round=%s",
        ctx.round,
        final.deadlock,
        best.min_score if best else None,
        best.round if best else None,
    )
    # Payload is exactly a NegotiationResult (extra="forbid"), so the UI can
    # validate it.
    await _emit(ctx, "final", final.model_dump(mode="json"))
    return final
