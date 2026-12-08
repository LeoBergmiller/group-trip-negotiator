"""Fan a proposal out to every traveler agent concurrently and collect verdicts."""

from __future__ import annotations

import asyncio
import logging
import time

from agents import Runner

from core.schemas import NegotiationEvent, Proposal, TravelerVerdict, Usage
from core.state import NegotiationContext
from negotiator.privacy import scrub_verdict
from negotiator.traveler import make_traveler_agent
from negotiator.vertex import model_timeout_s

logger = logging.getLogger(__name__)


def _validated(
    verdict: TravelerVerdict, traveler_id: str, n_options: int
) -> TravelerVerdict:
    """Force the real traveler_id; require exactly one score per option.

    If there is one score per option but the option_index values are wrong (seen:
    [0, 9] for 2 options, the score copied into the index), they are renumbered
    in the order given, which is the order the options were listed in."""
    indexes = sorted(s.option_index for s in verdict.scores)
    if indexes != list(range(n_options)):
        if len(verdict.scores) != n_options:
            raise ValueError(
                f"expected one score per option 0..{n_options - 1}, got {indexes}"
            )
        logger.warning(
            "traveler %s: option_index %s renumbered 0..%d in order",
            traveler_id, [s.option_index for s in verdict.scores], n_options - 1,
        )
        verdict = verdict.model_copy(update={"scores": [
            s.model_copy(update={"option_index": i}) for i, s in enumerate(verdict.scores)
        ]})
    return verdict.model_copy(update={"traveler_id": traveler_id})


async def _call_once(
    ctx: NegotiationContext, traveler_id: str, n_options: int
) -> TravelerVerdict:
    agent = make_traveler_agent(traveler_id)
    start = time.perf_counter()
    result = await asyncio.wait_for(
        Runner.run(agent, "Score the current proposal.", context=ctx),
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
    verdict = result.final_output_as(TravelerVerdict, raise_if_incorrect_type=True)
    # Scrub before the verdict is stored, emitted or shown to the mediator.
    return scrub_verdict(
        _validated(verdict, traveler_id, n_options), ctx.group.traveler(traveler_id)
    )


async def _call_with_retry(
    ctx: NegotiationContext, traveler_id: str, n_options: int
) -> tuple[str, TravelerVerdict | Exception]:
    """One retry. Returns the exception instead of raising, so the round goes on."""
    for attempt in (1, 2):
        try:
            return traveler_id, await _call_once(ctx, traveler_id, n_options)
        except Exception as e:  # ModelBehaviorError, timeouts, bad scores, API errors
            logger.warning("traveler %s attempt %d failed: %r", traveler_id, attempt, e)
            last = e
    return traveler_id, last


async def evaluate(ctx: NegotiationContext, proposal: Proposal) -> list[TravelerVerdict]:
    """Score `proposal`, which must be ctx.proposals[-1] (the travelers read it there).

    Emits a "verdict" event as each traveler finishes and an "error" event for a
    traveler that failed twice; that traveler is left out of the returned list.
    """
    if not ctx.proposals or ctx.proposals[-1] is not proposal:
        raise ValueError("append the proposal to ctx.proposals before evaluate()")
    n = len(proposal.options)
    tasks = [
        asyncio.create_task(_call_with_retry(ctx, t.id, n)) for t in ctx.group.travelers
    ]
    verdicts: list[TravelerVerdict] = []
    for fut in asyncio.as_completed(tasks):
        tid, outcome = await fut
        if isinstance(outcome, TravelerVerdict):
            verdicts.append(outcome)
            event_type, payload = "verdict", outcome.model_dump(mode="json")
        else:
            event_type = "error"
            payload = {
                "traveler_id": tid,
                "message": f"traveler agent failed twice: {type(outcome).__name__}",
            }
        await ctx.emit(
            NegotiationEvent(
                type=event_type, round=ctx.round, payload=payload, ts=time.time()
            )
        )
    order = {t.id: i for i, t in enumerate(ctx.group.travelers)}
    return sorted(verdicts, key=lambda v: order[v.traveler_id])

