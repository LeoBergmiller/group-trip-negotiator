"""Fan a proposal out to every traveler agent concurrently and collect verdicts."""

from __future__ import annotations

import asyncio
import logging
import time

from agents import Agent, Runner

from core.schemas import NegotiationEvent, Proposal, TravelerVerdict, Usage
from core.state import NegotiationContext
from negotiator.privacy import scrub_verdict
from negotiator.traveler import make_traveler_agent

logger = logging.getLogger(__name__)

# Per attempt (one call plus its backup). Normal traveler calls take a few seconds;
# stalls return nothing at all, so a second identical call usually answers first.
# Worst case per round: two attempts, about 2 x TRAVELER_CALL_TIMEOUT_S.
TRAVELER_CALL_TIMEOUT_S = 30.0
# None turns hedging off.
TRAVELER_HEDGE_AFTER_S: float | None = 12.0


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


async def _run_agent(
    ctx: NegotiationContext, agent: Agent, traveler_id: str, n_options: int, label: str
) -> TravelerVerdict:
    """One model call, recorded in ctx.usage as `label` whatever happens (a failed or
    cancelled call with 0 tokens)."""
    start = time.perf_counter()

    def record(input_tokens: int = 0, output_tokens: int = 0) -> None:
        ctx.usage.append(
            Usage(
                agent=label,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round((time.perf_counter() - start) * 1000),
            )
        )

    try:
        result = await Runner.run(agent, "Score the current proposal.", context=ctx)
    except BaseException:  # failed, timed out, or lost the race to the backup call
        record()
        raise
    usage = result.context_wrapper.usage
    record(usage.input_tokens, usage.output_tokens)
    verdict = result.final_output_as(TravelerVerdict, raise_if_incorrect_type=True)
    # Scrub before the verdict is stored, emitted or shown to the mediator.
    return scrub_verdict(
        _validated(verdict, traveler_id, n_options), ctx.group.traveler(traveler_id)
    )


async def _call_once(
    ctx: NegotiationContext, traveler_id: str, n_options: int
) -> TravelerVerdict:
    """One attempt: a call, plus an identical backup call (recorded as
    "traveler:<id>[hedge]") if the first has not answered after
    TRAVELER_HEDGE_AFTER_S. The first valid answer wins and the other call is
    cancelled. Raises TimeoutError TRAVELER_CALL_TIMEOUT_S after the first call
    started, or the last call's error if every call failed. A call that fails before
    the hedge point is not hedged (the retry in _call_with_retry handles it)."""
    agent = make_traveler_agent(traveler_id)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + TRAVELER_CALL_TIMEOUT_S
    hedge_at = (
        None if TRAVELER_HEDGE_AFTER_S is None else loop.time() + TRAVELER_HEDGE_AFTER_S
    )
    tasks = {
        asyncio.create_task(_run_agent(ctx, agent, traveler_id, n_options, agent.name))
    }
    error: BaseException | None = None
    try:
        while tasks:
            wake = deadline if hedge_at is None else min(deadline, hedge_at)
            done, _ = await asyncio.wait(
                tasks, timeout=max(0.0, wake - loop.time()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                tasks.discard(task)
                if task.exception() is None:
                    return task.result()
                error = task.exception()
            if loop.time() >= deadline and tasks:
                raise TimeoutError(f"no answer after {TRAVELER_CALL_TIMEOUT_S} s")
            if hedge_at is not None and loop.time() >= hedge_at:
                hedge_at = None
                if tasks:  # the first call is still waiting
                    logger.info("traveler %s: no answer yet, hedging", traveler_id)
                    tasks.add(asyncio.create_task(_run_agent(
                        ctx, agent, traveler_id, n_options, f"{agent.name}[hedge]"
                    )))
        assert error is not None
        raise error
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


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

