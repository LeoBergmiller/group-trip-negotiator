"""Multi-agent negotiation loop: mediator proposes, travelers score, critic judges."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from agents import Runner
from agents.exceptions import ModelBehaviorError

from constraints import checker
from constraints.public_text import public_violation
from core.schemas import (
    Catalog,
    CheckResult,
    CriticReport,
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
from negotiator.fallback import fallback_itinerary
from negotiator.fanout import evaluate
from negotiator.mediator import (
    MEDIATOR_CALL_TIMEOUT_MEDIUM_S,
    MEDIATOR_CALL_TIMEOUT_S,
    Pair,
    make_mediator_agent,
)
from negotiator.privacy import generic_reason
from negotiator.reasoning import choose_effort

logger = logging.getLogger(__name__)

ACCEPT_MIN_SCORE = 6
# Agreement cannot end the run before this round: round 1 alone agreed in 74% of eval
# runs and closed less of the random -> oracle gap than runs that went on (0.24 vs 0.37).
MIN_ROUNDS_TO_AGREE = 2
MEDIATOR_TIMEOUT_S = MEDIATOR_CALL_TIMEOUT_S  # per call at low effort (30 s)
MEDIATOR_TIMEOUT_MEDIUM_S = MEDIATOR_CALL_TIMEOUT_MEDIUM_S  # medium/high effort (40 s)
# Hedged call: if the mediator has not answered after this fraction of its timeout
# (20 s at low effort), a second identical call starts and the first answer wins.
# Stalls return no tokens at all; normal calls take 13-18 s. None turns hedging off.
MEDIATOR_HEDGE_AFTER_FRACTION: float | None = 2 / 3
# Waits before the 1st and 2nd retry after a rate limit (429).
RATE_LIMIT_BACKOFF_S = (3, 8)
# One check_options call, one optional re-check, the answer, and one spare turn.
MEDIATOR_MAX_TURNS = 4
# Rejections that say the destination + lodging pair itself is the problem.
_PAIR_KINDS = {"budget", "dealbreaker", "catalog"}

MediatorEffort = Literal["dynamic", "low", "medium", "high"]
# Why the loop stopped; goes in the final event payload as "stop_reason".
# "error": the mediator failed after its retries. "fallback": no round gave a valid
# option, so a code-built plan is returned.
StopReason = Literal[
    "agreed", "no_improvement", "max_rounds", "time", "infeasible", "error", "fallback"
]
FALLBACK_NOTE = (
    "Not negotiated: no round produced a valid option, so this plan was built by code "
    "from the feasible set. The travelers' agents did not score it."
)
Rejected = list[tuple[Itinerary, list[Violation]]]


@dataclass
class _Best:
    min_score: int
    mean_score: float
    itinerary: Itinerary
    verdicts: list[TravelerVerdict]
    round: int
    complete: bool  # every traveler scored it (none failed twice)

    @property
    def key(self) -> tuple[int, float]:
        return (self.min_score, self.mean_score)

    @property
    def accepted(self) -> bool:
        """Everyone scored it at least ACCEPT_MIN_SCORE. A traveler whose agent failed
        never accepted it, so an incomplete pick is never agreement."""
        return self.complete and self.min_score >= ACCEPT_MIN_SCORE


class _MediatorTimeout(Exception):
    pass


class _CallFailed(Exception):
    """One mediator call failed; `error` is the original exception."""

    def __init__(self, error: BaseException, tokens_back: bool) -> None:
        super().__init__(repr(error))
        self.error, self.tokens_back = error, tokens_back


async def _emit(ctx: NegotiationContext, type_: str, payload: dict[str, Any]) -> None:
    await ctx.emit(
        NegotiationEvent(type=type_, round=ctx.round, payload=payload, ts=time.time())
    )


_sleep = asyncio.sleep  # patched in tests


def _is_rate_limit(e: BaseException) -> bool:
    """A 429 from LiteLLM / Vertex, possibly wrapped by the Agents SDK."""
    seen: BaseException | None = e
    while seen is not None:
        if type(seen).__name__ == "RateLimitError" or getattr(seen, "status_code", None) == 429:
            return True
        if "RESOURCE_EXHAUSTED" in str(seen):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


def _call_timeout_s(effort: str | None) -> float:
    """wait_for limit for one mediator call (module constants, so tests can patch)."""
    return MEDIATOR_TIMEOUT_MEDIUM_S if effort in ("medium", "high") else MEDIATOR_TIMEOUT_S


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, TimeoutError) or type(e).__name__ in ("Timeout", "APITimeoutError")


def _usage(
    agent_name: str, start: float, input_tokens: int = 0, output_tokens: int = 0
) -> Usage:
    return Usage(
        agent=agent_name, input_tokens=input_tokens, output_tokens=output_tokens,
        latency_ms=round((time.perf_counter() - start) * 1000),
    )


async def _mediator_call(ctx: NegotiationContext, agent: Any) -> Proposal:
    """One mediator call, recorded in ctx.usage whatever happens (a failed or
    cancelled call with 0 tokens). Raises _CallFailed on any failure."""
    start = time.perf_counter()
    try:
        result = await Runner.run(
            agent,
            f"Propose options for round {ctx.round}.",
            context=ctx,
            max_turns=MEDIATOR_MAX_TURNS,
        )
    except asyncio.CancelledError:  # lost a hedged race, or the attempt timed out
        ctx.usage.append(_usage(agent.name, start))
        raise
    except Exception as e:  # noqa: BLE001
        ctx.usage.append(_usage(agent.name, start))
        # ModelBehaviorError: the model did answer, but not with valid output.
        raise _CallFailed(e, isinstance(e, ModelBehaviorError)) from e
    usage = result.context_wrapper.usage
    ctx.usage.append(_usage(agent.name, start, usage.input_tokens, usage.output_tokens))
    try:
        return result.final_output_as(Proposal, raise_if_incorrect_type=True)
    except Exception as e:  # noqa: BLE001
        raise _CallFailed(e, usage.output_tokens > 0) from e


async def _hedged_mediator_call(
    ctx: NegotiationContext, agent: Any, call_timeout: float
) -> Proposal:
    """`agent`'s call, plus an identical one (named "...,hedge]") if the first has
    not answered after MEDIATOR_HEDGE_AFTER_FRACTION * call_timeout. The first
    valid answer wins and the other call is cancelled. Without a hedge the call gets
    call_timeout; with one, both calls wait until call_timeout after the hedge
    started. Raises _CallFailed (TimeoutError inside) if neither answers in time,
    else the failure of the last call to fail."""
    first = asyncio.create_task(_mediator_call(ctx, agent))
    tasks = [first]
    start = time.perf_counter()
    hedge_after = (
        call_timeout * MEDIATOR_HEDGE_AFTER_FRACTION
        if MEDIATOR_HEDGE_AFTER_FRACTION is not None
        else call_timeout
    )
    try:
        await asyncio.wait(tasks, timeout=hedge_after)
        if not first.done() and MEDIATOR_HEDGE_AFTER_FRACTION is not None:
            logger.info("mediator %s: no answer after %.0fs, hedging", agent.name, hedge_after)
            hedge = agent.clone(name=agent.name[:-1] + ",hedge]")
            tasks.append(asyncio.create_task(_mediator_call(ctx, hedge)))
        end = start + hedge_after + call_timeout if len(tasks) > 1 else start + call_timeout
        pending = {t for t in tasks if not t.done()}
        last_error: BaseException | None = None
        for t in tasks:
            if t.done():
                if t.exception() is None:
                    return t.result()
                last_error = t.exception()
        while pending:
            done, pending = await asyncio.wait(
                pending, timeout=max(0.0, end - time.perf_counter()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            for t in done:
                if t.exception() is None:
                    return t.result()
                last_error = t.exception()
        if pending or last_error is None:
            raise _CallFailed(TimeoutError(), False)
        raise last_error
    finally:
        for t in tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _propose(
    ctx: NegotiationContext,
    rejected: Rejected,
    do_not_propose: list[Pair],
    effort: str,
    with_tool: bool,
    deadline: float = float("inf"),
    retry_timeout: bool = True,
) -> Proposal | None:
    """One mediator call, with retries we control (LiteLLM's own are off):

    - rate limit (429): wait RATE_LIMIT_BACKOFF_S[0], retry; then [1], retry;
    - timeout (_call_timeout_s: 30 s low, 40 s medium/high): retry once at "low"
      effort, unless retry_timeout is False (final round with a valid option in hand);
    - any other failure (bad output, model error): retry once.
    No retry starts after `deadline` (a time.perf_counter() value).
    Each attempt is hedged (_hedged_mediator_call), so an attempt where both calls
    stall ends after about 1.67 x its timeout (50 s at low effort).

    Every call goes into ctx.usage: "mediator[low]", "mediator[low,hedge]",
    "mediator[low,retry]", "mediator[low,retry,hedge]", and failed or cancelled calls
    with 0 tokens. Each failure is logged with its exception class and
    whether any tokens came back, so a 429 can be told from a hang.

    Returns None (after an "error" event) if it gives up on a non-timeout failure;
    raises _MediatorTimeout (after an "error" event) if the last failure was a timeout.
    """
    backoffs = list(RATE_LIMIT_BACKOFF_S)
    timeout_retried = other_retried = False
    attempt = 0
    while True:
        attempt += 1
        agent = make_mediator_agent(
            rejected, do_not_propose=do_not_propose, effort=effort,
            with_tool=with_tool, retry=attempt > 1,
        )
        start = time.perf_counter()
        call_timeout = _call_timeout_s(effort)
        try:
            proposal = await _hedged_mediator_call(ctx, agent, call_timeout)
        except _CallFailed as failed:
            error, tokens_back = failed.error, failed.tokens_back
        else:
            # The LLM's round number is not trusted.
            return proposal.model_copy(update={"round": ctx.round})

        kind = (
            "rate_limit" if _is_rate_limit(error)
            else "timeout" if _is_timeout(error)
            else "other"
        )
        logger.warning(
            "mediator attempt %d (%s) failed after %.1fs: %s (%s), tokens back: %s",
            attempt, agent.name, time.perf_counter() - start, type(error).__name__,
            kind, "yes" if tokens_back else "no",
        )
        wait: float | None = None
        if kind == "rate_limit" and backoffs:
            wait = backoffs.pop(0)
        elif kind == "timeout" and not timeout_retried and retry_timeout:
            timeout_retried, wait, effort = True, 0, "low"
        elif kind == "other" and not other_retried:
            other_retried, wait = True, 0
        if wait is not None and time.perf_counter() + wait < deadline:
            await _sleep(wait)
            continue

        what = (
            f"timed out after {time.perf_counter() - start:.0f} s" if kind == "timeout"
            else f"failed: {type(error).__name__}"
        )
        await _emit(
            ctx, "error",
            {"message": f"Mediator {what} ({attempt} attempt{'s' if attempt > 1 else ''})."},
        )
        if kind == "timeout":
            raise _MediatorTimeout from None
        return None


def _option_scores(n_options: int, verdicts: list[TravelerVerdict]) -> list[list[int]]:
    scores: list[list[int]] = [[] for _ in range(n_options)]
    for v in verdicts:
        for s in v.scores:
            scores[s.option_index].append(s.score)
    return scores


def _pick(
    valid: list[Itinerary], verdicts: list[TravelerVerdict], r: int, n_travelers: int
) -> _Best:
    """Highest min score across the travelers who answered; ties broken by the higher
    mean. `complete` is False when some traveler's verdict is missing."""
    scores = _option_scores(len(valid), verdicts)
    i = max(
        range(len(valid)),
        key=lambda i: (min(scores[i]), sum(scores[i]) / len(scores[i])),
    )
    return _Best(
        min(scores[i]), sum(scores[i]) / len(scores[i]), valid[i], verdicts, r,
        complete=len(verdicts) == n_travelers,
    )


def _public_violation(group: GroupRequest, v: Violation) -> Violation:
    """Violation safe for the browser: generic text, no traveler id for budget or
    dealbreaker violations (constraints.public_text.public_violation)."""
    return Violation(**public_violation(group, v))


def _option_label(it: Itinerary, catalog: Catalog) -> str:
    dest = (
        catalog.destination(it.destination_id).name
        if catalog.has_destination(it.destination_id)
        else it.destination_id
    )
    lodging = (
        catalog.lodging(it.lodging_id).name
        if catalog.has_lodging(it.lodging_id)
        else it.lodging_id
    )
    return f"{dest} / {lodging}"


def _critic_report(
    group: GroupRequest, catalog: Catalog, n_valid: int, rejected: Rejected
) -> CriticReport:
    violations = [_public_violation(group, v) for _, vs in rejected for v in vs]
    feedback = [
        f"{_option_label(it, catalog)}: "
        + "; ".join(dict.fromkeys(generic_reason(group, v, name_people=False) for v in vs))
        for it, vs in rejected
    ]
    return CriticReport(
        check=CheckResult(ok=n_valid > 0, violations=violations, cost_per_traveler={}),
        fairness_score=None,
        verdict="pass" if n_valid > 0 else "revise",
        feedback=feedback,
    )


async def negotiate(
    group: GroupRequest,
    catalog: Catalog,
    emit: EmitFn,
    *,
    max_rounds: int = 3,
    time_budget_s: float = 150,
    mediator_effort: MediatorEffort = "dynamic",
    mediator_tool: bool = False,
) -> NegotiationResult:
    """Run the full negotiation for one group and return the final pick.

    Called by the FastAPI SSE endpoint and by evals. Computes the feasible set
    first; if it is empty, returns itinerary=None, deadlock=False and puts
    binding_constraint in the final event (infeasible is not a deadlock). Emits a
    NegotiationEvent for every step. A new round starts only if elapsed time plus
    the previous round's duration fits in `time_budget_s`. Agreement (an option every
    traveler scored at least ACCEPT_MIN_SCORE; a traveler whose agent failed twice
    has not accepted) ends the run only from round MIN_ROUNDS_TO_AGREE on,
    and a run that stops early with such an option in hand counts as agreed. From
    round 2 on, if the round's best min score is not higher than the previous
    round's, it stops early.
    Whenever it stops without agreement (time, max_rounds, no improvement, mediator
    timeout or failure) it returns the best checked option so far with
    deadlock=True. If no round produced a checker-valid option at all, it returns a
    code-built plan (negotiator.fallback, no model calls) with stop_reason
    "fallback", negotiated=False and a fallback_note. The final event carries
    "stop_reason": agreed | no_improvement | max_rounds | time (budget or mediator
    timeout) | infeasible | error (mediator failed after retries) | fallback. Must
    never put another traveler's private fields in any prompt or event: build every
    profile view with core.state.visible_profile. Every model call's tokens and
    latency go into `usage`.

    Per round: "round_start"; "proposal" with only the options that passed the
    checker in "options" (verdict option_index values refer to these), "rejected"
    with privacy-safe reasons, and "effort"; "critic" (a CriticReport, also kept in
    ctx.critic_reports); one "verdict" per traveler. ctx.proposals holds the checked
    options; when none pass it holds the raw proposal and that round's verdict list
    is empty.

    mediator_effort / mediator_tool exist for measurement (compare_mediator.py):
    "dynamic" picks low or medium per round with reasoning.choose_effort. The
    check_options tool is off by default: with it, medium-effort mediator calls
    timed out in every measured "conflict" run (the limit was 60 s then).
    """
    start = time.perf_counter()
    ctx = NegotiationContext(
        group=group,
        catalog=catalog,
        feasible=checker.feasible_set(group, catalog),
        emit=emit,
    )

    def result(
        itinerary: Itinerary | None, verdicts: list[TravelerVerdict], deadlock: bool
    ) -> NegotiationResult:
        return NegotiationResult(
            itinerary=itinerary,
            check=(
                checker.check_itinerary(itinerary, group, catalog) if itinerary else None
            ),
            rounds=ctx.round,
            deadlock=deadlock,
            verdicts=verdicts,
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
        final = result(None, [], deadlock=False)
        await _emit(
            ctx,
            "final",
            final.model_dump(mode="json")
            | {
                "binding_constraint": ctx.feasible.binding_constraint,
                "stop_reason": "infeasible",
            },
        )
        return final

    best: _Best | None = None
    rejected: Rejected = []
    do_not_propose: list[Pair] = []
    stop_reason: StopReason = "max_rounds"
    prev_round_best: int | None = None  # best min score of the previous round
    prev_round_s = 0.0
    unscored: Itinerary | None = None  # first valid option, in case none gets scored
    for r in range(1, max_rounds + 1):
        elapsed = time.perf_counter() - start
        if elapsed + prev_round_s >= time_budget_s:
            logger.info(
                "not starting round %d: %.0fs elapsed + %.0fs last round >= %.0fs budget",
                r, elapsed, prev_round_s, time_budget_s,
            )
            stop_reason = "time"
            break
        round_start = time.perf_counter()
        ctx.round = r
        effort = (
            choose_effort(ctx)
            if mediator_effort == "dynamic"
            else mediator_effort
        )
        await _emit(ctx, "round_start", {"round": r, "effort": effort})

        # Last allowed round with a checker-valid option already in hand: a hung
        # call is not retried; the run stops ("time") with the best option so far.
        have_valid = best is not None or unscored is not None
        retry_timeout = not (r == max_rounds and have_valid)
        try:
            proposal = await _propose(
                ctx, rejected, do_not_propose, effort, mediator_tool,
                deadline=start + time_budget_s, retry_timeout=retry_timeout,
            )
        except _MediatorTimeout:
            stop_reason = "time"
            break
        if proposal is None:
            stop_reason = "error"
            break

        valid: list[Itinerary] = []
        rejected = []
        for it in proposal.options:
            check = checker.check_itinerary(it, group, catalog)
            if check.ok:
                valid.append(it)
            else:
                rejected.append((it, check.violations))
                if any(v.kind in _PAIR_KINDS for v in check.violations):
                    do_not_propose.append((it.destination_id, it.lodging_id))
        await _emit(
            ctx,
            "proposal",
            {
                "round": r,
                "effort": effort,
                "options": [it.model_dump(mode="json") for it in valid],
                "rejected": [
                    {
                        "itinerary": it.model_dump(mode="json"),
                        "violations": list(
                            dict.fromkeys(
                                generic_reason(group, v, name_people=False) for v in vs
                            )
                        ),
                    }
                    for it, vs in rejected
                ],
            },
        )
        report = _critic_report(group, catalog, len(valid), rejected)
        ctx.critic_reports.append(report)
        await _emit(ctx, "critic", report.model_dump(mode="json"))

        if valid and unscored is None:
            unscored = valid[0]
        if valid:
            scored = Proposal(round=r, options=valid)
            ctx.proposals.append(scored)
            verdicts = await evaluate(ctx, scored)
        else:
            ctx.proposals.append(proposal)
            verdicts = []
        ctx.verdicts.append(verdicts)
        prev_round_s = time.perf_counter() - round_start

        pick = _pick(valid, verdicts, r, len(group.travelers)) if verdicts else None
        improved = _improved(pick.min_score if pick is not None else None, prev_round_best)
        if pick is not None and (best is None or pick.key > best.key):
            best = pick
        if (
            best is not None
            and best.accepted
            and r >= min(MIN_ROUNDS_TO_AGREE, max_rounds)
        ):
            stop_reason = "agreed"
            break
        # Early stop: this round found nothing better than the previous one (a
        # round with nothing scored counts as no improvement).
        if r >= 2 and r < max_rounds and not improved:
            stop_reason = "no_improvement"
            break
        prev_round_best = pick.min_score if pick is not None else None

    # The run stopped early (no improvement, out of rounds or time) but an option from
    # an earlier round is one everyone already accepted: that is agreement.
    if (
        best is not None
        and best.accepted
        and stop_reason in ("no_improvement", "max_rounds", "time")
    ):
        stop_reason = "agreed"
    extra: dict[str, Any] = {}
    if best is not None:
        final = result(best.itinerary, best.verdicts, deadlock=stop_reason != "agreed")
    elif unscored is not None:
        # Valid options existed but no traveler verdict came back: show the first.
        final = result(unscored, [], deadlock=True)
    else:
        plan = fallback_itinerary(group, catalog, ctx.feasible)
        if plan is not None:
            logger.warning("no valid option after %s; returning the fallback plan", stop_reason)
            stop_reason = "fallback"
            extra = {"negotiated": False, "fallback_note": FALLBACK_NOTE}
        final = result(plan, [], deadlock=True)
    logger.info(
        "negotiation done: rounds=%d stop=%s deadlock=%s min_score=%s picked_round=%s",
        ctx.round,
        stop_reason,
        final.deadlock,
        best.min_score if best else None,
        best.round if best else None,
    )
    await _emit(
        ctx, "final",
        final.model_dump(mode="json") | {"stop_reason": stop_reason} | extra,
    )
    return final


def _improved(current: int | None, previous: int | None) -> bool:
    if current is None:
        return False
    return previous is None or current > previous
