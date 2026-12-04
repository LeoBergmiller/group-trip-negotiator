"""Multi-agent negotiation loop: mediator proposes, travelers score, critic judges."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from agents import Runner

from constraints import checker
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
from negotiator.fanout import evaluate
from negotiator.mediator import Pair, make_mediator_agent
from negotiator.privacy import generic_reason
from negotiator.reasoning import choose_effort

logger = logging.getLogger(__name__)

ACCEPT_MIN_SCORE = 6
MEDIATOR_TIMEOUT_S = 60
# One check_options call, one optional re-check, the answer, and one spare turn.
MEDIATOR_MAX_TURNS = 4
# Rejections that say the destination + lodging pair itself is the problem.
_PAIR_KINDS = {"budget", "dealbreaker", "catalog"}

MediatorEffort = Literal["dynamic", "low", "medium", "high"]
# Why the loop stopped; goes in the final event payload as "stop_reason".
# "error" (the mediator failed twice) is not in the original list; see negotiate().
StopReason = Literal["agreed", "no_improvement", "max_rounds", "time", "infeasible", "error"]
Rejected = list[tuple[Itinerary, list[Violation]]]


@dataclass
class _Best:
    min_score: int
    mean_score: float
    itinerary: Itinerary
    verdicts: list[TravelerVerdict]
    round: int

    @property
    def key(self) -> tuple[int, float]:
        return (self.min_score, self.mean_score)


class _MediatorTimeout(Exception):
    pass


async def _emit(ctx: NegotiationContext, type_: str, payload: dict[str, Any]) -> None:
    await ctx.emit(
        NegotiationEvent(type=type_, round=ctx.round, payload=payload, ts=time.time())
    )


async def _propose(
    ctx: NegotiationContext,
    rejected: Rejected,
    do_not_propose: list[Pair],
    effort: str,
    with_tool: bool,
) -> Proposal | None:
    """One mediator call with one retry. None (after an "error" event) if both fail.

    Raises _MediatorTimeout (after an "error" event) if a call exceeds
    MEDIATOR_TIMEOUT_S: the run then ends with the best option so far.
    """
    for attempt in (1, 2):
        agent = make_mediator_agent(
            rejected, do_not_propose=do_not_propose, effort=effort, with_tool=with_tool
        )
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                Runner.run(
                    agent,
                    f"Propose options for round {ctx.round}.",
                    context=ctx,
                    max_turns=MEDIATOR_MAX_TURNS,
                ),
                timeout=MEDIATOR_TIMEOUT_S,
            )
        except TimeoutError:
            logger.warning("mediator timed out after %ds", MEDIATOR_TIMEOUT_S)
            # Record the call so call counts are honest; its tokens are never reported.
            ctx.usage.append(
                Usage(
                    agent="mediator[timeout]",
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=round((time.perf_counter() - start) * 1000),
                )
            )
            await _emit(
                ctx,
                "error",
                {"message": f"Mediator timed out after {MEDIATOR_TIMEOUT_S} s."},
            )
            raise _MediatorTimeout from None
        except Exception as e:
            logger.warning("mediator attempt %d failed: %r", attempt, e)
            last = e
            continue
        usage = result.context_wrapper.usage
        ctx.usage.append(
            Usage(
                agent=agent.name,  # e.g. "mediator[low]"
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                latency_ms=round((time.perf_counter() - start) * 1000),
            )
        )
        try:
            proposal = result.final_output_as(Proposal, raise_if_incorrect_type=True)
        except Exception as e:
            logger.warning("mediator attempt %d bad output: %r", attempt, e)
            last = e
            continue
        # The LLM's round number is not trusted.
        return proposal.model_copy(update={"round": ctx.round})
    await _emit(
        ctx, "error", {"message": f"Mediator failed twice: {type(last).__name__}."}
    )
    return None


def _option_scores(n_options: int, verdicts: list[TravelerVerdict]) -> list[list[int]]:
    scores: list[list[int]] = [[] for _ in range(n_options)]
    for v in verdicts:
        for s in v.scores:
            scores[s.option_index].append(s.score)
    return scores


def _pick(valid: list[Itinerary], verdicts: list[TravelerVerdict], r: int) -> _Best:
    """Highest min score across travelers; ties broken by the higher mean."""
    scores = _option_scores(len(valid), verdicts)
    i = max(
        range(len(valid)),
        key=lambda i: (min(scores[i]), sum(scores[i]) / len(scores[i])),
    )
    return _Best(min(scores[i]), sum(scores[i]) / len(scores[i]), valid[i], verdicts, r)


def _public_violation(group: GroupRequest, v: Violation) -> Violation:
    """Violation safe for the browser: generic text, no traveler id unless dates."""
    return Violation(
        kind=v.kind,
        traveler_id=v.traveler_id if v.kind == "dates" else None,
        detail=generic_reason(group, v, name_people=False),
    )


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
    the previous round's duration fits in `time_budget_s`. From round 2 on, if the
    round's best min score is not higher than the previous round's, it stops early.
    Whenever it stops without agreement (time, max_rounds, no improvement, mediator
    timeout or failure) it returns the best checked option so far with
    deadlock=True. The final event carries "stop_reason": agreed | no_improvement |
    max_rounds | time (budget or mediator timeout) | infeasible | error (mediator
    failed twice). Must never put another traveler's private
    fields in any prompt or event: build every profile view with
    core.state.visible_profile. Every model call's tokens and latency go into
    `usage`.

    Per round: "round_start"; "proposal" with only the options that passed the
    checker in "options" (verdict option_index values refer to these), "rejected"
    with privacy-safe reasons, and "effort"; "critic" (a CriticReport, also kept in
    ctx.critic_reports); one "verdict" per traveler. ctx.proposals holds the checked
    options; when none pass it holds the raw proposal and that round's verdict list
    is empty.

    mediator_effort / mediator_tool exist for measurement (compare_mediator.py):
    "dynamic" picks low or medium per round with reasoning.choose_effort. The
    check_options tool is off by default: with it, medium-effort mediator calls
    went past the 60 s timeout in every measured "conflict" run.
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

        try:
            proposal = await _propose(ctx, rejected, do_not_propose, effort, mediator_tool)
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

        if valid:
            scored = Proposal(round=r, options=valid)
            ctx.proposals.append(scored)
            verdicts = await evaluate(ctx, scored)
        else:
            ctx.proposals.append(proposal)
            verdicts = []
        ctx.verdicts.append(verdicts)
        prev_round_s = time.perf_counter() - round_start

        pick = _pick(valid, verdicts, r) if verdicts else None
        if pick is not None and (best is None or pick.key > best.key):
            best = pick
        if pick is not None and pick.min_score >= ACCEPT_MIN_SCORE:
            stop_reason = "agreed"
            break
        # Early stop: this round's best min did not beat the previous round's (a
        # round with nothing scored counts as no improvement).
        round_best = pick.min_score if pick is not None else None
        if r >= 2 and r < max_rounds and not _improved(round_best, prev_round_best):
            stop_reason = "no_improvement"
            break
        prev_round_best = round_best

    final = result(best, deadlock=stop_reason != "agreed")
    logger.info(
        "negotiation done: rounds=%d stop=%s deadlock=%s min_score=%s picked_round=%s",
        ctx.round,
        stop_reason,
        final.deadlock,
        best.min_score if best else None,
        best.round if best else None,
    )
    await _emit(
        ctx, "final", final.model_dump(mode="json") | {"stop_reason": stop_reason}
    )
    return final


def _improved(current: int | None, previous: int | None) -> bool:
    if current is None:
        return False
    return previous is None or current > previous
