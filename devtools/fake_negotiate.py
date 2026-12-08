"""Scripted stand-in for negotiator.negotiation.negotiate, for building the UI.

Used only when FAKE_NEGOTIATE=1. Makes no model calls. Same signature and event
types as the real negotiate(); every id comes from the catalog via feasible_set,
and every option is run through check_itinerary.
"""

from __future__ import annotations

import asyncio
import time

from constraints.checker import check_itinerary, feasible_set
from core.schemas import (
    Activity,
    Catalog,
    CriticReport,
    DayPlan,
    GroupRequest,
    Itinerary,
    NegotiationEvent,
    NegotiationResult,
    OptionScore,
    Proposal,
    TravelerVerdict,
    Usage,
)
from core.state import EmitFn

# Seconds between scripted steps; total run is about 8 * step_s.
DEFAULT_STEP_S = 1.0


def _days(activities: list[Activity], nights: int) -> list[DayPlan]:
    """Pack activities into days 0..nights (arrival to departure, as the mediator
    plans them): one full_day alone, or up to two half_days."""
    n_days = nights + 1
    days: list[DayPlan] = []
    half: list[str] = []
    for a in activities:
        if len(days) >= n_days:
            break
        if a.duration == "full_day":
            days.append(DayPlan(day_index=len(days), activity_ids=[a.id]))
        else:
            half.append(a.id)
            if len(half) == 2:
                days.append(DayPlan(day_index=len(days), activity_ids=half))
                half = []
    if half and len(days) < n_days:
        days.append(DayPlan(day_index=len(days), activity_ids=half))
    return days


def _options(group: GroupRequest, catalog: Catalog) -> list[Itinerary]:
    feasible = feasible_set(group, catalog)

    def appeal(dest_id: str) -> int:
        tags = set(catalog.destination(dest_id).tags)
        return sum(tag in tags for t in group.travelers for tag in t.must_do_tags)

    out: list[Itinerary] = []
    for dest_id in sorted(feasible.destinations, key=appeal, reverse=True):
        fd = feasible.destinations[dest_id]
        window = fd.windows[0]
        acts = [catalog.activity(a) for a in fd.activity_ids]
        for lodging_id in fd.lodging_ids:
            # Trim activities until the option fits everyone's budget.
            for keep in range(len(acts), -1, -1):
                it = Itinerary(
                    destination_id=dest_id,
                    start_date=window.start_date,
                    nights=window.nights,
                    lodging_id=lodging_id,
                    days=_days(acts[:keep], window.nights),
                    rationale=(
                        f"[fake] {catalog.destination(dest_id).name} covers "
                        "several people's must-dos within the shared dates."
                    ),
                )
                if check_itinerary(it, group, catalog).ok:
                    out.append(it)
                    break
            if out and out[-1].destination_id == dest_id:
                break
        if len(out) == 2:
            break
    return out


def _score(group: GroupRequest, catalog: Catalog, traveler_id: str, it: Itinerary) -> int:
    t = group.traveler(traveler_id)
    tags = set(catalog.destination(it.destination_id).tags)
    for day in it.days:
        for a in day.activity_ids:
            tags |= set(catalog.activity(a).tags)
    hits = sum(tag in tags for tag in t.must_do_tags)
    return max(2, min(10, 4 + 3 * hits - (len(t.must_do_tags) - hits)))


async def fake_negotiate(
    group: GroupRequest,
    catalog: Catalog,
    emit: EmitFn,
    *,
    max_rounds: int = 3,
    time_budget_s: float = 150,
    step_s: float = DEFAULT_STEP_S,
    stop_reason: str = "agreed",
) -> NegotiationResult:
    """`stop_reason` is what the final event reports; anything but "agreed" also
    sets deadlock=True, as the real negotiate() does."""
    start = time.perf_counter()
    usage: list[Usage] = []

    async def send(kind: str, payload: dict) -> None:
        await emit(NegotiationEvent(type=kind, round=1, payload=payload, ts=time.time()))

    options = _options(group, catalog)
    if not options:
        result = NegotiationResult(
            itinerary=None, check=None, rounds=0, deadlock=True, verdicts=[],
            usage=[], wall_ms=round((time.perf_counter() - start) * 1000),
        )
        await send("final", result.model_dump(mode="json") | {"fake": True})
        return result

    await send("round_start", {"round": 1, "fake": True})
    await asyncio.sleep(1.5 * step_s)
    proposal = Proposal(round=1, options=options)
    usage.append(Usage(agent="mediator", input_tokens=2400, output_tokens=650,
                       latency_ms=round(1500 * step_s)))
    await send("proposal", proposal.model_dump(mode="json"))

    verdicts: list[TravelerVerdict] = []
    for t in group.travelers:
        await asyncio.sleep(1.2 * step_s)
        scores = [
            OptionScore(
                option_index=i,
                score=_score(group, catalog, t.id, it),
                objections=[] if _score(group, catalog, t.id, it) >= 7
                else [f"[fake] Not much here for {t.name}'s must-dos."],
            )
            for i, it in enumerate(options)
        ]
        v = TravelerVerdict(traveler_id=t.id, scores=scores,
                            concessions=["[fake] Flexible on lodging."])
        verdicts.append(v)
        usage.append(Usage(agent=f"traveler:{t.id}", input_tokens=1300,
                           output_tokens=180, latency_ms=round(1200 * step_s)))
        await send("verdict", v.model_dump(mode="json"))

    def worst(i: int) -> int:
        return min(v.scores[i].score for v in verdicts)

    best = max(range(len(options)), key=worst)
    check = check_itinerary(options[best], group, catalog)
    await asyncio.sleep(0.8 * step_s)
    usage.append(Usage(agent="critic", input_tokens=1800, output_tokens=220,
                       latency_ms=round(800 * step_s)))
    critic = CriticReport(
        check=check,
        fairness_score=worst(best) / 10,
        verdict="pass",
        feedback=[f"[fake] Option {best + 1} has the best worst-off score."],
    )
    await send("critic", critic.model_dump(mode="json"))

    result = NegotiationResult(
        itinerary=options[best], check=check, rounds=1,
        deadlock=stop_reason != "agreed", verdicts=verdicts, usage=usage,
        wall_ms=round((time.perf_counter() - start) * 1000),
    )
    await send("final", result.model_dump(mode="json")
               | {"fake": True, "stop_reason": stop_reason})
    return result
