"""Compare mediator configurations on one preset with real agents.

Run by hand (not part of pytest):
    uv run python scripts/compare_mediator.py [--scenario conflict] [--runs 3]
        [--configs a b] [--out results.json]

  a: fixed reasoning effort "medium", no check_options tool (old behaviour)
  b: dynamic effort (negotiator.reasoning.choose_effort) + check_options tool
  c: dynamic effort, no tool (extra: separates effort from the tool)
Runs are sequential so they don't compete for quota or skew latency.
"""

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # script lives in scripts/; packages live at the root

from catalog.catalog import load_catalog
from core.schemas import NegotiationEvent, TravelerVerdict
from core.settings import configure_tracing
from negotiator.negotiation import negotiate
from presets.scenarios import load_scenarios

CONFIGS: dict[str, dict[str, Any]] = {
    "a": {"label": "a: medium, no tool", "mediator_effort": "medium", "mediator_tool": False},
    "b": {"label": "b: dynamic + tool", "mediator_effort": "dynamic", "mediator_tool": True},
    # Extra, to separate the effect of effort from the effect of the tool.
    "c": {"label": "c: dynamic, no tool", "mediator_effort": "dynamic", "mediator_tool": False},
}


def _final_min(verdicts: list[TravelerVerdict]) -> int | None:
    if not verdicts:
        return None
    mins: dict[int, int] = {}
    for v in verdicts:
        for s in v.scores:
            mins[s.option_index] = min(mins.get(s.option_index, 10), s.score)
    return max(mins.values())


async def _run_once(scenario, catalog, config: dict[str, Any]) -> dict[str, Any]:
    events: list[NegotiationEvent] = []

    async def emit(e: NegotiationEvent) -> None:
        events.append(e)

    t0 = time.perf_counter()
    result = await negotiate(
        scenario.group,
        catalog,
        emit,
        mediator_effort=config["mediator_effort"],
        mediator_tool=config["mediator_tool"],
    )
    wall = time.perf_counter() - t0
    proposals = [e for e in events if e.type == "proposal"]
    mediator = [u for u in result.usage if u.agent.startswith("mediator")]
    return {
        "wall_s": round(wall, 1),
        "rounds": result.rounds,
        "deadlock": result.deadlock,
        "final_min": _final_min(result.verdicts),
        "pick": (
            f"{result.itinerary.destination_id}/{result.itinerary.lodging_id}"
            if result.itinerary
            else None
        ),
        "efforts": [p.payload["effort"] for p in proposals],
        "options_per_round": [
            len(p.payload["options"]) + len(p.payload["rejected"]) for p in proposals
        ],
        "rejected_per_round": [len(p.payload["rejected"]) for p in proposals],
        "mediator_calls": [
            {
                "agent": u.agent,
                "in": u.input_tokens,
                "out": u.output_tokens,
                "latency_s": round(u.latency_ms / 1000, 1),
            }
            for u in mediator
        ],
        "errors": [e.payload.get("message") for e in events if e.type == "error"],
        "total_in": sum(u.input_tokens for u in result.usage),
        "total_out": sum(u.output_tokens for u in result.usage),
        "calls": len(result.usage),
    }


def _fmt(xs: list[float], digits: int = 1) -> str:
    if not xs:
        return "-"
    return f"{statistics.mean(xs):.{digits}f}"


def _table(results: dict[str, list[dict[str, Any]]]) -> str:
    head = (
        "| config | runs | wall mean (s) | wall max (s) | mediator out tok/call mean "
        "| mediator out tok/call max | mediator latency/call mean (s) "
        "| rejected/round mean | rounds mean | deadlock rate | final min mean "
        "| final min per run |"
    )
    lines = [head, "|" + "---|" * 12]
    for key, runs in results.items():
        calls = [c for r in runs for c in r["mediator_calls"]]
        rej = [x for r in runs for x in r["rejected_per_round"]]
        mins = [r["final_min"] for r in runs]
        lines.append(
            f"| {CONFIGS[key]['label']} | {len(runs)} "
            f"| {_fmt([r['wall_s'] for r in runs])} | {max(r['wall_s'] for r in runs):.1f} "
            f"| {_fmt([c['out'] for c in calls], 0)} "
            f"| {max((c['out'] for c in calls), default=0)} "
            f"| {_fmt([c['latency_s'] for c in calls])} "
            f"| {_fmt(rej, 2)} | {_fmt([r['rounds'] for r in runs], 2)} "
            f"| {sum(r['deadlock'] for r in runs)}/{len(runs)} "
            f"| {_fmt([m for m in mins if m is not None], 2)} | {mins} |"
        )
    return "\n".join(lines)


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="conflict")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--configs", nargs="+", default=["a", "b"], choices=sorted(CONFIGS))
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    configure_tracing()
    scenario = {s.id: s for s in load_scenarios()}[args.scenario]
    catalog = load_catalog()
    results: dict[str, list[dict[str, Any]]] = {k: [] for k in args.configs}
    for key in args.configs:
        for i in range(args.runs):
            run = await _run_once(scenario, catalog, CONFIGS[key])
            results[key].append(run)
            print(f"[{CONFIGS[key]['label']} run {i + 1}] {json.dumps(run)}", flush=True)

    print(f"\nScenario: {args.scenario}, {args.runs} runs per config\n")
    print(_table(results))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    asyncio.run(main())
