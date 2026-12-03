"""Run one live negotiation on the stub catalog with 3 conflicting travelers.

Run by hand (not part of pytest): uv run python scripts/run_negotiation.py
Needs Athena's constraints/checker.py and Vertex credentials (VERTEXAI_PROJECT in .env).
"""

import asyncio
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # script lives in scripts/; packages live at the root

from agents import set_tracing_disabled
from dotenv import load_dotenv

from catalog.catalog import STUB_CATALOG, load_catalog
from core.schemas import GroupRequest, LodgingTier, NegotiationEvent, Tag, TravelerProfile
from negotiator.negotiation import negotiate
from negotiator.render import itinerary_lines

GROUP = GroupRequest(
    travelers=[
        TravelerProfile(
            id="ana",
            name="Ana",
            budget_max_usd=1600,
            available_start=date(2027, 3, 1),
            available_end=date(2027, 3, 10),
            must_do_tags=[Tag.BEACH],
            min_lodging_tier=LodgingTier.MID,
            soft_preferences="Wants sun, a beach day and somewhere nice to stay.",
            persona="assertive",
        ),
        TravelerProfile(
            id="ben",
            name="Ben",
            budget_max_usd=1400,
            available_start=date(2027, 3, 3),
            available_end=date(2027, 3, 12),
            must_do_tags=[Tag.MUSEUMS, Tag.HISTORY],
            dealbreaker_tags=[Tag.NIGHTLIFE],
            soft_preferences="Loves museums and old towns; finds beaches boring.",
        ),
        TravelerProfile(
            id="cat",
            name="Cat",
            budget_max_usd=750,
            available_start=date(2027, 3, 2),
            available_end=date(2027, 3, 9),
            must_do_tags=[Tag.FOOD],
            soft_preferences="On a tight budget; happy anywhere with good cheap food.",
        ),
    ],
    nights_min=3,
    nights_max=4,
)


def _summary(e: NegotiationEvent) -> str:
    p = e.payload
    match e.type:
        case "proposal":
            opts = [
                f"{o['destination_id']}/{o['lodging_id']}/{o['start_date']}+{o['nights']}n"
                for o in p["options"]
            ]
            rej = [
                f"{r['itinerary']['destination_id']}: {r['violations']}" for r in p["rejected"]
            ]
            return f"options={opts} rejected={rej}"
        case "verdict":
            scores = {s["option_index"]: s["score"] for s in p["scores"]}
            return f"{p['traveler_id']} scores={scores} objections=" + json.dumps(
                [s["objections"] for s in p["scores"]]
            ) + f" concessions={json.dumps(p['concessions'])}"
        case "final":
            return f"rounds={p['rounds']} deadlock={p['deadlock']} wall_ms={p['wall_ms']}"
        case _:
            return json.dumps(p)


async def main() -> None:
    load_dotenv()
    set_tracing_disabled(True)  # no OpenAI trace export from a one-off script
    catalog = load_catalog(str(STUB_CATALOG))
    t0 = time.perf_counter()

    async def emit(e: NegotiationEvent) -> None:
        print(f"[{time.perf_counter() - t0:6.1f}s] r{e.round} {e.type}: {_summary(e)}")

    result = await negotiate(GROUP, catalog, emit)
    wall = time.perf_counter() - t0

    print("\n=== Final itinerary")
    if result.itinerary:
        print("\n".join(itinerary_lines(result.itinerary, catalog)))
        print(f"  Rationale: {result.itinerary.rationale}")
        if result.check:
            print(f"  Check ok={result.check.ok}")
            for tid, c in result.check.cost_per_traveler.items():
                print(f"  {tid}: ${c.total} per person")
        # The pick is the option with the highest min score in its round's verdicts.
        n = len(result.verdicts[0].scores)
        by_option = [
            {v.traveler_id: s.score for v in result.verdicts for s in v.scores if s.option_index == i}
            for i in range(n)
        ]
        pick = max(by_option, key=lambda d: min(d.values()))
        print(f"  Scores of the pick: {pick}  (min score {min(pick.values())})")
    else:
        print("  none")
    print(f"rounds={result.rounds} deadlock={result.deadlock} wall={wall:.1f}s")

    per_agent: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for u in result.usage:
        a = per_agent[u.agent]
        a[0] += 1
        a[1] += u.input_tokens
        a[2] += u.output_tokens
        a[3] += u.latency_ms
    print("\n=== Tokens per agent (calls, input, output, total latency ms)")
    for name, (n, i, o, ms) in sorted(per_agent.items()):
        print(f"  {name:16s} calls={n} in={i} out={o} latency_ms={ms}")
    print(
        f"  TOTAL in={sum(u.input_tokens for u in result.usage)} "
        f"out={sum(u.output_tokens for u in result.usage)}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("negotiator").setLevel(logging.INFO)
    asyncio.run(main())
