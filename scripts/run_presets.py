"""Run every preset in presets/scenarios.json through the endpoint's own path.

Run by hand with real agents (not part of pytest):
    uv run python scripts/run_presets.py [--events-dir DIR] [--only ID ...]

Uses app._run, the coroutine behind /api/negotiate: feasible_set first (no model
calls if it is empty), then negotiate(), on the default catalog.
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # script lives in scripts/; packages live at the root

import app  # sets up logging + tracing exactly as the server does
from core.schemas import NegotiationEvent, NegotiationResult, TravelerVerdict

logger = logging.getLogger("run_presets")


def _final_min_score(verdicts: list[TravelerVerdict]) -> int | None:
    """Min score of the pick: negotiate() picks the option with the highest min."""
    if not verdicts:
        return None
    n = max(s.option_index for v in verdicts for s in v.scores) + 1
    mins = [10] * n
    for v in verdicts:
        for s in v.scores:
            mins[s.option_index] = min(mins[s.option_index], s.score)
    return max(mins)


def _summary(e: NegotiationEvent) -> str:
    p = e.payload
    match e.type:
        case "proposal":
            opts = [
                f"{o['destination_id']}/{o['lodging_id']}/{o['start_date']}"
                f"+{o['nights']}n days={[d['activity_ids'] for d in o['days']]}"
                for o in p["options"]
            ]
            rej = [
                f"{r['itinerary']['destination_id']}/{r['itinerary']['lodging_id']}: "
                f"{r['violations']}"
                for r in p["rejected"]
            ]
            return f"options={opts} rejected={rej}"
        case "verdict":
            scores = {s["option_index"]: s["score"] for s in p["scores"]}
            objections = {s["option_index"]: s["objections"] for s in p["scores"]}
            return (
                f"{p['traveler_id']} scores={scores} objections={json.dumps(objections)}"
                f" concessions={json.dumps(p['concessions'])}"
                f" follow_up_answer={json.dumps(p.get('follow_up_answer'))}"
            )
        case "final":
            it = p.get("itinerary")
            pick = f"{it['destination_id']}/{it['lodging_id']}" if it else None
            extra = {k: p[k] for k in ("binding_constraint",) if k in p}
            return (
                f"rounds={p['rounds']} deadlock={p['deadlock']} pick={pick} "
                f"check_ok={(p.get('check') or {}).get('ok')} calls={len(p['usage'])} "
                f"wall_ms={p['wall_ms']} {json.dumps(extra) if extra else ''}"
            ).rstrip()
        case _:
            return json.dumps(p)


async def _run_one(scenario_id: str, events_dir: Path | None) -> dict[str, Any]:
    scenario = app._scenarios()[scenario_id]
    queue: asyncio.Queue = asyncio.Queue()
    t0 = time.perf_counter()
    task = asyncio.create_task(app._run(scenario_id, scenario.group, queue))
    events: list[NegotiationEvent] = []
    while (item := await queue.get()) is not app._DONE:
        events.append(item)
        logger.info(
            "[%s %6.1fs] r%d %s: %s",
            scenario_id,
            time.perf_counter() - t0,
            item.round,
            item.type,
            _summary(item),
        )
    await task
    wall_s = time.perf_counter() - t0

    if events_dir:
        events_dir.mkdir(parents=True, exist_ok=True)
        out = events_dir / f"{scenario_id}.jsonl"
        out.write_text("".join(e.model_dump_json() + "\n" for e in events))

    finals = [e for e in events if e.type == "final"]
    row: dict[str, Any] = {"id": scenario_id, "wall_s": wall_s, "error": None}
    errors = [e.payload.get("message") for e in events if e.type == "error"]
    if errors:
        row["error"] = "; ".join(str(m) for m in errors)
    if not finals:
        return row | {"rounds": None, "deadlock": None, "min": None, "usage": []}
    payload = {
        k: v
        for k, v in finals[-1].payload.items()
        if k in NegotiationResult.model_fields
    }
    res = NegotiationResult.model_validate(payload)
    return row | {
        "rounds": res.rounds,
        "deadlock": res.deadlock,
        "min": _final_min_score(res.verdicts),
        "usage": res.usage,
    }


def _table(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'preset':10s} {'rounds':>6s} {'deadlock':>8s} {'min':>4s} {'calls':>5s} "
        f"{'in':>7s} {'out':>6s} {'wall_s':>7s}  per-agent (calls in/out)"
    )
    lines = [header]
    for r in rows:
        per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for u in r["usage"]:
            per[u.agent][0] += 1
            per[u.agent][1] += u.input_tokens
            per[u.agent][2] += u.output_tokens
        agents = ", ".join(f"{a} {n}x {i}/{o}" for a, (n, i, o) in sorted(per.items()))
        lines.append(
            f"{r['id']:10s} {r['rounds']!s:>6s} {r['deadlock']!s:>8s} "
            f"{r['min']!s:>4s} {len(r['usage']):>5d} "
            f"{sum(u.input_tokens for u in r['usage']):>7d} "
            f"{sum(u.output_tokens for u in r['usage']):>6d} "
            f"{r['wall_s']:>7.1f}  {agents or '-'}"
        )
        if r["error"]:
            lines.append(f"{'':10s} error: {r['error']}")
    return "\n".join(lines)


async def main(only: list[str], events_dir: Path | None) -> int:
    if app.settings.fake_negotiate:
        logger.error("FAKE_NEGOTIATE=1 is set; unset it to run the real agents")
        return 2
    ids = only or list(app._scenarios())
    rows = [await _run_one(sid, events_dir) for sid in ids]
    logger.info("\n%s", _table(rows))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=[], help="scenario ids to run")
    parser.add_argument("--events-dir", type=Path, help="write <id>.jsonl event logs")
    args = parser.parse_args()
    # app.py already called logging.basicConfig; quiet the per-request noise.
    for name in ("LiteLLM", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for h in logging.getLogger().handlers:
        h.setFormatter(logging.Formatter("%(message)s"))
    sys.exit(asyncio.run(main(args.only, args.events_dir)))
