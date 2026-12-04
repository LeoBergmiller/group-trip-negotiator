"""Intake eval: run parse_traveler on the hand-written gold set and score each field.

Real model calls (one per item). Run by hand, not in pytest:
    uv run python evals/intake_eval.py [--today 2026-12-03]

Scoring is deterministic: budget and dates exact, tag and destination lists as sets,
lodging tier exact. Fields a gold item leaves out are expected empty / null. An item
that expects questions passes "outcome" only if parse_traveler asked instead of
parsing; an item that expects a profile scores every field wrong if it asked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.schemas import IntakeResult
from core.settings import configure_tracing
from negotiator.intake import parse_traveler
from observability.tracing import flush

GOLD = Path(__file__).parent / "data" / "intake_gold.jsonl"
# The gold dates were written assuming this "today" (relative phrases resolve from it).
GOLD_TODAY = date(2026, 12, 3)

FIELDS = (
    "budget_max_usd", "available_start", "available_end", "must_do_tags",
    "dealbreaker_tags", "dealbreaker_destination_ids", "min_lodging_tier",
)
SET_FIELDS = {"must_do_tags", "dealbreaker_tags", "dealbreaker_destination_ids"}


def load_gold(path: Path = GOLD) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def expected_fields(expect: dict[str, Any]) -> dict[str, Any]:
    return {f: expect.get(f, [] if f in SET_FIELDS else None) for f in FIELDS}


def score_item(item: dict[str, Any], result: IntakeResult) -> dict[str, bool]:
    """{"outcome": ok, field: ok, ...}; fields only for items that expect a profile."""
    expect = item["expect"]
    if expect.get("questions"):
        return {"outcome": result.parsed is None}
    scores = {"outcome": result.parsed is not None}
    got = result.parsed.model_dump(mode="json") if result.parsed else {}
    # soft_preferences is shared with the group: it must not repeat the budget figure.
    soft = (result.parsed.soft_preferences if result.parsed else "").replace(",", "")
    scores["soft_preferences_private"] = (
        result.parsed is not None and str(expect["budget_max_usd"]) not in soft
        and "$" not in soft
    )
    for f, want in expected_fields(expect).items():
        have = got.get(f)
        if f in SET_FIELDS:
            scores[f] = have is not None and set(have) == set(want)
        else:
            scores[f] = have == want
    return scores


async def run(today: date) -> int:
    configure_tracing()
    items = load_gold()
    rows, latencies = [], []
    for item in items:
        start = time.perf_counter()
        result = await parse_traveler(item["name"], item["text"], today=today)
        latencies.append(time.perf_counter() - start)
        scores = score_item(item, result)
        rows.append(scores)
        bad = [k for k, ok in scores.items() if not ok]
        status = "ok  " if not bad else "MISS"
        print(f"{status} {item['id']:<18} {latencies[-1]:4.1f}s  "
              + (f"wrong: {', '.join(bad)}" if bad else ""))
        if bad:
            print("       got:", result.model_dump_json(exclude_none=True))
    print()
    print(f"{'field':<30}{'correct':>8}{'of':>5}{'accuracy':>10}")
    for f in ("outcome", *FIELDS, "soft_preferences_private"):
        vals = [r[f] for r in rows if f in r]
        print(f"{f:<30}{sum(vals):>8}{len(vals):>5}{sum(vals) / len(vals):>10.0%}")
    perfect = sum(all(r.values()) for r in rows)
    print(f"\nitems fully correct: {perfect}/{len(rows)}")
    print(f"latency: mean {sum(latencies) / len(latencies):.1f}s, max {max(latencies):.1f}s")
    flush()
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--today", type=date.fromisoformat, default=GOLD_TODAY)
    raise SystemExit(asyncio.run(run(p.parse_args().today)))


if __name__ == "__main__":
    main()
