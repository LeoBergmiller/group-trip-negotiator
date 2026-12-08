"""Build evals/data/groups_v1.jsonl: synthetic groups with oracle ground truth.

Run: uv run python evals/build_dataset.py   (no model calls)
"""

from __future__ import annotations

import json
import logging
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as a script from evals/; packages live at the root

from catalog.catalog import load_catalog
from core.schemas import Catalog
from evals import EVAL_CATALOG
from evals.baselines import random_feasible
from evals.oracle import best_maxmin
from evals.satisfaction import group_scores
from evals.synth import generate_group

logger = logging.getLogger("build_dataset")

OUT = ROOT / "evals" / "data" / "groups_v1.jsonl"
N_GROUPS = 30
SEED_BASE = 1000  # group k uses seed SEED_BASE + k
SIZES = (2, 3, 4, 5)  # group k has SIZES[k % 4] travelers
RANDOM_DRAWS = 20


def build_row(seed: int, size: int, catalog: Catalog) -> tuple[dict, dict]:
    """One dataset line and its summary stats."""
    sg = generate_group(seed, size, catalog)
    t0 = time.perf_counter()
    oracle_it, oracle_min = best_maxmin(sg.group, catalog, sg.utilities)
    oracle_s = time.perf_counter() - t0
    planted = group_scores(sg.planted, sg.group, sg.utilities, catalog)

    rng = random.Random(seed)
    draws = []
    for _ in range(RANDOM_DRAWS):
        it = random_feasible(sg.group, catalog, rng)
        draws.append(
            group_scores(it, sg.group, sg.utilities, catalog)["min"] if it else 0.0
        )

    row = {
        "seed": seed,
        "group": sg.group.model_dump(mode="json"),
        "utilities": [u.model_dump(mode="json") for u in sg.utilities],
        "planted": sg.planted.model_dump(mode="json"),
        "descriptions": sg.descriptions,
        "oracle_itinerary": oracle_it.model_dump(mode="json"),
        "oracle_min": oracle_min,
        # Mean and max of the min over RANDOM_DRAWS random_feasible draws.
        "random_mean_min": statistics.mean(draws),
        "random_max_min": max(draws),
    }
    stats = {
        "seed": seed,
        "size": size,
        "oracle_min": oracle_min,
        "planted_min": planted["min"],
        "planted_ok": planted["hard_ok"],
        "random_mean_min": statistics.mean(draws),
        "random_max_min": max(draws),
        "oracle_s": oracle_s,
    }
    return row, stats


def main() -> None:
    catalog = load_catalog(str(EVAL_CATALOG))
    rows, stats = [], []
    for k in range(N_GROUPS):
        row, st = build_row(SEED_BASE + k, SIZES[k % len(SIZES)], catalog)
        rows.append(row)
        stats.append(st)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    header = (
        f"{'seed':>5} {'size':>4} {'oracle_min':>10} {'planted_min':>11} "
        f"{'random_mean':>11} {'random_max':>10} {'oracle_s':>8}"
    )
    lines = [header]
    for s in stats:
        flag = "" if s["planted_ok"] else "  PLANTED FAILED CHECK"
        lines.append(
            f"{s['seed']:>5} {s['size']:>4} {s['oracle_min']:>10.4f} "
            f"{s['planted_min']:>11.4f} {s['random_mean_min']:>11.4f} "
            f"{s['random_max_min']:>10.4f} {s['oracle_s']:>8.3f}{flag}"
        )
    lines.append("")
    lines.append(
        f"{'size':>4} {'groups':>6} {'oracle_s_median':>15} {'oracle_s_max':>12}"
    )
    for size in SIZES:
        ts = [s["oracle_s"] for s in stats if s["size"] == size]
        lines.append(
            f"{size:>4} {len(ts):>6} {statistics.median(ts):>15.3f} {max(ts):>12.3f}"
        )
    logger.info("\n".join(lines))
    logger.info("wrote %d groups to %s", len(rows), OUT.relative_to(ROOT))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
