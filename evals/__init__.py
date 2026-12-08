"""Offline evals. They run on a frozen copy of the catalog, not the live one."""

from pathlib import Path

# The 5-destination catalog that groups_v1.jsonl and evals/results/ were built on.
# The app's catalog can grow without changing the eval groups or recorded scores.
EVAL_CATALOG = Path(__file__).parent / "data" / "catalog_v1.json"
