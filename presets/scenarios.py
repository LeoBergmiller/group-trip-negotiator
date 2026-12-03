"""Load the preset scenarios shown as one-click demos in the UI."""

from __future__ import annotations

from pathlib import Path

from pydantic import TypeAdapter

from core.schemas import Scenario

SCENARIOS_FILE = Path(__file__).parent / "scenarios.json"

_ADAPTER = TypeAdapter(list[Scenario])


def load_scenarios(path: str | None = None) -> list[Scenario]:
    """Load and validate the preset scenarios. Invalid data raises ValidationError."""
    resolved = Path(path) if path else SCENARIOS_FILE
    scenarios = _ADAPTER.validate_json(resolved.read_text(encoding="utf-8"))
    ids = [s.id for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate scenario ids")
    return scenarios
