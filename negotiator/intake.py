"""Intake: turn one traveler's free-text description into a structured profile."""

from __future__ import annotations

from core.schemas import IntakeResult


async def parse_traveler(name: str, text: str) -> IntakeResult:
    """Parse one traveler's private chat text into a ParsedTraveler or questions.

    Called by the UI (once per traveler, before negotiation) and by the intake
    evals. One model call with output_type=IntakeResult, target under 15 s. Sees
    only this traveler's own text: must never receive another traveler's input,
    and must never guess a budget or dates that were not stated (ask instead).
    """
    raise NotImplementedError
