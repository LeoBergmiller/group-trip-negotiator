"""Vertex Gemini model + settings for the negotiation agents, from core.settings.

Settings are looked up when an agent is built, not at import, so tests can patch
core.settings.settings.
"""

from __future__ import annotations

from agents import ModelSettings
from agents.extensions.models.litellm_model import LitellmModel
from openai.types.shared import Reasoning

from core import settings as settings_module


def _settings():
    return settings_module.settings


def traveler_model_name() -> str:
    return _settings().traveler_model


def mediator_model_name() -> str:
    return _settings().mediator_model


def vertex_model(model_name: str) -> LitellmModel:
    return LitellmModel(model=model_name, api_key="unused")


def vertex_model_settings(reasoning_effort: str | None = None) -> ModelSettings:
    """reasoning_effort low/medium/high: LiteLLM maps it to Gemini 3 thinkingLevel."""
    s = _settings()
    return ModelSettings(
        reasoning=Reasoning(effort=reasoning_effort) if reasoning_effort else None,
        extra_args={
            "vertex_location": s.vertex_location,
            "timeout": s.model_timeout_s,
            "num_retries": s.model_num_retries,
        },
    )


def model_timeout_s() -> int:
    return _settings().model_timeout_s
