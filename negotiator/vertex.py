"""Vertex Gemini model + settings for the negotiation agents, reusing app.py's Settings."""

from __future__ import annotations

from agents import ModelSettings
from agents.extensions.models.litellm_model import LitellmModel

TRAVELER_MODEL = "vertex_ai/gemini-3.5-flash-lite"
MEDIATOR_MODEL = "vertex_ai/gemini-3.5-flash"


def vertex_model(model_name: str) -> LitellmModel:
    return LitellmModel(model=model_name, api_key="unused")


def vertex_model_settings() -> ModelSettings:
    # Imported lazily: app.py will import negotiate(), so a top-level import here
    # would be circular.
    from app import settings

    return ModelSettings(
        extra_args={
            "vertex_location": settings.vertex_location,
            "timeout": settings.model_timeout_s,
            "num_retries": settings.model_num_retries,
        }
    )


def model_timeout_s() -> int:
    from app import settings

    return settings.model_timeout_s
