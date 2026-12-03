"""Vertex Gemini model + settings for the negotiation agents, from core.settings."""

from __future__ import annotations

from agents import ModelSettings
from agents.extensions.models.litellm_model import LitellmModel

from core.settings import settings

TRAVELER_MODEL = settings.traveler_model
MEDIATOR_MODEL = settings.mediator_model


def vertex_model(model_name: str) -> LitellmModel:
    return LitellmModel(model=model_name, api_key="unused")


def vertex_model_settings() -> ModelSettings:
    return ModelSettings(
        extra_args={
            "vertex_location": settings.vertex_location,
            "timeout": settings.model_timeout_s,
            "num_retries": settings.model_num_retries,
        }
    )


def model_timeout_s() -> int:
    return settings.model_timeout_s
