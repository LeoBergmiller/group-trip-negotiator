"""Runtime settings from environment variables (.env is loaded on import)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from agents import set_tracing_disabled
from dotenv import load_dotenv

# Must run before Settings is defined: its defaults read os.environ at import time.
load_dotenv()

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("MODEL_NAME", "vertex_ai/gemini-3.5-flash-lite")
    mediator_model: str = os.getenv("MEDIATOR_MODEL", "vertex_ai/gemini-3.5-flash")
    traveler_model: str = os.getenv("TRAVELER_MODEL", "vertex_ai/gemini-3.5-flash-lite")
    vertex_location: str = os.getenv("VERTEX_LOCATION", "global")
    model_timeout_s: int = int(os.getenv("MODEL_TIMEOUT_S", "90"))
    model_num_retries: int = int(os.getenv("MODEL_NUM_RETRIES", "2"))
    demo_event_count: int = int(os.getenv("DEMO_EVENT_COUNT", "5"))
    demo_interval_s: float = float(os.getenv("DEMO_INTERVAL_S", "1.0"))
    # Dev only: replace negotiate() with a scripted fake. Never on by default.
    fake_negotiate: bool = os.getenv("FAKE_NEGOTIATE", "0") == "1"
    fake_step_s: float = float(os.getenv("FAKE_STEP_S", "1.0"))
    sse_keepalive_s: float = float(os.getenv("SSE_KEEPALIVE_S", "15"))
    negotiate_timeout_s: float = float(os.getenv("NEGOTIATE_TIMEOUT_S", "270"))
    # Agents SDK trace export to OpenAI. Off by default (Langfuse will replace it).
    tracing_enabled: bool = _env_bool("TRACING_ENABLED")


settings = Settings()


def configure_tracing(s: Settings = settings) -> None:
    """Call once at startup. Disables the SDK's OpenAI trace export unless enabled."""
    set_tracing_disabled(not s.tracing_enabled)
    logger.info("agents SDK tracing %s", "enabled" if s.tracing_enabled else "disabled")
