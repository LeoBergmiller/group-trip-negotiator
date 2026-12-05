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
    # Dev only, with FAKE_NEGOTIATE=1: the stop_reason the fake run ends with.
    fake_stop_reason: str = os.getenv("FAKE_STOP_REASON", "agreed")
    sse_keepalive_s: float = float(os.getenv("SSE_KEEPALIVE_S", "15"))
    negotiate_timeout_s: float = float(os.getenv("NEGOTIATE_TIMEOUT_S", "270"))
    # Agents SDK trace export to OpenAI. Off by default; Langfuse replaces it when set.
    tracing_enabled: bool = _env_bool("TRACING_ENABLED")
    langfuse_configured: bool = bool(
        os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")
    )
    # Cloud Run sets K_REVISION; used as the Langfuse release.
    release: str | None = os.getenv("K_REVISION") or None


settings = Settings()


def litellm_route(model_name: str) -> tuple[str, str | None]:
    """Split "vertex_ai/gemini-3.5-flash" into ("gemini-3.5-flash", "vertex_ai").

    Pass the bare name as the model and the provider as custom_llm_provider, so
    traces carry the plain model name and Langfuse can price the call.
    """
    provider, sep, model = model_name.partition("/")
    return (model, provider) if sep else (model_name, None)


def configure_tracing(s: Settings = settings) -> None:
    """Call once at startup.

    With LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY set, Agents SDK runs go to
    Langfuse (and not to OpenAI). Otherwise tracing stays disabled unless
    TRACING_ENABLED=1.
    """
    if s.langfuse_configured:
        from observability.tracing import init_langfuse

        set_tracing_disabled(False)
        init_langfuse(release=s.release)
        return
    logger.warning("LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY not set: Langfuse tracing is off")
    set_tracing_disabled(not s.tracing_enabled)
    logger.info("agents SDK tracing %s", "enabled" if s.tracing_enabled else "disabled")
