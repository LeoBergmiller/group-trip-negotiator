"""FastAPI entrypoint: static page, health check, SSE demo, and a Vertex Gemini ping."""

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from agents import Agent, ModelSettings, Runner
from agents.extensions.models.litellm_model import LitellmModel
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


@dataclass(frozen=True)
class Settings:
    model: str = os.getenv("MODEL_NAME", "vertex_ai/gemini-3.5-flash-lite")
    vertex_location: str = os.getenv("VERTEX_LOCATION", "global")
    model_timeout_s: int = int(os.getenv("MODEL_TIMEOUT_S", "90"))
    model_num_retries: int = int(os.getenv("MODEL_NUM_RETRIES", "2"))
    demo_event_count: int = int(os.getenv("DEMO_EVENT_COUNT", "5"))
    demo_interval_s: float = float(os.getenv("DEMO_INTERVAL_S", "1.0"))


settings = Settings()
app = FastAPI(title="Group Trip Negotiator")


class TripSuggestion(BaseModel):
    destination: str
    reason: str


class PingModelResponse(BaseModel):
    suggestion: TripSuggestion
    latency_ms: int
    input_tokens: int
    output_tokens: int


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, bool]:
    return {"ok": True}


def _sse(data: dict, event: str | None = None) -> str:
    prefix = f"event: {event}\n" if event else ""
    return f"{prefix}data: {json.dumps(data)}\n\n"


async def _demo_events() -> AsyncIterator[str]:
    for i in range(1, settings.demo_event_count + 1):
        await asyncio.sleep(settings.demo_interval_s)
        yield _sse({"n": i, "ts": time.time()})
    yield _sse({"done": True}, event="done")


@app.get("/api/demo-stream")
async def demo_stream() -> StreamingResponse:
    return StreamingResponse(
        _demo_events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _build_ping_agent() -> Agent:
    return Agent(
        name="TripPinger",
        instructions="You suggest short trips. Answer concisely.",
        model=LitellmModel(model=settings.model, api_key="unused"),
        model_settings=ModelSettings(
            extra_args={
                "vertex_location": settings.vertex_location,
                "timeout": settings.model_timeout_s,
                "num_retries": settings.model_num_retries,
            }
        ),
        output_type=TripSuggestion,
    )


@app.get("/api/ping-model")
async def ping_model() -> PingModelResponse:
    agent = _build_ping_agent()
    start = time.perf_counter()
    result = await Runner.run(agent, "Suggest one weekend trip from NYC.")
    latency_ms = round((time.perf_counter() - start) * 1000)
    usage = result.context_wrapper.usage
    logger.info(
        "ping-model latency=%dms in=%d out=%d",
        latency_ms,
        usage.input_tokens,
        usage.output_tokens,
    )
    return PingModelResponse(
        suggestion=result.final_output_as(TripSuggestion, raise_if_incorrect_type=True),
        latency_ms=latency_ms,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
