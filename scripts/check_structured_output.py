"""Live check: do TravelerVerdict and Proposal parse from real Gemini output?

Run once by hand (not part of pytest): uv run python scripts/check_structured_output.py
"""

import asyncio
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # script lives in scripts/; packages live at the root

from agents import Agent, ModelSettings, Runner, set_tracing_disabled
from agents.extensions.models.litellm_model import LitellmModel
from pydantic import BaseModel

from catalog.catalog import STUB_CATALOG, load_catalog
from core.schemas import Proposal, TravelerVerdict
from core.settings import settings  # same Vertex settings as the app

logger = logging.getLogger("check_structured_output")

VERDICT_PROMPT = """You are the travel agent for traveler id "ana".
Ana loves food and museums, dislikes nightlife, and prefers mid-tier lodging.
Score each option from 0 to 10 for Ana, list objections, and any concessions
Ana would accept. follow_up_answer should be null.

Option 0: 3 nights in Montreal, 2027-03-04, mid-tier apartment, food tour, Museum
of Fine Arts, Old Montreal history walk.
Option 1: 3 nights in Miami, 2027-03-04, budget hostel, beach day, club night.
"""

PROPOSAL_PROMPT = """You are the mediator for a group trip (round 1).
Propose exactly 2 itinerary options. Use ONLY ids from the catalog below.
Dates: any start between 2027-03-01 and 2027-03-06; 2 to 3 nights.
day_index starts at 0. At most 2 activities per day, and a full_day activity must
be the only activity that day. Every activity must belong to the chosen destination.

Catalog:
{catalog}
"""


def _agent(name: str, output_type: type[BaseModel]) -> Agent:
    return Agent(
        name=name,
        instructions="Answer only with the requested structured output.",
        model=LitellmModel(model=settings.model, api_key="unused"),
        model_settings=ModelSettings(
            extra_args={
                "vertex_location": settings.vertex_location,
                "timeout": settings.model_timeout_s,
                "num_retries": settings.model_num_retries,
            }
        ),
        output_type=output_type,
    )


async def _run(name: str, output_type: type[BaseModel], prompt: str) -> BaseModel:
    start = time.perf_counter()
    result = await Runner.run(_agent(name, output_type), prompt)
    ms = round((time.perf_counter() - start) * 1000)
    out = result.final_output_as(output_type, raise_if_incorrect_type=True)
    usage = result.context_wrapper.usage
    logger.info(
        "%s parsed as %s: latency=%dms in=%d out=%d\n%s",
        name,
        output_type.__name__,
        ms,
        usage.input_tokens,
        usage.output_tokens,
        out.model_dump_json(indent=2),
    )
    return out


async def main() -> None:
    set_tracing_disabled(True)  # no OpenAI trace export from a one-off script
    load_catalog(str(STUB_CATALOG))  # validate the stub before pasting it
    stub_text = STUB_CATALOG.read_text(encoding="utf-8")
    await _run("VerdictCheck", TravelerVerdict, VERDICT_PROMPT)
    await _run("ProposalCheck", Proposal, PROPOSAL_PROMPT.format(catalog=stub_text))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(main())
