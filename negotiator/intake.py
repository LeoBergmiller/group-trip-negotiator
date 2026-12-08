"""Intake: turn one traveler's free-text description into a structured profile."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import date
from functools import cache

from agents import Agent, Runner, RunResult
from agents.exceptions import MaxTurnsExceeded, ModelBehaviorError
from pydantic import ValidationError

from catalog.catalog import load_catalog
from core.schemas import Catalog, IntakeResult, Tag
from negotiator.vertex import traveler_model_name, vertex_model, vertex_model_settings

logger = logging.getLogger(__name__)

# Measured Dec 2026: calls took 6.6-10.8 s on one day and about 1 s on another,
# and the grader's "Theo" text timed out at 15 s in 5 of 6 tries. 30 s is the
# limit for the whole parse, hedge included.
INTAKE_TIMEOUT_S = 30.0
# Some calls hang for 12-30 s. If the first call has not answered after this
# long, an identical second call starts and the first good answer wins.
# None turns hedging off.
INTAKE_HEDGE_AFTER_S: float | None = 5.0
MAX_TEXT_CHARS = 2000

RETRY_QUESTION = (
    "Sorry, I couldn't read that description. Could you restate your budget, the "
    "dates you're free, and what you'd like to do?"
)
NO_BUDGET_QUESTION = "What is the most you can spend on this trip, in US dollars?"

# A figure in the text: "800", "1,500", "$1.2k", "2k".
_FIGURE = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s?k\b)?", re.IGNORECASE)
# Words that can carry a budget without digits ("eight hundred", "two grand").
_NUMBER_WORDS = re.compile(
    r"\b(hundred|thousand|grand|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
    re.IGNORECASE,
)
_MONEY_WORDS = re.compile(
    r"\$|\b(dollars?|bucks|usd|grand|budget|spend|afford|max|maximum|cap|limit|tops)\b",
    re.IGNORECASE,
)


@cache
def _catalog() -> Catalog:
    """The app's catalog, read once: intake runs on every Read descriptions click."""
    return load_catalog()


def intake_instructions(name: str, today: date) -> str:
    destinations = "\n".join(
        f"- {d.id}: {d.name}" for d in _catalog().destinations
    )
    tags = ", ".join(t.value for t in Tag)
    return f"""You read one traveler's own description of what they want from a group trip
and fill in their profile. The traveler is {name}. Today is {today.isoformat()} ({today:%A}).

Only three things are required: a budget, a start date and an end date. Everything
else is optional: leave it empty if not mentioned, and never ask about it.

Return exactly one of:
- parsed: the profile, when the budget and both dates can be worked out, or
- questions: one short question per missing or unclear REQUIRED item (budget or
  dates only), and parsed = null.

Rules:
- budget_max_usd: the most they will spend in total, in whole US dollars. "$800 max",
  "no more than 800 bucks", "around 1.2k tops" are all budgets. Never guess a budget
  that was not stated; ask instead. "No budget" or "whatever it costs" is not a
  budget: ask, and never return 0.
- available_start / available_end: the first and last day they are free (inclusive),
  as YYYY-MM-DD. Resolve relative dates from today; always pick the next future
  occurrence (e.g. "first week of March" is March 1-7 of the next March to come).
  A window ("between X and Y", "X to Y") gives both dates: available_start is X
  and available_end is Y. Never ask which days inside the window they want.
  "the week of X" gives both dates, X to X+6 days: do not ask. A month alone
  ("sometime in April") or a season is unclear: ask. If only one end of the range is known, ask.
- must_do_tags: things they clearly want ("I love X", "X is my thing", "X please"),
  using only these tags: {tags}. Use a tag when the wish falls under it
  (restaurants or street food -> food, concerts -> live_music, spa -> wellness).
  Do not add tags for things they did not mention: wanting nature is not hiking.
  must_do_notes: specific wishes that no tag captures, in a few words each.
- dealbreaker_tags: ONLY things they strongly refuse. A dealbreaker removes every
  option that has it, so when in doubt it is not a dealbreaker. Strong refusals say
  "never", "won't", "refuse", "absolutely no", "hard no", "dealbreaker", "can't stand",
  "hate", or that they can't do it at all (e.g. for health reasons). "I can't stand
  clubs" means nightlife. Mild or hedged dislikes ("not really into", "not my thing",
  "would rather not", "not a big fan") are NOT dealbreakers: mention them in
  soft_preferences instead. Only these tags.
- dealbreaker_destination_ids: places they refuse to go, using only these ids:
{destinations}
- min_lodging_tier: budget, mid or upscale, only if they say what standard of place
  they need (e.g. "no hostels" means mid). Otherwise null.
- soft_preferences: one or two sentences of their OTHER preferences (pace, vibe,
  food style) and any mild dislikes (e.g. "not really into museums"). It is shared
  with the group, so never mention their budget or any amount, their dates, or
  their dealbreakers: those go only in the fields above. Empty if nothing else was
  said.
- name: "{name}".
Never ask about tags, lodging, dealbreakers or preferences. Do not invent anything
that was not said."""


def make_intake_agent(name: str, today: date) -> Agent:
    return Agent(
        name="intake",
        instructions=intake_instructions(name, today),
        model=vertex_model(traveler_model_name()),
        model_settings=vertex_model_settings(),
        output_type=IntakeResult,
    )


def _budget_stated(text: str, budget: int) -> bool:
    """Guard against an invented budget. True if the parsed `budget` appears in the
    text as a figure ("800", "$1,500", "1.2k"), or the text spells an amount in words
    next to money words ("two thousand dollars"). Digits elsewhere, such as dates,
    don't count."""
    for m in _FIGURE.finditer(text):
        try:
            value = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if round(value * (1000 if m.group(2) else 1)) == budget:
            return True
    return bool(_NUMBER_WORDS.search(text) and _MONEY_WORDS.search(text))


def _clean(result: IntakeResult, name: str, text: str) -> IntakeResult:
    """Force the given name, keep only catalog destination ids, and refuse a budget
    the text doesn't state (see _budget_stated)."""
    if result.parsed is None:
        return result
    if not _budget_stated(text, result.parsed.budget_max_usd):
        return IntakeResult(questions=[NO_BUDGET_QUESTION])
    known = {d.id for d in _catalog().destinations}
    parsed = result.parsed.model_copy(update={
        "name": name,
        "dealbreaker_destination_ids": [
            d for d in result.parsed.dealbreaker_destination_ids if d in known
        ],
    })
    return IntakeResult(parsed=parsed)


async def _hedged_run(agent: Agent, text: str) -> tuple[RunResult, bool]:
    """Runner.run with a hedge: returns (result, came_from_hedge).

    Raises TimeoutError at INTAKE_TIMEOUT_S, or the last call's error if every
    call failed. A call that fails before the hedge point is not hedged."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + INTAKE_TIMEOUT_S
    hedge_at = None if INTAKE_HEDGE_AFTER_S is None else loop.time() + INTAKE_HEDGE_AFTER_S
    first = asyncio.create_task(Runner.run(agent, text))
    tasks = {first}
    error: BaseException | None = None
    try:
        while tasks:
            wake = deadline if hedge_at is None else min(deadline, hedge_at)
            done, _ = await asyncio.wait(
                tasks, timeout=max(0.0, wake - loop.time()),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                tasks.discard(task)
                if task.exception() is None:
                    return task.result(), task is not first
                error = task.exception()
            if loop.time() >= deadline:
                raise TimeoutError
            if hedge_at is not None and loop.time() >= hedge_at:
                hedge_at = None
                if tasks:  # the first call is still waiting
                    logger.info("intake hedging after %.0f s", INTAKE_HEDGE_AFTER_S)
                    tasks.add(asyncio.create_task(
                        Runner.run(agent.clone(name="intake-hedge"), text)
                    ))
        assert error is not None
        raise error
    finally:
        for task in tasks:
            task.cancel()


async def parse_traveler(
    name: str, text: str, *, today: date | None = None
) -> IntakeResult:
    """Parse one traveler's private chat text into a ParsedTraveler or questions.

    Called by the UI (once per traveler, before negotiation) and by the intake
    evals. One model call (two if the first stalls) with output_type=IntakeResult,
    cut off at INTAKE_TIMEOUT_S. Sees only this traveler's own text: must never
    receive another traveler's input, and must never guess a budget or dates that
    were not stated (ask instead).
    `today` defaults to the real date; evals pin it so relative dates are stable.
    """
    name, text = name.strip(), text.strip()[:MAX_TEXT_CHARS]
    if not text:
        return IntakeResult(questions=[
            "Tell us your budget, the dates you're free, and what you'd like to do."
        ])
    agent = make_intake_agent(name, today or date.today())
    start = time.perf_counter()
    try:
        result, hedged = await _hedged_run(agent, text)
        out = result.final_output_as(IntakeResult, raise_if_incorrect_type=True)
    except (ModelBehaviorError, MaxTurnsExceeded, ValidationError, TypeError) as e:
        # Bad or schema-invalid output (incl. IntakeResult's exactly-one rule).
        logger.warning("intake failed for %s: %r", name, e)
        return IntakeResult(questions=[RETRY_QUESTION])
    except TimeoutError:
        logger.warning("intake timed out for %s after %.0f s", name, INTAKE_TIMEOUT_S)
        return IntakeResult(questions=[RETRY_QUESTION])
    except Exception as e:  # noqa: BLE001  API errors: 429, LiteLLM timeouts, 5xx
        logger.warning("intake model call failed for %s: %s", name, type(e).__name__)
        return IntakeResult(questions=[RETRY_QUESTION])
    usage = result.context_wrapper.usage
    logger.info(
        "intake latency=%dms in=%d out=%d parsed=%s hedge_won=%s",
        round((time.perf_counter() - start) * 1000),
        usage.input_tokens, usage.output_tokens, out.parsed is not None, hedged,
    )
    return _clean(out, name, text)
