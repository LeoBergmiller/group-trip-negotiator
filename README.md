# Group Trip Negotiator

A multi-agent trip planner for groups. Each traveler has their own agent that holds
their private preferences (budget, dealbreakers). The agents negotiate, and a mediator
agent produces the final itinerary.

- **Hard constraints** (budget, dates, dealbreakers, lodging tier) are checked by
  deterministic code, never by a model.
- **Soft preferences** are negotiated by the agents.
- All itinerary content comes from a curated catalog of 5 destinations, 14 lodgings and
  49 activities. Venues, prices and dates are never invented.

**Deployed:** https://group-trip-negotiator-git-312549403688.europe-west1.run.app

Stack: FastAPI on Cloud Run, OpenAI Agents SDK through LiteLLM, Vertex AI Gemini 3.5 Flash
(mediator) and Flash-Lite (travelers, intake), Langfuse tracing.

## Grader tasks

Open the deployed link. Each task takes one click to start.

### 1. Easy preset: a quick agreement
1. On the **Preset groups** tab, click **Easy: food and music friends**.
2. Click **Run negotiation**.

**Expected:** a timeline appears as it runs.
- **Round 1:** the mediator's options, with each traveler's score (out of 10) as colored chips.
- **The traveler agents' objections and concessions.**
- **A critic line** saying whether the options passed the hard-constraint check.
- **Then a green "Final itinerary" card:** destination, dates, lodging, day-by-day
  activities, and the per-person cost broken down into travel, lodging and activities.
  Every traveler scores it 9/10.
- **No deadlock banner.**
- **The summary row:** about 7 s, 1 round, 4 model calls.

### 2. Impossible preset: stopped by code before any model call
1. On the **Preset groups** tab, click **Impossible: no shared dates**.
2. Click **Run negotiation**.

**Expected:** instantly, a gray banner:
"No trip is possible. Dates: Ava (Mar 1–5) and Cleo (Mar 20–24) don't overlap".
- The summary shows **0 rounds and 0 model calls**: the deterministic check found no
  shared dates, so no agent was run.

### 3. Custom group: travelers described in free text
1. Click the **Custom group** tab. Three example travelers (Maya, Theo, Priya) are already
   filled in. You can edit them or add your own (2–5 travelers).
2. Click **Read descriptions**.

   **Expected:** within about 2 s, each traveler gets a confirm card showing what was read
   from their text: budget, the dates they're free, wanted and refused activity types,
   destinations they refuse, lodging minimum and other preferences. Every field is
   editable and has a **private** checkbox. Budget, "Won't do" and "Won't go to" are
   private by default: they are never shown to the other travelers' agents or the
   mediator.
3. Click **Run negotiation**.

   **Expected:** the same timeline as task 1, ending in a final itinerary. With the example
   travelers: 1–3 rounds, about 25–45 s.
4. To see the missing-information check: delete the budget from one description (for
   example Priya's "Up to $1,000.") and click **Read descriptions** again.

   **Expected:** that card shows "Needs more info" and a question asking for the budget,
   and **Run negotiation** is disabled until it's answered.

The **Conflict: four different trips** preset is a harder fourth example. It takes about
40–45 s and usually ends with "No full agreement. Showing the best checked option."

## Measured runs

Real model calls on the current `main`, 2 runs each, via `scripts/run_presets.py`. Cost is
computed at Vertex global prices: Flash $1.50 / $9.00 and Flash-Lite $0.30 / $2.50 per
1M input / output tokens.

| Preset | Wall time | Rounds | Model calls | Tokens in / out | Result | Cost per run |
|---|---|---|---|---|---|---|
| easy | 6.5–7.2 s | 1 | 4 | ~7,900 / ~1,560 | agreed, min score 9 | $0.016 |
| conflict | 41–45 s | 2–3 | 10–15 | 13–22k / 8–10k | no full agreement, min score 3–4 | $0.07–0.10 |
| impossible | 0 s | 0 | 0 | 0 | infeasible (dates) | $0 |
| custom (3 examples) | 1.9 s read + 26.5 s run | 2 | — | — | agreed | — |

## Concepts and where they are

| Concept | Files |
|---|---|
| Multi-agent negotiation loop: rounds, early stop, stop reasons | `negotiator/negotiation.py` |
| Mediator agent, with reasoning effort chosen per round | `negotiator/mediator.py`, `negotiator/reasoning.py` |
| Tool use: the mediator checks its own drafts (optional) | `negotiator/tools.py` |
| Traveler agents, run in parallel | `negotiator/traveler.py`, `negotiator/fanout.py` |
| Intake: free text → structured traveler profile | `negotiator/intake.py` |
| Structured output (typed schemas at every agent boundary) | `core/schemas.py` |
| Deterministic hard constraints and the feasible set | `constraints/checker.py` |
| Privacy: what each agent and the browser may see | `core/state.py` (`visible_profile`), `negotiator/privacy.py`, `constraints/public_text.py` |
| Curated catalog | `catalog/catalog.py`, `catalog/data/catalog.json` |
| Streaming endpoint (SSE) and UI | `app.py`, `static/index.html` |
| Preset scenarios | `presets/scenarios.json`, `presets/scenarios.py` |
| Evals: intake accuracy on a gold set | `evals/intake_eval.py`, `evals/data/intake_gold.jsonl` |
| Evals: synthetic groups, hidden satisfaction, exact oracle, baselines | `evals/synth.py`, `evals/satisfaction.py`, `evals/oracle.py`, `evals/baselines.py`, `evals/build_dataset.py` |
| Single-agent baseline (one agent that sees everything) | `evals/single_agent.py` |
| Mediator comparison | `scripts/compare_mediator.py` |
| Observability: Langfuse traces, token use and latency per run | `observability/tracing.py`, `core/settings.py` |
| Configuration from environment variables | `core/settings.py` |

## Run locally

```bash
uv sync
uv run python app.py              # http://localhost:8000
uv run pytest -q                  # no model calls
```

Needs Google Cloud credentials with Vertex AI access (`gcloud auth application-default login`)
and a `.env` file.

`.env` settings:

| Variable | What it does |
|---|---|
| `VERTEXAI_PROJECT` | Required: the Google Cloud project to call Vertex AI in |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Turns on Langfuse tracing |
| `FAKE_NEGOTIATE=1` | Scripted negotiation with no model calls, for UI work |

Real-model scripts:
- `uv run python scripts/run_presets.py` runs every preset.
- `uv run python evals/intake_eval.py` runs the intake eval.
