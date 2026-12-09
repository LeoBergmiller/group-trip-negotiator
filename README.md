# Group Trip Negotiator

Each traveler in a group gets their own AI agent. It holds their private preferences:
budget, dates, dealbreakers. The agents score the options a mediator agent proposes, and
the mediator revises until the group agrees or stops improving. Hard constraints (budget,
dates, dealbreakers, lodging tier) are checked by deterministic code, never by a model.
Every venue, price and date comes from a curated catalog.

**Deployed:** https://group-trip-negotiator-git-312549403688.europe-west1.run.app
(sign in with a Columbia Google account).

## Grader tasks

Times below are measured ranges with real model calls to Vertex AI Gemini 3.5 Flash and
Flash-Lite (task 1 from 3 runs on the live site; tasks 2 and 3 from repeated local runs of
the current code and 8-destination catalog). Model latency varies, so expect some spread.
If a model call stalls, the app sends a second identical call and retries if needed, so an
occasional run takes longer than these ranges, but it still ends with a result.

### 1. Impossible: stopped by code, no model calls
1. On the **Demo groups** tab, click **Impossible: no shared dates**.
2. Click **Run negotiation**.

**You should see:** in about 1 s or less (0.2–1.0 s measured), a gray banner: "No trip is
possible. Dates: Ava (Mar 1–5) and Cleo (Mar 20–24) don't overlap". The summary row shows
**0 rounds and 0 model calls**.

### 2. Conflict: a real negotiation
1. On the **Demo groups** tab, click **Conflict: four different trips**.
2. Click **Run negotiation**.

**You should see** (9–67 s measured: 2–3 rounds, 6–15 model calls, 14k–41k tokens):
- **Rounds streaming in live.** Each round shows:
  - the mediator's options as cards, with each traveler's score out of 10 as colored chips;
  - each traveler's objections and concessions;
  - a **Critic** line.
- **If the checker rejects an option**, the reason never names whose budget or dealbreaker
  it was (for example "over one traveler's budget").
- **A final itinerary card:** destination, dates, lodging, day-by-day activities,
  per-person cost, every traveler's score, and what each person compromised on.
  - A banner above it says why the run stopped. This group usually ends with **"No full
    agreement, showing the fairest option checked."**: after 3 rounds, or earlier when a
    round doesn't improve the least happy traveler's score. In our runs the pick was
    Hudson Valley. If everyone agrees, it says **"Everyone agreed."**
  - Rarely, if the agents fail, you may instead see **"The agents had a problem, showing the
    best option found so far."**, or **"The agents couldn't settle on a valid plan, so this
    is a basic valid plan built by code (not negotiated)."** with a card titled **"Basic plan
    (not negotiated)"**.
- **A View trace link** in the summary row. It opens the Langfuse trace without logging in.
  If it says the trace isn't found, wait a few seconds and reload: traces arrive shortly after
  the run ends.

### 3. Custom group: free-text travelers with a confirm step
1. Click the **Custom group** tab. Put these three travelers in the boxes, one each (the tab
   opens with them filled in; paste them if you've changed anything):

   Name: **Maya**
   ```
   I can spend $1,200 max. Free April 14 to April 20. I want a beach and some relaxing, and I can't stand clubs.
   ```
   Name: **Theo**
   ```
   No more than 900 bucks. I'm free the week of April 13. Museums and history please, no hostels.
   ```
   Name: **Priya**
   ```
   Up to $1,000. Free April 15 through April 21. I want at least one good hike and nature, not a shopping trip.
   ```
2. Click **Read descriptions**.

   **You should see:** in 1–3 s (up to about 10 s when the model is slow), a **confirm
   card** for each traveler with what was read:
   - budget;
   - free from / until;
   - **Wants** and **Won't do** tags (for Maya, "nightlife" is under Won't do);
   - **Won't go to** destinations;
   - lodging minimum (Theo: "mid or better");
   - other preferences.

   Every field is editable and has a **private** checkbox. Budget, Won't do and Won't go to
   are private by default: the other travelers' agents and the mediator never see them.
   If a description has no budget or no dates, its card asks a question instead, and Run
   stays disabled.
3. Click **Run negotiation**.

   **You should see:** the same live timeline as task 2, ending in a final itinerary (20–61 s
   measured: 2–3 rounds, 8–10 model calls, 18k–27k tokens). The destination varies between
   runs: in our latest 9 runs it was Hudson Valley 3 times, San Juan 4 times and Miami
   twice. Most runs end with **"Everyone agreed."**; some end with "No full agreement,
   showing the fairest option checked."
   Custom-group traces are private: their **View trace** link needs a Langfuse login.

## Trip room: each friend on their own laptop

Not a grader task: this is for planning a real trip with friends.

1. Open the **Trip room** tab, choose the trip length and click **Create a trip room**.
2. Send the link to your group (a room holds 2–5 people, host included). Each person opens
   it, describes their trip, clicks **Read my description**, checks their card and clicks
   **Save to the room**. The others only see who has joined, never anyone's budget or
   dealbreakers.
3. When everyone shows **✓ ready**, the host clicks **Run negotiation**. Everyone watches the
   same rounds live; anyone who opens the link afterwards sees the run replayed.

Everyone needs a Columbia Google account to open the site. Rooms live in the server's memory
(`rooms/store.py`), so the service runs with at most one instance, and a room disappears after
6 hours, after a redeploy, or when an idle instance shuts down.

## Concepts and where they are used

| Concept | Files | How it's used |
|---|---|---|
| Structured output | `core/schemas.py`; `output_type` in `negotiator/mediator.py`, `negotiator/traveler.py`, `negotiator/intake.py` | Every agent returns a typed Pydantic model (`Proposal`, `TravelerVerdict`, `IntakeResult`), validated before code uses it. |
| RunContext / State | `core/state.py`, `negotiator/negotiation.py`, `negotiator/fanout.py` | One `NegotiationContext` per run holds the group, catalog, feasible set, every round's proposals, verdicts and critic reports, and token use. It's passed to each agent as `Runner.run(..., context=ctx)`. |
| Dynamic instructions | `negotiator/mediator.py` (`mediator_instructions`), `negotiator/traveler.py` (`traveler_instructions`) | Instructions are functions of the run context, rebuilt every round. The mediator sees the last round's scores and rejected options; each traveler sees only their own profile through `visible_profile`. |
| Human-in-the-loop approval | `static/index.html`, `app.py` (`POST /api/intake`, `/api/rooms`), `negotiator/intake.py`, `rooms/store.py` | Free text becomes a draft profile. The person checks and edits it on a confirm card, and chooses what's private, before any negotiation runs. In a trip room each person confirms their own card on their own device. |
| Parallel fan-out | `negotiator/fanout.py` | All travelers score a proposal at the same time (one asyncio task each, a second identical call if one stalls, one retry). Each verdict streams to the page as it finishes. An option counts as agreed only if every traveler scored it. |
| Generator / Critic | `negotiator/mediator.py`, `constraints/checker.py`, `negotiator/negotiation.py` | The mediator generates options. The deterministic checker critiques every one, and a "critic" event reports pass or revise with privacy-safe reasons. Rejected options are fed back as "do not propose again". |
| Dynamic reasoning effort | `negotiator/reasoning.py`, `negotiator/vertex.py`, `scripts/compare_mediator.py` | The mediator runs at "low" effort, rising to "medium" only when the last round went badly (best minimum score below 4, or every option rejected). `scripts/compare_mediator.py` compares it with fixed "medium" effort on a preset. |
| Tracing with Langfuse | `observability/tracing.py`, `core/settings.py`, `app.py` | One "negotiate" trace per run with every model call nested under it, including tokens, latency and cost. Preset traces are public; custom-group traces stay private. |
| Offline eval suite + pass^k | `evals/harness.py`, `evals/data/groups_v1.jsonl`, `evals/build_dataset.py`, `evals/synth.py`, `evals/satisfaction.py`, `evals/oracle.py`, `evals/baselines.py`, `evals/single_agent.py`, `evals/intake_eval.py`, `evals/results/` | `evals/harness.py` runs the real agents on 30 synthetic groups (`evals/data/groups_v1.jsonl`, built by `evals/build_dataset.py` from `evals/synth.py`). Each group has hidden utilities (`evals/satisfaction.py`), an exact brute-force oracle (`evals/oracle.py`) and a random baseline (`evals/baselines.py`). A run passes if every hard constraint holds and it closes at least half the gap between the random baseline and the oracle; pass^k means all k runs pass. Results with k=3 for the negotiation code as of Dec 7 (two runs, `main_v3` and `main_v3b`; not re-run since): pass@1 0.47 and 0.40, pass^3 0.17 and 0.20, mean gap closed 0.354 pooled. Before the round-2 change (`main`): pass@1 0.37, pass^3 0.07, gap closed 0.28. Single agent (`evals/single_agent.py`): pass^3 0.17, gap closed 0.30. Every run kept every hard constraint, with no privacy leaks (`evals/results/`). `evals/intake_eval.py` checks intake against a gold set. |
| Hill-climbing loop (write-up) | `evals/harness.py`, `evals/results/main_*.jsonl`, `DESIGN.md` (the kept round-2 change and its cost) | `evals/harness.py run --tag` and `summarize --compare` measure a change against the baseline, paired by group. Iterations, each with its results file in `evals/results/`: calibrated traveler scoring (`main_v2`, gap closed 0.25, dropped); no agreement in round 1 and the mediator sees the best option so far (`main_v3`, `main_v3b`, 0.354 pooled, kept); travelers rank options (`main_rank`, 0.30, dropped); blocking objections (`main_blocking`, 0.30, dropped); Flash model for travelers (`main_trav_flash`, 0.31, dropped). Two runs of identical code differed by 0.05, so compare variants over at least two runs. |

## Running locally

```bash
uv sync
uv run app.py          # http://localhost:8000
uv run pytest -q       # no model calls
```

Needs Google Cloud credentials with Vertex AI access (`gcloud auth application-default login`).

Environment variables (put them in `.env`):
- `VERTEXAI_PROJECT`: required.
- Optional: `VERTEX_LOCATION`, `MEDIATOR_MODEL`, `TRAVELER_MODEL`, `LANGFUSE_PUBLIC_KEY`,
  `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`, `FAKE_NEGOTIATE` (`1` = scripted run, no model calls),
  `FAKE_STOP_REASON` (with `FAKE_NEGOTIATE=1`: the stop reason the scripted run ends with).
- Tuning, with defaults: `NEGOTIATE_TIMEOUT_S` (270, whole run), `MODEL_TIMEOUT_S` (90, the
  HTTP limit for a model call), `MODEL_NUM_RETRIES` (2), `MODEL_NAME` (the `/api/ping-model`
  check), `TRACING_ENABLED` (Agents SDK export to OpenAI when Langfuse is off), `LOG_LEVEL`.

## Reproduce the evaluation

Real model calls (Vertex AI credentials as above). Runs resume if interrupted.
The evals use a frozen copy of the original 5-destination catalog
(`evals/data/catalog_v1.json`), so the eval groups and recorded scores stay the same as the
app's catalog grows.

```bash
uv run python evals/build_dataset.py                              # no model calls; rewrites evals/data/groups_v1.jsonl
uv run python evals/harness.py run --suite main --k 3
uv run python evals/harness.py run --suite single --k 3
uv run python evals/harness.py run --suite assertive --k 2
uv run python evals/harness.py run --suite intake
uv run python evals/harness.py summarize                          # prints the tables, writes evals/results/summary.csv
uv run python evals/harness.py run --suite main --k 3 --tag v2    # a variant, after changing the code
uv run python evals/harness.py summarize --compare main main_v2   # side by side, paired by group
```

## About the catalog data

Our team curated the live catalog (`catalog/data/catalog.json`: 8 destinations, 23
lodgings, 79 activities, all departing from NYC). It is not scraped or pulled from a booking
service. Prices are typical USD estimates (round-trip travel per person, lodging per room
per night, activities per person), not live quotes, with no seasonality. Lodging names are
generic descriptions, not real businesses. The catalog is validated against a typed schema
when it loads, and the checker prices every plan from it. Evals use a frozen copy of the
original 5-city catalog (`evals/data/catalog_v1.json`), so recorded results don't change
when the live catalog does. A production version would replace the catalog with live
lodging and activity inventory from booking providers.
