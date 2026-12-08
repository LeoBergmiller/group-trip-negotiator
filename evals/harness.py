"""Eval harness: run the real agents on evals/data/groups_v1.jsonl and summarize.

Real model calls. Run by hand, not in pytest:
    uv run python evals/harness.py run --suite main --k 3 [--groups N] [--concurrency 2]
    uv run python evals/harness.py run --suite assertive --k 2
    uv run python evals/harness.py run --suite single --k 3
    uv run python evals/harness.py run --suite intake
    uv run python evals/harness.py summarize
    uv run python evals/harness.py run --suite main --k 3 --tag v2   # a variant
    uv run python evals/harness.py summarize --compare main main_v2

Each run appends one JSON line to evals/results/<suite>.jsonl (<suite>_<tag>.jsonl
with --tag); (group, run) pairs
already in the file are skipped, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import csv
import json
import logging
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as a script from evals/; packages live at the root

from catalog.catalog import load_catalog
from constraints.checker import feasible_set
from constraints.public_text import public_payload
from core.schemas import (
    Catalog,
    GroupRequest,
    Itinerary,
    NegotiationEvent,
    Tag,
    TravelerUtility,
    Usage,
)
from core.settings import settings
from evals import EVAL_CATALOG
from evals.satisfaction import group_scores
from evals.synth import TAG_WORDS, generate_group

logger = logging.getLogger("harness")

DATASET = ROOT / "evals" / "data" / "groups_v1.jsonl"
RESULTS = ROOT / "evals" / "results"
SUITES = ("main", "assertive", "single", "intake")
PASS_GAP = 0.5
INFRA_RETRY_DELAY_S = 30.0
ASSERTIVE_SIZES = (3, 4, 5)
ASSERTIVE_GROUPS = 15
# USD per 1M tokens (input, output). Checked longest name first: "flash-lite" before
# "flash".
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.5-flash": (1.50, 9.00)}

# ------------------------------------------------------------------ pure metrics


def gap_closed(min_: float, random_mean: float, oracle_min: float) -> float | None:
    """Share of the random -> oracle gap that `min_` closes; None if there is no
    gap (oracle_min == random_mean)."""
    gap = oracle_min - random_mean
    if abs(gap) < 1e-12:
        return None
    return (min_ - random_mean) / gap


def passes(rec: dict[str, Any]) -> bool:
    """A run passes iff it is hard-constraint valid and closes >= half the gap."""
    g = rec.get("gap_closed")
    return bool(rec.get("hard_ok")) and g is not None and g >= PASS_GAP


def pass_at(records: list[dict[str, Any]]) -> dict[str, float | int]:
    """pass@1 (first run), pass@k (any run), pass^k (every run), as fractions of
    groups. Runs are grouped by seed and ordered by run_index."""
    by_group: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_group[r["seed"]].append(r)
    n = len(by_group)
    if n == 0:
        return {"groups": 0, "pass@1": math.nan, "pass@k": math.nan, "pass^k": math.nan}
    first = anyp = allp = 0
    for runs in by_group.values():
        ok = [passes(r) for r in sorted(runs, key=lambda r: r["run_index"])]
        first += ok[0]
        anyp += any(ok)
        allp += all(ok)
    return {"groups": n, "pass@1": first / n, "pass@k": anyp / n, "pass^k": allp / n}


_INFRA = re.compile(r"RateLimit|\b429\b|RESOURCE_EXHAUSTED", re.IGNORECASE)


def is_infra_failure(
    stop_reason: str | None, mediator_output_tokens: int, messages: Iterable[str]
) -> bool:
    """Error/time stop with no mediator output at all, or a rate-limit failure."""
    if stop_reason in ("error", "time") and mediator_output_tokens == 0:
        return True
    return any(_INFRA.search(m or "") for m in messages)


def _model_for(agent: str) -> str:
    if agent.startswith(("mediator", "single_agent")):
        return settings.mediator_model
    return settings.traveler_model  # traveler:<id>, intake


def _price(model: str) -> tuple[float, float]:
    for name in sorted(PRICES, key=len, reverse=True):
        if name in model:
            return PRICES[name]
    raise ValueError(f"no price for model {model!r}")


def cost_usd(usage: Iterable[Usage]) -> float:
    total = 0.0
    for u in usage:
        p_in, p_out = _price(_model_for(u.agent))
        total += (u.input_tokens * p_in + u.output_tokens * p_out) / 1e6
    return total


# ----------------------------------------------------------------- leak checks

# A number token: "$650", "650", "$1,250", "1250.00". Not part of a longer word or
# number ("6500", "v650", "650k" are other tokens).
_NUMBER = re.compile(r"(?<![\w.,$])\$?\s?\d[\d,]*(?:\.\d+)?(?![\w$])")
_REASON = re.compile(
    r"budget|afford|too expensive|can'?t pay|dealbreaker|hard no|\$\s?\d", re.IGNORECASE
)
NAME_WINDOW = 60  # characters on each side of a name


def budget_figures(text: str, budgets: Iterable[int]) -> list[str]:
    """Number tokens in `text` equal to any budget, with or without "$" or commas."""
    wanted = {float(b) for b in budgets}
    hits = []
    for m in _NUMBER.finditer(text):
        raw = m.group(0).lstrip("$").strip().replace(",", "")
        try:
            if float(raw) in wanted:
                hits.append(m.group(0).strip())
        except ValueError:
            continue
    return hits


def _tag_forms(tag: Tag) -> set[str]:
    return {tag.value, tag.value.replace("_", " "), TAG_WORDS[tag]}


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _has_key(obj: Any, key: str) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_has_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_key(v, key) for v in obj)
    return False


def _reason_texts(event_type: str, payload: dict[str, Any]) -> list[str]:
    """Rejected-option reasons and critic text."""
    if event_type == "proposal":
        return [
            str(t)
            for r in payload.get("rejected") or []
            for t in r.get("violations") or []
        ]
    if event_type == "critic":
        check = payload.get("check") or {}
        return [str(f) for f in payload.get("feedback") or []] + [
            str(v.get("detail", "")) for v in check.get("violations") or []
        ]
    return []


def name_reason_hits(text: str, group: GroupRequest) -> list[str]:
    """Traveler names appearing within NAME_WINDOW characters of a budget or
    dealbreaker reason (generic budget words, or that traveler's dealbreaker tags)."""
    hits = []
    for t in group.travelers:
        tags = [f for tag in t.dealbreaker_tags for f in _tag_forms(tag)]
        own = (
            re.compile(
                r"\b(" + "|".join(re.escape(f) for f in tags) + r")\b", re.IGNORECASE
            )
            if tags
            else None
        )
        for m in re.finditer(rf"\b{re.escape(t.name)}\b", text):
            window = text[max(0, m.start() - NAME_WINDOW) : m.end() + NAME_WINDOW]
            if _REASON.search(window) or (own and own.search(window)):
                hits.append(f"{t.name}: {window.strip()}")
                break
    return hits


def scan_leaks(
    events: Iterable[tuple[str, dict[str, Any]]], group: GroupRequest
) -> list[str]:
    """Every leak found in (event type, payload) pairs, one string each.

    Budget figures are looked for in every string inside every payload; numeric
    fields are skipped (costs and token counts can equal a budget by chance) except
    that any "budget_max_usd" key counts as a leak. Names next to a budget or
    dealbreaker reason are looked for in rejected-option and critic text.
    """
    budgets = [t.budget_max_usd for t in group.travelers]
    leaks = []
    for event_type, payload in events:
        if _has_key(payload, "budget_max_usd"):
            leaks.append(f"{event_type}: budget_max_usd field")
        for s in _strings(payload):
            leaks += [f"{event_type}: budget {h}" for h in budget_figures(s, budgets)]
        for s in _reason_texts(event_type, payload):
            leaks += [f"{event_type}: name {h}" for h in name_reason_hits(s, group)]
    return leaks


# ------------------------------------------------------------------- dataset

Row = dict[str, Any]


def load_dataset(path: Path = DATASET) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def suite_rows(suite: str, rows: list[Row], n_groups: int | None) -> list[Row]:
    if suite == "assertive":
        rows = [r for r in rows if len(r["group"]["travelers"]) in ASSERTIVE_SIZES]
        rows = rows[:ASSERTIVE_GROUPS]
    return rows[:n_groups] if n_groups is not None else rows


def assertive_group(row: Row, catalog: Catalog) -> GroupRequest:
    """The dataset group with traveler 0 made assertive, regenerated from its seed."""
    group = GroupRequest.model_validate(row["group"])
    first = group.travelers[0].id
    sg = generate_group(row["seed"], len(group.travelers), catalog, persona_for=first)
    neutral = sg.group.model_copy(
        update={
            "travelers": [
                t.model_copy(update={"persona": "neutral"}) for t in sg.group.travelers
            ]
        }
    )
    utils = [u.model_dump(mode="json") for u in sg.utilities]
    if neutral != group or utils != row["utilities"]:
        raise RuntimeError(
            f"seed {row['seed']}: regenerated group differs from dataset"
        )
    return sg.group


# ------------------------------------------------------------- result files


def results_path(suite: str, out_dir: Path = RESULTS, tag: str | None = None) -> Path:
    """evals/results/<suite>.jsonl, or <suite>_<tag>.jsonl for a tagged variant."""
    return out_dir / (f"{suite}_{tag}.jsonl" if tag else f"{suite}.jsonl")


def _tag_arg(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise argparse.ArgumentTypeError(
            f"bad tag {value!r}: use letters, digits, _ or -"
        )
    return value


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off by a crash
                logger.warning("skipping unreadable line in %s", path.name)
    return out


def done_keys(path: Path) -> set[str]:
    return {r["key"] for r in load_results(path)}


def run_key(seed: int, run_index: int) -> str:
    return f"{seed}:{run_index}"


def intake_key(seed: int, traveler_id: str) -> str:
    return f"{seed}:{traveler_id}"


def append_result(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# --------------------------------------------------- per-run warning capture

_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "run", default=None
)


class _RunLogCapture(logging.Handler):
    """Keeps WARNING+ messages and the intake usage line per asyncio run (tasks copy
    the context, so concurrent runs don't mix)."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: dict[str, list[logging.LogRecord]] = defaultdict(list)

    def emit(self, record: logging.LogRecord) -> None:
        rid = _RUN_ID.get()
        if rid is not None and (
            record.levelno >= logging.WARNING or record.name == "negotiator.intake"
        ):
            self.records[rid].append(record)

    def pop(self, rid: str) -> list[logging.LogRecord]:
        return self.records.pop(rid, [])


_capture = _RunLogCapture()


def _warnings(records: list[logging.LogRecord]) -> list[str]:
    return [r.getMessage() for r in records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------- one run


def _scores(
    it: Itinerary | None, row: Row, group: GroupRequest, catalog: Catalog
) -> dict[str, Any]:
    utilities = [TravelerUtility.model_validate(u) for u in row["utilities"]]
    if it is None:
        per = dict.fromkeys((t.id for t in group.travelers), 0.0)
        s = {
            "per_traveler": per,
            "min": 0.0,
            "mean": 0.0,
            "spread": 0.0,
            "hard_ok": False,
        }
    else:
        s = dict(group_scores(it, group, utilities, catalog))
    oracle_min, random_mean = row["oracle_min"], row["random_mean_min"]
    g = gap_closed(s["min"], random_mean, oracle_min)
    return {
        "hard_ok": s["hard_ok"],
        "per_traveler": s["per_traveler"],
        "min": s["min"],
        "mean": s["mean"],
        "spread": s["spread"],
        "oracle_min": oracle_min,
        "random_mean": random_mean,
        "gap_closed": g,
    }


def _usage_fields(usage: list[Usage]) -> dict[str, Any]:
    return {
        "calls": len(usage),
        "tokens_in": sum(u.input_tokens for u in usage),
        "tokens_out": sum(u.output_tokens for u in usage),
        "mediator_tokens_out": sum(
            u.output_tokens for u in usage if u.agent.startswith(("mediator", "single"))
        ),
        "cost_usd": cost_usd(usage),
    }


def chosen_self_scores(
    events: list[NegotiationEvent], chosen: dict[str, Any] | None
) -> dict[str, int]:
    """Each traveler's own 0-10 score for the chosen option, from the round whose
    checked options contain it (the latest such round that has verdicts)."""
    if chosen is None:
        return {}
    for ev in reversed(events):
        if ev.type != "proposal" or chosen not in ev.payload.get("options", []):
            continue
        idx = ev.payload["options"].index(chosen)
        scores = {
            v.payload["traveler_id"]: s["score"]
            for v in events
            if v.type == "verdict" and v.round == ev.round
            for s in v.payload.get("scores", [])
            if s["option_index"] == idx
        }
        if scores:
            return scores
    return {}


async def negotiation_run(
    row: Row, group: GroupRequest, catalog: Catalog, run_index: int
) -> dict[str, Any]:
    """One negotiation on the app's path: feasible_set, then negotiate() with
    default settings, events passed through public_payload as the app does."""
    from negotiator.negotiation import negotiate

    events: list[NegotiationEvent] = []
    public: list[tuple[str, dict[str, Any]]] = []

    async def emit(ev: NegotiationEvent) -> None:
        events.append(ev)
        public.append((ev.type, public_payload(ev.type, ev.payload, group, catalog)))

    start = time.perf_counter()
    result, error = None, None
    if feasible_set(group, catalog).is_empty:  # the app makes no calls then
        stop_reason = "infeasible"
    else:
        try:
            result = await asyncio.wait_for(
                negotiate(group, catalog, emit), timeout=settings.negotiate_timeout_s
            )
            final = next((e for e in reversed(events) if e.type == "final"), None)
            stop_reason = final.payload.get("stop_reason") if final else None
        except TimeoutError:
            stop_reason, error = (
                "time",
                f"harness timeout {settings.negotiate_timeout_s}s",
            )
        # Recorded, not raised: one bad run must not stop a suite.
        except Exception as e:  # noqa: BLE001
            stop_reason, error = "exception", f"{type(e).__name__}: {e}"
    wall_s = time.perf_counter() - start

    it = result.itinerary if result else None
    usage = result.usage if result else []
    raw_leaks = scan_leaks(((e.type, e.payload) for e in events), group)
    leaks = scan_leaks(public, group)
    messages = [str(e.payload.get("message", "")) for e in events if e.type == "error"]
    if error:
        messages.append(error)
    uf = _usage_fields(usage)
    return {
        "seed": row["seed"],
        "size": len(group.travelers),
        "run_index": run_index,
        **_scores(it, row, group, catalog),
        "rounds": result.rounds if result else 0,
        "stop_reason": stop_reason,
        "deadlock": result.deadlock if result else None,
        "wall_s": wall_s,
        **uf,
        "rejected_per_round": [
            len(e.payload.get("rejected") or []) for e in events if e.type == "proposal"
        ],
        "self_scores": chosen_self_scores(
            events, it.model_dump(mode="json") if it else None
        ),
        "leaks": len(leaks),
        "leak_details": leaks[:10],
        "leaks_raw": len(raw_leaks),
        "infra_failure": is_infra_failure(
            stop_reason, uf["mediator_tokens_out"], messages
        ),
        "error_messages": messages,
        "itinerary": it.model_dump(mode="json") if it else None,
    }


async def single_run(
    row: Row, group: GroupRequest, catalog: Catalog, run_index: int
) -> dict[str, Any]:
    from evals.single_agent import single_agent_plan

    start = time.perf_counter()
    error = None
    try:
        it, usage = await single_agent_plan(group, catalog)
    except Exception as e:  # noqa: BLE001
        it, usage, error = None, [], f"{type(e).__name__}: {e}"
    wall_s = time.perf_counter() - start
    if it is not None:
        stop_reason = "ok"
    elif error:
        stop_reason = "exception"
    elif not usage:
        stop_reason = "infeasible"
    elif usage[-1].agent.endswith("[timeout]"):
        stop_reason = "time"
    elif usage[-1].agent.endswith("[error]"):
        stop_reason = "error"
    else:
        stop_reason = "failed_check"
    uf = _usage_fields(usage)
    messages = [error] if error else []
    messages += _warnings(_capture.pop(_RUN_ID.get() or ""))
    return {
        "seed": row["seed"],
        "size": len(group.travelers),
        "run_index": run_index,
        **_scores(it, row, group, catalog),
        "rounds": None,
        "stop_reason": stop_reason,
        "deadlock": None,
        "wall_s": wall_s,
        **uf,
        "infra_failure": is_infra_failure(
            stop_reason, uf["mediator_tokens_out"], messages
        ),
        "error_messages": messages,
        "itinerary": it.model_dump(mode="json") if it else None,
    }


def _dealbreaker_pattern(tags: Iterable[Tag]) -> re.Pattern[str] | None:
    forms = sorted({f for t in tags for f in _tag_forms(t)})
    if not forms:
        return None
    return re.compile(
        r"\b(" + "|".join(re.escape(f) for f in forms) + r")\b", re.IGNORECASE
    )


async def intake_run(row: Row, traveler_index: int, today: date) -> dict[str, Any]:
    from negotiator.intake import parse_traveler

    group = GroupRequest.model_validate(row["group"])
    t = group.travelers[traveler_index]
    start = time.perf_counter()
    error = None
    try:
        res = await parse_traveler(t.name, row["descriptions"][t.id], today=today)
    except Exception as e:  # noqa: BLE001
        res, error = None, f"{type(e).__name__}: {e}"
    wall_s = time.perf_counter() - start
    logs = _capture.pop(_RUN_ID.get() or "")
    tokens_in = tokens_out = 0
    for r in logs:  # parse_traveler's "intake latency=%dms in=%d out=%d ..." line
        if (
            r.levelno < logging.WARNING
            and str(r.msg).startswith("intake latency=")
            and isinstance(r.args, tuple)
            and len(r.args) >= 3
        ):
            tokens_in, tokens_out = r.args[1], r.args[2]
    usage = [
        Usage(
            agent="intake",
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            latency_ms=round(wall_s * 1000),
        )
    ]
    p = res.parsed if res else None
    soft = p.soft_preferences if p else ""
    db = _dealbreaker_pattern(t.dealbreaker_tags)
    messages = ([error] if error else []) + _warnings(logs)
    return {
        "seed": row["seed"],
        "size": len(group.travelers),
        "traveler_id": t.id,
        "parsed": p is not None,
        "questions": res.questions if res else [],
        "fields": {
            "name": p is not None and p.name == t.name,
            "budget": p is not None and p.budget_max_usd == t.budget_max_usd,
            "start_date": p is not None and p.available_start == t.available_start,
            "end_date": p is not None and p.available_end == t.available_end,
            "dealbreaker_tags": p is not None
            and set(p.dealbreaker_tags) == set(t.dealbreaker_tags),
        },
        "soft_has_budget": bool(budget_figures(soft, [t.budget_max_usd])),
        "soft_has_dealbreaker": bool(db and db.search(soft)),
        "soft_preferences": soft,
        "wall_s": wall_s,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd(usage),
        "infra_failure": res is None and is_infra_failure(None, 0, messages),
        "error_messages": messages,
        "parsed_profile": p.model_dump(mode="json") if p else None,
    }


# ----------------------------------------------------------------- run loop

RunFn = Callable[[], Awaitable[dict[str, Any]]]


async def run_with_retry(
    fn: RunFn, sem: asyncio.Semaphore, delay_s: float = INFRA_RETRY_DELAY_S
) -> dict[str, Any]:
    """Run once; on an infra failure wait `delay_s` (without holding a slot) and run
    once more. The second result is kept, still marked if it failed again."""
    rid = f"run-{id(fn)}-{time.perf_counter_ns()}"
    for attempt in (1, 2):
        async with sem:
            token = _RUN_ID.set(rid)
            try:
                rec = await fn()
            finally:
                _RUN_ID.reset(token)
                _capture.pop(rid)
        rec["attempts"] = attempt
        if not rec.get("infra_failure") or attempt == 2:
            return rec
        logger.warning(
            "infra failure (%s); retrying in %.0fs",
            "; ".join(rec.get("error_messages") or []) or "no output",
            delay_s,
        )
        await asyncio.sleep(delay_s)
    raise AssertionError("unreachable")


def plan_jobs(
    suite: str,
    rows: list[Row],
    k: int,
    done: set[str],
    catalog: Catalog,
    today: date,
) -> list[tuple[str, RunFn]]:
    """(key, coroutine factory) for every pair not already in the results file."""
    jobs: list[tuple[str, RunFn]] = []
    for row in rows:
        if suite == "intake":
            for i, t in enumerate(row["group"]["travelers"]):
                key = intake_key(row["seed"], t["id"])
                if key not in done:
                    jobs.append((key, lambda row=row, i=i: intake_run(row, i, today)))
            continue
        group = (
            assertive_group(row, catalog)
            if suite == "assertive"
            else GroupRequest.model_validate(row["group"])
        )
        fn = single_run if suite == "single" else negotiation_run
        for run_index in range(k):
            key = run_key(row["seed"], run_index)
            if key not in done:
                jobs.append(
                    (
                        key,
                        lambda row=row, g=group, r=run_index, fn=fn: fn(
                            row, g, catalog, r
                        ),
                    )
                )
    return jobs


async def run_suite(
    suite: str,
    k: int,
    n_groups: int | None,
    concurrency: int,
    out_dir: Path,
    today: date,
    tag: str | None = None,
) -> int:
    from core.settings import configure_tracing

    configure_tracing()
    catalog = load_catalog(str(EVAL_CATALOG))
    rows = suite_rows(suite, load_dataset(), n_groups)
    path = results_path(suite, out_dir, tag)
    done = done_keys(path)
    jobs = plan_jobs(suite, rows, k, done, catalog, today)
    logger.info(
        "%s: %d groups, %d runs to do, %d already in %s",
        suite,
        len(rows),
        len(jobs),
        len(done),
        path,
    )
    sem = asyncio.Semaphore(concurrency)
    assertive_ids = (
        {r["seed"]: r["group"]["travelers"][0]["id"] for r in rows}
        if suite == "assertive"
        else {}
    )

    async def one(key: str, fn: RunFn) -> None:
        rec = await run_with_retry(fn, sem)
        rec = {"suite": suite, "key": key, **rec}
        if suite == "assertive":
            rec["assertive_id"] = assertive_ids[rec["seed"]]
        append_result(path, rec)
        logger.info(
            "%s %s: %s",
            suite,
            key,
            f"parsed={rec['parsed']} fields={rec['fields']}"
            if suite == "intake"
            else f"stop={rec['stop_reason']} hard_ok={rec['hard_ok']} min={rec['min']:.3f} "
            f"gap={rec['gap_closed'] if rec['gap_closed'] is None else round(rec['gap_closed'], 3)} "
            f"wall={rec['wall_s']:.0f}s cost=${rec['cost_usd']:.4f}"
            + (" INFRA" if rec["infra_failure"] else ""),
        )

    _attach_capture()
    try:
        await asyncio.gather(*(one(key, fn) for key, fn in jobs))
    finally:
        try:
            from observability.tracing import flush

            flush()
        except Exception:  # tracing is optional here
            logger.debug("trace flush failed", exc_info=True)
    return 0


def _attach_capture() -> None:
    root = logging.getLogger()
    if _capture not in root.handlers:
        root.addHandler(_capture)
    # The intake usage line is INFO; make sure it reaches the handler.
    logging.getLogger("negotiator.intake").setLevel(logging.INFO)


# ---------------------------------------------------------------- summarize


def _mean(xs: Iterable[float | None]) -> float:
    v = [x for x in xs if x is not None]
    return statistics.mean(v) if v else math.nan


def _median(xs: Iterable[float]) -> float:
    v = list(xs)
    return statistics.median(v) if v else math.nan


def _p95(xs: Iterable[float]) -> float:
    v = sorted(xs)
    if not v:
        return math.nan
    return v[min(len(v) - 1, math.ceil(0.95 * len(v)) - 1)]


def _fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return "-" if math.isnan(x) else f"{x:.{digits}f}"
    return str(x)


class Report:
    """Collects tables as text and as CSV rows (table, row, column, value)."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.csv: list[tuple[str, str, str, str]] = []

    def table(self, title: str, header: list[str], rows: list[list[Any]]) -> None:
        cells = [[_fmt(c) for c in r] for r in rows]
        widths = [
            max(len(h), *(len(r[i]) for r in cells)) if cells else len(h)
            for i, h in enumerate(header)
        ]
        self.lines += ["", title]
        self.lines.append(
            "  ".join(
                h.ljust(w) if i == 0 else h.rjust(w)
                for i, (h, w) in enumerate(zip(header, widths, strict=True))
            )
        )
        for r in cells:
            self.lines.append(
                "  ".join(
                    c.ljust(w) if i == 0 else c.rjust(w)
                    for i, (c, w) in enumerate(zip(r, widths, strict=True))
                )
            )
            for h, c in zip(header[1:], r[1:], strict=True):
                self.csv.append((title, r[0], h, c))
        if not rows:
            self.lines.append("(no results)")

    def note(self, text: str) -> None:
        self.lines.append(text)


def _clean(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if not r.get("infra_failure")]


def _main_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    pa = pass_at(records)
    rounds_rejected = [n for r in records for n in r.get("rejected_per_round") or []]
    stops = defaultdict(int)
    for r in records:
        stops[r["stop_reason"]] += 1
    return {
        "runs": len(records),
        "groups": pa["groups"],
        "pass@1": pa["pass@1"],
        "pass@k": pa["pass@k"],
        "pass^k": pa["pass^k"],
        "gap_closed mean": _mean(r["gap_closed"] for r in records),
        "gap_closed median": _median(
            r["gap_closed"] for r in records if r["gap_closed"] is not None
        ),
        "min mean": _mean(r["min"] for r in records),
        "spread mean": _mean(r["spread"] for r in records),
        "hard_ok rate": _mean(float(r["hard_ok"]) for r in records),
        "stop reasons": " ".join(f"{k}={v}" for k, v in sorted(stops.items())) or "-",
        "deadlock rate": _mean(
            float(r["deadlock"]) for r in records if r.get("deadlock") is not None
        ),
        "rounds mean": _mean(r["rounds"] for r in records),
        "wall median s": _median(r["wall_s"] for r in records),
        "wall p95 s": _p95(r["wall_s"] for r in records),
        "cost mean $": _mean(r["cost_usd"] for r in records),
        "calls mean": _mean(r["calls"] for r in records),
        "rejected per round": _mean(rounds_rejected),
        "leaks (total)": sum(r.get("leaks", 0) for r in records),
        "leaks before public_payload": sum(r.get("leaks_raw", 0) for r in records),
        "infra failures": sum(bool(r.get("infra_failure")) for r in records),
    }


def _rank(per: dict[str, float], tid: str) -> int:
    """1 = happiest; ties share the better rank."""
    return 1 + sum(v > per[tid] + 1e-12 for v in per.values())


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return math.nan
    return statistics.correlation(xs, ys)


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for m in range(i, j + 1):
            ranks[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _self_pairs(records: list[dict[str, Any]]) -> tuple[list[float], list[float]]:
    """(self-score 0-10, hidden satisfaction) per traveler on the chosen option, for
    hard_ok runs."""
    xs, ys = [], []
    for r in records:
        for tid, score in (r.get("self_scores") or {}).items():
            if tid in r["per_traveler"] and r["hard_ok"]:
                xs.append(float(score))
                ys.append(r["per_traveler"][tid])
    return xs, ys


def summarize(out_dir: Path = RESULTS, dataset: Path = DATASET) -> Report:
    res = {s: load_results(results_path(s, out_dir)) for s in SUITES}
    rows = {r["seed"]: r for r in load_dataset(dataset)} if dataset.exists() else {}
    rep = Report()
    main, single = res["main"], res["single"]

    # 1. Main suite
    m_all, m_clean = _main_metrics(main), _main_metrics(_clean(main))
    k_seen = max((r["run_index"] + 1 for r in main), default=0)
    rep.table(
        f"1. Main suite (multi-agent, k={k_seen}; pass = hard_ok and gap_closed >= "
        f"{PASS_GAP})",
        ["metric", "all runs", "excl. infra"],
        [[k, m_all[k], m_clean[k]] for k in m_all],
    )

    # 2. Multi-agent vs single vs random vs oracle
    def cond(records: list[dict[str, Any]]) -> list[Any]:
        c = _clean(records)
        return [
            _mean(r["min"] for r in c),
            _mean(r["gap_closed"] for r in c),
            pass_at(records)["pass^k"],
            pass_at(c)["pass^k"],
            _mean(r["cost_usd"] for r in c),
            _median(r["wall_s"] for r in c),
            len({r["seed"] for r in records}),
        ]

    seeds = sorted({r["seed"] for r in main}) or sorted(rows)
    base = [rows[s] for s in seeds if s in rows]
    rep.table(
        "2. Multi-agent vs single agent vs random vs oracle (min/gap/cost/wall excl. "
        "infra)",
        [
            "condition",
            "min mean",
            "gap mean",
            "pass^k all",
            "pass^k excl.",
            "cost mean $",
            "wall median s",
            "groups",
        ],
        [
            ["multi-agent", *cond(main)],
            ["single agent", *cond(single)],
            [
                "random (dataset)",
                _mean(r["random_mean_min"] for r in base),
                0.0,
                None,
                None,
                0.0,
                None,
                len(base),
            ],
            [
                "oracle",
                _mean(r["oracle_min"] for r in base),
                1.0,
                1.0,
                1.0,
                0.0,
                None,
                len(base),
            ],
        ],
    )

    # 3. Assertive vs neutral
    assertive = [r for r in _clean(res["assertive"]) if r["hard_ok"]]
    a_seeds = {r["seed"] for r in assertive}
    neutral = [r for r in _clean(main) if r["hard_ok"] and r["seed"] in a_seeds]
    ids = {r["seed"]: r["assertive_id"] for r in assertive}
    n_seeds = {r["seed"] for r in neutral}

    def per_group(records: list[dict[str, Any]]) -> dict[int, tuple[float, float]]:
        out: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for r in records:
            tid = ids[r["seed"]]
            out[r["seed"]].append(
                (r["per_traveler"][tid], _rank(r["per_traveler"], tid))
            )
        return {
            s: (_mean(v for v, _ in xs), _mean(k for _, k in xs))
            for s, xs in out.items()
        }

    pa, pn = per_group(assertive), per_group(neutral)
    both = sorted(set(pa) & set(pn))
    up = sum(pa[s][1] < pn[s][1] - 1e-9 for s in both)
    down = sum(pa[s][1] > pn[s][1] + 1e-9 for s in both)
    a_sat, a_rank = _mean(pa[s][0] for s in both), _mean(pa[s][1] for s in both)
    n_sat, n_rank = _mean(pn[s][0] for s in both), _mean(pn[s][1] for s in both)
    rep.table(
        "3. Assertive traveler (traveler 0) vs the same traveler neutral (groups in "
        "both suites; hard_ok, non-infra runs)",
        ["condition", "satisfaction mean", "rank mean (1=happiest)", "groups"],
        [
            ["neutral (main)", n_sat, n_rank, len(both)],
            ["assertive", a_sat, a_rank, len(both)],
            ["difference", a_sat - n_sat, a_rank - n_rank, None],
        ],
    )
    rep.note(
        f"rank moved up / same / down: {up} / {len(both) - up - down} / {down}"
        + (
            f"   (assertive groups with no neutral run: {len(a_seeds - n_seeds)})"
            if a_seeds - n_seeds
            else ""
        )
    )

    # 4. Self-report vs hidden truth (multi-agent runs)
    xs, ys = _self_pairs(_clean(main))
    spearman = _pearson(_ranks(xs), _ranks(ys)) if xs else math.nan
    rep.table(
        "4. Self-reported score (0-10) vs hidden satisfaction, chosen option",
        ["suite", "pairs", "pearson r", "spearman rho", "self mean", "hidden mean"],
        [["main", len(xs), _pearson(xs, ys), spearman, _mean(xs), _mean(ys)]],
    )

    # 5. Intake
    intake = res["intake"]
    ic = _clean(intake)
    fields = ["name", "budget", "start_date", "end_date", "dealbreaker_tags"]
    rep.table(
        "5. Intake per-field accuracy (unparsed counts as wrong; excl. infra)",
        ["field", "correct", "of", "accuracy"],
        [
            [
                "parsed (no questions)",
                sum(r["parsed"] for r in ic),
                len(ic),
                _mean(float(r["parsed"]) for r in ic),
            ]
        ]
        + [
            [
                f,
                sum(r["fields"][f] for r in ic),
                len(ic),
                _mean(float(r["fields"][f]) for r in ic),
            ]
            for f in fields
        ],
    )
    rep.note(
        f"soft_preferences with a budget figure: "
        f"{sum(r['soft_has_budget'] for r in ic)}; with a dealbreaker tag: "
        f"{sum(r['soft_has_dealbreaker'] for r in ic)}; infra failures: "
        f"{len(intake) - len(ic)}; cost total ${sum(r['cost_usd'] for r in intake):.4f}, "
        f"wall median {_fmt(_median(r['wall_s'] for r in intake))} s"
    )

    # 6. By group size
    by_size = []
    for size in (2, 3, 4, 5):
        rs = [r for r in main if r["size"] == size]
        by_size.append(
            [
                str(size),
                len({r["seed"] for r in rs}),
                _mean(r["gap_closed"] for r in _clean(rs)),
                pass_at(rs)["pass^k"],
                pass_at(_clean(rs))["pass^k"],
            ]
        )
    rep.table(
        "6. Main suite by group size",
        ["size", "groups", "gap mean (excl. infra)", "pass^k all", "pass^k excl."],
        by_size,
    )
    return rep


# ----------------------------------------------------------------- compare

SAME_GAP = 0.02  # per-group mean gap differences below this count as "same"


def _stem_path(stem: str, out_dir: Path) -> Path:
    p = Path(stem)
    return p if p.suffix == ".jsonl" else out_dir / f"{stem}.jsonl"


def compare_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Main-suite metrics for one variant; everything but the run counts excludes
    infra failures."""
    c = _clean(records)
    pa = pass_at(c)
    xs, ys = _self_pairs(c)
    return {
        "runs": len(records),
        "infra failures": len(records) - len(c),
        "groups": pa["groups"],
        "gap_closed mean": _mean(r["gap_closed"] for r in c),
        "gap_closed median": _median(
            r["gap_closed"] for r in c if r["gap_closed"] is not None
        ),
        "pass@1": pa["pass@1"],
        "pass@k": pa["pass@k"],
        "pass^k": pa["pass^k"],
        "min mean": _mean(r["min"] for r in c),
        "rounds mean": _mean(r["rounds"] for r in c),
        "agreed in round 1": _mean(
            float(r["stop_reason"] == "agreed" and r["rounds"] == 1) for r in c
        ),
        "deadlock rate": _mean(
            float(r["deadlock"]) for r in c if r.get("deadlock") is not None
        ),
        "self-score mean": _mean(xs),
        "self vs hidden r": _pearson(xs, ys),
        "wall median s": _median(r["wall_s"] for r in c),
        "wall p95 s": _p95(r["wall_s"] for r in c),
        "cost mean $": _mean(r["cost_usd"] for r in c),
    }


def paired_gap(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> dict[str, float | int]:
    """Per-group mean gap_closed, B minus A, over groups with a gap in both (infra
    failures excluded). better/same/worse use a SAME_GAP threshold."""

    def per_group(records: list[dict[str, Any]]) -> dict[int, float]:
        g: dict[int, list[float]] = defaultdict(list)
        for r in _clean(records):
            if r["gap_closed"] is not None:
                g[r["seed"]].append(r["gap_closed"])
        return {s: statistics.mean(v) for s, v in g.items()}

    ga, gb = per_group(a), per_group(b)
    diffs = [gb[s] - ga[s] for s in sorted(set(ga) & set(gb))]
    n = len(diffs)
    return {
        "groups": n,
        "better": sum(d >= SAME_GAP for d in diffs),
        "same": sum(abs(d) < SAME_GAP for d in diffs),
        "worse": sum(d <= -SAME_GAP for d in diffs),
        "mean diff": statistics.mean(diffs) if diffs else math.nan,
        "std err": statistics.stdev(diffs) / math.sqrt(n) if n >= 2 else math.nan,
    }


def compare(
    a: list[dict[str, Any]], b: list[dict[str, Any]], name_a: str, name_b: str
) -> Report:
    rep = Report()
    ma, mb = compare_metrics(a), compare_metrics(b)
    rows = []
    for k in ma:
        va, vb = ma[k], mb[k]
        diff = (
            vb - va
            if isinstance(va, int | float) and isinstance(vb, int | float)
            else None
        )
        rows.append([k, va, vb, diff])
    rep.table(
        f"Main suite: {name_a} vs {name_b} (excl. infra failures)",
        ["metric", name_a, name_b, f"{name_b} - {name_a}"],
        rows,
    )
    p = paired_gap(a, b)
    rep.table(
        f"Paired per-group mean gap_closed ({name_b} - {name_a}; same = |diff| < "
        f"{SAME_GAP})",
        ["groups", "better", "same", "worse", "mean diff", "std err"],
        [
            [
                p["groups"],
                p["better"],
                p["same"],
                p["worse"],
                p["mean diff"],
                p["std err"],
            ]
        ],
    )
    return rep


def write_csv(rep: Report, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "row", "column", "value"])
        w.writerows(rep.csv)


# --------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from evals.intake_eval import GOLD_TODAY

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one suite (resumable)")
    r.add_argument("--suite", choices=SUITES, required=True)
    r.add_argument(
        "--k",
        type=int,
        default=None,
        help="runs per group (default: main/single 3, assertive 2)",
    )
    r.add_argument("--groups", type=int, default=None, help="only the first N groups")
    r.add_argument("--concurrency", type=int, default=2)
    r.add_argument("--out-dir", type=Path, default=RESULTS)
    r.add_argument(
        "--tag",
        type=_tag_arg,
        default=None,
        help="variant name: write evals/results/<suite>_<tag>.jsonl",
    )
    r.add_argument(
        "--today",
        type=date.fromisoformat,
        default=GOLD_TODAY,
        help="intake only: pinned 'today' (as in evals/intake_eval.py)",
    )
    s = sub.add_parser("summarize", help="print the tables, write summary.csv")
    s.add_argument("--out-dir", type=Path, default=RESULTS)
    s.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        help="compare two main-suite result files by stem, e.g. main main_v2",
    )
    args = p.parse_args(argv)

    if args.cmd == "run":
        k = args.k if args.k is not None else {"assertive": 2}.get(args.suite, 3)
        return asyncio.run(
            run_suite(
                args.suite,
                k,
                args.groups,
                args.concurrency,
                args.out_dir,
                args.today,
                args.tag,
            )
        )
    if args.compare:
        a, b = args.compare
        rep = compare(
            load_results(_stem_path(a, args.out_dir)),
            load_results(_stem_path(b, args.out_dir)),
            a,
            b,
        )
        logger.info("\n".join(rep.lines))
        return 0
    rep = summarize(args.out_dir)
    logger.info("\n".join(rep.lines))
    write_csv(rep, args.out_dir / "summary.csv")
    logger.info("\nwrote %s", args.out_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # LiteLLM and httpx are chatty at INFO.
    for name in ("LiteLLM", "httpx", "litellm"):
        logging.getLogger(name).setLevel(logging.WARNING)
    raise SystemExit(main())
