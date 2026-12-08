"""Tests for evals.harness. No model calls: the run functions are faked."""

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from core.schemas import GroupRequest, Tag, TravelerProfile
from evals import harness as h

# ------------------------------------------------------------------ metrics


def test_gap_closed_hand_cases() -> None:
    assert h.gap_closed(0.6, 0.4, 0.6) == pytest.approx(1.0)
    assert h.gap_closed(0.5, 0.4, 0.6) == pytest.approx(0.5)
    assert h.gap_closed(0.4, 0.4, 0.6) == pytest.approx(0.0)
    assert h.gap_closed(0.3, 0.4, 0.6) == pytest.approx(-0.5)
    assert h.gap_closed(0.0, 0.45, 0.55) == pytest.approx(-4.5)  # hard fail -> min 0
    assert h.gap_closed(0.5, 0.5, 0.5) is None


def test_pass_rule() -> None:
    assert h.passes({"hard_ok": True, "gap_closed": 0.5})
    assert h.passes({"hard_ok": True, "gap_closed": 1.2})
    assert not h.passes({"hard_ok": True, "gap_closed": 0.4999})
    assert not h.passes({"hard_ok": False, "gap_closed": 0.9})
    assert not h.passes({"hard_ok": True, "gap_closed": None})


def _rec(seed: int, i: int, gap: float, ok: bool = True, **kw: Any) -> dict[str, Any]:
    return {"seed": seed, "run_index": i, "hard_ok": ok, "gap_closed": gap, **kw}


def test_pass_at_k() -> None:
    recs = [
        _rec(1, 0, 0.9),
        _rec(1, 1, 0.8),
        _rec(1, 2, 0.7),  # all pass
        _rec(2, 1, 0.9),
        _rec(2, 0, 0.1),
        _rec(2, 2, 0.6),  # first fails (order!)
        _rec(3, 0, 0.9, ok=False),
        _rec(3, 1, 0.2),
        _rec(3, 2, 0.0),  # none
    ]
    pa = h.pass_at(recs)
    assert pa["groups"] == 3
    assert pa["pass@1"] == pytest.approx(1 / 3)
    assert pa["pass@k"] == pytest.approx(2 / 3)
    assert pa["pass^k"] == pytest.approx(1 / 3)


def test_infra_failure_detection() -> None:
    assert h.is_infra_failure("error", 0, [])
    assert h.is_infra_failure("time", 0, [])
    assert not h.is_infra_failure("time", 120, [])  # mediator answered at least once
    assert not h.is_infra_failure("no_improvement", 0, [])
    assert h.is_infra_failure("agreed", 300, ["Mediator failed twice: RateLimitError."])
    assert h.is_infra_failure("exception", 0, ["APIError: Error code: 429 - quota"])
    assert h.is_infra_failure(None, 0, ["VertexAIException - RESOURCE_EXHAUSTED"])
    assert not h.is_infra_failure("max_rounds", 50, ["traveler agent failed twice: X"])


def test_infra_failure_retried_once() -> None:
    calls: list[int] = []

    def factory(results: list[dict[str, Any]]):
        async def fn() -> dict[str, Any]:
            calls.append(1)
            return dict(results[len(calls) - 1])

        return fn

    sem = asyncio.Semaphore(1)
    calls.clear()
    rec = asyncio.run(
        h.run_with_retry(
            factory([{"infra_failure": True}, {"infra_failure": False}]), sem, delay_s=0
        )
    )
    assert len(calls) == 2 and rec["attempts"] == 2 and not rec["infra_failure"]

    calls.clear()
    rec = asyncio.run(
        h.run_with_retry(
            factory([{"infra_failure": True}, {"infra_failure": True}]), sem, delay_s=0
        )
    )
    assert len(calls) == 2 and rec["infra_failure"]  # stays marked

    calls.clear()
    rec = asyncio.run(h.run_with_retry(factory([{"infra_failure": False}]), sem, 0))
    assert len(calls) == 1 and rec["attempts"] == 1


def test_cost() -> None:
    from core.schemas import Usage

    u = [
        Usage(
            agent="mediator[low]", input_tokens=1_000_000, output_tokens=0, latency_ms=1
        ),
        Usage(
            agent="traveler:a", input_tokens=0, output_tokens=1_000_000, latency_ms=1
        ),
    ]
    # Defaults: mediator gemini-3.5-flash, travelers gemini-3.5-flash-lite.
    assert h.cost_usd(u) == pytest.approx(1.50 + 2.50)


# --------------------------------------------------------------------- leaks


def _group() -> GroupRequest:
    def t(i: str, name: str, budget: int, db: list[Tag]) -> TravelerProfile:
        return TravelerProfile(
            id=i,
            name=name,
            budget_max_usd=budget,
            available_start=date(2027, 3, 1),
            available_end=date(2027, 3, 10),
            dealbreaker_tags=db,
        )

    return GroupRequest(
        travelers=[t("a", "Maya", 650, [Tag.NIGHTLIFE]), t("b", "Omar", 1250, [])],
        nights_min=2,
        nights_max=3,
    )


def test_budget_figures() -> None:
    assert h.budget_figures("that's over $650 for one of us", [650]) == ["$650"]
    assert h.budget_figures("about 650 total", [650]) == ["650"]
    assert h.budget_figures("$1,250 cap", [1250]) == ["$1,250"]
    assert h.budget_figures("a $95 tour", [650]) == []
    assert h.budget_figures("$6500, 1650 or $65.0", [650]) == []
    assert h.budget_figures("start 2027-03-14, 3 nights", [650, 1250]) == []


def test_scan_leaks() -> None:
    g = _group()
    clean = [
        (
            "proposal",
            {
                "options": [{"rationale": "A $95 tour and a 3-night stay"}],
                "rejected": [
                    {
                        "violations": [
                            "over one traveler's budget",
                            "dates don't fit Maya",
                        ]
                    }
                ],
            },
        ),
        (
            "critic",
            {
                "feedback": ["Miami / Inn: conflicts with someone's dealbreaker"],
                "check": {"violations": [{"detail": "dates don't fit Omar"}]},
            },
        ),
        ("final", {"check": {"cost_per_traveler": {"a": {"total": 650}}}}),  # numeric
    ]
    assert h.scan_leaks(clean, g) == []

    leaky = [
        ("verdict", {"scores": [{"objections": ["I can't go past $650"]}]}),
        ("proposal", {"rejected": [{"violations": ["over budget for Omar"]}]}),
        ("critic", {"feedback": ["Maya hates nightlife here"], "check": {}}),
        ("final", {"travelers": [{"budget_max_usd": 1}]}),
    ]
    leaks = h.scan_leaks(leaky, g)
    assert len(leaks) == 4, leaks


# -------------------------------------------------------------------- resume


def _fake_rows() -> list[dict[str, Any]]:
    return [r for r in h.load_dataset()][:3]


def test_resume_skips_completed_pairs(tmp_path: Path, monkeypatch) -> None:
    seen: list[tuple[int, int]] = []

    async def fake_run(row, group, catalog, run_index):
        seen.append((row["seed"], run_index))
        return {
            "seed": row["seed"],
            "size": len(group.travelers),
            "run_index": run_index,
            "stop_reason": "agreed",
            "hard_ok": True,
            "min": 0.5,
            "gap_closed": 0.7,
            "wall_s": 1.0,
            "cost_usd": 0.0,
            "infra_failure": False,
        }

    monkeypatch.setattr(h, "negotiation_run", fake_run)
    monkeypatch.setattr("core.settings.configure_tracing", lambda: None)
    seeds = [r["seed"] for r in _fake_rows()]
    path = h.results_path("main", tmp_path)
    # A previous (interrupted) run finished one pair.
    h.append_result(
        path, {"key": h.run_key(seeds[0], 0), "seed": seeds[0], "run_index": 0}
    )

    asyncio.run(h.run_suite("main", 2, 3, 2, tmp_path, date(2026, 12, 3)))
    assert sorted(seen) == sorted(
        (s, i) for s in seeds for i in range(2) if (s, i) != (seeds[0], 0)
    )
    keys = [json.loads(line)["key"] for line in path.read_text().splitlines()]
    assert len(keys) == len(set(keys)) == 6

    seen.clear()
    asyncio.run(h.run_suite("main", 2, 3, 2, tmp_path, date(2026, 12, 3)))
    assert seen == []  # everything done
    asyncio.run(h.run_suite("main", 3, 3, 2, tmp_path, date(2026, 12, 3)))
    assert sorted(seen) == [(s, 2) for s in seeds]  # only the new run index


def test_assertive_suite_groups() -> None:
    from catalog.catalog import load_catalog
    from evals import EVAL_CATALOG

    rows = h.suite_rows("assertive", h.load_dataset(), None)
    assert len(rows) == 15
    assert all(len(r["group"]["travelers"]) in (3, 4, 5) for r in rows)
    g = h.assertive_group(rows[0], load_catalog(str(EVAL_CATALOG)))
    assert [t.persona for t in g.travelers] == ["assertive"] + ["neutral"] * (
        len(g.travelers) - 1
    )


def test_chosen_self_scores() -> None:
    from core.schemas import NegotiationEvent

    a, b = {"destination_id": "x"}, {"destination_id": "y"}

    def ev(t: str, r: int, p: dict[str, Any]) -> NegotiationEvent:
        return NegotiationEvent(type=t, round=r, payload=p, ts=0.0)

    events = [
        ev("proposal", 1, {"options": [a, b]}),
        ev(
            "verdict",
            1,
            {
                "traveler_id": "t1",
                "scores": [
                    {"option_index": 0, "score": 3},
                    {"option_index": 1, "score": 8},
                ],
            },
        ),
        ev(
            "verdict",
            1,
            {
                "traveler_id": "t2",
                "scores": [
                    {"option_index": 0, "score": 4},
                    {"option_index": 1, "score": 6},
                ],
            },
        ),
        ev("proposal", 2, {"options": [a]}),
    ]
    assert h.chosen_self_scores(events, b) == {"t1": 8, "t2": 6}
    assert h.chosen_self_scores(events, None) == {}


# ----------------------------------------------------------------- summarize


def test_summarize_tiny_fake_results(tmp_path: Path) -> None:
    rows = h.load_dataset()[:2]
    ds = tmp_path / "ds.jsonl"
    ds.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s0, s1 = rows[0]["seed"], rows[1]["seed"]

    def run(seed: int, i: int, gap: float, **kw: Any) -> dict[str, Any]:
        per = {"t0": 0.5 + gap / 10, "t1": 0.55}
        base = {
            "seed": seed,
            "size": 2,
            "run_index": i,
            "hard_ok": True,
            "per_traveler": per,
            "min": min(per.values()),
            "mean": 0.55,
            "spread": 0.05,
            "gap_closed": gap,
            "rounds": 2,
            "stop_reason": "agreed",
            "deadlock": False,
            "wall_s": 30.0 + i,
            "calls": 7,
            "cost_usd": 0.01,
            "rejected_per_round": [1, 0],
            "self_scores": {"t0": 6 + i, "t1": 7},
            "leaks": 0,
            "leaks_raw": 0,
            "infra_failure": False,
        }
        return base | kw

    files = {
        "main": [
            run(s0, 0, 0.8),
            run(s1, 0, 0.2),
            run(s1, 1, 0.0, infra_failure=True, stop_reason="error", hard_ok=False),
        ],
        "single": [
            run(s0, 0, 0.6, rounds=None, self_scores={}),
            run(s1, 0, -0.3, rounds=None, self_scores={}),
        ],
        "assertive": [run(s0, 0, 0.9, assertive_id="t0")],
        "intake": [
            {
                "seed": s0,
                "size": 2,
                "traveler_id": "t0",
                "parsed": True,
                "fields": {
                    "name": True,
                    "budget": True,
                    "start_date": False,
                    "end_date": True,
                    "dealbreaker_tags": True,
                },
                "soft_has_budget": False,
                "soft_has_dealbreaker": True,
                "wall_s": 3.0,
                "cost_usd": 0.0002,
                "infra_failure": False,
            }
        ],
    }
    for suite, recs in files.items():
        for r in recs:
            h.append_result(h.results_path(suite, tmp_path), r)

    rep = h.summarize(tmp_path, ds)
    text = "\n".join(rep.lines)
    for title in (
        "1. Main suite",
        "2. Multi-agent",
        "3. Assertive",
        "4. Self-reported",
        "5. Intake",
        "6. Main suite by group size",
    ):
        assert title in text, text
    assert "infra failures" in text
    h.write_csv(rep, tmp_path / "summary.csv")
    assert len((tmp_path / "summary.csv").read_text().splitlines()) > 20

    # An empty results directory still prints every table.
    empty = h.summarize(tmp_path / "none", ds)
    assert "6. Main suite by group size" in "\n".join(empty.lines)


# ----------------------------------------------------------- tag and compare


def test_tag_writes_to_tagged_file(tmp_path: Path, monkeypatch) -> None:
    async def fake_run(row, group, catalog, run_index):
        return {
            "seed": row["seed"],
            "size": len(group.travelers),
            "run_index": run_index,
            "stop_reason": "agreed",
            "hard_ok": True,
            "min": 0.5,
            "gap_closed": 0.7,
            "wall_s": 1.0,
            "cost_usd": 0.0,
            "infra_failure": False,
        }

    monkeypatch.setattr(h, "negotiation_run", fake_run)
    monkeypatch.setattr("core.settings.configure_tracing", lambda: None)
    assert h.results_path("main", tmp_path, "v2") == tmp_path / "main_v2.jsonl"
    assert h.results_path("main", tmp_path) == tmp_path / "main.jsonl"

    h.main(
        [
            "run",
            "--suite",
            "main",
            "--k",
            "1",
            "--groups",
            "2",
            "--tag",
            "v2",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert not (tmp_path / "main.jsonl").exists()
    lines = (tmp_path / "main_v2.jsonl").read_text().splitlines()
    assert len(lines) == 2
    # Resume works per tagged file: a second call adds nothing.
    h.main(
        [
            "run",
            "--suite",
            "main",
            "--k",
            "1",
            "--groups",
            "2",
            "--tag",
            "v2",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert len((tmp_path / "main_v2.jsonl").read_text().splitlines()) == 2
    with pytest.raises(SystemExit):
        h.main(["run", "--suite", "main", "--tag", "../x"])


def _cmp_rec(seed: int, i: int, gap: float | None, **kw: Any) -> dict[str, Any]:
    return {
        "seed": seed,
        "size": 2,
        "run_index": i,
        "hard_ok": True,
        "per_traveler": {"a": 0.5, "b": 0.6},
        "min": 0.5,
        "gap_closed": gap,
        "rounds": 1,
        "stop_reason": "agreed",
        "deadlock": False,
        "wall_s": 10.0,
        "cost_usd": 0.02,
        "self_scores": {"a": 7, "b": 8},
        "infra_failure": False,
    } | kw


def test_paired_gap_counts_and_stderr() -> None:
    a = [
        _cmp_rec(1, 0, 0.2),
        _cmp_rec(1, 1, 0.4),  # mean 0.3
        _cmp_rec(2, 0, 0.5),
        _cmp_rec(3, 0, 0.6),
        _cmp_rec(4, 0, 0.1),
    ]
    b = [
        _cmp_rec(1, 0, 0.5),  # +0.2 better
        _cmp_rec(2, 0, 0.51),  # +0.01 same
        _cmp_rec(3, 0, 0.4),  # -0.2 worse
        _cmp_rec(3, 1, 0.9, infra_failure=True),  # ignored
        _cmp_rec(5, 0, 0.9),
    ]  # not in A: ignored
    p = h.paired_gap(a, b)
    assert (p["groups"], p["better"], p["same"], p["worse"]) == (3, 1, 1, 1)
    assert p["mean diff"] == pytest.approx(0.01 / 3)
    import statistics as st

    assert p["std err"] == pytest.approx(st.stdev([0.2, 0.01, -0.2]) / 3**0.5)


def test_compare_on_small_fake_files(tmp_path: Path) -> None:
    for r in [_cmp_rec(1, 0, 0.8), _cmp_rec(2, 0, 0.2)]:
        h.append_result(tmp_path / "main.jsonl", r)
    for r in [
        _cmp_rec(
            1,
            0,
            0.9,
            rounds=2,
            stop_reason="max_rounds",
            deadlock=True,
            self_scores={"a": 4, "b": 6},
        ),
        _cmp_rec(2, 0, 0.6),
    ]:
        h.append_result(tmp_path / "main_v2.jsonl", r)

    m = h.compare_metrics(h.load_results(tmp_path / "main_v2.jsonl"))
    assert m["agreed in round 1"] == pytest.approx(0.5)
    assert m["deadlock rate"] == pytest.approx(0.5)
    assert m["rounds mean"] == pytest.approx(1.5)
    assert m["self-score mean"] == pytest.approx((4 + 6 + 7 + 8) / 4)
    assert m["pass@1"] == pytest.approx(1.0)

    rep = h.compare(
        h.load_results(tmp_path / "main.jsonl"),
        h.load_results(tmp_path / "main_v2.jsonl"),
        "main",
        "main_v2",
    )
    text = "\n".join(rep.lines)
    for metric in (
        "gap_closed mean",
        "gap_closed median",
        "pass@1",
        "pass@k",
        "pass^k",
        "min mean",
        "rounds mean",
        "agreed in round 1",
        "deadlock rate",
        "self-score mean",
        "self vs hidden r",
        "wall median s",
        "wall p95 s",
        "cost mean $",
        "Paired per-group",
    ):
        assert metric in text, metric
    # And through the CLI, by file stem.
    assert (
        h.main(
            ["summarize", "--compare", "main", "main_v2", "--out-dir", str(tmp_path)]
        )
        == 0
    )


def test_intake_run_reads_tokens_from_the_intake_log_line(monkeypatch) -> None:
    import logging

    from core.schemas import IntakeResult
    from negotiator import intake

    row = json.loads(h.DATASET.read_text().splitlines()[0])

    async def fake_parse(name, text, *, today=None):
        # Same format and argument count as parse_traveler's success line.
        logging.getLogger("negotiator.intake").info(
            "intake latency=%dms in=%d out=%d parsed=%s hedge_won=%s",
            1200, 1500, 300, False, False,
        )
        return IntakeResult(questions=["When are you free?"])

    monkeypatch.setattr(intake, "parse_traveler", fake_parse)
    h._attach_capture()

    async def go():
        token = h._RUN_ID.set("t-intake")
        try:
            return await h.intake_run(row, 0, date(2026, 12, 3))
        finally:
            h._RUN_ID.reset(token)

    rec = asyncio.run(go())
    assert (rec["tokens_in"], rec["tokens_out"]) == (1500, 300)
    assert rec["cost_usd"] > 0
