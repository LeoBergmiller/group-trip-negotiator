"""configure_tracing and the Langfuse wrapper, without network calls."""

import asyncio
import dataclasses
import logging

import pytest

import core.settings as cs
from observability import tracing


def test_litellm_route() -> None:
    assert cs.litellm_route("vertex_ai/gemini-3.5-flash") == ("gemini-3.5-flash", "vertex_ai")
    assert cs.litellm_route("gemini-3.5-flash") == ("gemini-3.5-flash", None)


def test_missing_keys_warns_and_keeps_tracing_disabled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls = []
    monkeypatch.setattr(cs, "set_tracing_disabled", calls.append)
    monkeypatch.setattr(tracing, "init_langfuse", lambda **k: pytest.fail("no keys"))
    s = dataclasses.replace(cs.settings, langfuse_configured=False, tracing_enabled=False)
    with caplog.at_level(logging.WARNING):
        cs.configure_tracing(s)
    assert calls == [True]
    assert sum("Langfuse tracing is off" in r.message for r in caplog.records) == 1


def test_keys_enable_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    calls, inits = [], []
    monkeypatch.setattr(cs, "set_tracing_disabled", calls.append)
    monkeypatch.setattr(tracing, "init_langfuse", lambda **k: inits.append(k))
    s = dataclasses.replace(cs.settings, langfuse_configured=True, release="rev-7")
    cs.configure_tracing(s)
    assert calls == [False] and inits == [{"release": "rev-7"}]


def test_negotiation_trace_is_noop_without_langfuse() -> None:
    assert not tracing.enabled()

    async def go():
        async with tracing.negotiation_trace("easy") as t:
            t.set_output({"x": 1})
            return t.url

    assert asyncio.run(go()) is None
