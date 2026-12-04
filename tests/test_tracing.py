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


class _FakeSpan:
    def __init__(self) -> None:
        self.public = False

    def set_trace_as_public(self) -> None:
        self.public = True

    def update(self, **kw) -> None:
        pass


class _FakeClient:
    def __init__(self) -> None:
        self.span = _FakeSpan()

    def start_as_current_observation(self, **kw):
        from contextlib import nullcontext

        return nullcontext(self.span)

    def get_current_trace_id(self) -> None:
        return None


@pytest.mark.parametrize("public", [False, True])
def test_trace_is_public_only_when_asked(monkeypatch: pytest.MonkeyPatch, public: bool) -> None:
    from contextlib import nullcontext

    import langfuse

    fake = _FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    monkeypatch.setattr(langfuse, "propagate_attributes", lambda **kw: nullcontext())

    async def go():
        async with tracing.negotiation_trace(None if not public else "easy", public=public):
            pass

    asyncio.run(go())
    assert fake.span.public is public


def test_flush_before_response_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class Client:
        def flush(self) -> None:
            calls.append("flush")

    asyncio.run(tracing.flush_before_response_ends())  # Langfuse off: no-op
    monkeypatch.setattr(tracing, "_client", Client())
    asyncio.run(tracing.flush_before_response_ends())
    assert calls == ["flush"]

    class Broken:
        def flush(self) -> None:
            raise RuntimeError("network down")

    monkeypatch.setattr(tracing, "_client", Broken())
    asyncio.run(tracing.flush_before_response_ends())  # never raises
