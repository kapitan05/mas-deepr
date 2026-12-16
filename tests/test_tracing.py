"""``telemetry/tracing.py``: off = passthrough, on = Weave ops with the right
names, sample rate on the root only, credentials dropped. A fake ``weave``
module stands in for the real one (no network)."""

import asyncio
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from mas_deepr.telemetry import tracing


class _FakeWeave(types.ModuleType):
    def __init__(self) -> None:
        super().__init__("weave")
        self.inits: list[str] = []
        self.ops: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def init(self, project: str, **_: Any) -> None:
        self.inits.append(project)

    def op(self, fn: Callable[..., Any], **opts: Any) -> Callable[..., Any]:
        self.ops.append(opts)

        async def run(*args: Any, **kwargs: Any) -> Any:
            names = fn.__code__.co_varnames[: fn.__code__.co_argcount]
            bound = dict(zip(names, args, strict=False)) | kwargs
            self.calls.append((opts["name"], opts["postprocess_inputs"](bound)))
            return await fn(*args, **kwargs)

        return run


@pytest.fixture
def fake_weave(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeWeave]:
    weave = _FakeWeave()
    monkeypatch.setitem(sys.modules, "weave", weave)
    monkeypatch.setenv("WANDB_API_KEY", "test")
    yield weave
    tracing.stop_tracing()


@tracing.traced("tool", kind="tool", display=tracing.tool_display)
async def _tool(tool_name: str, api_key: str = "secret") -> str:
    return f"result of {tool_name}"


@tracing.traced("question", kind="agent", root=True)
async def _question(question: str) -> str:
    return await _tool("wikipedia_search")


def test_off_without_key_is_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert not tracing.init_tracing("p", sample_rate=1.0)
    assert asyncio.run(_question("q")) == "result of wikipedia_search"
    assert not tracing.tracing_enabled()


def test_off_with_zero_rate(fake_weave: _FakeWeave) -> None:
    assert not tracing.init_tracing("p", sample_rate=0.0)
    asyncio.run(_question("q"))
    assert fake_weave.inits == [] and fake_weave.calls == []


def test_on_traces_nested_ops(fake_weave: _FakeWeave) -> None:
    assert tracing.init_tracing("proj", sample_rate=0.25)
    assert asyncio.run(_question("q")) == "result of wikipedia_search"
    assert fake_weave.inits == ["proj"]
    assert [name for name, _ in fake_weave.calls] == ["question", "tool"]
    root, tool = fake_weave.ops
    assert root["tracing_sample_rate"] == 0.25
    assert "tracing_sample_rate" not in tool
    assert "api_key" not in fake_weave.calls[1][1]  # credentials never traced


def test_display_names(fake_weave: _FakeWeave) -> None:
    tracing.init_tracing("proj", sample_rate=1.0)
    asyncio.run(_tool("fetch_page"))
    call = types.SimpleNamespace(inputs={"tool_name": "fetch_page"})
    assert fake_weave.ops[0]["call_display_name"](call) == "tool: fetch_page"


def test_op_build_failure_falls_back(fake_weave: _FakeWeave) -> None:
    def broken(*_: Any, **__: Any) -> None:
        raise RuntimeError("weave broke")

    fake_weave.op = broken  # type: ignore[assignment, method-assign]
    tracing.init_tracing("proj", sample_rate=1.0)
    assert asyncio.run(_tool("x")) == "result of x"


def test_clip_and_sample_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clipped = tracing.clip("a" * (tracing.MAX_TEXT + 5))
    assert isinstance(clipped, str) and clipped.endswith("[5 chars clipped]")
    monkeypatch.setenv("MAS_TRACE_SAMPLE", "2")
    assert tracing.sample_rate_from_env() == 1.0
    monkeypatch.setenv("MAS_TRACE_SAMPLE", "x")
    assert tracing.sample_rate_from_env() == 0.0


def test_init_enables_agent_framework_content(fake_weave: _FakeWeave) -> None:
    from agent_framework.observability import OBSERVABILITY_SETTINGS

    old = OBSERVABILITY_SETTINGS.enable_sensitive_data
    try:
        tracing.init_tracing("proj", sample_rate=1.0)
        assert OBSERVABILITY_SETTINGS.SENSITIVE_DATA_ENABLED
    finally:
        OBSERVABILITY_SETTINGS.enable_sensitive_data = old
