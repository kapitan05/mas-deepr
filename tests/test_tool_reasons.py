"""Reasons written before tool calls, the date and the list of earlier calls,
through the real MAF agent loop (the model is a scripted httpx transport)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

from mas_deepr.agents.topology import build_pipeline, run_pipeline
from mas_deepr.config import ModelSpec, Settings
from mas_deepr.llm import factory
from mas_deepr.memory import ContextFoldingStrategy
from mas_deepr.telemetry import TelemetryTracker

REASON = "I still need the capital, Wikipedia should have it."


def _reply(content: str | None, call: str | None = None) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if call:
        function = {
            "name": "wikipedia_search",
            "arguments": json.dumps({"query": call}),
        }
        message["tool_calls"] = [{"id": call, "type": "function", "function": function}]
    choice = {
        "index": 0,
        "message": message,
        "finish_reason": "tool_calls" if call else "stop",
    }
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [choice],
        },
    )


async def test_reason_stays_in_history_but_not_in_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [
        _reply("1. first?\n2. second?"),
        _reply(f"{REASON}\n", call="capital of France"),
        _reply("Paris. https://en.wikipedia.org/wiki/Paris"),
        _reply(f"{REASON}\n", call="capital of Spain"),
        _reply("Madrid. https://en.wikipedia.org/wiki/Madrid"),
        _reply("FINAL ANSWER: Paris"),
    ]
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return script[len(seen) - 1]

    def fake_client(**_: object) -> AsyncOpenAI:
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(api_key="k", base_url="http://m/v1", http_client=http)

    monkeypatch.setattr(factory, "_build_async_client", fake_client)
    pipeline = build_pipeline(
        spec=ModelSpec(
            key="m",
            model_id="m",
            family="qwen3",
            self_hosted=True,
            supports_code_exec=False,
        ),
        settings=Settings(prompt_date="2026-12-16"),
        tracker=TelemetryTracker(tmp_path / "t.jsonl", run_id="r", phase="dev"),
    )

    class _Tools:
        async def __aenter__(self) -> "_Tools":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

    pipeline.mcp_client = _Tools()  # type: ignore[assignment]
    result = await run_pipeline(
        pipeline, "q", question_id="q1", memory=ContextFoldingStrategy()
    )

    assert result.findings[0] == "Paris. https://en.wikipedia.org/wiki/Paris"
    for body in seen:
        assert "Today's date is 2026-12-16." in str(body["messages"][0]["content"])
    # reason and call are one assistant message, without the trailing newline
    turn = seen[2]["messages"][2]
    assert turn["tool_calls"][0]["function"]["name"] == "wikipedia_search"
    assert turn["content"] in (REASON, [{"type": "text", "text": REASON}])
    # the second Browser sees what the first one searched
    second = str(seen[3]["messages"][1]["content"])
    assert "- wikipedia_search: capital of France" in second
