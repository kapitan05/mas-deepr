import dspy
import pytest

from mas_deepr.config import Settings
from mas_deepr.config.models import ModelSpec
from mas_deepr.optimize.lm import build_dspy_lm, preflight_check


def test_build_dspy_lm_self_hosted_uses_slm_base_url() -> None:
    settings = Settings(slm_base_url="http://localhost:9000/v1", slm_api_key="k")
    spec = ModelSpec(
        key="m", model_id="Qwen/Qwen3-8B", family="qwen3", self_hosted=True
    )

    lm = build_dspy_lm(spec, settings)

    assert isinstance(lm, dspy.LM)
    assert lm.model == "openai/Qwen/Qwen3-8B"
    assert lm.kwargs.get("api_base") == "http://localhost:9000/v1"


def test_build_dspy_lm_frontier_no_own_key_falls_back_to_judge_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """gpt-5-mini-shaped spec: no api_key_env/api_base_url of its own -> by
    design, uses the judge's settings (see llm/factory.py's identical
    fallback).

    judge_api_key's validation_alias="OPENAI_API_KEY" means a real
    OPENAI_API_KEY in the environment otherwise wins over the explicit
    kwarg below (the same pydantic-settings gotcha documented in
    test_mcp_web_search_fallback.py) -- delenv + _env_file=None isolate it.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        judge_base_url="http://judge.example/v1",
        OPENAI_API_KEY="j",  # judge_api_key's validation_alias, not its own name
    )
    spec = ModelSpec(
        key="gpt-5-mini", model_id="gpt-5-mini", family="frontier", self_hosted=False
    )

    lm = build_dspy_lm(spec, settings)

    # Regression test: litellm needs an explicit provider prefix for a bare
    # model string -- confirmed live, "LLM Provider NOT provided" without it.
    assert lm.model == "openai/gpt-5-mini"
    assert lm.kwargs.get("api_base") == "http://judge.example/v1"
    assert lm.kwargs.get("api_key") == "j"


def test_build_dspy_lm_frontier_with_own_key_uses_its_own_endpoint_not_judges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for a real, confirmed bug: a spec declaring its own
    api_key_env/api_base_url (e.g. qwen3-14b-instruct-wandb, W&B Inference)
    used to be silently routed to the JUDGE's endpoint/key instead of its
    own -- same bug class already fixed in llm/factory.py::build_chat_client,
    just never mirrored here until compile_dspy.py was first run against a
    non-self-hosted spec."""
    monkeypatch.setenv("WANDB_API_KEY", "wb-real-key")
    settings = Settings(judge_base_url="http://judge.example/v1", judge_api_key="j")
    spec = ModelSpec(
        key="qwen3-14b-instruct-wandb",
        model_id="OpenPipe/Qwen3-14B-Instruct",
        family="frontier",
        self_hosted=False,
        api_base_url="https://api.inference.wandb.ai/v1",
        api_key_env="WANDB_API_KEY",
    )

    lm = build_dspy_lm(spec, settings)

    assert lm.model == "openai/OpenPipe/Qwen3-14B-Instruct"
    assert lm.kwargs.get("api_base") == "https://api.inference.wandb.ai/v1"
    assert lm.kwargs.get("api_key") == "wb-real-key"


def test_build_dspy_lm_missing_declared_key_fails_loudly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both delenv AND _env_file=None are needed to truly isolate this from
    # the real .env, which does have WANDB_API_KEY set -- see
    # test_mcp_web_search_fallback.py's identical caveat.
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    spec = ModelSpec(
        key="qwen3-14b-instruct-wandb",
        model_id="OpenPipe/Qwen3-14B-Instruct",
        family="frontier",
        self_hosted=False,
        api_base_url="https://api.inference.wandb.ai/v1",
        api_key_env="WANDB_API_KEY",
    )

    with pytest.raises(ValueError, match="WANDB_API_KEY"):
        build_dspy_lm(spec, settings)


def test_build_dspy_lm_always_uses_chat_completions() -> None:
    """DSPy 3.5 defaults to "auto" (Responses API for openai/ models), which
    vLLM rejects for few-shot prompts -- see optimize/lm.py's docstring."""
    settings = Settings(slm_base_url="http://localhost:9000/v1", slm_api_key="k")
    for self_hosted in (True, False):
        spec = ModelSpec(
            key="m",
            model_id="qwen4b-s4-rubrics-v4@100",
            family="qwen3",
            self_hosted=self_hosted,
            api_base_url=None if self_hosted else "http://127.0.0.1:8000/v1",
            api_key_env=None if self_hosted else "MAS_TEST_CHECKPOINT_KEY",
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("MAS_TEST_CHECKPOINT_KEY", "EMPTY")
            lm = build_dspy_lm(spec, settings)
        assert lm.model_type == "chat"


class _FakeLM:
    model = "openai/fake@0"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[list[dict[str, str]]] = []

    def __call__(self, *, messages: list[dict[str, str]]) -> list[str]:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return ["OK"]


def test_preflight_sends_a_few_shot_shaped_request() -> None:
    lm = _FakeLM()
    preflight_check(lm)
    [messages] = lm.calls
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]


def test_preflight_failure_stops_the_compile() -> None:
    lm = _FakeLM(error=ValueError("400 Input should be a valid string"))
    with pytest.raises(RuntimeError, match="preflight call to openai/fake@0 failed"):
        preflight_check(lm)


def test_preflight_requests_are_never_cache_hits() -> None:
    lm = _FakeLM()
    preflight_check(lm)
    preflight_check(lm)
    assert lm.calls[0][0]["content"] != lm.calls[1][0]["content"]
