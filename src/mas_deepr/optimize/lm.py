"""DSPy LM factory -- mirrors llm/factory.py's self-hosted vs. frontier split.

Kept separate from ``mas_deepr.llm`` because it returns a ``dspy.LM``
(litellm-backed) rather than a MAF chat client; the two frameworks talk to
the same endpoints through different client types.

Every LM is built with ``model_type="chat"`` (``/v1/chat/completions``).
DSPy 3.2.1 (uv.lock) defaults to that, but DSPy 3.5's default ``"auto"``
sends ``openai/`` models to the Responses API (``/v1/responses``). vLLM
0.25 rejects that request whenever it carries few-shot demos (assistant
turns without the item ``id``/``status`` the Responses API requires), so on
the GPU VM -- whose ``uv pip install`` had picked up DSPy 3.5 -- every
MIPROv2 trial with a few-shot set failed and scored 0 (2026-11-29). The
explicit setting keeps the same endpoint whichever DSPy is installed.
"""

import uuid

import dspy

from mas_deepr.config import ModelSpec, Settings


def build_dspy_lm(spec: ModelSpec, settings: Settings) -> dspy.LM:
    """Return a DSPy LM for ``spec``.

    Confirmed live 2026-09-26 (first-ever ``compile_dspy.py`` run against a
    non-self-hosted spec, ``qwen3-14b-instruct-wandb``): the frontier
    branch here was missing BOTH the ``openai/`` provider prefix litellm
    requires for a custom model string (bare ``spec.model_id`` raised
    ``litellm.BadRequestError: LLM Provider NOT provided``) AND
    ``spec.api_base_url``/``spec.api_key_env`` -- it silently used the
    *judge's* endpoint/key for every frontier spec instead of the model's
    own, the exact bug class already fixed in ``llm/factory.py::
    build_chat_client`` (GEMINI_API_KEY unset -> OPENAI_API_KEY sent to
    Google) but never mirrored here since no prior compile run had ever
    exercised this branch.
    """
    if spec.self_hosted:
        return dspy.LM(
            f"openai/{spec.model_id}",
            model_type="chat",
            api_base=settings.slm_base_url,
            api_key=settings.slm_api_key,
        )

    if spec.api_key_env is not None:
        api_key = spec.resolved_api_key()
        if not api_key:
            raise ValueError(
                f"Model {spec.key!r} needs {spec.api_key_env} set in the "
                f"environment, but it's empty/unset. A key only present in "
                f".env is not enough unless something has loaded .env into "
                f"the process environment -- see docs/running-phase-1.md."
            )
    else:
        api_key = settings.judge_api_key

    base_url = spec.api_base_url or settings.judge_base_url
    return dspy.LM(
        f"openai/{spec.model_id}",
        model_type="chat",
        api_base=base_url,
        api_key=api_key,
    )


def preflight_check(lm: dspy.LM) -> None:
    """One real call shaped like a few-shot prompt -- a user turn, an
    assistant turn, a user turn -- before hours of compiling.

    A request the endpoint rejects otherwise only shows up as MIPROv2
    trials scoring 0 (see the module docstring). This checks the transport
    only, not the reply's format, so a weak model can't fail it. The nonce
    keeps DSPy's on-disk cache from answering instead of the endpoint."""
    nonce = uuid.uuid4().hex[:8]
    messages = [
        {"role": "user", "content": f"Reply with the word OK. ({nonce})"},
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": f"Reply with the word OK again. ({nonce})"},
    ]
    try:
        lm(messages=messages)
    except Exception as exc:
        raise RuntimeError(
            f"DSPy preflight call to {lm.model} failed, so MIPROv2 would "
            f"fail on every few-shot trial -- fix this before compiling: {exc}"
        ) from exc
