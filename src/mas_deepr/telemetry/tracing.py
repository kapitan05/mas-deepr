"""Opt-in W&B Weave tracing of pipeline runs.

One trace per sampled question::

    question                      run_pipeline (root, sampled)
      agent: manager|browser|...  _run_agent
        openai chat call          Weave's OpenAI autopatch (prompt, reply, tokens)
        tool: <name>              MCPToolClient.call (args, result, latency)

Off by default: ``@traced`` functions run unchanged and ``weave`` is never
imported until ``init_tracing`` is called with ``WANDB_API_KEY`` set and a
sample rate > 0. Weave samples root calls only, so trace volume is
``sample_rate`` x the run.

Turning tracing on also enables agent-framework's span content
(``enable_instrumentation(enable_sensitive_data=True)``), so its
``chat``/``execute_tool`` spans show messages, not just token counts.

Privacy: unlike ``wandb_sink`` (aggregates only), traces contain question
text, prompts, tool results and outputs. Use only on public benchmark data.
The JSONL ledger (``tracker.py``) stays the canonical record; any tracing
failure is logged and ignored.

    pip install 'mas-deepr[obs]'
"""

import functools
import logging
import os
from collections.abc import Callable, Coroutine
from typing import Any, ParamSpec, TypeVar

logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")
Inputs = dict[str, Any]
AsyncFn = Callable[P, Coroutine[Any, Any, R]]

MAX_TEXT = 20_000  # chars kept per traced text field
_SECRET_KEYS = frozenset({"api_key", "self", "pipeline", "agent", "memory"})


class _State:
    def __init__(self, weave: Any, sample_rate: float) -> None:
        self.weave = weave
        self.sample_rate = sample_rate


_state: _State | None = None


def clip(value: object) -> object:
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return value[:MAX_TEXT] + f"... [{len(value) - MAX_TEXT} chars clipped]"
    return value


def clean_inputs(inputs: Inputs) -> Inputs:
    """Drop objects and credentials; clip long text."""
    return {k: clip(v) for k, v in inputs.items() if k not in _SECRET_KEYS}


def sample_rate_from_env(default: float = 0.0) -> float:
    """``MAS_TRACE_SAMPLE`` (or legacy ``OBS_TRACE_SAMPLE``), clamped to [0, 1]."""
    raw = os.environ.get("MAS_TRACE_SAMPLE") or os.environ.get("OBS_TRACE_SAMPLE")
    try:
        rate = float(raw) if raw else default
    except ValueError:
        return 0.0
    return min(max(rate, 0.0), 1.0)


def tracing_enabled() -> bool:
    return _state is not None


def init_tracing(project: str, *, sample_rate: float | None = None) -> bool:
    """Start Weave for ``project``. Returns True if tracing is on."""
    global _state
    rate = sample_rate_from_env() if sample_rate is None else sample_rate
    if rate <= 0 or not os.environ.get("WANDB_API_KEY"):
        logger.info("tracing off (sample=%s)", rate)
        return False
    try:
        import weave

        weave.init(project, settings={"print_call_link": False})
    except Exception as exc:
        logger.warning("tracing init failed (%s); continuing without", exc)
        return False
    _show_agent_content()
    _state = _State(weave, rate)
    logger.info("tracing on: project=%s sample=%.3f", project, rate)
    return True


def _show_agent_content() -> None:
    """agent-framework's own OTel spans (invoke_agent / chat / execute_tool,
    shown in Weave's trace tree) carry only token counts unless "sensitive
    data" is on; turn it on so prompts, replies and tool args/results are
    visible. Tracing is already opt-in and public-data only (module doc)."""
    try:
        from agent_framework.observability import enable_instrumentation

        enable_instrumentation(enable_sensitive_data=True)
    except Exception as exc:
        logger.warning("agent-framework span content stays hidden (%s)", exc)


def stop_tracing() -> None:
    """Turn tracing off (tests, or end of a traced section)."""
    global _state
    _state = None


def traced(
    name: str,
    *,
    kind: str,
    root: bool = False,
    display: Callable[[Inputs], str] | None = None,
    inputs: Callable[[Inputs], Inputs] = clean_inputs,
    output: Callable[[Any], Any] = clip,
) -> Callable[[AsyncFn[P, R]], AsyncFn[P, R]]:
    """Trace an async function as a Weave op when tracing is on.

    ``root=True`` marks the sampled root (one per question). The Weave op is
    built lazily on the first traced call, so the import cost and behaviour
    with tracing off are zero.
    """

    def decorate(fn: AsyncFn[P, R]) -> AsyncFn[P, R]:
        ops: dict[int, Callable[..., Coroutine[Any, Any, R]]] = {}

        def build(state: _State) -> Callable[..., Coroutine[Any, Any, R]]:
            extra: Inputs = {}
            if root:
                extra["tracing_sample_rate"] = state.sample_rate
            if display is not None:
                show = display
                extra["call_display_name"] = lambda call: show(call.inputs)
            op: Callable[..., Coroutine[Any, Any, R]] = state.weave.op(
                fn,
                name=name,
                kind=kind,
                postprocess_inputs=inputs,
                postprocess_output=output,
                **extra,
            )
            return op

        @functools.wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            state = _state
            if state is None:
                return await fn(*args, **kwargs)
            try:
                op = ops.get(id(state)) or ops.setdefault(id(state), build(state))
            except Exception as exc:
                logger.warning("tracing %s failed (%s); untraced", name, exc)
                return await fn(*args, **kwargs)
            return await op(*args, **kwargs)

        return wrapper

    return decorate


# Role / tool display and output shaping for the pipeline's own ops.


def agent_inputs(inputs: Inputs) -> Inputs:
    keep = ("role", "question_id", "prompt", "max_function_calls", "pass_index")
    return {k: clip(inputs[k]) for k in keep if k in inputs}


def agent_output(output: Any) -> Any:
    text = getattr(output, "text", None)
    if text is None:
        return output
    return {"text": clip(text), "n_messages": len(getattr(output, "messages", []))}


def question_output(output: Any) -> Any:
    if not hasattr(output, "final_answer"):
        return output
    return {
        "final_answer": clip(output.final_answer),
        "sub_questions": list(getattr(output, "sub_questions", [])),
        "n_findings": len(getattr(output, "findings", [])),
    }


def agent_display(inputs: Inputs) -> str:
    return f"agent: {inputs.get('role', '?')}"


def tool_display(inputs: Inputs) -> str:
    return f"tool: {inputs.get('tool_name', '?')}"
