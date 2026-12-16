"""3-agent MAF pipeline: Manager -> Browser -> Synthesizer.

One shared SLM plays all three roles, distinguished by system-prompt
instructions loaded from the prompt registry -- this is the model GRPO will
later train as a single LoRA on role-tagged trajectories (see plan Phase 4).
The pipeline itself is a plain sequential orchestration over MAF ``Agent``
instances; swap this module for a ``FunctionalWorkflow`` graph later without
touching tools/, prompts/, or telemetry/.

Phase 3 adds an optional ``memory`` strategy (see ``memory/``) that wraps
this same body in a multi-pass loop and injects extra context at the
Manager/Browser prompts. ``memory=None`` (the default) preserves the
pre-Phase-3 single-pass behavior exactly -- see ``tests/test_memory.py``
for the regression contract.
"""

import asyncio
import contextlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, cast

from agent_framework import Agent, ChatOptions, FunctionTool
from openai.types.chat.chat_completion import Choice as OpenAIChoice

from mas_deepr.agents.context_budget import (
    ContextBudget,
    ContextBudgetMiddleware,
    ContextBudgetStats,
    chars_to_tokens,
    current_budget_stats,
    tokens_to_chars,
    truncate_middle,
)
from mas_deepr.agents.parsing import (
    LEAK_FALLBACK_FINDING,
    has_leaked_tool_call,
    parse_sub_questions,
    strip_leaked_tool_calls,
)
from mas_deepr.agents.tool_call_guard import (
    ToolCallGuardMiddleware,
    ToolGuardStats,
    current_tool_allowance,
    current_tool_guard_stats,
)
from mas_deepr.config import ModelSpec, Settings
from mas_deepr.llm import build_chat_client
from mas_deepr.llm.rate_limit import (
    NullTpmLimiter,
    TpmLimiter,
    build_tpm_limiter,
    estimate_tokens,
)
from mas_deepr.memory import MemoryStrategy, PassRecord, StatelessStrategy
from mas_deepr.memory.base import BranchTrajectory, MainThreadState
from mas_deepr.prompts import AnswerMode, load_prompt
from mas_deepr.prompts.registry import with_date
from mas_deepr.telemetry import TelemetryTracker, Timer, usage_from_response
from mas_deepr.telemetry.tracing import (
    agent_display,
    agent_inputs,
    agent_output,
    question_output,
    traced,
)
from mas_deepr.tools import (
    MCPToolClient,
    make_code_exec_tool,
    make_fetch_page_tool,
    make_pubmed_tool,
    make_semantic_scholar_tool,
    make_tavily_tool,
    make_web_search_tool,
    make_wikipedia_tool,
)
from mas_deepr.tools.tool_telemetry import current_question_id

logger = logging.getLogger(__name__)


@dataclass
class ResearchPipeline:
    """Bundle of the three role agents plus everything needed to run them."""

    manager: Agent
    browser: Agent
    synthesizer: Agent
    spec: ModelSpec
    tracker: TelemetryTracker
    # Optional long-form Synthesizer (no forced ``FINAL ANSWER:`` contract) used
    # when ``run_pipeline(..., answer_mode="long_form")`` is called; None
    # falls back to ``synthesizer`` for unit tests building ResearchPipeline
    # directly.
    synthesizer_long: Agent | None = None
    compressor: Agent | None = None
    # Proactive TPM pacing (llm/rate_limit.py) -- a NullTpmLimiter when
    # spec.tpm_limit is unset, so _run_agent never needs to branch on
    # whether one is active.
    tpm_limiter: "TpmLimiter | NullTpmLimiter" = field(
        default_factory=lambda: NullTpmLimiter()
    )
    # None for pipelines built without a real MCP client (unit tests
    # constructing ResearchPipeline directly with fake agents) -- when set,
    # run_pipeline holds one connection open for the whole run instead of
    # every tool call reconnecting (tools/mcp_client.py's module docstring).
    mcp_client: MCPToolClient | None = None
    # Tool-less Browser used only for the one-shot leak recovery retry (C1,
    # see _recover_leaked_finding). None (unit tests building
    # ResearchPipeline directly) means leaks are cleaned without a retry.
    browser_recovery: Agent | None = None
    # B1 token-budget guard (agents/context_budget.py). None (guard off via
    # Settings.context_guard=False, or unit tests building ResearchPipeline
    # directly) skips the finding/prefix caps in run_pipeline entirely --
    # byte-identical to the pre-B1 pipeline.
    context_budget: ContextBudget | None = None
    # What each role's model is actually given, kept so the stored GRPO
    # trajectory can record it (#8): the role's system prompt, and the
    # OpenAI-shaped tool schemas it is offered (None = no tools). Keyed by
    # the ``role=`` _run_agent is called with (or the agent's name, for
    # "synthesizer_long"). Empty (unit tests building
    # ResearchPipeline directly) records "" / None.
    role_instructions: dict[str, str] = field(default_factory=dict)
    role_tool_schemas: dict[str, list[dict[str, Any]] | None] = field(
        default_factory=dict
    )
    # Item 8: per-role output cap (max_tokens) sent on every call of that
    # role, and the sampling options of the active profile (temperature /
    # top_p / extra_body top_k for "eval"; {} for "train"). Empty = send
    # nothing, the pre-item-8 behavior (unit tests, hosted specs).
    role_max_tokens: dict[str, int] = field(default_factory=dict)
    sampling_options: dict[str, Any] = field(default_factory=dict)
    # Tool calls one question may spend across all Browsers of a pass
    # (Settings.max_tool_calls_total); None = only the per-Browser limit.
    max_tool_calls_total: int | None = None
    # Explicit sampling overrides (Settings.llm_temperature/top_p/seed),
    # laid over ``sampling_options`` on every agent call; they win when set.
    # Empty = only the profile above. GRPO rollouts pin them to None.
    sampling: dict[str, float | int] = field(default_factory=dict)


def sampling_options(settings: Settings) -> dict[str, float | int]:
    """Only the sampling options that are set; never sends a None."""
    options: dict[str, float | int | None] = {
        "temperature": settings.llm_temperature,
        "top_p": settings.llm_top_p,
        "seed": settings.llm_seed,
    }
    return {k: v for k, v in options.items() if v is not None}


@dataclass
class PipelineResult:
    question_id: str
    question: str
    sub_questions: list[str] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    final_answer: str = ""
    raw_findings: list[str] = field(default_factory=list)
    pass_records: list[PassRecord] = field(default_factory=list)
    memory_strategy: str = "stateless"
    answer_mode: AnswerMode = "short_form"
    # Real per-role message traces, one (role, AgentTurn) pair per actual
    # agent.run() call, in the exact order they happened -- a single
    # chronological list, not per-role lists, because a memory strategy can
    # run multiple passes (manager -> browser* -> synthesizer, repeated) and
    # only true call order lets a consumer reconstruct one honest trajectory
    # across passes. Only populated when run_pipeline(...,
    # capture_logprobs=True) is set -- see rl/rollout.py, the only consumer.
    role_turns: list[tuple[str, "AgentTurn"]] = field(default_factory=list)
    # C1 leak accounting: how many Browser/Synthesizer outputs contained raw
    # ``<tool_call>`` text, and how many of the Browser ones the tool-free
    # recovery retry turned into a clean answer. Findings/final_answer above
    # are always the *cleaned* text; role_turns keep the original tokens.
    leaked_tool_calls: int = 0
    leaks_recovered: int = 0
    # B1 guard counters for this question (None when the guard is off) --
    # see ContextBudgetStats. findings/final_answer above are what the
    # agents actually saw (capped); raw_findings stay the full Browser text.
    context_stats: ContextBudgetStats | None = None
    # Tool-call guard counters (agents/tool_call_guard.py): budget-exhausted
    # final turns sent without tools, and text-form calls turned into real
    # ones. Always set by run_pipeline.
    tool_guard_stats: ToolGuardStats | None = None


def build_pipeline(
    *,
    spec: ModelSpec,
    settings: Settings,
    tracker: TelemetryTracker,
    prefer_compiled: bool = False,
    trainable: bool = False,
) -> ResearchPipeline:
    """Construct the Manager/Browser/Synthesizer/Compressor agents for ``spec``.

    ``trainable=True`` (GRPO rollouts only, see ``rl/rollout.py``) swaps in
    ``rl.trainable_client.TrainableOpenAIChatCompletionClient`` so a pure
    tool-call turn's ``Choice`` survives instead of being discarded --
    lazily imported here so eval/baseline pipelines never pull in
    training-only code. False (default) is MAF's stock client, unchanged
    behavior for every non-GRPO caller.
    """
    if not spec.supports_native_tools:
        raise NotImplementedError(
            f"model {spec.key!r} can't do native function-calling; the Browser "
            "role needs the prompted-JSON-tools fallback (plan Stage G, not "
            "built yet). Pick a tool-calling model or implement the fallback."
        )
    client_kwargs: dict[str, Any] = {}
    if trainable:
        from mas_deepr.rl.trainable_client import TrainableOpenAIChatCompletionClient

        client_kwargs["client_cls"] = TrainableOpenAIChatCompletionClient
    client = build_chat_client(spec, settings, **client_kwargs)
    # The Browser gets its own client instance so its tool-call budget can
    # be enforced where MAF actually reads it: the client's
    # function_invocation_configuration. (Passing max_function_calls via
    # agent.run(function_invocation_kwargs=...) does NOT limit anything in
    # agent-framework 1.11 -- those kwargs are forwarded to the tools as
    # extra arguments; confirmed live, the loop ran to its default 40
    # iterations.) _run_agent re-applies the per-run value before each
    # Browser call.
    browser_client = build_chat_client(spec, settings, **client_kwargs)
    browser_client.function_invocation_configuration["max_function_calls"] = (
        settings.max_tool_calls_per_query
    )
    # Tool calls proxy through the MCP backend (mcp_backend/, run via
    # scripts/run_mcp_server.py) instead of calling providers in-process --
    # see docs/dr-tulu-agent-infra.md and the MCP-adoption plan.
    mcp_client = MCPToolClient(
        url=settings.mcp_server_url,
        transport=settings.mcp_transport,
        concurrency=settings.mcp_tool_concurrency,
        searxng_concurrency=settings.mcp_searxng_concurrency,
    )
    enabled_tools = settings.mcp_enabled_tools_set()

    # B1: one guard middleware shared by every role -- it only ever shortens
    # tool results, so on tool-less roles it just records request sizes.
    context_budget: ContextBudget | None = None
    guard_kwargs: dict[str, Any] = {}
    if settings.context_guard:
        context_budget = ContextBudget(
            window_tokens=spec.context_window_tokens or settings.context_window_tokens,
            headroom_tokens=settings.context_headroom_tokens,
            finding_max_tokens=settings.context_finding_max_tokens,
            prefix_max_tokens=settings.context_prefix_max_tokens,
        )
        guard_kwargs["middleware"] = [ContextBudgetMiddleware(context_budget)]
    # Tool-call guard (agents/tool_call_guard.py) on every role that has
    # tools, listed first so it removes tools on the budget-exhausted turn
    # before the budget guard estimates that request's size.
    tool_role_kwargs: dict[str, Any] = {
        "middleware": [
            ToolCallGuardMiddleware(
                single_tool_call_per_turn=spec.single_tool_call_per_turn,
                final_turn_keeps_tools=spec.final_turn_keeps_tools,
            ),
            *guard_kwargs.get("middleware", []),
        ]
    }

    today = settings.prompt_date
    if today == "today":
        today = date.today().isoformat()

    def dated(instructions: str) -> str:
        return with_date(instructions, today) if today else instructions

    # Loaded once and kept on the pipeline (role_instructions) so the stored
    # trajectory can show each call's real system prompt (#8b) -- built
    # exactly as the agents get them (dated, answer-mode/code-exec aware).
    # Keyed by role, plus "synthesizer_long" (that agent runs under
    # role="synthesizer"; _run_agent looks its prompt up by agent name).
    role_instructions = {
        "manager": dated(
            load_prompt("manager", prefer_compiled=prefer_compiled).instructions
        ),
        "browser": dated(
            load_prompt("browser", prefer_compiled=prefer_compiled).instructions
        ),
        "synthesizer": dated(
            load_prompt(
                "synthesizer",
                prefer_compiled=prefer_compiled,
                answer_mode="short_form",
                code_exec=spec.supports_code_exec,
            ).instructions
        ),
        "synthesizer_long": dated(
            load_prompt(
                "synthesizer",
                prefer_compiled=prefer_compiled,
                answer_mode="long_form",
                code_exec=spec.supports_code_exec,
            ).instructions
        ),
        "compressor": load_prompt("compressor", prefer_compiled=False).instructions,
    }
    role_instructions["browser_recovery"] = role_instructions["browser"]

    manager = Agent(
        client,
        instructions=role_instructions["manager"],
        name="manager",
        **guard_kwargs,
    )
    # Single gate for all 6 MCP tools -- settings.mcp_enabled_tools_set().
    # Uniform on purpose: previously web_search/fetch_page were hardcoded
    # on regardless of this set, academic tools used a separate bool, and
    # only Tavily actually respected the set -- three inconsistent
    # mechanisms for what should be one. Now every tool is a plain
    # (name, factory) pair checked against the same set, so e.g. dropping
    # "web_search" from MAS_MCP_ENABLED_TOOLS (keeping wikipedia_search,
    # fetch_page, semantic_scholar_search, pubmed_search) is enough for a
    # genuinely ban-risk-free run on Wikipedia-answerable benchmarks --
    # see the deployment checklist.
    tool_factories: list[tuple[str, Callable[[], FunctionTool]]] = [
        (
            "web_search",
            lambda: make_web_search_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                max_results=settings.search_max_results,
            ),
        ),
        (
            "fetch_page",
            lambda: make_fetch_page_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                timeout_s=settings.fetch_timeout_s,
                max_chars=settings.fetch_max_chars,
            ),
        ),
        (
            "wikipedia_search",
            lambda: make_wikipedia_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                max_results=settings.search_max_results,
            ),
        ),
        (
            "semantic_scholar_search",
            lambda: make_semantic_scholar_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                max_results=settings.search_max_results,
            ),
        ),
        (
            "pubmed_search",
            lambda: make_pubmed_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                max_results=settings.search_max_results,
            ),
        ),
        (
            "tavily_search",
            lambda: make_tavily_tool(
                mcp_client=mcp_client,
                tracker=tracker,
                max_results=settings.search_max_results,
            ),
        ),
    ]
    browser_tools = [
        factory() for name, factory in tool_factories if name in enabled_tools
    ]
    browser = Agent(
        browser_client,
        instructions=role_instructions["browser"],
        name="browser",
        tools=browser_tools,
        **tool_role_kwargs,
    )
    synth_tools = [make_code_exec_tool()] if spec.supports_code_exec else []
    synthesizer = Agent(
        client,
        instructions=role_instructions["synthesizer"],
        name="synthesizer",
        # Dropped, not just discouraged via prompt, for models that can't
        # reliably use it (ModelSpec.supports_code_exec) -- confirmed live
        # that offering it anyway produces malformed tool-call-shaped text
        # as the "final answer" instead of either a real tool call or a
        # real (if unverified) answer.
        tools=synth_tools,
        **tool_role_kwargs,
    )
    synthesizer_long = Agent(
        client,
        instructions=role_instructions["synthesizer_long"],
        name="synthesizer_long",
        tools=synth_tools,
        **tool_role_kwargs,
    )
    # Only used by memory strategies that need a compression call (e.g.
    # RE-TRAC); cheap to always build, since an unused Agent costs nothing
    # until ``.run()`` is actually called.
    compressor = Agent(
        client,
        instructions=role_instructions["compressor"],
        name="compressor",
        **guard_kwargs,
    )
    # Same Browser instructions, but no tools offered at all: the C1 recovery
    # retry (see _recover_leaked_finding) must produce an answer, and a
    # request with no tools in the chat template gives the model nothing to
    # try to call -- unlike MAF's own tool_choice="none" fallback, which
    # keeps the tools visible and is exactly where the leak comes from.
    browser_recovery = Agent(
        client,
        instructions=role_instructions["browser_recovery"],
        name="browser_recovery",
        **guard_kwargs,
    )
    return ResearchPipeline(
        manager=manager,
        browser=browser,
        synthesizer=synthesizer,
        synthesizer_long=synthesizer_long,
        spec=spec,
        tracker=tracker,
        compressor=compressor,
        tpm_limiter=build_tpm_limiter(spec.tpm_limit),
        mcp_client=mcp_client,
        browser_recovery=browser_recovery,
        context_budget=context_budget,
        role_instructions=role_instructions,
        role_max_tokens=_role_max_tokens(spec, settings),
        sampling_options=_sampling_options(spec, settings),
        role_tool_schemas={
            "manager": None,
            "browser": _tool_schemas(browser_tools),
            "synthesizer": _tool_schemas(synth_tools),
            "synthesizer_long": _tool_schemas(synth_tools),
            "compressor": None,
            "browser_recovery": None,
        },
        max_tool_calls_total=settings.max_tool_calls_total,
        sampling=sampling_options(settings),
    )


def _role_max_tokens(spec: ModelSpec, settings: Settings) -> dict[str, int]:
    """Per-role output caps (item 8a) -- vLLM endpoints only (self-hosted
    or ART checkpoints, ``ModelSpec.serves_vllm``): hosted
    reasoning models spend max_completion_tokens on hidden reasoning, so a
    512-token cap there would truncate the answer itself."""
    if not spec.serves_vllm:
        return {}
    return {
        "manager": settings.max_tokens_manager,
        "browser": settings.max_tokens_browser,
        "browser_recovery": settings.max_tokens_browser,
        "synthesizer": settings.max_tokens_synthesizer,
        "compressor": settings.max_tokens_compressor,
    }


def _sampling_options(spec: ModelSpec, settings: Settings) -> dict[str, Any]:
    """Request options of the sampling profile (item 8b).

    "train" sends nothing: vLLM's temperature 1.0, no top-p/top-k, so GRPO's
    sampled logprobs match the policy being trained. "eval" sends Qwen's
    recommended settings -- vLLM endpoints only: top_k is a vLLM extension
    (extra_body) hosted APIs may reject, and Qwen's values are not another
    vendor's model's recommended settings."""
    if settings.sampling_profile != "eval" or not spec.serves_vllm:
        return {}
    return {
        "temperature": settings.eval_temperature,
        "top_p": settings.eval_top_p,
        "extra_body": {"top_k": settings.eval_top_k},
    }


def _tool_schemas(tools: list[FunctionTool]) -> list[dict[str, Any]] | None:
    """OpenAI ``tools=[...]`` entries for ``tools`` -- the same
    ``FunctionTool.to_json_schema_spec()`` MAF's OpenAI chat client sends
    (agent_framework_openai ``_prepare_tools_for_openai``). None when the
    role has no tools, matching a request that sent none."""
    return [t.to_json_schema_spec() for t in tools] or None


@dataclass
class AgentTurn:
    """One ``agent.run()`` call's outcome: final text plus its full trajectory.

    ``messages`` are MAF ``Message`` objects, in the shape ``agent.run()``
    returns them -- only the newly generated turns (assistant + tool), never
    the input; ``role``/``instructions``/``prompt``/``tool_schemas`` record
    that input for ``rl/rollout.py::build_trajectory_from_result``.
    When the call was made with ``capture_logprobs=True``, an assistant
    message that produced text content carries the real OpenAI ``Choice``
    (with populated ``.logprobs``) as that content's ``raw_representation``
    -- see ``choice_from_message`` below. A pure tool-call turn (no text)
    carries one too *only* when the pipeline was built with
    ``build_pipeline(..., trainable=True)`` (GRPO rollouts,
    ``rl/rollout.py``) -- MAF's stock client discards that ``Choice`` for
    function-call content (``_parse_tool_calls_from_openai``); the
    training-only ``rl.trainable_client.TrainableOpenAIChatCompletionClient``
    preserves it instead (single tool call per turn only -- see that
    module's docstring for why parallel tool calls fall back to the stock,
    undiscovered-Choice behavior). Eval/baseline pipelines never set
    ``trainable=True``, so "which tool to call" stays untrained context
    there, unchanged from before.
    """

    text: str
    messages: list[object] = field(default_factory=list)
    # The call's INPUT (#8b) -- ``messages`` above is only what agent.run()
    # returned, never the system prompt or prompt it was given. Defaults
    # keep hand-built turns (tests) valid.
    role: str = ""
    instructions: str = ""
    prompt: str = ""
    tool_schemas: list[dict[str, Any]] | None = None
    # The reply stopped at its max_tokens cap (finish_reason == "length").
    truncated: bool = False


def choice_from_message(message: Any) -> OpenAIChoice | None:
    """Pull the real, logprob-bearing OpenAI ``Choice`` off a MAF assistant
    message, if one was captured (see ``AgentTurn`` docstring for when).

    Checks ``function_call`` content too, not just ``text`` -- with
    ``rl/trainable_client.py``'s GRPO-only client, a pure tool-call turn's
    ``Choice`` (single tool call, no accompanying text) is preserved there
    instead of discarded, so "which tool to call" is now trainable, not
    just "what to write". With MAF's stock client (eval/baseline runs),
    ``function_call`` content never carries a ``Choice``, so this check is
    a no-op there -- unchanged behavior for anything that isn't a GRPO
    rollout.
    """
    for content in getattr(message, "contents", None) or []:
        if getattr(content, "type", None) in ("text", "function_call"):
            raw = getattr(content, "raw_representation", None)
            if isinstance(raw, OpenAIChoice):
                return raw
    return None


def _answer_text(messages: list[object], fallback: str) -> str:
    """Text of the last assistant message. MAF's ``response.text`` joins all
    turns, so the reasons written before tool calls would end up in the answer.
    """
    for message in reversed(messages):
        if getattr(message, "role", None) == "assistant":
            return (getattr(message, "text", None) or "").strip()
    return fallback


@traced(
    "agent",
    kind="agent",
    display=agent_display,
    inputs=agent_inputs,
    output=agent_output,
)
async def _run_agent(
    pipeline: ResearchPipeline,
    agent: Agent,
    prompt: str,
    *,
    role: str,
    question_id: str,
    max_function_calls: int | None = None,
    memory_strategy: str | None = None,
    pass_index: int | None = None,
    capture_logprobs: bool = False,
) -> AgentTurn:
    if max_function_calls is not None:
        # The real budget (see build_pipeline): MAF reads it from the
        # client's function_invocation_configuration. Same value for every
        # call in a run, so setting it on the shared Browser client is
        # race-free across concurrent questions. Fake test agents have no
        # client -- skipped.
        config = getattr(
            getattr(agent, "client", None), "function_invocation_configuration", None
        )
        if isinstance(config, dict):
            config["max_function_calls"] = max_function_calls
    # Only requested for GRPO rollouts (rl/rollout.py) -- eval/baseline
    # callers never set this, so their inference cost/latency is unaffected.
    # extra_body={"return_token_ids": True} is a real vLLM OpenAI-compatible
    # extension (v0.10.2+, confirmed live 2026-09-28 against ART's own
    # error): without it, ART's serverless trainer rejects the trajectory
    # outright -- "Trainable Choice is missing vLLM prompt_token_ids/
    # token_ids. Use a vLLM endpoint with return_token_ids enabled." --
    # since it needs the exact tokens actually generated (not a
    # re-tokenization of the returned text, which can silently drift from
    # what was really sampled) to compute the training loss correctly.
    run_options = _run_options(pipeline, role=role, capture_logprobs=capture_logprobs)
    # Proactive TPM pacing -- reserves estimated token budget before the
    # call goes out, so most 429s never happen (vs. llm_max_retries, which
    # only reacts after one already did). A no-op when the spec has no
    # known tpm_limit. See llm/rate_limit.py.
    await pipeline.tpm_limiter.acquire(estimate_tokens(prompt))
    failure: Exception | None = None
    with Timer() as t:
        try:
            resp = await agent.run(prompt, options=run_options)
        except Exception as e:
            failure = e
    if failure is not None:
        logger.warning(
            "agent call failed role=%s question_id=%s latency_s=%.1f error=%s: %s",
            role,
            question_id,
            t.elapsed_s,
            type(failure).__name__,
            failure,
        )
        # Recorded after the Timer block: inside it elapsed_s was still 0,
        # so timeouts were invisible in telemetry (item 8e).
        pipeline.tracker.record(
            role=role,
            spec=pipeline.spec,
            input_tokens=0,
            output_tokens=0,
            latency_s=t.elapsed_s,
            question_id=question_id,
            error=f"{type(failure).__name__}: {failure}",
            memory_strategy=memory_strategy,
            pass_index=pass_index,
        )
        raise failure
    input_tokens, output_tokens = usage_from_response(resp)
    # Cut at its max_tokens cap: kept (GRPO trains it with the rollout's,
    # usually low, reward) and counted, so too-tight caps are visible.
    truncated = _finish_reason(resp) == "length"
    pipeline.tracker.record(
        role=role,
        spec=pipeline.spec,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=t.elapsed_s,
        question_id=question_id,
        memory_strategy=memory_strategy,
        pass_index=pass_index,
        truncated=truncated,
    )
    logger.debug(
        "agent call ok role=%s question_id=%s latency_s=%.2f tokens_in=%d "
        "tokens_out=%d",
        role,
        question_id,
        t.elapsed_s,
        input_tokens,
        output_tokens,
    )
    messages = list(getattr(resp, "messages", None) or [])
    # Recorded prompt/tool schemas: by agent name when the pipeline has an
    # entry for it (synthesizer_long runs under role="synthesizer"), else by
    # role.
    agent_name = getattr(agent, "name", None)
    key = agent_name if agent_name in pipeline.role_instructions else role
    return AgentTurn(
        text=_answer_text(messages, resp.text or ""),
        messages=messages,
        role=role,
        instructions=pipeline.role_instructions.get(key, ""),
        prompt=prompt,
        tool_schemas=pipeline.role_tool_schemas.get(key),
        truncated=truncated,
    )


def _run_options(
    pipeline: ResearchPipeline, *, role: str, capture_logprobs: bool
) -> ChatOptions | None:
    """Per-call options: the role's max_tokens cap and the sampling
    profile (item 8), overlaid with the explicit ``Settings.llm_*``
    overrides (``pipeline.sampling``; they win when set), merged with the
    GRPO-only logprobs/token-id request. ``extra_body`` is merged, not
    overwritten (top_k + return_token_ids). None when there is nothing to
    send."""
    options: dict[str, Any] = {
        k: v for k, v in pipeline.sampling_options.items() if k != "extra_body"
    }
    options.update(pipeline.sampling)
    extra_body: dict[str, Any] = dict(pipeline.sampling_options.get("extra_body", {}))
    max_tokens = pipeline.role_max_tokens.get(role)
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    if capture_logprobs:
        options["logprobs"] = True
        extra_body["return_token_ids"] = True
    if extra_body:
        options["extra_body"] = extra_body
    return cast(ChatOptions, options) if options else None


def _finish_reason(resp: object) -> str | None:
    """``resp.finish_reason`` as a plain string (MAF may hand back a
    ``FinishReason`` wrapper with ``.value``)."""
    reason = getattr(resp, "finish_reason", None)
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


# Caps on how much gathered tool output the recovery retry re-sends: each
# agent.run() is a fresh conversation, so the evidence has to travel in the
# prompt -- bounded so the retry itself can't overflow the context window.
_RECOVERY_EVIDENCE_PER_RESULT_CHARS = 3000
_RECOVERY_EVIDENCE_TOTAL_CHARS = 12000

_RECOVERY_INSTRUCTION = (
    "You have no tool calls left. Answer the sub-question now using only the "
    "evidence below, which you already gathered. Do not call or mention any "
    "tools. If the evidence is insufficient, say so briefly and give your best "
    "answer. List the source URLs you relied on."
)


def _collect_tool_evidence(messages: list[object]) -> str:
    """Concatenate the tool results a Browser call already gathered.

    Reads ``function_result`` contents off the turn's MAF messages (duck-
    typed via ``getattr``, so fake messages in tests work too), truncating
    each result and the total -- see the ``_RECOVERY_EVIDENCE_*`` caps.
    """
    chunks: list[str] = []
    total = 0
    for message in messages:
        for content in getattr(message, "contents", None) or []:
            if getattr(content, "type", None) != "function_result":
                continue
            result = getattr(content, "result", None)
            if not result:
                continue
            chunk = str(result)[:_RECOVERY_EVIDENCE_PER_RESULT_CHARS]
            if total + len(chunk) > _RECOVERY_EVIDENCE_TOTAL_CHARS:
                chunk = chunk[: max(0, _RECOVERY_EVIDENCE_TOTAL_CHARS - total)]
            if chunk:
                chunks.append(chunk)
                total += len(chunk)
            if total >= _RECOVERY_EVIDENCE_TOTAL_CHARS:
                return "\n\n---\n\n".join(chunks)
    return "\n\n---\n\n".join(chunks)


async def _recover_leaked_finding(
    pipeline: ResearchPipeline,
    *,
    sub_question: str,
    leaked_turn: AgentTurn,
    result: PipelineResult,
    question_id: str,
    memory_strategy: str,
    pass_index: int,
    capture_logprobs: bool,
) -> str:
    """Turn a Browser finding that contains raw ``<tool_call>`` text into a
    usable one (C1).

    1. One retry on ``pipeline.browser_recovery`` (same instructions, no
       tools offered) with the evidence the leaked call already gathered and
       an explicit "no tool calls left, answer now" instruction.
    2. If that's unavailable, fails, or leaks again: strip the markup from
       the original text (then from the retry's), and if nothing is left,
       return ``LEAK_FALLBACK_FINDING``.

    The retry is recorded as its own ``"browser_recovery"`` role in both
    telemetry and ``result.role_turns`` -- the original leaked turn stays in
    ``role_turns`` untouched, so a GRPO trajectory still contains exactly the
    tokens the policy generated.
    """
    result.leaked_tool_calls += 1
    logger.info(
        "browser output leaked raw tool-call text question_id=%s pass=%d",
        question_id,
        pass_index,
    )
    retry_text = ""
    if pipeline.browser_recovery is not None:
        evidence = _collect_tool_evidence(leaked_turn.messages)
        prompt = (
            f"{_RECOVERY_INSTRUCTION}\n\nSub-question: {sub_question}\n\n"
            f"Evidence gathered:\n{evidence or '(no tool results were captured)'}"
        )
        try:
            retry_turn = await _run_agent(
                pipeline,
                pipeline.browser_recovery,
                prompt,
                role="browser_recovery",
                question_id=question_id,
                memory_strategy=memory_strategy,
                pass_index=pass_index,
                capture_logprobs=capture_logprobs,
            )
        except Exception:
            # Already logged + recorded in telemetry by _run_agent; a failed
            # retry must not fail the whole question -- fall back to cleanup.
            retry_turn = None
        if retry_turn is not None:
            result.role_turns.append(("browser_recovery", retry_turn))
            retry_text = retry_turn.text
            if retry_text.strip() and not has_leaked_tool_call(retry_text):
                result.leaks_recovered += 1
                return retry_text
    return (
        strip_leaked_tool_calls(leaked_turn.text)
        or strip_leaked_tool_calls(retry_text)
        or LEAK_FALLBACK_FINDING
    )


# B1: share of the budget kept back for the Synthesizer's own system prompt
# (DSPy-compiled ones carry demos) when splitting the rest across findings.
_SYNTH_RESERVE_TOKENS = 6000


def _cap_prefix(
    prefix: str, budget: ContextBudget | None, stats: ContextBudgetStats | None
) -> str:
    """Cap a memory-strategy prefix (user-message text the guard middleware
    never touches) to ``budget.prefix_max_tokens``."""
    if budget is None or not prefix:
        return prefix
    max_chars = tokens_to_chars(budget.prefix_max_tokens)
    if len(prefix) <= max_chars:
        return prefix
    if stats is not None:
        stats.prefixes_capped += 1
    return truncate_middle(prefix, max_chars)


def _finding_cap_chars(budget: ContextBudget, question: str, n_findings: int) -> int:
    """Per-finding char cap: ``finding_max_tokens``, or less when that many
    findings plus the question wouldn't fit the Synthesizer's budget."""
    available = (
        budget.budget_tokens - _SYNTH_RESERVE_TOKENS - chars_to_tokens(len(question))
    )
    per_finding = available // max(1, n_findings)
    return tokens_to_chars(max(0, min(budget.finding_max_tokens, per_finding)))


def _tool_allowance(remaining: int | None, browsers_left: int, per_browser: int) -> int:
    """Tool calls the next Browser may make: an even share of what is left of
    the question's budget (unused calls roll over), at most ``per_browser``
    and at least 1 -- a Browser with no search could only answer from memory.
    """
    if remaining is None:
        return per_browser
    share = -(-remaining // max(browsers_left, 1))  # ceil
    return max(1, min(per_browser, share))


def _count_tool_calls(turn: AgentTurn) -> int:
    return sum(
        getattr(c, "type", None) == "function_call"
        for m in turn.messages
        for c in getattr(m, "contents", None) or []
    )


@traced(
    "question",
    kind="agent",
    root=True,
    display=lambda inputs: f"question: {inputs.get('question_id', '?')}",
    output=question_output,
)
async def run_pipeline(
    pipeline: ResearchPipeline,
    question: str,
    *,
    question_id: str,
    max_sub_queries: int = 4,
    max_tool_calls_per_query: int = 8,
    memory: MemoryStrategy | None = None,
    capture_logprobs: bool = False,
    answer_mode: AnswerMode = "short_form",
    parallel_browsers: bool = False,
) -> PipelineResult:
    """Run one question end-to-end through Manager -> Browser* -> Synthesizer.

    ``parallel_browsers=True`` runs the Browsers of one pass concurrently,
    only for the stateless strategy (folding needs them in order). Off by
    default: GRPO's token collector records turns in call order, and
    interleaved Browsers would mix their rows.

    ``memory=None`` runs exactly one pass with no extra injected context --
    byte-identical to the pre-Phase-3 pipeline. Passing a ``MemoryStrategy``
    wraps this same body in up to ``strategy.max_passes`` passes, injecting
    ``prepare_pass``/``prepare_branch`` text and calling
    ``fold_branch``/``finalize_pass`` at the corresponding points.

    ``capture_logprobs=True`` (only set by ``rl/rollout.py``) additionally
    requests logprobs on every role call (manager, browser, synthesizer,
    and -- if a memory strategy uses one -- compressor) and records each
    real ``AgentTurn`` onto ``result.role_turns``, for GRPO to train on
    instead of a fabricated (question, final_answer) pair. No effect on
    eval/baseline callers, which never set it.

    Holds ``pipeline.mcp_client`` open for this whole run (via
    ``AsyncExitStack``, skipped when ``None``) so every Browser tool call
    inside it reuses one connection instead of reconnecting per call --
    see ``tools/mcp_client.py``'s module docstring. Safe when multiple
    questions share one pipeline and run concurrently (evals/runner.py's
    ``asyncio.gather``): fastmcp's ``Client`` is an explicitly reentrant,
    reference-counted context manager, so overlapping ``run_pipeline``
    calls just keep one connection alive as long as any of them are
    still using it, each still bounded by ``MCPToolClient``'s own
    per-provider semaphores.
    """
    # Tool closures (built once per model in build_pipeline) are shared
    # across every concurrently-running question in evals/runner.py's
    # asyncio.gather -- a tool has no other way to know which question
    # invoked it. Each gather()ed coroutine gets its own copy of this
    # context, so concurrent questions don't collide; reset in `finally`
    # so the var doesn't leak into whatever reuses this task/thread next.
    token = current_question_id.set(question_id)
    budget = pipeline.context_budget
    stats = ContextBudgetStats() if budget is not None else None
    stats_token = current_budget_stats.set(stats)
    tool_stats = ToolGuardStats()
    tool_stats_token = current_tool_guard_stats.set(tool_stats)
    try:
        async with contextlib.AsyncExitStack() as stack:
            # Hold one MCP connection open for the whole run instead of
            # every tool call reconnecting (tools/mcp_client.py's module
            # docstring) -- None for pipelines built without a real MCP
            # client (unit tests with fake agents).
            if pipeline.mcp_client is not None:
                await stack.enter_async_context(pipeline.mcp_client)
            strategy: MemoryStrategy = memory or StatelessStrategy()
            result = PipelineResult(
                question_id=question_id,
                question=question,
                memory_strategy=strategy.name,
                answer_mode=answer_mode,
                context_stats=stats,
                tool_guard_stats=tool_stats,
            )
            main_thread = MainThreadState(question=question)
            prior_passes: list[PassRecord] = []

            async def _compress(prompt: str) -> str:
                if pipeline.compressor is None:
                    return ""
                turn = await _run_agent(
                    pipeline,
                    pipeline.compressor,
                    prompt,
                    role="compressor",
                    question_id=question_id,
                    memory_strategy=strategy.name,
                    capture_logprobs=capture_logprobs,
                )
                result.role_turns.append(("compressor", turn))
                return turn.text

            for pass_index in range(strategy.max_passes):
                pass_prefix = await strategy.prepare_pass(
                    question=question, prior_passes=prior_passes, pass_index=pass_index
                )
                pass_prefix = _cap_prefix(pass_prefix, budget, stats)
                manager_prompt = (
                    f"{pass_prefix}\n\n{question}" if pass_prefix else question
                )

                manager_turn = await _run_agent(
                    pipeline,
                    pipeline.manager,
                    manager_prompt,
                    role="manager",
                    question_id=question_id,
                    memory_strategy=strategy.name,
                    pass_index=pass_index,
                    capture_logprobs=capture_logprobs,
                )
                result.role_turns.append(("manager", manager_turn))
                manager_out = manager_turn.text

                sub_questions = parse_sub_questions(
                    manager_out, max_sub_queries=max_sub_queries
                )
                logger.debug(
                    "manager produced %d sub-questions question_id=%s pass=%d",
                    len(sub_questions),
                    question_id,
                    pass_index,
                )
                pass_findings: list[str] = []
                finding_cap_chars = (
                    _finding_cap_chars(budget, question, len(sub_questions))
                    if budget is not None
                    else None
                )

                async def _browse(
                    sub_q: str,
                    branch_prefix: str,
                    sink: PipelineResult,
                    pass_idx: int,
                    allowance: int,
                ) -> tuple[AgentTurn, str]:
                    browser_prompt = (
                        f"{branch_prefix}\n\n{sub_q}" if branch_prefix else sub_q
                    )
                    # Per-run limit, read by ToolCallGuardMiddleware. The
                    # client's max_function_calls is shared by concurrent
                    # questions, so it can only hold the constant ceiling.
                    allowance_token = current_tool_allowance.set(allowance)
                    try:
                        browser_turn = await _run_agent(
                            pipeline,
                            pipeline.browser,
                            browser_prompt,
                            role="browser",
                            question_id=question_id,
                            max_function_calls=max_tool_calls_per_query,
                            memory_strategy=strategy.name,
                            pass_index=pass_idx,
                            capture_logprobs=capture_logprobs,
                        )
                    finally:
                        current_tool_allowance.reset(allowance_token)
                    sink.role_turns.append(("browser", browser_turn))
                    raw_finding = browser_turn.text
                    if has_leaked_tool_call(raw_finding):
                        raw_finding = await _recover_leaked_finding(
                            pipeline,
                            sub_question=sub_q,
                            leaked_turn=browser_turn,
                            result=sink,
                            question_id=question_id,
                            memory_strategy=strategy.name,
                            pass_index=pass_idx,
                            capture_logprobs=capture_logprobs,
                        )
                    return browser_turn, raw_finding

                async def _collect(
                    sub_q: str,
                    browser_turn: AgentTurn,
                    raw_finding: str,
                    cap: int | None,
                    out: list[str],
                ) -> None:
                    main_thread.branches.append(
                        BranchTrajectory(
                            sub_question=sub_q,
                            raw_finding=raw_finding,
                            messages=browser_turn.messages,
                        )
                    )
                    result.raw_findings.append(raw_finding)

                    # B1b: what folding siblings and the Synthesizer see is
                    # capped; raw_findings/BranchTrajectory keep the full text.
                    finding = raw_finding
                    if cap is not None and len(finding) > cap:
                        finding = truncate_middle(finding, cap)
                        if stats is not None:
                            stats.findings_capped += 1

                    folded = await strategy.fold_branch(
                        sub_question=sub_q,
                        raw_finding=finding,
                        main_thread=main_thread,
                    )
                    out.append(folded)

                async def _prefix(sub_q: str) -> str:
                    branch_prefix = await strategy.prepare_branch(
                        sub_question=sub_q, main_thread=main_thread
                    )
                    return _cap_prefix(branch_prefix, budget, stats)

                remaining = pipeline.max_tool_calls_total
                n_browsers = len(sub_questions)
                if parallel_browsers and strategy.name == "stateless":
                    # Stateless Browsers never see each other's findings, so
                    # they can run at once. Each writes its turns into its
                    # own sink, merged in sub-question order, so role_turns
                    # and findings stay deterministic.
                    prefixes = [await _prefix(sq) for sq in sub_questions]
                    allowances: list[int] = []
                    for i in range(n_browsers):
                        allowance = _tool_allowance(
                            remaining, n_browsers - i, max_tool_calls_per_query
                        )
                        allowances.append(allowance)
                        if remaining is not None:
                            remaining = max(0, remaining - allowance)
                    sinks = [
                        PipelineResult(question_id=question_id, question=question)
                        for _ in sub_questions
                    ]
                    outs = await asyncio.gather(
                        *(
                            _browse(sq, pre, sink, pass_index, allowance)
                            for sq, pre, sink, allowance in zip(
                                sub_questions, prefixes, sinks, allowances, strict=True
                            )
                        )
                    )
                    for sq, sink, (turn, raw) in zip(
                        sub_questions, sinks, outs, strict=True
                    ):
                        result.role_turns.extend(sink.role_turns)
                        result.leaked_tool_calls += sink.leaked_tool_calls
                        result.leaks_recovered += sink.leaks_recovered
                        await _collect(sq, turn, raw, finding_cap_chars, pass_findings)
                else:
                    # Sequential: folding strategies feed earlier findings
                    # into later Browsers (prepare_branch after fold_branch).
                    for i, sub_q in enumerate(sub_questions):
                        turn, raw = await _browse(
                            sub_q,
                            await _prefix(sub_q),
                            result,
                            pass_index,
                            _tool_allowance(
                                remaining, n_browsers - i, max_tool_calls_per_query
                            ),
                        )
                        if remaining is not None:
                            remaining = max(0, remaining - _count_tool_calls(turn))
                        await _collect(
                            sub_q, turn, raw, finding_cap_chars, pass_findings
                        )

                synth_prompt = f"Original question: {question}\n\n" + "\n\n".join(
                    f"Sub-question: {sq}\nFindings: {f}"
                    for sq, f in zip(sub_questions, pass_findings, strict=True)
                )
                synth_agent = (
                    pipeline.synthesizer_long
                    if answer_mode == "long_form"
                    and pipeline.synthesizer_long is not None
                    else pipeline.synthesizer
                )
                synth_turn = await _run_agent(
                    pipeline,
                    synth_agent,
                    synth_prompt,
                    role="synthesizer",
                    question_id=question_id,
                    memory_strategy=strategy.name,
                    pass_index=pass_index,
                    capture_logprobs=capture_logprobs,
                )
                result.role_turns.append(("synthesizer", synth_turn))
                final_answer = synth_turn.text
                if has_leaked_tool_call(final_answer):
                    # No retry here (the Synthesizer's only tool is optional
                    # code exec) -- clean the markup so graders never score
                    # raw tool-call text; role_turns keeps the original.
                    result.leaked_tool_calls += 1
                    logger.info(
                        "synthesizer output leaked raw tool-call text "
                        "question_id=%s pass=%d",
                        question_id,
                        pass_index,
                    )
                    final_answer = strip_leaked_tool_calls(final_answer)

                pass_record = await strategy.finalize_pass(
                    final_answer=final_answer,
                    sub_questions=sub_questions,
                    findings=pass_findings,
                    main_thread=main_thread,
                    pass_index=pass_index,
                    compress=_compress,
                )
                pass_record.pass_index = pass_index
                prior_passes.append(pass_record)

                result.sub_questions = sub_questions
                result.findings = pass_findings
                result.final_answer = final_answer

                converged = getattr(strategy, "converged", None)
                if converged is not None and converged(prior_passes):
                    logger.debug(
                        "memory strategy converged question_id=%s pass=%d",
                        question_id,
                        pass_index,
                    )
                    break

            result.pass_records = prior_passes
            return result
    finally:
        current_tool_guard_stats.reset(tool_stats_token)
        current_budget_stats.reset(stats_token)
        current_question_id.reset(token)
