"""The agent loop: the orchestrator.

One bounded loop: call the model with the visible tool schemas → if it emits
tool_calls, dispatch each and append the results → repeat until the model stops
(``finish_reason == "stop"``) or a backstop (round / wall-clock cap) trips.
Every exit funnels through :meth:`Agent._build_result` → one trajectory dict.

Native tool calling: the provider's tool-call parser owns the wire format; we
never parse tool-call syntax ourselves. Recovery and reference chaining layer
onto the marked seams without changing this shape.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from financeharness.providers import provider_for
from financeharness.providers.base import ToolCall
from financeharness.runtime import recovery
from financeharness.runtime.as_of import as_of_note, set_run_question
from financeharness.runtime.config import load_runtime_config
from financeharness.runtime.context_budget import over_budget
from financeharness.runtime.dispatch import dispatch_json_args
from financeharness.runtime.figure_check import (
    FIGURE_CHECK_PROMPT,
    known_numbers,
    unmatched_figures,
)
from financeharness.runtime.input_check import (
    input_check_prompt,
    question_qualifiers,
    wants_check,
)
from financeharness.runtime.jsonutil import loads_strict
from financeharness.runtime.prompts import (
    EMPTY_REPLY_PROMPT,
    FINAL_ANSWER_PROMPT,
    GROUNDING_REVIEW_PROMPT,
    PROMPT_VARIANTS,
    THINKING_CUTOFF_PROMPT,
    build_system_prompt,
)
from financeharness.runtime.skill_registry import SkillSessionState
from financeharness.runtime.tool_registry import ToolSessionState

EventCallback = Callable[[str, dict[str, Any]], None]


def _tool_args(raw):
    """Parse a tool call's JSON argument string into a dict for display in the

    transcript. Best-effort: malformed / non-object args surface as ``{}``.
    """
    try:
        data = loads_strict(raw) if raw else {}
    except (ValueError, TypeError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


_UI_RESULT_BUDGET = 600  # chars of a data/compute result surfaced to the UI trace
_CALL_ID_FOOTER = (  # the chaining hint appended for the model, not for the UI
    "\n\n_call_id:"
)


def _ui_tool_result(name, result):
    """The grounding data behind a tool call, surfaced to the UI trace.

    Lets a reader audit the numbers a report rests on. Only the data/compute tools
    qualify (the fetched or computed figures that are otherwise invisible). Web
    evidence already lives in the Sources rail, and ``calc``/orchestration carry
    nothing to audit. The chaining footer is dropped and the body truncated;
    ``None`` when there's nothing to show.
    """
    if not result.ok or not name.startswith(("data_", "compute_")):
        return None
    md = result.markdown.split(_CALL_ID_FOOTER, 1)[0].strip()
    if not md:
        return None
    if len(md) <= _UI_RESULT_BUDGET:
        return md
    tail = _UI_RESULT_BUDGET // 3  # head + tail so end-of-output figures (implied/range) survive
    return md[: _UI_RESULT_BUDGET - tail].rstrip() + "\n…\n" + md[-tail:].lstrip()


def _usable_id(call_id):
    """True for an id that can be written in a ``prev:<call_id>.<path>`` reference."""
    return bool(call_id) and all(c.isascii() and (c.isalnum() or c in "_-") for c in call_id)


def _with_run_unique_ids(tool_calls, used):
    """Return ``tool_calls`` with ids that are unique within the run.

    A call keeps the id the API sent unless it is empty, cannot be written in a
    ``prev:`` reference, or is already in ``used``; such a call gets
    ``call_<n>``. ``used`` is updated. Results are stored and referenced by this
    id, so a repeated id would make an earlier result unreachable.
    """
    kept = []
    for tc in tool_calls:
        keep = _usable_id(tc.id) and tc.id not in used
        if keep:
            used.add(tc.id)
        kept.append(keep)
    out = []
    for tc, keep in zip(tool_calls, kept, strict=True):
        if keep:
            out.append(tc)
            continue
        n = len(used) + 1
        call_id = f"call_{n}"
        while call_id in used:
            n += 1
            call_id = f"call_{n}"
        used.add(call_id)
        out.append(ToolCall(call_id, tc.name, tc.arguments, tc.extra))
    return out


_MAX_THINKING_NUDGES = 2  # nudges after a reasoning-only cutoff, before escalating


_KEPT_DRAFT = object()


_TOOL_MARKUP = ("<tool_call>", "<function=")


def _text_only(response):
    """The reply's text, or "" when it is (or contains) a tool call.

    A no-tools turn that still tries to call a tool has not written a report.
    """
    text = (response.content or "").strip()
    if getattr(response, "tool_calls", None) or any(m in text for m in _TOOL_MARKUP):
        return ""
    return text


def _abandons_draft(draft, rewrite):
    """True when a no-tools rewrite of ``draft`` is a short note, not a report.

    Such a note is about more work to do: under 40% of the draft's length (and
    under 500 characters) while the draft is a real report (600+ characters).
    """
    d, r = len((draft or "").strip()), len((rewrite or "").strip())
    return d >= 600 and r < 500 and r < 0.4 * d


class Agent:
    """A finance deep-research orchestrator over a model profile + tool registry."""

    def __init__(
        self,
        *,
        profile,
        registry,
        config=None,
        client=None,
        system_prompt=None,
        finalize=None,
        skill_registry=None,
        stream_tokens=False,
        grounding_review=False,
        prompt_variant="auto",
    ):
        self.profile = profile
        self.registry = registry
        self.config = config or load_runtime_config()
        self.client = client
        self.provider = provider_for(profile, client)
        self._client_given = client is not None
        self._system_prompt_override = system_prompt
        self.skill_registry = skill_registry
        # When True, model calls stream and their content deltas are surfaced as
        # ``token`` events (the report fills live). Off by default: the sync path
        # issues one non-streaming call.
        self.stream_tokens = stream_tokens
        # Optional post-processor applied to the final prediction at the single
        # exit (research wiring passes citation post-processing). Keeps the loop
        # itself citation-agnostic.
        self._finalize = finalize
        # When True, after the draft the backbone makes one principle-based pass over
        # its own report, re-reading it against the sources already in context and
        # revising any specific claim it can't ground. The model owns its numbers, so
        # tool-derived figures stay intact (no machinery, no string surgery).
        self._grounding_review = grounding_review
        # Per-mode system-prompt variant (auto/research/analytical).
        self._prompt_base = PROMPT_VARIANTS.get(prompt_variant, PROMPT_VARIANTS["auto"])

    async def _issue(
        self,
        work,
        tools,
        max_tokens,
        emit,
    ):
        """Issue a single model call through the provider.

        Streaming (content / reasoning deltas → ``token`` / ``reasoning`` events)
        when enabled, else one non-streaming call. Both return the same
        :class:`AssistantTurn`, so recovery treats them identically.
        """
        on_delta: Callable[[str, str], None] | None = None
        if self.stream_tokens:

            def on_delta(kind, text):
                if not text:
                    return
                if kind == "content":
                    emit("token", {"text": text})
                elif kind == "reasoning":
                    emit("reasoning", {"text": text})

        return await self.provider.generate(
            work, tools=tools, max_tokens=max_tokens, on_delta=on_delta
        )

    async def _call_model(
        self,
        messages,
        tools,
        emit,
    ):
        """One model call wrapped in the recovery policy: proactive compaction,

        then backoff / regenerate / compact / fatal on error, and max_tokens
        escalation on truncation. Returns a completion; raises
        :class:`recovery.ModelCallError` naming the cause when recovery is exhausted.
        """
        cfg = self.config
        profile = self.profile
        # checked before any SDK client is built
        key_env = None if self._client_given else recovery.missing_api_key(profile)
        if key_env:
            raise recovery.ModelCallError(f"no API key for profile '{profile.name}': set {key_env}")

        def give_up(err, retries=0, note=""):
            cause = recovery.describe_model_error(err, profile, retries)
            return recovery.ModelCallError(f"{cause} {note}".strip())

        max_tokens = cfg.generation.max_tokens
        work = messages
        transient = regen = escalations = nudges = 0

        while True:
            if cfg.recovery.proactive_compaction and over_budget(
                work,
                context_window=cfg.recovery.context_window,
                max_tokens=max_tokens,
                buffer_tokens=cfg.recovery.compaction_buffer_tokens,
            ):
                compacted = recovery.compact_messages(
                    work, keep_recent=cfg.recovery.compaction_keep_recent_tool_results
                )
                if compacted is not None:
                    work = compacted[0]

            try:
                response = await asyncio.wait_for(
                    self._issue(work, tools or None, max_tokens, emit),
                    cfg.limits.per_call_timeout_s,  # a hung model call must not block forever
                )
            except Exception as err:  # noqa: BLE001 (classify then act: TimeoutError → BACKOFF)
                action = recovery.classify_model_error(err)
                if action == recovery.BACKOFF:
                    if transient >= cfg.limits.max_transient_retries:
                        raise give_up(err, transient) from err
                    await asyncio.sleep(
                        recovery.backoff_delay(
                            transient,
                            base_delay_s=cfg.backoff.base_delay_s,
                            max_delay_s=cfg.backoff.max_delay_s,
                            jitter=cfg.backoff.jitter,
                        )
                    )
                    transient += 1
                    continue
                if action == recovery.REGENERATE:
                    if regen >= cfg.limits.max_regenerate_retries:
                        raise give_up(err, regen) from err
                    regen += 1
                    continue
                if action == recovery.COMPACT:
                    if not cfg.recovery.compaction_enabled:
                        raise give_up(err, note="(compaction is disabled)") from err
                    compacted = recovery.compact_messages(
                        work, keep_recent=cfg.recovery.compaction_keep_recent_tool_results
                    )
                    if compacted is None:
                        raise give_up(err, note="(nothing left to compact)") from err
                    work = compacted[0]
                    continue
                raise give_up(err) from err  # FATAL

            if (
                response.finish_reason == "length"
                and not (response.content or "").strip()
                and not response.tool_calls
                and nudges < _MAX_THINKING_NUDGES
            ):
                # All reasoning, no action: a bigger budget mostly buys longer
                # deliberation. Ask for one concrete step at the same budget first.
                nudges += 1
                nudge = {"role": "user", "content": THINKING_CUTOFF_PROMPT}
                if work is not messages:
                    work = work + [nudge]
                messages.append(nudge)
                emit("thinking_cutoff", {"nudge": nudges})
                continue
            if response.finish_reason == "length":
                nxt = recovery.escalate_max_tokens(
                    max_tokens,
                    cfg.generation.max_tokens_ceiling,
                    cfg.generation.max_tokens_escalation_factor,
                )
                if nxt is not None and escalations < cfg.limits.max_truncation_escalations:
                    max_tokens = nxt
                    escalations += 1
                    continue
            return response

    async def _generate_text(self, work, tools):
        """One no-tools turn over ``work``.

        The run's tool schemas stay in the request (with tool calls turned off) so
        the prompt renders exactly as the research turns did and the server reuses
        its cached prefix instead of recomputing the whole conversation; a provider
        without that option gets a plain tools-free call.
        """
        max_tokens = self.config.generation.max_tokens
        if tools:
            try:
                return await self.provider.generate(
                    work, tools=tools, max_tokens=max_tokens, tool_choice="none"
                )
            except TypeError:  # a provider whose generate() has no tool_choice
                pass
        return await self.provider.generate(work, tools=None, max_tokens=max_tokens)

    async def _final_answer(self, messages, tools=None):
        """One no-tools turn asking for the answer from the research so far."""
        work = messages + [{"role": "user", "content": FINAL_ANSWER_PROMPT}]
        try:
            response = await asyncio.wait_for(
                self._generate_text(work, tools),
                self.config.limits.per_call_timeout_s,
            )
        except Exception:  # noqa: BLE001 (best-effort backstop)
            return ""
        text = _text_only(response)
        if text:
            messages.extend([work[-1], {"role": "assistant", "content": text}])
        return text

    async def _redecode(self, messages, work, draft=None, tools=None):
        """Re-decode ``work`` in one no-tools backbone pass.

        On a non-empty result, commit a clean transcript: the prior turns plus the
        rewrite, with the scaffolding dropped (``messages`` is mutated in place).
        Best-effort: any failure returns None and the caller keeps the draft. The
        single re-decode primitive behind the grounding-review pass.

        Non-streaming on purpose: the authoritative `answer`/`done` payload carries
        the rewrite, so we don't re-stream the body.
        """
        try:
            response = await self._generate_text(work, tools)
        except Exception:  # noqa: BLE001 (best-effort; keep the draft)
            return None
        new = _text_only(response)
        if not new:
            return None
        if draft is not None and _abandons_draft(draft, new):
            # A short reply that announces more work ("I need to correct ...,
            # let me recalculate") instead of a revised report: it can't call
            # tools here, so taking it would replace the whole report with a
            # note. Keep the draft.
            return _KEPT_DRAFT
        messages[:] = messages[:-1] + [{"role": "assistant", "content": new}]
        return new

    async def _maybe_review_grounding(self, messages, emit, tools=None):
        """One backbone pass to ground the draft against the sources in the conversation.

        The model re-reads its own report and revises any specific claim it can't
        tie to something it actually read, attributing or softening it. Because the
        same model that wrote the figures reviews them, tool-derived numbers it
        understands stay intact. Best-effort: any failure keeps the draft.
        """
        emit("phase", {"label": "grounding"})
        work = messages + [{"role": "user", "content": GROUNDING_REVIEW_PROMPT}]
        draft = messages[-1].get("content") if messages else None
        return await self._redecode(messages, work, draft=draft, tools=tools)

    def _build_run_registry(self, session_state, skill_state):
        """Per-run registry: a clone of the base + the meta-tools (load_tool when

        there are deferred tools, load_skill when there are skills) bound to this
        run's state. Never mutates the shared base registry.
        """
        # Local import keeps the meta-tools (which appear as registry ToolSpecs)
        # out of the runtime package's import surface.
        from financeharness.tools.core import build_load_skill_spec, build_load_tool_spec

        registry = self.registry.clone()
        if registry.deferred_tools():
            registry.register(build_load_tool_spec(session_state, registry))
        if self.skill_registry and self.skill_registry.all():
            registry.register(
                build_load_skill_spec(skill_state, session_state, self.skill_registry, registry)
            )
        return registry

    async def run(
        self,
        question,
        *,
        on_event=None,
        history=None,
    ):
        """Run the loop to completion and return the trajectory dict.

        ``history`` is prior-turn messages (system already stripped) threaded
        before the new question, for multi-turn sessions.
        """
        emit = on_event or (lambda _k, _d: None)
        session_state = ToolSessionState()
        skill_state = SkillSessionState()
        registry = self._build_run_registry(session_state, skill_state)
        system_prompt = self._system_prompt_override or build_system_prompt(
            registry, skill_registry=self.skill_registry, base=self._prompt_base
        )
        set_run_question(question)
        if not self._system_prompt_override:
            note = as_of_note(question)
            if note:
                system_prompt += "\n\n" + note
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *(history or []),
            {"role": "user", "content": question},
        ]
        tool_log: list[dict[str, Any]] = []
        call_ids = {
            call_id
            for m in messages
            for call_id in (
                m.get("tool_call_id"),
                *(tc.get("id") for tc in m.get("tool_calls") or []),
            )
            if call_id
        }

        limits = self.config.limits
        checks = self.config.checks
        t0 = time.monotonic()
        rounds = 0
        empty_replies = 0
        termination = "error"
        error = None
        prediction = ""
        grounding_reviewed = False
        grounding_review_kept_draft = False
        figure_check: dict[str, Any] = {}
        input_check: dict[str, Any] = {}

        while True:
            if rounds >= limits.max_rounds:
                termination = "max_rounds"
                break
            if time.monotonic() - t0 > limits.run_wall_clock_s:
                termination = "timeout"
                break
            rounds += 1
            emit("round_start", {"round": rounds})

            try:
                response = await self._call_model(
                    messages, session_state.visible_schemas(registry), emit
                )
            except recovery.ModelCallError as exc:
                termination = "error"
                error = str(exc)
                emit("error", {"error": error})
                break
            except Exception as exc:  # noqa: BLE001
                # backstop for errors outside the model call
                termination = "error"
                error = f"{type(exc).__name__}: {exc}"
                emit("error", {"error": error})
                break

            response.tool_calls = _with_run_unique_ids(response.tool_calls, call_ids)
            messages.append(response.to_message())

            if response.tool_calls:
                for tc in response.tool_calls:
                    emit(
                        "tool_call",
                        {
                            "name": tc.name,
                            "call_id": tc.id,
                            "args": _tool_args(tc.arguments),
                            "round": rounds,
                        },
                    )
                    t_tool = time.monotonic()
                    result = await dispatch_json_args(
                        tc.name,
                        tc.arguments,
                        registry=registry,
                        session_state=session_state,
                        call_id=tc.id,
                        emit=emit,
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result.for_model(),
                        }
                    )
                    tool_log.append(result.to_log())
                    emit(
                        "tool_result",
                        {
                            "name": tc.name,
                            "call_id": tc.id,
                            "ok": result.ok,
                            "elapsed_s": round(time.monotonic() - t_tool, 2),
                            "round": rounds,
                            "result": _ui_tool_result(tc.name, result),
                        },
                    )
                continue

            # No tool calls: the model is answering. A blank reply is not an answer:
            # ask again, and if it stays blank, end as "empty_answer".
            if (
                response.finish_reason == "stop"
                and not response.content.strip()
                and empty_replies < limits.max_empty_reply_retries
            ):
                empty_replies += 1
                messages.append({"role": "user", "content": EMPTY_REPLY_PROMPT})
                continue
            prediction = response.content
            termination = (
                "answer"
                if response.finish_reason == "stop"
                else (response.finish_reason or "error")
            )
            if termination == "answer" and not prediction.strip():
                termination = "empty_answer"
            if (
                input_check.get("draft")
                and not input_check.get("done")
                and (termination != "answer" or not prediction.strip())
            ):
                # The reply to the input check came back empty or cut off: the
                # draft stands.
                prediction, termination = input_check["draft"], "answer"
                input_check["kept_draft"] = True
            if input_check.get("draft"):
                input_check["done"] = True
            if (
                figure_check.get("draft")
                and not input_check
                and (termination != "answer" or not prediction.strip())
            ):
                # The reply to the figure check came back empty or cut off: the
                # draft stands.
                prediction, termination = figure_check["draft"], "answer"
                figure_check["kept_draft"] = True
            if termination == "error":
                error = "the model returned no output (an empty or blocked response)"
                emit("error", {"error": error})
            # Once per run, when `checks.figure_check` is on: send back
            # percentages/multiples the draft states that match no number the run
            # has (question, tool results, calc results), so the model computes
            # them with calc instead of in its head.
            if checks.figure_check and termination == "answer" and tool_log and not figure_check:
                known = known_numbers(
                    [question]
                    + [m.get("content") or "" for m in messages if m.get("role") == "tool"],
                    [
                        (e.get("structured") or {}).get("result")
                        for e in tool_log
                        if e.get("name") == "calc"
                    ],
                )
                unmatched = unmatched_figures(prediction, known)
                figure_check = {"draft_unmatched": unmatched}
                if unmatched:
                    figure_check["draft"] = prediction
                    messages.append(
                        {
                            "role": "user",
                            "content": FIGURE_CHECK_PROMPT.format(figures=", ".join(unmatched)),
                        }
                    )
                    continue
            # Once per run, after the figure check, when `checks.input_check` is on:
            # when the question qualifies its inputs with an exclusion, a
            # restatement basis or a guidance point, ask the model to show each
            # input meets them, and to fix any that does not.
            if checks.input_check and termination == "answer" and tool_log and not input_check:
                quals = question_qualifiers(question)
                input_check = {"qualifiers": quals}
                if wants_check(question, prediction):
                    input_check["draft"] = prediction
                    messages.append(
                        {
                            "role": "user",
                            "content": input_check_prompt(question),
                        }
                    )
                    continue
            # Ground only a report that did research: a no-tool answer (a meta/"what
            # can you do" question, or a pure-knowledge reply) has nothing to ground
            # against, and the review would clobber it.
            if (
                termination == "answer"
                and self._grounding_review
                and prediction.strip()
                and tool_log
            ):
                reviewed = await self._maybe_review_grounding(
                    messages, emit, session_state.visible_schemas(registry)
                )
                if reviewed is _KEPT_DRAFT:
                    reviewed = None
                    grounding_review_kept_draft = True
                if reviewed is not None:
                    grounding_reviewed = reviewed != prediction
                    prediction = reviewed
            emit("answer", {"content": prediction})
            break

        pending_draft = (input_check.get("draft") if not input_check.get("done") else None) or (
            figure_check.get("draft") if not input_check else None
        )
        if termination != "answer" and pending_draft:
            # Out of rounds or time while answering a check: the draft stands.
            prediction, termination, error = pending_draft, "answer", None
            emit("answer", {"content": prediction})

        if not prediction.strip() and tool_log and termination != "answer":
            # Out of rounds, time or output budget, or after a failed model call,
            # with nothing written: one last no-tools turn (up to per_call_timeout_s)
            # for the best answer the research supports.
            final = await self._final_answer(messages, session_state.visible_schemas(registry))
            if final:
                prediction, termination, error = final, "answer", None
                emit("answer", {"content": prediction})

        return self._build_result(
            question=question,
            prediction=prediction,
            termination=termination,
            rounds=rounds,
            messages=messages,
            tool_log=tool_log,
            elapsed_s=round(time.monotonic() - t0, 3),
            grounding_reviewed=grounding_reviewed,
            error=error,
            grounding_review_kept_draft=grounding_review_kept_draft,
            figure_check=figure_check,
            input_check=input_check,
            emit=emit,
        )

    def _build_result(
        self,
        *,
        question,
        prediction,
        termination,
        rounds,
        messages,
        tool_log,
        elapsed_s,
        grounding_reviewed,
        error,
        emit,
        grounding_review_kept_draft=False,
        figure_check=None,
        input_check=None,
    ):
        """The single exit point: assemble the trajectory.

        Applies the finalize hook (citation post-processing) when present.
        """
        citation_stats: dict[str, Any] = {}
        if self._finalize is not None and prediction:
            prediction, citation_stats = self._finalize(prediction)
        emit("done", {"termination": termination})
        extra = {}
        if grounding_review_kept_draft:
            # The review's reply only announced more work; the draft stood.
            extra["grounding_review_kept_draft"] = True
        return {
            **extra,
            "question": question,
            "prediction": prediction,
            "termination": termination,
            # why the run ended as "error"; None otherwise
            "error": error,
            "rounds": rounds,
            "messages": messages,
            "tool_log": tool_log,
            "citation_stats": citation_stats,
            "grounding_reviewed": grounding_reviewed,
            "figure_check": figure_check or {},
            "input_check": {k: v for k, v in (input_check or {}).items() if k != "draft"},
            "elapsed_s": elapsed_s,
            "model": self.profile.model,
        }
