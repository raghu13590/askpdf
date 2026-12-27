"""In-process LangGraph implementation of the neutral runtime adapter."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional

from langgraph_runtime.runtime_adapter import AgentRuntimeAdapter, RuntimeExecutionContext
from runtime_protocol.contracts import (
    AgentDefinition,
    AgentRuntimeEvent,
    AgentRuntimeRequest,
    AgentRuntimeResult,
    ContinuationBinding,
    RuntimeCapabilities,
    RuntimeValidationIssue,
    RuntimeValidationResult,
    RuntimeOperationId,
    RuntimePlanChange,
    RuntimeUsageSnapshot,
    TaskOrchestrationDelta,
)
from runtime_protocol.events import create_runtime_event
from runtime_protocol.research_gaps import augment_task_delivery_gaps
from langgraph_runtime.runtime_support.observability import normalize_runtime_event
from langgraph_runtime.runtime_support.task_results import normalize_runtime_task_result
from langgraph_runtime.bindings import issue_binding, resolve_binding
from langgraph_runtime.models.llm import model_client_scope


def _plan_review_resume_channel_update(
    interrupt: Mapping[str, Any],
    context: RuntimeExecutionContext,
) -> Dict[str, Any]:
    if str(interrupt.get("response_operation") or "") != "task.plan_review.respond":
        return {}
    task = context.task_context
    if task is None:
        return {}
    metadata = dict(task.metadata or {})
    decision = interrupt.get("decision") if isinstance(interrupt.get("decision"), Mapping) else {}
    action = str(decision.get("action") or "")
    update: Dict[str, Any] = {
        "task_todos": [dict(todo) for todo in task.todos],
        "task_plan_revision": int(metadata.get("plan_revision") or 0),
    }
    if action == "revise":
        update["task_plan_revise_guidance"] = str(metadata.get("plan_revise_guidance") or "").strip()
    else:
        update["task_plan_revise_guidance"] = ""
    return update


def _public_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _public_value(item)
            for key, item in value.items()
            if not _is_private_key(str(key))
        }
    if isinstance(value, list):
        return [_public_value(item) for item in value]
    return value


def _normalize_task_todo_change(todo: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(todo)
    if str(payload.get("status") or "") == "completed_with_warnings":
        payload["status"] = "completed"
    return _public_value(payload)


def _is_private_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if normalized == "checkpoint_resume":
        # This is a control-plane-safe capability flag.  The actual
        # checkpoint reference must remain private, but the product service
        # needs this bit to distinguish a resumable LangGraph interrupt from
        # a display-only human review.
        return False
    return (
        "checkpoint" in normalized
        or "mcp_execution_context_token" in normalized
        or normalized in {
            "authorization", "api_key", "apikey", "access_token", "refresh_token",
            "cookie", "set_cookie", "credential", "credentials", "password",
        }
    )


_PUBLIC_RESULT_KEYS = frozenset({
    "answer", "final_answer", "rewritten_query", "used_chat_ids", "document_sources",
    "web_sources", "clarification_options", "reasoning", "reasoning_available",
    "reasoning_format", "context", "route", "route_reason", "node_events", "tool_events",
    "duration_ms", "status", "pending_interrupt", "agent_trace_refs", "parallel_summary",
    "_parallel_attempt_records", "_corrective_wave_records", "_corrective_metrics_state",
    "structured_output", "usage", "metrics", "errors", "workflow_budget", "agent_error",
    "task_result_warnings", "task_result_gaps", "task_incomplete_reasons", "task_result_packets",
    "task_todos", "task_budget_usage", "runtime_artifacts",
    "final_artifact_id", "runtime_artifact_manifest", "task_artifact_manifest",
    "task_evidence_manifest", "result_outcome", "checkpoint_boundary_available",
    "document_visual_inspection",
})


def _public_result(result: Mapping[str, Any], *, status: str, duration_ms: float,
                   agent_run_context: Mapping[str, Any], answer: str | None = None) -> dict[str, Any]:
    """Project graph state into the public result; invocation context never crosses this boundary."""
    projected = {
        key: _public_value(result[key])
        for key in _PUBLIC_RESULT_KEYS
        if key in result and not _is_private_key(key)
    }
    projected["answer"] = answer if answer is not None else result.get("final_answer") or result.get("answer") or ""
    projected["status"] = status
    projected["duration_ms"] = duration_ms
    return _public_value(projected)


def _visualization_descriptor(data: Mapping[str, Any]) -> dict[str, Any] | None:
    """Expose bounded graph topology without leaking compiler/checkpoint state."""

    source = data.get("visualization") if isinstance(data.get("visualization"), Mapping) else data
    descriptor = {
        key: _public_value(source[key])
        for key in ("nodes", "edges", "execution_plan", "selected_route")
        if key in source
    }
    return descriptor or None


def _canonical_task_quality(result: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    warnings: list[dict[str, Any]] = []
    seen_warnings: set[str] = set()
    for source in (result.get("task_result_warnings") or [], result.get("warnings") or []):
        for value in source:
            if not isinstance(value, Mapping):
                continue
            item = _public_value(dict(value))
            identity = json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
            if identity not in seen_warnings:
                seen_warnings.add(identity)
                warnings.append(item)
    gaps = list(dict.fromkeys(
        str(value).strip()
        for value in [
            *(result.get("task_incomplete_reasons") or []),
            *(result.get("task_result_gaps") or []),
        ]
        if str(value).strip()
    ))
    gaps = augment_task_delivery_gaps(result, gaps)
    from runtime_protocol.document_visual_inspection import visual_inspection_warnings

    for item in visual_inspection_warnings(result.get("document_visual_inspection")):
        identity = json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
        if identity not in seen_warnings:
            seen_warnings.add(identity)
            warnings.append(item)
    if gaps and not any(str(item.get("code") or "") == "research_canvas_unpublished" for item in warnings if isinstance(item, Mapping)):
        for line in gaps:
            if line.startswith("research_canvas_unpublished"):
                warnings.append({
                    "code": "research_canvas_unpublished",
                    "message": line.split(":", 1)[-1].strip() or "Required research canvas was not published.",
                })
                break
    return warnings[:100], gaps[:100]


def _canonical_pending_interrupt_payload(
    interruption: Mapping[str, Any] | None,
    *,
    gaps: list[str],
    warnings: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if interruption is None:
        return None
    return {
        **dict(_public_value(interruption)),
        "gaps": list(gaps),
        "warnings": [dict(value) for value in warnings if isinstance(value, Mapping)],
    }


def _canonical_usage(result: Mapping[str, Any], *, operation_id: str) -> dict[str, Any]:
    budget = result.get("task_budget_usage") if isinstance(result.get("task_budget_usage"), Mapping) else {}
    lifetime = budget.get("lifetime_usage") if isinstance(budget.get("lifetime_usage"), Mapping) else {}
    raw = dict(result.get("usage") or result.get("metrics") or {})
    if lifetime:
        raw.update({
            "model_tokens": lifetime.get("model_tokens"),
            "model_calls": lifetime.get("model_calls"),
            "tool_calls": lifetime.get("tool_calls"),
            "active_runtime_ms": lifetime.get("elapsed_active_ms"),
            "measured_dimensions": [
                "model_tokens", "model_calls", "tool_calls", "active_runtime_ms"
            ],
        })
    return RuntimeUsageSnapshot.from_mapping(raw, operation_id=operation_id).to_dict()


def _result_from_graph(
    result: Mapping[str, Any],
    *,
    observed_plan_revision: int | None = None,
    acknowledged_runtime_plan_revision: int = 0,
    operation_id: str = "",
    attempt_id: str = "",
    boundary_event_id: str = "",
) -> AgentRuntimeResult:
    status = str(result.get("status") or "completed")
    if status == "clarification" or result.get("clarification_options"):
        status = "clarification_required"
    if str(result.get("task_controller_route") or "") == "fail":
        status = "failed"
    interruption = result.get("pending_interrupt") if isinstance(result.get("pending_interrupt"), Mapping) else None
    checkpoint_thread_id = interruption.get("checkpoint_thread_id") if interruption else result.get("checkpoint_thread_id")
    continuation = (
        ContinuationBinding(
            binding_type="langgraph.checkpoint",
            payload={"binding_id": issue_binding(
                checkpoint_thread_id=str(checkpoint_thread_id),
                run_id=str(result.get("agent_run_id") or ""),
            )},
        )
        if checkpoint_thread_id and status in {"awaiting_human", "paused"}
        else None
    )
    warnings, gaps = _canonical_task_quality(result)
    public_interruption = _canonical_pending_interrupt_payload(
        interruption,
        gaps=gaps,
        warnings=warnings,
    )
    public_result = _public_result(
        result,
        status=status,
        duration_ms=float(result.get("duration_ms") or 0),
        agent_run_context={},
    )
    if public_interruption is not None:
        public_result["pending_interrupt"] = public_interruption
    task_id = str(result.get("agent_task_id") or "")
    orchestration_delta = None
    if task_id:
        run_id = str(result.get("agent_run_id") or "")
        operation_id = operation_id or f"{run_id}:direct"
        attempt_id = attempt_id or f"{run_id}:attempt:1"
        boundary_event_id = boundary_event_id or f"{attempt_id}:operation:{operation_id}:result"
    final_text = result.get("final_answer") or result.get("answer")
    task_result = None
    if status == "completed" and (final_text or result.get("runtime_artifacts")):
        usage = _canonical_usage(
            result,
            operation_id=operation_id or str(result.get("agent_run_id") or "langgraph-operation"),
        )
        task_result = normalize_runtime_task_result({
            "status": "completed_with_warnings" if warnings or gaps else "completed",
            "text": final_text,
            "structured_output": _public_value(result.get("structured_output")),
            "warnings": warnings,
            "gaps": gaps,
            "usage": usage,
            "framework_details": {"framework": "langgraph"},
            "correction_outcomes": [
                _public_value(dict(value)) for value in result.get("task_correction_outcomes") or []
                if isinstance(value, Mapping)
            ],
        })
    if task_id:
        # A planner result carries plan changes that are applied against the
        # product revision observed before that planner visit. Subsequent
        # checkpoint resumes may still contain the initial state's
        # task_observed_plan_revision, so prefer the authoritative invocation
        # context for boundary deltas that do not introduce a new plan.
        result_plan_changes = [
            value for value in result.get("task_plan_changes") or []
            if isinstance(value, Mapping)
        ]
        delta_observed_plan_revision = (
            int(observed_plan_revision or 0)
            if result_plan_changes
            else max(
                int(result.get("task_observed_plan_revision") or 0),
                int(observed_plan_revision or 0),
            )
        )
        plan_changes = [
            RuntimePlanChange(
                runtime_revision=int(value.get("runtime_revision") or 0),
                parent_runtime_revision=int(value.get("parent_runtime_revision") or 0),
                acknowledged_product_revision=int(observed_plan_revision or 0),
                reason=str(value.get("reason") or "runtime_projection"),
                planner_visit=int(value.get("planner_visit") or 1),
                plan=dict(value.get("plan") or {}),
                correction_ids=tuple(str(item) for item in value.get("correction_ids") or []),
            )
            for value in result.get("task_plan_changes") or []
            if isinstance(value, Mapping)
            and int(value.get("runtime_revision") or 0) > acknowledged_runtime_plan_revision
        ]
        changes = {
            "plan_changes": [value.to_dict() for value in plan_changes],
            "todo_changes": [
                _normalize_task_todo_change(value)
                for value in result.get("task_todos") or []
                if isinstance(value, Mapping)
            ],
            "subagent_changes": [
                _public_value(dict(value))
                for value in list(result.get("task_subagent_history") or [])
                if isinstance(value, Mapping)
            ],
            "budget_usage": _public_value(dict(result.get("task_budget_usage") or {})),
            "artifacts": [_public_value(dict(value)) for value in result.get("runtime_artifacts") or [] if isinstance(value, Mapping)],
            "pending_interrupt": (
                {"operation": "set", "value": dict(public_interruption)}
                if isinstance(public_interruption, Mapping)
                else {"operation": "clear"}
            ),
            "result": {
                "status": status,
                "incomplete_reasons": gaps,
                "warnings": warnings,
                "result_outcome": task_result.status.value if task_result is not None else str(result.get("result_outcome") or "") or None,
                "task_result": task_result.to_dict() if task_result is not None else None,
                "final_artifact_id": str(result.get("final_artifact_id") or "") or None,
                **({"document_visual_inspection": _public_value(result["document_visual_inspection"])}
                   if isinstance(result.get("document_visual_inspection"), Mapping) else {}),
                **({"error": _public_value(result.get("agent_error"))}
                   if isinstance(result.get("agent_error"), Mapping) else {}),
            },
            "correction_outcomes": [
                _public_value(dict(value)) for value in result.get("task_correction_outcomes") or []
                if isinstance(value, Mapping)
            ],
        }
        identity_payload = {
            "run_id": run_id,
            "attempt_id": attempt_id,
            "operation_id": operation_id,
            "event_id": boundary_event_id,
            "changes": changes,
        }
        digest = hashlib.sha256(
            json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode()
        ).hexdigest()
        orchestration_delta = TaskOrchestrationDelta(
            event_id=boundary_event_id,
            attempt_id=attempt_id,
            operation_id=operation_id,
            idempotency_key=f"task-delta:{digest}",
            observed_task_version=int(result.get("task_version") or 0),
            observed_plan_revision=int(
                delta_observed_plan_revision
            ),
            plan_changes=tuple(plan_changes),
            todo_changes=tuple(changes["todo_changes"]),
            subagent_changes=tuple(changes["subagent_changes"]),
            budget_usage=changes["budget_usage"],
            artifacts=tuple(changes["artifacts"]),
            pending_interrupt=changes["pending_interrupt"],
            result=changes["result"],
            correction_outcomes=task_result.correction_outcomes if task_result is not None else (),
        )
    return AgentRuntimeResult(
        status=status,
        output=dict(public_result),
        task_result=task_result,
        clarification={"options": list(result["clarification_options"])} if result.get("clarification_options") else None,
        interruption=public_interruption,
        artifacts=tuple(
            _public_value(dict(value))
            for value in result.get("runtime_artifacts") or []
            if isinstance(value, Mapping)
        ),
        usage=_public_value(dict(result.get("usage") or result.get("metrics") or {})),
        runtime_metadata={
            **{key: result[key] for key in ("agent_run_id", "agent_workflow_id") if key in result},
            "runtime_behavior": {
                "continuation_semantics": "same_run_safe_boundary",
                "usage_accounting_owner": "runtime",
                "preserves_run_id": True,
                "artifact_inheritance": "valid_artifacts",
                "supports_orchestration_delta": True,
                "required_input_fields": ["task_context", "resolved_spec", "embedding_model"],
                "supports_pause_resume": True,
                "supports_course_correction": True,
                "budget_boundary_owner": "runtime",
                "grounding_owner": "runtime",
            },
        },
        continuation=continuation,
        error=_public_value(result.get("agent_error")) if isinstance(result.get("agent_error"), Mapping) else None,
        checkpoint_boundary_available=(
            bool(result["checkpoint_boundary_available"])
            if "checkpoint_boundary_available" in result
            else True if continuation is not None else None
        ),
        orchestration_delta=orchestration_delta,
    )


def _event_from_graph(event: Mapping[str, Any], *, run_id: str, sequence: int) -> AgentRuntimeEvent:
    source_kind = event.get("event")
    if not isinstance(source_kind, str) or not source_kind:
        raise ValueError("LangGraph event requires an event name")
    raw_data = event.get("data", {})
    if not isinstance(raw_data, Mapping):
        raise ValueError("LangGraph event data must be an object")
    data = dict(raw_data)
    kind, data = normalize_runtime_event(source_kind, data)
    checkpoint_thread_id = data.get("checkpoint_thread_id")
    continuation = (
        ContinuationBinding(
            binding_type="langgraph.checkpoint",
            payload={"binding_id": issue_binding(
                checkpoint_thread_id=str(checkpoint_thread_id), run_id=run_id,
            )},
        )
        if checkpoint_thread_id and kind == "interrupt.requested"
        else None
    )
    public_payload = dict(_public_value(data))
    visualization = _visualization_descriptor(data)
    if visualization is not None:
        public_payload["visualization"] = visualization
    return create_runtime_event(
        event_id=str(data.get("event_id") or f"{run_id}:{sequence}"),
        run_id=run_id,
        sequence=sequence,
        kind=kind,
        payload=public_payload,
        occurred_at=data.get("occurred_at") or data.get("timestamp"),
        trace_id=data.get("trace_id"),
        source_metadata={
            "framework": "langgraph",
            "source_event": source_kind,
            "visualization_id": "langgraph.graph",
        },
        continuation=continuation,
        checkpoint_boundary_available=(
            bool(data["checkpoint_boundary_available"])
            if "checkpoint_boundary_available" in data
            else True if continuation is not None else None
        ),
    )


class _LangGraphEventBridge:
    """Translate LangGraph's event callback shape into the canonical runtime sink."""

    def __init__(self, run_id: str, sink: Any) -> None:
        self.run_id = run_id
        self.sink = sink
        self.sequence = 0
        self._pending: set[asyncio.Task[None]] = set()
        self._error: BaseException | None = None

    def _runtime_event(self, kind: str, payload: Mapping[str, Any] | None) -> AgentRuntimeEvent:
        self.sequence += 1
        return _event_from_graph(
            {"event": kind, "data": dict(payload or {})},
            run_id=self.run_id,
            sequence=self.sequence,
        )

    async def emit(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        await self.sink.emit_runtime_event(self._runtime_event(str(kind), payload))

    def emit_nowait(self, kind: str, payload: Mapping[str, Any] | None = None) -> None:
        task = asyncio.create_task(self.emit(kind, payload))
        self._pending.add(task)
        task.add_done_callback(self._completed)

    def _completed(self, task: asyncio.Task[None]) -> None:
        self._pending.discard(task)
        error = asyncio.CancelledError() if task.cancelled() else task.exception()
        if error is not None and self._error is None:
            self._error = error

    def parallel_events(self) -> list[Mapping[str, Any]]:
        getter = getattr(self.sink, "parallel_events", None)
        return list(getter()) if getter is not None else []

    async def drain(self) -> None:
        if self._pending:
            await asyncio.gather(*tuple(self._pending))
        if self._error is not None:
            raise self._error


def _event_bridge(run_id: str, sink: Any) -> _LangGraphEventBridge | None:
    return _LangGraphEventBridge(run_id, sink) if sink is not None else None
from runtime_protocol.errors import RuntimeError
from langgraph_runtime.capabilities import langgraph_capabilities, langgraph_deployment_capabilities
from langgraph_runtime import checkpointing


class LangGraphRuntimeAdapter(AgentRuntimeAdapter):
    framework = "langgraph"
    builder_id = "langgraph_graph"

    @staticmethod
    def _task_browser_access_mode(permissions: Mapping[str, Any]) -> str:
        from runtime_protocol.permission_modes import resolve_browser_access_mode

        return resolve_browser_access_mode(browser_access_mode=permissions.get("browser_access_mode"))

    implemented_operations = frozenset({
        RuntimeOperationId.RUN_START,
        RuntimeOperationId.RUN_CANCEL,
        RuntimeOperationId.RUN_RESUME,
        RuntimeOperationId.RUN_INSPECT_STATE,
        RuntimeOperationId.RUN_CLEANUP,
        RuntimeOperationId.TRACE_PROJECT,
    })

    async def prepare_execution_context(
        self,
        context: RuntimeExecutionContext,
    ) -> RuntimeExecutionContext:
        task = context.task_context
        if task is None:
            return context
        metadata = dict(task.metadata or {})
        permissions = dict(task.permissions or {})
        browser_mode = LangGraphRuntimeAdapter._task_browser_access_mode(permissions)
        request = SimpleNamespace(
            question=task.objective,
            llm_model=metadata.get("llm_model"),
            context_window=metadata.get("context_window"),
            use_web_search=bool(permissions.get("use_web_search")),
            web_search_mode=str(permissions.get("web_search_mode") or "off"),
            use_browser_access=browser_mode != "off",
            browser_access_mode=browser_mode,
            use_reranker=bool(metadata.get("use_reranker", True)),
            bypass_clarification=True,
            system_role_override="",
            tool_instructions_override={},
            custom_instructions_override="",
            client_timezone=None,
            client_locale=None,
            client_now_iso=None,
            agent_task_id=task.task_id,
            agent_task_version=metadata.get("task_version"),
            task_enabled_profiles=list(metadata.get("enabled_profiles") or []),
            task_limits=dict(task.limits or {}),
            task_plan_revision=int(metadata.get("plan_revision") or 0),
            task_run_plan_count=0,
            task_todos=[dict(todo) for todo in task.todos],
            task_budget_usage=dict(metadata.get("budget_usage") or {}),
            task_orchestration=dict(metadata.get("orchestration") or {}),
            task_course_corrections=[
                value.to_dict() for value in task.active_corrections
            ],
            task_plan_revise_guidance=str(metadata.get("plan_revise_guidance") or ""),
            runtime_execution_mode=True,
            runtime_artifact_manifest=[dict(value) for value in task.artifact_manifests],
            runtime_artifact_contents=dict(task.artifact_contents),
        )
        return replace(context, request=request)

    async def capabilities(self, definition: AgentDefinition) -> RuntimeCapabilities:
        return langgraph_capabilities(definition)

    async def deployment_capabilities(self) -> RuntimeCapabilities:
        return langgraph_deployment_capabilities()

    async def validate(
        self,
        definition: AgentDefinition,
        spec: Mapping[str, Any],
        *,
        options: Mapping[str, Any] | None = None,
    ) -> RuntimeValidationResult:
        from langgraph_runtime.compiler import WorkflowCompiler
        from langgraph_runtime.validator import WorkflowValidator

        validator = WorkflowValidator()
        report = validator.report(dict(spec))
        issues = tuple(
            RuntimeValidationIssue(
                code=str(issue.get("code") or "invalid_workflow"),
                message=str(issue.get("message") or "Invalid workflow"),
                path=issue.get("path"),
                severity=str(issue.get("severity") or "error"),
                details=dict(issue),
            )
            for issue in report.get("issues") or []
            if isinstance(issue, Mapping)
        )
        normalized_spec = None
        if not issues:
            normalized_spec = WorkflowCompiler().materialize_spec(dict(spec))
        return RuntimeValidationResult(
            valid=not issues,
            issues=issues,
            normalized_spec=normalized_spec,
            runtime_metadata={
                "framework": self.framework,
                "builder_id": self.builder_id,
                "definition_id": definition.definition_id,
            },
        )

    def _execution_context(self, request: AgentRuntimeRequest, context: RuntimeExecutionContext) -> dict[str, Any]:
        return {
            **dict(context.agent_run_context or {}),
            "agent_run_id": request.run_id,
            "agent_workflow_id": request.definition_id,
            "checkpoint_thread_id": request.run_id,
        }

    @staticmethod
    def _mcp_token(request: AgentRuntimeRequest) -> str:
        token = str(request.input.get("mcp_execution_context_token") or "").strip()
        if not token:
            raise RuntimeError("mcp_execution_grant_missing", "A fresh MCP execution grant is required")
        return token

    @staticmethod
    def _observed_plan_revision(context: RuntimeExecutionContext) -> int:
        task = context.task_context
        return int((task.metadata or {}).get("plan_revision") or 0) if task is not None else 0

    @staticmethod
    def _run_with_continuation(request: AgentRuntimeRequest, run: Any) -> Any:
        binding = request.continuation
        checkpoint_thread_id = (
            resolve_binding(str(binding.payload.get("binding_id") or ""), run_id=request.run_id)
            if binding is not None and binding.binding_type == "langgraph.checkpoint"
            else None
        )
        if not checkpoint_thread_id:
            raise RuntimeError("runtime_binding_missing", "LangGraph continuation requires a checkpoint binding")
        runtime_run = copy.copy(run)
        runtime_run.checkpoint_thread_id = str(checkpoint_thread_id)
        return runtime_run

    async def start(
        self,
        request: AgentRuntimeRequest,
        *,
        context: RuntimeExecutionContext,
        event_sink: Any = None,
    ) -> AgentRuntimeResult:
        from langgraph_runtime import checkpointing, router_runtime

        bridge = _event_bridge(request.run_id, event_sink)
        mcp_token = self._mcp_token(request)
        async with checkpointing.open_agent_checkpointer() as checkpointer:
            async with model_client_scope():
                try:
                    result = await router_runtime.execute_compiled_rag_chat(
                    request.thread_id,
                    context.request,
                    context.embedding_model,
                    resolved_spec=dict(context.resolved_spec),
                    agent_run_context=self._execution_context(request, context),
                    trace_recorder=context.trace_recorder,
                    checkpointer=checkpointer,
                    execution_event_sink=bridge,
                    cancellation_checker=context.cancellation_checker,
                    pause_checker=context.pause_checker,
                    pause_token_reader=context.pause_token_reader,
                    pause_consumer=context.pause_consumer,
                    course_correction_reader=context.course_correction_reader,
                    course_correction_acknowledger=context.course_correction_acknowledger,
                    mcp_execution_context_token=mcp_token,
                    )
                finally:
                    if bridge is not None:
                        await bridge.drain()
        return _result_from_graph(
            result,
            observed_plan_revision=self._observed_plan_revision(context),
            acknowledged_runtime_plan_revision=int(
                ((context.task_context.metadata or {}).get("acknowledged_runtime_plan_revision") or 0)
                if context.task_context is not None else 0
            ),
            operation_id=str(context.operation_id or ""),
            attempt_id=str(context.attempt_id or ""),
            boundary_event_id=str(context.boundary_event_id or ""),
        )

    async def resume(
        self,
        request: AgentRuntimeRequest,
        *,
        interrupt: Mapping[str, Any],
        context: RuntimeExecutionContext,
        event_sink: Any = None,
    ) -> AgentRuntimeResult:
        from langgraph_runtime import checkpointing, router_runtime

        run = context.agent_run_context.get("run") or SimpleNamespace(
            id=request.run_id,
            thread_id=request.thread_id,
            workflow_id=request.definition_id,
            resolved_spec_json=dict(context.resolved_spec),
            checkpoint_thread_id=None,
        )
        run = self._run_with_continuation(request, run)
        if context.resolved_spec:
            run.resolved_spec_json = dict(context.resolved_spec)
        if context.task_context is not None:
            run.task_budget_usage = dict(
                (context.task_context.metadata or {}).get("budget_usage") or {}
            )
        kwargs = {
            "trace_recorder": context.trace_recorder,
            "cancellation_checker": context.cancellation_checker,
            "pause_checker": context.pause_checker,
            "pause_token_reader": context.pause_token_reader,
            "pause_consumer": context.pause_consumer,
            "claimed_pause_token": context.claimed_pause_token,
            "course_correction_reader": context.course_correction_reader,
            "course_correction_acknowledger": context.course_correction_acknowledger,
        }
        bridge = _event_bridge(request.run_id, event_sink)
        mcp_token = self._mcp_token(request)
        if bridge is not None:
            kwargs["execution_event_sink"] = bridge
        channel_update = _plan_review_resume_channel_update(interrupt, context)
        async with checkpointing.open_agent_checkpointer() as checkpointer:
            async with model_client_scope():
                try:
                    result = await router_runtime.resume_compiled_rag_chat(
                        run,
                        interrupt=dict(interrupt),
                        checkpointer=checkpointer,
                        channel_update=channel_update or None,
                        mcp_execution_context_token=mcp_token,
                        **kwargs,
                    )
                finally:
                    if bridge is not None:
                        await bridge.drain()
        return _result_from_graph(
            result,
            observed_plan_revision=self._observed_plan_revision(context),
            acknowledged_runtime_plan_revision=int(
                ((context.task_context.metadata or {}).get("acknowledged_runtime_plan_revision") or 0)
                if context.task_context is not None else 0
            ),
            operation_id=str(context.operation_id or ""),
            attempt_id=str(context.attempt_id or ""),
            boundary_event_id=str(context.boundary_event_id or ""),
        )

    async def continue_run(
        self,
        request: AgentRuntimeRequest,
        *,
        context: RuntimeExecutionContext,
        event_sink: Any = None,
    ) -> Optional[AgentRuntimeResult]:
        from langgraph_runtime import checkpointing, router_runtime

        run = context.agent_run_context.get("run") or SimpleNamespace(
            id=request.run_id,
            thread_id=request.thread_id,
            workflow_id=request.definition_id,
            resolved_spec_json=dict(context.resolved_spec),
            checkpoint_thread_id=None,
        )
        run = self._run_with_continuation(request, run)
        # The HTTP transport carries the authoritative execution snapshot in
        # context.resolved_spec. Keep the runtime execution snapshot complete
        # before invoking the graph continuation.
        if context.resolved_spec:
            run.resolved_spec_json = dict(context.resolved_spec)
        if context.task_context is not None:
            run.task_budget_usage = dict(
                (context.task_context.metadata or {}).get("budget_usage") or {}
            )
        bridge = _event_bridge(request.run_id, event_sink)
        mcp_token = self._mcp_token(request)
        async with checkpointing.open_agent_checkpointer() as checkpointer:
            async with model_client_scope():
                try:
                    result = await router_runtime.continue_compiled_rag_chat(
                    run,
                    checkpointer=checkpointer,
                    trace_recorder=context.trace_recorder,
                    execution_event_sink=bridge,
                    cancellation_checker=context.cancellation_checker,
                    pause_checker=context.pause_checker,
                    pause_token_reader=context.pause_token_reader,
                    pause_consumer=context.pause_consumer,
                    claimed_pause_token=context.claimed_pause_token,
                    course_correction_reader=context.course_correction_reader,
                    course_correction_acknowledger=context.course_correction_acknowledger,
                    mcp_execution_context_token=mcp_token,
                    )
                finally:
                    if bridge is not None:
                        await bridge.drain()
        return (
            _result_from_graph(
                result,
                observed_plan_revision=self._observed_plan_revision(context),
                acknowledged_runtime_plan_revision=int(
                    ((context.task_context.metadata or {}).get("acknowledged_runtime_plan_revision") or 0)
                    if context.task_context is not None else 0
                ),
                operation_id=str(context.operation_id or ""),
                attempt_id=str(context.attempt_id or ""),
                boundary_event_id=str(context.boundary_event_id or ""),
            )
            if result is not None
            else None
        )

    async def cancel(self, request: AgentRuntimeRequest) -> Any:
        from langgraph_runtime.workflows import cancellation

        return await cancellation.request_chat_run_cancel(request.run_id, thread_id=request.thread_id)

    async def inspect_state(self, request: AgentRuntimeRequest) -> Mapping[str, Any]:
        from langgraph_runtime.compiler import WorkflowCompiler

        checkpoint_thread_id = resolve_binding(
            str(request.continuation.payload.get("binding_id") or "") if request.continuation else "",
            run_id=request.run_id,
        )
        if not checkpoint_thread_id:
            raise RuntimeError("runtime_binding_missing", "LangGraph state inspection requires a checkpoint binding")
        resolved_spec = request.options.get("resolved_spec")
        if not isinstance(resolved_spec, Mapping) or not resolved_spec:
            raise RuntimeError("runtime_state_unavailable", "LangGraph state inspection requires the resolved workflow state")

        async with checkpointing.open_agent_checkpointer() as checkpointer:
            app = WorkflowCompiler().compile(dict(resolved_spec), checkpointer=checkpointer)
            config = {"configurable": {"thread_id": checkpoint_thread_id}}
            snapshot = await app.aget_state(config)
        values = getattr(snapshot, "values", None)
        if values is None:
            raise RuntimeError("runtime_state_unavailable", "LangGraph checkpoint state is unavailable")
        return {
            "framework": self.framework,
            "builder_id": self.builder_id,
            "continuation_available": True,
            "state": dict(values),
            "next": list(getattr(snapshot, "next", ()) or ()),
            "metadata": dict(getattr(snapshot, "metadata", {}) or {}),
        }

    async def cleanup_run(self, run_id: str) -> Any:
        from langgraph_runtime import checkpointing
        deleted = await checkpointing.delete_agent_checkpoints([run_id])
        return {"status": "cleaned" if deleted else "not_bound", "deleted": deleted}

    async def project_trace(
        self,
        events: list[Mapping[str, Any]],
        *,
        run_id: str,
        context: RuntimeExecutionContext | None = None,
    ) -> list[Any]:
        return [
            _event_from_graph(event, run_id=run_id, sequence=index)
            for index, event in enumerate(events, start=1)
        ]
