"""Shared subagent projection shapes for runtime and product DB contract tests."""

from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.contracts import TaskOrchestrationDelta

SUBAGENT_CHANGE_PUBLIC_KEYS = frozenset({
    "todo_id",
    "attempt",
    "dispatch_id",
    "execution_key",
    "profile_id",
    "status",
    "timeout_ms",
    "usage",
    "error",
    "tool_policy_hash",
    "artifact_ids",
})


def normalize_subagent_change(row: Mapping[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in SUBAGENT_CHANGE_PUBLIC_KEYS if key in row}


def reference_subagent_change_packet(
    *,
    todo_id: str = "todo-1",
    attempt: int = 1,
    dispatch_id: str = "dispatch-1",
    execution_key: str = "work-1",
    profile_id: str = "document_researcher",
    status: str = "completed",
    timeout_ms: int = 180_000,
    usage: Mapping[str, Any] | None = None,
    tool_policy_hash: str = "5aeac6974392a8bf819682225e8c28eeb210ebac41206be47a17c8894fb8b4ed",
    artifact_ids: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    packet = {
        "todo_id": todo_id,
        "attempt": attempt,
        "dispatch_id": dispatch_id,
        "execution_key": execution_key,
        "profile_id": profile_id,
        "status": status,
        "timeout_ms": timeout_ms,
        "usage": dict(usage or {"model_calls": 1}),
        "tool_policy_hash": tool_policy_hash,
    }
    if artifact_ids is not None:
        packet["artifact_ids"] = list(artifact_ids)
    return packet


DB_PROJECTION_REFERENCE_PACKET = reference_subagent_change_packet(timeout_ms=180_000)


def reference_task_orchestration_delta(
    *,
    run_id: str,
    task_version: int,
    packet: Mapping[str, Any],
    operation_id: str = "coordinator-wave",
    plan_revision: int = 0,
) -> TaskOrchestrationDelta:
    attempt_id = f"{run_id}:attempt:1"
    return TaskOrchestrationDelta(
        event_id=f"{attempt_id}:operation:{operation_id}:result",
        attempt_id=attempt_id,
        operation_id=operation_id,
        idempotency_key=f"subagent-history:{dispatch_id_from_packet(packet)}",
        observed_task_version=task_version,
        observed_plan_revision=plan_revision,
        subagent_changes=(dict(packet),),
        budget_usage={},
        pending_interrupt={"operation": "clear"},
        result={"status": "running"},
    )


def dispatch_id_from_packet(packet: Mapping[str, Any]) -> str:
    return str(packet.get("dispatch_id") or "dispatch-1")


def assert_subagent_change_matches_reference(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    normalized_actual = normalize_subagent_change(actual)
    normalized_expected = normalize_subagent_change(expected)
    for key, expected_value in normalized_expected.items():
        actual_value = normalized_actual.get(key)
        if actual_value != expected_value:
            raise AssertionError(f"subagent change field {key!r}: {actual_value!r} != {expected_value!r}")