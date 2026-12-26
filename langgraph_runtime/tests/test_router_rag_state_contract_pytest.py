from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_runtime import router_runtime
from langgraph_runtime.adapter import _result_from_graph
from langgraph_runtime.time_utils import iso_utc_z, utc_now
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.node_catalog import NODE_CATALOG
from langgraph_runtime.workflows.state import RouterRagState, merge_task_subagent_history
from langgraph_runtime.workflows.deep_research_nodes import project_task_subagent_history_entry
from langgraph_runtime.workflows.state_contract_scan import collect_all_registered_node_state_writes
from runtime_protocol.subagent_projection_reference import (
    DB_PROJECTION_REFERENCE_PACKET,
    assert_subagent_change_matches_reference,
    normalize_subagent_change,
    reference_subagent_change_packet,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_STATE_ANNOTATIONS = set(RouterRagState.__annotations__)
_IGNORED_STATE_KEYS = frozenset({"workflow_budget"})
_NODE_RETURN_SCAN_FILES = (
    "langgraph_runtime/graph.py",
    "langgraph_runtime/workflows/deep_research_nodes.py",
    "langgraph_runtime/workflows/answer_nodes.py",
    "langgraph_runtime/workflows/auto_nodes.py",
    "langgraph_runtime/workflows/hitl_runtime.py",
)


def test_node_catalog_channels_are_declared_on_router_rag_state():
    missing: list[str] = []
    for node_type, metadata in NODE_CATALOG.items():
        for field in "state_reads", "state_writes", "parallel_state_writes":
            for key in metadata.get(field) or []:
                if key not in _STATE_ANNOTATIONS:
                    missing.append(f"{node_type}.{field}:{key}")
    assert not missing, "undeclared RouterRagState channels:\n" + "\n".join(sorted(missing))


def test_registered_node_entrypoints_only_write_declared_router_rag_state_keys():
    writes = collect_all_registered_node_state_writes(_REPO_ROOT, _NODE_RETURN_SCAN_FILES)
    undeclared: list[str] = []
    for location, keys in sorted(writes.items()):
        for key in sorted(keys):
            if key in _IGNORED_STATE_KEYS:
                continue
            if key not in _STATE_ANNOTATIONS:
                undeclared.append(f"{location}:{key}")
    assert not undeclared, "undeclared RouterRagState writes from nodes:\n" + "\n".join(undeclared)


def test_structural_scan_would_fail_if_task_subagent_history_removed_from_state():
    writes = collect_all_registered_node_state_writes(_REPO_ROOT, _NODE_RETURN_SCAN_FILES)
    coordinator_keys = writes.get("deep_research_nodes.py:deep_coordinator", set())
    assert "task_subagent_history" in coordinator_keys
    declared_without = _STATE_ANNOTATIONS - {"task_subagent_history"}
    leaked = coordinator_keys - declared_without - _IGNORED_STATE_KEYS
    assert leaked == {"task_subagent_history"}


def _raw_result_packet(
    *,
    dispatch_id="dispatch-1",
    work_id="work-1",
    todo_id="todo-1",
    attempt=1,
    status="completed",
):
    return {
        "dispatch_id": dispatch_id,
        "execution_key": work_id,
        "work_id": work_id,
        "attempt": attempt,
        "status": status,
        "todo_id": todo_id,
        "profile_id": "document_researcher",
        "artifact_ids": ["art-1"],
        "usage": {"model_calls": 1},
    }


class _NoopCancellation:
    async def requested(self):
        return False


class _CoordinatorServices:
    cancellation = _NoopCancellation()
    events = None

    def __init__(self, state):
        self.state = state
        self.recorded: list[dict] = []

    async def record_result_packets(self, packets):
        self.recorded.extend(packets)
        todos = [dict(todo) for todo in self.state.get("task_todos") or []]
        by_id = {str(todo["id"]): todo for todo in todos}
        for packet in packets:
            todo = by_id[str(packet["todo_id"])]
            if packet["status"] == "completed":
                todo["status"] = "completed"
        self.state["task_todos"] = todos
        return todos

    async def assemble_artifact_context(self, _compact):
        return {}

    async def pause_requested(self):
        return False

    async def budget_boundary(self):
        return None

    async def budget_snapshot(self):
        return {}

    async def pending_course_corrections(self):
        return []


def _coordinator_invoke_state(**overrides):
    base = {
        "task_todos": [{"id": "todo-1", "status": "running", "attempt": 1, "profile_id": "document_researcher", "dependency_ids": []}],
        "task_work_items": [{
            "dispatch_id": "dispatch-1",
            "execution_key": "work-1",
            "timeout_ms": 120_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher", "attempt": 1},
        }],
        "task_result_packets": [],
        "task_result_warnings": [],
        "task_result_gaps": [],
        "task_limits": {"subagent_timeout_ms": 120_000},
        "task_enabled_profiles": ["document_researcher"],
        "question": "test",
        "browser_access_mode": "off",
    }
    base.update(overrides)
    return base


@pytest.mark.asyncio
async def test_compiled_router_rag_state_coordinator_preserves_subagent_history(monkeypatch):
    services_by_state: dict[int, _CoordinatorServices] = {}

    def services_factory(_config, state):
        return services_by_state.setdefault(id(state), _CoordinatorServices(state))

    monkeypatch.setattr(deep_research_nodes, "services_from_config", services_factory)

    async def worker(_state):
        return {
            "task_result_packets": [_raw_result_packet()],
            "task_work_items": [],
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("worker", worker)
    graph.add_node("coordinator", deep_research_nodes.deep_coordinator)
    graph.add_edge(START, "worker")
    graph.add_edge("worker", "coordinator")
    graph.add_edge("coordinator", END)
    app = graph.compile()

    result = await app.ainvoke(_coordinator_invoke_state())

    assert result["task_result_packets"] == []
    assert len(result.get("task_subagent_history") or []) == 1
    history = result["task_subagent_history"][0]
    assert history["todo_id"] == "todo-1"
    assert history["profile_id"] == "document_researcher"
    assert history["status"] == "completed"
    assert history["timeout_ms"] == 120_000


@pytest.mark.asyncio
async def test_compiled_graph_retains_subagent_history_across_two_coordinator_waves(monkeypatch):
    services_by_state: dict[int, _CoordinatorServices] = {}

    def services_factory(_config, state):
        return services_by_state.setdefault(id(state), _CoordinatorServices(state))

    monkeypatch.setattr(deep_research_nodes, "services_from_config", services_factory)

    async def worker_one(_state):
        return {"task_result_packets": [_raw_result_packet(todo_id="todo-1")], "task_work_items": []}

    async def worker_two(state):
        todos = [dict(todo) for todo in state.get("task_todos") or []]
        todos.append({"id": "todo-2", "status": "running", "attempt": 1, "profile_id": "document_researcher", "dependency_ids": []})
        return {
            "task_todos": todos,
            "task_work_items": [{
                "dispatch_id": "dispatch-2",
                "execution_key": "work-2",
                "timeout_ms": 95_000,
                "todo": {"id": "todo-2", "profile_id": "document_researcher", "attempt": 1},
            }],
            "task_result_packets": [_raw_result_packet(todo_id="todo-2", dispatch_id="dispatch-2", work_id="work-2")],
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("worker_one", worker_one)
    graph.add_node("coordinator_one", deep_research_nodes.deep_coordinator)
    graph.add_node("worker_two", worker_two)
    graph.add_node("coordinator_two", deep_research_nodes.deep_coordinator)
    graph.add_edge(START, "worker_one")
    graph.add_edge("worker_one", "coordinator_one")
    graph.add_edge("coordinator_one", "worker_two")
    graph.add_edge("worker_two", "coordinator_two")
    graph.add_edge("coordinator_two", END)
    result = await graph.compile().ainvoke(_coordinator_invoke_state())

    history_by_todo = {row["todo_id"]: row for row in result.get("task_subagent_history") or []}
    assert set(history_by_todo) == {"todo-1", "todo-2"}
    assert history_by_todo["todo-1"]["timeout_ms"] == 120_000
    assert history_by_todo["todo-2"]["timeout_ms"] == 95_000


def test_adapter_subagent_changes_match_db_projection_reference():
    packet = project_task_subagent_history_entry(
        _raw_result_packet(),
        state={
            **_coordinator_invoke_state(),
            "task_limits": {"subagent_timeout_ms": 180_000},
        },
        work_items=[{
            "dispatch_id": "dispatch-1",
            "execution_key": "work-1",
            "timeout_ms": 180_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher"},
        }],
    )
    assert_subagent_change_matches_reference(
        normalize_subagent_change(packet),
        DB_PROJECTION_REFERENCE_PACKET,
    )
    runtime_result = _result_from_graph({
        "status": "completed",
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "task_subagent_history": [packet],
        "task_todos": [{"id": "todo-1", "status": "completed"}],
    })
    changes = runtime_result.orchestration_delta.subagent_changes
    assert_subagent_change_matches_reference(
        normalize_subagent_change(changes[0]),
        DB_PROJECTION_REFERENCE_PACKET,
    )


def test_adapter_subagent_changes_match_reference_contract():
    packet = project_task_subagent_history_entry(
        _raw_result_packet(),
        state=_coordinator_invoke_state(),
        work_items=[{
            "dispatch_id": "dispatch-1",
            "execution_key": "work-1",
            "timeout_ms": 120_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher"},
        }],
    )
    reference = reference_subagent_change_packet(timeout_ms=120_000)
    assert_subagent_change_matches_reference(normalize_subagent_change(packet), reference)

    runtime_result = _result_from_graph({
        "status": "completed",
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "task_subagent_history": [packet],
        "task_todos": [{"id": "todo-1", "status": "completed"}],
    })
    assert runtime_result.orchestration_delta is not None
    changes = runtime_result.orchestration_delta.subagent_changes
    assert len(changes) == 1
    assert_subagent_change_matches_reference(normalize_subagent_change(changes[0]), reference)


def test_skipped_subagent_packets_project_to_cancelled_history():
    packet = project_task_subagent_history_entry(
        _raw_result_packet(status="skipped"),
        state=_coordinator_invoke_state(),
        work_items=[],
    )
    assert packet["status"] == "cancelled"


@pytest.mark.asyncio
async def test_compiled_router_rag_state_preserves_budget_and_canvas_channels():
    async def seed(_state):
        return {
            "task_budget_boundary": {"status": "requested", "dimensions": ["model_calls"]},
            "task_budget_review_route": "continue",
            "task_canvas_publish_required": True,
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("seed", seed)
    graph.add_edge(START, "seed")
    graph.add_edge("seed", END)
    result = await graph.compile().ainvoke({})
    assert result["task_budget_boundary"]["status"] == "requested"
    assert result["task_budget_review_route"] == "continue"
    assert result["task_canvas_publish_required"] is True


@pytest.mark.asyncio
async def test_dispatch_deadline_survives_compiled_graph_pause_resume(monkeypatch: pytest.MonkeyPatch):
    now = utc_now()
    deadline = int((now + timedelta(minutes=5)).timestamp() * 1000)
    started = int(now.timestamp() * 1000)

    async def seed(_state):
        return {
            "dispatch_id": "dispatch-1",
            "dispatch_deadline_epoch_ms": deadline,
            "dispatch_started_epoch_ms": started,
            "dispatch_node_id": "serial_dispatch",
            "work_item": {
                "dispatch_id": "dispatch-1",
                "worker_node_id": "web_worker",
                "worker_type": "web_worker",
            },
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("seed", seed)
    graph.add_edge(START, "seed")
    graph.add_edge("seed", END)
    checkpointer = InMemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "dispatch-deadline-contract"}}
    seeded = await app.ainvoke({}, config=config)
    assert seeded["dispatch_deadline_epoch_ms"] == deadline

    monkeypatch_now = now
    monkeypatch.setattr(router_runtime, "utc_now", lambda: monkeypatch_now)
    command = router_runtime._resume_command(
        {
            "interrupt_id": "approval",
            "requested_at": iso_utc_z(monkeypatch_now - timedelta(minutes=10)),
            "decision": {"action": "approve"},
        },
        seeded,
        config,
    )
    assert command.update["dispatch_deadline_epoch_ms"] > int(monkeypatch_now.timestamp() * 1000)
    resumed = await app.ainvoke(Command(update=command.update), config=config)
    assert resumed["dispatch_deadline_epoch_ms"] == command.update["dispatch_deadline_epoch_ms"]
    assert resumed["dispatch_started_epoch_ms"] == started


def test_merge_task_subagent_history_upserts_by_identity():
    state = _coordinator_invoke_state()
    first = project_task_subagent_history_entry(
        _raw_result_packet(status="failed"),
        state=state,
        work_items=[],
    )
    second = project_task_subagent_history_entry(
        _raw_result_packet(status="completed"),
        state=state,
        work_items=[],
    )
    merged = merge_task_subagent_history([first], [second])
    assert len(merged) == 1
    assert merged[0]["status"] == "completed"