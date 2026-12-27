from __future__ import annotations

from datetime import timedelta

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_runtime import router_runtime
from langgraph_runtime.adapter import _result_from_graph
from langgraph_runtime.graph import NodeRegistry
from langgraph_runtime.time_utils import iso_utc_z, utc_now
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.enums import WorkflowNodeType
from langgraph_runtime.workflows.node_catalog import NODE_CATALOG
from langgraph_runtime.workflows.router_rag_state_contract import UndeclaredRouterRagStateWriteError
from langgraph_runtime.workflows.state import RouterRagState, merge_task_subagent_history
from langgraph_runtime.workflows.deep_research_nodes import project_task_subagent_history_entry
from runtime_protocol.subagent_projection_reference import (
    DB_PROJECTION_REFERENCE_PACKET,
    assert_subagent_change_matches_reference,
    normalize_subagent_change,
)

_STATE_ANNOTATIONS = set(RouterRagState.__annotations__)


def test_node_catalog_channels_are_declared_on_router_rag_state():
    missing: list[str] = []
    for node_type, metadata in NODE_CATALOG.items():
        for field in "state_reads", "state_writes", "parallel_state_writes":
            for key in metadata.get(field) or []:
                if key not in _STATE_ANNOTATIONS:
                    missing.append(f"{node_type}.{field}:{key}")
    assert not missing, "undeclared RouterRagState channels:\n" + "\n".join(sorted(missing))


@pytest.mark.asyncio
async def test_bound_registry_node_rejects_undeclared_state_writes():
    registry = NodeRegistry()
    original_planner = registry._nodes["planner"]

    async def bad_planner(_state, _config):
        return {"not_a_router_rag_state_channel": True}

    registry._nodes["planner"] = bad_planner
    try:
        bound = registry.get_for_spec({"id": "planner", "type": "planner"})
        with pytest.raises(UndeclaredRouterRagStateWriteError, match="not_a_router_rag_state_channel"):
            await bound({}, {"configurable": {"thread_id": "contract-reject"}})
    finally:
        registry._nodes["planner"] = original_planner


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
            "timeout_ms": 180_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher", "attempt": 1},
        }],
        "task_result_packets": [],
        "task_result_warnings": [],
        "task_result_gaps": [],
        "task_limits": {"subagent_timeout_ms": 180_000},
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
    assert history["timeout_ms"] == 180_000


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
    assert history_by_todo["todo-1"]["timeout_ms"] == 180_000
    assert history_by_todo["todo-2"]["timeout_ms"] == 95_000


@pytest.mark.asyncio
async def test_compiled_coordinator_and_adapter_match_db_projection_reference(monkeypatch: pytest.MonkeyPatch):
    services_by_state: dict[int, _CoordinatorServices] = {}

    def services_factory(_config, state):
        return services_by_state.setdefault(id(state), _CoordinatorServices(state))

    monkeypatch.setattr(deep_research_nodes, "services_from_config", services_factory)

    registry = NodeRegistry()

    async def worker(_state):
        return {
            "task_result_packets": [_raw_result_packet()],
            "task_work_items": [],
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("worker", worker)
    graph.add_node(
        "coordinator",
        registry.get_for_spec({
            "id": "coordinator",
            "type": WorkflowNodeType.DEEP_COORDINATOR.value,
        }),
    )
    graph.add_edge(START, "worker")
    graph.add_edge("worker", "coordinator")
    graph.add_edge("coordinator", END)
    result = await graph.compile().ainvoke(_coordinator_invoke_state())

    assert len(result.get("task_subagent_history") or []) == 1
    history_entry = normalize_subagent_change(result["task_subagent_history"][0])
    assert_subagent_change_matches_reference(history_entry, DB_PROJECTION_REFERENCE_PACKET)

    runtime_result = _result_from_graph({
        "status": "completed",
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "task_subagent_history": result["task_subagent_history"],
        "task_todos": [{"id": "todo-1", "status": "completed"}],
    })
    assert runtime_result.orchestration_delta is not None
    adapter_change = normalize_subagent_change(runtime_result.orchestration_delta.subagent_changes[0])
    assert_subagent_change_matches_reference(adapter_change, DB_PROJECTION_REFERENCE_PACKET)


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
    registry = NodeRegistry()
    now = utc_now()

    graph = StateGraph(RouterRagState)
    graph.add_node(
        "serial_dispatch",
        registry.get_for_spec({"id": "serial_dispatch", "type": WorkflowNodeType.SERIAL_DISPATCH.value}),
    )
    graph.add_edge(START, "serial_dispatch")
    graph.add_edge("serial_dispatch", END)
    checkpointer = InMemorySaver()
    app = graph.compile(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": "dispatch-deadline-contract"}}
    seeded = await app.ainvoke({
        "agent_run_id": "run-dispatch-deadline",
        "question": "dispatch deadline contract",
        "use_web_search": True,
        "available_worker_nodes": [{"id": "web_worker", "type": "web_worker"}],
        "work_item_proposals": [{
            "worker_node_id": "web_worker",
            "worker_type": "web_worker",
            "query": "dispatch deadline contract",
            "timeout_ms": 60_000,
        }],
    }, config=config)
    deadline = seeded["dispatch_deadline_epoch_ms"]
    started = seeded["dispatch_started_epoch_ms"]
    assert deadline > 0
    assert started > 0
    assert seeded.get("work_items")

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