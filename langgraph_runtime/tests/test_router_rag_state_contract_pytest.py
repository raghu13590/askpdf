from __future__ import annotations

import ast
from pathlib import Path

import pytest
from langgraph.graph import END, START, StateGraph

from langgraph_runtime.adapter import _result_from_graph
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.node_catalog import NODE_CATALOG
from langgraph_runtime.workflows.state import RouterRagState, merge_task_subagent_history
from langgraph_runtime.workflows.deep_research_nodes import project_task_subagent_history_entry

_REPO_ROOT = Path(__file__).resolve().parents[2]
_STATE_ANNOTATIONS = set(RouterRagState.__annotations__)
_NODE_RETURN_SCAN_FILES = (
    _REPO_ROOT / "langgraph_runtime" / "graph.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "deep_research_nodes.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "answer_nodes.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "auto_nodes.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "corrective_nodes.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "hitl_runtime.py",
    _REPO_ROOT / "langgraph_runtime" / "workflows" / "workers.py",
)
_IGNORED_STATE_KEYS = frozenset({"workflow_budget"})


def _catalog_state_keys() -> set[str]:
    keys: set[str] = set()
    for metadata in NODE_CATALOG.values():
        for bucket in ("state_reads", "state_writes", "parallel_state_writes"):
            keys.update(str(key) for key in (metadata.get(bucket) or []))
    return keys


def test_node_catalog_channels_are_declared_on_router_rag_state():
    missing: list[str] = []
    for node_type, metadata in NODE_CATALOG.items():
        for field in "state_reads", "state_writes", "parallel_state_writes":
            for key in metadata.get(field) or []:
                if key not in _STATE_ANNOTATIONS:
                    missing.append(f"{node_type}.{field}:{key}")
    assert not missing, "undeclared RouterRagState channels:\n" + "\n".join(sorted(missing))


def _top_level_dict_keys(expr: ast.AST | None) -> set[str]:
    if expr is None:
        return set()
    if isinstance(expr, ast.Dict):
        return {
            str(key.value)
            for key in expr.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "dict":
        return set()
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
        return _top_level_dict_keys(expr.left) | _top_level_dict_keys(expr.right)
    return set()


class _NodeReturnVisitor(ast.NodeVisitor):
    def __init__(self, *, path: Path) -> None:
        self.path = path
        self.keys: set[str] = set()

    def visit_Return(self, node: ast.Return) -> None:
        self.keys |= _top_level_dict_keys(node.value)
        self.generic_visit(node)


def _scan_node_state_writes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    visitor = _NodeReturnVisitor(path=path)
    visitor.visit(tree)
    return visitor.keys


def test_registered_node_entrypoints_only_return_declared_state_keys():
    catalog_keys = _catalog_state_keys()
    undeclared: list[str] = []
    for path in _NODE_RETURN_SCAN_FILES:
        returned = _scan_node_state_writes(path)
        for key in sorted(returned):
            if key in _IGNORED_STATE_KEYS or key not in catalog_keys:
                continue
            if key not in _STATE_ANNOTATIONS:
                undeclared.append(f"{path.relative_to(_REPO_ROOT)}:{key}")
    assert not undeclared, "undeclared state keys returned from nodes:\n" + "\n".join(undeclared)


def _packet(*, dispatch_id="dispatch-1", work_id="work-1", todo_id="todo-1", attempt=1, status="completed"):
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


@pytest.mark.asyncio
async def test_compiled_router_rag_state_coordinator_preserves_subagent_history(monkeypatch):
    services_by_state: dict[int, _CoordinatorServices] = {}

    def services_factory(_config, state):
        return services_by_state.setdefault(id(state), _CoordinatorServices(state))

    monkeypatch.setattr(deep_research_nodes, "services_from_config", services_factory)

    async def worker(_state):
        return {
            "task_result_packets": [_packet()],
            "task_work_items": [],
        }

    graph = StateGraph(RouterRagState)
    graph.add_node("worker", worker)
    graph.add_node("coordinator", deep_research_nodes.deep_coordinator)
    graph.add_edge(START, "worker")
    graph.add_edge("worker", "coordinator")
    graph.add_edge("coordinator", END)
    app = graph.compile()

    result = await app.ainvoke({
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
        "question": "test",
        "browser_access_mode": "off",
    })

    assert result["task_result_packets"] == []
    assert len(result.get("task_subagent_history") or []) == 1
    history = result["task_subagent_history"][0]
    assert history["todo_id"] == "todo-1"
    assert history["profile_id"] == "document_researcher"
    assert history["status"] == "completed"
    assert history["dispatch_id"] == "dispatch-1"
    assert history["execution_key"] == "work-1"


def test_adapter_emits_subagent_changes_from_task_subagent_history():
    packet = project_task_subagent_history_entry(
        _packet(),
        state={
            "task_todos": [{"id": "todo-1", "profile_id": "document_researcher"}],
            "task_limits": {"subagent_timeout_ms": 120_000},
            "task_enabled_profiles": ["document_researcher"],
            "browser_access_mode": "off",
        },
        work_items=[{
            "dispatch_id": "dispatch-1",
            "execution_key": "work-1",
            "timeout_ms": 120_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher"},
        }],
    )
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
    assert changes[0]["profile_id"] == "document_researcher"
    assert changes[0]["status"] == "completed"
    assert changes[0]["todo_id"] == "todo-1"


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


def test_merge_task_subagent_history_upserts_by_identity():
    first = project_task_subagent_history_entry(
        _packet(status="failed"),
        state={"task_todos": [{"id": "todo-1", "profile_id": "document_researcher"}], "task_limits": {}, "browser_access_mode": "off"},
        work_items=[],
    )
    second = project_task_subagent_history_entry(
        _packet(status="completed"),
        state={"task_todos": [{"id": "todo-1", "profile_id": "document_researcher"}], "task_limits": {}, "browser_access_mode": "off"},
        work_items=[],
    )
    merged = merge_task_subagent_history([first], [second])
    assert len(merged) == 1
    assert merged[0]["status"] == "completed"