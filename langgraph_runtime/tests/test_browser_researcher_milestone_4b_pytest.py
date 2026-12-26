from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from langgraph_runtime.agent.tool_registry import NODE_DEEP_RESEARCH_SUBAGENT, validate_tool_call_allowed
from langgraph_runtime.adapter import LangGraphRuntimeAdapter
from langgraph_runtime.models.deep_research import AgentTaskCreateRequest, SubagentProfileId
from langgraph_runtime.workflows.deep_research_execution import (
    CallbackCancellationToken,
    DeepResearchExecutionServices,
    TodoRecord,
    runtime_execution_services_factory,
)
from langgraph.graph import END, START, StateGraph

from langgraph_runtime.workflows.state import RouterRagState, merge_task_result_packets
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from langgraph_runtime.workflows.deep_research_nodes import BROWSER_MCP_TOOL_NAMES, _permitted_profile_tools


@pytest.mark.parametrize("tool_name", sorted(BROWSER_MCP_TOOL_NAMES))
def test_node_catalog_allows_browser_tools_for_subagent(tool_name: str):
    validate_tool_call_allowed(
        tool_name,
        caller_node=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_node_type=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_capabilities=["task_delegate", "retrieval_web"],
    )


def test_permitted_profile_tools_for_browser_researcher():
    state = {
        "browser_access_mode": "on",
        "allowed_tool_ids": [
            "browser_navigate",
            "browser_snapshot",
            "browser_act",
            "browser_read",
            "browser_save_to_thread",
        ],
        "task_orchestration": {
            "tool_policy": {
                "role_tools": {
                    "browser_researcher": list(BROWSER_MCP_TOOL_NAMES),
                },
            },
        },
    }
    permitted = _permitted_profile_tools(state, "browser_researcher")
    assert set(permitted) == set(BROWSER_MCP_TOOL_NAMES)


def test_permitted_profile_tools_empty_when_browser_mode_off():
    state = {
        "browser_access_mode": "off",
        "allowed_tool_ids": ["browser_navigate"],
        "task_orchestration": {
            "tool_policy": {
                "role_tools": {"browser_researcher": list(BROWSER_MCP_TOOL_NAMES)},
            },
        },
    }
    assert _permitted_profile_tools(state, "browser_researcher") == ()


def test_langgraph_adapter_permissions_fail_closed_without_frozen_mode():
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        LangGraphRuntimeAdapter._task_browser_access_mode({})


def test_langgraph_create_request_browser_profile_rules():
    req = AgentTaskCreateRequest(
        definition_id="deep_research_agent",
        objective="Browse",
        llm_model="test/model",
        browser_access_mode="ask",
    )
    assert SubagentProfileId.BROWSER in req.enabled_profiles


def test_thread_documents_from_browser_save_outputs():
    from langgraph_runtime.workflows.deep_research_nodes import _thread_documents_from_tool_outputs

    file_hash = "a" * 32
    docs = _thread_documents_from_tool_outputs([{
        "ok": True,
        "trace": {"tool_name": "browser_save_to_thread"},
        "sources": [{"file_hash": file_hash, "title": "Saved page", "url": "https://example.com"}],
    }])
    assert docs == [{"document_id": file_hash, "file_name": "Saved page"}]


def _scheduler_services(*, schedule_ready, list_todos, block_todos=None) -> DeepResearchExecutionServices:
    services = DeepResearchExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=CallbackCancellationToken(lambda: False),
        events=None,
        memory=None,
    )
    services.schedule_ready = schedule_ready
    services.list_todos = list_todos
    if block_todos is not None:
        services.block_todos = block_todos
    services.budget_snapshot = AsyncMock(return_value={})
    return services


def _runtime_scheduler_config():
    return {
        "configurable": {
            "deep_research_services_factory": runtime_execution_services_factory,
            "cancellation_checker": lambda: False,
        },
    }


def _default_task_budget_usage():
    return {
        "tranche_index": 1,
        "tranche_limits": {
            "model_calls": 10,
            "model_tokens": 1000,
            "tool_calls": 10,
            "elapsed_active_ms": 1000,
        },
        "tranche_usage": {
            "model_calls": 0,
            "model_tokens": 0,
            "tool_calls": 0,
            "elapsed_active_ms": 0,
        },
        "lifetime_usage": {
            "model_calls": 0,
            "model_tokens": 0,
            "tool_calls": 0,
            "elapsed_active_ms": 0,
        },
    }


def _todo_row(*, todo_id: str, profile_id: str, status: str = "pending", dependency_ids=None, priority: int = 50):
    return {
        "id": todo_id,
        "profile_id": profile_id,
        "status": status,
        "dependency_ids": list(dependency_ids or []),
        "priority": priority,
        "attempt": 0 if status == "pending" else 1,
        "max_attempts": 2,
        "required": True,
    }


@pytest.mark.asyncio
async def test_scheduler_blocks_browser_researcher_when_mode_off(monkeypatch):
    from langgraph_runtime.workflows import deep_research_nodes

    blocked: list[str] = []
    ready_todo = TodoRecord(id="todo-browser", profile_id="browser_researcher", status="pending", attempt=0)
    todos = [ready_todo]

    async def list_todos(_task_id):
        return list(todos)

    async def block(_task_id, todo_ids, *, reason=""):
        blocked.extend(todo_ids)
        for todo in todos:
            if todo.id in todo_ids:
                todo.status = "blocked"

    services = _scheduler_services(
        schedule_ready=AsyncMock(return_value=[]),
        list_todos=list_todos,
        block_todos=block,
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda _config, _state: services)

    state = {
        "agent_task_id": "task-1",
        "browser_access_mode": "off",
        "task_limits": {"max_concurrency": 2, "max_fanout": 2},
    }
    result = await deep_research_nodes.deep_task_scheduler(state, {"configurable": {}})
    assert blocked == ["todo-browser"]
    assert result["task_work_items"] == []


@pytest.mark.asyncio
async def test_scheduler_serializes_multiple_browser_researcher_todos():
    from langgraph_runtime.workflows import deep_research_nodes

    state = {
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "browser_access_mode": "on",
        "web_search_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4, "max_todos": 50},
        "task_plan_revision": 1,
        "task_budget_usage": _default_task_budget_usage(),
        "task_todos": [
            _todo_row(todo_id="b1", profile_id="browser_researcher", priority=100),
            _todo_row(todo_id="b2", profile_id="browser_researcher", priority=90),
        ],
    }
    result = await deep_research_nodes.deep_task_scheduler(state, _runtime_scheduler_config())
    browser_items = [
        item for item in result["task_work_items"]
        if item["todo"]["profile_id"] == "browser_researcher"
    ]
    assert len(browser_items) == 1
    assert browser_items[0]["todo"]["id"] == "b1"
    by_id = {row["id"]: row for row in result["task_todos"]}
    assert by_id["b1"]["status"] == "running"
    assert by_id["b2"]["status"] == "pending"


@pytest.mark.asyncio
async def test_scheduler_dispatches_browser_researcher_after_prerequisites_complete():
    from langgraph_runtime.workflows import deep_research_nodes

    state = {
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "browser_access_mode": "on",
        "web_search_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4, "max_todos": 50},
        "task_plan_revision": 1,
        "task_budget_usage": _default_task_budget_usage(),
        "task_todos": [
            _todo_row(todo_id="doc", profile_id="document_researcher", status="completed"),
            _todo_row(todo_id="browser", profile_id="browser_researcher", dependency_ids=["doc"], priority=100),
        ],
    }
    result = await deep_research_nodes.deep_task_scheduler(state, _runtime_scheduler_config())
    assert len(result["task_work_items"]) == 1
    assert result["task_work_items"][0]["todo"]["id"] == "browser"
    by_id = {row["id"]: row for row in result["task_todos"]}
    assert by_id["browser"]["status"] == "running"


@pytest.mark.asyncio
async def test_scheduler_holds_second_browser_while_first_still_running():
    from langgraph_runtime.workflows import deep_research_nodes

    state = {
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "browser_access_mode": "on",
        "web_search_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4, "max_todos": 50},
        "task_plan_revision": 1,
        "task_budget_usage": _default_task_budget_usage(),
        "task_todos": [
            _todo_row(todo_id="b1", profile_id="browser_researcher", status="running", priority=100),
            _todo_row(todo_id="b2", profile_id="browser_researcher", priority=90),
        ],
    }
    result = await deep_research_nodes.deep_task_scheduler(state, _runtime_scheduler_config())
    assert result["task_work_items"] == []
    by_id = {row["id"]: row for row in result["task_todos"]}
    assert by_id["b1"]["status"] == "running"
    assert by_id["b2"]["status"] == "pending"


def _stranded_scheduler_initial_state() -> dict:
    return {
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "browser_access_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4, "max_todos": 50},
        "task_plan_revision": 1,
        "task_budget_usage": _default_task_budget_usage(),
        "task_todos": [
            _todo_row(
                todo_id="stranded",
                profile_id="browser_researcher",
                status="running",
                priority=100,
            ),
        ],
        "task_scheduler_idle_passes": 0,
    }


@pytest.mark.asyncio
async def test_scheduler_no_progress_guard_fails_stranded_running_todo_compiled_graph():
    from langgraph_runtime.workflows import deep_research_nodes

    graph = StateGraph(RouterRagState)
    graph.add_node("scheduler", deep_research_nodes.deep_task_scheduler)
    graph.add_edge(START, "scheduler")
    graph.add_conditional_edges(
        "scheduler",
        lambda state: "scheduler" if not state.get("task_work_items") else END,
        {"scheduler": "scheduler", END: END},
    )
    app = graph.compile()
    config = _runtime_scheduler_config()
    with pytest.raises(AgentRuntimeError) as error:
        await app.ainvoke(_stranded_scheduler_initial_state(), config=config)
    assert error.value.code == "deep_research_scheduler_no_progress"


def _packet_from_work_item(item):
    todo = item["todo"]
    return {
        "task_id": item["task_id"],
        "todo_id": todo["id"],
        "dispatch_id": item["dispatch_id"],
        "execution_key": item["execution_key"],
        "attempt": todo.get("attempt") or 1,
        "status": "completed",
        "summary": f"completed {todo['id']}",
        "artifact_ids": [],
        "usage": {},
        "retryable": False,
    }


async def _compiled_graph_worker_node(state, config):
    items = [item for item in state.get("task_work_items") or [] if isinstance(item, dict)]
    if not items:
        return {}
    return {
        "task_work_item": items[0],
        "task_result_packets": merge_task_result_packets(
            list(state.get("task_result_packets") or []),
            [_packet_from_work_item(items[0])],
        ),
    }


async def _compiled_graph_stub_synthesizer(_state, config):
    del config
    return {"final_answer": "synthesis complete"}


def _doc_web_browser_initial_state() -> dict:
    return {
        "agent_task_id": "task-1",
        "agent_run_id": "run-1",
        "question": "research question",
        "browser_access_mode": "on",
        "web_search_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4, "max_todos": 50, "max_replans": 0},
        "task_plan_revision": 1,
        "task_run_plan_count": 1,
        "task_todos": [
            _todo_row(todo_id="doc", profile_id="document_researcher", priority=100),
            _todo_row(todo_id="web", profile_id="web_researcher", dependency_ids=["doc"], priority=90),
            _todo_row(todo_id="browser", profile_id="browser_researcher", dependency_ids=["web"], priority=80),
        ],
        "task_result_packets": [],
        "task_result_warnings": [],
        "task_result_gaps": [],
        "task_scheduler_idle_passes": 0,
        "task_budget_usage": _default_task_budget_usage(),
    }


def _build_doc_web_browser_compiled_graph(deep_research_nodes):
    graph = StateGraph(RouterRagState)
    graph.add_node("scheduler", deep_research_nodes.deep_task_scheduler)
    graph.add_node("worker", _compiled_graph_worker_node)
    graph.add_node("coordinator", deep_research_nodes.deep_coordinator)
    graph.add_node("synthesizer", _compiled_graph_stub_synthesizer)
    graph.add_edge(START, "scheduler")
    graph.add_conditional_edges(
        "scheduler",
        lambda state: "worker" if state.get("task_work_items") else "coordinator",
        {"worker": "worker", "coordinator": "coordinator"},
    )
    graph.add_edge("worker", "coordinator")
    graph.add_conditional_edges(
        "coordinator",
        deep_research_nodes.deep_task_route,
        {
            "dispatch_more": "scheduler",
            "synthesize": "synthesizer",
            "replan": END,
            "pause": END,
            "fail": END,
        },
    )
    graph.add_edge("synthesizer", END)
    return graph.compile()


@pytest.mark.asyncio
async def test_deep_research_plan_with_doc_web_browser_reaches_synthesis_compiled_graph():
    from langgraph_runtime.workflows import deep_research_nodes

    app = _build_doc_web_browser_compiled_graph(deep_research_nodes)
    result = await app.ainvoke(_doc_web_browser_initial_state(), config=_runtime_scheduler_config())
    assert result["final_answer"] == "synthesis complete"
    assert {row["status"] for row in result["task_todos"]} == {"completed"}