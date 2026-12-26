from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select

_REPO_ROOT = Path(os.environ.get("ASKPDF_REPO_DIR", Path(__file__).resolve().parents[2]))
_LANGGRAPH_ROOT = _REPO_ROOT / "langgraph_runtime"
if str(_LANGGRAPH_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(_LANGGRAPH_ROOT.parent))

from langgraph_runtime.workflows.deep_research_nodes import project_task_subagent_history_entry

from app.db.models_sqlmodel import AgentRun, AgentTaskEvent, AgentTaskSubagentRun, AgentTaskTodo, AgentWorkflow
from app.services import agent_task_repository as repository
from app.services.agent_task_runtime_projection import apply_runtime_task_delta
from runtime_protocol.contracts import TaskOrchestrationDelta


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


@pytest.mark.asyncio
async def test_task_subagent_history_delta_persists_subagent_run(test_session_maker, sample_thread):
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id="runtime-subagent-history-workflow",
                name=f"Subagent history {uuid.uuid4()}",
                description="projection",
                visibility="builtin",
                is_builtin=True,
                framework="langgraph",
                builder_id="langgraph_graph",
                spec_json={"schema_version": 1, "workflow_id": "runtime-subagent-history-workflow"},
            ))
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="runtime-subagent-history-workflow",
        objective="Research safely",
        idempotency_key=str(uuid.uuid4()),
        config={
            "enabled_profiles": ["document_researcher"],
            "limits": {"max_model_calls": 10, "subagent_timeout_ms": 180_000},
        },
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json={"schema_version": 1},
        run_metadata_json={"run_kind": "agent_task"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    run = await repository.attach_run(task.id, run)
    task = await repository.get_task(task.id)
    assert task is not None
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentTaskTodo(
                task_id=task.id,
                id="todo-1",
                title="Collect evidence",
                profile_id="document_researcher",
                status="running",
                attempt=1,
                max_attempts=3,
                required=True,
            ))

    packet = project_task_subagent_history_entry(
        _packet(),
        state={
            "task_todos": [{"id": "todo-1", "profile_id": "document_researcher", "attempt": 1}],
            "task_limits": {"subagent_timeout_ms": 180_000},
            "task_enabled_profiles": ["document_researcher"],
        },
        work_items=[{
            "dispatch_id": "dispatch-1",
            "execution_key": "work-1",
            "timeout_ms": 180_000,
            "todo": {"id": "todo-1", "profile_id": "document_researcher"},
        }],
    )
    delta = TaskOrchestrationDelta(
        event_id=f"{run.id}:subagent-history",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="coordinator-wave",
        idempotency_key=f"subagent-history:{uuid.uuid4()}",
        observed_task_version=task.version,
        observed_plan_revision=0,
        subagent_changes=(packet,),
        budget_usage={},
        pending_interrupt={"operation": "clear"},
        result={"status": "running"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)

    async with test_session_maker() as session:
        subagent = (await session.execute(
            select(AgentTaskSubagentRun).where(AgentTaskSubagentRun.task_id == task.id)
        )).scalar_one()
        events = (await session.execute(
            select(AgentTaskEvent).where(
                AgentTaskEvent.task_id == task.id,
                AgentTaskEvent.event_type == "subagent.completed",
            )
        )).scalars().all()
    assert subagent.profile_id == "document_researcher"
    assert subagent.status == "completed"
    assert subagent.todo_id == "todo-1"
    assert events
    assert events[0].todo_id == "todo-1"