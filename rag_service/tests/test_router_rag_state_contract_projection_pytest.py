from __future__ import annotations

import uuid
from dataclasses import replace

import pytest
from sqlalchemy import select

from app.db.models_sqlmodel import AgentRun, AgentTaskEvent, AgentTaskSubagentRun, AgentTaskTodo, AgentWorkflow
from app.services import agent_task_repository as repository
from app.services.agent_task_runtime_projection import apply_runtime_task_delta
from runtime_protocol.subagent_projection_reference import (
    DB_PROJECTION_REFERENCE_PACKET,
    reference_task_orchestration_delta,
)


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
                description="Gather supporting sources",
                completion_criteria="At least one cited artifact",
                profile_id="document_researcher",
                status="running",
                attempt=1,
                max_attempts=3,
                required=True,
            ))

    packet = dict(DB_PROJECTION_REFERENCE_PACKET)
    delta = replace(
        reference_task_orchestration_delta(
            run_id=run.id,
            task_version=task.version,
            packet=packet,
        ),
        idempotency_key=f"subagent-history:{uuid.uuid4()}",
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
    assert subagent.tool_policy_hash == packet["tool_policy_hash"]
    assert events
    assert events[0].todo_id == "todo-1"