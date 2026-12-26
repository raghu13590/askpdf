"""Runtime enforcement for RouterRagState updates emitted by graph nodes."""

from __future__ import annotations

from typing import Any, Mapping

from langgraph.types import Command

from langgraph_runtime.workflows.state import RouterRagState

ROUTER_RAG_STATE_FIELD_NAMES = frozenset(RouterRagState.__annotations__)


class UndeclaredRouterRagStateWriteError(Exception):
    """A node returned keys that are not declared on RouterRagState."""

    def __init__(
        self,
        *,
        node_id: str,
        node_type: str | None,
        undeclared_keys: frozenset[str],
    ) -> None:
        self.node_id = node_id
        self.node_type = node_type
        self.undeclared_keys = undeclared_keys
        keys = ", ".join(sorted(undeclared_keys))
        label = node_id if not node_type else f"{node_id} ({node_type})"
        super().__init__(f"node {label} wrote undeclared RouterRagState keys: {keys}")


def enforce_router_rag_state_update(
    update: Mapping[str, Any] | None,
    *,
    node_id: str,
    node_type: str | None = None,
) -> None:
    if not update:
        return
    undeclared = frozenset(update) - ROUTER_RAG_STATE_FIELD_NAMES
    if undeclared:
        raise UndeclaredRouterRagStateWriteError(
            node_id=node_id,
            node_type=node_type,
            undeclared_keys=undeclared,
        )


def enforce_node_return(
    value: Any,
    *,
    node_id: str,
    node_type: str | None = None,
) -> None:
    if isinstance(value, Command):
        enforce_router_rag_state_update(value.update, node_id=node_id, node_type=node_type)
        return
    if isinstance(value, dict):
        enforce_router_rag_state_update(value, node_id=node_id, node_type=node_type)