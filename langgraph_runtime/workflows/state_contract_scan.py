"""AST helpers for RouterRagState structural contract checks."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Iterable

_UPDATE_BINDINGS = frozenset({
    "update",
    "planner_update",
    "canvas_update",
    "channel_update",
})

GRAPH_REGISTRY_NODE_METHODS = frozenset({
    "context_loader",
    "planner",
    "router",
    "retrieval_worker",
    "thread_conversation_history_worker",
    "durable_memory_worker",
    "thread_events_worker",
    "web_worker",
    "evidence_evaluator",
    "replanner",
    "direct_answer",
    "synthesizer",
    "finalizer",
    "hitl_gate",
    "parallel_dispatch",
    "serial_dispatch",
    "aggregator",
    "answer_evaluator",
    "answer_reviser",
    "retrieval_quality_grader",
    "grounded_answer_verifier",
    "auto_orchestrator",
    "workflow_delegate",
    "delegate_synthesizer",
})

FILE_NODE_ENTRYPOINTS: dict[str, frozenset[str]] = {
    "deep_research_nodes.py": frozenset({
        "deep_task_planner",
        "deep_task_scheduler",
        "deep_research_subagent",
        "deep_coordinator",
        "deep_task_synthesizer",
        "evidence_critic",
    }),
    "answer_nodes.py": frozenset({
        "direct_answer_node",
        "synthesizer_node",
        "finalizer_node",
    }),
    "auto_nodes.py": frozenset({
        "auto_orchestrator_node",
        "workflow_delegate_node",
        "delegate_synthesizer_node",
    }),
    "hitl_runtime.py": frozenset({"hitl_gate_node"}),
}


def _literal_dict_keys(expr: ast.AST | None) -> set[str]:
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
        return _literal_dict_keys(expr.left) | _literal_dict_keys(expr.right)
    return set()


class _StateWriteCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.keys: set[str] = set()
        self._binding_keys: dict[str, set[str]] = defaultdict(set)

    def _record_binding(self, name: str, keys: Iterable[str]) -> None:
        if not name:
            return
        self._binding_keys[name] |= set(keys)
        if name in _UPDATE_BINDINGS:
            self.keys |= set(keys)

    def _keys_from_expr(self, expr: ast.AST | None) -> set[str]:
        if expr is None:
            return set()
        if isinstance(expr, ast.Name):
            bound = self._binding_keys.get(expr.id, set())
            if expr.id in _UPDATE_BINDINGS or bound:
                return set(bound)
            return set()
        return _literal_dict_keys(expr)

    def visit_Assign(self, node: ast.Assign) -> None:
        value_keys = self._keys_from_expr(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self._record_binding(target.id, value_keys)
            elif (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id in _UPDATE_BINDINGS
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                self.keys.add(target.slice.value)
                self._binding_keys[target.value.id].add(target.slice.value)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        self.keys |= self._keys_from_expr(node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func_name = node.func.id if isinstance(node.func, ast.Name) else ""
        if func_name == "Command":
            for keyword in node.keywords:
                if keyword.arg == "update":
                    self.keys |= self._keys_from_expr(keyword.value)
        self.generic_visit(node)


def collect_state_writes_in_function(function: ast.AST) -> set[str]:
    collector = _StateWriteCollector()
    collector.visit(function)
    return collector.keys


def _function_defs(tree: ast.Module) -> dict[str, ast.AST]:
    result: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            result[node.name] = node
        if isinstance(node, ast.ClassDef) and node.name == "NodeRegistry":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    result[item.name] = item
    return result


def collect_registered_node_state_writes(path: Path) -> dict[str, set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = _function_defs(tree)
    entrypoints = FILE_NODE_ENTRYPOINTS.get(path.name, frozenset())
    if path.name == "graph.py":
        entrypoints = GRAPH_REGISTRY_NODE_METHODS
    writes: dict[str, set[str]] = {}
    for name in entrypoints:
        function = functions.get(name)
        if function is None:
            continue
        collected = collect_state_writes_in_function(function)
        if collected:
            writes[name] = collected
    return writes


def collect_all_registered_node_state_writes(repo_root: Path, relative_paths: Iterable[str]) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = {}
    for relative in relative_paths:
        path = repo_root / relative
        for entrypoint, keys in collect_registered_node_state_writes(path).items():
            merged[f"{path.name}:{entrypoint}"] = keys
    return merged