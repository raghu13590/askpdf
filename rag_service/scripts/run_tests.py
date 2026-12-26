#!/usr/bin/env python3
"""Docker-native test runner for askPDF.

This script is intended to run inside the rag-service image. It owns test
database lifecycle, test grouping, and standalone verification checks so host
platforms and CI can use the same entrypoint.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg


APP_DIR = Path("/app")
REPO_DIR = Path(os.environ.get("ASKPDF_REPO_DIR", "/workspace"))
RUNTIME_PROTOCOL_UNIT_TEST_TARGETS = (
    REPO_DIR / "runtime_protocol" / "tests" / "test_interrupt_contract.py",
)

UNIT_TEST_FILES = [
    "test_document_pipeline.py",
    "test_table_scientific_notation_pytest.py",
    "test_embedding_tokenizer_registry_pytest.py",
    "test_fill_env_secrets_pytest.py",
    "test_generate_embeddings_pytest.py",
    "test_document_repair.py",
    "test_document_conversion_worker.py",
    "test_attention_table2_training_cost_pytest.py",
    "test_agent_course_correction_reconciliation_pytest.py",
    "test_agent_grounding_evaluator_pytest.py",
    "test_agent_prompt_behavior.py",
    "test_auto_limit_messages_pytest.py",
    "test_agent_run_inherited_context_pytest.py",
    "test_auto_limits_settings_pytest.py",
    "test_agent_run_cancellation_pytest.py",
    "test_agent_runtime_reconciliation_pytest.py",
    "test_agent_task_budget_steer_delivery_pytest.py",
    "test_agent_task_timeline_presentation_pytest.py",
    "test_agent_task_timeline_api_pytest.py",
    "test_agent_task_run_evidence_pytest.py",
    "test_agent_task_review_state_alignment_pytest.py",
    "test_agent_task_plan_review_pytest.py",
    "test_agent_task_plan_review_api_pytest.py",
    "test_agent_task_events_pytest.py",
    "test_agent_task_routes_pytest.py",
    "test_agent_task_contract_pytest.py",
    "test_agent_task_turns_pytest.py",
    "test_agent_task_pause_command_pytest.py",
    "test_canonical_trace_projection_pytest.py",
    "test_canvas_api_pytest.py",
    "test_canvas_invalid_payload_api_pytest.py",
    "test_canvas_emit_pytest.py",
    "test_canvas_v2_validator_pytest.py",
    "test_canvas_v2_text_pytest.py",
    "test_canvas_v2_pipeline_pytest.py",
    "test_canvas_v2_render_pytest.py",
    "test_canvas_v2_iframe_bundle_pytest.py",
    "test_pdf_figures_pytest.py",
    "test_view_pdf_page_pytest.py",
    "test_canvas_v2_repair_pytest.py",
    "test_research_canvas_tool_pytest.py",
    "test_research_canvas_citation_catalog_pytest.py",
    "test_research_canvas_task_linking_pytest.py",
    "test_thread_canvas_format_settings_pytest.py",
    "test_canvas_chat_turn_link_pytest.py",
    "test_delegated_canvas_chat_turn_link_pytest.py",
    "test_canvas_spec_pytest.py",
    "test_canvas_service_pytest.py",
    "test_deep_research_controls_pytest.py",
    "test_browser_researcher_milestone_4b_pytest.py",
    "test_read_context_pages_pytest.py",
    "test_result_review_canvas_gate_pytest.py",
    "test_delivery_gap_evidence_pytest.py",
    "test_budget_env_resolution_pytest.py",
    "test_context_budget_pytest.py",
    "test_thread_advanced_settings_pytest.py",
    "test_content_store_pytest.py",
    "test_external_research_tools.py",
    "test_execution_stream_live_delivery_pytest.py",
    "test_memory_manager_budget_pytest.py",
    "test_runtime_hardening_pytest.py",
    "test_runtime_operation_repository_pytest.py",
    "test_tool_registry_contracts.py",
    "test_tool_inventory_guard_pytest.py",
    "test_control_plane_import_boundary_pytest.py",
    "test_python_undefined_names_pytest.py",
    "test_corrective_search_knowledge_evidence_pytest.py",
    "test_research_gaps_protocol_pytest.py",
    "test_document_visual_inspection_protocol_pytest.py",
    "test_runtime_protocol_package_pytest.py",
    "test_runtime_provider_usage_budget_pytest.py",
    "test_highlight_retrieval_invariant_pytest.py",
    "test_benchmark_scoring_pytest.py",
    "test_benchmark_effective_settings_pytest.py",
    "test_benchmark_eval_support_pytest.py",
    "test_table_row_highlight_boxes_pytest.py",
    "test_table_row_projection_pytest.py",
    "test_hermes_builder_provider_pytest.py",
    "test_ci_image_groups_pytest.py",
    "test_hermes_compose_profile_pytest.py",
    "test_hermes_profile_pytest.py",
    "test_agent_retry_behavior.py",
    "test_agent_tool_contract_pytest.py",
    "test_dimension_mismatch_scenarios.py",
    "test_runtime_http_adapter_pytest.py",
    "test_runtime_configuration_pytest.py",
    "test_control_plane_auth_pytest.py",
    "test_hermes_mcp_url_pytest.py",
    "test_runtime_events_pytest.py",
    "test_clarification_product_pytest.py",
    "test_runtime_capability_gate_pytest.py",
    "test_runtime_capability_resolver_pytest.py",
    "test_runtime_contracts_neutral_pytest.py",
    "test_provider_clients.py",
    "test_first_party_tool_contracts.py",
    "test_llm_reranker_cancellation_pytest.py",
    "test_llm_server_client_pytest.py",
    "test_llm_vision_probe_pytest.py",
    "test_runtime_model_errors_pytest.py",
    "test_search_skips_failed_files_pytest.py",
    "test_memory_retrieval_policy_pytest.py",
    "test_memory_hardening_pytest.py",
    "test_memory_review_service_pytest.py",
    "test_message_api_pytest.py",
    "test_model_aware_collections.py",
    "test_document_chunks_adapter_pytest.py",
    "test_embedding_projection_service_pytest.py",
    "test_model_registry_edge_cases.py",
    "test_modular_visualization_pytest.py",
    "test_parsing_pytest.py",
    "test_bbox_page_dimensions_pytest.py",
    "test_coordinate_alignment_coverage_pytest.py",
    "test_docling_word_alignment_pytest.py",
    "test_evidence_source_locators_pytest.py",
    "test_production_edge_cases.py",
    "test_rerank_reading_order_pytest.py",
    "test_retrieval_clip_pytest.py",
    "test_temporal_metadata_retrieval.py",
    "test_time_utils.py",
    "test_delegate_context_inheritance_pytest.py",
    "test_workflow_delegate_pytest.py",
    "test_http_client_lifecycle.py",
]

HERMES_TEST_FILES = [
    "test_tool_approval_bridge_pytest.py",
    "test_hermes_configuration_pytest.py",
    "test_hermes_execution_store_pytest.py",
    "test_hermes_gateway_control_pytest.py",
    "test_hermes_grounding_policy_pytest.py",
    "test_hermes_mcp_execution_context_pytest.py",
    "test_hermes_openrouter_provider_usage_pytest.py",
    "test_hermes_vision_completion_pytest.py",
    "test_hermes_pinned_patch_import_contract_pytest.py",
    "test_hermes_gateway_pinned_patch_active_pytest.py",
    "test_hermes_profile_manager_pytest.py",
    "test_hermes_runtime_adapter_pytest.py",
    "test_hermes_visual_prefetch_pytest.py",
    "test_hermes_thread_linkage_pytest.py",
]

MCP_TEST_FILES = [
    "test_delegate_mcp_grant_pytest.py",
    "test_delegate_browser_context_pytest.py",
    "test_delegate_inherited_tool_settings_pytest.py",
    "test_delegated_chat_projection_pytest.py",
    "test_delegate_sync_sink_finalize_pytest.py",
    "test_delegated_child_resume_guard_pytest.py",
    "test_delegated_resume_terminal_pytest.py",
    "test_parallel_event_reconcile_pytest.py",
    "test_mcp_allowed_hosts_pytest.py",
    "test_mcp_context.py",
    "test_mcp_transport.py",
    "test_mcp_media_transport_pytest.py",
    "test_mcp_contracts.py",
    "test_mcp_compatibility.py",
    "test_mcp_tool_adapter.py",
    "test_mcp_framework_neutral.py",
]

DB_TEST_FILES = [
    "test_tool_approval_pytest.py",
    "test_agent_task_course_correction_pytest.py",
    "test_project_file_repository_pytest.py",
    "test_database_connection_pytest.py",
    "test_models_sqlmodel_pytest.py",
    "test_project_memory_repository_pytest.py",
    "test_memory_manager_engine_pytest.py",
    "test_project_lifecycle_service_pytest.py",
    "test_thread_repository_pytest.py",
    "test_file_repository_pytest.py",
    "test_message_repository_pytest.py",
    "test_thread_file_repository_pytest.py",
    "test_stats_repository_pytest.py",
    "test_repository_transactions_pytest.py",
    "test_agent_task_runtime_projection_pytest.py",
    "test_agent_stale_cancellation_reconcile_pytest.py",
    "test_agent_task_cancel_recovery_pytest.py",
    "test_agent_task_cancel_paths_pytest.py",
    "test_agent_task_research_canvases_pytest.py",
    "test_jsonb_operations_pytest.py",
    "test_jsonb_utils_pytest.py",
    "test_thread_fork_service_pytest.py",
]

API_TEST_FILES = [
    "test_api_endpoints_pytest.py",
    "test_api_integration_pytest.py",
    "test_browser_capture_validation_pytest.py",
    "test_browser_capture_client_pytest.py",
    "test_browser_capture_session_lock_pytest.py",
    "test_interrupt_contract_normalize_pytest.py",
    "test_browser_url_policy_pytest.py",
    "test_router_rag_state_contract_projection_pytest.py",
    "test_file_chunks_api_pytest.py",
    "test_embedding_projection_api_pytest.py",
    "test_project_lifecycle_api_pytest.py",
]

INTEGRATION_TEST_FILES = [
    "test_model_aware_integration.py",
]

SCHEMA_TEST_FILES = [
    "test_schema_guardrails.py",
    "test_migration_smoke_pytest.py",
]

DIAGNOSTIC_PACKAGES = (
    "pydantic",
    "langchain-core",
    "langchain-community",
    "ddgs",
    "pytest",
    "pytest-asyncio",
    "sqlalchemy",
    "asyncpg",
    "httpx",
)


def _approved_test_exclusions() -> dict[str, str]:
    """Return the explicit inventory for tests outside the control-plane gate.

    The repository still contains historical mixed files while their retained
    coverage is represented by the framework-owned runtime suites. Keeping
    this list in the image makes omissions fail closed instead of silently
    disappearing from the default backend run.
    """
    manifest_path = APP_DIR / "tests" / "test_inventory.json"
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Unable to load test inventory manifest: {manifest_path}") from exc
    excluded = manifest.get("excluded")
    if not isinstance(excluded, dict) or not all(
        isinstance(name, str) and isinstance(reason, str) and reason.strip()
        for name, reason in excluded.items()
    ):
        raise SystemExit(f"Invalid test inventory exclusions: {manifest_path}")
    return excluded


def _suggest_test_group(filename: str) -> str:
    if filename.startswith("test_hermes_"):
        return "hermes"
    if "_api_" in filename:
        return "api"
    if "_mcp_" in filename:
        return "mcp"
    if "integration" in filename:
        return "integration"
    if "schema" in filename or "migration" in filename:
        return "schema"
    return "unit"


def _declared_control_plane_test_names() -> set[str]:
    return {
        name
        for group in (
            UNIT_TEST_FILES,
            HERMES_TEST_FILES,
            MCP_TEST_FILES,
            DB_TEST_FILES,
            API_TEST_FILES,
            INTEGRATION_TEST_FILES,
            SCHEMA_TEST_FILES,
        )
        for name in group
    }


def _validate_test_inventory() -> None:
    test_root = APP_DIR / "tests"
    repository_tests = {path.name for path in test_root.glob("test_*.py")}
    assigned = _declared_control_plane_test_names()
    excluded = _approved_test_exclusions()
    excluded_names = set(excluded)
    overlap = sorted(assigned & excluded_names)
    missing = sorted(repository_tests - assigned - excluded_names)
    nonexistent = sorted((assigned | excluded_names) - repository_tests)
    groups = [UNIT_TEST_FILES, HERMES_TEST_FILES, MCP_TEST_FILES, DB_TEST_FILES,
              API_TEST_FILES, INTEGRATION_TEST_FILES, SCHEMA_TEST_FILES]
    flattened = [name for group in groups for name in group]
    duplicates = sorted({name for name in flattened if flattened.count(name) > 1})
    if nonexistent or duplicates:
        raise SystemExit(f"Invalid test ownership: nonexistent={nonexistent}; duplicates={duplicates}")
    if overlap or missing:
        details = []
        if overlap:
            details.append("assigned and excluded: " + ", ".join(overlap))
        if missing:
            details.append("unassigned: " + ", ".join(missing))
            suggestions = {name: _suggest_test_group(name) for name in missing}
            print(
                "Suggested test groups (add to rag_service/scripts/run_tests.py lists): "
                + ", ".join(f"{name} -> {group}" for name, group in sorted(suggestions.items())),
                flush=True,
            )
        raise SystemExit("Test inventory is incomplete; " + "; ".join(details))


def _print_dependency_versions() -> None:
    versions = []
    for package in DIAGNOSTIC_PACKAGES:
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not-installed"
        versions.append(f"{package}={version}")
    print("Test dependency versions: " + ", ".join(versions), flush=True)


def _test_path(name: str) -> str:
    return str(APP_DIR / "tests" / name)


def _runtime_protocol_test_targets() -> list[str]:
    return [str(path) for path in RUNTIME_PROTOCOL_UNIT_TEST_TARGETS if path.is_file()]


def _postgres_driver_url(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


def _with_database(url: str, database: str) -> str:
    parts = urlsplit(_postgres_driver_url(url))
    return urlunsplit((parts.scheme, parts.netloc, f"/{database}", parts.query, parts.fragment))


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


async def _create_database(admin_url: str, db_name: str) -> None:
    conn = await asyncpg.connect(admin_url)
    try:
        await conn.execute(f"CREATE DATABASE {_quote_ident(db_name)}")
    finally:
        await conn.close()


async def _drop_database(admin_url: str, db_name: str) -> None:
    conn = await asyncpg.connect(admin_url)
    try:
        await conn.execute(
            """
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = $1
              AND pid <> pg_backend_pid()
            """,
            db_name,
        )
        await conn.execute(f"DROP DATABASE IF EXISTS {_quote_ident(db_name)}")
    finally:
        await conn.close()


def _run(command: list[str], env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=APP_DIR, env=env, check=True)


def _run_standalone(pdf_path: str | None = None) -> None:
    env = os.environ.copy()
    # Keep the backend import root and include the repository root for the
    # root-level Hermes gateway used by the Hermes runtime integration proof.
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_DIR), str(APP_DIR)]))

    if pdf_path:
        candidate = Path(pdf_path)
        if not candidate.is_absolute():
            candidate = REPO_DIR / pdf_path
        if not candidate.exists():
            raise FileNotFoundError(f"PDF file not found: {candidate}")
        _run(["python", str(APP_DIR / "tests" / "test_parsing_service.py"), "--pdf", str(candidate)], env=env)
        return

    checker = REPO_DIR / "scripts" / "check_python_undefined_names.py"
    if not checker.exists():
        raise FileNotFoundError(f"Undefined-name checker not found: {checker}")
    _run([sys.executable, str(checker)], env=env)

    script = REPO_DIR / "test_proactive_collections.py"
    if not script.exists():
        raise FileNotFoundError(f"Standalone test script not found: {script}")
    _run(["python", str(script)], env=env)


def _pytest_targets(args: argparse.Namespace) -> list[str]:
    if args.file:
        target = args.file
        if target.startswith("rag_service/tests/"):
            target = target.removeprefix("rag_service/tests/")
        elif target.startswith("/app/tests/"):
            target = target.removeprefix("/app/tests/")
        target = _test_path(target)
        if args.test:
            target = f"{target}::{args.test}"
        return [target]

    if args.test:
        raise SystemExit("Error: --test requires --file to be specified")

    group = args.group
    group = {
        "control-plane-unit": "unit",
        "control-plane-db": "db",
        "control-plane-api": "api",
        "control-plane-mcp": "mcp",
    }.get(group, group)
    if args.standalone or args.pdf:
        group = "standalone"
    elif args.unit:
        group = "unit"
    elif args.db or args.db_tests or args.db_only:
        group = "db"
    elif args.integration:
        group = "integration"
    elif args.api:
        group = "api"
    elif args.schema:
        group = "schema"
    elif args.mcp:
        group = "mcp"
    elif args.all or args.all_tests:
        group = "all"

    if group == "hermes":
        return [_test_path(name) for name in HERMES_TEST_FILES]
    if group == "unit":
        return [_test_path(name) for name in UNIT_TEST_FILES] + _runtime_protocol_test_targets()
    if group == "db":
        return [_test_path(name) for name in DB_TEST_FILES]
    if group == "api":
        return [_test_path(name) for name in API_TEST_FILES]
    if group == "integration":
        return [_test_path(name) for name in INTEGRATION_TEST_FILES]
    if group == "schema":
        return [_test_path(name) for name in SCHEMA_TEST_FILES]
    if group == "mcp":
        return [_test_path(name) for name in MCP_TEST_FILES]
    if group == "standalone":
        return []
    if group == "all":
        return [
            _test_path(name)
            for name in dict.fromkeys(
                UNIT_TEST_FILES
                + HERMES_TEST_FILES
                + DB_TEST_FILES
                + API_TEST_FILES
                + INTEGRATION_TEST_FILES
                + SCHEMA_TEST_FILES
                + MCP_TEST_FILES
            )
        ] + _runtime_protocol_test_targets()

    raise SystemExit(f"Unknown test group: {group}")


def _should_run_standalone(args: argparse.Namespace) -> bool:
    if args.pdf:
        return True
    if args.group == "standalone" or args.standalone:
        return True
    if args.group.startswith("control-plane-"):
        return False
    if args.file or args.test:
        return False
    if (
        args.unit
        or args.db
        or args.db_tests
        or args.db_only
        or args.integration
        or args.api
        or args.schema
        or args.mcp
    ):
        return False
    return args.group == "all" or args.all or args.all_tests


def _validate_test_targets(targets: list[str]) -> None:
    # Pytest node selectors append ``::Class::test`` to a real file path.
    # Validate the file portion so targeted diagnostics retain the same
    # fail-fast image-boundary check as whole-file runs.
    missing = [
        target
        for target in targets
        if not Path(target.split("::", 1)[0]).is_file()
    ]
    if missing:
        raise SystemExit(
            "Requested control-plane test target is not present in the control-plane image: "
            + ", ".join(missing)
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run askPDF tests inside Docker.")
    parser.add_argument(
        "--group",
        choices=[
            "unit",
            "hermes",
            "control-plane-unit",
            "db",
            "control-plane-db",
            "api",
            "control-plane-api",
            "integration",
            "schema",
            "mcp",
            "control-plane-mcp",
            "standalone",
            "all",
        ],
        default=os.environ.get("TEST_GROUP", "all"),
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--file")
    parser.add_argument("--test")
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--strict-warnings", action="store_true")
    parser.add_argument("--unit", action="store_true")
    parser.add_argument("--standalone", action="store_true")
    parser.add_argument("--pdf")
    parser.add_argument("--db", action="store_true")
    parser.add_argument("--db-tests", action="store_true")
    parser.add_argument("--db-only", action="store_true")
    parser.add_argument("--integration", action="store_true")
    parser.add_argument("--api", action="store_true")
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--all-tests", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    _print_dependency_versions()
    _validate_test_inventory()
    targets = _pytest_targets(args)
    _validate_test_targets(targets)
    base_database_url = os.environ.get("DATABASE_URL")
    if not base_database_url:
        raise SystemExit("DATABASE_URL environment variable is required")

    test_run_id = uuid.uuid4().hex
    test_db_name = f"test_askpdf_{test_run_id}"
    admin_url = _with_database(base_database_url, "postgres")
    test_db_url = _with_database(base_database_url, test_db_name).replace("postgresql://", "postgresql+asyncpg://", 1)
    data_dir = f"/data/test_{test_run_id}"

    print(f"Test run ID: {test_run_id}", flush=True)
    print(f"Test PostgreSQL database: {test_db_name}", flush=True)
    print(f"Test data directory: {data_dir}", flush=True)

    asyncio.run(_create_database(admin_url, test_db_name))
    env = os.environ.copy()
    env["DATABASE_URL"] = test_db_url
    env["TEST_DATABASE_URL"] = test_db_url
    env["DATA_DIR"] = data_dir
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_DIR), str(APP_DIR)]))
    env.pop("ASKPDF_AGENT_CHECKPOINTER", None)
    env.pop("AGENT_CHECKPOINT_DATABASE_URL", None)
    env.pop("ASKPDF_AGENT_CHECKPOINTER_SETUP", None)

    try:
        if targets:
            command = ["pytest", *targets]
            if args.verbose:
                command.append("-v")
            if args.coverage:
                command.extend(["--cov=app", "--cov-report=term-missing"])
            if args.strict_warnings:
                command.extend([
                    "-W", "error::RuntimeWarning",
                    "-W", "error::pydantic.warnings.PydanticDeprecatedSince20",
                    "-W", "error::pytest.PytestUnraisableExceptionWarning",
                    "-o", "asyncio_debug=true",
                ])
                env["PYTHONASYNCIODEBUG"] = "1"
            _run(command, env=env)

        if _should_run_standalone(args):
            _run_standalone(args.pdf)
    finally:
        print(f"Cleaning up test database: {test_db_name}", flush=True)
        asyncio.run(_drop_database(admin_url, test_db_name))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
