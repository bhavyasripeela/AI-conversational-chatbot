"""Interactive CLI chatbot for AutoPilot AI with /plan and /execute integration."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from execution import ApprovalHandler, CLIApprovalHandler, ExecutionPolicy

from llm.base import (
    BaseLLMProvider,
    DEFAULT_CHAT_MAX_OUTPUT_TOKENS,
    LLMConfigError,
    LLMError,
    LLMQuotaError,
    resolve_max_completion_tokens,
    validate_max_completion_tokens,
)
from llm.factory import get_llm_provider
from memory import (
    ConsentStatus,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_MAX_PERSISTED_MESSAGES,
    DEFAULT_MAX_TURNS,
    MemoryConsentManager,
    MemoryError,
    MemoryPolicy,
    MemoryService,
    ShortTermMemory,
    bound_persisted_history,
    extract_memory_command,
    handle_memory_command,
    redact_memory_secrets,
    sanitize_history_entry,
)
from orchestration.agents import (
    ExecutionContext,
    create_default_registry,
    sanitize_error_message,
)
from orchestration.orchestrator import ExecutionResult, Orchestrator, OrchestratorError
from orchestration.scheduler import Scheduler
from orchestration.types import SchedulerError
from planner import PlannerError, create_plan

load_dotenv()

HISTORY_FILE = "history.json"
CHAT_MAX_OUTPUT_TOKENS_ENV = "CHAT_MAX_OUTPUT_TOKENS"
_CONFIRM_VALUES = frozenset({"y", "yes"})


def resolve_chat_max_output_tokens(value: int | None = None) -> int:
    """Resolve the normal-chat output-token limit (explicit arg > env var > default)."""
    if value is not None:
        validated = validate_max_completion_tokens(value)
        assert validated is not None
        return validated
    return resolve_max_completion_tokens(
        CHAT_MAX_OUTPUT_TOKENS_ENV,
        DEFAULT_CHAT_MAX_OUTPUT_TOKENS,
    )


def extract_plan_request(user_input: str) -> str | None:
    """Return the goal text after /plan, '' if empty, or None if not a /plan command."""
    if not isinstance(user_input, str):
        return None
    stripped = user_input.strip()
    match = re.match(r"^/plan(?:\s+(.*))?$", stripped, flags=re.IGNORECASE)
    if not match:
        return None
    return (match.group(1) or "").strip()


def extract_execute_request(user_input: str) -> str | None:
    """Return the goal text after /execute, '' if empty, or None if not an /execute command."""
    if not isinstance(user_input, str):
        return None
    stripped = user_input.strip()
    match = re.match(r"^/execute(?:\s+(.*))?$", stripped, flags=re.IGNORECASE)
    if not match:
        return None
    return (match.group(1) or "").strip()


def _format_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "Unknown"
    return " ".join(part.capitalize() for part in text.replace("_", " ").split())


def format_plan(plan: dict[str, Any]) -> str:
    """Render a validated planner dictionary into a readable CLI summary."""
    lines = [
        "=== AUTOPILOT AI — TASK PLAN ===",
        f"Goal: {plan.get('goal', '')}",
        f"Complexity: {_format_label(plan.get('complexity'))}",
        f"Status: {_format_label(plan.get('status'))}",
    ]

    if plan.get("status") == "needs_clarification":
        question = plan.get("clarification_question") or "Please clarify your goal."
        lines.append(f"\nPlanner needs clarification: {question}")
        lines.append("Reply with your clarification, or type /cancel to return to normal chat.")
        return "\n".join(lines)

    tasks = plan.get("tasks") or []
    lines.append("")
    for task in tasks:
        deps = task.get("dependencies") or []
        dep_text = ", ".join(f"Task {dep_id}" for dep_id in deps) if deps else "None"
        lines.extend(
            [
                f"Task {task.get('task_id')}: {task.get('title', '')}",
                f"  Description: {task.get('description', '')}",
                f"  Priority: {_format_label(task.get('priority'))}",
                f"  Dependencies: {dep_text}",
                f"  Expected Outcome: {task.get('expected_outcome', '')}",
                f"  Suggested Agent: {_format_label(task.get('suggested_agent'))}",
                "",
            ]
        )

    return "\n".join(lines).rstrip()


def format_execution_result(plan: dict[str, Any], result: ExecutionResult) -> str:
    """Render task-by-task execution statuses and a final run summary."""
    lines = ["=== AUTOPILOT AI — EXECUTION RESULTS ==="]
    lines.append(f"Goal: {result.goal}")

    tasks = plan.get("tasks") or []
    for task in tasks:
        task_id = task.get("task_id")
        title = task.get("title", "")
        task_result = result.task_results.get(task_id)
        if task_result is not None:
            status_text = task_result.status.value.upper()
            agent_text = f" [{task_result.agent_name}]" if task_result.agent_name else ""
            lines.append(f"Task {task_id} ({title}): {status_text}{agent_text}")
            if task_result.summary:
                lines.append(f"  Summary: {task_result.summary}")
            if task_result.error:
                lines.append(f"  Error: {sanitize_error_message(task_result.error)}")
        else:
            lines.append(f"Task {task_id} ({title}): BLOCKED (not executed)")

    lines.extend(
        [
            "",
            "--- Execution Summary ---",
            f"Overall Status: {result.status.value.upper()}",
            f"Completed: {result.completed_count}",
            f"Partial: {result.partial_count}",
            f"Failed: {result.failed_count}",
            f"Blocked: {result.blocked_count}",
        ]
    )
    return "\n".join(lines)


def _history_to_messages(history: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert stored Gemini-style or direct chat history entries to role/content messages."""
    messages: list[dict[str, str]] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role", "user")
        if "parts" in entry and isinstance(entry["parts"], list):
            parts = entry["parts"]
            if parts and isinstance(parts[0], dict):
                text = parts[0].get("text", "")
                content = text if isinstance(text, str) else ""
            else:
                content = ""
        else:
            raw_content = entry.get("content")
            content = raw_content if isinstance(raw_content, str) else ""
        messages.append({"role": role, "content": content})
    return messages


def load_history(path: str = HISTORY_FILE) -> list[dict[str, Any]]:
    """Load persisted conversation history, warning and recovering on invalid files."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = file.read()
    except OSError as exc:
        print(f"Warning: Could not read {path}: {exc}", flush=True)
        return []

    if not raw.strip():
        return []

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"Warning: Invalid JSON in {path}: {exc}. Starting fresh history.", flush=True)
        return []

    if not isinstance(data, list):
        print(f"Warning: Expected a list in {path}. Starting fresh history.", flush=True)
        return []

    return [entry for entry in data if isinstance(entry, dict)]


def save_history(
    history: list[dict[str, Any]],
    path: str = HISTORY_FILE,
    *,
    max_messages: int = DEFAULT_MAX_PERSISTED_MESSAGES,
) -> None:
    """Persist secret-redacted, bounded conversation history atomically."""
    sanitized = bound_persisted_history(history, max_messages=max_messages)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(sanitized, file, indent=4)
    os.replace(tmp_path, path)


def init_memory_service(
    workspace_root: str | Path | None = None,
    *,
    policy: MemoryPolicy | None = None,
) -> MemoryService:
    """Safely initialize MemoryService inside .autopilot_memory/ without crashing chat."""
    resolved_workspace = (
        Path(workspace_root).resolve()
        if workspace_root is not None
        else Path(__file__).resolve().parent
    )
    active_policy = policy if policy is not None else MemoryPolicy(auto_capture_permanent=False)
    try:
        return MemoryService(workspace_root=resolved_workspace, policy=active_policy)
    except (MemoryError, OSError, ValueError) as exc:
        print(
            f"Warning: Memory storage unavailable ({sanitize_error_message(str(exc))}). "
            "Continuing without permanent memory.",
            flush=True,
        )
        return MemoryService(store=None, policy=active_policy)


def _maybe_prompt_save_outcome(
    goal: str,
    result: ExecutionResult,
    memory_service: MemoryService | None,
    consent_manager: MemoryConsentManager | None,
) -> None:
    """Offer to save an eligible completed outcome only when user explicitly opted in."""
    if memory_service is None or consent_manager is None:
        return
    if memory_service.store is None or not consent_manager.allows_outcome_prompt():
        return
    provenance = memory_service._classify_outcome_provenance(result)
    if provenance is None:
        return
    safe_goal = redact_memory_secrets(goal)
    try:
        answer = input(
            f"Save {provenance.value} outcome for '{safe_goal}' to permanent memory? [y/N]: "
        ).strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\nOutcome not saved to memory.", flush=True)
        return
    if answer not in _CONFIRM_VALUES:
        return
    try:
        saved = memory_service.record_verified_outcome(
            goal,
            result,
            consent=ConsentStatus.EXPLICIT,
        )
        if saved is not None:
            print(f"Saved memory [{saved.record_id}] ({saved.provenance.value}).", flush=True)
    except (MemoryError, ValueError) as exc:
        print(f"Memory could not be saved: {sanitize_error_message(str(exc))}", flush=True)


def run_planner(
    provider: BaseLLMProvider,
    user_request: str,
    clarification: str | None = None,
    *,
    memory_context: str | None = None,
) -> str | None:
    """Generate and print a plan. Return original request if clarification is needed."""
    try:
        plan = create_plan(
            provider,
            provider.model,
            user_request,
            clarification=clarification,
            memory_context=memory_context,
        )
    except PlannerError as exc:
        print(f"Planner error: {sanitize_error_message(str(exc))}", flush=True)
        return None
    except ValueError as exc:
        print(f"Planner input error: {sanitize_error_message(str(exc))}", flush=True)
        return None

    print(format_plan(plan), flush=True)
    if plan.get("status") == "needs_clarification":
        return user_request
    return None


def _confirm_execution() -> bool:
    """Prompt the user for explicit confirmation before executing a plan."""
    try:
        answer = input("Execute this plan? (yes/no): ").strip().lower()
    except (KeyboardInterrupt, EOFError):
        print("\nExecution cancelled.", flush=True)
        return False
    return answer in _CONFIRM_VALUES


def run_execution(
    provider: BaseLLMProvider,
    user_request: str,
    clarification: str | None = None,
    *,
    workspace_root: str | Path | None = None,
    approval_handler: ApprovalHandler | None = None,
    execution_policy: ExecutionPolicy | None = None,
    memory_context: str | None = None,
    memory_service: MemoryService | None = None,
    consent_manager: MemoryConsentManager | None = None,
) -> tuple[str | None, ExecutionResult | None]:
    """Plan, display, confirm, and sequentially execute a plan via Orchestrator."""
    try:
        plan = create_plan(
            provider,
            provider.model,
            user_request,
            clarification=clarification,
            memory_context=memory_context,
        )
    except PlannerError as exc:
        print(f"Planner error: {sanitize_error_message(str(exc))}", flush=True)
        return None, None
    except ValueError as exc:
        print(f"Planner input error: {sanitize_error_message(str(exc))}", flush=True)
        return None, None

    print(format_plan(plan), flush=True)
    if plan.get("status") == "needs_clarification":
        print("Execution paused until clarification is provided.", flush=True)
        return user_request, None

    if not _confirm_execution():
        print("Execution cancelled. Plan was not run.", flush=True)
        return None, None

    try:
        resolved_workspace = (
            Path(workspace_root).resolve()
            if workspace_root is not None
            else Path(__file__).resolve().parent
        )
        policy = (
            execution_policy
            if execution_policy is not None
            else ExecutionPolicy(workspace_root=resolved_workspace)
        )
        handler = approval_handler if approval_handler is not None else CLIApprovalHandler()
        context = ExecutionContext(
            provider=provider,
            workspace_root=resolved_workspace,
            approval_handler=handler,
            execution_policy=policy,
            memory_context=memory_context,
            metadata={"user_goal": plan.get("goal", "")},
        )
        registry = create_default_registry(
            enable_execution=True,
            workspace_root=resolved_workspace,
            execution_policy=policy,
            approval_handler=handler,
        )
        scheduler = Scheduler(plan.get("tasks", []))
        orchestrator = Orchestrator(scheduler=scheduler, registry=registry)
        result = orchestrator.run(plan, context=context)
    except (LLMError, OrchestratorError, SchedulerError) as exc:
        print(
            f"Execution error: {sanitize_error_message(str(exc))}",
            flush=True,
        )
        return None, None
    except Exception as exc:
        print(
            f"Unexpected execution error ({type(exc).__name__}): "
            f"{sanitize_error_message(str(exc))}",
            flush=True,
        )
        return None, None

    print(format_execution_result(plan, result), flush=True)
    _maybe_prompt_save_outcome(plan.get("goal", ""), result, memory_service, consent_manager)
    return None, result


def main(
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    max_persisted_messages: int = DEFAULT_MAX_PERSISTED_MESSAGES,
    memory_service: MemoryService | None = None,
    workspace_root: str | Path | None = None,
    max_output_tokens: int | None = None,
    stream: bool = False,
) -> None:
    """Run the interactive AutoPilot AI chatbot loop."""
    try:
        provider = get_llm_provider()
        chat_max_tokens = resolve_chat_max_output_tokens(max_output_tokens)
    except LLMConfigError as exc:
        print(f"Configuration error: {sanitize_error_message(str(exc))}", flush=True)
        return

    history = load_history()
    short_term = ShortTermMemory(
        max_turns=max_turns,
        max_chars=max_chars,
        max_persisted_messages=max_persisted_messages,
    )
    owns_memory_service = memory_service is None
    active_memory = (
        memory_service
        if memory_service is not None
        else init_memory_service(workspace_root=workspace_root)
    )
    consent_manager = MemoryConsentManager()
    pending_request: str | None = None
    pending_mode: str | None = None

    print(
        f"AutoPilot AI Chatbot ready (provider={provider.name}, model={provider.model}). "
        "Commands: /plan <goal>, /execute <goal>, /memory help, /cancel, exit.",
        flush=True,
    )

    try:
        while True:
            try:
                user_input = input("You: ")
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!", flush=True)
                break

            stripped = user_input.strip()
            if stripped.lower() in {"exit", "quit"}:
                print("Goodbye!", flush=True)
                break
            if not stripped:
                continue

            if stripped.lower() == "/cancel":
                short_term.working_state.active_goal = None
                if pending_mode == "execute":
                    pending_request = None
                    pending_mode = None
                    print("Execution planning cancelled. Back to normal chat.", flush=True)
                else:
                    pending_request = None
                    pending_mode = None
                    print("Planning cancelled. Back to normal chat.", flush=True)
                continue

            memory_cmd = extract_memory_command(stripped)
            if memory_cmd is not None:
                handle_memory_command(memory_cmd, active_memory, consent_manager)
                continue

            if pending_request is not None:
                mem_ctx = active_memory.retrieve_context(f"{pending_request} {stripped}") or None
                if pending_mode == "execute":
                    pending_request, exec_res = run_execution(
                        provider,
                        pending_request,
                        clarification=stripped,
                        workspace_root=workspace_root,
                        memory_context=mem_ctx,
                        memory_service=active_memory,
                        consent_manager=consent_manager,
                    )
                    if exec_res is not None:
                        short_term.working_state.last_plan_goal = exec_res.goal
                        short_term.working_state.last_execution_status = exec_res.status.value
                    pending_mode = "execute" if pending_request is not None else None
                else:
                    pending_request = run_planner(
                        provider,
                        pending_request,
                        clarification=stripped,
                        memory_context=mem_ctx,
                    )
                    pending_mode = "plan" if pending_request is not None else None
                continue

            execute_request = extract_execute_request(stripped)
            if execute_request is not None:
                if not execute_request:
                    print("Usage: /execute <your goal or task>", flush=True)
                    continue
                short_term.working_state.active_goal = execute_request
                mem_ctx = active_memory.retrieve_context(execute_request) or None
                pending_request, exec_res = run_execution(
                    provider,
                    execute_request,
                    workspace_root=workspace_root,
                    memory_context=mem_ctx,
                    memory_service=active_memory,
                    consent_manager=consent_manager,
                )
                if exec_res is not None:
                    short_term.working_state.last_plan_goal = exec_res.goal
                    short_term.working_state.last_execution_status = exec_res.status.value
                pending_mode = "execute" if pending_request is not None else None
                continue

            plan_request = extract_plan_request(stripped)
            if plan_request is not None:
                if not plan_request:
                    print("Usage: /plan <your goal or task>", flush=True)
                    continue
                short_term.working_state.active_goal = plan_request
                short_term.working_state.last_plan_goal = plan_request
                mem_ctx = active_memory.retrieve_context(plan_request) or None
                pending_request = run_planner(
                    provider,
                    plan_request,
                    memory_context=mem_ctx,
                )
                pending_mode = "plan" if pending_request is not None else None
                continue

            user_message = {"role": "user", "parts": [{"text": user_input}]}
            messages = short_term.build_context_messages(history, pending_user_message=user_message)
            mem_ctx = active_memory.retrieve_context(user_input)
            if mem_ctx:
                messages = [{"role": "user", "content": mem_ctx}] + messages

            if stream:
                chunks: list[str] = []
                started_output = False
                try:
                    for chunk in provider.stream_generate(
                        user_input,
                        messages=messages,
                        max_completion_tokens=chat_max_tokens,
                    ):
                        if not isinstance(chunk, str):
                            raise LLMError(
                                "Provider returned a malformed non-string streaming chunk.",
                                provider=provider.name,
                            )
                        if not chunk:
                            continue
                        if not started_output:
                            print("AI: ", end="", flush=True)
                            started_output = True
                        print(chunk, end="", flush=True)
                        chunks.append(chunk)
                    if started_output:
                        print(flush=True)
                except NotImplementedError as exc:
                    if started_output:
                        print(flush=True)
                    print(
                        f"Streaming error: {sanitize_error_message(str(exc))}",
                        flush=True,
                    )
                    continue
                except LLMQuotaError as exc:
                    if started_output:
                        print(flush=True)
                    print(f"Quota error: {sanitize_error_message(str(exc))}", flush=True)
                    continue
                except LLMError as exc:
                    if started_output:
                        print(flush=True)
                    print(f"LLM error: {sanitize_error_message(str(exc))}", flush=True)
                    continue

                reply = "".join(chunks).strip()
                if not reply:
                    print("Received an empty response from the model. Nothing was saved.", flush=True)
                    continue
            else:
                try:
                    response = provider.generate(
                        user_input,
                        messages=messages,
                        max_completion_tokens=chat_max_tokens,
                    )
                except LLMQuotaError as exc:
                    print(f"Quota error: {sanitize_error_message(str(exc))}", flush=True)
                    continue
                except LLMError as exc:
                    print(f"LLM error: {sanitize_error_message(str(exc))}", flush=True)
                    continue

                reply = (getattr(response, "text", None) or "").strip()
                if not reply:
                    print("Received an empty response from the model. Nothing was saved.", flush=True)
                    continue

                print(f"AI: {reply}", flush=True)

            redacted_user = sanitize_history_entry(user_message)
            redacted_model = sanitize_history_entry({"role": "model", "parts": [{"text": reply}]})
            if redacted_user is not None:
                history.append(redacted_user)
            if redacted_model is not None:
                history.append(redacted_model)
            history = short_term.prepare_for_persistence(history)
            save_history(history)
    finally:
        if owns_memory_service:
            active_memory.close()


if __name__ == "__main__":
    main()
