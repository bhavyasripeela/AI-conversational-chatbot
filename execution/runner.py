"""Single entry-point runner enforcing safety, policy, and approval for every tool call."""

from __future__ import annotations

import subprocess
from typing import Any

from execution.approval import ApprovalHandler, enforce_approval
from execution.safety import (
    classify_action_risk,
    redact_secrets,
    resolve_action_targets,
    validate_command,
)
from execution.tools import (
    SubprocessRunner,
    tool_delete_file,
    tool_file_exists,
    tool_list_dir,
    tool_modify_file,
    tool_read_file,
    tool_run_command,
    tool_run_python,
    tool_write_file,
)
from execution.types import (
    ApprovalDeniedError,
    ApprovalRequest,
    ExecutionAction,
    ExecutionPolicy,
    KnownTool,
    RiskLevel,
    SafetyError,
    ToolResult,
    VALID_TOOL_NAMES,
)


def _approval_reason(action: ExecutionAction, risk: RiskLevel) -> str:
    return f"Tool {action.tool!r} classified as {risk.value} risk."


def _command_preview(action: ExecutionAction, policy: ExecutionPolicy) -> str | None:
    if action.tool == KnownTool.RUN_COMMAND.value:
        validated = validate_command(action.args.get("command"), policy)
        return " ".join(validated)
    if action.tool == KnownTool.RUN_PYTHON.value:
        raw_path = action.args.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            return f"python {raw_path.strip()}"
        raw_code = action.args.get("code")
        if isinstance(raw_code, str) and raw_code.strip():
            first_line = raw_code.strip().splitlines()[0]
            preview = first_line[:120] + ("..." if len(first_line) > 120 else "")
            return f"python <inline>: {preview}"
    return None


class ExecutionRunner:
    """Choke point that validates, gates, executes, and sanitizes every ExecutionAction."""

    def __init__(
        self,
        policy: ExecutionPolicy,
        *,
        approval_handler: ApprovalHandler | None = None,
        subprocess_run: SubprocessRunner = subprocess.run,
    ) -> None:
        if not isinstance(policy, ExecutionPolicy):
            raise TypeError(f"policy must be an ExecutionPolicy, got {type(policy).__name__}.")
        self.policy = policy
        self.approval_handler = approval_handler
        self._subprocess_run = subprocess_run

    def run(self, action: ExecutionAction) -> ToolResult:
        """Execute a single action through validation -> safety -> approval -> tool -> sanitize."""
        if not isinstance(action, ExecutionAction):
            return ToolResult(
                tool="unknown",
                ok=False,
                error=f"Expected ExecutionAction, got {type(action).__name__}.",
            )

        if action.tool not in VALID_TOOL_NAMES:
            return ToolResult(
                tool=action.tool,
                ok=False,
                error=f"Unsupported execution tool: {action.tool!r}.",
            )

        # 1. Resolve targets, validate paths/commands, and classify risk.
        try:
            targets = resolve_action_targets(action, self.policy)
            risk = classify_action_risk(action, self.policy)
            cmd_preview = _command_preview(action, self.policy)
        except SafetyError as exc:
            return ToolResult(
                tool=action.tool,
                ok=False,
                error=redact_secrets(str(exc)),
                data={"safety_violation": True},
            )
        except ValueError as exc:
            return ToolResult(
                tool=action.tool,
                ok=False,
                error=redact_secrets(str(exc)),
            )

        # 2. Enforce policy & fail-closed human approval gate.
        request = ApprovalRequest(
            action=action,
            risk=risk,
            reason=_approval_reason(action, risk),
            resolved_targets=targets,
            command_preview=cmd_preview,
        )
        try:
            enforce_approval(request, self.policy, self.approval_handler)
        except ApprovalDeniedError as exc:
            return ToolResult(
                tool=action.tool,
                ok=False,
                error=redact_secrets(str(exc)),
                data={"risk": risk.value, "approval_denied": True},
            )

        # 3. Dispatch to the concrete tool implementation.
        result = self._dispatch(action)
        data = dict(result.data or {})
        data.setdefault("risk", risk.value)
        result.data = data
        return result

    def _dispatch(self, action: ExecutionAction) -> ToolResult:
        tool = action.tool
        args: dict[str, Any] = action.args

        if tool == KnownTool.READ_FILE.value:
            return tool_read_file(args, self.policy)
        if tool == KnownTool.WRITE_FILE.value:
            return tool_write_file(args, self.policy)
        if tool == KnownTool.MODIFY_FILE.value:
            return tool_modify_file(args, self.policy)
        if tool == KnownTool.LIST_DIR.value:
            return tool_list_dir(args, self.policy)
        if tool == KnownTool.FILE_EXISTS.value:
            return tool_file_exists(args, self.policy)
        if tool == KnownTool.DELETE_FILE.value:
            return tool_delete_file(args, self.policy)
        if tool == KnownTool.RUN_COMMAND.value:
            return tool_run_command(args, self.policy, subprocess_run=self._subprocess_run)
        if tool == KnownTool.RUN_PYTHON.value:
            return tool_run_python(args, self.policy, subprocess_run=self._subprocess_run)

        return ToolResult(
            tool=tool,
            ok=False,
            error=f"Unsupported execution tool: {tool!r}.",
        )
