"""Core typed contracts for the AutoPilot AI execution subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

DEFAULT_MAX_TIMEOUT_SECONDS = 30.0
MAX_ALLOWED_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_OUTPUT_BYTES = 16 * 1024
DEFAULT_MAX_FILE_BYTES = 1024 * 1024
DEFAULT_MAX_STEPS = 8
DEFAULT_MAX_RETRIES_PER_STEP = 2

DEFAULT_ALLOWED_COMMANDS: tuple[str, ...] = (
    "python",
    "python3",
    "pytest",
    "git",
)

DEFAULT_ALLOWED_GIT_SUBCOMMANDS: tuple[str, ...] = (
    "status",
    "diff",
    "log",
    "show",
    "branch",
)

DEFAULT_DENIED_COMMANDS: tuple[str, ...] = (
    "rm",
    "rmdir",
    "del",
    "erase",
    "rd",
    "format",
    "diskpart",
    "shutdown",
    "reboot",
    "poweroff",
    "reg",
    "regedit",
    "sc",
    "net",
    "netsh",
    "icacls",
    "takeown",
    "chmod",
    "chown",
    "sudo",
    "su",
    "runas",
    "curl",
    "wget",
    "invoke-webrequest",
    "iwr",
    "invoke-restmethod",
    "irm",
    "nc",
    "ncat",
    "netcat",
    "ssh",
    "scp",
    "sftp",
    "ftp",
    "cmd",
    "powershell",
    "pwsh",
    "bash",
    "sh",
    "zsh",
    "pip",
    "pip3",
    "conda",
    "npm",
    "npx",
    "pnpm",
    "yarn",
)


class ExecutionError(Exception):
    """Base error for the execution subsystem."""


class SafetyError(ExecutionError):
    """Raised when an action violates workspace, path, or command safety policy."""


class ApprovalDeniedError(ExecutionError):
    """Raised when an action is rejected or no approval handler is available."""


class RiskLevel(str, Enum):
    """Risk classification for execution actions."""

    SAFE = "safe"
    MODERATE = "moderate"
    HIGH = "high"


class KnownTool(str, Enum):
    """Recognized execution tool names."""

    READ_FILE = "read_file"
    LIST_DIR = "list_dir"
    FILE_EXISTS = "file_exists"
    WRITE_FILE = "write_file"
    MODIFY_FILE = "modify_file"
    DELETE_FILE = "delete_file"
    RUN_PYTHON = "run_python"
    RUN_COMMAND = "run_command"


VALID_TOOL_NAMES = frozenset(tool.value for tool in KnownTool)


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}.")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}.")
    return value


def _require_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{field_name} must be a positive number, got {value!r}.")
    return float(value)


def _normalize_command_tuple(values: Any, field_name: str) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise ValueError(f"{field_name} must be a sequence or set of command names.")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be non-empty strings, got {item!r}.")
        lowered = item.strip().lower()
        if lowered not in seen:
            seen.add(lowered)
            normalized.append(lowered)
    return tuple(normalized)


@dataclass(frozen=True)
class ExecutionAction:
    """Validated request to invoke a single execution tool."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""

    def __post_init__(self) -> None:
        normalized_tool = _require_non_empty_str(self.tool, "tool").lower()
        object.__setattr__(self, "tool", normalized_tool)

        if not isinstance(self.args, dict):
            raise ValueError(f"args must be a dictionary, got {type(self.args).__name__}.")
        for key in self.args:
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"args keys must be non-empty strings, got {key!r}.")
        object.__setattr__(self, "args", dict(self.args))

        if not isinstance(self.rationale, str):
            raise ValueError(f"rationale must be a string, got {type(self.rationale).__name__}.")
        object.__setattr__(self, "rationale", self.rationale.strip())


@dataclass
class ToolResult:
    """Structured outcome returned by an execution tool invocation."""

    tool: str
    ok: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    data: dict[str, Any] | None = None
    error: str | None = None
    duration_s: float = 0.0
    truncated: bool = False
    timed_out: bool = False

    def __post_init__(self) -> None:
        self.tool = _require_non_empty_str(self.tool, "tool").lower()
        if not isinstance(self.ok, bool):
            raise ValueError(f"ok must be a boolean, got {self.ok!r}.")
        if self.exit_code is not None and (
            isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int)
        ):
            raise ValueError(f"exit_code must be an integer or None, got {self.exit_code!r}.")
        if not isinstance(self.stdout, str):
            raise ValueError("stdout must be a string.")
        if not isinstance(self.stderr, str):
            raise ValueError("stderr must be a string.")
        if self.data is not None and not isinstance(self.data, dict):
            raise ValueError("data must be a dictionary or None.")
        if self.error is not None and not isinstance(self.error, str):
            raise ValueError("error must be a string or None.")
        if isinstance(self.duration_s, bool) or not isinstance(self.duration_s, (int, float)) or self.duration_s < 0:
            raise ValueError(f"duration_s must be a non-negative number, got {self.duration_s!r}.")
        self.duration_s = float(self.duration_s)
        if not isinstance(self.truncated, bool):
            raise ValueError(f"truncated must be a boolean, got {self.truncated!r}.")
        if not isinstance(self.timed_out, bool):
            raise ValueError(f"timed_out must be a boolean, got {self.timed_out!r}.")


@dataclass(frozen=True)
class ApprovalRequest:
    """Structured prompt sent to an ApprovalHandler before executing a gated action."""

    action: ExecutionAction
    risk: RiskLevel
    reason: str
    resolved_targets: tuple[str, ...] = ()
    command_preview: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, ExecutionAction):
            raise ValueError("action must be an ExecutionAction instance.")
        if not isinstance(self.risk, RiskLevel):
            raise ValueError(f"risk must be a RiskLevel enum value, got {self.risk!r}.")
        object.__setattr__(self, "reason", _require_non_empty_str(self.reason, "reason"))
        if not isinstance(self.resolved_targets, (list, tuple)):
            raise ValueError("resolved_targets must be a tuple or list of strings.")
        cleaned_targets: list[str] = []
        for target in self.resolved_targets:
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"resolved_targets entries must be non-empty strings, got {target!r}.")
            cleaned_targets.append(target.strip())
        object.__setattr__(self, "resolved_targets", tuple(cleaned_targets))
        if self.command_preview is not None:
            if not isinstance(self.command_preview, str):
                raise ValueError("command_preview must be a string or None.")
            object.__setattr__(self, "command_preview", self.command_preview.strip() or None)


@dataclass(frozen=True)
class ApprovalDecision:
    """Decision returned by an ApprovalHandler."""

    approved: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.approved, bool):
            raise ValueError(f"approved must be a boolean, got {self.approved!r}.")
        if not isinstance(self.reason, str):
            raise ValueError(f"reason must be a string, got {type(self.reason).__name__}.")
        object.__setattr__(self, "reason", self.reason.strip())


@dataclass
class VerificationResult:
    """Outcome of post-execution verification checks."""

    verified: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.verified, bool):
            raise ValueError(f"verified must be a boolean, got {self.verified!r}.")
        if not isinstance(self.checks, list) or any(not isinstance(item, dict) for item in self.checks):
            raise ValueError("checks must be a list of dictionaries.")
        if not isinstance(self.summary, str):
            raise ValueError("summary must be a string.")
        self.summary = self.summary.strip()


@dataclass(frozen=True)
class ExecutionPolicy:
    """Safety and resource policy governing all execution actions."""

    workspace_root: Path
    auto_approve_moderate: bool = False
    allow_high_risk_with_approval: bool = True
    allowed_commands: tuple[str, ...] = DEFAULT_ALLOWED_COMMANDS
    allowed_git_subcommands: tuple[str, ...] = DEFAULT_ALLOWED_GIT_SUBCOMMANDS
    denied_commands: tuple[str, ...] = DEFAULT_DENIED_COMMANDS
    default_timeout_seconds: float = DEFAULT_MAX_TIMEOUT_SECONDS
    max_timeout_seconds: float = MAX_ALLOWED_TIMEOUT_SECONDS
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_steps: int = DEFAULT_MAX_STEPS
    max_retries_per_step: int = DEFAULT_MAX_RETRIES_PER_STEP
    allow_symlinks_inside_workspace: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.workspace_root, str):
            if not self.workspace_root.strip():
                raise ValueError("workspace_root must be a non-empty path.")
            root_path = Path(self.workspace_root).expanduser()
        elif isinstance(self.workspace_root, Path):
            root_path = self.workspace_root.expanduser()
        else:
            raise ValueError(
                f"workspace_root must be a Path or str, got {type(self.workspace_root).__name__}."
            )
        object.__setattr__(self, "workspace_root", root_path.resolve())

        if not isinstance(self.auto_approve_moderate, bool):
            raise ValueError("auto_approve_moderate must be a boolean.")
        if not isinstance(self.allow_high_risk_with_approval, bool):
            raise ValueError("allow_high_risk_with_approval must be a boolean.")
        if not isinstance(self.allow_symlinks_inside_workspace, bool):
            raise ValueError("allow_symlinks_inside_workspace must be a boolean.")

        object.__setattr__(
            self,
            "allowed_commands",
            _normalize_command_tuple(self.allowed_commands, "allowed_commands"),
        )
        object.__setattr__(
            self,
            "allowed_git_subcommands",
            _normalize_command_tuple(self.allowed_git_subcommands, "allowed_git_subcommands"),
        )
        object.__setattr__(
            self,
            "denied_commands",
            _normalize_command_tuple(self.denied_commands, "denied_commands"),
        )

        default_timeout = _require_positive_float(
            self.default_timeout_seconds, "default_timeout_seconds"
        )
        max_timeout = _require_positive_float(self.max_timeout_seconds, "max_timeout_seconds")
        if default_timeout > max_timeout:
            raise ValueError("default_timeout_seconds cannot exceed max_timeout_seconds.")
        object.__setattr__(self, "default_timeout_seconds", default_timeout)
        object.__setattr__(self, "max_timeout_seconds", max_timeout)

        object.__setattr__(self, "max_output_bytes", _require_positive_int(self.max_output_bytes, "max_output_bytes"))
        object.__setattr__(self, "max_file_bytes", _require_positive_int(self.max_file_bytes, "max_file_bytes"))
        object.__setattr__(self, "max_steps", _require_positive_int(self.max_steps, "max_steps"))
        object.__setattr__(
            self,
            "max_retries_per_step",
            _require_non_negative_int(self.max_retries_per_step, "max_retries_per_step"),
        )

    def requires_approval(self, risk: RiskLevel) -> bool:
        """Return True when an action with the given RiskLevel requires human approval."""
        if not isinstance(risk, RiskLevel):
            raise ValueError(f"risk must be a RiskLevel enum value, got {risk!r}.")
        if risk is RiskLevel.SAFE:
            return False
        if risk is RiskLevel.MODERATE:
            return not self.auto_approve_moderate
        # HIGH risk always requires explicit human approval (or is blocked entirely).
        return True
