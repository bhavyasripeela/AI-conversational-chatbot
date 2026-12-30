"""Controlled filesystem, Python, and command execution tools.

IMPORTANT SECURITY NOTE:
Workspace path restrictions, command allowlists/denylists, sanitized environments,
and human approval gates are defense-in-depth policy controls — they are NOT a
complete OS-level sandbox or container. Python code execution in particular is
inherently powerful because Python's standard library can perform arbitrary I/O or
network calls once approved to run. Do not execute untrusted code without an
external OS-level sandbox.

All tool functions should be invoked through ExecutionRunner so validation,
risk classification, policy enforcement, approval gating, truncation, and secret
redaction are applied uniformly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from execution.safety import (
    build_sanitized_env,
    redact_secrets,
    resolve_workspace_path,
    validate_command,
)
from execution.types import (
    ExecutionPolicy,
    KnownTool,
    SafetyError,
    ToolResult,
)

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


def _truncate_text(text: str, max_bytes: int) -> tuple[str, bool]:
    """Truncate text to at most max_bytes UTF-8 bytes."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return clipped + "\n...[truncated]", True


def _resolve_timeout(raw_timeout: Any, policy: ExecutionPolicy) -> float:
    """Validate and clamp a per-call timeout against policy bounds."""
    if raw_timeout is None:
        return policy.default_timeout_seconds
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or raw_timeout <= 0:
        raise ValueError(f"timeout must be a positive number, got {raw_timeout!r}.")
    return min(float(raw_timeout), policy.max_timeout_seconds)


def _decode_stream(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return str(value)


def _finalize_result(
    tool: str,
    *,
    ok: bool,
    policy: ExecutionPolicy,
    exit_code: int | None = None,
    stdout: str = "",
    stderr: str = "",
    data: dict[str, Any] | None = None,
    error: str | None = None,
    duration_s: float = 0.0,
    truncated: bool = False,
    timed_out: bool = False,
) -> ToolResult:
    """Apply consistent secret redaction and byte truncation to a ToolResult."""
    redacted_stdout = redact_secrets(stdout)
    redacted_stderr = redact_secrets(stderr)
    redacted_error = redact_secrets(error) if error is not None else None

    out_text, out_trunc = _truncate_text(redacted_stdout, policy.max_output_bytes)
    err_text, err_trunc = _truncate_text(redacted_stderr, policy.max_output_bytes)
    if redacted_error is not None:
        redacted_error, err_msg_trunc = _truncate_text(redacted_error, policy.max_output_bytes)
    else:
        err_msg_trunc = False

    return ToolResult(
        tool=tool,
        ok=ok,
        exit_code=exit_code,
        stdout=out_text,
        stderr=err_text,
        data=data,
        error=redacted_error,
        duration_s=max(0.0, duration_s),
        truncated=truncated or out_trunc or err_trunc or err_msg_trunc,
        timed_out=timed_out,
    )


def _require_str_arg(args: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Argument {key!r} must be a string.")
    if not allow_empty and not value.strip():
        raise ValueError(f"Argument {key!r} must be a non-empty string.")
    return value


def _check_content_size(content: str, policy: ExecutionPolicy, label: str = "content") -> None:
    size = len(content.encode("utf-8"))
    if size > policy.max_file_bytes:
        raise ValueError(
            f"{label} size ({size} bytes) exceeds policy limit ({policy.max_file_bytes} bytes)."
        )


def tool_read_file(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """Read a UTF-8 text file strictly inside the workspace."""
    t0 = time.perf_counter()
    tool = KnownTool.READ_FILE.value
    try:
        raw_path = _require_str_arg(args, "path")
        target = resolve_workspace_path(raw_path, policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    if not target.exists():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"File not found: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )
    if not target.is_file():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Path is not a regular file: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )

    try:
        size = target.stat().st_size
        if size > policy.max_file_bytes:
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=(
                    f"File {raw_path!r} ({size} bytes) exceeds policy limit "
                    f"({policy.max_file_bytes} bytes)."
                ),
                duration_s=time.perf_counter() - t0,
            )
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"File {raw_path!r} is not valid UTF-8: {exc}",
            duration_s=time.perf_counter() - t0,
        )
    except OSError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to read file {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        stdout=content,
        data={"path": str(target), "size_bytes": len(content.encode("utf-8"))},
        duration_s=time.perf_counter() - t0,
    )


def tool_write_file(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """Create (or explicitly overwrite) a UTF-8 text file inside the workspace.

    Refuses to silently overwrite an existing file unless overwrite=True is passed.
    """
    t0 = time.perf_counter()
    tool = KnownTool.WRITE_FILE.value
    try:
        raw_path = _require_str_arg(args, "path")
        content = _require_str_arg(args, "content", allow_empty=True)
        overwrite = args.get("overwrite", False)
        if not isinstance(overwrite, bool):
            raise ValueError(f"Argument 'overwrite' must be a boolean, got {overwrite!r}.")
        _check_content_size(content, policy)
        target = resolve_workspace_path(raw_path, policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    if target.exists():
        if not target.is_file():
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=f"Target path exists and is not a file: {raw_path}",
                duration_s=time.perf_counter() - t0,
            )
        if not overwrite:
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=(
                    f"Refusing to overwrite existing file {raw_path!r}. "
                    "Pass overwrite=True explicitly or use modify_file."
                ),
                duration_s=time.perf_counter() - t0,
            )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # Revalidate immediately before writing to reduce TOCTOU risk.
        target = resolve_workspace_path(raw_path, policy)
        if target.exists() and not overwrite:
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=f"Refusing to overwrite existing file {raw_path!r}.",
                duration_s=time.perf_counter() - t0,
            )
        existed = target.exists()
        target.write_text(content, encoding="utf-8")
    except (OSError, SafetyError) as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to write file {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    size_bytes = len(content.encode("utf-8"))
    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        data={
            "path": str(target),
            "size_bytes": size_bytes,
            "created": not existed,
            "overwritten": existed,
        },
        duration_s=time.perf_counter() - t0,
    )


def tool_modify_file(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """Apply an exact string replacement inside an existing UTF-8 workspace file."""
    t0 = time.perf_counter()
    tool = KnownTool.MODIFY_FILE.value
    try:
        raw_path = _require_str_arg(args, "path")
        target_text = _require_str_arg(args, "target")
        replacement = _require_str_arg(args, "replacement", allow_empty=True)
        replace_all = args.get("replace_all", False)
        if not isinstance(replace_all, bool):
            raise ValueError(f"Argument 'replace_all' must be a boolean, got {replace_all!r}.")
        target = resolve_workspace_path(raw_path, policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    if not target.exists():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"File not found: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )
    if not target.is_file():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Path is not a regular file: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )

    try:
        if target.stat().st_size > policy.max_file_bytes:
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=f"File {raw_path!r} exceeds policy size limit ({policy.max_file_bytes} bytes).",
                duration_s=time.perf_counter() - t0,
            )
        original = target.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"File {raw_path!r} is not valid UTF-8: {exc}",
            duration_s=time.perf_counter() - t0,
        )
    except OSError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to read file {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    occurrences = original.count(target_text)
    if occurrences == 0:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Target text not found in {raw_path!r}. No changes were made.",
            duration_s=time.perf_counter() - t0,
        )

    if replace_all:
        updated = original.replace(target_text, replacement)
        replacements = occurrences
    else:
        updated = original.replace(target_text, replacement, 1)
        replacements = 1

    try:
        _check_content_size(updated, policy, label="modified content")
        # Revalidate immediately before writing to reduce TOCTOU risk.
        target = resolve_workspace_path(raw_path, policy)
        target.write_text(updated, encoding="utf-8")
    except (ValueError, OSError, SafetyError) as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to modify file {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        data={
            "path": str(target),
            "replacements": replacements,
            "size_bytes": len(updated.encode("utf-8")),
        },
        duration_s=time.perf_counter() - t0,
    )


def tool_list_dir(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """List entries inside a directory within the workspace (excluding sensitive names)."""
    t0 = time.perf_counter()
    tool = KnownTool.LIST_DIR.value
    raw_path = args.get("path", ".")
    try:
        if not isinstance(raw_path, str):
            raise ValueError("Argument 'path' must be a string.")
        target = resolve_workspace_path(raw_path.strip() or ".", policy, allow_root=True)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    if not target.exists():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Directory not found: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )
    if not target.is_dir():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Path is not a directory: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )

    try:
        entries: list[dict[str, Any]] = []
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            entry_type = "dir" if entry.is_dir() else "file" if entry.is_file() else "other"
            entries.append({"name": entry.name, "type": entry_type})
    except OSError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to list directory {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    stdout = "\n".join(f"[{e['type']}] {e['name']}" for e in entries)
    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        stdout=stdout,
        data={"path": str(target), "entries": entries, "count": len(entries)},
        duration_s=time.perf_counter() - t0,
    )


def tool_file_exists(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """Check whether a path exists inside the workspace."""
    t0 = time.perf_counter()
    tool = KnownTool.FILE_EXISTS.value
    try:
        raw_path = _require_str_arg(args, "path")
        target = resolve_workspace_path(raw_path, policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    exists = target.exists()
    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        stdout="true" if exists else "false",
        data={
            "path": str(target),
            "exists": exists,
            "is_file": target.is_file() if exists else False,
            "is_dir": target.is_dir() if exists else False,
        },
        duration_s=time.perf_counter() - t0,
    )


def tool_delete_file(args: dict[str, Any], policy: ExecutionPolicy) -> ToolResult:
    """Delete a single regular file strictly inside the workspace."""
    t0 = time.perf_counter()
    tool = KnownTool.DELETE_FILE.value
    try:
        raw_path = _require_str_arg(args, "path")
        target = resolve_workspace_path(raw_path, policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc), duration_s=time.perf_counter() - t0)

    if not target.exists():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"File not found: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )
    if not target.is_file():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"delete_file only supports regular files, not directory/special path: {raw_path}",
            duration_s=time.perf_counter() - t0,
        )

    try:
        # Revalidate immediately before deleting to reduce TOCTOU risk.
        target = resolve_workspace_path(raw_path, policy)
        target.unlink()
    except (OSError, SafetyError) as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to delete file {raw_path!r}: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    return _finalize_result(
        tool,
        ok=True,
        policy=policy,
        data={"path": str(target), "deleted": True},
        duration_s=time.perf_counter() - t0,
    )


def _execute_subprocess(
    tool: str,
    command: list[str],
    *,
    policy: ExecutionPolicy,
    timeout: float,
    subprocess_run: SubprocessRunner,
    extra_data: dict[str, Any] | None = None,
) -> ToolResult:
    """Execute a validated argument-list command with shell=False and sanitized env."""
    t0 = time.perf_counter()
    env = build_sanitized_env()
    try:
        completed = subprocess_run(
            command,
            cwd=str(policy.workspace_root),
            env=env,
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - t0
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            exit_code=None,
            stdout=_decode_stream(getattr(exc, "stdout", None)),
            stderr=_decode_stream(getattr(exc, "stderr", None)),
            data=extra_data,
            error=f"Command timed out after {timeout:.1f}s.",
            duration_s=duration,
            timed_out=True,
        )
    except FileNotFoundError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            data=extra_data,
            error=f"Executable not found: {exc}",
            duration_s=time.perf_counter() - t0,
        )
    except OSError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            data=extra_data,
            error=f"Failed to execute command: {exc}",
            duration_s=time.perf_counter() - t0,
        )

    duration = time.perf_counter() - t0
    exit_code = completed.returncode
    data = dict(extra_data or {})
    data["command"] = list(command)
    return _finalize_result(
        tool,
        ok=(exit_code == 0),
        policy=policy,
        exit_code=exit_code,
        stdout=_decode_stream(completed.stdout),
        stderr=_decode_stream(completed.stderr),
        data=data,
        error=None if exit_code == 0 else f"Command exited with code {exit_code}.",
        duration_s=duration,
    )


def tool_run_command(
    args: dict[str, Any],
    policy: ExecutionPolicy,
    *,
    subprocess_run: SubprocessRunner = subprocess.run,
) -> ToolResult:
    """Run a policy-validated argument-list command inside the workspace."""
    tool = KnownTool.RUN_COMMAND.value
    try:
        validated = validate_command(args.get("command"), policy)
        timeout = _resolve_timeout(args.get("timeout"), policy)
    except (ValueError, SafetyError) as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc))

    return _execute_subprocess(
        tool,
        list(validated),
        policy=policy,
        timeout=timeout,
        subprocess_run=subprocess_run,
    )


def tool_run_python(
    args: dict[str, Any],
    policy: ExecutionPolicy,
    *,
    subprocess_run: SubprocessRunner = subprocess.run,
) -> ToolResult:
    """Execute a workspace Python script or approved inline code using sys.executable."""
    tool = KnownTool.RUN_PYTHON.value
    raw_path = args.get("path")
    raw_code = args.get("code")
    raw_script_args = args.get("args", [])

    if bool(raw_path) == bool(raw_code):
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error="Specify exactly one of 'path' or 'code' for run_python.",
        )

    try:
        timeout = _resolve_timeout(args.get("timeout"), policy)
        if not isinstance(raw_script_args, (list, tuple)) or any(
            not isinstance(item, str) for item in raw_script_args
        ):
            raise ValueError("Argument 'args' must be a list of strings.")
        script_args = list(raw_script_args)
    except ValueError as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc))

    if isinstance(raw_path, str) and raw_path.strip():
        try:
            target = resolve_workspace_path(raw_path, policy)
        except SafetyError as exc:
            return _finalize_result(tool, ok=False, policy=policy, error=str(exc))
        if not target.exists() or not target.is_file():
            return _finalize_result(
                tool,
                ok=False,
                policy=policy,
                error=f"Python script not found: {raw_path}",
            )
        command = [sys.executable, str(target), *script_args]
        return _execute_subprocess(
            tool,
            command,
            policy=policy,
            timeout=timeout,
            subprocess_run=subprocess_run,
            extra_data={"script": str(target)},
        )

    # Inline code mode (always HIGH risk in classify_action_risk).
    if not isinstance(raw_code, str) or not raw_code.strip():
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error="Argument 'code' must be a non-empty string.",
        )
    try:
        _check_content_size(raw_code, policy, label="Python code")
    except ValueError as exc:
        return _finalize_result(tool, ok=False, policy=policy, error=str(exc))

    temp_dir = policy.workspace_root / ".autopilot_tmp"
    temp_script: Path | None = None
    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="exec_", suffix=".py", dir=str(temp_dir))
        temp_script = Path(temp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(raw_code)
        command = [sys.executable, str(temp_script), *script_args]
        return _execute_subprocess(
            tool,
            command,
            policy=policy,
            timeout=timeout,
            subprocess_run=subprocess_run,
            extra_data={"inline_code": True},
        )
    except OSError as exc:
        return _finalize_result(
            tool,
            ok=False,
            policy=policy,
            error=f"Unable to stage inline Python script: {exc}",
        )
    finally:
        if temp_script is not None:
            try:
                temp_script.unlink(missing_ok=True)
            except OSError:
                pass
        if temp_dir.exists():
            try:
                if not any(temp_dir.iterdir()):
                    temp_dir.rmdir()
            except OSError:
                pass
