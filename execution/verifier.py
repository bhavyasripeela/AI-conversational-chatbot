"""Independent post-execution verification for filesystem and command outcomes."""

from __future__ import annotations

import ast
import json
from typing import Any, Sequence

from execution.safety import redact_secrets, resolve_workspace_path
from execution.types import (
    ExecutionPolicy,
    SafetyError,
    ToolResult,
    VerificationResult,
)

SUPPORTED_VERIFICATION_TYPES = frozenset(
    {
        "file_exists",
        "file_non_empty",
        "file_contains",
        "file_not_contains",
        "python_syntax",
        "json_valid",
        "exit_code_zero",
        "exit_code",
        "stdout_contains",
        "stdout_non_empty",
        "stdout_equals",
    }
)

# Per-check schema: (required_keys, optional_keys)
_CHECK_KEY_SCHEMAS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "file_exists": (frozenset({"path"}), frozenset({"exists"})),
    "file_non_empty": (frozenset({"path"}), frozenset()),
    "file_contains": (frozenset({"path", "text"}), frozenset()),
    "file_not_contains": (frozenset({"path", "text"}), frozenset()),
    "python_syntax": (frozenset({"path"}), frozenset()),
    "json_valid": (frozenset(), frozenset({"path", "tool"})),
    "exit_code_zero": (frozenset(), frozenset({"tool"})),
    "exit_code": (frozenset(), frozenset({"tool", "code"})),
    "stdout_contains": (frozenset({"text"}), frozenset({"tool"})),
    "stdout_non_empty": (frozenset(), frozenset({"tool"})),
    "stdout_equals": (frozenset({"text"}), frozenset({"tool", "strip"})),
}


def validate_verification_check(check: Any) -> dict[str, Any]:
    """Validate and normalize a single verification check against the verifier schema.

    Raises ValueError on unsupported types, missing required fields, wrong field types,
    or unknown/misnamed fields (e.g. 'expected_output' instead of 'text').
    """
    if not isinstance(check, dict):
        raise ValueError("Verification check must be a dictionary.")

    raw_type = check.get("type")
    if not isinstance(raw_type, str) or raw_type.strip().lower() not in SUPPORTED_VERIFICATION_TYPES:
        allowed = ", ".join(sorted(SUPPORTED_VERIFICATION_TYPES))
        raise ValueError(
            f"Unsupported verification check type {raw_type!r}. Supported types: {allowed}."
        )
    check_type = raw_type.strip().lower()
    required_keys, optional_keys = _CHECK_KEY_SCHEMAS[check_type]
    allowed_keys = frozenset({"type"}) | required_keys | optional_keys

    unknown_keys = sorted(set(check.keys()) - allowed_keys)
    if unknown_keys:
        raise ValueError(
            f"Verification check {check_type!r} has unsupported field(s): {', '.join(unknown_keys)}. "
            f"Allowed fields: {', '.join(sorted(allowed_keys))}."
        )

    missing_keys = sorted(key for key in required_keys if key not in check)
    if missing_keys:
        raise ValueError(
            f"Verification check {check_type!r} is missing required field(s): {', '.join(missing_keys)}."
        )

    normalized: dict[str, Any] = {"type": check_type}

    if "path" in check:
        raw_path = check["path"]
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Verification check {check_type!r} field 'path' must be a non-empty string.")
        normalized["path"] = raw_path.strip()

    if "tool" in check:
        raw_tool = check["tool"]
        if not isinstance(raw_tool, str) or not raw_tool.strip():
            raise ValueError(f"Verification check {check_type!r} field 'tool' must be a non-empty string.")
        normalized["tool"] = raw_tool.strip().lower()

    if check_type == "json_valid" and "path" in normalized and "tool" in normalized:
        raise ValueError("Verification check 'json_valid' cannot specify both 'path' and 'tool'.")

    if "exists" in check:
        if not isinstance(check["exists"], bool):
            raise ValueError("Verification check 'file_exists' field 'exists' must be a boolean.")
        normalized["exists"] = check["exists"]

    if "text" in check:
        raw_text = check["text"]
        if check_type == "stdout_equals":
            if not isinstance(raw_text, str):
                raise ValueError("Verification check 'stdout_equals' field 'text' must be a string.")
        else:
            if not isinstance(raw_text, str) or not raw_text:
                raise ValueError(
                    f"Verification check {check_type!r} field 'text' must be a non-empty string."
                )
        normalized["text"] = raw_text

    if "code" in check:
        raw_code = check["code"]
        if isinstance(raw_code, bool) or not isinstance(raw_code, int):
            raise ValueError("Verification check 'exit_code' field 'code' must be an integer.")
        normalized["code"] = raw_code

    if "strip" in check:
        if not isinstance(check["strip"], bool):
            raise ValueError("Verification check 'stdout_equals' field 'strip' must be a boolean.")
        normalized["strip"] = check["strip"]

    return normalized


def _read_workspace_text(
    check_type: str,
    raw_path: Any,
    policy: ExecutionPolicy,
) -> tuple[str | None, dict[str, Any] | None]:
    """Validate, size-check, and read a UTF-8 workspace file safely."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, {"type": check_type, "passed": False, "detail": "Missing or invalid 'path'."}

    try:
        target = resolve_workspace_path(raw_path, policy)
    except SafetyError as exc:
        return None, {"type": check_type, "path": raw_path, "passed": False, "detail": str(exc)}

    if not target.exists() or not target.is_file():
        return None, {
            "type": check_type,
            "path": raw_path,
            "passed": False,
            "detail": f"File does not exist: {raw_path}",
        }

    try:
        if target.stat().st_size > policy.max_file_bytes:
            return None, {
                "type": check_type,
                "path": raw_path,
                "passed": False,
                "detail": f"File exceeds policy size limit ({policy.max_file_bytes} bytes).",
            }
        content = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, {
            "type": check_type,
            "path": raw_path,
            "passed": False,
            "detail": f"Unable to read file: {exc}",
        }

    return content, None


def _check_file_exists(check: dict[str, Any], policy: ExecutionPolicy) -> dict[str, Any]:
    raw_path = check.get("path")
    expect_exists = check.get("exists", True)
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {"type": "file_exists", "passed": False, "detail": "Missing or invalid 'path'."}
    if not isinstance(expect_exists, bool):
        return {"type": "file_exists", "passed": False, "detail": "'exists' must be a boolean."}

    try:
        target = resolve_workspace_path(raw_path, policy)
    except SafetyError as exc:
        return {"type": "file_exists", "path": raw_path, "passed": False, "detail": str(exc)}

    actual = target.exists()
    passed = actual == expect_exists
    return {
        "type": "file_exists",
        "path": raw_path,
        "expected": expect_exists,
        "actual": actual,
        "passed": passed,
        "detail": "OK" if passed else f"Expected exists={expect_exists}, found exists={actual}.",
    }


def _check_file_non_empty(check: dict[str, Any], policy: ExecutionPolicy) -> dict[str, Any]:
    raw_path = check.get("path")
    content, err = _read_workspace_text("file_non_empty", raw_path, policy)
    if err is not None:
        return err

    passed = bool(content and content.strip())
    return {
        "type": "file_non_empty",
        "path": raw_path,
        "passed": passed,
        "detail": "OK" if passed else f"File {raw_path!r} is empty or whitespace-only.",
    }


def _check_file_contains(check: dict[str, Any], policy: ExecutionPolicy) -> dict[str, Any]:
    raw_path = check.get("path")
    expected_text = check.get("text")
    if not isinstance(expected_text, str) or not expected_text:
        return {"type": "file_contains", "passed": False, "detail": "Missing or invalid 'text'."}

    content, err = _read_workspace_text("file_contains", raw_path, policy)
    if err is not None:
        return err

    passed = expected_text in (content or "")
    return {
        "type": "file_contains",
        "path": raw_path,
        "passed": passed,
        "detail": "OK" if passed else f"Expected substring not found in {raw_path!r}.",
    }


def _check_file_not_contains(check: dict[str, Any], policy: ExecutionPolicy) -> dict[str, Any]:
    raw_path = check.get("path")
    forbidden_text = check.get("text")
    if not isinstance(forbidden_text, str) or not forbidden_text:
        return {"type": "file_not_contains", "passed": False, "detail": "Missing or invalid 'text'."}

    content, err = _read_workspace_text("file_not_contains", raw_path, policy)
    if err is not None:
        return err

    passed = forbidden_text not in (content or "")
    return {
        "type": "file_not_contains",
        "path": raw_path,
        "passed": passed,
        "detail": "OK" if passed else f"Forbidden substring still present in {raw_path!r}.",
    }


def _check_python_syntax(check: dict[str, Any], policy: ExecutionPolicy) -> dict[str, Any]:
    raw_path = check.get("path")
    content, err = _read_workspace_text("python_syntax", raw_path, policy)
    if err is not None:
        return err

    try:
        ast.parse(content or "", filename=str(raw_path))
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
        return {
            "type": "python_syntax",
            "path": raw_path,
            "passed": False,
            "detail": f"Python syntax error at {line_info}: {exc.msg}",
        }
    except ValueError as exc:
        return {
            "type": "python_syntax",
            "path": raw_path,
            "passed": False,
            "detail": f"Unable to parse Python source: {exc}",
        }

    return {"type": "python_syntax", "path": raw_path, "passed": True, "detail": "OK"}


def _check_json_valid(
    check: dict[str, Any],
    policy: ExecutionPolicy,
    results: Sequence[ToolResult],
) -> dict[str, Any]:
    raw_path = check.get("path")
    raw_tool = check.get("tool")
    if raw_path is not None and raw_tool is not None:
        return {
            "type": "json_valid",
            "passed": False,
            "detail": "Specify either 'path' or 'tool' for json_valid, not both.",
        }

    if raw_path is not None:
        content, err = _read_workspace_text("json_valid", raw_path, policy)
        if err is not None:
            return err
        source_label = str(raw_path)
    elif raw_tool is not None:
        if not isinstance(raw_tool, str) or not raw_tool.strip():
            return {"type": "json_valid", "passed": False, "detail": "Invalid 'tool' filter."}
        tool_filter = raw_tool.strip().lower()
        candidates = [res for res in results if res.tool == tool_filter]
        if not candidates:
            return {
                "type": "json_valid",
                "tool": tool_filter,
                "passed": False,
                "detail": "No matching tool result recorded.",
            }
        content = candidates[-1].stdout
        source_label = f"{tool_filter} stdout"
    else:
        if not results:
            return {
                "type": "json_valid",
                "passed": False,
                "detail": "Missing 'path' or tool result for json_valid.",
            }
        content = results[-1].stdout
        source_label = f"{results[-1].tool} stdout"

    if not isinstance(content, str) or not content.strip():
        return {
            "type": "json_valid",
            "passed": False,
            "detail": f"Content from {source_label} is empty and not valid JSON.",
        }

    try:
        json.loads(content)
    except json.JSONDecodeError as exc:
        return {
            "type": "json_valid",
            "passed": False,
            "detail": f"Invalid JSON in {source_label} at line {exc.lineno}, column {exc.colno}: {exc.msg}",
        }

    return {"type": "json_valid", "passed": True, "detail": "OK"}


def _check_exit_code(
    check: dict[str, Any],
    results: Sequence[ToolResult],
    *,
    expected_code: int | None = None,
) -> dict[str, Any]:
    check_type = str(check.get("type") or "exit_code")
    if expected_code is None:
        raw_expected = check.get("code", 0)
        if isinstance(raw_expected, bool) or not isinstance(raw_expected, int):
            return {"type": check_type, "passed": False, "detail": "'code' must be an integer."}
        expected_code = raw_expected

    tool_filter = check.get("tool")
    if tool_filter is not None and (not isinstance(tool_filter, str) or not tool_filter.strip()):
        return {"type": check_type, "passed": False, "detail": "Invalid 'tool' filter."}
    normalized_tool = tool_filter.strip().lower() if isinstance(tool_filter, str) else None

    candidates = [
        res
        for res in results
        if res.exit_code is not None
        and (normalized_tool is None or res.tool == normalized_tool)
    ]
    if not candidates:
        return {
            "type": check_type,
            "expected": expected_code,
            "passed": False,
            "detail": "No command or Python execution result with an exit code was recorded.",
        }

    last = candidates[-1]
    passed = last.ok and last.exit_code == expected_code and not last.timed_out
    return {
        "type": check_type,
        "tool": last.tool,
        "expected": expected_code,
        "actual": last.exit_code,
        "timed_out": last.timed_out,
        "passed": passed,
        "detail": (
            "OK"
            if passed
            else f"Expected exit_code={expected_code} (ok=True), got exit_code={last.exit_code} (ok={last.ok}, timed_out={last.timed_out})."
        ),
    }


def _filter_tool_results(
    check: dict[str, Any],
    results: Sequence[ToolResult],
) -> tuple[list[ToolResult], dict[str, Any] | None]:
    check_type = str(check.get("type") or "unknown")
    tool_filter = check.get("tool")
    if tool_filter is not None and (not isinstance(tool_filter, str) or not tool_filter.strip()):
        return [], {"type": check_type, "passed": False, "detail": "Invalid 'tool' filter."}
    normalized = tool_filter.strip().lower() if isinstance(tool_filter, str) else None
    candidates = [res for res in results if normalized is None or res.tool == normalized]
    if not candidates:
        return [], {
            "type": check_type,
            "passed": False,
            "detail": "No matching tool result recorded.",
        }
    return candidates, None


def _check_stdout_contains(check: dict[str, Any], results: Sequence[ToolResult]) -> dict[str, Any]:
    expected_text = check.get("text")
    if not isinstance(expected_text, str) or not expected_text:
        return {"type": "stdout_contains", "passed": False, "detail": "Missing or invalid 'text'."}

    candidates, err = _filter_tool_results(check, results)
    if err is not None:
        return err

    matched = any(expected_text in res.stdout for res in candidates)
    return {
        "type": "stdout_contains",
        "passed": matched,
        "detail": "OK" if matched else "Expected text not found in captured stdout.",
    }


def _check_stdout_non_empty(check: dict[str, Any], results: Sequence[ToolResult]) -> dict[str, Any]:
    candidates, err = _filter_tool_results(check, results)
    if err is not None:
        return err

    last = candidates[-1]
    passed = bool(last.stdout and last.stdout.strip())
    return {
        "type": "stdout_non_empty",
        "tool": last.tool,
        "passed": passed,
        "detail": "OK" if passed else "Captured stdout is empty or whitespace-only.",
    }


def _check_stdout_equals(check: dict[str, Any], results: Sequence[ToolResult]) -> dict[str, Any]:
    expected_text = check.get("text")
    strip_whitespace = check.get("strip", True)
    if not isinstance(expected_text, str):
        return {"type": "stdout_equals", "passed": False, "detail": "Missing or invalid 'text'."}
    if not isinstance(strip_whitespace, bool):
        return {"type": "stdout_equals", "passed": False, "detail": "'strip' must be a boolean."}

    candidates, err = _filter_tool_results(check, results)
    if err is not None:
        return err

    last = candidates[-1]
    actual = last.stdout.strip() if strip_whitespace else last.stdout
    expected = expected_text.strip() if strip_whitespace else expected_text
    passed = actual == expected
    return {
        "type": "stdout_equals",
        "tool": last.tool,
        "passed": passed,
        "detail": "OK" if passed else "Captured stdout did not match expected exact value.",
    }


def verify_outcomes(
    checks: Sequence[dict[str, Any]],
    policy: ExecutionPolicy,
    results: Sequence[ToolResult] = (),
) -> VerificationResult:
    """Verify actual filesystem state and tool results against explicit post-conditions.

    Never returns verified=True when checks is empty or any check fails.
    """
    if not isinstance(policy, ExecutionPolicy):
        return VerificationResult(
            verified=False,
            checks=[{"type": "policy", "passed": False, "detail": "Invalid ExecutionPolicy."}],
            summary="Verification failed: invalid policy.",
        )

    if not checks:
        return VerificationResult(
            verified=False,
            checks=[
                {
                    "type": "post_conditions",
                    "passed": False,
                    "detail": "No verification checks were provided.",
                }
            ],
            summary="Verification failed: no post-conditions provided.",
        )

    outcomes: list[dict[str, Any]] = []
    for item in checks:
        if not isinstance(item, dict):
            outcomes.append(
                {"type": "invalid", "passed": False, "detail": "Check entry must be a dictionary."}
            )
            continue

        check_type = str(item.get("type") or "").strip().lower()
        if check_type == "file_exists":
            outcome = _check_file_exists(item, policy)
        elif check_type == "file_non_empty":
            outcome = _check_file_non_empty(item, policy)
        elif check_type == "file_contains":
            outcome = _check_file_contains(item, policy)
        elif check_type == "file_not_contains":
            outcome = _check_file_not_contains(item, policy)
        elif check_type == "python_syntax":
            outcome = _check_python_syntax(item, policy)
        elif check_type == "json_valid":
            outcome = _check_json_valid(item, policy, results)
        elif check_type == "exit_code_zero":
            outcome = _check_exit_code(item, results, expected_code=0)
        elif check_type == "exit_code":
            outcome = _check_exit_code(item, results)
        elif check_type == "stdout_contains":
            outcome = _check_stdout_contains(item, results)
        elif check_type == "stdout_non_empty":
            outcome = _check_stdout_non_empty(item, results)
        elif check_type == "stdout_equals":
            outcome = _check_stdout_equals(item, results)
        else:
            outcome = {
                "type": check_type or "unknown",
                "passed": False,
                "detail": f"Unsupported verification check type: {check_type!r}.",
            }

        if isinstance(outcome.get("detail"), str):
            outcome["detail"] = redact_secrets(outcome["detail"])
        outcomes.append(outcome)

    passed_count = sum(1 for item in outcomes if item.get("passed") is True)
    total_count = len(outcomes)
    all_passed = passed_count == total_count
    summary = f"Verification {'passed' if all_passed else 'failed'}: {passed_count}/{total_count} check(s) passed."
    return VerificationResult(verified=all_passed, checks=outcomes, summary=summary)
