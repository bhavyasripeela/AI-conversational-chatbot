"""Safety controls for workspace paths, commands, environments, and secret redaction."""

from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping, Sequence

from execution.types import (
    ExecutionAction,
    ExecutionPolicy,
    KnownTool,
    RiskLevel,
    SafetyError,
)

_SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        ".netrc",
        ".npmrc",
        ".pypirc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "authorized_keys",
        "known_hosts",
        "credentials",
        "credentials.json",
        "service_account.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        "master.key",
        "wallet.dat",
        "history.json",
        "history.json.tmp",
        "memory.db",
        "memory.db-wal",
        "memory.db-shm",
        "memory.db-journal",
    }
)

_SENSITIVE_DIR_NAMES = frozenset(
    {
        ".git",
        ".ssh",
        ".gnupg",
        ".aws",
        ".azure",
        ".kube",
        ".autopilot_memory",
    }
)

_SENSITIVE_EXTENSIONS = frozenset(
    {
        ".pem",
        ".key",
        ".pfx",
        ".p12",
        ".jks",
        ".keystore",
        ".kdbx",
        ".ppk",
        ".db-wal",
        ".db-shm",
        ".db-journal",
    }
)

_WINDOWS_EXECUTABLE_SUFFIXES = (".exe", ".cmd", ".bat", ".com")

_SHELL_METACHAR_RE = re.compile(r"[;&|`$<>]|[\r\n]")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")

_ALLOWED_ENV_VARS = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "VIRTUAL_ENV",
    }
)

_EXTRA_SECRET_PATTERNS = (
    # PEM private key blocks.
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----", re.DOTALL),
    # AWS access key IDs.
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # GitHub personal access tokens.
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    # Hugging Face tokens.
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    # Slack tokens.
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    # Environment variable assignments for common secret names.
    re.compile(
        r"(?im)^(\s*[A-Z0-9_]*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|SECRET|PASSWORD|PRIVATE_KEY|CLIENT_SECRET)[A-Z0-9_]*\s*[=:]\s*)(.+)$"
    ),
)

_BASE_SECRET_PATTERNS = (
    # Common provider API key prefixes (Groq, OpenAI-style, Gemini/Google, Anthropic).
    re.compile(r"\b(?:gsk_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{12,})"),
    # Bearer tokens in HTTP errors.
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    # Generic key/token assignments such as api_key=... or token: ...
    re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|secret|password)\s*[=:]\s*)([^\s,;'\"]+)"),
)

_SAFE_READ_TOOLS = frozenset(
    {
        KnownTool.READ_FILE.value,
        KnownTool.LIST_DIR.value,
        KnownTool.FILE_EXISTS.value,
    }
)


def redact_secrets(text: str) -> str:
    """Redact API keys, bearer tokens, private keys, and secret assignments from text."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = _BASE_SECRET_PATTERNS[0].sub("[REDACTED_KEY]", text)
    cleaned = _BASE_SECRET_PATTERNS[1].sub(r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _BASE_SECRET_PATTERNS[2].sub(r"\1[REDACTED]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[0].sub("[REDACTED_PRIVATE_KEY]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[1].sub("[REDACTED_AWS_KEY]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[2].sub("[REDACTED_GITHUB_TOKEN]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[3].sub("[REDACTED_HF_TOKEN]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[4].sub("[REDACTED_SLACK_TOKEN]", cleaned)
    cleaned = _EXTRA_SECRET_PATTERNS[5].sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _is_within_root(candidate: Path, root: Path) -> bool:
    """Return True when candidate resolves inside or equal to root (Windows-safe)."""
    norm_candidate = os.path.normcase(str(candidate))
    norm_root = os.path.normcase(str(root))
    try:
        common = os.path.commonpath([norm_candidate, norm_root])
    except ValueError:
        # Different drives on Windows (e.g. C:\ vs D:\).
        return False
    return common == norm_root


def _has_windows_alternate_data_stream(raw_path: str) -> bool:
    """Detect NTFS Alternate Data Stream syntax such as file.txt:secret."""
    remainder = raw_path[2:] if _WINDOWS_DRIVE_RE.match(raw_path) else raw_path
    return ":" in remainder


def _extract_path_parts(path: Path, workspace_root: Path | None = None) -> tuple[str, ...]:
    if workspace_root is not None and _is_within_root(path, workspace_root):
        try:
            rel = path.relative_to(workspace_root)
            return tuple(part.lower() for part in rel.parts)
        except ValueError:
            pass
    return tuple(part.lower() for part in path.parts)


def is_sensitive_path(path: str | Path, workspace_root: Path | None = None) -> bool:
    """Return True if path refers to .env, .git, credentials, SSH keys, or similar secrets."""
    if isinstance(path, str):
        if not path.strip():
            return False
        raw_parts = PureWindowsPath(path.replace("/", "\\")).parts
        parts = tuple(part.lower() for part in raw_parts if part not in {".", "\\", "/"})
        name = parts[-1] if parts else ""
    else:
        parts = _extract_path_parts(path, workspace_root)
        name = path.name.lower()

    for part in parts:
        if part in _SENSITIVE_DIR_NAMES:
            return True
        if part == ".env" or part.startswith(".env."):
            return True

    if name in _SENSITIVE_EXACT_NAMES:
        return True
    if name == ".env" or name.startswith(".env."):
        return True
    if any(name.endswith(ext) for ext in _SENSITIVE_EXTENSIONS):
        return True
    if "credentials" in name and name.endswith((".json", ".yaml", ".yml", ".toml", ".ini")):
        return True
    return False


def resolve_workspace_path(
    raw_path: str | Path,
    policy: ExecutionPolicy,
    *,
    check_sensitive: bool = True,
    allow_root: bool = False,
) -> Path:
    """Validate and resolve a path strictly inside policy.workspace_root.

    Protects against:
    - Empty / null-byte paths and NTFS alternate data streams.
    - Relative '..' traversal outside the workspace.
    - Absolute paths outside the workspace (including cross-drive Windows paths).
    - Symlink escapes pointing outside the workspace (or all symlinks if disallowed).
    - Sensitive files/directories (.env, .git, SSH keys, credentials).
    """
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = raw_path
    else:
        raise SafetyError(f"Path must be a string or Path, got {type(raw_path).__name__}.")

    if not raw_str.strip():
        raise SafetyError("Path cannot be empty.")
    if "\x00" in raw_str:
        raise SafetyError("Path contains a null byte.")
    if _has_windows_alternate_data_stream(raw_str):
        raise SafetyError(f"Path {raw_str!r} contains disallowed alternate data stream syntax.")

    root = policy.workspace_root.resolve()
    candidate_input = Path(raw_str.strip())

    if candidate_input.is_absolute():
        joined = candidate_input
    else:
        joined = root / candidate_input

    if check_sensitive and is_sensitive_path(raw_str):
        raise SafetyError(f"Access to sensitive path {raw_str!r} is prohibited.")

    # Check lexical normalization first (catches '..' traversal even before symlink resolution).
    lexical = Path(os.path.abspath(str(joined)))
    if not _is_within_root(lexical, root):
        raise SafetyError(f"Path {raw_str!r} escapes the workspace root.")

    # Check for symlink components if symlinks inside workspace are disabled.
    if not policy.allow_symlinks_inside_workspace:
        current = root
        try:
            rel_parts = lexical.relative_to(root).parts
        except ValueError as exc:
            raise SafetyError(f"Path {raw_str!r} escapes the workspace root.") from exc
        for part in rel_parts:
            current = current / part
            if current.is_symlink():
                raise SafetyError(f"Symlink path {raw_str!r} is disallowed by policy.")

    try:
        resolved = joined.resolve()
    except OSError as exc:
        raise SafetyError(f"Unable to resolve path {raw_str!r}: {exc}") from exc

    if not _is_within_root(resolved, root):
        raise SafetyError(f"Resolved path for {raw_str!r} escapes the workspace root.")

    if not allow_root and os.path.normcase(str(resolved)) == os.path.normcase(str(root)):
        raise SafetyError("Operation cannot target the workspace root directory itself.")

    if check_sensitive and is_sensitive_path(resolved, root):
        raise SafetyError(f"Resolved path for {raw_str!r} targets a sensitive file or directory.")

    return resolved


def normalize_executable_name(raw_executable: str) -> str:
    """Extract normalized lowercase command name without directory or Windows exe suffix."""
    win_name = PureWindowsPath(raw_executable.replace("/", "\\")).name.strip().lower()
    for suffix in _WINDOWS_EXECUTABLE_SUFFIXES:
        if win_name.endswith(suffix):
            win_name = win_name[: -len(suffix)]
            break
    return win_name


def validate_command(
    command: Sequence[str],
    policy: ExecutionPolicy,
) -> tuple[str, ...]:
    """Validate an argument-list command against policy allowlist/denylist.

    Requires an explicit sequence of strings (never a raw shell string) so callers
    must invoke subprocesses with shell=False.
    """
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence):
        raise SafetyError(
            "Command must be a sequence of string arguments (raw shell strings are prohibited)."
        )
    if len(command) == 0:
        raise SafetyError("Command cannot be empty.")

    normalized_args: list[str] = []
    for index, arg in enumerate(command):
        if not isinstance(arg, str) or not arg:
            raise SafetyError(f"Command argument #{index} must be a non-empty string.")
        if "\x00" in arg:
            raise SafetyError(f"Command argument #{index} contains a null byte.")
        if _SHELL_METACHAR_RE.search(arg):
            raise SafetyError(
                f"Command argument #{index} contains disallowed shell control characters."
            )
        normalized_args.append(arg)

    exe_name = normalize_executable_name(normalized_args[0])
    if not exe_name:
        raise SafetyError("Command executable name cannot be empty.")

    # Denylist always takes precedence over allowlist.
    if exe_name in policy.denied_commands:
        raise SafetyError(f"Command {exe_name!r} is prohibited by execution policy.")

    if exe_name not in policy.allowed_commands:
        raise SafetyError(f"Command {exe_name!r} is not in the allowed command list.")

    # Restrict git to explicitly allowed read-only subcommands.
    if exe_name == "git":
        subcommand = normalized_args[1].lower() if len(normalized_args) >= 2 else ""
        if subcommand not in policy.allowed_git_subcommands:
            raise SafetyError(
                f"Git subcommand {subcommand!r} is not allowed. "
                f"Allowed subcommands: {', '.join(policy.allowed_git_subcommands) or 'none'}."
            )

    # Block python -m <denied_command> (e.g. python -m pip install ...).
    if exe_name in {"python", "python3"} and len(normalized_args) >= 3:
        if normalized_args[1] == "-m":
            module_name = normalized_args[2].split(".", 1)[0].lower()
            if module_name in policy.denied_commands:
                raise SafetyError(
                    f"Python module execution '-m {module_name}' is prohibited by execution policy."
                )

    # Block arguments explicitly targeting sensitive paths.
    for arg in normalized_args[1:]:
        if is_sensitive_path(arg):
            raise SafetyError(f"Command argument {arg!r} references a prohibited sensitive path.")

    return tuple(normalized_args)


def classify_action_risk(action: ExecutionAction, policy: ExecutionPolicy) -> RiskLevel:
    """Classify the risk level of a validated ExecutionAction."""
    if not isinstance(action, ExecutionAction):
        raise SafetyError(f"Expected ExecutionAction, got {type(action).__name__}.")

    tool = action.tool
    if tool in _SAFE_READ_TOOLS:
        return RiskLevel.SAFE

    if tool == KnownTool.DELETE_FILE.value:
        return RiskLevel.HIGH

    if tool == KnownTool.MODIFY_FILE.value:
        return RiskLevel.HIGH

    if tool == KnownTool.WRITE_FILE.value:
        raw_path = action.args.get("path")
        if isinstance(raw_path, str) and raw_path.strip():
            resolved = resolve_workspace_path(raw_path, policy)
            if resolved.exists():
                # Overwriting an existing file is HIGH risk.
                return RiskLevel.HIGH
        return RiskLevel.MODERATE

    if tool == KnownTool.RUN_PYTHON.value:
        code = action.args.get("code")
        if isinstance(code, str) and code.strip():
            return RiskLevel.HIGH
        return RiskLevel.MODERATE

    if tool == KnownTool.RUN_COMMAND.value:
        command = action.args.get("command")
        validated = validate_command(command, policy)
        exe_name = normalize_executable_name(validated[0])
        if exe_name == "git":
            return RiskLevel.SAFE
        if exe_name == "pytest":
            return RiskLevel.MODERATE
        if exe_name in {"python", "python3"}:
            if len(validated) >= 2 and validated[1] == "-c":
                return RiskLevel.HIGH
            return RiskLevel.MODERATE
        return RiskLevel.HIGH

    raise SafetyError(f"Unknown or unsupported execution tool {tool!r}.")


def build_sanitized_env(
    base_env: Mapping[str, str] | None = None,
    *,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal subprocess environment stripped of API keys and secrets."""
    source: Mapping[str, str] = os.environ if base_env is None else base_env
    sanitized: dict[str, str] = {}

    for key, value in source.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if key.upper() in _ALLOWED_ENV_VARS:
            sanitized[key] = value

    sanitized.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sanitized.setdefault("PYTHONNOUSERSITE", "1")
    sanitized.setdefault("PYTHONIOENCODING", "utf-8")

    if extra_env is not None:
        for key, value in extra_env.items():
            if not isinstance(key, str) or not key.strip() or not isinstance(value, str):
                continue
            upper = key.upper()
            if any(
                token in upper
                for token in ("API_KEY", "SECRET", "TOKEN", "PASSWORD", "PRIVATE_KEY", "CREDENTIAL")
            ):
                raise SafetyError(f"Refusing to inject secret-like environment variable {key!r}.")
            sanitized[key] = value

    return sanitized


def resolve_action_targets(action: ExecutionAction, policy: ExecutionPolicy) -> tuple[str, ...]:
    """Return validated target paths or executable preview for approval prompts."""
    if not isinstance(action, ExecutionAction):
        raise SafetyError(f"Expected ExecutionAction, got {type(action).__name__}.")

    targets: list[str] = []
    raw_path = action.args.get("path")
    if isinstance(raw_path, str) and raw_path.strip():
        allow_root = action.tool == KnownTool.LIST_DIR.value
        resolved = resolve_workspace_path(raw_path, policy, allow_root=allow_root)
        targets.append(str(resolved))
    elif action.tool == KnownTool.LIST_DIR.value:
        targets.append(str(policy.workspace_root))

    if action.tool == KnownTool.RUN_COMMAND.value:
        validated = validate_command(action.args.get("command"), policy)
        targets.append(" ".join(validated))

    return tuple(targets)
