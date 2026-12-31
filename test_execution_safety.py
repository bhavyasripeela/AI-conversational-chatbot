"""Offline unit tests for Phase 4 Milestone 4.2: types, safety, and approval."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from execution import (
    ApprovalDecision,
    ApprovalDeniedError,
    ApprovalHandler,
    ApprovalRequest,
    CLIApprovalHandler,
    DenyAllApprovalHandler,
    ExecutionAction,
    ExecutionPolicy,
    RiskLevel,
    SafetyError,
    ToolResult,
    VerificationResult,
    build_sanitized_env,
    classify_action_risk,
    enforce_approval,
    is_sensitive_path,
    normalize_executable_name,
    redact_secrets,
    resolve_action_targets,
    resolve_workspace_path,
    validate_command,
)


class _StaticApprovalHandler:
    def __init__(self, decision: ApprovalDecision) -> None:
        self._decision = decision
        self.requests: list[ApprovalRequest] = []

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return self._decision


class TestCoreTypesValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_execution_action_normalizes_and_validates(self) -> None:
        action = ExecutionAction(tool="  READ_FILE ", args={"path": "notes.txt"}, rationale="  inspect  ")
        self.assertEqual(action.tool, "read_file")
        self.assertEqual(action.args, {"path": "notes.txt"})
        self.assertEqual(action.rationale, "inspect")

        with self.assertRaises(ValueError):
            ExecutionAction(tool="")
        with self.assertRaises(ValueError):
            ExecutionAction(tool="read_file", args="not-a-dict")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ExecutionAction(tool="read_file", args={"": "bad"})
        with self.assertRaises(ValueError):
            ExecutionAction(tool="read_file", rationale=123)  # type: ignore[arg-type]

    def test_tool_result_validation(self) -> None:
        ok = ToolResult(tool="read_file", ok=True, exit_code=0, stdout="hi", duration_s=1)
        self.assertEqual(ok.duration_s, 1.0)

        with self.assertRaises(ValueError):
            ToolResult(tool="", ok=True)
        with self.assertRaises(ValueError):
            ToolResult(tool="read_file", ok="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ToolResult(tool="read_file", ok=True, exit_code=True)
        with self.assertRaises(ValueError):
            ToolResult(tool="read_file", ok=True, duration_s=-0.5)
        with self.assertRaises(ValueError):
            ToolResult(tool="read_file", ok=True, data=["bad"])  # type: ignore[arg-type]

    def test_approval_types_and_verification_result_validation(self) -> None:
        action = ExecutionAction(tool="write_file", args={"path": "a.txt"})
        req = ApprovalRequest(
            action=action,
            risk=RiskLevel.MODERATE,
            reason="Create file",
            resolved_targets=("a.txt",),
        )
        self.assertEqual(req.resolved_targets, ("a.txt",))

        with self.assertRaises(ValueError):
            ApprovalRequest(action="bad", risk=RiskLevel.SAFE, reason="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ApprovalRequest(action=action, risk="high", reason="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ApprovalRequest(action=action, risk=RiskLevel.MODERATE, reason="")

        with self.assertRaises(ValueError):
            ApprovalDecision(approved="true")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            VerificationResult(verified=True, checks=["not-a-dict"])  # type: ignore[list-item]

    def test_execution_policy_defaults_and_validation(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root)
        self.assertFalse(policy.auto_approve_moderate)
        self.assertTrue(policy.allow_high_risk_with_approval)
        self.assertFalse(policy.requires_approval(RiskLevel.SAFE))
        self.assertTrue(policy.requires_approval(RiskLevel.MODERATE))
        self.assertTrue(policy.requires_approval(RiskLevel.HIGH))

        with self.assertRaises(ValueError):
            ExecutionPolicy(workspace_root="")
        with self.assertRaises(ValueError):
            ExecutionPolicy(workspace_root=self.root, default_timeout_seconds=0)
        with self.assertRaises(ValueError):
            ExecutionPolicy(
                workspace_root=self.root,
                default_timeout_seconds=60,
                max_timeout_seconds=30,
            )
        with self.assertRaises(ValueError):
            ExecutionPolicy(workspace_root=self.root, max_steps=0)
        with self.assertRaises(ValueError):
            ExecutionPolicy(workspace_root=self.root, max_retries_per_step=-1)


class TestPathSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.outside_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.outside_tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.outside = Path(self.outside_tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root)

    def test_valid_relative_and_nested_paths(self) -> None:
        sub = self.root / "src"
        sub.mkdir()
        target = sub / "hello.py"
        target.write_text("print('hi')\n", encoding="utf-8")

        resolved = resolve_workspace_path("src/hello.py", self.policy)
        self.assertEqual(resolved, target.resolve())

    def test_blocks_path_traversal(self) -> None:
        for bad in ("../outside.txt", "src/../../outside.txt", "..\\outside.txt"):
            with self.subTest(path=bad):
                with self.assertRaises(SafetyError):
                    resolve_workspace_path(bad, self.policy)

    def test_blocks_absolute_path_outside_workspace(self) -> None:
        outside_file = self.outside / "secret.txt"
        outside_file.write_text("nope", encoding="utf-8")
        with self.assertRaises(SafetyError):
            resolve_workspace_path(str(outside_file), self.policy)

    def test_blocks_cross_drive_or_root_target(self) -> None:
        with self.assertRaises(SafetyError):
            resolve_workspace_path(".", self.policy)
        self.assertEqual(resolve_workspace_path(".", self.policy, allow_root=True), self.root)

    def test_blocks_invalid_and_ads_paths(self) -> None:
        for bad in ("", "   ", "foo.txt\x00bar", "notes.txt:hidden_stream"):
            with self.subTest(path=bad):
                with self.assertRaises(SafetyError):
                    resolve_workspace_path(bad, self.policy)

    def test_blocks_sensitive_files_and_dirs(self) -> None:
        sensitive = [
            ".env",
            ".env.local",
            ".env.production",
            "subdir/.env",
            ".git/config",
            ".git/HEAD",
            ".ssh/id_rsa",
            "keys/server.pem",
            "keys/private.key",
            "config/credentials.json",
            "config/secrets.yaml",
            ".netrc",
            "history.json",
            "history.json.tmp",
            ".autopilot_memory/memory.db",
            ".autopilot_memory/memory.db-wal",
            ".autopilot_memory/memory.db-shm",
            ".autopilot_memory/memory.db-journal",
            ".autopilot_memory/custom.txt",
        ]
        for path in sensitive:
            with self.subTest(path=path):
                self.assertTrue(is_sensitive_path(path))
                with self.assertRaises(SafetyError):
                    resolve_workspace_path(path, self.policy)

    def test_blocks_symlink_escape_mocked(self) -> None:
        escape_link = self.root / "escape.txt"
        outside_target = self.outside / "outside.txt"
        with patch.object(Path, "resolve", return_value=outside_target):
            with self.assertRaises(SafetyError):
                resolve_workspace_path(str(escape_link), self.policy)

    def test_blocks_real_symlink_escape_when_supported(self) -> None:
        outside_target = self.outside / "outside.txt"
        outside_target.write_text("outside", encoding="utf-8")
        link = self.root / "link_to_outside.txt"
        try:
            os.symlink(outside_target, link)
        except OSError:
            self.skipTest("OS does not permit unprivileged symlink creation.")

        with self.assertRaises(SafetyError):
            resolve_workspace_path("link_to_outside.txt", self.policy)

    def test_blocks_symlinks_when_policy_disallows_them(self) -> None:
        strict_policy = ExecutionPolicy(workspace_root=self.root, allow_symlinks_inside_workspace=False)
        target = self.root / "inside_link.txt"
        with patch.object(Path, "is_symlink", return_value=True):
            with self.assertRaises(SafetyError):
                resolve_workspace_path(str(target), strict_policy)


class TestCommandAndEnvSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root)

    def test_normalize_executable_name_handles_windows_paths(self) -> None:
        self.assertEqual(normalize_executable_name(r"C:\Python312\python.exe"), "python")
        self.assertEqual(normalize_executable_name("/usr/bin/pytest"), "pytest")
        self.assertEqual(normalize_executable_name("GIT.EXE"), "git")

    def test_allows_safe_commands(self) -> None:
        self.assertEqual(
            validate_command(["python", "script.py"], self.policy),
            ("python", "script.py"),
        )
        self.assertEqual(
            validate_command(["pytest", "-q"], self.policy),
            ("pytest", "-q"),
        )
        self.assertEqual(
            validate_command(["git", "status"], self.policy),
            ("git", "status"),
        )

    def test_blocks_raw_string_and_shell_metacharacters(self) -> None:
        with self.assertRaises(SafetyError):
            validate_command("python script.py", self.policy)  # type: ignore[arg-type]
        with self.assertRaises(SafetyError):
            validate_command(["python", "script.py; rm -rf /"], self.policy)
        with self.assertRaises(SafetyError):
            validate_command([], self.policy)

    def test_blocks_prohibited_and_unlisted_commands(self) -> None:
        for cmd in (
            ["rm", "-rf", "dir"],
            ["del", "/s", "file.txt"],
            ["powershell", "-Command", "dir"],
            ["cmd", "/c", "echo hi"],
            ["curl", "https://example.com"],
            ["pip", "install", "something"],
            ["python", "-m", "pip", "install", "something"],
            ["git", "push"],
            ["python", ".env"],
            ["unknown_binary"],
        ):
            with self.subTest(command=cmd):
                with self.assertRaises(SafetyError):
                    validate_command(cmd, self.policy)

    def test_denylist_overrides_allowlist(self) -> None:
        weird_policy = ExecutionPolicy(
            workspace_root=self.root,
            allowed_commands=("python", "rm"),
            denied_commands=("rm",),
        )
        with self.assertRaises(SafetyError):
            validate_command(["rm", "a.txt"], weird_policy)

    def test_build_sanitized_env_strips_secrets(self) -> None:
        dirty_env = {
            "PATH": "C:\\Windows\\System32",
            "SYSTEMROOT": "C:\\Windows",
            "GROQ_API_KEY": "gsk_super_secret_value_1234",
            "GEMINI_API_KEY": "AIzaSyFakeKeyValue12345678",
            "AWS_SECRET_ACCESS_KEY": "fake_aws_secret",
            "MY_CUSTOM_TOKEN": "token_value",
        }
        clean = build_sanitized_env(dirty_env)
        self.assertIn("PATH", clean)
        self.assertIn("SYSTEMROOT", clean)
        self.assertEqual(clean["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertNotIn("GROQ_API_KEY", clean)
        self.assertNotIn("GEMINI_API_KEY", clean)
        self.assertNotIn("AWS_SECRET_ACCESS_KEY", clean)
        self.assertNotIn("MY_CUSTOM_TOKEN", clean)

        with self.assertRaises(SafetyError):
            build_sanitized_env(dirty_env, extra_env={"OPENAI_API_KEY": "sk-1234567890"})

    def test_redact_secrets_masks_known_patterns(self) -> None:
        raw = (
            "Authorization: Bearer abcdefghijklmnop\n"
            "GROQ_API_KEY=gsk_1234567890abcdef\n"
            "AWS=AKIAIOSFODNN7EXAMPLE\n"
            "GH=ghp_1234567890abcdefghij1234\n"
            "-----BEGIN RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----\n"
        )
        redacted = redact_secrets(raw)
        self.assertNotIn("abcdefghijklmnop", redacted)
        self.assertNotIn("gsk_1234567890abcdef", redacted)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", redacted)
        self.assertNotIn("ghp_1234567890abcdefghij1234", redacted)
        self.assertNotIn("MIIE...", redacted)
        self.assertIn("[REDACTED_PRIVATE_KEY]", redacted)


class TestRiskAndApproval(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root)

    def test_classify_action_risk(self) -> None:
        existing = self.root / "existing.txt"
        existing.write_text("hello", encoding="utf-8")

        self.assertIs(
            classify_action_risk(ExecutionAction("read_file", {"path": "existing.txt"}), self.policy),
            RiskLevel.SAFE,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("write_file", {"path": "new.txt"}), self.policy),
            RiskLevel.MODERATE,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("write_file", {"path": "existing.txt"}), self.policy),
            RiskLevel.HIGH,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("modify_file", {"path": "existing.txt"}), self.policy),
            RiskLevel.HIGH,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("delete_file", {"path": "existing.txt"}), self.policy),
            RiskLevel.HIGH,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("run_python", {"path": "script.py"}), self.policy),
            RiskLevel.MODERATE,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("run_python", {"code": "print(1)"}), self.policy),
            RiskLevel.HIGH,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("run_command", {"command": ["git", "status"]}), self.policy),
            RiskLevel.SAFE,
        )
        self.assertIs(
            classify_action_risk(ExecutionAction("run_command", {"command": ["pytest", "-q"]}), self.policy),
            RiskLevel.MODERATE,
        )

    def test_missing_approval_handler_fails_closed(self) -> None:
        read_req = ApprovalRequest(
            action=ExecutionAction("read_file", {"path": "a.txt"}),
            risk=RiskLevel.SAFE,
            reason="Read file",
        )
        decision = enforce_approval(read_req, self.policy, None)
        self.assertTrue(decision.approved)

        mod_req = ApprovalRequest(
            action=ExecutionAction("write_file", {"path": "new.txt"}),
            risk=RiskLevel.MODERATE,
            reason="Create new file",
        )
        with self.assertRaises(ApprovalDeniedError):
            enforce_approval(mod_req, self.policy, None)

        high_req = ApprovalRequest(
            action=ExecutionAction("delete_file", {"path": "a.txt"}),
            risk=RiskLevel.HIGH,
            reason="Delete file",
        )
        with self.assertRaises(ApprovalDeniedError):
            enforce_approval(high_req, self.policy, None)

    def test_deny_all_and_custom_handlers(self) -> None:
        handler = DenyAllApprovalHandler()
        self.assertIsInstance(handler, ApprovalHandler)
        req = ApprovalRequest(
            action=ExecutionAction("write_file", {"path": "new.txt"}),
            risk=RiskLevel.MODERATE,
            reason="Create file",
        )
        with self.assertRaises(ApprovalDeniedError):
            enforce_approval(req, self.policy, handler)

        allow_handler = _StaticApprovalHandler(ApprovalDecision(approved=True, reason="ok"))
        decision = enforce_approval(req, self.policy, allow_handler)
        self.assertTrue(decision.approved)
        self.assertEqual(len(allow_handler.requests), 1)

    def test_cli_approval_handler_accept_reject_and_cancel(self) -> None:
        outputs: list[str] = []
        action = ExecutionAction("write_file", {"path": "demo.txt"}, rationale="Save summary")
        req = ApprovalRequest(
            action=action,
            risk=RiskLevel.MODERATE,
            reason="Create demo.txt",
            resolved_targets=(str(self.root / "demo.txt"),),
        )

        accept_cli = CLIApprovalHandler(input_fn=lambda _p: "yes", output_fn=outputs.append)
        self.assertTrue(accept_cli.request_approval(req).approved)
        self.assertIn("write_file", outputs[0])
        self.assertIn("MODERATE", outputs[0])
        self.assertIn("demo.txt", outputs[0])

        reject_cli = CLIApprovalHandler(input_fn=lambda _p: "n", output_fn=outputs.append)
        self.assertFalse(reject_cli.request_approval(req).approved)

        def _raise_eof(_p: str) -> str:
            raise EOFError()

        cancel_cli = CLIApprovalHandler(input_fn=_raise_eof, output_fn=outputs.append)
        self.assertFalse(cancel_cli.request_approval(req).approved)

    def test_resolve_action_targets(self) -> None:
        targets = resolve_action_targets(
            ExecutionAction("list_dir", {}),
            self.policy,
        )
        self.assertEqual(targets, (str(self.root),))

        cmd_targets = resolve_action_targets(
            ExecutionAction("run_command", {"command": ["git", "status"]}),
            self.policy,
        )
        self.assertEqual(cmd_targets, ("git status",))


if __name__ == "__main__":
    unittest.main()
