"""Offline unit tests for ExecutionRunner choke point."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from execution import (
    ApprovalDecision,
    ApprovalRequest,
    ExecutionAction,
    ExecutionPolicy,
    ExecutionRunner,
    RiskLevel,
)


class _RecordingApproval:
    def __init__(self, approved: bool, reason: str = "") -> None:
        self.approved = approved
        self.reason = reason
        self.requests: list[ApprovalRequest] = []

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason=self.reason)


class _FakeSubprocess:
    def __init__(self, returncode: int = 0, stdout: str = "done\n", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **_kwargs):
        self.calls.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )


class TestExecutionRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root)

    def test_safe_action_runs_without_approval_handler(self) -> None:
        (self.root / "readme.txt").write_text("hello", encoding="utf-8")
        runner = ExecutionRunner(self.policy, approval_handler=None)
        res = runner.run(ExecutionAction("read_file", {"path": "readme.txt"}))
        self.assertTrue(res.ok)
        self.assertEqual(res.stdout, "hello")
        self.assertEqual(res.data["risk"], "safe")

    def test_missing_approval_handler_fails_closed_for_moderate_and_high(self) -> None:
        runner = ExecutionRunner(self.policy, approval_handler=None)
        mod_res = runner.run(ExecutionAction("write_file", {"path": "new.txt", "content": "hi"}))
        self.assertFalse(mod_res.ok)
        self.assertTrue(mod_res.data["approval_denied"])
        self.assertFalse((self.root / "new.txt").exists())

        (self.root / "victim.txt").write_text("keep", encoding="utf-8")
        high_res = runner.run(ExecutionAction("delete_file", {"path": "victim.txt"}))
        self.assertFalse(high_res.ok)
        self.assertTrue(high_res.data["approval_denied"])
        self.assertTrue((self.root / "victim.txt").exists())

    def test_approval_granted_and_denied(self) -> None:
        deny = _RecordingApproval(False, "user said no")
        runner_deny = ExecutionRunner(self.policy, approval_handler=deny)
        res_deny = runner_deny.run(ExecutionAction("write_file", {"path": "out.txt", "content": "abc"}))
        self.assertFalse(res_deny.ok)
        self.assertEqual(len(deny.requests), 1)
        self.assertIs(deny.requests[0].risk, RiskLevel.MODERATE)
        self.assertFalse((self.root / "out.txt").exists())

        allow = _RecordingApproval(True, "approved")
        runner_allow = ExecutionRunner(self.policy, approval_handler=allow)
        res_allow = runner_allow.run(ExecutionAction("write_file", {"path": "out.txt", "content": "abc"}))
        self.assertTrue(res_allow.ok)
        self.assertEqual((self.root / "out.txt").read_text(encoding="utf-8"), "abc")

    def test_runner_blocks_unsafe_actions_before_approval(self) -> None:
        approver = _RecordingApproval(True, "would approve")
        fake_sub = _FakeSubprocess()
        runner = ExecutionRunner(self.policy, approval_handler=approver, subprocess_run=fake_sub)

        res_env = runner.run(ExecutionAction("read_file", {"path": ".env"}))
        self.assertFalse(res_env.ok)

        res_cmd = runner.run(ExecutionAction("run_command", {"command": ["rm", "-rf", "sub"]}))
        self.assertFalse(res_cmd.ok)

        res_unknown = runner.run(ExecutionAction("unknown_tool", {}))
        self.assertFalse(res_unknown.ok)

        res_bad_type = runner.run("not-an-action")  # type: ignore[arg-type]
        self.assertFalse(res_bad_type.ok)

        self.assertEqual(len(approver.requests), 0)
        self.assertEqual(len(fake_sub.calls), 0)

    def test_runner_executes_approved_command(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="On branch main\n")
        runner = ExecutionRunner(self.policy, approval_handler=None, subprocess_run=fake_sub)
        res = runner.run(ExecutionAction("run_command", {"command": ["git", "status"]}))
        self.assertTrue(res.ok)
        self.assertEqual(res.stdout, "On branch main\n")
        self.assertEqual(fake_sub.calls, [["git", "status"]])

    def test_invalid_policy_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            ExecutionRunner(policy="bad")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
