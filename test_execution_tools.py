"""Offline unit tests for execution.tools (filesystem, command, Python)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from execution import (
    ExecutionPolicy,
    tool_delete_file,
    tool_file_exists,
    tool_list_dir,
    tool_modify_file,
    tool_read_file,
    tool_run_command,
    tool_run_python,
    tool_write_file,
)


class _RecordingSubprocess:
    def __init__(
        self,
        *,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        exc: Exception | None = None,
    ) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.exc = exc
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((list(cmd), dict(kwargs)))
        if self.exc is not None:
            raise self.exc
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )


class TestFilesystemTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.outside_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.outside_tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.outside = Path(self.outside_tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root, max_file_bytes=200, max_output_bytes=120)

    def test_write_read_exists_list_modify_delete(self) -> None:
        write_res = tool_write_file({"path": "sub/note.txt", "content": "hello world\n"}, self.policy)
        self.assertTrue(write_res.ok)
        self.assertTrue(write_res.data["created"])

        exists_res = tool_file_exists({"path": "sub/note.txt"}, self.policy)
        self.assertTrue(exists_res.ok)
        self.assertTrue(exists_res.data["exists"])

        list_res = tool_list_dir({"path": "sub"}, self.policy)
        self.assertTrue(list_res.ok)
        self.assertEqual(list_res.data["count"], 1)
        self.assertIn("note.txt", list_res.stdout)

        read_res = tool_read_file({"path": "sub/note.txt"}, self.policy)
        self.assertTrue(read_res.ok)
        self.assertEqual(read_res.stdout, "hello world\n")

        mod_res = tool_modify_file(
            {"path": "sub/note.txt", "target": "world", "replacement": "autopilot"},
            self.policy,
        )
        self.assertTrue(mod_res.ok)
        self.assertEqual(mod_res.data["replacements"], 1)
        self.assertEqual((self.root / "sub/note.txt").read_text(encoding="utf-8"), "hello autopilot\n")

        del_res = tool_delete_file({"path": "sub/note.txt"}, self.policy)
        self.assertTrue(del_res.ok)
        self.assertFalse((self.root / "sub/note.txt").exists())

    def test_refuses_silent_overwrite_and_allows_explicit_overwrite(self) -> None:
        first = tool_write_file({"path": "a.txt", "content": "original"}, self.policy)
        self.assertTrue(first.ok)

        blocked = tool_write_file({"path": "a.txt", "content": "new"}, self.policy)
        self.assertFalse(blocked.ok)
        self.assertIn("overwrite", blocked.error.lower())
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "original")

        allowed = tool_write_file({"path": "a.txt", "content": "new", "overwrite": True}, self.policy)
        self.assertTrue(allowed.ok)
        self.assertTrue(allowed.data["overwritten"])
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), "new")

    def test_enforces_file_size_limit(self) -> None:
        big = "x" * 250
        res = tool_write_file({"path": "big.txt", "content": big}, self.policy)
        self.assertFalse(res.ok)
        self.assertIn("limit", res.error.lower())

        (self.root / "existing_big.txt").write_text(big, encoding="utf-8")
        read_res = tool_read_file({"path": "existing_big.txt"}, self.policy)
        self.assertFalse(read_res.ok)
        self.assertIn("limit", read_res.error.lower())

    def test_blocks_traversal_sensitive_and_symlink_escape(self) -> None:
        self.assertFalse(tool_read_file({"path": "../outside.txt"}, self.policy).ok)
        self.assertFalse(tool_write_file({"path": ".env", "content": "K=V"}, self.policy).ok)
        self.assertFalse(tool_read_file({"path": ".git/config"}, self.policy).ok)
        self.assertFalse(tool_delete_file({"path": str(self.outside / "x.txt")}, self.policy).ok)

        escape_target = self.outside / "secret.txt"
        escape_target.write_text("secret", encoding="utf-8")
        with patch.object(Path, "resolve", return_value=escape_target):
            self.assertFalse(tool_read_file({"path": "link.txt"}, self.policy).ok)

    def test_missing_file_and_modify_missing_target(self) -> None:
        self.assertFalse(tool_read_file({"path": "nope.txt"}, self.policy).ok)
        self.assertFalse(tool_delete_file({"path": "nope.txt"}, self.policy).ok)
        tool_write_file({"path": "m.txt", "content": "abc"}, self.policy)
        res = tool_modify_file({"path": "m.txt", "target": "zzz", "replacement": "qqq"}, self.policy)
        self.assertFalse(res.ok)
        self.assertIn("not found", res.error.lower())

    def test_read_redacts_secrets_and_truncates(self) -> None:
        secret_text = "token=Bearer abcdefghijklmnop " + ("A" * 130)
        (self.root / "log.txt").write_text(secret_text, encoding="utf-8")
        res = tool_read_file({"path": "log.txt"}, self.policy)
        self.assertTrue(res.ok)
        self.assertTrue(res.truncated)
        self.assertNotIn("abcdefghijklmnop", res.stdout)


class TestSubprocessAndPythonTools(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root, max_output_bytes=80)

    def test_run_command_success_uses_shell_false_and_sanitized_env(self) -> None:
        fake = _RecordingSubprocess(returncode=0, stdout="ok output")
        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_secret_1234567890"}):
            res = tool_run_command({"command": ["git", "status"]}, self.policy, subprocess_run=fake)
        self.assertTrue(res.ok)
        self.assertEqual(res.exit_code, 0)
        self.assertEqual(res.stdout, "ok output")
        cmd, kwargs = fake.calls[0]
        self.assertEqual(cmd, ["git", "status"])
        self.assertFalse(kwargs["shell"])
        self.assertEqual(kwargs["cwd"], str(self.root))
        self.assertNotIn("GROQ_API_KEY", kwargs["env"])

    def test_run_command_failure_timeout_and_redaction(self) -> None:
        fail_runner = _RecordingSubprocess(
            returncode=2,
            stderr="failed with Bearer secret_token_123456",
        )
        res = tool_run_command({"command": ["pytest", "-q"]}, self.policy, subprocess_run=fail_runner)
        self.assertFalse(res.ok)
        self.assertEqual(res.exit_code, 2)
        self.assertNotIn("secret_token_123456", res.stderr)

        timeout_runner = _RecordingSubprocess(
            exc=subprocess.TimeoutExpired(cmd=["pytest"], timeout=5, output="partial")
        )
        res_to = tool_run_command({"command": ["pytest"], "timeout": 5}, self.policy, subprocess_run=timeout_runner)
        self.assertFalse(res_to.ok)
        self.assertTrue(res_to.timed_out)
        self.assertIn("timed out", res_to.error.lower())

    def test_run_command_truncates_large_output(self) -> None:
        fake = _RecordingSubprocess(returncode=0, stdout="x" * 300)
        res = tool_run_command({"command": ["git", "status"]}, self.policy, subprocess_run=fake)
        self.assertTrue(res.ok)
        self.assertTrue(res.truncated)
        self.assertIn("[truncated]", res.stdout)

    def test_run_command_rejects_prohibited_command(self) -> None:
        fake = _RecordingSubprocess()
        res = tool_run_command({"command": ["rm", "-rf", "sub"]}, self.policy, subprocess_run=fake)
        self.assertFalse(res.ok)
        self.assertEqual(len(fake.calls), 0)

    def test_run_python_script_and_inline_cleanup(self) -> None:
        script = self.root / "hello.py"
        script.write_text("print('hi')\n", encoding="utf-8")
        fake = _RecordingSubprocess(returncode=0, stdout="hi\n")
        res = tool_run_python({"path": "hello.py", "args": ["--flag"]}, self.policy, subprocess_run=fake)
        self.assertTrue(res.ok)
        cmd, kwargs = fake.calls[0]
        self.assertEqual(cmd[0], sys.executable)
        self.assertEqual(cmd[1], str(script.resolve()))
        self.assertEqual(cmd[2], "--flag")
        self.assertFalse(kwargs["shell"])

        inline_res = tool_run_python({"code": "print(1 + 1)"}, self.policy, subprocess_run=fake)
        self.assertTrue(inline_res.ok)
        self.assertFalse((self.root / ".autopilot_tmp").exists())

        invalid_both = tool_run_python(
            {"path": "hello.py", "code": "print(1)"},
            self.policy,
            subprocess_run=fake,
        )
        self.assertFalse(invalid_both.ok)


if __name__ == "__main__":
    unittest.main()
