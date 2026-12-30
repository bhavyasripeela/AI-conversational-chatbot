"""Offline unit tests for execution.verifier."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from execution import (
    ExecutionPolicy,
    ToolResult,
    validate_verification_check,
    verify_outcomes,
)


class TestVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root)

    def test_empty_checks_never_passes(self) -> None:
        res = verify_outcomes([], self.policy)
        self.assertFalse(res.verified)
        self.assertIn("no post-conditions", res.summary.lower())

    def test_file_exists_and_content_checks(self) -> None:
        target = self.root / "report.txt"
        target.write_text("status: OK\nresult: 42\n", encoding="utf-8")

        passed = verify_outcomes(
            [
                {"type": "file_exists", "path": "report.txt", "exists": True},
                {"type": "file_contains", "path": "report.txt", "text": "result: 42"},
                {"type": "file_not_contains", "path": "report.txt", "text": "ERROR"},
            ],
            self.policy,
        )
        self.assertTrue(passed.verified)
        self.assertIn("3/3", passed.summary)

        failed = verify_outcomes(
            [
                {"type": "file_exists", "path": "report.txt"},
                {"type": "file_contains", "path": "report.txt", "text": "missing"},
            ],
            self.policy,
        )
        self.assertFalse(failed.verified)
        self.assertIn("1/2", failed.summary)

    def test_exit_code_and_stdout_checks(self) -> None:
        ok_res = ToolResult(tool="run_python", ok=True, exit_code=0, stdout="output=391\n")
        fail_res = ToolResult(tool="run_python", ok=False, exit_code=1, stdout="")

        passed = verify_outcomes(
            [
                {"type": "exit_code_zero", "tool": "run_python"},
                {"type": "stdout_contains", "tool": "run_python", "text": "391"},
            ],
            self.policy,
            results=[ok_res],
        )
        self.assertTrue(passed.verified)

        failed = verify_outcomes(
            [{"type": "exit_code_zero", "tool": "run_python"}],
            self.policy,
            results=[fail_res],
        )
        self.assertFalse(failed.verified)

        missing = verify_outcomes(
            [{"type": "exit_code_zero", "tool": "run_command"}],
            self.policy,
            results=[ok_res],
        )
        self.assertFalse(missing.verified)

    def test_blocks_sensitive_and_traversal_checks(self) -> None:
        res = verify_outcomes(
            [
                {"type": "file_exists", "path": ".env"},
                {"type": "file_contains", "path": "../outside.txt", "text": "x"},
                {"type": "unsupported_type"},
            ],
            self.policy,
        )
        self.assertFalse(res.verified)
        self.assertEqual(len(res.checks), 3)
        self.assertTrue(all(not c["passed"] for c in res.checks))

    def test_python_syntax_valid_and_invalid(self) -> None:
        (self.root / "good.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (self.root / "bad.py").write_text("def broken(:\n    pass\n", encoding="utf-8")

        ok = verify_outcomes([{"type": "python_syntax", "path": "good.py"}], self.policy)
        self.assertTrue(ok.verified)

        bad = verify_outcomes([{"type": "python_syntax", "path": "bad.py"}], self.policy)
        self.assertFalse(bad.verified)
        self.assertIn("syntax error", bad.checks[0]["detail"].lower())

        missing = verify_outcomes([{"type": "python_syntax", "path": "missing.py"}], self.policy)
        self.assertFalse(missing.verified)

        sensitive = verify_outcomes([{"type": "python_syntax", "path": ".env"}], self.policy)
        self.assertFalse(sensitive.verified)

    def test_stdout_non_empty_and_stdout_equals(self) -> None:
        non_empty = ToolResult(tool="run_python", ok=True, exit_code=0, stdout="391\n")
        whitespace = ToolResult(tool="run_python", ok=True, exit_code=0, stdout="   \n")

        self.assertTrue(
            verify_outcomes(
                [
                    {"type": "stdout_non_empty", "tool": "run_python"},
                    {"type": "stdout_equals", "tool": "run_python", "text": "391"},
                ],
                self.policy,
                results=[non_empty],
            ).verified
        )
        self.assertFalse(
            verify_outcomes(
                [{"type": "stdout_equals", "tool": "run_python", "text": "391", "strip": False}],
                self.policy,
                results=[non_empty],
            ).verified
        )
        self.assertFalse(
            verify_outcomes(
                [{"type": "stdout_non_empty", "tool": "run_python"}],
                self.policy,
                results=[whitespace],
            ).verified
        )
        self.assertFalse(
            verify_outcomes(
                [{"type": "stdout_equals", "tool": "run_python", "text": "391", "strip": "yes"}],
                self.policy,
                results=[non_empty],
            ).verified
        )

    def test_json_valid_file_and_stdout(self) -> None:
        (self.root / "good.json").write_text('{"ok": true}', encoding="utf-8")
        (self.root / "bad.json").write_text("{not json", encoding="utf-8")
        json_res = ToolResult(tool="run_python", ok=True, exit_code=0, stdout='{"value": 42}\n')
        bad_res = ToolResult(tool="run_python", ok=True, exit_code=0, stdout="oops")

        self.assertTrue(
            verify_outcomes(
                [
                    {"type": "json_valid", "path": "good.json"},
                    {"type": "json_valid", "tool": "run_python"},
                ],
                self.policy,
                results=[json_res],
            ).verified
        )
        self.assertFalse(
            verify_outcomes([{"type": "json_valid", "path": "bad.json"}], self.policy).verified
        )
        self.assertFalse(
            verify_outcomes(
                [{"type": "json_valid", "tool": "run_python"}],
                self.policy,
                results=[bad_res],
            ).verified
        )
        self.assertFalse(
            verify_outcomes(
                [{"type": "json_valid", "path": "good.json", "tool": "run_python"}],
                self.policy,
                results=[json_res],
            ).verified
        )

    def test_file_non_empty_check(self) -> None:
        (self.root / "empty.py").write_text("   \n", encoding="utf-8")
        (self.root / "filled.py").write_text("print(391)\n", encoding="utf-8")
        self.assertFalse(
            verify_outcomes([{"type": "file_non_empty", "path": "empty.py"}], self.policy).verified
        )
        self.assertTrue(
            verify_outcomes([{"type": "file_non_empty", "path": "filled.py"}], self.policy).verified
        )
        self.assertFalse(
            verify_outcomes([{"type": "file_non_empty", "path": ".env"}], self.policy).verified
        )

    def test_validate_verification_check_schema_strictness(self) -> None:
        valid = validate_verification_check(
            {"type": " STDOUT_EQUALS ", "tool": " RUN_PYTHON ", "text": "391"}
        )
        self.assertEqual(valid, {"type": "stdout_equals", "tool": "run_python", "text": "391"})

        for bad in (
            {"type": "stdout_equals", "tool": "run_python", "expected_output": "391"},
            {"type": "file_exists"},
            {"type": "file_contains", "path": "a.py", "text": ""},
            {"type": "exit_code", "code": True},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validate_verification_check(bad)


if __name__ == "__main__":
    unittest.main()
