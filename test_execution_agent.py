"""Offline unit tests for ExecutionAgent (Milestone 4.4)."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from execution import (
    ApprovalDecision,
    ApprovalRequest,
    ExecutionPolicy,
    ExecutionRunner,
)
from llm.base import BaseLLMProvider, LLMError, LLMResponse
from orchestration.agents.base import Agent, ExecutionContext
from orchestration.agents.execution_adapter import ExecutionAgent
from orchestration.types import TaskStatus


class _FakeProvider(BaseLLMProvider):
    def __init__(
        self,
        name: str,
        model: str,
        responses: list[LLMResponse | Exception],
    ) -> None:
        super().__init__(model=model)
        self.name = name
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _StaticApproval:
    def __init__(self, approved: bool, reason: str = "") -> None:
        self.approved = approved
        self.reason = reason
        self.requests: list[ApprovalRequest] = []

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason=self.reason)


class _FakeSubprocess:
    def __init__(self, returncode: int = 0, stdout: str = "391\n", stderr: str = "") -> None:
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


def _json_resp(payload: dict, *, provider: str = "groq", model: str = "test-model") -> LLMResponse:
    return LLMResponse(text=json.dumps(payload), provider=provider, model=model)


def _sample_task(**overrides) -> dict:
    task = {
        "task_id": 1,
        "title": "Create hello script",
        "description": "Create hello.py in the workspace that prints 391.",
        "priority": "high",
        "dependencies": [],
        "expected_outcome": "hello.py exists and outputs 391.",
        "suggested_agent": "execution_agent",
    }
    task.update(overrides)
    return task


class TestExecutionAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.policy = ExecutionPolicy(workspace_root=self.root, max_steps=6, max_retries_per_step=2)

    def _make_agent(self, *, approved: bool = True, fake_sub=None) -> tuple[ExecutionAgent, _StaticApproval]:
        approver = _StaticApproval(approved=approved, reason="ok" if approved else "denied")

        def runner_factory(policy: ExecutionPolicy, *, approval_handler=None):
            return ExecutionRunner(
                policy,
                approval_handler=approval_handler,
                subprocess_run=fake_sub or _FakeSubprocess(),
            )

        agent = ExecutionAgent(
            execution_policy=self.policy,
            approval_handler=approver,
            runner_factory=runner_factory,
        )
        return agent, approver

    def test_implements_agent_protocol(self) -> None:
        agent, _ = self._make_agent()
        self.assertIsInstance(agent, Agent)
        self.assertEqual(agent.name, "execution_agent")

    def test_successful_file_creation_and_verification(self) -> None:
        agent, approver = self._make_agent(approved=True)
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "hello.py", "content": "print(391)\n"},
                            "rationale": "Create script",
                        },
                        "verification": [],
                        "summary": "Created hello.py",
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [
                            {"type": "file_exists", "path": "hello.py", "exists": True},
                            {"type": "file_contains", "path": "hello.py", "text": "print(391)"},
                        ],
                        "summary": "hello.py created and ready",
                    }
                ),
            ],
        )

        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(len(approver.requests), 1)
        self.assertTrue((self.root / "hello.py").exists())
        # Ensure think override is not forced on Ollama.
        for call in provider.calls:
            self.assertNotIn("think", call["kwargs"])
            self.assertTrue(call["kwargs"]["json_mode"])

    def test_multistep_write_and_run_python(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="391\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        provider = _FakeProvider(
            "groq",
            "openai/gpt-oss-20b",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "calc.py", "content": "print(17 * 23)\n"},
                        },
                        "summary": "Wrote calc.py",
                    }
                ),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "run_python",
                            "args": {"path": "calc.py"},
                        },
                        "summary": "Ran calc.py",
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [
                            {"type": "file_exists", "path": "calc.py"},
                            {"type": "exit_code_zero", "tool": "run_python"},
                            {"type": "stdout_contains", "tool": "run_python", "text": "391"},
                        ],
                        "summary": "Verified calc.py output",
                    }
                ),
            ],
        )

        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.metadata["tool_calls_count"], 2)
        self.assertEqual(len(fake_sub.calls), 1)

    def test_markdown_fenced_json_is_parsed(self) -> None:
        agent, _ = self._make_agent(approved=True)
        fenced = '```json\n{"status": "continue", "action": {"tool": "write_file", "args": {"path": "a.txt", "content": "ok"}}, "summary": "ok"}\n```'
        provider = _FakeProvider(
            "gemini",
            "gemini-2.5-flash-lite",
            [
                LLMResponse(text=fenced, provider="gemini", model="gemini-2.5-flash-lite"),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "a.txt"}],
                        "summary": "Done",
                    }
                ),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)

    def test_invalid_json_unknown_tool_and_malformed_args_recover(self) -> None:
        agent, _ = self._make_agent(approved=True)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                LLMResponse(text="not valid json", provider="groq", model="m"),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "magic_shell", "args": {}},
                    }
                ),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "ok.txt", "content": "yes"}},
                        "summary": "Recovered",
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "ok.txt"}],
                        "summary": "Completed after recovery",
                    }
                ),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue((self.root / "ok.txt").exists())

    def test_raw_shell_string_in_run_command_rejected(self) -> None:
        agent, _ = self._make_agent(approved=True)
        strict_policy = ExecutionPolicy(workspace_root=self.root, max_steps=3, max_retries_per_step=0)
        agent.execution_policy = strict_policy
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_command", "args": {"command": "echo hi"}},
                    }
                )
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["terminal_reason"], "invalid_llm_response")

    def test_tool_failure_bounded_recovery(self) -> None:
        agent, _ = self._make_agent(approved=True)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                # Fails because file does not exist yet
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "read_file", "args": {"path": "missing.txt"}},
                    }
                ),
                # Recovers by creating the file
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "missing.txt", "content": "fixed"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_contains", "path": "missing.txt", "text": "fixed"}],
                        "summary": "Recovered and verified",
                    }
                ),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.metadata["tool_failure_count"], 1)
        self.assertEqual(result.metadata["tool_success_count"], 1)

    def test_approval_denial_stops_without_retry(self) -> None:
        agent, approver = self._make_agent(approved=False)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "blocked.txt", "content": "x"}},
                    }
                )
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["terminal_reason"], "approval_denied")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(approver.requests), 1)
        self.assertFalse((self.root / "blocked.txt").exists())

    def test_safety_violation_stops_without_retry(self) -> None:
        agent, approver = self._make_agent(approved=True)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "read_file", "args": {"path": ".env"}},
                    }
                )
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["terminal_reason"], "safety_violation")
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(approver.requests), 0)

    def test_llm_done_without_actions_or_verification_fails(self) -> None:
        agent, _ = self._make_agent(approved=True)
        provider = _FakeProvider(
            "groq",
            "m",
            [_json_resp({"status": "done", "action": None, "verification": [], "summary": "All done!"})],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertFalse(result.metadata["verified"])

    def test_partial_status_when_some_checks_pass_and_some_fail(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.max_verification_recoveries = 0
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "part.txt", "content": "hello"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [
                            {"type": "file_exists", "path": "part.txt"},
                            {"type": "file_contains", "path": "part.txt", "text": "MISSING"},
                        ],
                        "summary": "Partial completion",
                    }
                ),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertFalse(result.metadata["verified"])

    def test_step_budget_exhaustion(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.execution_policy = ExecutionPolicy(workspace_root=self.root, max_steps=2, max_retries_per_step=0)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp({"status": "continue", "action": {"tool": "list_dir", "args": {}}}),
                _json_resp({"status": "continue", "action": {"tool": "list_dir", "args": {}}}),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["terminal_reason"], "step_budget_exhausted")

    def test_empty_response_and_llm_error(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.execution_policy = ExecutionPolicy(workspace_root=self.root, max_steps=2, max_retries_per_step=0)

        empty_provider = _FakeProvider("groq", "m", [LLMResponse(text="   ", provider="groq", model="m")])
        empty_res = agent.execute(_sample_task(), ExecutionContext(provider=empty_provider))
        self.assertIs(empty_res.status, TaskStatus.FAILED)

        err_provider = _FakeProvider("groq", "m", [LLMError("quota hit with gsk_secret123456789")])
        err_res = agent.execute(_sample_task(), ExecutionContext(provider=err_provider))
        self.assertIs(err_res.status, TaskStatus.FAILED)
        self.assertNotIn("gsk_secret123456789", err_res.error)

    def test_required_verification_checks_preserved_and_deduplicated(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.max_verification_recoveries = 0
        task = _sample_task(
            verification_checks=[
                {"type": "file_exists", "path": "calc.py"},
                {"type": "python_syntax", "path": "calc.py"},
                {"type": "file_exists", "path": "calc.py"},  # duplicate
            ]
        )
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "calc.py", "content": "def f(:\n"}},
                        "verification": [{"type": "file_exists", "path": "calc.py"}],
                    }
                ),
                # LLM tries to overwrite verification with a weaker check
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "calc.py"}],
                        "summary": "Done",
                    }
                ),
            ],
        )
        result = agent.execute(task, ExecutionContext(provider=provider))
        # Required python_syntax check MUST still run and fail!
        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertFalse(result.metadata["verified"])
        self.assertEqual(result.metadata["required_verification_count"], 2)
        check_types = [c["type"] for c in result.output["verification"]["checks"]]
        self.assertEqual(check_types.count("file_exists"), 1)
        self.assertEqual(check_types.count("python_syntax"), 1)

    def test_malformed_required_verification_checks_fail_clearly(self) -> None:
        agent, _ = self._make_agent(approved=True)
        provider = _FakeProvider("groq", "m", [])
        bad_task = _sample_task(verification_checks=[{"type": "nonexistent_check"}])
        result = agent.execute(bad_task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertIn("unsupported verification check type", result.error.lower())
        self.assertEqual(len(provider.calls), 0)

    def test_dependency_artifact_context_redacts_and_excludes_sensitive_paths(self) -> None:
        from orchestration.agents.base import AgentResult
        from orchestration.agents.execution_adapter import _build_dependency_context

        dep_result = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Created calculator script.",
            output={
                "actions": [
                    {"tool": "write_file", "ok": True, "args": {"path": "calc.py"}},
                    {"tool": "read_file", "ok": True, "args": {"path": ".env"}},
                    {
                        "tool": "run_python",
                        "ok": True,
                        "exit_code": 0,
                        "stdout": "result=391 Bearer secret_token_123456 " + ("x" * 200),
                    },
                ],
                "verification": {"verified": True},
            },
        )
        task = _sample_task(dependencies=[1])
        ctx_text = _build_dependency_context(task, {1: dep_result})
        self.assertIn("calc.py", ctx_text)
        self.assertNotIn(".env", ctx_text)
        self.assertIn("last_exit_code=0", ctx_text)
        self.assertIn("verified=True", ctx_text)
        self.assertNotIn("secret_token_123456", ctx_text)

    def test_dependency_context_handles_malformed_output_safely(self) -> None:
        from orchestration.agents.base import AgentResult
        from orchestration.agents.execution_adapter import _build_dependency_context

        bad_dep = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Summary kept.",
            output={"actions": "not-a-list", "verification": "bad"},
        )
        ctx_text = _build_dependency_context(_sample_task(dependencies=[1]), {1: bad_dep})
        self.assertIn("Summary kept.", ctx_text)

    def test_structured_safety_flag_false_does_not_misclassify_ordinary_error(self) -> None:
        from execution.types import ToolResult
        from orchestration.agents.execution_adapter import _is_safety_violation

        ordinary = ToolResult(
            tool="read_file",
            ok=False,
            error="Note mentioning sensitive path word inside ordinary error",
            data={"safety_violation": False},
        )
        flagged = ToolResult(
            tool="read_file",
            ok=False,
            error="Blocked",
            data={"safety_violation": True},
        )
        self.assertFalse(_is_safety_violation(ordinary))
        self.assertTrue(_is_safety_violation(flagged))

    def test_calculator_verification_feedback_recovery_succeeds(self) -> None:
        """Reproduce Milestone 4.6 calculator failure and verify bounded self-correction."""
        outputs = ["", "391\n"]

        class _SeqSubprocess:
            def __init__(self) -> None:
                self.calls: list[list[str]] = []

            def __call__(self, cmd, **_kwargs):
                self.calls.append(list(cmd))
                out = outputs.pop(0) if outputs else "391\n"
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=out, stderr="")

        fake_sub = _SeqSubprocess()
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        agent.execution_policy = ExecutionPolicy(
            workspace_root=self.root,
            max_steps=8,
            max_retries_per_step=2,
        )
        task = _sample_task(
            title="Create and run calculator.py",
            description="Create calculator.py that prints 17 * 23 (391) and verify output.",
            verification_checks=[
                {"type": "file_exists", "path": "calculator.py"},
                {"type": "python_syntax", "path": "calculator.py"},
                {"type": "exit_code_zero", "tool": "run_python"},
                {"type": "stdout_contains", "tool": "run_python", "text": "391"},
            ],
        )
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                # Step 1: writes library module without print
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "calculator.py", "content": "def mul(a, b):\n    return a * b\n"},
                        },
                        "summary": "Created calculator module",
                    }
                ),
                # Step 2: runs calculator.py -> exit_code=0, stdout=""
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_python", "args": {"path": "calculator.py"}},
                        "summary": "Ran calculator.py",
                    }
                ),
                # Step 3: prematurely says done -> verifier fails stdout_contains "391"!
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [],
                        "summary": "Finished calculator.py",
                    }
                ),
                # Step 4: receives VERIFICATION_FAILED feedback, modifies calculator.py
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "modify_file",
                            "args": {
                                "path": "calculator.py",
                                "target": "return a * b\n",
                                "replacement": "return a * b\n\nprint(mul(17, 23))\n",
                            },
                        },
                        "summary": "Added print(mul(17, 23))",
                    }
                ),
                # Step 5: re-runs calculator.py -> stdout="391\n"
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_python", "args": {"path": "calculator.py"}},
                        "summary": "Re-ran calculator.py",
                    }
                ),
                # Step 6: says done -> verifier passes all 4 checks!
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [],
                        "summary": "Verified calculator outputs 391",
                    }
                ),
            ],
        )

        result = agent.execute(task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(result.metadata["verification_recovery_count"], 1)
        self.assertEqual(result.metadata["llm_calls_count"], 6)
        self.assertEqual(result.metadata["tool_calls_count"], 4)
        self.assertEqual(len(fake_sub.calls), 2)
        # Confirm step 4 prompt received exact verification failure feedback
        self.assertIn("VERIFICATION_FAILED", provider.calls[3]["prompt"])
        self.assertIn("stdout_contains", provider.calls[3]["prompt"])
        self.assertIn("calculator.py (modified)", provider.calls[4]["prompt"])

    def test_verification_recovery_exhaustion_returns_honest_partial(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.max_verification_recoveries = 1
        agent.execution_policy = ExecutionPolicy(workspace_root=self.root, max_steps=6, max_retries_per_step=1)
        task = _sample_task(
            verification_checks=[
                {"type": "file_exists", "path": "x.txt"},
                {"type": "file_contains", "path": "x.txt", "text": "REQUIRED"},
            ]
        )
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp({"status": "continue", "action": {"tool": "write_file", "args": {"path": "x.txt", "content": "wrong"}}}),
                _json_resp({"status": "done", "action": None, "summary": "done 1"}),
                _json_resp({"status": "done", "action": None, "summary": "done 2"}),
            ],
        )
        result = agent.execute(task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertEqual(result.metadata["verification_recovery_count"], 1)
        self.assertFalse(result.metadata["verified"])

    def test_duplicate_identical_write_blocked_but_overwrite_allowed(self) -> None:
        agent, _ = self._make_agent(approved=True)
        agent.execution_policy = ExecutionPolicy(workspace_root=self.root, max_steps=6, max_retries_per_step=2)
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp({"status": "continue", "action": {"tool": "write_file", "args": {"path": "d.txt", "content": "v1"}}}),
                # Identical duplicate write -> blocked by ledger!
                _json_resp({"status": "continue", "action": {"tool": "write_file", "args": {"path": "d.txt", "content": "v1"}}}),
                # Intentional overwrite correction -> allowed!
                _json_resp({"status": "continue", "action": {"tool": "write_file", "args": {"path": "d.txt", "content": "v2", "overwrite": True}}}),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_contains", "path": "d.txt", "text": "v2"}],
                        "summary": "Updated d.txt",
                    }
                ),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.metadata["duplicate_actions_blocked"], 1)
        self.assertEqual(result.metadata["tool_calls_count"], 2)
        self.assertEqual((self.root / "d.txt").read_text(encoding="utf-8"), "v2")

    def test_prompt_history_stays_bounded_and_redacts_secrets(self) -> None:
        from execution.types import ToolResult
        from orchestration.agents.execution_adapter import MAX_TOTAL_HISTORY_CHARS, _format_history

        history = [
            {
                "step": i,
                "kind": "action",
                "action": __import__("execution").ExecutionAction("read_file", {"path": f"f{i}.txt"}),
                "result": ToolResult(
                    tool="read_file",
                    ok=True,
                    stdout=f"Bearer secret_token_{i}_123456 " + ("A" * 300),
                ),
            }
            for i in range(1, 25)
        ]
        rendered = _format_history(history)
        self.assertLessEqual(len(rendered), MAX_TOTAL_HISTORY_CHARS + 50)
        self.assertNotIn("secret_token_", rendered)

    def test_required_checks_and_passing_hint_guide_completion_convergence(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="391\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        agent.execution_policy = ExecutionPolicy(
            workspace_root=self.root,
            max_steps=6,
            max_retries_per_step=2,
        )
        task = _sample_task(
            title="Create calculator.py",
            description="Create calculator.py that prints 17 * 23 (391) and nothing else.",
            verification_checks=[
                {"type": "file_exists", "path": "calculator.py"},
                {"type": "python_syntax", "path": "calculator.py"},
                {"type": "exit_code_zero", "tool": "run_python"},
                {"type": "stdout_equals", "tool": "run_python", "text": "391"},
            ],
        )
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "calculator.py", "content": "print(17 * 23)\n"},
                        },
                        "summary": "Wrote calculator.py",
                    }
                ),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_python", "args": {"path": "calculator.py"}},
                        "summary": "Ran calculator.py",
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [],
                        "summary": "Calculator verified and outputs exactly 391",
                    }
                ),
            ],
        )

        result = agent.execute(task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.metadata["verified"])
        self.assertEqual(result.metadata["llm_calls_count"], 3)
        self.assertEqual(result.metadata["tool_calls_count"], 2)
        self.assertEqual(len(fake_sub.calls), 1)
        # Step 1 prompt explicitly exposes required checks.
        self.assertIn("Required checks (all must pass):", provider.calls[0]["prompt"])
        self.assertIn("stdout_equals", provider.calls[0]["prompt"])
        # Step 2 prompt reports partial passing status (2/4 passing).
        self.assertIn("Required check status: 2/4 passing", provider.calls[1]["prompt"])
        # Step 3 prompt reports 4/4 passing and tells the model to stop calling tools.
        self.assertIn("Required check status: 4/4 passing", provider.calls[2]["prompt"])
        self.assertIn("STOP calling tools", provider.calls[2]["prompt"])
        # Completion rules reinforce stopping and not repeating successful calls.
        self.assertIn("Do NOT repeat already-successful", provider.calls[0]["prompt"])

    def test_genuinely_failed_required_check_remains_partial_and_visible(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="390\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        agent.max_verification_recoveries = 0
        task = _sample_task(
            verification_checks=[
                {"type": "file_exists", "path": "calculator.py"},
                {"type": "stdout_equals", "tool": "run_python", "text": "391"},
            ]
        )
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "calculator.py", "content": "print(390)\n"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_python", "args": {"path": "calculator.py"}},
                    }
                ),
                # LLM attempts to claim done with only a weak file_exists check.
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "calculator.py"}],
                        "summary": "All good",
                    }
                ),
            ],
        )

        result = agent.execute(task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertFalse(result.metadata["verified"])
        checks = result.output["verification"]["checks"]
        failed = [c for c in checks if c.get("passed") is not True]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["type"], "stdout_equals")

    def test_never_exceeds_configured_step_limit_when_model_keeps_acting(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="391\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        agent.execution_policy = ExecutionPolicy(
            workspace_root=self.root,
            max_steps=3,
            max_retries_per_step=1,
        )
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                _json_resp({"status": "continue", "action": {"tool": "list_dir", "args": {}}}),
                _json_resp({"status": "continue", "action": {"tool": "list_dir", "args": {}}}),
                _json_resp({"status": "continue", "action": {"tool": "list_dir", "args": {}}}),
            ],
        )
        result = agent.execute(_sample_task(), ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["terminal_reason"], "step_budget_exhausted")
        self.assertEqual(result.metadata["steps_executed"], 3)
        self.assertEqual(result.metadata["llm_calls_count"], 3)

    def test_required_check_literals_are_withheld_from_prompt_to_prevent_gaming(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="391\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        agent.max_verification_recoveries = 0
        task = _sample_task(
            title="Print 17 * 23",
            description="Write calc.py that prints 17 * 23 and run it.",
            verification_checks=[
                {"type": "file_exists", "path": "calc.py"},
                {"type": "python_syntax", "path": "calc.py"},
                {"type": "stdout_equals", "tool": "run_python", "text": "SECRET_EXPECTED_999"},
            ],
        )
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "calc.py", "content": "print(17 * 23)\n"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "run_python", "args": {"path": "calc.py"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "calc.py"}],
                        "summary": "Done",
                    }
                ),
            ],
        )

        result = agent.execute(task, ExecutionContext(provider=provider))
        # Literal expected value must NOT leak into any prompt sent to the LLM.
        for call in provider.calls:
            self.assertNotIn("SECRET_EXPECTED_999", call["prompt"])
        # Structural check type/target IS visible, and passing checks are marked "keep passing".
        self.assertIn("stdout_equals(run_python)", provider.calls[0]["prompt"])
        self.assertIn("keep passing:", provider.calls[2]["prompt"])
        # Authoritative check still runs privately and prevents false COMPLETED.
        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertFalse(result.metadata["verified"])
        self.assertFalse(result.metadata["authoritative_checks_passed"])
        checks = result.output["verification"]["checks"]
        by_type = {c["type"]: c["source"] for c in checks}
        self.assertEqual(by_type["file_exists"], "authoritative")
        self.assertEqual(by_type["python_syntax"], "authoritative")
        self.assertEqual(by_type["stdout_equals"], "authoritative")
        self.assertEqual(by_type["file_non_empty"], "system")

    def test_verification_checks_track_authoritative_vs_model_provenance(self) -> None:
        fake_sub = _FakeSubprocess(returncode=0, stdout="391\n")
        agent, _ = self._make_agent(approved=True, fake_sub=fake_sub)
        task = _sample_task(
            verification_checks=[
                {"type": "file_exists", "path": "calc.py"},
            ]
        )
        provider = _FakeProvider(
            "groq",
            "m",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "calc.py", "content": "print(17 * 23)\n"}},
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [
                            {"type": "file_exists", "path": "calc.py"},
                            {"type": "python_syntax", "path": "calc.py"},
                        ],
                        "summary": "Verified",
                    }
                ),
            ],
        )
        result = agent.execute(task, ExecutionContext(provider=provider))
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.metadata["authoritative_checks_passed"])
        by_type = {c["type"]: c["source"] for c in result.output["verification"]["checks"]}
        self.assertEqual(by_type["file_exists"], "authoritative")
        self.assertEqual(by_type["python_syntax"], "system")

    def test_empty_python_file_fails_system_integrity_check_and_blocks_dependents(self) -> None:
        from orchestration.orchestrator import Orchestrator
        from orchestration.scheduler import Scheduler

        agent, _ = self._make_agent(approved=True)
        agent.max_verification_recoveries = 0
        provider = _FakeProvider(
            "ollama",
            "qwen3.5:4b",
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "write_file", "args": {"path": "calculator.py", "content": ""}},
                        "summary": "Created calculator.py",
                    }
                ),
                # Model tries to pass with a weak file_exists check only!
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [{"type": "file_exists", "path": "calculator.py"}],
                        "summary": "Done",
                    }
                ),
            ],
        )

        from orchestration.agents import create_default_registry
        registry = create_default_registry()
        registry.register(agent, overwrite=True)
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        plan = {
            "goal": "Create and run calculator.py",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Create calculator.py",
                    "description": "Create calculator.py that prints 391.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "calculator.py exists and prints 391.",
                    "suggested_agent": "execution_agent",
                },
                {
                    "task_id": 2,
                    "title": "Run calculator.py",
                    "description": "Run calculator.py and verify output.",
                    "priority": "medium",
                    "dependencies": [1],
                    "expected_outcome": "Outputs 391.",
                    "suggested_agent": "execution_agent",
                },
            ],
        }
        exec_res = orchestrator.run(plan, context=ExecutionContext(provider=provider))
        self.assertIs(exec_res.status, TaskStatus.FAILED)
        t1 = exec_res.task_results[1]
        self.assertIs(t1.status, TaskStatus.FAILED)
        self.assertFalse(t1.metadata["system_checks_passed"])
        self.assertNotIn(2, exec_res.task_results)
        self.assertEqual(exec_res.blocked_count, 1)


if __name__ == "__main__":
    unittest.main()
