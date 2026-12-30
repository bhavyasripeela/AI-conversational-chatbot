"""Offline integration tests for Milestone 4.5: Orchestration & Chatbot integration."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chatbot
from execution import (
    ApprovalDecision,
    ApprovalRequest,
    CLIApprovalHandler,
    DenyAllApprovalHandler,
    ExecutionAction,
    ExecutionPolicy,
    ExecutionRunner,
)
from llm.base import BaseLLMProvider, LLMResponse
from orchestration.agents import (
    AgentResult,
    ExecutionAgent,
    ExecutionContext,
    GeneralTaskAgent,
    ResearchAgentAdapter,
    create_default_registry,
)
from orchestration.orchestrator import Orchestrator
from orchestration.scheduler import Scheduler
from orchestration.types import TaskStatus


class _FakeProvider(BaseLLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(model="fake-model")
        self.name = "fake"
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call in offline integration test.")
        return self._responses.pop(0)


class _RecordingApproval:
    def __init__(self, approved: bool, reason: str = "") -> None:
        self.approved = approved
        self.reason = reason
        self.requests: list[ApprovalRequest] = []

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason=self.reason)


class _ContextCapturingAgent:
    def __init__(self, name: str = "capture_agent") -> None:
        self.name = name
        self.seen_contexts: list[ExecutionContext] = []

    def execute(self, task: dict, context: ExecutionContext) -> AgentResult:
        self.seen_contexts.append(context)
        return AgentResult(
            task_id=task["task_id"],
            agent_name=self.name,
            status=TaskStatus.COMPLETED,
            summary="Captured context",
        )


def _json_resp(payload: dict) -> LLMResponse:
    return LLMResponse(text=json.dumps(payload), provider="fake", model="fake-model")


class TestRegistryIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_default_registry_keeps_execution_disabled(self) -> None:
        registry = create_default_registry()
        self.assertEqual(registry.list_agents(), ["general_agent", "research_agent"])
        self.assertIsInstance(registry.get("execution_agent"), GeneralTaskAgent)
        self.assertIsInstance(registry.get("research_agent"), ResearchAgentAdapter)
        self.assertIsInstance(registry.get("analysis_agent"), GeneralTaskAgent)

    def test_execution_enabled_registry_registers_real_execution_agent(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root)
        handler = DenyAllApprovalHandler()
        registry = create_default_registry(
            enable_execution=True,
            workspace_root=self.root,
            execution_policy=policy,
            approval_handler=handler,
        )
        self.assertEqual(
            registry.list_agents(),
            ["execution_agent", "general_agent", "research_agent"],
        )
        agent = registry.get("execution_agent")
        self.assertIsInstance(agent, ExecutionAgent)
        self.assertIs(agent.execution_policy, policy)
        self.assertIs(agent.approval_handler, handler)
        # Other routes unchanged
        self.assertIsInstance(registry.get("research_agent"), ResearchAgentAdapter)
        self.assertIsInstance(registry.get("document_agent"), GeneralTaskAgent)

    def test_execution_initialization_failure_does_not_fall_back(self) -> None:
        with patch(
            "orchestration.agents.registry.ExecutionAgent",
            side_effect=RuntimeError("execution init failed"),
        ):
            with self.assertRaises(RuntimeError):
                create_default_registry(enable_execution=True, workspace_root=self.root)


class TestOrchestratorContextPropagation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_orchestrator_propagates_workspace_approval_and_policy(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root)
        approver = _RecordingApproval(True)
        capture = _ContextCapturingAgent(name="execution_agent")
        registry = create_default_registry()
        registry.register(capture, overwrite=True)

        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        plan = {
            "goal": "Test context propagation",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Run step",
                    "description": "Execute step 1.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Step done.",
                    "suggested_agent": "execution_agent",
                }
            ],
        }
        ctx = ExecutionContext(
            provider=_FakeProvider([]),
            workspace_root=self.root,
            approval_handler=approver,
            execution_policy=policy,
            metadata={"extra": "value"},
        )
        result = orchestrator.run(plan, context=ctx)
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(len(capture.seen_contexts), 1)
        seen = capture.seen_contexts[0]
        self.assertEqual(seen.workspace_root, self.root)
        self.assertIs(seen.approval_handler, approver)
        self.assertIs(seen.execution_policy, policy)
        self.assertEqual(seen.metadata["extra"], "value")

    def test_structured_safety_violation_flag_blocks_without_retry(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root, max_steps=4, max_retries_per_step=2)
        runner = ExecutionRunner(policy, approval_handler=_RecordingApproval(True))
        res = runner.run(ExecutionAction("read_file", {"path": ".env"}))
        self.assertFalse(res.ok)
        self.assertTrue(res.data.get("safety_violation"))

        provider = _FakeProvider(
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {"tool": "read_file", "args": {"path": ".env"}},
                    }
                )
            ]
        )
        registry = create_default_registry(enable_execution=True)
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        plan = {
            "goal": "Read env",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Read .env",
                    "description": "Attempt to read .env.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Blocked.",
                    "suggested_agent": "execution_agent",
                }
            ],
        }
        exec_res = orchestrator.run(
            plan,
            context=ExecutionContext(
                provider=provider,
                workspace_root=self.root,
                execution_policy=policy,
                approval_handler=_RecordingApproval(True),
            ),
        )
        self.assertIs(exec_res.status, TaskStatus.FAILED)
        self.assertEqual(exec_res.task_results[1].metadata["terminal_reason"], "safety_violation")
        self.assertEqual(len(provider.calls), 1)

    def test_approval_denial_and_independent_task_isolation(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root)
        provider = _FakeProvider(
            [
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "denied.txt", "content": "nope"},
                        },
                    }
                ),
                LLMResponse(text="Independent summary done.", provider="fake", model="fake-model"),
            ]
        )
        registry = create_default_registry(enable_execution=True)
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        plan = {
            "goal": "Two independent tasks",
            "complexity": "moderate",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Write denied file",
                    "description": "Create denied.txt.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "denied.txt created.",
                    "suggested_agent": "execution_agent",
                },
                {
                    "task_id": 2,
                    "title": "Independent note",
                    "description": "Write an independent note.",
                    "priority": "medium",
                    "dependencies": [],
                    "expected_outcome": "Summary produced.",
                    "suggested_agent": "analysis_agent",
                },
            ],
        }
        result = orchestrator.run(
            plan,
            context=ExecutionContext(
                provider=provider,
                workspace_root=self.root,
                execution_policy=policy,
                approval_handler=DenyAllApprovalHandler(),
            ),
        )
        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertIs(result.task_results[1].status, TaskStatus.FAILED)
        self.assertEqual(result.task_results[1].metadata["terminal_reason"], "approval_denied")
        self.assertIs(result.task_results[2].status, TaskStatus.COMPLETED)
        self.assertFalse((self.root / "denied.txt").exists())


class TestChatbotExecuteIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_chatbot_run_execution_dispatches_real_execution_agent_with_cli_approval(self) -> None:
        plan = {
            "goal": "Create demo file",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Create demo.txt",
                    "description": "Create demo.txt containing hello.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "demo.txt exists with hello.",
                    "suggested_agent": "execution_agent",
                }
            ],
        }
        provider = _FakeProvider(
            [
                _json_resp(plan),
                _json_resp(
                    {
                        "status": "continue",
                        "action": {
                            "tool": "write_file",
                            "args": {"path": "demo.txt", "content": "hello"},
                            "rationale": "Create demo file",
                        },
                        "summary": "Created demo.txt",
                    }
                ),
                _json_resp(
                    {
                        "status": "done",
                        "action": None,
                        "verification": [
                            {"type": "file_exists", "path": "demo.txt"},
                            {"type": "file_contains", "path": "demo.txt", "text": "hello"},
                        ],
                        "summary": "Verified demo.txt",
                    }
                ),
            ]
        )
        prompts: list[str] = []
        cli_handler = CLIApprovalHandler(
            input_fn=lambda _p: "yes",
            output_fn=prompts.append,
        )
        buf = io.StringIO()
        with (
            patch("builtins.input", return_value="yes"),
            redirect_stdout(buf),
        ):
            pending, result = chatbot.run_execution(
                provider,
                "Create demo file",
                workspace_root=self.root,
                approval_handler=cli_handler,
            )

        self.assertIsNone(pending)
        self.assertIsNotNone(result)
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.task_results[1].agent_name, "execution_agent")
        self.assertTrue((self.root / "demo.txt").exists())
        self.assertTrue(any("write_file" in p and "MODERATE" in p for p in prompts))
        self.assertIn("COMPLETED [execution_agent]", buf.getvalue())

    def test_chatbot_execute_declined_never_creates_file_or_prompts_tool(self) -> None:
        plan = {
            "goal": "Create demo file",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Create demo.txt",
                    "description": "Create demo.txt containing hello.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "demo.txt exists.",
                    "suggested_agent": "execution_agent",
                }
            ],
        }
        provider = _FakeProvider([_json_resp(plan)])
        approver = _RecordingApproval(True)
        buf = io.StringIO()
        with (
            patch("builtins.input", return_value="no"),
            redirect_stdout(buf),
        ):
            pending, result = chatbot.run_execution(
                provider,
                "Create demo file",
                workspace_root=self.root,
                approval_handler=approver,
            )

        self.assertIsNone(pending)
        self.assertIsNone(result)
        self.assertEqual(len(approver.requests), 0)
        self.assertFalse((self.root / "demo.txt").exists())


if __name__ == "__main__":
    unittest.main()
