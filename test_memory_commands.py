"""Offline unit and integration tests for Milestone 5.5: Memory commands, consent & chatbot."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import chatbot
from execution import DenyAllApprovalHandler, ExecutionPolicy
from llm.base import BaseLLMProvider, LLMResponse
from memory import (
    ConsentStatus,
    MEMORY_CONTEXT_START,
    MemoryCategory,
    MemoryConsentManager,
    MemoryProvenance,
    MemoryService,
    MemoryUnsupportedError,
    extract_memory_command,
    handle_memory_command,
)
from orchestration.agents import AgentResult
from orchestration.orchestrator import ExecutionResult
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
            raise AssertionError("Unexpected extra LLM call.")
        return self._responses.pop(0)


class TestMemoryCommands(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.service = MemoryService(workspace_root=self.root)
        self.addCleanup(self.service.close)
        self.consent = MemoryConsentManager()

    def _run_cmd(self, arg: str, answers: list[str] | None = None) -> str:
        queue = list(answers or [])
        lines: list[str] = []
        handle_memory_command(
            arg,
            self.service,
            self.consent,
            input_fn=lambda _p: queue.pop(0) if queue else "n",
            output_fn=lines.append,
        )
        return "\n".join(lines)

    def test_extract_memory_command(self) -> None:
        self.assertIsNone(extract_memory_command("hello"))
        self.assertEqual(extract_memory_command("/memory"), "")
        self.assertEqual(extract_memory_command("  /MEMORY status  "), "status")
        self.assertEqual(extract_memory_command("/memory search python tips"), "search python tips")

    def test_help_status_unknown_and_consent_defaults(self) -> None:
        self.assertIs(self.consent.status, ConsentStatus.EPHEMERAL_ONLY)
        self.assertIn("/memory remember", self._run_cmd("help"))
        self.assertIn("/memory clear", self._run_cmd(""))
        status_out = self._run_cmd("status")
        self.assertIn("available", status_out)
        self.assertIn("ephemeral_only", status_out)
        self.assertIn("Auto-save : False", status_out)
        self.assertIn("Unknown /memory subcommand", self._run_cmd("bogus"))

    def test_remember_consent_secret_rejection_and_denial(self) -> None:
        # Sensitive content rejected immediately without even asking
        bad_out = self._run_cmd("remember GROQ_API_KEY=gsk_super_secret_12345", answers=["yes"])
        self.assertIn("Cannot store memory", bad_out)
        self.assertEqual(self.service.store.list_recent(), [])

        # Declining explicit confirmation does not store
        declined_out = self._run_cmd("remember User prefers pytest", answers=["no"])
        self.assertIn("not saved", declined_out.lower())
        self.assertEqual(self.service.store.list_recent(), [])

        # Explicit confirmation saves with USER_EXPLICIT + EXPLICIT consent
        saved_out = self._run_cmd("remember User prefers pytest", answers=["yes"])
        self.assertIn("Saved memory [", saved_out)
        records = self.service.store.list_recent()
        self.assertEqual(len(records), 1)
        self.assertIs(records[0].provenance, MemoryProvenance.USER_EXPLICIT)
        self.assertIs(records[0].consent, ConsentStatus.EXPLICIT)

        # Revoking consent via /memory deny blocks subsequent remember attempts
        self._run_cmd("deny")
        self.assertIs(self.consent.status, ConsentStatus.DENIED)
        denied_out = self._run_cmd("remember Another preference", answers=["yes"])
        self.assertIn("DENIED", denied_out)
        self.assertEqual(len(self.service.store.list_recent()), 1)

    def test_list_search_forget_and_clear_confirmation(self) -> None:
        self._run_cmd("remember Python calculator prints 391", answers=["yes"])
        self._run_cmd("remember User likes concise answers", answers=["yes"])

        list_out = self._run_cmd("list")
        self.assertIn("Python calculator prints 391", list_out)
        self.assertIn("User likes concise answers", list_out)
        self.assertIn("Usage:", self._run_cmd("list abc"))
        self.assertIn("positive integer", self._run_cmd("list 0"))

        search_out = self._run_cmd("search calculator")
        self.assertIn("Python calculator prints 391", search_out)
        self.assertIn("Usage:", self._run_cmd("search"))

        self.assertIn("positive integer", self._run_cmd("forget nope"))
        self.assertIn("positive integer", self._run_cmd("forget -2"))
        self.assertIn("not found", self._run_cmd("forget 999"))

        rec_id = self.service.store.list_recent()[0].record_id
        self.assertIn(f"Deleted memory [{rec_id}]", self._run_cmd(f"forget {rec_id}"))
        self.assertEqual(len(self.service.store.list_recent()), 1)

        # Clear cancelled does NOT delete
        cancel_out = self._run_cmd("clear", answers=["no"])
        self.assertIn("cancelled", cancel_out.lower())
        self.assertEqual(len(self.service.store.list_recent()), 1)

        # Clear confirmed deletes all
        ok_out = self._run_cmd("clear", answers=["yes"])
        self.assertIn("Cleared 1", ok_out)
        self.assertEqual(self.service.store.list_recent(), [])

    def test_consent_mode_transitions(self) -> None:
        self.assertIn("opt_in", self._run_cmd("consent opt-in"))
        self.assertIs(self.consent.status, ConsentStatus.OPT_IN)
        self.assertIn("denied", self._run_cmd("consent deny"))
        self.assertIs(self.consent.status, ConsentStatus.DENIED)
        self.assertIn("ephemeral_only", self._run_cmd("consent ephemeral"))
        self.assertIs(self.consent.status, ConsentStatus.EPHEMERAL_ONLY)
        self.assertIn("Unknown consent mode", self._run_cmd("consent magic"))


class TestChatbotMemoryIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_init_memory_service_graceful_fallback(self) -> None:
        buf = io.StringIO()
        with (
            patch("memory.store.MemoryStore", side_effect=MemoryUnsupportedError("no fts5")),
            redirect_stdout(buf),
        ):
            svc = chatbot.init_memory_service(workspace_root=self.root)
        self.assertIsNone(svc.store)
        self.assertIn("Warning: Memory storage unavailable", buf.getvalue())

    def test_main_retrieves_memory_for_chat_plan_and_execute_without_auto_saving(self) -> None:
        svc = MemoryService(workspace_root=self.root)
        self.addCleanup(svc.close)
        svc.remember(
            "User prefers Python calculator examples with exact output.",
            category=MemoryCategory.PREFERENCE,
            provenance=MemoryProvenance.USER_EXPLICIT,
            consent=ConsentStatus.EXPLICIT,
            tags=("python", "calculator"),
        )

        sample_plan = {
            "goal": "Draft Python calculator guide",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Write calculator note",
                    "description": "Summarize Python calculator best practices.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Short note.",
                    "suggested_agent": "analysis_agent",
                }
            ],
        }
        provider = _FakeProvider(
            [
                # Normal chat reply
                LLMResponse(text="Sure, here is a Python tip.", provider="fake", model="fake-model"),
                # /plan reply
                LLMResponse(text=json.dumps(sample_plan), provider="fake", model="fake-model"),
                # /execute plan reply
                LLMResponse(text=json.dumps(sample_plan), provider="fake", model="fake-model"),
                # /execute analysis_agent reply
                LLMResponse(text="Concise calculator note.", provider="fake", model="fake-model"),
            ]
        )
        buf = io.StringIO()
        with (
            patch("chatbot.get_llm_provider", return_value=provider),
            patch("chatbot.load_history", return_value=[]),
            patch("chatbot.save_history"),
            patch(
                "builtins.input",
                side_effect=[
                    "Tell me about Python calculator",
                    "/plan Python calculator guide",
                    "/execute Python calculator guide",
                    "yes",
                    "/memory status",
                    "exit",
                ],
            ),
            redirect_stdout(buf),
        ):
            chatbot.main(memory_service=svc, workspace_root=self.root)

        # Normal chat received bounded recalled context as an informational user message (not system)
        chat_msgs = provider.calls[0]["kwargs"]["messages"]
        self.assertEqual(chat_msgs[0]["role"], "user")
        self.assertIn(MEMORY_CONTEXT_START, chat_msgs[0]["content"])
        self.assertIn("Python calculator examples", chat_msgs[0]["content"])

        # /plan and /execute planner calls received recalled context
        self.assertIn("Python calculator examples", provider.calls[1]["prompt"])
        self.assertIn("Python calculator examples", provider.calls[2]["prompt"])
        # /execute general agent received recalled context
        self.assertIn("Python calculator examples", provider.calls[3]["prompt"])

        # No automatic permanent memory capture occurred (still only the 1 seeded record!)
        self.assertEqual(len(svc.store.list_recent()), 1)
        self.assertIn("Memories  : 1", buf.getvalue())

    def test_verified_outcome_prompt_respects_opt_in_and_strict_verification(self) -> None:
        svc = MemoryService(workspace_root=self.root)
        self.addCleanup(svc.close)
        consent = MemoryConsentManager(status=ConsentStatus.OPT_IN)

        # Unverified execution result MUST NOT even prompt to save
        unverified = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="Unverified",
            task_results={
                1: AgentResult(
                    task_id=1,
                    agent_name="execution_agent",
                    status=TaskStatus.COMPLETED,
                    summary="No checks",
                    metadata={"verified": False},
                )
            },
            completed_count=1,
        )
        with patch("builtins.input") as mock_in:
            chatbot._maybe_prompt_save_outcome("Unverified", unverified, svc, consent)
            mock_in.assert_not_called()
        self.assertEqual(svc.store.list_recent(), [])

        # Verified execution result prompts and saves only on explicit yes
        verified = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="Create calc.py",
            task_results={
                1: AgentResult(
                    task_id=1,
                    agent_name="execution_agent",
                    status=TaskStatus.COMPLETED,
                    summary="Created calc.py",
                    output={
                        "verification": {
                            "verified": True,
                            "checks": [{"type": "file_exists", "path": "calc.py", "passed": True}],
                        }
                    },
                    metadata={"verified": True},
                )
            },
            completed_count=1,
        )
        buf = io.StringIO()
        with patch("builtins.input", return_value="yes"), redirect_stdout(buf):
            chatbot._maybe_prompt_save_outcome("Create calc.py", verified, svc, consent)
        records = svc.store.list_recent()
        self.assertEqual(len(records), 1)
        self.assertIs(records[0].provenance, MemoryProvenance.TASK_VERIFIED)

    def test_outcome_prompt_redacts_secrets_in_goal(self) -> None:
        svc = MemoryService(workspace_root=self.root)
        self.addCleanup(svc.close)
        consent = MemoryConsentManager(status=ConsentStatus.OPT_IN)
        verified = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="Deploy using gsk_super_secret_1234567890",
            task_results={
                1: AgentResult(
                    task_id=1,
                    agent_name="execution_agent",
                    status=TaskStatus.COMPLETED,
                    summary="Done",
                    output={
                        "verification": {
                            "verified": True,
                            "checks": [{"type": "file_exists", "path": "app.py", "passed": True}],
                        }
                    },
                    metadata={"verified": True},
                )
            },
            completed_count=1,
        )
        prompts: list[str] = []

        def _capture_input(prompt: str) -> str:
            prompts.append(prompt)
            return "no"

        with patch("builtins.input", side_effect=_capture_input):
            chatbot._maybe_prompt_save_outcome(
                "Deploy using gsk_super_secret_1234567890",
                verified,
                svc,
                consent,
            )
        self.assertEqual(len(prompts), 1)
        self.assertNotIn("gsk_super_secret_1234567890", prompts[0])
        self.assertIn("[REDACTED_KEY]", prompts[0])
        self.assertEqual(svc.store.list_recent(), [])


if __name__ == "__main__":
    unittest.main()
