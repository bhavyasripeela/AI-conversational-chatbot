"""Offline unit tests for chatbot.py command routing, history, and provider integration."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import chatbot
from llm.base import BaseLLMProvider, LLMConfigError, LLMError, LLMQuotaError, LLMResponse
from planner import PlannerError


class FakeProvider(BaseLLMProvider):
    """Minimal scripted provider for offline chatbot tests."""

    name = "fake"

    def __init__(self, responses):
        super().__init__("fake-model")
        self._responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def generate(self, prompt: str, **kwargs):
        self.calls.append((prompt, kwargs))
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _sample_plan(status: str = "planned") -> dict:
    if status == "needs_clarification":
        return {
            "goal": "Help me learn AI",
            "complexity": "moderate",
            "status": "needs_clarification",
            "clarification_question": "What is your target timeline?",
            "tasks": [],
        }
    return {
        "goal": "Build a portfolio project",
        "complexity": "moderate",
        "status": "planned",
        "tasks": [
            {
                "task_id": 1,
                "title": "Define scope",
                "description": "Write clear functional goals.",
                "priority": "high",
                "dependencies": [],
                "expected_outcome": "Scoped requirements",
                "suggested_agent": "planner_agent",
            },
            {
                "task_id": 2,
                "title": "Research approaches",
                "description": "Gather reliable references.",
                "priority": "medium",
                "dependencies": [1],
                "expected_outcome": "Cited research notes",
                "suggested_agent": "research_agent",
            },
        ],
    }


class TestCommandRouting(unittest.TestCase):
    def test_normal_chat_returns_none(self):
        self.assertIsNone(chatbot.extract_plan_request("Hello there"))
        self.assertIsNone(chatbot.extract_plan_request("/planner build an app"))

    def test_empty_plan_command_returns_empty_string(self):
        self.assertEqual(chatbot.extract_plan_request("/plan"), "")
        self.assertEqual(chatbot.extract_plan_request("   /PLAN   "), "")

    def test_plan_command_extracts_request(self):
        self.assertEqual(
            chatbot.extract_plan_request("/plan Prepare for AI internship"),
            "Prepare for AI internship",
        )
        self.assertEqual(
            chatbot.extract_plan_request("  /Plan   Build AutoPilot AI  "),
            "Build AutoPilot AI",
        )


class TestPlanFormattingAndRunner(unittest.TestCase):
    def test_format_plan_renders_all_fields(self):
        output = chatbot.format_plan(_sample_plan())
        self.assertIn("AUTOPILOT AI — TASK PLAN", output)
        self.assertIn("Goal: Build a portfolio project", output)
        self.assertIn("Complexity: Moderate", output)
        self.assertIn("Task 1: Define scope", output)
        self.assertIn("Dependencies: None", output)
        self.assertIn("Suggested Agent: Planner Agent", output)
        self.assertIn("Dependencies: Task 1", output)
        self.assertIn("Suggested Agent: Research Agent", output)

    def test_run_planner_success_clears_pending_request(self):
        provider = FakeProvider(
            [LLMResponse(text=json.dumps(_sample_plan()), provider="fake", model="fake-model")]
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            pending = chatbot.run_planner(provider, "Build a portfolio project")
        self.assertIsNone(pending)
        self.assertIn("Task 1: Define scope", buf.getvalue())
        self.assertEqual(len(provider.calls), 1)

    def test_run_planner_clarification_preserves_original_request(self):
        provider = FakeProvider(
            [
                LLMResponse(
                    text=json.dumps(_sample_plan(status="needs_clarification")),
                    provider="fake",
                    model="fake-model",
                )
            ]
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            pending = chatbot.run_planner(provider, "Help me learn AI")
        self.assertEqual(pending, "Help me learn AI")
        self.assertIn("What is your target timeline?", buf.getvalue())
        self.assertIn("/cancel", buf.getvalue())

    def test_run_planner_handles_planner_error(self):
        provider = FakeProvider([])
        buf = io.StringIO()
        with patch("chatbot.create_plan", side_effect=PlannerError("Bad JSON")):
            with redirect_stdout(buf):
                pending = chatbot.run_planner(provider, "Build something")
        self.assertIsNone(pending)
        self.assertIn("Planner error: Bad JSON", buf.getvalue())

    def test_run_planner_handles_value_error(self):
        provider = FakeProvider([])
        buf = io.StringIO()
        with patch("chatbot.create_plan", side_effect=ValueError("User request cannot be empty.")):
            with redirect_stdout(buf):
                pending = chatbot.run_planner(provider, "   ")
        self.assertIsNone(pending)
        self.assertIn("Planner input error:", buf.getvalue())


class TestHistoryConversionAndPersistence(unittest.TestCase):
    def test_history_to_messages_converts_parts_and_content(self):
        raw_history = [
            {"role": "user", "parts": [{"text": "Hi"}]},
            {"role": "model", "parts": [{"text": "Hello!"}]},
            {"role": "assistant", "content": "Direct content"},
            {"role": "user", "parts": []},
            {"role": "user", "content": 123},
        ]
        messages = chatbot._history_to_messages(raw_history)
        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "Hi"},
                {"role": "model", "content": "Hello!"},
                {"role": "assistant", "content": "Direct content"},
                {"role": "user", "content": ""},
                {"role": "user", "content": ""},
            ],
        )

    def test_load_history_missing_and_invalid_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = os.path.join(tmpdir, "missing.json")
            self.assertEqual(chatbot.load_history(missing), [])

            empty = os.path.join(tmpdir, "empty.json")
            with open(empty, "w", encoding="utf-8") as f:
                f.write("   ")
            self.assertEqual(chatbot.load_history(empty), [])

            non_list = os.path.join(tmpdir, "dict.json")
            with open(non_list, "w", encoding="utf-8") as f:
                json.dump({"not": "a list"}, f)
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(chatbot.load_history(non_list), [])
            self.assertIn("Warning:", buf.getvalue())

            corrupt = os.path.join(tmpdir, "corrupt.json")
            with open(corrupt, "w", encoding="utf-8") as f:
                f.write("{broken json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(chatbot.load_history(corrupt), [])
            self.assertIn("Warning:", buf.getvalue())

    def test_save_and_load_history_roundtrip(self):
        sample = [
            {"role": "user", "parts": [{"text": "Hello"}]},
            {"role": "model", "parts": [{"text": "Hi there!"}]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "history.json")
            chatbot.save_history(sample, path)
            self.assertTrue(os.path.exists(path))
            self.assertFalse(os.path.exists(f"{path}.tmp"))
            self.assertEqual(chatbot.load_history(path), sample)


class TestMainLoop(unittest.TestCase):
    def test_missing_provider_configuration_exits_cleanly(self):
        buf = io.StringIO()
        with patch(
            "chatbot.get_llm_provider",
            side_effect=LLMConfigError("GROQ_API_KEY not found.", provider="groq"),
        ), patch("builtins.input") as mock_input:
            with redirect_stdout(buf):
                chatbot.main()
        self.assertIn("Configuration error: GROQ_API_KEY not found.", buf.getvalue())
        mock_input.assert_not_called()

    def test_normal_chat_persists_history_and_passes_messages(self):
        provider = FakeProvider(
            [LLMResponse(text="Hi Bhavya!", provider="fake", model="fake-model")]
        )
        saved_snapshots: list[list[dict]] = []
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch(
            "chatbot.save_history", side_effect=lambda h: saved_snapshots.append(list(h))
        ), patch(
            "builtins.input", side_effect=["Hello AI", "exit"]
        ):
            with redirect_stdout(buf):
                chatbot.main()

        self.assertIn("AI: Hi Bhavya!", buf.getvalue())
        self.assertEqual(len(provider.calls), 1)
        prompt, kwargs = provider.calls[0]
        self.assertEqual(prompt, "Hello AI")
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "Hello AI"}])
        self.assertEqual(len(saved_snapshots), 1)
        self.assertEqual(len(saved_snapshots[0]), 2)
        self.assertEqual(saved_snapshots[0][1], {"role": "model", "parts": [{"text": "Hi Bhavya!"}]})

    def test_empty_response_is_not_saved(self):
        provider = FakeProvider(
            [LLMResponse(text="   ", provider="fake", model="fake-model")]
        )
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("chatbot.save_history") as mock_save, patch(
            "builtins.input", side_effect=["Hello", "exit"]
        ):
            with redirect_stdout(buf):
                chatbot.main()

        self.assertIn("empty response", buf.getvalue().lower())
        mock_save.assert_not_called()

    def test_plan_clarification_then_cancel_returns_to_normal_chat(self):
        provider = FakeProvider(
            [
                LLMResponse(
                    text=json.dumps(_sample_plan(status="needs_clarification")),
                    provider="fake",
                    model="fake-model",
                ),
                LLMResponse(text="Normal reply after cancel", provider="fake", model="fake-model"),
            ]
        )
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("chatbot.save_history") as mock_save, patch(
            "builtins.input",
            side_effect=["/plan Help me learn AI", "/cancel", "Hi again", "exit"],
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("Planner needs clarification:", output)
        self.assertIn("Planning cancelled. Back to normal chat.", output)
        self.assertIn("AI: Normal reply after cancel", output)
        # /cancel itself must not invoke the LLM provider.
        self.assertEqual(len(provider.calls), 2)
        mock_save.assert_called_once()

    def test_provider_quota_and_llm_errors_do_not_corrupt_history(self):
        provider = FakeProvider(
            [
                LLMQuotaError("Quota exhausted. Not retried.", provider="fake", code=429),
                LLMError("Service unavailable", provider="fake", code=503),
            ]
        )
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("chatbot.save_history") as mock_save, patch(
            "builtins.input", side_effect=["First try", "Second try", "exit"]
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("Quota exhausted. Not retried.", output)
        self.assertIn("Service unavailable", output)
        mock_save.assert_not_called()

    def test_empty_plan_command_shows_usage_without_calling_provider(self):
        provider = FakeProvider([])
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("builtins.input", side_effect=["/plan", "exit"]):
            with redirect_stdout(buf):
                chatbot.main()

        self.assertIn("Usage: /plan <your goal or task>", buf.getvalue())
        self.assertEqual(len(provider.calls), 0)

    def test_plan_clarification_followup_calls_planner_with_clarification(self):
        provider = FakeProvider(
            [
                LLMResponse(
                    text=json.dumps(_sample_plan(status="needs_clarification")),
                    provider="fake",
                    model="fake-model",
                ),
                LLMResponse(
                    text=json.dumps(_sample_plan(status="planned")),
                    provider="fake",
                    model="fake-model",
                ),
            ]
        )
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("chatbot.save_history") as mock_save, patch(
            "builtins.input",
            side_effect=["/plan Help me learn AI", "30 days", "exit"],
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("Task 1: Define scope", output)
        self.assertEqual(len(provider.calls), 2)
        self.assertIn("30 days", provider.calls[1][0])
        mock_save.assert_not_called()


class TestExecuteCommand(unittest.TestCase):
    def test_extract_execute_request(self):
        self.assertIsNone(chatbot.extract_execute_request("Hello"))
        self.assertIsNone(chatbot.extract_execute_request("/plan do something"))
        self.assertEqual(chatbot.extract_execute_request("/execute"), "")
        self.assertEqual(
            chatbot.extract_execute_request("  /EXECUTE  Build AutoPilot AI "),
            "Build AutoPilot AI",
        )

    def test_empty_execute_command_shows_usage_without_calling_provider(self):
        provider = FakeProvider([])
        buf = io.StringIO()
        with patch("chatbot.get_llm_provider", return_value=provider), patch(
            "chatbot.load_history", return_value=[]
        ), patch("builtins.input", side_effect=["/execute", "exit"]):
            with redirect_stdout(buf):
                chatbot.main()

        self.assertIn("Usage: /execute <your goal or task>", buf.getvalue())
        self.assertEqual(len(provider.calls), 0)

    def test_execute_confirmation_accepted_runs_orchestrator_and_prints_summary(self):
        plan = _sample_plan()
        provider = FakeProvider(
            [
                LLMResponse(text=json.dumps(plan), provider="fake", model="fake-model"),
                LLMResponse(text="Scoped requirements drafted.", provider="fake", model="fake-model"),
            ]
        )
        research_report = {
            "topic": "Gather reliable references.",
            "objective": "Research approaches.",
            "status": "completed",
            "summary": "Found two strong references.",
            "key_findings": [],
            "detailed_report": "Detailed report.",
            "limitations": [],
            "conclusion": "Complete.",
            "sources": [],
            "search_queries": ["portfolio approaches"],
        }
        buf = io.StringIO()
        with (
            patch("chatbot.get_llm_provider", return_value=provider),
            patch("chatbot.load_history", return_value=[]),
            patch("chatbot.save_history") as mock_save,
            patch("research_agent.conduct_research", return_value=research_report) as mock_conduct,
            patch("builtins.input", side_effect=["/execute Build a portfolio project", "yes", "exit"]),
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("Task 1: Define scope", output)
        self.assertIn("Task 1 (Define scope): COMPLETED [general_agent]", output)
        self.assertIn("Task 2 (Research approaches): COMPLETED [research_agent]", output)
        self.assertIn("Overall Status: COMPLETED", output)
        self.assertIn("Completed: 2", output)
        mock_conduct.assert_called_once()
        mock_save.assert_not_called()

    def test_execute_confirmation_declined_does_not_run_orchestrator(self):
        provider = FakeProvider(
            [LLMResponse(text=json.dumps(_sample_plan()), provider="fake", model="fake-model")]
        )
        buf = io.StringIO()
        with (
            patch("chatbot.get_llm_provider", return_value=provider),
            patch("chatbot.load_history", return_value=[]),
            patch("chatbot.Orchestrator") as mock_orchestrator,
            patch("builtins.input", side_effect=["/execute Build a portfolio project", "no", "exit"]),
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("Execution cancelled. Plan was not run.", output)
        mock_orchestrator.assert_not_called()
        self.assertEqual(len(provider.calls), 1)

    def test_execute_clarification_required_does_not_execute(self):
        provider = FakeProvider(
            [
                LLMResponse(
                    text=json.dumps(_sample_plan(status="needs_clarification")),
                    provider="fake",
                    model="fake-model",
                )
            ]
        )
        buf = io.StringIO()
        with (
            patch("chatbot.get_llm_provider", return_value=provider),
            patch("chatbot.load_history", return_value=[]),
            patch("chatbot.Orchestrator") as mock_orchestrator,
            patch("builtins.input", side_effect=["/execute Help me learn AI", "/cancel", "exit"]),
        ):
            with redirect_stdout(buf):
                chatbot.main()

        output = buf.getvalue()
        self.assertIn("What is your target timeline?", output)
        self.assertIn("Execution paused until clarification is provided.", output)
        mock_orchestrator.assert_not_called()

    def test_execute_planner_failure_does_not_execute(self):
        provider = FakeProvider([])
        buf = io.StringIO()
        with (
            patch("chatbot.create_plan", side_effect=PlannerError("Invalid JSON")),
            patch("chatbot.Orchestrator") as mock_orchestrator,
        ):
            with redirect_stdout(buf):
                pending, result = chatbot.run_execution(provider, "Build something")

        self.assertIsNone(pending)
        self.assertIsNone(result)
        self.assertIn("Planner error: Invalid JSON", buf.getvalue())
        mock_orchestrator.assert_not_called()

    def test_execute_handles_execution_failure_and_sanitizes_secret(self):
        plan = _sample_plan()
        provider = FakeProvider(
            [
                LLMResponse(text=json.dumps(plan), provider="fake", model="fake-model"),
                LLMError("Auth failed with key gsk_1234567890abcdef", provider="fake"),
            ]
        )
        buf = io.StringIO()
        with (
            patch("builtins.input", return_value="yes"),
            patch("research_agent.conduct_research") as mock_conduct,
        ):
            with redirect_stdout(buf):
                pending, result = chatbot.run_execution(provider, "Build a portfolio project")

        self.assertIsNone(pending)
        self.assertIsNotNone(result)
        self.assertEqual(result.status.value, "failed")
        self.assertEqual(result.failed_count, 1)
        self.assertEqual(result.blocked_count, 1)
        mock_conduct.assert_not_called()
        output = buf.getvalue()
        self.assertIn("Overall Status: FAILED", output)
        self.assertIn("BLOCKED (not executed)", output)
        self.assertNotIn("gsk_1234567890abcdef", output)
        self.assertIn("[REDACTED_KEY]", output)


if __name__ == "__main__":
    unittest.main()

