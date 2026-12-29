"""Offline unit tests for GeneralTaskAgent."""

from __future__ import annotations

import unittest

from llm.base import BaseLLMProvider, LLMError, LLMResponse
from orchestration.agents.base import Agent, AgentResult, ExecutionContext
from orchestration.agents.general_agent import GeneralTaskAgent, build_general_task_prompt
from orchestration.types import TaskStatus


class _FakeProvider(BaseLLMProvider):
    """In-memory provider double that records calls without network access."""

    def __init__(
        self,
        name: str = "groq",
        model: str = "openai/gpt-oss-20b",
        response: LLMResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__(model=model)
        self.name = name
        self._response = response
        self._error = error
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


def _sample_task(**overrides) -> dict:
    task = {
        "task_id": 3,
        "title": "Draft executive summary",
        "description": "Write a concise summary comparing storage technologies.",
        "priority": "medium",
        "dependencies": [],
        "expected_outcome": "A three-bullet executive summary.",
        "suggested_agent": "document_agent",
    }
    task.update(overrides)
    return task


class TestGeneralTaskAgent(unittest.TestCase):
    def test_protocol_compliance(self):
        agent = GeneralTaskAgent()
        self.assertIsInstance(agent, Agent)
        self.assertEqual(agent.name, "general_agent")

    def test_successful_mocked_llm_response(self):
        provider = _FakeProvider(
            response=LLMResponse(
                text="- LFP offers longer cycle life.\n- NMC has higher energy density.\n- Choice depends on footprint.",
                provider="groq",
                model="custom-model",
            )
        )
        context = ExecutionContext(provider=provider, model="custom-model")
        result = GeneralTaskAgent().execute(_sample_task(), context)

        self.assertEqual(len(provider.calls), 1)
        call = provider.calls[0]
        self.assertEqual(call["kwargs"]["model"], "custom-model")
        self.assertIn("Draft executive summary", call["prompt"])
        self.assertIn("Write a concise summary comparing storage technologies.", call["prompt"])
        self.assertIn("A three-bullet executive summary.", call["prompt"])

        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.is_usable)
        self.assertEqual(result.task_id, 3)
        self.assertEqual(result.agent_name, "general_agent")
        self.assertIn("LFP offers longer cycle life", result.output["content"])
        self.assertTrue(result.summary)
        self.assertEqual(result.metadata["provider"], "groq")
        self.assertEqual(result.metadata["model"], "custom-model")

    def test_dependency_context_inclusion_and_bounds(self):
        long_summary = "detail " * 200
        task = _sample_task(dependencies=[1, 2])
        dependency_results = {
            1: AgentResult(
                task_id=1,
                agent_name="research_agent",
                status=TaskStatus.PARTIAL,
                summary="Task 1 gathered partial benchmark figures.",
            ),
            2: AgentResult(
                task_id=2,
                agent_name="research_agent",
                status=TaskStatus.COMPLETED,
                summary=long_summary,
            ),
            99: AgentResult(
                task_id=99,
                agent_name="research_agent",
                status=TaskStatus.COMPLETED,
                summary="Unrelated summary that must not appear.",
            ),
        }

        prompt = build_general_task_prompt(task, dependency_results)
        self.assertIn("Task 1 (partial): Task 1 gathered partial benchmark figures.", prompt)
        self.assertIn("Task 2 (completed):", prompt)
        self.assertIn("...", prompt)
        self.assertNotIn("Unrelated summary", prompt)

    def test_missing_task_description_fails_without_calling_provider(self):
        provider = _FakeProvider(
            response=LLMResponse(text="unused", provider="groq", model="openai/gpt-oss-20b")
        )
        result = GeneralTaskAgent().execute(
            _sample_task(description="   "),
            ExecutionContext(provider=provider),
        )

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertFalse(result.is_usable)
        self.assertEqual(provider.calls, [])
        self.assertIn("description", result.error or "")

    def test_missing_provider_fails_cleanly(self):
        result = GeneralTaskAgent().execute(_sample_task(), ExecutionContext(provider=None))

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertIn("provider", result.error or "")

    def test_provider_failure_maps_to_failed_and_sanitizes_secret(self):
        provider = _FakeProvider(
            error=LLMError("Auth rejected for gsk_1234567890abcdef", provider="groq")
        )
        result = GeneralTaskAgent().execute(_sample_task(), ExecutionContext(provider=provider))

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertNotIn("gsk_1234567890abcdef", result.error or "")
        self.assertIn("[REDACTED_KEY]", result.error or "")
        self.assertEqual(result.metadata["provider"], "groq")

    def test_unexpected_exception_is_sanitized_without_traceback(self):
        provider = _FakeProvider(
            error=RuntimeError("Boom with api_key=supersecretvalue")
        )
        result = GeneralTaskAgent().execute(_sample_task(), ExecutionContext(provider=provider))

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertIn("RuntimeError", result.error or "")
        self.assertNotIn("supersecretvalue", result.error or "")
        self.assertIn("[REDACTED]", result.error or "")
        self.assertNotIn("Traceback", result.error or "")

    def test_empty_llm_response_fails_safely(self):
        provider = _FakeProvider(
            response=LLMResponse(text="   ", provider="groq", model="openai/gpt-oss-20b")
        )
        result = GeneralTaskAgent().execute(_sample_task(), ExecutionContext(provider=provider))

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertIn("empty", (result.error or "").lower())


if __name__ == "__main__":
    unittest.main()
