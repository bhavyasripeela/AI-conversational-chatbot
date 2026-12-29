"""Offline unit tests for the agent registry and ResearchAgentAdapter."""

from __future__ import annotations

import json
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from llm.base import BaseLLMProvider, LLMResponse

try:
    import research_agent as _real_research_agent

    HAS_REAL_RESEARCH_AGENT = True
    research_agent = _real_research_agent
except ModuleNotFoundError:
    HAS_REAL_RESEARCH_AGENT = False

    class _StubResearchError(Exception):
        pass

    _stub = ModuleType("research_agent")
    _stub.DEFAULT_RESEARCH_MODEL = "gemini-2.5-flash-lite"
    _stub.ResearchError = _StubResearchError
    _stub.conduct_research = lambda **_kwargs: (_ for _ in ()).throw(
        AssertionError("Stub conduct_research must be mocked in offline tests.")
    )
    research_agent = _stub  # type: ignore[assignment]
from orchestration.agents import (
    Agent,
    AgentRegistry,
    AgentResult,
    ExecutionContext,
    ResearchAgentAdapter,
    create_default_registry,
    sanitize_error_message,
)
from orchestration.types import TaskStatus


class _FakeProvider(BaseLLMProvider):
    """Minimal in-memory LLM provider that records calls without network access."""

    def __init__(self, name: str, model: str, responses: list[LLMResponse] | None = None) -> None:
        super().__init__(model=model)
        self.name = name
        self._responses = list(responses or [])
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if not self._responses:
            raise AssertionError("Unexpected LLM call in offline test.")
        return self._responses.pop(0)


def _sample_task(**overrides) -> dict:
    task = {
        "task_id": 2,
        "title": "Compare electric bus battery chemistries",
        "description": "Research LFP vs NMC battery adoption in municipal electric buses.",
        "priority": "high",
        "dependencies": [],
        "expected_outcome": "A sourced comparison of safety, cost, and cycle life.",
        "suggested_agent": "research_agent",
    }
    task.update(overrides)
    return task


def _sample_report(status: str = "completed", **overrides) -> dict:
    report = {
        "topic": "Research LFP vs NMC battery adoption in municipal electric buses.",
        "objective": "Compare LFP and NMC batteries.",
        "status": status,
        "summary": "LFP dominates transit fleets due to longevity and thermal safety.",
        "key_findings": [
            {
                "finding": "LFP offers longer cycle life.",
                "explanation": "Multiple transit studies report 3000+ cycles.",
                "source_ids": ["source_1"],
            }
        ],
        "detailed_report": "Detailed markdown report comparing LFP and NMC.",
        "limitations": [],
        "conclusion": "LFP is widely preferred for city buses.",
        "sources": [
            {
                "source_id": "source_1",
                "title": "Transit Battery Report",
                "url": "https://example.org/transit-report",
                "publisher": "example.org",
                "published_date": "2025-01-10",
            },
            {
                "source_id": "source_2",
                "title": "Duplicate URL Entry",
                "url": "https://example.org/transit-report",
                "publisher": "example.org",
                "published_date": None,
            },
            {
                "source_id": "source_3",
                "title": "Fleet Cost Analysis",
                "url": "https://example.net/fleet-costs",
                "publisher": "example.net",
                "published_date": None,
            },
        ],
        "search_queries": ["LFP vs NMC electric buses"],
    }
    report.update(overrides)
    return report


class TestResearchAgentAdapter(unittest.TestCase):
    def setUp(self):
        if not HAS_REAL_RESEARCH_AGENT:
            patcher = patch.dict(sys.modules, {"research_agent": research_agent})
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_adapter_satisfies_agent_protocol(self):
        adapter = ResearchAgentAdapter()
        self.assertIsInstance(adapter, Agent)
        self.assertEqual(adapter.name, "research_agent")

    def test_invocation_arguments_topic_title_outcome_and_dependencies(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        search_provider = object()
        page_extractor = object()
        task = _sample_task(dependencies=[1, 99])
        context = ExecutionContext(
            provider=provider,
            dependency_results={
                1: AgentResult(
                    task_id=1,
                    agent_name="research_agent",
                    status=TaskStatus.PARTIAL,
                    summary="Identified top 3 municipal transit regions in Europe.",
                ),
                4: AgentResult(
                    task_id=4,
                    agent_name="research_agent",
                    status=TaskStatus.COMPLETED,
                    summary="Unrelated branch summary that must be excluded.",
                ),
            },
            search_provider=search_provider,
            page_extractor=page_extractor,
            metadata={"date_range": "2023-2026", "report_length": "concise"},
        )

        report = _sample_report()
        with patch.object(research_agent, "conduct_research", return_value=report) as mock_conduct:
            result = ResearchAgentAdapter().execute(task, context)

        mock_conduct.assert_called_once()
        kwargs = mock_conduct.call_args.kwargs
        self.assertIs(kwargs["client"], provider)
        self.assertEqual(kwargs["model"], "openai/gpt-oss-20b")
        self.assertEqual(kwargs["topic"], task["description"])
        self.assertTrue(kwargs["use_web_search"])
        self.assertIs(kwargs["search_provider"], search_provider)
        self.assertIs(kwargs["page_extractor"], page_extractor)

        constraints = kwargs["constraints"]
        self.assertEqual(constraints["date_range"], "2023-2026")
        self.assertEqual(constraints["report_length"], "concise")
        self.assertIn(task["title"], constraints["focus"])
        self.assertIn(task["expected_outcome"], constraints["focus"])
        self.assertIn("Task 1 (partial):", constraints["focus"])
        self.assertIn("Identified top 3 municipal transit regions", constraints["focus"])
        self.assertNotIn("Unrelated branch summary", constraints["focus"])

        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertTrue(result.is_usable)
        self.assertEqual(result.task_id, 2)
        self.assertEqual(result.agent_name, "research_agent")
        self.assertEqual(result.output, report)
        self.assertEqual(result.sources, report["sources"])
        self.assertEqual(
            result.source_urls,
            ["https://example.org/transit-report", "https://example.net/fleet-costs"],
        )
        self.assertEqual(result.summary, report["summary"])
        self.assertEqual(result.metadata["search_backend"], "ddgs")
        self.assertEqual(result.metadata["search_queries"], ["LFP vs NMC electric buses"])

    def test_dependency_summaries_are_concise_and_truncated(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        long_summary = "word " * 200
        task = _sample_task(dependencies=[1, 2, 3, 4])
        context = ExecutionContext(
            provider=provider,
            dependency_results={
                i: AgentResult(
                    task_id=i,
                    agent_name="research_agent",
                    status=TaskStatus.COMPLETED,
                    summary=long_summary,
                )
                for i in (1, 2, 3, 4)
            },
        )

        with patch.object(research_agent, "conduct_research", return_value=_sample_report()) as mock_conduct:
            ResearchAgentAdapter().execute(task, context)

        focus = mock_conduct.call_args.kwargs["constraints"]["focus"]
        self.assertLess(len(focus), 900)
        self.assertIn("...", focus)

    def test_provider_routing_defaults_and_overrides(self):
        cases = [
            ("groq", "openai/gpt-oss-20b", {}, None, True, "openai/gpt-oss-20b", "ddgs"),
            ("ollama", "llama3.2", {}, None, True, "llama3.2", "ddgs"),
            (
                "gemini",
                "gemini-2.5-flash",
                {},
                None,
                False,
                research_agent.DEFAULT_RESEARCH_MODEL,
                "gemini_grounding",
            ),
            (
                "gemini",
                "gemini-2.5-flash",
                {"RESEARCH_SEARCH_BACKEND": "ddgs"},
                None,
                True,
                "gemini-2.5-flash",
                "ddgs",
            ),
            (
                "gemini",
                "gemini-2.5-flash",
                {"RESEARCH_SEARCH_BACKEND": "gemini_grounding", "GEMINI_RESEARCH_MODEL": "custom-gemini"},
                None,
                False,
                "custom-gemini",
                "gemini_grounding",
            ),
            ("gemini", "gemini-2.5-flash", {}, "ddgs", True, "gemini-2.5-flash", "ddgs"),
        ]

        for provider_name, model, env, backend_override, expected_web, expected_model, expected_label in cases:
            with self.subTest(provider=provider_name, env=env, backend=backend_override):
                provider = _FakeProvider(provider_name, model)
                context = ExecutionContext(provider=provider, search_backend=backend_override)
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k not in {"RESEARCH_SEARCH_BACKEND", "GEMINI_RESEARCH_MODEL"}
                }
                clean_env.update(env)
                with (
                    patch.dict(os.environ, clean_env, clear=True),
                    patch.object(research_agent, "conduct_research", return_value=_sample_report()) as mock_conduct,
                ):
                    result = ResearchAgentAdapter().execute(_sample_task(), context)

                self.assertEqual(result.status, TaskStatus.COMPLETED)
                kwargs = mock_conduct.call_args.kwargs
                self.assertIs(kwargs["use_web_search"], expected_web)
                self.assertEqual(kwargs["model"], expected_model)
                self.assertEqual(result.metadata["search_backend"], expected_label)

    def test_groq_never_called_without_use_web_search_true(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")

        with patch.object(research_agent, "conduct_research") as mock_conduct:
            res_explicit = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider, use_web_search=False),
            )
            with patch.dict(os.environ, {"RESEARCH_SEARCH_BACKEND": "gemini_grounding"}):
                res_env = ResearchAgentAdapter().execute(
                    _sample_task(),
                    ExecutionContext(provider=provider),
                )

        mock_conduct.assert_not_called()
        self.assertEqual(provider.calls, [])
        self.assertEqual(res_explicit.status, TaskStatus.FAILED)
        self.assertEqual(res_env.status, TaskStatus.FAILED)
        self.assertIn("use_web_search=True", res_explicit.error or "")

    @unittest.skipUnless(
        HAS_REAL_RESEARCH_AGENT,
        "research_agent optional dependencies (e.g. beautifulsoup4/httpx) are not installed.",
    )
    def test_gemini_grounding_path_end_to_end_with_mock_provider(self):
        grounded_raw = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    grounding_metadata=SimpleNamespace(
                        grounding_chunks=[
                            SimpleNamespace(
                                web=SimpleNamespace(
                                    uri="https://example.org/grounded-source",
                                    title="Grounded Source",
                                    domain="example.org",
                                    published_date="2025-05-01",
                                )
                            )
                        ],
                        web_search_queries=["lfp nmc bus"],
                    )
                )
            ]
        )
        analysis_json = json.dumps(
            {
                "topic": "Research LFP vs NMC battery adoption in municipal electric buses.",
                "objective": "Compare LFP and NMC.",
                "status": "completed",
                "summary": "LFP is safer and lasts longer.",
                "key_findings": [
                    {
                        "finding": "Longer cycle life",
                        "explanation": "Supported by grounded source.",
                        "source_ids": ["source_1"],
                    }
                ],
                "detailed_report": "Grounded synthesis report.",
                "limitations": [],
                "conclusion": "LFP fits transit buses well.",
            }
        )
        provider = _FakeProvider(
            "gemini",
            "gemini-2.5-flash",
            responses=[
                LLMResponse(
                    text="Grounded notes from search.",
                    provider="gemini",
                    model=research_agent.DEFAULT_RESEARCH_MODEL,
                    raw=grounded_raw,
                ),
                LLMResponse(
                    text=analysis_json,
                    provider="gemini",
                    model=research_agent.DEFAULT_RESEARCH_MODEL,
                ),
            ],
        )

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"RESEARCH_SEARCH_BACKEND", "GEMINI_RESEARCH_MODEL"}
        }
        with patch.dict(os.environ, clean_env, clear=True):
            result = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider),
            )

        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(len(provider.calls), 2)
        self.assertTrue(provider.calls[0]["kwargs"].get("google_search"))
        self.assertFalse(provider.calls[0]["kwargs"].get("json_mode"))
        self.assertTrue(provider.calls[1]["kwargs"].get("json_mode"))
        self.assertEqual(result.source_urls, ["https://example.org/grounded-source"])
        self.assertEqual(result.output["detailed_report"], "Grounded synthesis report.")

    def test_insufficient_sources_maps_to_partial(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        partial_report = _sample_report(
            status="insufficient_sources",
            summary="No verifiable sources returned.",
            sources=[],
            key_findings=[],
            detailed_report="",
        )
        with patch.object(research_agent, "conduct_research", return_value=partial_report):
            result = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider),
            )

        self.assertEqual(result.status, TaskStatus.PARTIAL)
        self.assertTrue(result.is_usable)
        self.assertEqual(result.output, partial_report)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.source_urls, [])

    def test_research_error_and_value_error_map_to_failed_without_leaking_secrets(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        with patch.object(
            research_agent,
            "conduct_research",
            side_effect=research_agent.ResearchError("Auth failed with key gsk_1234567890abcdef"),
        ):
            res_err = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider),
            )

        self.assertEqual(res_err.status, TaskStatus.FAILED)
        self.assertFalse(res_err.is_usable)
        self.assertNotIn("gsk_1234567890abcdef", res_err.error or "")
        self.assertIn("[REDACTED_KEY]", res_err.error or "")

        with patch.object(
            research_agent,
            "conduct_research",
            side_effect=ValueError("Invalid topic with api_key=supersecretvalue"),
        ):
            res_val = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider),
            )

        self.assertEqual(res_val.status, TaskStatus.FAILED)
        self.assertNotIn("supersecretvalue", res_val.error or "")
        self.assertIn("[REDACTED]", res_val.error or "")

    def test_missing_description_or_provider_fails_without_calling_research(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        with patch.object(research_agent, "conduct_research") as mock_conduct:
            no_desc = ResearchAgentAdapter().execute(
                _sample_task(description="   "),
                ExecutionContext(provider=provider),
            )
            no_provider = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=None),
            )

        mock_conduct.assert_not_called()
        self.assertEqual(no_desc.status, TaskStatus.FAILED)
        self.assertEqual(no_provider.status, TaskStatus.FAILED)

    def test_unexpected_runtime_error_maps_to_failed_without_leaking_secrets(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        with patch.object(
            research_agent,
            "conduct_research",
            side_effect=RuntimeError("Upstream crash with token sk-supersecret987654"),
        ):
            result = ResearchAgentAdapter().execute(
                _sample_task(),
                ExecutionContext(provider=provider),
            )

        self.assertEqual(result.status, TaskStatus.FAILED)
        self.assertFalse(result.is_usable)
        self.assertIn("RuntimeError", result.error or "")
        self.assertNotIn("sk-supersecret987654", result.error or "")
        self.assertIn("[REDACTED_KEY]", result.error or "")
        self.assertNotIn("Traceback", result.error or "")
        self.assertEqual(result.metadata["provider"], "groq")
        self.assertEqual(result.metadata["model"], "openai/gpt-oss-20b")
        self.assertTrue(result.metadata["use_web_search"])
        self.assertEqual(result.metadata["search_backend"], "ddgs")

    def test_malformed_sources_field_returns_failed_and_preserves_report(self):
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        malformed_cases = (
            "not-a-list",
            {"url": "https://example.org"},
            [{"source_id": "source_1", "url": "https://example.org"}, "bad-entry"],
            [123],
        )
        for bad_sources in malformed_cases:
            with self.subTest(sources=bad_sources):
                bad_report = _sample_report(sources=bad_sources)
                with patch.object(research_agent, "conduct_research", return_value=bad_report):
                    result = ResearchAgentAdapter().execute(
                        _sample_task(),
                        ExecutionContext(provider=provider),
                    )
                self.assertEqual(result.status, TaskStatus.FAILED)
                self.assertFalse(result.is_usable)
                self.assertEqual(result.output, bad_report)
                self.assertIn("sources", result.error or "")

    def test_sanitize_error_message_redacts_common_patterns(self):
        raw = "Bearer abcDEF1234567890 sk-abcdefgh123456 AIzaSyAbCdEfGhIjKlMnOp"
        cleaned = sanitize_error_message(raw)
        self.assertNotIn("abcDEF1234567890", cleaned)
        self.assertNotIn("sk-abcdefgh123456", cleaned)
        self.assertNotIn("AIzaSyAbCdEfGhIjKlMnOp", cleaned)


class TestAgentRegistry(unittest.TestCase):
    def setUp(self):
        if not HAS_REAL_RESEARCH_AGENT:
            patcher = patch.dict(sys.modules, {"research_agent": research_agent})
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_default_registry_contains_research_and_general_agents(self):
        registry = create_default_registry()
        self.assertEqual(registry.list_agents(), ["general_agent", "research_agent"])
        self.assertTrue(registry.is_supported("research_agent"))
        self.assertTrue(registry.is_supported("  RESEARCH_AGENT "))
        self.assertTrue(registry.is_supported("general_agent"))
        self.assertTrue(registry.is_supported("  GENERAL_AGENT "))
        self.assertFalse(registry.is_supported("unknown_agent"))

    def test_all_planner_agent_labels_route_explicitly(self):
        registry = create_default_registry()
        report = _sample_report()

        # Research label routes exclusively to ResearchAgentAdapter.
        with patch.object(research_agent, "conduct_research", return_value=report) as mock_conduct:
            res_provider = _FakeProvider("groq", "openai/gpt-oss-20b")
            result = registry.dispatch(
                _sample_task(suggested_agent="research_agent"),
                ExecutionContext(provider=res_provider),
            )
        mock_conduct.assert_called_once()
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.agent_name, "research_agent")

        # Non-research planner labels route to GeneralTaskAgent.
        general_labels = (
            "planner_agent",
            "analysis_agent",
            "execution_agent",
            "document_agent",
            "review_agent",
            "general_agent",
        )
        for label in general_labels:
            with self.subTest(label=label):
                provider = _FakeProvider(
                    "groq",
                    "openai/gpt-oss-20b",
                    responses=[
                        LLMResponse(
                            text=f"Completed {label}.",
                            provider="groq",
                            model="openai/gpt-oss-20b",
                        )
                    ],
                )
                with patch.object(research_agent, "conduct_research") as mock_conduct:
                    result = registry.dispatch(
                        _sample_task(suggested_agent=label),
                        ExecutionContext(provider=provider),
                    )
                mock_conduct.assert_not_called()
                self.assertEqual(len(provider.calls), 1)
                self.assertEqual(result.status, TaskStatus.COMPLETED)
                self.assertEqual(result.agent_name, "general_agent")

    def test_dispatch_routes_general_task(self):
        registry = create_default_registry()
        provider = _FakeProvider(
            "groq",
            "openai/gpt-oss-20b",
            responses=[
                LLMResponse(
                    text="Concise executive brief.",
                    provider="groq",
                    model="openai/gpt-oss-20b",
                )
            ],
        )

        with patch.object(research_agent, "conduct_research") as mock_conduct:
            result = registry.dispatch(
                _sample_task(suggested_agent="general_agent"),
                ExecutionContext(provider=provider),
            )

        mock_conduct.assert_not_called()
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.agent_name, "general_agent")
        self.assertEqual(result.output["content"], "Concise executive brief.")

    def test_dispatch_routes_research_task(self):
        registry = create_default_registry()
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        report = _sample_report()

        with patch.object(research_agent, "conduct_research", return_value=report) as mock_conduct:
            result = registry.dispatch(_sample_task(), ExecutionContext(provider=provider))

        mock_conduct.assert_called_once()
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.agent_name, "research_agent")
        self.assertEqual(result.output, report)

    def test_unknown_and_unsupported_agents_fail_without_llm_call(self):
        registry = create_default_registry()
        provider = _FakeProvider("groq", "openai/gpt-oss-20b")
        context = ExecutionContext(provider=provider)

        with patch.object(research_agent, "conduct_research") as mock_conduct:
            for agent_name in ("unknown_agent", "billing_agent", "code_agent", "", None):
                with self.subTest(agent=agent_name):
                    result = registry.dispatch(
                        _sample_task(suggested_agent=agent_name),
                        context,
                    )
                    self.assertEqual(result.status, TaskStatus.FAILED)
                    self.assertIsNotNone(result.error)

        mock_conduct.assert_not_called()
        self.assertEqual(provider.calls, [])

    def test_registry_allows_registering_future_agents_and_rejects_duplicates(self):
        class _DummyAgent:
            name = "custom_agent"

            def execute(self, task: dict, context: ExecutionContext) -> AgentResult:
                return AgentResult(
                    task_id=task["task_id"],
                    agent_name=self.name,
                    status=TaskStatus.COMPLETED,
                    summary="done",
                )

        registry = AgentRegistry()
        dummy = _DummyAgent()
        registry.register(dummy)
        with self.assertRaises(ValueError):
            registry.register(dummy)
        registry.register(dummy, overwrite=True)

        result = registry.dispatch(
            _sample_task(suggested_agent="custom_agent"),
            ExecutionContext(),
        )
        self.assertEqual(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.agent_name, "custom_agent")


if __name__ == "__main__":
    unittest.main()
