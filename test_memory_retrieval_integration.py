"""Offline unit and integration tests for Milestone 5.4: Selective Retrieval & Context Injection."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import planner
import research_agent
from execution import DenyAllApprovalHandler, ExecutionPolicy
from llm.base import BaseLLMProvider, LLMResponse
from memory import (
    ConsentStatus,
    MEMORY_CONTEXT_END,
    MEMORY_CONTEXT_START,
    MemoryCategory,
    MemoryPolicy,
    MemoryProvenance,
    MemoryRecord,
    MemoryRetriever,
    MemoryService,
    MemoryStorageError,
    MemoryStore,
)
from orchestration.agents import (
    AgentResult,
    ExecutionContext,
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
            raise AssertionError("Unexpected extra LLM call.")
        return self._responses.pop(0)


class TestMemoryRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.store = MemoryStore(workspace_root=self.root)
        self.addCleanup(self.store.close)
        self.retriever = MemoryRetriever(self.store)

    def test_relevance_recency_importance_and_bounds(self) -> None:
        now = datetime.now(timezone.utc)
        old_ts = (now - timedelta(days=90)).isoformat()
        new_ts = now.isoformat()

        self.store.add(
            MemoryRecord(
                content="Old Python note with low importance.",
                category=MemoryCategory.PROJECT_FACT,
                provenance=MemoryProvenance.SYSTEM_DERIVED,
                consent=ConsentStatus.EXPLICIT,
                importance=0.1,
                created_at=old_ts,
                updated_at=old_ts,
            )
        )
        best = self.store.add(
            MemoryRecord(
                content="Recent Python calculator pattern with exact stdout 391.",
                category=MemoryCategory.TASK_OUTCOME,
                provenance=MemoryProvenance.TASK_VERIFIED,
                consent=ConsentStatus.EXPLICIT,
                tags=("python", "calculator"),
                importance=0.95,
                created_at=new_ts,
                updated_at=new_ts,
            )
        )
        self.store.add(
            MemoryRecord(
                content="Unrelated gardening tip about tomatoes.",
                category=MemoryCategory.USER_FACT,
                provenance=MemoryProvenance.USER_EXPLICIT,
                consent=ConsentStatus.EXPLICIT,
            )
        )

        hits = self.retriever.retrieve("Python calculator", limit=2, now=now)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0].record.record_id, best.record_id)

        # Strict character budget & untrusted delimiter formatting
        ctx = self.retriever.format_context(hits, max_chars=320)
        self.assertIn(MEMORY_CONTEXT_START, ctx)
        self.assertIn(MEMORY_CONTEXT_END, ctx)
        self.assertLessEqual(len(ctx), 320)

    def test_handles_empty_queries_and_storage_errors_safely(self) -> None:
        self.assertEqual(self.retriever.retrieve(""), [])
        self.assertEqual(self.retriever.retrieve("   "), [])
        with patch.object(self.store, "search", side_effect=MemoryStorageError("db locked")):
            self.assertEqual(self.retriever.retrieve("python"), [])

    def test_malformed_candidates_and_colliding_none_ids_handled_safely(self) -> None:
        from memory.types import MemorySearchResult

        rec_a = MemoryRecord(content="First note", record_id=None)
        rec_b = MemoryRecord(content="Second note", record_id=None)
        rec_c = MemoryRecord(content="Third note", record_id=5)
        mixed_candidates = [
            "not-a-search-result",
            None,
            {"record": "malformed"},
            MemorySearchResult(record=rec_a, rank=-2.5),
            MemorySearchResult(record=rec_b, rank=-0.5),
            MemorySearchResult(record=rec_c, rank=-1.5),
        ]
        with patch.object(self.store, "search", return_value=mixed_candidates):
            hits = self.retriever.retrieve("note", limit=3)

        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0].record.content, "First note")
        self.assertEqual(hits[1].record.content, "Third note")
        self.assertEqual(hits[2].record.content, "Second note")


class TestMemoryServiceAndOutcomeRecording(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_verified_outcome_recording_respects_policy_and_verification(self) -> None:
        # Default policy has auto_capture_permanent=False -> OPT_IN is skipped
        service_default = MemoryService(workspace_root=self.root)
        self.addCleanup(service_default.close)

        verified_res = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Created calculator.py and verified 391.",
            output={
                "verification": {
                    "verified": True,
                    "checks": [{"type": "file_exists", "path": "calculator.py", "passed": True}],
                }
            },
            metadata={"verified": True},
        )
        self.assertIsNone(
            service_default.record_verified_outcome("Create calculator", verified_res)
        )

        # Explicit consent records verified completed outcome
        saved = service_default.record_verified_outcome(
            "Create calculator",
            verified_res,
            consent=ConsentStatus.EXPLICIT,
            tags=("calculator",),
        )
        self.assertIsNotNone(saved)
        self.assertEqual(saved.provenance, MemoryProvenance.TASK_VERIFIED)
        self.assertEqual(saved.category, MemoryCategory.TASK_OUTCOME)

        # Unverified or failed execution outcomes must NEVER become trusted permanent memories
        unverified_res = AgentResult(
            task_id=2,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Unverified claim",
            metadata={"verified": False},
        )
        failed_res = AgentResult(
            task_id=3,
            agent_name="execution_agent",
            status=TaskStatus.FAILED,
            summary="Failed task",
            metadata={"verified": False},
        )
        self.assertIsNone(
            service_default.record_verified_outcome(
                "Unverified goal", unverified_res, consent=ConsentStatus.EXPLICIT
            )
        )
        self.assertIsNone(
            service_default.record_verified_outcome(
                "Failed goal", failed_res, consent=ConsentStatus.EXPLICIT
            )
        )

        # Opt-in policy enabled records verified outcome automatically
        opt_in_store = MemoryStore(
            workspace_root=self.root,
            policy=MemoryPolicy(auto_capture_permanent=True),
        )
        self.addCleanup(opt_in_store.close)
        opt_in_service = MemoryService(
            store=opt_in_store,
            policy=opt_in_store.policy,
        )
        auto_saved = opt_in_service.record_verified_outcome(
            "Auto goal", verified_res, consent=ConsentStatus.OPT_IN
        )
        self.assertIsNotNone(auto_saved)

    def test_non_execution_agents_receive_system_derived_provenance_and_policy_conflict_fails(self) -> None:
        service = MemoryService(workspace_root=self.root)
        self.addCleanup(service.close)

        general_res = AgentResult(
            task_id=1,
            agent_name="general_agent",
            status=TaskStatus.COMPLETED,
            summary="Drafted an outline.",
        )
        research_res = AgentResult(
            task_id=2,
            agent_name="research_agent",
            status=TaskStatus.COMPLETED,
            summary="Summarized web sources.",
        )
        saved_gen = service.record_verified_outcome(
            "Draft outline", general_res, consent=ConsentStatus.EXPLICIT
        )
        saved_res = service.record_verified_outcome(
            "Research topic", research_res, consent=ConsentStatus.EXPLICIT
        )
        self.assertIsNotNone(saved_gen)
        self.assertIsNotNone(saved_res)
        self.assertIs(saved_gen.provenance, MemoryProvenance.SYSTEM_DERIVED)
        self.assertIs(saved_res.provenance, MemoryProvenance.SYSTEM_DERIVED)

        # Conflicting service/store policy must raise ValueError instead of silently diverging
        with self.assertRaises(ValueError):
            MemoryService(
                store=service.store,
                policy=MemoryPolicy(auto_capture_permanent=True),
            )

    def test_store_policy_cannot_be_bypassed_or_mutated(self) -> None:
        from memory import MemoryPrivacyError

        strict_store = MemoryStore(
            workspace_root=self.root,
            policy=MemoryPolicy(auto_capture_permanent=False, allow_untrusted_permanent=False),
        )
        self.addCleanup(strict_store.close)

        # Policy attribute is read-only
        with self.assertRaises(AttributeError):
            strict_store.policy = MemoryPolicy(auto_capture_permanent=True)  # type: ignore[misc]

        # Calling add() with a policy kwarg is rejected (no bypass)
        with self.assertRaises(TypeError):
            strict_store.add(  # type: ignore[call-arg]
                MemoryRecord(content="Bypass", consent=ConsentStatus.OPT_IN),
                policy=MemoryPolicy(auto_capture_permanent=True),
            )

        # Store still enforces strict policy
        with self.assertRaises(MemoryPrivacyError):
            strict_store.add(MemoryRecord(content="Auto", consent=ConsentStatus.OPT_IN))

    def test_strict_task_verified_provenance_rules(self) -> None:
        from orchestration.orchestrator import ExecutionResult

        service = MemoryService(workspace_root=self.root)
        self.addCleanup(service.close)

        # 1. Execution outcome with metadata verified=True but MISSING output.verification -> rejected
        missing_out = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="No output verification",
            metadata={"verified": True},
        )
        self.assertIsNone(
            service.record_verified_outcome("G1", missing_out, consent=ConsentStatus.EXPLICIT)
        )

        # 2. Execution outcome with empty or failing checks -> rejected
        empty_checks = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Empty checks",
            output={"verification": {"verified": True, "checks": []}},
            metadata={"verified": True},
        )
        failed_checks = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Failed check",
            output={"verification": {"verified": True, "checks": [{"type": "file_exists", "passed": False}]}},
            metadata={"verified": True},
        )
        self.assertIsNone(
            service.record_verified_outcome("G2", empty_checks, consent=ConsentStatus.EXPLICIT)
        )
        self.assertIsNone(
            service.record_verified_outcome("G3", failed_checks, consent=ConsentStatus.EXPLICIT)
        )

        # 3. Non-execution agents claiming metadata["verified"] = True -> downgraded to SYSTEM_DERIVED
        for agent_name in ("general_agent", "research_agent", "custom_plugin_agent"):
            spoofed = AgentResult(
                task_id=1,
                agent_name=agent_name,
                status=TaskStatus.COMPLETED,
                summary="Claimed verified",
                metadata={"verified": True},
            )
            saved = service.record_verified_outcome(
                f"Goal {agent_name}", spoofed, consent=ConsentStatus.EXPLICIT
            )
            self.assertIsNotNone(saved)
            self.assertIs(saved.provenance, MemoryProvenance.SYSTEM_DERIVED)

        # 4. Orchestrator result: mixed verified execution + general task -> SYSTEM_DERIVED
        verified_exec = AgentResult(
            task_id=1,
            agent_name="execution_agent",
            status=TaskStatus.COMPLETED,
            summary="Verified step",
            output={"verification": {"verified": True, "checks": [{"type": "file_exists", "passed": True}]}},
            metadata={"verified": True},
        )
        gen_task = AgentResult(
            task_id=2,
            agent_name="general_agent",
            status=TaskStatus.COMPLETED,
            summary="Summary",
        )
        mixed_orch = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="Mixed",
            task_results={1: verified_exec, 2: gen_task},
            completed_count=2,
        )
        saved_mixed = service.record_verified_outcome(
            "Mixed", mixed_orch, consent=ConsentStatus.EXPLICIT
        )
        self.assertIsNotNone(saved_mixed)
        self.assertIs(saved_mixed.provenance, MemoryProvenance.SYSTEM_DERIVED)

        # 5. Orchestrator result with ALL children verified execution_agent -> TASK_VERIFIED
        all_exec_orch = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="All verified",
            task_results={1: verified_exec},
            completed_count=1,
        )
        saved_exec = service.record_verified_outcome(
            "All verified", all_exec_orch, consent=ConsentStatus.EXPLICIT
        )
        self.assertIsNotNone(saved_exec)
        self.assertIs(saved_exec.provenance, MemoryProvenance.TASK_VERIFIED)

        # 6. Orchestrator result with an unverified execution child -> rejected (None)
        unverified_orch = ExecutionResult(
            status=TaskStatus.COMPLETED,
            goal="Unverified child",
            task_results={1: missing_out},
            completed_count=1,
        )
        self.assertIsNone(
            service.record_verified_outcome(
                "Unverified child", unverified_orch, consent=ConsentStatus.EXPLICIT
            )
        )


class TestPlannerAndOrchestratorMemoryIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def test_planner_works_with_and_without_memory_context(self) -> None:
        sample_plan = {
            "goal": "Create report",
            "complexity": "simple",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Draft report",
                    "description": "Draft a concise summary.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Summary drafted.",
                    "suggested_agent": "analysis_agent",
                }
            ],
        }
        provider = _FakeProvider(
            [
                LLMResponse(text=json.dumps(sample_plan), provider="fake", model="fake-model"),
                LLMResponse(text=json.dumps(sample_plan), provider="fake", model="fake-model"),
            ]
        )

        p1 = planner.create_plan(provider, "fake-model", "Create report")
        p2 = planner.create_plan(
            provider,
            "fake-model",
            "Create report",
            memory_context="[RECALLED HISTORICAL CONTEXT] User prefers bullet points. gsk_secret_1234567890",
        )
        self.assertEqual(p1["goal"], "Create report")
        self.assertEqual(p2["goal"], "Create report")
        self.assertNotIn("Recalled historical context", provider.calls[0]["prompt"])
        self.assertIn("Recalled historical context", provider.calls[1]["prompt"])
        self.assertIn("User prefers bullet points.", provider.calls[1]["prompt"])
        self.assertNotIn("gsk_secret_1234567890", provider.calls[1]["prompt"])

    def test_orchestrator_propagates_memory_to_all_agents_without_bypassing_approval(self) -> None:
        policy = ExecutionPolicy(workspace_root=self.root)
        provider = _FakeProvider(
            [
                LLMResponse(text="Analysis complete.", provider="fake", model="fake-model"),
                LLMResponse(
                    text=json.dumps(
                        {
                            "status": "continue",
                            "action": {"tool": "write_file", "args": {"path": "x.txt", "content": "hi"}},
                        }
                    ),
                    provider="fake",
                    model="fake-model",
                ),
            ]
        )
        research_report = {
            "topic": "Research topic.",
            "objective": "Obj",
            "status": "completed",
            "summary": "Research done.",
            "key_findings": [],
            "detailed_report": "Report.",
            "limitations": [],
            "conclusion": "Done.",
            "sources": [],
            "search_queries": ["topic"],
        }
        plan = {
            "goal": "Multi-agent memory test",
            "complexity": "moderate",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Research",
                    "description": "Research topic.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Notes.",
                    "suggested_agent": "research_agent",
                },
                {
                    "task_id": 2,
                    "title": "Analyze",
                    "description": "Analyze notes.",
                    "priority": "medium",
                    "dependencies": [1],
                    "expected_outcome": "Analysis.",
                    "suggested_agent": "analysis_agent",
                },
                {
                    "task_id": 3,
                    "title": "Execute",
                    "description": "Write x.txt.",
                    "priority": "low",
                    "dependencies": [2],
                    "expected_outcome": "x.txt exists.",
                    "suggested_agent": "execution_agent",
                },
            ],
        }
        registry = create_default_registry(enable_execution=True)
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        ctx = ExecutionContext(
            provider=provider,
            workspace_root=self.root,
            execution_policy=policy,
            approval_handler=DenyAllApprovalHandler(),
            memory_context="[RECALLED HISTORICAL CONTEXT] Prefer UTF-8 text files.",
        )

        with patch.object(research_agent, "conduct_research", return_value=research_report) as mock_res:
            result = orchestrator.run(plan, context=ctx)

        # ResearchAgentAdapter received memory_context in focus constraint
        self.assertIn("Prefer UTF-8 text files.", mock_res.call_args.kwargs["constraints"]["focus"])
        # GeneralTaskAgent received memory_context in prompt
        self.assertIn("Prefer UTF-8 text files.", provider.calls[0]["prompt"])
        # ExecutionAgent received memory_context in prompt, yet DenyAllApprovalHandler STILL blocked write_file!
        self.assertIn("Prefer UTF-8 text files.", provider.calls[1]["prompt"])
        self.assertIs(result.task_results[1].status, TaskStatus.COMPLETED)
        self.assertIs(result.task_results[2].status, TaskStatus.COMPLETED)
        self.assertIs(result.task_results[3].status, TaskStatus.FAILED)
        self.assertEqual(result.task_results[3].metadata["terminal_reason"], "approval_denied")
        self.assertFalse((self.root / "x.txt").exists())


if __name__ == "__main__":
    unittest.main()
