"""Offline unit tests for the Orchestrator foundation and sequential execution loop."""

from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

import research_agent
from llm.base import BaseLLMProvider, LLMResponse
from orchestration.agents import (
    AgentRegistry,
    AgentResult,
    ExecutionContext,
    create_default_registry,
)
from orchestration.orchestrator import ExecutionResult, Orchestrator, OrchestratorError
from orchestration.scheduler import Scheduler
from orchestration.types import TaskStatus


class _StubAgent:
    """Offline test agent with configurable per-task outcomes and call recording."""

    def __init__(self, name: str, handler) -> None:
        self.name = name
        self._handler = handler
        self.calls: list[tuple[int, dict[int, AgentResult]]] = []

    def execute(self, task: dict, context: ExecutionContext) -> AgentResult:
        self.calls.append((task["task_id"], dict(context.dependency_results)))
        return self._handler(task, context)


def _task(
    task_id: int,
    *,
    priority: str = "medium",
    dependencies: list[int] | None = None,
    suggested_agent: str = "stub_agent",
    title: str | None = None,
) -> dict:
    return {
        "task_id": task_id,
        "title": title or f"Task {task_id}",
        "description": f"Execute task {task_id}.",
        "priority": priority,
        "dependencies": list(dependencies or []),
        "expected_outcome": f"Outcome for task {task_id}.",
        "suggested_agent": suggested_agent,
    }


def _plan(tasks: list[dict], **overrides) -> dict:
    plan = {
        "goal": "Compare solar and wind storage options",
        "complexity": "moderate",
        "status": "planned",
        "tasks": tasks,
    }
    plan.update(overrides)
    return plan


class TestOrchestratorFoundation(unittest.TestCase):
    def test_initialization_and_dependency_injection(self):
        plan = _plan([_task(1)])
        scheduler = Scheduler(plan["tasks"])
        registry = create_default_registry()

        orchestrator = Orchestrator(scheduler=scheduler, registry=registry)

        self.assertIs(orchestrator.scheduler, scheduler)
        self.assertIs(orchestrator.registry, registry)
        self.assertIsNone(orchestrator.plan)
        self.assertEqual(orchestrator.goal, "")
        self.assertIs(orchestrator.status, TaskStatus.PENDING)
        self.assertEqual(orchestrator.task_results, {})

    def test_invalid_dependencies_raise_type_error(self):
        scheduler = Scheduler([_task(1)])
        registry = AgentRegistry()

        with self.assertRaises(TypeError):
            Orchestrator(scheduler="not-a-scheduler", registry=registry)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Orchestrator(scheduler=scheduler, registry="not-a-registry")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Orchestrator(scheduler=None, registry=None)  # type: ignore[arg-type]

        orchestrator = Orchestrator(scheduler=scheduler, registry=registry)
        with self.assertRaises(TypeError):
            orchestrator.run(_plan([_task(1)]), context="bad-context")  # type: ignore[arg-type]

    def test_invalid_plan_inputs_raise_orchestrator_error(self):
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=AgentRegistry())

        bad_plans = [
            "not-a-dict",
            {"goal": "", "status": "planned", "tasks": []},
            {"goal": "Valid goal", "status": "unknown", "tasks": []},
            {"goal": "Valid goal", "status": "planned", "tasks": "not-a-list"},
        ]
        for bad_plan in bad_plans:
            with self.subTest(plan=bad_plan):
                with self.assertRaises(OrchestratorError):
                    orchestrator.run(bad_plan)  # type: ignore[arg-type]

    def test_needs_clarification_plan_sets_pending_status(self):
        plan = {
            "goal": "Plan a trip",
            "complexity": "simple",
            "status": "needs_clarification",
            "clarification_question": "Where would you like to travel?",
            "tasks": [],
        }
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=AgentRegistry())
        result = orchestrator.run(plan)

        self.assertIs(result.status, TaskStatus.PENDING)
        self.assertEqual(result.metadata["plan_status"], "needs_clarification")
        self.assertEqual(result.metadata["clarification_question"], "Where would you like to travel?")
        self.assertEqual(result.metadata["task_count"], 0)
        self.assertEqual(result.metadata["execution_order"], [])

    def test_input_plan_and_internal_state_are_not_mutated(self):
        plan = _plan([_task(1), _task(2, dependencies=[1])])
        original = copy.deepcopy(plan)
        registry = AgentRegistry()
        registry.register(
            _StubAgent(
                "stub_agent",
                lambda task, _ctx: AgentResult(
                    task_id=task["task_id"],
                    agent_name="stub_agent",
                    status=TaskStatus.COMPLETED,
                    summary=f"done {task['task_id']}",
                ),
            )
        )
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)

        result = orchestrator.run(plan)
        self.assertEqual(plan, original)

        plan["goal"] = "Changed by caller"
        plan["tasks"][0]["title"] = "Mutated task"
        self.assertEqual(orchestrator.goal, original["goal"])
        self.assertEqual(orchestrator.plan["tasks"][0]["title"], original["tasks"][0]["title"])

        result.metadata["task_count"] = 999
        copied_plan = orchestrator.plan
        copied_plan["goal"] = "Mutated copy"
        self.assertEqual(orchestrator.build_result().metadata["task_count"], 2)
        self.assertEqual(orchestrator.goal, original["goal"])


class TestOrchestratorExecutionLoop(unittest.TestCase):
    def _make_orchestrator(self, handler) -> tuple[Orchestrator, _StubAgent]:
        agent = _StubAgent("stub_agent", handler)
        registry = AgentRegistry()
        registry.register(agent)
        return Orchestrator(scheduler=Scheduler([]), registry=registry), agent

    def test_single_task_executes_and_completes(self):
        orchestrator, agent = self._make_orchestrator(
            lambda task, _ctx: AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary="Task 1 complete.",
            )
        )
        result = orchestrator.run(_plan([_task(1, priority="high")]), context=ExecutionContext())

        self.assertIsInstance(result, ExecutionResult)
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.completed_count, 1)
        self.assertEqual(result.partial_count, 0)
        self.assertEqual(result.failed_count, 0)
        self.assertEqual(result.blocked_count, 0)
        self.assertEqual(result.metadata["execution_order"], [1])
        self.assertTrue(result.metadata["execution_loop_implemented"])
        self.assertEqual(result.task_results[1].summary, "Task 1 complete.")
        self.assertEqual(len(agent.calls), 1)

    def test_multiple_sequential_tasks_respect_priority_and_dependencies(self):
        orchestrator, agent = self._make_orchestrator(
            lambda task, _ctx: AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary=f"Summary {task['task_id']}",
            )
        )
        plan = _plan(
            [
                _task(1, priority="low"),
                _task(2, priority="high", dependencies=[1]),
                _task(3, priority="medium"),
                _task(4, priority="high", dependencies=[2, 3]),
            ]
        )

        result = orchestrator.run(plan)

        # Ready initially: task 3 (medium), task 1 (low).
        # After task 3: task 1 (low).
        # After task 1: task 2 (high).
        # After task 2: task 4 (high).
        self.assertEqual(result.metadata["execution_order"], [3, 1, 2, 4])
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.completed_count, 4)

        calls_by_task = {task_id: deps for task_id, deps in agent.calls}
        self.assertEqual(calls_by_task[1], {})
        self.assertEqual(calls_by_task[3], {})
        self.assertEqual(list(calls_by_task[2]), [1])
        self.assertEqual(calls_by_task[2][1].summary, "Summary 1")
        self.assertEqual(sorted(calls_by_task[4]), [2, 3])
        self.assertEqual(calls_by_task[4][2].summary, "Summary 2")
        self.assertEqual(calls_by_task[4][3].summary, "Summary 3")

    def test_partial_task_result_is_usable_by_dependents(self):
        def handler(task: dict, _ctx: ExecutionContext) -> AgentResult:
            status = TaskStatus.PARTIAL if task["task_id"] == 1 else TaskStatus.COMPLETED
            return AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=status,
                summary=f"Status {status.value} for {task['task_id']}",
            )

        orchestrator, agent = self._make_orchestrator(handler)
        result = orchestrator.run(_plan([_task(1), _task(2, dependencies=[1])]))

        self.assertIs(result.status, TaskStatus.PARTIAL)
        self.assertEqual(result.completed_count, 1)
        self.assertEqual(result.partial_count, 1)
        self.assertEqual(result.failed_count, 0)
        self.assertEqual(result.blocked_count, 0)
        calls_by_task = {task_id: deps for task_id, deps in agent.calls}
        self.assertEqual(calls_by_task[2][1].status, TaskStatus.PARTIAL)

    def test_failed_task_blocks_dependents_while_independent_tasks_continue(self):
        def handler(task: dict, _ctx: ExecutionContext) -> AgentResult:
            if task["task_id"] == 1:
                return AgentResult(
                    task_id=1,
                    agent_name="stub_agent",
                    status=TaskStatus.FAILED,
                    error="Search failed",
                )
            return AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary=f"Independent {task['task_id']} succeeded.",
            )

        orchestrator, _agent = self._make_orchestrator(handler)
        plan = _plan(
            [
                _task(1, priority="high"),
                _task(2, priority="high", dependencies=[1]),
                _task(3, priority="low", dependencies=[2]),
                _task(4, priority="medium"),
            ]
        )

        result = orchestrator.run(plan)

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.metadata["execution_order"], [1, 4])
        self.assertEqual(result.failed_count, 1)
        self.assertEqual(result.blocked_count, 2)
        self.assertEqual(result.completed_count, 1)
        self.assertNotIn(2, result.task_results)
        self.assertNotIn(3, result.task_results)
        self.assertEqual(result.task_results[4].status, TaskStatus.COMPLETED)

    def test_unsupported_agent_fails_task_and_blocks_dependents(self):
        orchestrator, _agent = self._make_orchestrator(
            lambda task, _ctx: AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary="ok",
            )
        )
        plan = _plan(
            [
                _task(1, suggested_agent="document_agent"),
                _task(2, dependencies=[1], suggested_agent="stub_agent"),
                _task(3, suggested_agent="stub_agent"),
            ]
        )

        result = orchestrator.run(plan)

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.failed_count, 1)
        self.assertEqual(result.blocked_count, 1)
        self.assertEqual(result.completed_count, 1)
        self.assertEqual(result.task_results[1].status, TaskStatus.FAILED)
        self.assertIn("document_agent", result.task_results[1].error or "")

    def test_unexpected_agent_exception_is_contained_and_sanitized(self):
        def handler(task: dict, _ctx: ExecutionContext) -> AgentResult:
            if task["task_id"] == 1:
                raise RuntimeError("Boom with secret gsk_1234567890abcdef")
            return AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary="Task 2 unaffected.",
            )

        orchestrator, _agent = self._make_orchestrator(handler)
        result = orchestrator.run(_plan([_task(1, priority="high"), _task(2, priority="low")]))

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.failed_count, 1)
        self.assertEqual(result.completed_count, 1)
        err = result.task_results[1].error or ""
        self.assertIn("RuntimeError", err)
        self.assertNotIn("gsk_1234567890abcdef", err)
        self.assertIn("[REDACTED_KEY]", err)
        self.assertNotIn("Traceback", err)

    def test_repeated_runs_do_not_reuse_stale_scheduler_state(self):
        calls = {"count": 0}

        def handler(task: dict, _ctx: ExecutionContext) -> AgentResult:
            calls["count"] += 1
            if calls["count"] == 1:
                return AgentResult(
                    task_id=task["task_id"],
                    agent_name="stub_agent",
                    status=TaskStatus.FAILED,
                    error="First run failed",
                )
            return AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary="Second run succeeded",
            )

        orchestrator, _agent = self._make_orchestrator(handler)
        plan = _plan([_task(1), _task(2, dependencies=[1])])

        first = orchestrator.run(plan)
        self.assertIs(first.status, TaskStatus.FAILED)
        self.assertEqual(first.failed_count, 1)
        self.assertEqual(first.blocked_count, 1)

        second = orchestrator.run(plan)
        self.assertIs(second.status, TaskStatus.COMPLETED)
        self.assertEqual(second.completed_count, 2)
        self.assertEqual(second.failed_count, 0)
        self.assertEqual(second.blocked_count, 0)

    def test_mismatched_task_id_fails_safely_and_keeps_scheduler_consistent(self):
        def handler(task: dict, _ctx: ExecutionContext) -> AgentResult:
            if task["task_id"] == 1:
                return AgentResult(
                    task_id=999,
                    agent_name="stub_agent",
                    status=TaskStatus.COMPLETED,
                    summary="wrong id",
                )
            return AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
                summary="ok",
            )

        orchestrator, _agent = self._make_orchestrator(handler)
        result = orchestrator.run(
            _plan([_task(1), _task(2, dependencies=[1]), _task(3)])
        )

        self.assertIs(result.status, TaskStatus.FAILED)
        self.assertEqual(result.task_results[1].task_id, 1)
        self.assertIs(result.task_results[1].status, TaskStatus.FAILED)
        self.assertIn("task_id mismatch", result.task_results[1].error or "")
        self.assertEqual(result.failed_count, 1)
        self.assertEqual(result.blocked_count, 1)
        self.assertEqual(result.completed_count, 1)
        scheduler_statuses = {t["task_id"]: t["status"] for t in orchestrator.scheduler.tasks}
        self.assertEqual(scheduler_statuses, {1: "failed", 2: "blocked", 3: "completed"})

    def test_invalid_or_non_terminal_agent_status_fails_consistently(self):
        for bad_status in (TaskStatus.PENDING, TaskStatus.READY, TaskStatus.RUNNING, TaskStatus.BLOCKED, "completed"):
            with self.subTest(bad_status=bad_status):
                orchestrator, _agent = self._make_orchestrator(
                    lambda task, _ctx, st=bad_status: AgentResult(
                        task_id=task["task_id"],
                        agent_name="stub_agent",
                        status=st,  # type: ignore[arg-type]
                    )
                )
                result = orchestrator.run(_plan([_task(1)]))

                self.assertIs(result.status, TaskStatus.FAILED)
                self.assertIs(result.task_results[1].status, TaskStatus.FAILED)
                self.assertIn("invalid status", result.task_results[1].error or "")
                self.assertEqual(result.failed_count, 1)
                scheduler_statuses = {t["task_id"]: t["status"] for t in orchestrator.scheduler.tasks}
                self.assertEqual(scheduler_statuses, {1: "failed"})

    def test_non_agent_result_return_value_fails_safely(self):
        for bad_return in ({"status": "completed"}, None):
            with self.subTest(bad_return=bad_return):
                orchestrator, _agent = self._make_orchestrator(
                    lambda _task, _ctx, ret=bad_return: ret
                )
                result = orchestrator.run(_plan([_task(1)]))

                self.assertIs(result.status, TaskStatus.FAILED)
                self.assertIs(result.task_results[1].status, TaskStatus.FAILED)
                self.assertIn("unexpected type", result.task_results[1].error or "")
                self.assertEqual(result.failed_count, 1)

    def test_empty_planned_plan_returns_pending_without_dispatching(self):
        orchestrator, agent = self._make_orchestrator(
            lambda task, _ctx: AgentResult(
                task_id=task["task_id"],
                agent_name="stub_agent",
                status=TaskStatus.COMPLETED,
            )
        )
        result = orchestrator.run(_plan([]))

        self.assertIs(result.status, TaskStatus.PENDING)
        self.assertEqual(result.task_results, {})
        self.assertEqual(result.completed_count, 0)
        self.assertEqual(result.partial_count, 0)
        self.assertEqual(result.failed_count, 0)
        self.assertEqual(result.blocked_count, 0)
        self.assertEqual(result.metadata["execution_order"], [])
        self.assertEqual(agent.calls, [])

    def test_orchestrator_runs_research_then_general_task_sequentially(self):
        class _RecordingProvider(BaseLLMProvider):
            def __init__(self) -> None:
                super().__init__(model="openai/gpt-oss-20b")
                self.name = "groq"
                self.calls: list[dict] = []

            def generate(self, prompt: str, **kwargs) -> LLMResponse:
                self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
                return LLMResponse(
                    text="Final brief based on researched battery benchmarks.",
                    provider="groq",
                    model="openai/gpt-oss-20b",
                )

        provider = _RecordingProvider()
        registry = create_default_registry()
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=registry)
        plan = _plan(
            [
                _task(1, priority="high", suggested_agent="research_agent"),
                _task(2, priority="medium", dependencies=[1], suggested_agent="general_agent"),
            ]
        )
        mocked_report = {
            "topic": "Execute task 1.",
            "objective": "Research storage costs.",
            "status": "completed",
            "summary": "LFP packs dropped 15% year-over-year.",
            "key_findings": [],
            "detailed_report": "Detailed cost report.",
            "limitations": [],
            "conclusion": "Costs continue trending downward.",
            "sources": [
                {
                    "source_id": "source_1",
                    "title": "Battery Index",
                    "url": "https://example.org/battery-index",
                    "publisher": "example.org",
                    "published_date": None,
                }
            ],
            "search_queries": ["battery pack costs"],
        }

        with patch.object(research_agent, "conduct_research", return_value=mocked_report) as mock_conduct:
            result = orchestrator.run(plan, context=ExecutionContext(provider=provider))

        mock_conduct.assert_called_once()
        self.assertEqual(len(provider.calls), 1)
        self.assertIn("LFP packs dropped 15% year-over-year.", provider.calls[0]["prompt"])
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.completed_count, 2)
        self.assertEqual(result.partial_count, 0)
        self.assertEqual(result.failed_count, 0)
        self.assertEqual(result.blocked_count, 0)
        self.assertEqual(result.metadata["execution_order"], [1, 2])
        self.assertEqual(result.task_results[1].agent_name, "research_agent")
        self.assertEqual(result.task_results[2].agent_name, "general_agent")
        self.assertEqual(
            result.task_results[2].output["content"],
            "Final brief based on researched battery benchmarks.",
        )

    def test_end_to_end_planner_shaped_plan_routing(self):
        class _RecordingProvider(BaseLLMProvider):
            def __init__(self) -> None:
                super().__init__(model="openai/gpt-oss-20b")
                self.name = "groq"
                self.calls: list[dict] = []

            def generate(self, prompt: str, **kwargs) -> LLMResponse:
                self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
                return LLMResponse(
                    text=f"Completed step {len(self.calls)}.",
                    provider="groq",
                    model="openai/gpt-oss-20b",
                )

        provider = _RecordingProvider()
        orchestrator = Orchestrator(scheduler=Scheduler([]), registry=create_default_registry())
        planner_shaped_plan = _plan(
            [
                _task(1, priority="high", suggested_agent="research_agent"),
                _task(2, priority="high", dependencies=[1], suggested_agent="analysis_agent"),
                _task(3, priority="medium", dependencies=[2], suggested_agent="document_agent"),
                _task(4, priority="low", dependencies=[3], suggested_agent="review_agent"),
            ]
        )
        mocked_report = {
            "topic": "Execute task 1.",
            "objective": "Research topic.",
            "status": "completed",
            "summary": "Verified benchmark summary.",
            "key_findings": [],
            "detailed_report": "Detailed report.",
            "limitations": [],
            "conclusion": "Done.",
            "sources": [],
            "search_queries": ["topic"],
        }

        with patch.object(research_agent, "conduct_research", return_value=mocked_report) as mock_conduct:
            result = orchestrator.run(planner_shaped_plan, context=ExecutionContext(provider=provider))

        mock_conduct.assert_called_once()
        self.assertEqual(len(provider.calls), 3)
        self.assertIs(result.status, TaskStatus.COMPLETED)
        self.assertEqual(result.completed_count, 4)
        self.assertEqual(result.metadata["execution_order"], [1, 2, 3, 4])
        self.assertEqual(result.task_results[1].agent_name, "research_agent")
        self.assertEqual(result.task_results[2].agent_name, "general_agent")
        self.assertEqual(result.task_results[3].agent_name, "general_agent")
        self.assertEqual(result.task_results[4].agent_name, "general_agent")


if __name__ == "__main__":
    unittest.main()
