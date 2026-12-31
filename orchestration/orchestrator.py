"""Sequential Orchestrator coordinating planner output, scheduler, and agent registry."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from orchestration.agents.base import (
    AgentResult,
    ExecutionContext,
    sanitize_error_message,
)
from orchestration.agents.registry import AgentRegistry
from orchestration.scheduler import Scheduler
from orchestration.types import SchedulerError, TaskStatus, USABLE_STATUSES

_VALID_PLAN_STATUSES = frozenset({"planned", "needs_clarification"})
_VALID_AGENT_OUTCOMES = frozenset(
    {TaskStatus.COMPLETED, TaskStatus.PARTIAL, TaskStatus.FAILED}
)


class OrchestratorError(Exception):
    """Raised when orchestrator inputs or plan state are invalid."""


@dataclass
class ExecutionResult:
    """Structured snapshot of an orchestration run."""

    status: TaskStatus
    goal: str
    task_results: dict[int, AgentResult] = field(default_factory=dict)
    completed_count: int = 0
    partial_count: int = 0
    failed_count: int = 0
    blocked_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


def _validate_plan_input(plan: Any) -> dict[str, Any]:
    """Validate minimal structure expected from planner.validate_plan()."""
    if not isinstance(plan, dict):
        raise OrchestratorError(f"Plan must be a dictionary, got {type(plan).__name__}.")

    goal = plan.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        raise OrchestratorError("Plan 'goal' must be a non-empty string.")

    status = plan.get("status")
    if not isinstance(status, str) or status.strip().lower() not in _VALID_PLAN_STATUSES:
        allowed = ", ".join(sorted(_VALID_PLAN_STATUSES))
        raise OrchestratorError(
            f"Plan 'status' must be one of {allowed}, got {status!r}."
        )

    tasks = plan.get("tasks")
    if not isinstance(tasks, list):
        raise OrchestratorError(f"Plan 'tasks' must be a list, got {type(tasks).__name__}.")

    return copy.deepcopy(plan)


def _build_task_context(
    base_context: ExecutionContext,
    task: dict[str, Any],
    task_results: dict[int, AgentResult],
) -> ExecutionContext:
    """Build a per-task ExecutionContext with usable dependency results only."""
    dep_results: dict[int, AgentResult] = {}
    for dep_id in task.get("dependencies", []):
        if dep_id in task_results:
            result = task_results[dep_id]
            if result.status in USABLE_STATUSES:
                dep_results[dep_id] = result
        elif dep_id in base_context.dependency_results:
            dep_results[dep_id] = base_context.dependency_results[dep_id]

    return ExecutionContext(
        provider=base_context.provider,
        model=base_context.model,
        dependency_results=dep_results,
        search_provider=base_context.search_provider,
        page_extractor=base_context.page_extractor,
        search_backend=base_context.search_backend,
        use_web_search=base_context.use_web_search,
        workspace_root=base_context.workspace_root,
        approval_handler=base_context.approval_handler,
        execution_policy=base_context.execution_policy,
        memory_context=base_context.memory_context,
        metadata=dict(base_context.metadata),
    )


def _compute_overall_status(
    *,
    plan_status: str,
    total_tasks: int,
    completed_count: int,
    partial_count: int,
    failed_count: int,
    blocked_count: int,
) -> TaskStatus:
    """Derive the overall run status without ever masking failures or blocked work."""
    if plan_status == "needs_clarification" or total_tasks == 0:
        return TaskStatus.PENDING
    if failed_count > 0 or blocked_count > 0:
        return TaskStatus.FAILED
    if partial_count > 0:
        return TaskStatus.PARTIAL
    if completed_count == total_tasks:
        return TaskStatus.COMPLETED
    return TaskStatus.FAILED


class Orchestrator:
    """Execute a validated plan sequentially using an injected Scheduler and AgentRegistry."""

    def __init__(self, scheduler: Scheduler, registry: AgentRegistry) -> None:
        if not isinstance(scheduler, Scheduler):
            raise TypeError(
                f"scheduler must be a Scheduler instance, got {type(scheduler).__name__}."
            )
        if not isinstance(registry, AgentRegistry):
            raise TypeError(
                f"registry must be an AgentRegistry instance, got {type(registry).__name__}."
            )

        self._scheduler_cls = type(scheduler)
        self.scheduler = scheduler
        self.registry = registry
        self._plan: dict[str, Any] | None = None
        self._goal: str = ""
        self._status: TaskStatus = TaskStatus.PENDING
        self._task_results: dict[int, AgentResult] = {}
        self._metadata: dict[str, Any] = {}

    @property
    def plan(self) -> dict[str, Any] | None:
        """Return a deep copy of the loaded plan, or None if not loaded."""
        if self._plan is None:
            return None
        return copy.deepcopy(self._plan)

    @property
    def goal(self) -> str:
        """Goal string from the currently loaded plan."""
        return self._goal

    @property
    def status(self) -> TaskStatus:
        """Current overall execution status using TaskStatus."""
        return self._status

    @property
    def task_results(self) -> dict[int, AgentResult]:
        """Shallow copy of recorded per-task AgentResult objects."""
        return dict(self._task_results)

    def load_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Validate, snapshot, and initialize a fresh scheduler for the supplied plan."""
        snapshot = _validate_plan_input(plan)
        plan_status = snapshot["status"].strip().lower()

        try:
            fresh_scheduler = self._scheduler_cls(copy.deepcopy(snapshot["tasks"]))
        except SchedulerError as exc:
            raise OrchestratorError(f"Invalid plan tasks for scheduler: {exc}") from exc

        self.scheduler = fresh_scheduler
        self._plan = snapshot
        self._goal = snapshot["goal"].strip()
        self._task_results = {}
        self._metadata = {
            "plan_status": plan_status,
            "complexity": snapshot.get("complexity"),
            "task_count": len(snapshot["tasks"]),
            "execution_order": [],
        }
        if plan_status == "needs_clarification":
            self._metadata["clarification_question"] = snapshot.get("clarification_question")
            self._status = TaskStatus.PENDING
        elif self.scheduler.ready_tasks:
            self._status = TaskStatus.READY
        else:
            self._status = TaskStatus.PENDING

        return copy.deepcopy(self._plan)

    def run(
        self,
        plan: dict[str, Any],
        context: ExecutionContext | None = None,
    ) -> ExecutionResult:
        """Execute all runnable tasks sequentially according to scheduler priority rules."""
        if context is not None and not isinstance(context, ExecutionContext):
            raise TypeError(
                f"context must be an ExecutionContext or None, got {type(context).__name__}."
            )

        self.load_plan(plan)
        base_context = context if context is not None else ExecutionContext()
        plan_status = self._metadata["plan_status"]
        self._metadata["has_execution_context"] = context is not None
        self._metadata["execution_loop_implemented"] = True

        if plan_status == "needs_clarification" or self._metadata["task_count"] == 0:
            self._status = TaskStatus.PENDING
            return self.build_result()

        self._status = TaskStatus.RUNNING
        execution_order: list[int] = []

        while True:
            task = self.scheduler.start_next()
            if task is None:
                break

            task_id = task["task_id"]
            execution_order.append(task_id)
            task_context = _build_task_context(base_context, task, self._task_results)
            result = self._dispatch_task(task, task_context)
            self._task_results[task_id] = result
            self._record_scheduler_outcome(task_id, result.status)

        self._metadata["execution_order"] = execution_order
        counts = self._count_statuses()
        self._status = _compute_overall_status(
            plan_status=plan_status,
            total_tasks=len(self.scheduler.tasks),
            completed_count=counts[TaskStatus.COMPLETED],
            partial_count=counts[TaskStatus.PARTIAL],
            failed_count=counts[TaskStatus.FAILED],
            blocked_count=counts[TaskStatus.BLOCKED],
        )
        return self.build_result()

    def build_result(self) -> ExecutionResult:
        """Build an ExecutionResult snapshot using current scheduler task statuses."""
        counts = self._count_statuses()
        return ExecutionResult(
            status=self._status,
            goal=self._goal,
            task_results=dict(self._task_results),
            completed_count=counts[TaskStatus.COMPLETED],
            partial_count=counts[TaskStatus.PARTIAL],
            failed_count=counts[TaskStatus.FAILED],
            blocked_count=counts[TaskStatus.BLOCKED],
            metadata=dict(self._metadata),
        )

    def _dispatch_task(self, task: dict[str, Any], context: ExecutionContext) -> AgentResult:
        task_id = task["task_id"]
        agent_name = str(task.get("suggested_agent") or "").strip().lower()
        try:
            result = self.registry.dispatch(task, context)
        except Exception as exc:
            return AgentResult(
                task_id=task_id,
                agent_name=agent_name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(
                    f"Unexpected error dispatching task {task_id} ({type(exc).__name__}): {exc}"
                ),
            )

        if not isinstance(result, AgentResult):
            return AgentResult(
                task_id=task_id,
                agent_name=agent_name,
                status=TaskStatus.FAILED,
                error=(
                    f"Agent dispatch for task {task_id} returned unexpected type "
                    f"{type(result).__name__}."
                ),
            )

        if (
            isinstance(result.task_id, bool)
            or not isinstance(result.task_id, int)
            or result.task_id != task_id
        ):
            return AgentResult(
                task_id=task_id,
                agent_name=agent_name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(
                    f"Agent result task_id mismatch for task {task_id}: got {result.task_id!r}."
                ),
            )

        if not isinstance(result.status, TaskStatus) or result.status not in _VALID_AGENT_OUTCOMES:
            return AgentResult(
                task_id=task_id,
                agent_name=agent_name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(
                    f"Agent result for task {task_id} has invalid status {result.status!r}."
                ),
            )

        return result

    def _record_scheduler_outcome(self, task_id: int, status: TaskStatus) -> None:
        if status is TaskStatus.COMPLETED:
            self.scheduler.complete(task_id)
        elif status is TaskStatus.PARTIAL:
            self.scheduler.mark_partial(task_id)
        else:
            self.scheduler.fail(task_id)

    def _count_statuses(self) -> dict[TaskStatus, int]:
        counts = {
            TaskStatus.COMPLETED: 0,
            TaskStatus.PARTIAL: 0,
            TaskStatus.FAILED: 0,
            TaskStatus.BLOCKED: 0,
        }
        for task in self.scheduler.tasks:
            raw_status = task.get("status")
            try:
                status = TaskStatus(raw_status)
            except ValueError:
                continue
            if status in counts:
                counts[status] += 1
        return counts
