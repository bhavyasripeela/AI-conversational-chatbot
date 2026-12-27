"""Pure dependency-aware scheduler for planner tasks.

The scheduler does not call agents or language models. It copies planner task
dictionaries, keeps their task IDs, and decides which task may run next.

Rules:
- A task is ready only when every dependency is completed or partial.
- Priority never overrides an unmet dependency.
- Among ready tasks, order is high, then medium, then low, then ascending task_id.
- A failed or blocked dependency blocks dependents transitively.
- A partial dependency is usable.
- An independent task stays runnable when another branch fails.
- At most one task is running.
"""

from __future__ import annotations

from typing import Any

from orchestration.types import (
    BLOCKING_STATUSES,
    PRIORITY_RANK,
    USABLE_STATUSES,
    SchedulerError,
    TaskStatus,
)


class _Record:
    """Internal mutable state for one planner task."""

    def __init__(self, source: dict[str, Any], status: TaskStatus) -> None:
        self.source = source
        self.status = status

    @property
    def task_id(self) -> int:
        return self.source["task_id"]

    @property
    def dependencies(self) -> list[int]:
        return self.source["dependencies"]


class Scheduler:
    """Track planner tasks and choose the next one that is allowed to run."""

    def __init__(self, tasks: list[dict[str, Any]]) -> None:
        self._records = _load_tasks(tasks)
        self._by_id = {record.task_id: record for record in self._records}
        self._refresh()

    @property
    def tasks(self) -> list[dict[str, Any]]:
        """Planner fields plus the current status, in the original task order."""
        return [self._to_public(record) for record in self._records]

    @property
    def ready_tasks(self) -> list[dict[str, Any]]:
        """Ready tasks ordered by priority, then ascending task_id."""
        ready = [record for record in self._records if record.status is TaskStatus.READY]
        ready.sort(key=lambda record: (PRIORITY_RANK[record.source["priority"]], record.task_id))
        return [self._to_public(record) for record in ready]

    def select_next(self) -> dict[str, Any] | None:
        """Return the highest-priority ready task, or None when nothing is ready."""
        ready = self.ready_tasks
        if not ready:
            return None
        return ready[0]

    def start(self, task_id: int) -> dict[str, Any]:
        """Move a ready task to running. Refuse a second running task."""
        record = self._require(task_id)
        running = next(
            (item for item in self._records if item.status is TaskStatus.RUNNING),
            None,
        )
        if running is not None:
            if running.task_id == task_id:
                raise SchedulerError(f"Task {task_id} is already running.")
            raise SchedulerError(
                f"Task {task_id} cannot start because task {running.task_id} is already running."
            )
        if record.status is not TaskStatus.READY:
            raise SchedulerError(
                f"Task {task_id} cannot start from status {record.status.value!r}."
            )
        record.status = TaskStatus.RUNNING
        return self._to_public(record)

    def start_next(self) -> dict[str, Any] | None:
        """Start the task chosen by select_next. Return None when none is ready."""
        chosen = self.select_next()
        if chosen is None:
            return None
        return self.start(chosen["task_id"])

    def complete(self, task_id: int) -> dict[str, Any]:
        """Mark a running task completed and release dependents that can proceed."""
        return self._finish(task_id, TaskStatus.COMPLETED)

    def mark_partial(self, task_id: int) -> dict[str, Any]:
        """Mark a running task partial. Partial results still satisfy dependencies."""
        return self._finish(task_id, TaskStatus.PARTIAL)

    def fail(self, task_id: int) -> dict[str, Any]:
        """Mark a running task failed and block tasks that depend on it."""
        return self._finish(task_id, TaskStatus.FAILED)

    def _finish(self, task_id: int, status: TaskStatus) -> dict[str, Any]:
        record = self._require(task_id)
        if record.status is not TaskStatus.RUNNING:
            raise SchedulerError(
                f"Task {task_id} cannot move to {status.value!r} from status {record.status.value!r}."
            )
        record.status = status
        self._refresh()
        return self._to_public(record)

    def _require(self, task_id: int) -> _Record:
        if isinstance(task_id, bool) or not isinstance(task_id, int):
            raise SchedulerError(f"task_id must be a positive integer, got {task_id!r}.")
        record = self._by_id.get(task_id)
        if record is None:
            raise SchedulerError(f"Unknown task_id {task_id}.")
        return record

    def _refresh(self) -> None:
        """Recompute blocked, ready, and pending states from dependency statuses."""
        changed = True
        while changed:
            changed = False
            for record in self._records:
                if record.status is not TaskStatus.PENDING and record.status is not TaskStatus.READY:
                    self._reject_impossible(record)
                    continue
                if _has_blocking_dependency(record, self._by_id):
                    record.status = TaskStatus.BLOCKED
                    changed = True

        for record in self._records:
            if record.status is not TaskStatus.PENDING and record.status is not TaskStatus.READY:
                continue
            if _dependencies_usable(record, self._by_id):
                record.status = TaskStatus.READY
            else:
                record.status = TaskStatus.PENDING

    def _reject_impossible(self, record: _Record) -> None:
        """Reject a running or successful task whose dependency has since failed."""
        if record.status not in {
            TaskStatus.RUNNING,
            TaskStatus.COMPLETED,
            TaskStatus.PARTIAL,
        }:
            return
        if _has_blocking_dependency(record, self._by_id):
            raise SchedulerError(
                f"Task {record.task_id} is {record.status.value!r} but a dependency is failed or blocked."
            )

    def _to_public(self, record: _Record) -> dict[str, Any]:
        public = dict(record.source)
        public["dependencies"] = list(record.dependencies)
        public["status"] = record.status.value
        return public


def _has_blocking_dependency(record: _Record, by_id: dict[int, _Record]) -> bool:
    return any(by_id[dependency].status in BLOCKING_STATUSES for dependency in record.dependencies)


def _dependencies_usable(record: _Record, by_id: dict[int, _Record]) -> bool:
    return all(by_id[dependency].status in USABLE_STATUSES for dependency in record.dependencies)


def _load_tasks(tasks: Any) -> list[_Record]:
    if not isinstance(tasks, list):
        raise SchedulerError(f"Tasks must be a list, got {type(tasks).__name__}.")

    records: list[_Record] = []
    seen_ids: set[int] = set()
    for index, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            raise SchedulerError(f"Task #{index} must be a dictionary.")
        task_id = task.get("task_id")
        if isinstance(task_id, bool) or not isinstance(task_id, int) or task_id < 1:
            raise SchedulerError(f"Task #{index} task_id must be a positive integer, got {task_id!r}.")
        if task_id in seen_ids:
            raise SchedulerError(f"Duplicate task_id: {task_id}.")
        seen_ids.add(task_id)

        priority = task.get("priority")
        if not isinstance(priority, str) or priority.strip().lower() not in PRIORITY_RANK:
            allowed = ", ".join(PRIORITY_RANK)
            raise SchedulerError(
                f"Task {task_id} priority must be one of {allowed}, got {priority!r}."
            )

        dependencies = task.get("dependencies")
        if not isinstance(dependencies, list):
            raise SchedulerError(f"Task {task_id} dependencies must be a list.")
        normalized_dependencies: list[int] = []
        for dependency in dependencies:
            if isinstance(dependency, bool) or not isinstance(dependency, int) or dependency < 1:
                raise SchedulerError(
                    f"Task {task_id} dependency {dependency!r} must be a positive integer."
                )
            if dependency == task_id:
                raise SchedulerError(f"Task {task_id} cannot depend on itself.")
            normalized_dependencies.append(dependency)

        source = dict(task)
        source["task_id"] = task_id
        source["priority"] = priority.strip().lower()
        source["dependencies"] = normalized_dependencies
        source.pop("status", None)
        records.append(_Record(source=source, status=TaskStatus.PENDING))

    known_ids = {record.task_id for record in records}
    for record in records:
        unknown = [dependency for dependency in record.dependencies if dependency not in known_ids]
        if unknown:
            raise SchedulerError(
                f"Task {record.task_id} depends on unknown task_id(s): {unknown}."
            )

    if _has_cycle(records):
        raise SchedulerError("Task dependencies contain a circular loop.")
    return records


def _has_cycle(records: list[_Record]) -> bool:
    graph = {record.task_id: list(record.dependencies) for record in records}
    visiting: set[int] = set()
    visited: set[int] = set()

    def walk(node: int) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        for dependency in graph[node]:
            if walk(dependency):
                return True
        visiting.remove(node)
        visited.add(node)
        return False

    return any(walk(task_id) for task_id in graph)
