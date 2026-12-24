"""Offline tests for the dependency-aware task scheduler."""

import unittest

from orchestration.scheduler import Scheduler
from orchestration.types import SchedulerError, TaskStatus


def _task(task_id: int, priority: str, dependencies: list[int], **extra) -> dict:
    task = {
        "task_id": task_id,
        "title": extra.pop("title", f"Task {task_id}"),
        "description": extra.pop("description", f"Do task {task_id}."),
        "priority": priority,
        "dependencies": dependencies,
        "expected_outcome": extra.pop("expected_outcome", f"Outcome {task_id}"),
        "suggested_agent": extra.pop("suggested_agent", "research_agent"),
    }
    task.update(extra)
    return task


def _status_map(scheduler: Scheduler) -> dict[int, str]:
    return {task["task_id"]: task["status"] for task in scheduler.tasks}


class TestIndependentTasks(unittest.TestCase):
    def test_tasks_without_dependencies_are_ready_in_priority_order(self):
        scheduler = Scheduler(
            [
                _task(1, "low", []),
                _task(3, "high", []),
                _task(2, "medium", []),
            ]
        )
        self.assertEqual([task["task_id"] for task in scheduler.ready_tasks], [3, 2, 1])
        self.assertEqual(scheduler.select_next()["task_id"], 3)
        self.assertEqual(_status_map(scheduler), {1: "ready", 2: "ready", 3: "ready"})

    def test_original_task_order_and_planner_fields_are_preserved(self):
        original = [
            _task(4, "low", [], title="Write notes", suggested_agent="document_agent"),
            _task(1, "high", [], description="Collect sources"),
        ]
        scheduler = Scheduler(original)
        self.assertEqual([task["task_id"] for task in scheduler.tasks], [4, 1])
        published = scheduler.tasks[0]
        self.assertEqual(published["title"], "Write notes")
        self.assertEqual(published["suggested_agent"], "document_agent")
        self.assertEqual(published["dependencies"], [])
        self.assertNotIn("status", original[0])
        original[0]["title"] = "Changed by caller"
        self.assertEqual(scheduler.tasks[0]["title"], "Write notes")

    def test_equal_priority_breaks_ties_by_ascending_task_id(self):
        scheduler = Scheduler(
            [
                _task(5, "high", []),
                _task(2, "high", []),
                _task(4, "high", []),
            ]
        )
        self.assertEqual([task["task_id"] for task in scheduler.ready_tasks], [2, 4, 5])
        self.assertEqual(scheduler.select_next()["task_id"], 2)


class TestDependencies(unittest.TestCase):
    def test_sequential_dependency_waits_for_the_upstream_task(self):
        scheduler = Scheduler(
            [
                _task(1, "medium", []),
                _task(2, "high", [1]),
                _task(3, "high", [2]),
            ]
        )
        self.assertEqual([task["task_id"] for task in scheduler.ready_tasks], [1])
        self.assertEqual(_status_map(scheduler)[2], "pending")

        self.assertEqual(scheduler.start_next()["task_id"], 1)
        scheduler.complete(1)
        self.assertEqual(scheduler.select_next()["task_id"], 2)
        scheduler.start(2)
        scheduler.complete(2)
        self.assertEqual(scheduler.select_next()["task_id"], 3)

    def test_priority_does_not_override_an_unmet_dependency(self):
        scheduler = Scheduler(
            [
                _task(1, "low", []),
                _task(2, "high", [1]),
            ]
        )
        self.assertEqual(scheduler.select_next()["task_id"], 1)
        self.assertEqual(_status_map(scheduler)[2], "pending")

    def test_diamond_joins_only_after_both_parents_finish(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "low", [1]),
                _task(3, "high", [1]),
                _task(4, "medium", [2, 3]),
            ]
        )
        scheduler.start_next()
        scheduler.complete(1)
        self.assertEqual([task["task_id"] for task in scheduler.ready_tasks], [3, 2])
        self.assertEqual(_status_map(scheduler)[4], "pending")

        scheduler.start_next()
        scheduler.complete(3)
        self.assertEqual(scheduler.select_next()["task_id"], 2)
        self.assertEqual(_status_map(scheduler)[4], "pending")

        scheduler.start_next()
        scheduler.complete(2)
        self.assertEqual(scheduler.select_next()["task_id"], 4)

    def test_partial_dependency_is_usable(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "medium", [1]),
            ]
        )
        scheduler.start_next()
        scheduler.mark_partial(1)
        self.assertEqual(_status_map(scheduler)[1], TaskStatus.PARTIAL.value)
        self.assertEqual(scheduler.select_next()["task_id"], 2)

    def test_partial_join_waits_for_every_parent(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "high", []),
                _task(3, "low", [1, 2]),
            ]
        )
        scheduler.start(1)
        scheduler.mark_partial(1)
        self.assertEqual(_status_map(scheduler)[3], "pending")
        scheduler.start(2)
        scheduler.complete(2)
        self.assertEqual(scheduler.select_next()["task_id"], 3)

    def test_blocking_dependency_wins_over_a_partial_sibling(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "high", []),
                _task(3, "medium", [1, 2]),
            ]
        )
        scheduler.start(1)
        scheduler.mark_partial(1)
        scheduler.start(2)
        scheduler.fail(2)
        self.assertEqual(_status_map(scheduler)[3], "blocked")
        self.assertIsNone(scheduler.select_next())


class TestFailureIsolation(unittest.TestCase):
    def test_failed_dependency_blocks_dependents_and_leaves_independent_work(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "high", [1]),
                _task(3, "low", [2]),
                _task(4, "medium", []),
            ]
        )
        scheduler.start_next()
        scheduler.fail(1)

        statuses = _status_map(scheduler)
        self.assertEqual(statuses[1], "failed")
        self.assertEqual(statuses[2], "blocked")
        self.assertEqual(statuses[3], "blocked")
        self.assertEqual(statuses[4], "ready")
        self.assertEqual(scheduler.select_next()["task_id"], 4)

        scheduler.start_next()
        scheduler.complete(4)
        self.assertEqual(_status_map(scheduler)[4], "completed")
        self.assertIsNone(scheduler.select_next())

    def test_diamond_failure_blocks_only_the_join(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "medium", [1]),
                _task(3, "medium", [1]),
                _task(4, "low", [2, 3]),
            ]
        )
        scheduler.start_next()
        scheduler.complete(1)
        scheduler.start_next()
        scheduler.fail(2)

        statuses = _status_map(scheduler)
        self.assertEqual(statuses[2], "failed")
        self.assertEqual(statuses[4], "blocked")
        self.assertEqual(statuses[3], "ready")
        scheduler.start_next()
        scheduler.complete(3)
        self.assertEqual(_status_map(scheduler)[3], "completed")
        self.assertEqual(_status_map(scheduler)[4], "blocked")


class TestInvalidStates(unittest.TestCase):
    def test_duplicate_self_unknown_and_cycle_are_rejected(self):
        with self.assertRaises(SchedulerError):
            Scheduler([_task(1, "high", []), _task(1, "low", [])])
        with self.assertRaises(SchedulerError):
            Scheduler([_task(1, "high", [1])])
        with self.assertRaises(SchedulerError):
            Scheduler([_task(1, "high", [2])])
        with self.assertRaises(SchedulerError):
            Scheduler(
                [
                    _task(1, "high", [3]),
                    _task(2, "high", [1]),
                    _task(3, "high", [2]),
                ]
            )

    def test_malformed_tasks_are_rejected(self):
        with self.assertRaises(SchedulerError):
            Scheduler({"task_id": 1})  # type: ignore[arg-type]
        with self.assertRaises(SchedulerError):
            Scheduler(["not-a-task"])  # type: ignore[list-item]
        with self.assertRaises(SchedulerError):
            Scheduler([{"priority": "high", "dependencies": []}])
        with self.assertRaises(SchedulerError):
            Scheduler([_task(True, "high", [])])  # type: ignore[arg-type]
        with self.assertRaises(SchedulerError):
            Scheduler([_task(0, "high", [])])
        with self.assertRaises(SchedulerError):
            Scheduler([_task(1, "urgent", [])])
        with self.assertRaises(SchedulerError):
            Scheduler([{**_task(1, "high", []), "dependencies": None}])
        with self.assertRaises(SchedulerError):
            Scheduler([_task(1, "high", [True])])  # type: ignore[list-item]

    def test_illegal_transitions_and_a_second_running_task_are_rejected(self):
        scheduler = Scheduler(
            [
                _task(1, "high", []),
                _task(2, "high", [1]),
                _task(3, "low", []),
            ]
        )
        with self.assertRaises(SchedulerError):
            scheduler.start(2)
        with self.assertRaises(SchedulerError):
            scheduler.complete(1)
        with self.assertRaises(SchedulerError):
            scheduler.fail(99)

        scheduler.start(1)
        with self.assertRaises(SchedulerError):
            scheduler.start(3)
        with self.assertRaises(SchedulerError):
            scheduler.start(1)

        scheduler.fail(1)
        with self.assertRaises(SchedulerError):
            scheduler.complete(1)
        with self.assertRaises(SchedulerError):
            scheduler.start(2)
        self.assertEqual(_status_map(scheduler)[3], "ready")

    def test_empty_graph_has_nothing_ready(self):
        scheduler = Scheduler([])
        self.assertEqual(scheduler.tasks, [])
        self.assertIsNone(scheduler.select_next())
        self.assertIsNone(scheduler.start_next())

    def test_input_status_is_not_trusted(self):
        scheduler = Scheduler([{**_task(1, "high", []), "status": "completed"}])
        self.assertEqual(scheduler.tasks[0]["status"], "ready")


if __name__ == "__main__":
    unittest.main()
