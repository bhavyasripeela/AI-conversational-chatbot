"""Scheduling types for AutoPilot AI orchestration.

This module describes task execution state only. It does not call the planner,
the research agent, or any language-model provider.
"""

from __future__ import annotations

from enum import Enum


class SchedulerError(Exception):
    """Raised when a task graph or a status transition is invalid."""


class TaskStatus(str, Enum):
    """Lifecycle of one planned task inside the scheduler.

    Normal path:
        pending -> ready -> running -> completed | partial | failed

    A pending or ready task becomes blocked when one of its dependencies is
    failed or blocked. completed and partial are usable upstream results.
    failed and blocked are terminal and stop dependent work.
    """

    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    BLOCKED = "blocked"


# Dependencies in these states are usable. Dependents may become ready.
USABLE_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.PARTIAL})

# Dependencies in these states block dependents, including through a chain.
BLOCKING_STATUSES = frozenset({TaskStatus.FAILED, TaskStatus.BLOCKED})

# A task in one of these states no longer waits on the scheduler.
TERMINAL_STATUSES = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.PARTIAL,
        TaskStatus.FAILED,
        TaskStatus.BLOCKED,
    }
)

# Lower rank runs first among tasks that are already ready.
PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}
VALID_PRIORITIES = tuple(PRIORITY_RANK)
