"""Agent registry and adapter interfaces for AutoPilot AI orchestration."""

from orchestration.agents.base import (
    Agent,
    AgentResult,
    ExecutionContext,
    sanitize_error_message,
)
from orchestration.agents.general_agent import GeneralTaskAgent, build_general_task_prompt
from orchestration.agents.registry import AgentRegistry, create_default_registry
from orchestration.agents.research_adapter import ResearchAgentAdapter

__all__ = [
    "Agent",
    "AgentRegistry",
    "AgentResult",
    "ExecutionContext",
    "GeneralTaskAgent",
    "ResearchAgentAdapter",
    "build_general_task_prompt",
    "create_default_registry",
    "sanitize_error_message",
]
