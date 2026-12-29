"""Provider-independent registry for dispatching planner tasks to agents."""

from __future__ import annotations

from typing import Any

from orchestration.agents.base import Agent, AgentResult, ExecutionContext
from orchestration.agents.general_agent import GeneralTaskAgent
from orchestration.agents.research_adapter import ResearchAgentAdapter
from orchestration.types import TaskStatus


# Explicit routing from planner.VALID_AGENTS labels to default registered agents.
PLANNER_AGENT_ROUTES: dict[str, str] = {
    "research_agent": "research_agent",
    "planner_agent": "general_agent",
    "analysis_agent": "general_agent",
    "execution_agent": "general_agent",
    "document_agent": "general_agent",
    "review_agent": "general_agent",
}


def _normalize_name(name: str) -> str:
    return name.strip().lower()


def _extract_task_id(task: Any) -> int:
    if not isinstance(task, dict):
        return 0
    raw_id = task.get("task_id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
        return raw_id
    return 0


class AgentRegistry:
    """Map planner agent names to registered agent adapter instances."""

    def __init__(self) -> None:
        self._agents: dict[str, Agent] = {}
        self._routes: dict[str, str] = {}

    def register(
        self,
        agent: Agent,
        *,
        name: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Register an agent adapter under its canonical name."""
        raw_name = name if name is not None else getattr(agent, "name", "")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Agent name must be a non-empty string.")
        key = _normalize_name(raw_name)
        if key in self._agents and not overwrite:
            raise ValueError(f"Agent {key!r} is already registered.")
        self._agents[key] = agent

    def add_route(self, label: str, target: str) -> None:
        """Map an explicit agent label to an already-registered target agent name."""
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Route label must be a non-empty string.")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("Route target must be a non-empty string.")
        label_key = _normalize_name(label)
        target_key = _normalize_name(target)
        if target_key not in self._agents:
            raise ValueError(f"Cannot route {label_key!r} to unregistered agent {target_key!r}.")
        self._routes[label_key] = target_key

    def get(self, agent_name: str) -> Agent | None:
        """Return the registered agent for agent_name or its explicit route, or None."""
        if not isinstance(agent_name, str) or not agent_name.strip():
            return None
        key = _normalize_name(agent_name)
        if key in self._agents:
            return self._agents[key]
        target = self._routes.get(key)
        if target is not None:
            return self._agents.get(target)
        return None

    def is_supported(self, agent_name: str) -> bool:
        """Return True when agent_name maps to a registered agent."""
        return self.get(agent_name) is not None

    def list_agents(self) -> list[str]:
        """Return registered agent names in sorted order."""
        return sorted(self._agents)

    def dispatch(self, task: dict[str, Any], context: ExecutionContext) -> AgentResult:
        """Dispatch a planner task to its registered agent without hidden LLM calls."""
        task_id = _extract_task_id(task)
        if not isinstance(task, dict):
            return AgentResult(
                task_id=task_id,
                agent_name="",
                status=TaskStatus.FAILED,
                error="Task must be a dictionary.",
            )

        raw_agent = task.get("suggested_agent")
        if not isinstance(raw_agent, str) or not raw_agent.strip():
            return AgentResult(
                task_id=task_id,
                agent_name="",
                status=TaskStatus.FAILED,
                error="Task is missing a valid 'suggested_agent' name.",
            )

        agent_key = _normalize_name(raw_agent)
        agent = self.get(agent_key)
        if agent is None:
            registered = ", ".join(self.list_agents()) or "none"
            return AgentResult(
                task_id=task_id,
                agent_name=agent_key,
                status=TaskStatus.FAILED,
                error=(
                    f"Unsupported or unregistered agent {agent_key!r}. "
                    f"Registered agents: {registered}."
                ),
            )

        return agent.execute(task, context)


def create_default_registry() -> AgentRegistry:
    """Create the default registry with research_agent, general_agent, and planner routes."""
    registry = AgentRegistry()
    registry.register(ResearchAgentAdapter())
    registry.register(GeneralTaskAgent())
    for planner_label, target in PLANNER_AGENT_ROUTES.items():
        if planner_label != target:
            registry.add_route(planner_label, target)
    return registry
