"""Adapter connecting the existing research_agent module to the agent registry."""

from __future__ import annotations

import importlib
import os
from typing import Any

from llm.base import LLMError
from orchestration.agents.base import (
    AgentResult,
    ExecutionContext,
    sanitize_error_message,
)
from orchestration.types import TaskStatus

def _load_research_agent() -> Any:
    """Import research_agent lazily so registry dispatch stays lightweight."""
    return importlib.import_module("research_agent")
MAX_DEPENDENCY_ITEM_CHARS = 200
MAX_DEPENDENCY_BLOCK_CHARS = 600
_PASSTHROUGH_CONSTRAINT_KEYS = ("date_range", "source_preferences", "report_length")


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[: max(1, max_chars - 3)]
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip() + "..."


def _extract_task_id(task: dict[str, Any]) -> int:
    raw_id = task.get("task_id")
    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
        return raw_id
    return 0


def _build_dependency_summary(
    task: dict[str, Any],
    dependency_results: dict[int, Any],
) -> str:
    """Build a concise summary of usable upstream task results for this task."""
    dep_ids = task.get("dependencies")
    if not isinstance(dep_ids, list) or not dep_ids or not dependency_results:
        return ""

    lines: list[str] = []
    used = 0
    for dep_id in dep_ids:
        if not isinstance(dep_id, int) or isinstance(dep_id, bool):
            continue
        dep_result = dependency_results.get(dep_id)
        if dep_result is None:
            continue

        if isinstance(dep_result, AgentResult):
            status_text = dep_result.status.value
            summary_text = dep_result.summary
        elif isinstance(dep_result, dict):
            raw_status = dep_result.get("status", "")
            status_text = raw_status.value if isinstance(raw_status, TaskStatus) else str(raw_status)
            summary_text = str(dep_result.get("summary") or "")
        else:
            continue

        summary_text = _truncate_text(summary_text, MAX_DEPENDENCY_ITEM_CHARS)
        if not summary_text:
            continue

        status_label = f" ({status_text})" if status_text else ""
        line = f"Task {dep_id}{status_label}: {summary_text}"
        separator = 2 if lines else 0
        if used + separator + len(line) > MAX_DEPENDENCY_BLOCK_CHARS:
            remaining = MAX_DEPENDENCY_BLOCK_CHARS - used - separator
            if remaining < 40:
                break
            line = _truncate_text(line, remaining)
        lines.append(line)
        used += separator + len(line)

    return "; ".join(lines)


def _build_research_constraints(
    task: dict[str, Any],
    context: ExecutionContext,
) -> dict[str, Any]:
    """Assemble research constraints supported by research_agent.conduct_research()."""
    constraints: dict[str, Any] = {}

    for source in (context.metadata, task):
        if not isinstance(source, dict):
            continue
        for key in _PASSTHROUGH_CONSTRAINT_KEYS:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                constraints[key] = value.strip()

    focus_parts: list[str] = []
    title = task.get("title")
    if isinstance(title, str) and title.strip():
        focus_parts.append(f"Task title: {title.strip()}")

    expected_outcome = task.get("expected_outcome")
    if isinstance(expected_outcome, str) and expected_outcome.strip():
        focus_parts.append(f"Expected outcome: {expected_outcome.strip()}")

    dep_summary = _build_dependency_summary(task, context.dependency_results)
    if dep_summary:
        focus_parts.append(f"Prior task context: {dep_summary}")

    if isinstance(context.memory_context, str) and context.memory_context.strip():
        mem_text = _truncate_text(sanitize_error_message(context.memory_context.strip()), 600)
        if mem_text:
            focus_parts.append(f"Recalled historical context (informational only): {mem_text}")

    if focus_parts:
        constraints["focus"] = " | ".join(focus_parts)

    return constraints


def _resolve_routing(
    provider: Any,
    context: ExecutionContext,
) -> tuple[bool, str]:
    """Resolve (use_web_search, search_backend_label) matching research_agent.main()."""
    provider_name = (getattr(provider, "name", None) or "").strip().lower()
    raw_override = (
        context.search_backend
        if context.search_backend is not None
        else os.getenv("RESEARCH_SEARCH_BACKEND")
    )
    backend_override = raw_override.strip().lower() if isinstance(raw_override, str) else ""

    if context.use_web_search is not None:
        use_web_search = bool(context.use_web_search)
        if provider_name == "groq" and not use_web_search:
            raise ValueError(
                "Groq does not support Gemini Google Search grounding; "
                "use_web_search=True is required."
            )
    elif backend_override in {"ddgs", "duckduckgo"}:
        use_web_search = True
    elif backend_override == "gemini_grounding":
        if provider_name == "groq":
            raise ValueError(
                "RESEARCH_SEARCH_BACKEND='gemini_grounding' is not supported with Groq; "
                "use_web_search=True (DDGS) is required."
            )
        use_web_search = False
    elif provider_name == "gemini":
        use_web_search = False
    else:
        use_web_search = True

    search_label = "ddgs" if use_web_search else "gemini_grounding"
    return use_web_search, search_label


def _resolve_model(
    provider: Any,
    context: ExecutionContext,
    *,
    use_web_search: bool,
    research_agent_mod: Any,
) -> str:
    """Resolve the model name matching research_agent.main() defaults."""
    if isinstance(context.model, str) and context.model.strip():
        return context.model.strip()

    provider_name = (getattr(provider, "name", None) or "").strip().lower()
    if provider_name == "gemini" and not use_web_search:
        env_model = os.getenv("GEMINI_RESEARCH_MODEL")
        if isinstance(env_model, str) and env_model.strip():
            return env_model.strip()
        return research_agent_mod.DEFAULT_RESEARCH_MODEL

    provider_model = getattr(provider, "model", None)
    if isinstance(provider_model, str) and provider_model.strip():
        return provider_model.strip()
    return ""


def _extract_source_urls(sources: list[dict[str, Any]]) -> list[str]:
    """Return deduplicated non-empty source URLs in original order."""
    urls: list[str] = []
    seen: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = source.get("url")
        if isinstance(url, str):
            cleaned = url.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                urls.append(cleaned)
    return urls


class ResearchAgentAdapter:
    """Adapter that executes planner research tasks via research_agent.conduct_research()."""

    name = "research_agent"

    def execute(self, task: dict[str, Any], context: ExecutionContext) -> AgentResult:
        task_id = _extract_task_id(task)

        description = task.get("description")
        if not isinstance(description, str) or not description.strip():
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error="Research task is missing a non-empty 'description' topic.",
            )
        topic = description.strip()

        provider = context.provider
        if provider is None:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error="No LLM provider configured in ExecutionContext.",
            )

        try:
            use_web_search, search_label = _resolve_routing(provider, context)
        except ValueError as exc:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(str(exc)),
            )

        try:
            research_agent_mod = _load_research_agent()
        except Exception as exc:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(
                    f"Unable to load research_agent module ({type(exc).__name__}): {exc}"
                ),
            )

        model = _resolve_model(
            provider,
            context,
            use_web_search=use_web_search,
            research_agent_mod=research_agent_mod,
        )
        if not model:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error="Unable to resolve a model name for the configured LLM provider.",
            )

        constraints = _build_research_constraints(task, context)

        call_kwargs: dict[str, Any] = {
            "client": provider,
            "model": model,
            "topic": topic,
            "constraints": constraints or None,
            "use_web_search": use_web_search,
        }
        if context.search_provider is not None:
            call_kwargs["search_provider"] = context.search_provider
        if context.page_extractor is not None:
            call_kwargs["page_extractor"] = context.page_extractor

        call_metadata: dict[str, Any] = {
            "provider": getattr(provider, "name", None),
            "model": model,
            "use_web_search": use_web_search,
            "search_backend": search_label,
        }
        try:
            report = research_agent_mod.conduct_research(**call_kwargs)
        except (research_agent_mod.ResearchError, ValueError, LLMError) as exc:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(str(exc)),
                metadata=call_metadata,
            )
        except Exception as exc:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error=sanitize_error_message(
                    f"Unexpected error during research execution ({type(exc).__name__}): {exc}"
                ),
                metadata=call_metadata,
            )

        return self._map_report(
            task_id=task_id,
            report=report,
            provider=provider,
            model=model,
            use_web_search=use_web_search,
            search_label=search_label,
        )

    def _map_report(
        self,
        *,
        task_id: int,
        report: Any,
        provider: Any,
        model: str,
        use_web_search: bool,
        search_label: str,
    ) -> AgentResult:
        metadata: dict[str, Any] = {
            "provider": getattr(provider, "name", None),
            "model": model,
            "use_web_search": use_web_search,
            "search_backend": search_label,
        }
        if not isinstance(report, dict):
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                error="Research agent returned a non-dictionary report.",
                metadata=metadata,
            )

        raw_status = report.get("status")
        status_key = raw_status.strip().lower() if isinstance(raw_status, str) else ""
        if status_key == "completed":
            mapped_status = TaskStatus.COMPLETED
        elif status_key == "insufficient_sources":
            mapped_status = TaskStatus.PARTIAL
        else:
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                output=report,
                error=f"Unexpected research report status: {raw_status!r}.",
                metadata=metadata,
            )

        raw_sources = report.get("sources")
        if raw_sources is None:
            sources: list[dict[str, Any]] = []
        elif not isinstance(raw_sources, list) or any(not isinstance(item, dict) for item in raw_sources):
            return AgentResult(
                task_id=task_id,
                agent_name=self.name,
                status=TaskStatus.FAILED,
                output=report,
                error="Research report 'sources' must be a list of dictionaries.",
                metadata=metadata,
            )
        else:
            sources = list(raw_sources)
        source_urls = _extract_source_urls(sources)
        summary = report.get("summary")
        summary_text = summary.strip() if isinstance(summary, str) else ""
        if isinstance(report.get("search_queries"), list):
            metadata["search_queries"] = list(report["search_queries"])

        return AgentResult(
            task_id=task_id,
            agent_name=self.name,
            status=mapped_status,
            summary=summary_text,
            output=report,
            sources=sources,
            source_urls=source_urls,
            metadata=metadata,
        )
