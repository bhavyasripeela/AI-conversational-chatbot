"""Human approval interfaces and fail-closed handlers for execution actions."""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from execution.safety import redact_secrets
from execution.types import (
    ApprovalDecision,
    ApprovalDeniedError,
    ApprovalRequest,
    ExecutionPolicy,
)


@runtime_checkable
class ApprovalHandler(Protocol):
    """Protocol implemented by any component that approves or denies gated actions."""

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Inspect request and return an ApprovalDecision."""
        ...


class DenyAllApprovalHandler:
    """Fail-closed approval handler that denies every gated action."""

    def __init__(self, reason: str = "Approval denied by default fail-closed policy.") -> None:
        self.reason = reason.strip() if isinstance(reason, str) and reason.strip() else (
            "Approval denied by default fail-closed policy."
        )

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        if not isinstance(request, ApprovalRequest):
            return ApprovalDecision(approved=False, reason="Invalid approval request.")
        return ApprovalDecision(approved=False, reason=self.reason)


class CLIApprovalHandler:
    """Interactive terminal approval handler displaying full action details."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
    ) -> None:
        self._input_fn = input_fn
        self._output_fn = output_fn

    def format_request(self, request: ApprovalRequest) -> str:
        """Format a clear, secret-redacted approval prompt."""
        lines = [
            "=== AutoPilot AI Approval Required ===",
            f"Operation : {request.action.tool}",
            f"Risk level: {request.risk.value.upper()}",
            f"Reason    : {redact_secrets(request.reason)}",
        ]
        if request.resolved_targets:
            targets_text = ", ".join(redact_secrets(t) for t in request.resolved_targets)
            lines.append(f"Target(s) : {targets_text}")
        if request.command_preview:
            lines.append(f"Command   : {redact_secrets(request.command_preview)}")
        if request.action.rationale:
            lines.append(f"Rationale : {redact_secrets(request.action.rationale)}")
        lines.append("======================================")
        return "\n".join(lines)

    def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        if not isinstance(request, ApprovalRequest):
            return ApprovalDecision(approved=False, reason="Invalid approval request.")

        self._output_fn(self.format_request(request))
        try:
            answer = self._input_fn("Approve this operation? [y/N]: ")
        except (EOFError, KeyboardInterrupt):
            return ApprovalDecision(approved=False, reason="Approval prompt cancelled.")

        normalized = answer.strip().lower() if isinstance(answer, str) else ""
        if normalized in {"y", "yes"}:
            return ApprovalDecision(approved=True, reason="Approved by user via CLI.")
        return ApprovalDecision(approved=False, reason="Rejected by user via CLI.")


def enforce_approval(
    request: ApprovalRequest,
    policy: ExecutionPolicy,
    handler: ApprovalHandler | None,
) -> ApprovalDecision:
    """Enforce execution policy approval rules with fail-closed behavior.

    - SAFE actions are approved automatically.
    - MODERATE actions require explicit approval unless policy.auto_approve_moderate=True.
    - HIGH actions are denied if allow_high_risk_with_approval=False; otherwise always
      require explicit approval.
    - A missing handler always results in denial (fail-closed).
    """
    if not isinstance(request, ApprovalRequest):
        raise ApprovalDeniedError("Approval request must be an ApprovalRequest instance.")
    if not isinstance(policy, ExecutionPolicy):
        raise ApprovalDeniedError("Policy must be an ExecutionPolicy instance.")

    if not policy.requires_approval(request.risk):
        return ApprovalDecision(approved=True, reason="Auto-approved by execution policy.")

    if request.risk.value == "high" and not policy.allow_high_risk_with_approval:
        raise ApprovalDeniedError(
            f"High-risk operation {request.action.tool!r} is disabled by execution policy."
        )

    if handler is None:
        raise ApprovalDeniedError(
            f"Operation {request.action.tool!r} (risk={request.risk.value}) requires approval, "
            "but no approval handler is configured (fail-closed)."
        )

    if not isinstance(handler, ApprovalHandler):
        raise ApprovalDeniedError(
            f"Invalid approval handler of type {type(handler).__name__} (fail-closed)."
        )

    decision = handler.request_approval(request)
    if not isinstance(decision, ApprovalDecision):
        raise ApprovalDeniedError(
            f"Approval handler returned invalid decision type {type(decision).__name__} (fail-closed)."
        )

    if not decision.approved:
        detail = f": {decision.reason}" if decision.reason else "."
        raise ApprovalDeniedError(
            f"Operation {request.action.tool!r} (risk={request.risk.value}) was denied{detail}"
        )

    return decision
