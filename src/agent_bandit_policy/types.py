"""Core domain types, pure-Python Beta credible intervals, and decision integrity hashing."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta via modified Lentz."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute the Beta(a, b) CDF I_x(a, b) using only the Python standard library."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters alpha and beta must be positive.")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_quantile(prob: float, a: float, b: float) -> float:
    """Invert the Beta(a, b) CDF via bisection to obtain exact quantiles in [0, 1]."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"Quantile probability must be in [0, 1], got {prob!r}.")
    if prob == 0.0:
        return 0.0
    if prob == 1.0:
        return 1.0

    lo, hi = 0.0, 1.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(mid, a, b) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def beta_credible_interval(
    alpha: float, beta: float, *, level: float = 0.95
) -> tuple[float, float]:
    """Return the equal-tailed credible interval ``(lower, upper)`` for Beta(alpha, beta)."""
    tail = (1.0 - level) / 2.0
    return (
        round(beta_quantile(tail, alpha, beta), 6),
        round(beta_quantile(1.0 - tail, alpha, beta), 6),
    )


@dataclass
class ContextBucketStats:
    """Per-context posterior statistics tracked on a bandit arm."""

    context_key: str
    features: dict[str, Any] = field(default_factory=dict)
    alpha: float = 1.0
    beta: float = 1.0
    pulls: int = 0
    total_reward: float = 0.0
    avg_reward: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_key": self.context_key,
            "features": dict(self.features),
            "alpha": self.alpha,
            "beta": self.beta,
            "pulls": self.pulls,
            "total_reward": self.total_reward,
            "avg_reward": self.avg_reward,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContextBucketStats:
        return cls(
            context_key=str(data["context_key"]),
            features=dict(data.get("features") or {}),
            alpha=float(data.get("alpha", 1.0)),
            beta=float(data.get("beta", 1.0)),
            pulls=int(data.get("pulls", 0)),
            total_reward=float(data.get("total_reward", 0.0)),
            avg_reward=float(data.get("avg_reward", 0.0)),
        )


@dataclass
class BanditArm:
    """One selectable action arm in a workflow bandit."""

    arm_id: str
    workflow_id: str
    arm_type: str
    arm_key: str
    alpha: float = 1.0
    beta: float = 1.0
    pulls: int = 0
    total_reward: float = 0.0
    avg_reward: float | None = None
    confidence_lower: float | None = None
    confidence_upper: float | None = None
    is_active: bool = True
    context_filters: dict[str, Any] = field(default_factory=dict)
    arm_metadata: dict[str, Any] = field(default_factory=dict)
    context_stats: dict[str, ContextBucketStats] = field(default_factory=dict)
    last_pulled_at: str | None = None

    @property
    def expected_posterior_mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def refresh_metrics(self, *, min_pulls_for_ci: int = 5) -> None:
        """Recompute average reward and exact 95% Beta credible interval."""
        if self.pulls > 0:
            self.avg_reward = round(self.total_reward / self.pulls, 6)
            if self.pulls >= min_pulls_for_ci:
                low, high = beta_credible_interval(self.alpha, self.beta, level=0.95)
                self.confidence_lower = low
                self.confidence_upper = high
            else:
                self.confidence_lower = None
                self.confidence_upper = None
        else:
            self.avg_reward = None
            self.confidence_lower = None
            self.confidence_upper = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "workflow_id": self.workflow_id,
            "arm_type": self.arm_type,
            "arm_key": self.arm_key,
            "alpha": self.alpha,
            "beta": self.beta,
            "pulls": self.pulls,
            "total_reward": self.total_reward,
            "avg_reward": self.avg_reward,
            "confidence_lower": self.confidence_lower,
            "confidence_upper": self.confidence_upper,
            "is_active": self.is_active,
            "context_filters": dict(self.context_filters),
            "arm_metadata": dict(self.arm_metadata),
            "context_stats": {
                k: v.to_dict() for k, v in self.context_stats.items()
            },
            "last_pulled_at": self.last_pulled_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BanditArm:
        raw_ctx = data.get("context_stats") or {}
        return cls(
            arm_id=str(data["arm_id"]),
            workflow_id=str(data["workflow_id"]),
            arm_type=str(data["arm_type"]),
            arm_key=str(data["arm_key"]),
            alpha=float(data.get("alpha", 1.0)),
            beta=float(data.get("beta", 1.0)),
            pulls=int(data.get("pulls", 0)),
            total_reward=float(data.get("total_reward", 0.0)),
            avg_reward=(
                float(data["avg_reward"]) if data.get("avg_reward") is not None else None
            ),
            confidence_lower=(
                float(data["confidence_lower"])
                if data.get("confidence_lower") is not None
                else None
            ),
            confidence_upper=(
                float(data["confidence_upper"])
                if data.get("confidence_upper") is not None
                else None
            ),
            is_active=bool(data.get("is_active", True)),
            context_filters=dict(data.get("context_filters") or {}),
            arm_metadata=dict(data.get("arm_metadata") or {}),
            context_stats={
                str(k): ContextBucketStats.from_dict(v) for k, v in raw_ctx.items()
            },
            last_pulled_at=data.get("last_pulled_at"),
        )


@dataclass(frozen=True)
class BanditContext:
    """Feature vector and eligibility constraints for one bandit arm selection."""

    workflow_id: str
    arm_type: str
    features: dict[str, Any] = field(default_factory=dict)
    valid_arms: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DecisionContext:
    """Execution snapshot supplied to a workflow policy.

    Note the topology contract:
    - ``total_steps`` is a count of defined workflow steps, never a max ordinal.
    - ``has_next_step`` is three-state: ``True``, ``False``, or ``None`` (unknown).
      Only an explicit ``False`` authorizes an end-of-workflow stop.
    - ``steps_after_current_step`` is for reporting only and is never derived by
      subtracting ``current_step_number`` from ``total_steps``.
    """

    run_id: str
    workflow_id: str
    actor_id: str | None = None
    current_step_number: int | None = None

    segment: str | None = None
    fit_score: float | None = None
    org_size: int | None = None
    vertical: str | None = None
    workflow_mode: str | None = None

    steps_executed: int = 0
    steps_acknowledged: int = 0
    steps_interacted: int = 0
    steps_converted: int = 0
    last_signal: str | None = None
    days_since_last_step: int | None = None
    ack_rate: float = 0.0
    interaction_rate: float = 0.0
    conversion_rate: float = 0.0
    terminal_signal: str | None = None

    total_steps: int = 0
    has_next_step: bool | None = None
    steps_after_current_step: int | None = None

    preferred_arms: list[str] = field(default_factory=list)
    avoided_arms: list[str] = field(default_factory=list)
    custom_features: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "workflow_id": self.workflow_id,
            "actor_id": self.actor_id,
            "current_step_number": self.current_step_number,
            "segment": self.segment,
            "fit_score": self.fit_score,
            "org_size": self.org_size,
            "vertical": self.vertical,
            "workflow_mode": self.workflow_mode,
            "steps_executed": self.steps_executed,
            "steps_acknowledged": self.steps_acknowledged,
            "steps_interacted": self.steps_interacted,
            "steps_converted": self.steps_converted,
            "last_signal": self.last_signal,
            "days_since_last_step": self.days_since_last_step,
            "ack_rate": self.ack_rate,
            "interaction_rate": self.interaction_rate,
            "conversion_rate": self.conversion_rate,
            "terminal_signal": self.terminal_signal,
            "total_steps": self.total_steps,
            "has_next_step": self.has_next_step,
            "steps_after_current_step": self.steps_after_current_step,
            "preferred_arms": list(self.preferred_arms),
            "avoided_arms": list(self.avoided_arms),
            "custom_features": dict(self.custom_features),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PolicyDecision:
    """Output of a policy evaluation with confidence, reasoning, and alternatives."""

    decision: dict[str, Any]
    decision_type: str
    confidence: float
    reasoning: str
    alternatives: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": dict(self.decision),
            "decision_type": self.decision_type,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "alternatives": [dict(item) for item in self.alternatives],
            "metadata": dict(self.metadata),
        }


@dataclass
class PolicyVersion:
    """Versioned policy configuration and rolling performance tracker."""

    version_id: str
    workflow_id: str
    policy_type: str
    version: int
    status: str = "active"
    config: dict[str, Any] = field(default_factory=dict)
    decisions_made: int = 0
    avg_reward: float | None = None
    description: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "workflow_id": self.workflow_id,
            "policy_type": self.policy_type,
            "version": self.version,
            "status": self.status,
            "config": dict(self.config),
            "decisions_made": self.decisions_made,
            "avg_reward": self.avg_reward,
            "description": self.description,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyVersion:
        return cls(
            version_id=str(data["version_id"]),
            workflow_id=str(data["workflow_id"]),
            policy_type=str(data["policy_type"]),
            version=int(data["version"]),
            status=str(data.get("status", "active")),
            config=dict(data.get("config") or {}),
            decisions_made=int(data.get("decisions_made", 0)),
            avg_reward=(
                float(data["avg_reward"]) if data.get("avg_reward") is not None else None
            ),
            description=str(data.get("description", "")),
            created_at=str(data.get("created_at") or utc_now_iso()),
        )


def compute_decision_hash(
    *,
    decision_id: str,
    workflow_id: str,
    run_id: str,
    step_id: str | None,
    decision_type: str,
    policy_version_id: str | None,
    decision: dict[str, Any],
    selected_arm_id: str | None,
    selected_arm_key: str | None,
    context_snapshot: dict[str, Any],
    reasoning: str,
    confidence: float,
    alternatives_considered: list[dict[str, Any]],
    created_at: str,
) -> str:
    """Compute canonical SHA-256 digest over immutable decision-time fields."""
    canonical_payload = {
        "decision_id": decision_id,
        "workflow_id": workflow_id,
        "run_id": run_id,
        "step_id": step_id,
        "decision_type": decision_type,
        "policy_version_id": policy_version_id,
        "decision": decision,
        "selected_arm_id": selected_arm_id,
        "selected_arm_key": selected_arm_key,
        "context_snapshot": context_snapshot,
        "reasoning": reasoning,
        "confidence": round(float(confidence), 6),
        "alternatives_considered": alternatives_considered,
        "created_at": created_at,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass
class DecisionRecord:
    """Immutable audit log entry with single-write delayed reward attribution."""

    decision_id: str
    workflow_id: str
    run_id: str
    decision_type: str
    decision: dict[str, Any]
    context_snapshot: dict[str, Any]
    reasoning: str
    confidence: float
    alternatives_considered: list[dict[str, Any]] = field(default_factory=list)
    step_id: str | None = None
    policy_version_id: str | None = None
    selected_arm_id: str | None = None
    selected_arm_key: str | None = None
    outcome: str = "pending"
    reward: float | None = None
    reward_attributed_at: str | None = None
    created_at: str = field(default_factory=utc_now_iso)
    record_hash: str = ""

    def __post_init__(self) -> None:
        if not self.record_hash:
            self.record_hash = self.expected_hash()

    def expected_hash(self) -> str:
        return compute_decision_hash(
            decision_id=self.decision_id,
            workflow_id=self.workflow_id,
            run_id=self.run_id,
            step_id=self.step_id,
            decision_type=self.decision_type,
            policy_version_id=self.policy_version_id,
            decision=self.decision,
            selected_arm_id=self.selected_arm_id,
            selected_arm_key=self.selected_arm_key,
            context_snapshot=self.context_snapshot,
            reasoning=self.reasoning,
            confidence=self.confidence,
            alternatives_considered=self.alternatives_considered,
            created_at=self.created_at,
        )

    def verify_integrity(self) -> bool:
        """Return True if stored ``record_hash`` matches immutable decision-time fields."""
        return self.record_hash == self.expected_hash()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "workflow_id": self.workflow_id,
            "run_id": self.run_id,
            "step_id": self.step_id,
            "decision_type": self.decision_type,
            "policy_version_id": self.policy_version_id,
            "decision": dict(self.decision),
            "selected_arm_id": self.selected_arm_id,
            "selected_arm_key": self.selected_arm_key,
            "context_snapshot": dict(self.context_snapshot),
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "alternatives_considered": list(self.alternatives_considered),
            "outcome": self.outcome,
            "reward": self.reward,
            "reward_attributed_at": self.reward_attributed_at,
            "created_at": self.created_at,
            "record_hash": self.record_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionRecord:
        return cls(
            decision_id=str(data["decision_id"]),
            workflow_id=str(data["workflow_id"]),
            run_id=str(data["run_id"]),
            step_id=data.get("step_id"),
            decision_type=str(data["decision_type"]),
            policy_version_id=data.get("policy_version_id"),
            decision=dict(data.get("decision") or {}),
            selected_arm_id=data.get("selected_arm_id"),
            selected_arm_key=data.get("selected_arm_key"),
            context_snapshot=dict(data.get("context_snapshot") or {}),
            reasoning=str(data.get("reasoning", "")),
            confidence=float(data.get("confidence", 0.0)),
            alternatives_considered=list(data.get("alternatives_considered") or []),
            outcome=str(data.get("outcome", "pending")),
            reward=float(data["reward"]) if data.get("reward") is not None else None,
            reward_attributed_at=data.get("reward_attributed_at"),
            created_at=str(data.get("created_at") or utc_now_iso()),
            record_hash=str(data.get("record_hash", "")),
        )


@dataclass(frozen=True)
class WorkflowSignal:
    """Delayed outcome signals observed after a workflow step runs."""

    run_id: str
    step_id: str | None = None
    executed: bool = True
    acknowledged: bool = False
    engaged: bool = False
    positive_response: bool = False
    goal_completed: bool = False
    failed_delivery: bool = False
    opted_out: bool = False
    abuse_report: bool = False
    occurred_at: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)
