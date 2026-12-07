"""Orchestration engine, pure context builder, and delayed reward attribution service."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .bandits import BaseBandit, ContextualBandit
from .policies import NextStepPolicy, StopContinuePolicy
from .store import DecisionStore
from .types import (
    BanditArm,
    BanditContext,
    DecisionContext,
    DecisionRecord,
    PolicyDecision,
    PolicyVersion,
    WorkflowSignal,
    utc_now_iso,
)


@dataclass(frozen=True)
class RewardConfig:
    """Mapping from workflow outcome signals to numeric rewards with negative-override priority."""

    goal_completed: float = 3.0
    positive_response: float = 1.0
    engaged: float = 0.2
    acknowledged: float = 0.1
    executed: float = 0.0
    failed_delivery: float = -0.5
    opted_out: float = -2.0
    abuse_report: float = -5.0

    def determine_outcome(self, signal: WorkflowSignal) -> str:
        """Resolve one canonical outcome label; terminal negatives override positive signals."""
        if signal.abuse_report:
            return "abuse_report"
        if signal.opted_out:
            return "opted_out"
        if signal.failed_delivery:
            return "failed_delivery"
        if signal.goal_completed:
            return "goal_completed"
        if signal.positive_response:
            return "positive_response"
        if signal.engaged:
            return "engaged"
        if signal.acknowledged:
            return "acknowledged"
        if signal.executed:
            return "executed"
        return "pending"

    def calculate_reward(self, signal: WorkflowSignal) -> float:
        """Return the scalar reward matching ``determine_outcome(signal)``."""
        outcome = self.determine_outcome(signal)
        weights = {
            "abuse_report": self.abuse_report,
            "opted_out": self.opted_out,
            "failed_delivery": self.failed_delivery,
            "goal_completed": self.goal_completed,
            "positive_response": self.positive_response,
            "engaged": self.engaged,
            "acknowledged": self.acknowledged,
            "executed": self.executed,
            "pending": 0.0,
        }
        return float(weights[outcome])


@dataclass(frozen=True)
class AttributionResult:
    """Receipt from attributing a delayed reward to one logged decision."""

    decision_id: str
    attributed: bool
    outcome: str
    reward: float
    arm_updated: bool
    policy_updated: bool


@dataclass(frozen=True)
class AuditVerificationReport:
    """Result of verifying SHA-256 digests across persisted decision records."""

    total_records: int
    verified_records: int
    tampered_decision_ids: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.tampered_decision_ids) == 0


@dataclass(frozen=True)
class StepEvent:
    """One observed historical step execution event used by ``ContextBuilder``."""

    executed: bool = True
    acknowledged: bool = False
    interacted: bool = False
    converted: bool = False
    terminal_signal: str | None = None
    days_ago: int | None = None


class ContextBuilder:
    """Pure-Python builder assembling ``DecisionContext`` from structured runtime snapshots."""

    def build(
        self,
        *,
        run_id: str,
        workflow_id: str,
        actor_id: str | None = None,
        current_step_number: int | None = None,
        total_steps: int = 0,
        has_next_step: bool | None = None,
        steps_after_current_step: int | None = None,
        attributes: Mapping[str, Any] | None = None,
        events: Sequence[StepEvent] = (),
        preferred_arms: Sequence[str] = (),
        avoided_arms: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> DecisionContext:
        attrs = dict(attributes or {})
        steps_executed = sum(1 for ev in events if ev.executed)
        steps_acknowledged = sum(1 for ev in events if ev.acknowledged)
        steps_interacted = sum(1 for ev in events if ev.interacted)
        steps_converted = sum(1 for ev in events if ev.converted)

        ack_rate = (steps_acknowledged / steps_executed) if steps_executed > 0 else 0.0
        interaction_rate = (steps_interacted / steps_executed) if steps_executed > 0 else 0.0
        conversion_rate = (steps_converted / steps_executed) if steps_executed > 0 else 0.0

        last_signal: str | None = None
        if steps_converted > 0:
            last_signal = "conversion"
        elif steps_interacted > 0:
            last_signal = "interaction"
        elif steps_acknowledged > 0:
            last_signal = "ack"

        terminal_signal = next(
            (ev.terminal_signal for ev in reversed(events) if ev.terminal_signal), None
        )
        days_candidates = [ev.days_ago for ev in events if ev.days_ago is not None]
        days_since_last = min(days_candidates) if days_candidates else None

        known_keys = {"segment", "fit_score", "org_size", "vertical", "workflow_mode"}
        custom_features = {k: v for k, v in attrs.items() if k not in known_keys}

        return DecisionContext(
            run_id=run_id,
            workflow_id=workflow_id,
            actor_id=actor_id,
            current_step_number=current_step_number,
            segment=str(attrs["segment"]) if attrs.get("segment") is not None else None,
            fit_score=float(attrs["fit_score"]) if attrs.get("fit_score") is not None else None,
            org_size=int(attrs["org_size"]) if attrs.get("org_size") is not None else None,
            vertical=str(attrs["vertical"]) if attrs.get("vertical") is not None else None,
            workflow_mode=(
                str(attrs["workflow_mode"]) if attrs.get("workflow_mode") is not None else None
            ),
            steps_executed=steps_executed,
            steps_acknowledged=steps_acknowledged,
            steps_interacted=steps_interacted,
            steps_converted=steps_converted,
            last_signal=last_signal,
            days_since_last_step=days_since_last,
            ack_rate=round(ack_rate, 6),
            interaction_rate=round(interaction_rate, 6),
            conversion_rate=round(conversion_rate, 6),
            terminal_signal=terminal_signal,
            total_steps=total_steps,
            has_next_step=has_next_step,
            steps_after_current_step=steps_after_current_step,
            preferred_arms=list(preferred_arms),
            avoided_arms=list(avoided_arms),
            custom_features=custom_features,
            metadata=dict(metadata or {}),
        )


@dataclass
class DecisionEngine:
    """Main orchestration layer connecting policies, contextual bandits, and audit storage."""

    store: DecisionStore
    next_step_policy: NextStepPolicy | None = None
    stop_continue_policy: StopContinuePolicy | None = None
    reward_config: RewardConfig = field(default_factory=RewardConfig)
    context_builder: ContextBuilder = field(default_factory=ContextBuilder)

    def __post_init__(self) -> None:
        if self.next_step_policy is None:
            self.next_step_policy = NextStepPolicy(self.store)
        if self.stop_continue_policy is None:
            self.stop_continue_policy = StopContinuePolicy()

    def register_arm(
        self,
        *,
        workflow_id: str,
        arm_key: str,
        arm_type: str = "next_step",
        arm_id: str | None = None,
        context_filters: dict[str, Any] | None = None,
        arm_metadata: dict[str, Any] | None = None,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
    ) -> BanditArm:
        arm = BanditArm(
            arm_id=arm_id or f"arm-{uuid.uuid4().hex[:12]}",
            workflow_id=workflow_id,
            arm_type=arm_type,
            arm_key=arm_key,
            alpha=prior_alpha,
            beta=prior_beta,
            context_filters=dict(context_filters or {}),
            arm_metadata=dict(arm_metadata or {}),
        )
        return self.store.upsert_arm(arm)

    def register_policy_version(
        self,
        *,
        workflow_id: str,
        policy_type: str,
        version: int,
        config: dict[str, Any] | None = None,
        status: str = "active",
        description: str = "",
        version_id: str | None = None,
    ) -> PolicyVersion:
        pv = PolicyVersion(
            version_id=version_id or f"pv-{uuid.uuid4().hex[:12]}",
            workflow_id=workflow_id,
            policy_type=policy_type,
            version=version,
            status=status,
            config=dict(config or {}),
            description=description,
        )
        return self.store.save_policy_version(pv)

    def decide_stop_continue(
        self, context: DecisionContext, *, step_id: str | None = None
    ) -> DecisionRecord:
        assert self.stop_continue_policy is not None
        decision = self.stop_continue_policy.decide(context)
        return self._persist_decision(context, decision, step_id=step_id)

    def decide_next_step(
        self, context: DecisionContext, *, step_id: str | None = None
    ) -> DecisionRecord:
        assert self.next_step_policy is not None
        decision = self.next_step_policy.decide(context)
        return self._persist_decision(context, decision, step_id=step_id)

    def _persist_decision(
        self,
        context: DecisionContext,
        policy_decision: PolicyDecision,
        *,
        step_id: str | None,
    ) -> DecisionRecord:
        active_pv = self.store.get_active_policy_version(
            context.workflow_id, policy_decision.decision_type
        )
        selected_arm_id = (
            str(policy_decision.decision["arm_id"])
            if "arm_id" in policy_decision.decision
            else None
        )
        selected_arm_key = (
            str(policy_decision.decision["arm_key"])
            if "arm_key" in policy_decision.decision
            else None
        )
        record = DecisionRecord(
            decision_id=f"dec-{uuid.uuid4().hex[:16]}",
            workflow_id=context.workflow_id,
            run_id=context.run_id,
            step_id=step_id,
            decision_type=policy_decision.decision_type,
            policy_version_id=active_pv.version_id if active_pv else None,
            decision=dict(policy_decision.decision),
            selected_arm_id=selected_arm_id,
            selected_arm_key=selected_arm_key,
            context_snapshot=context.to_dict(),
            reasoning=policy_decision.reasoning,
            confidence=policy_decision.confidence,
            alternatives_considered=[dict(item) for item in policy_decision.alternatives],
            outcome="pending",
            created_at=utc_now_iso(),
        )
        return self.store.append_decision(record)

    def attribute_reward(
        self,
        decision_id: str,
        *,
        outcome: str,
        reward: float,
        attributed_at: str | None = None,
    ) -> AttributionResult:
        """Idempotently attribute a delayed reward to a pending decision and update its arm."""
        transitioned, record = self.store.attribute_decision_outcome(
            decision_id,
            outcome=outcome,
            reward=reward,
            attributed_at=attributed_at,
        )
        if record is None:
            raise KeyError(f"DecisionRecord {decision_id!r} not found.")
        if not transitioned:
            return AttributionResult(
                decision_id=decision_id,
                attributed=False,
                outcome=record.outcome,
                reward=float(record.reward or 0.0),
                arm_updated=False,
                policy_updated=False,
            )

        arm_updated = False
        if record.selected_arm_id:
            arm = self.store.get_arm(record.selected_arm_id)
            if arm is not None:
                bandit = self._bandit_for_update()
                bandit_ctx = self._bandit_context_from_snapshot(record, arm.arm_type)
                bandit.update_arm(arm, reward, bandit_ctx)
                self.store.upsert_arm(arm)
                arm_updated = True

        policy_updated = False
        if record.policy_version_id:
            updated_pv = self.store.record_policy_reward(record.policy_version_id, reward)
            policy_updated = updated_pv is not None

        return AttributionResult(
            decision_id=decision_id,
            attributed=True,
            outcome=outcome,
            reward=round(float(reward), 6),
            arm_updated=arm_updated,
            policy_updated=policy_updated,
        )

    def attribute_run_signal(self, signal: WorkflowSignal) -> list[AttributionResult]:
        """Attribute a delayed ``WorkflowSignal`` to all pending decisions on ``signal.run_id``."""
        pending = self.store.list_pending_decisions(signal.run_id)
        if signal.step_id is not None:
            pending = [
                rec
                for rec in pending
                if rec.step_id is None or rec.step_id == signal.step_id
            ]
        outcome = self.reward_config.determine_outcome(signal)
        reward = self.reward_config.calculate_reward(signal)
        return [
            self.attribute_reward(
                rec.decision_id,
                outcome=outcome,
                reward=reward,
                attributed_at=signal.occurred_at,
            )
            for rec in pending
        ]

    def _bandit_for_update(self) -> BaseBandit:
        assert self.next_step_policy is not None
        return self.next_step_policy.bandit

    def _bandit_context_from_snapshot(
        self, record: DecisionRecord, arm_type: str
    ) -> BanditContext:
        snap = record.context_snapshot
        steps_executed = int(snap.get("steps_executed") or 0)
        ack_rate = float(snap.get("ack_rate") or 0.0)
        interaction_rate = float(snap.get("interaction_rate") or 0.0)
        conversion_rate = float(snap.get("conversion_rate") or 0.0)
        eng_score = (
            min(1.0, (conversion_rate * 1.0 + interaction_rate * 0.5 + ack_rate * 0.2) / 1.7)
            if steps_executed > 0
            else 0.0
        )
        if eng_score >= 0.7:
            eng_level = "high"
        elif eng_score >= 0.3:
            eng_level = "medium"
        elif eng_score > 0.0:
            eng_level = "low"
        else:
            eng_level = "none"

        features: dict[str, Any] = {
            "segment": snap.get("segment") or "unknown",
            "fit_score": snap.get("fit_score") if snap.get("fit_score") is not None else 0.5,
            "workflow_mode": snap.get("workflow_mode") or "standard",
            "engagement_level": eng_level,
            "steps_executed": steps_executed,
            "last_signal": snap.get("last_signal") or "none",
            **dict(snap.get("custom_features") or {}),
        }
        return BanditContext(
            workflow_id=record.workflow_id,
            arm_type=arm_type,
            features=features,
            valid_arms=(),
            metadata={"run_id": record.run_id, "decision_id": record.decision_id},
        )

    def get_decision_history(self, run_id: str, *, limit: int = 20) -> list[DecisionRecord]:
        return self.store.list_decisions(run_id=run_id, limit=limit)

    def get_policy_performance(
        self, workflow_id: str, decision_type: str
    ) -> dict[str, Any]:
        records = self.store.list_decisions(
            workflow_id=workflow_id, decision_type=decision_type
        )
        completed = [rec for rec in records if rec.reward is not None]
        if not completed:
            return {
                "workflow_id": workflow_id,
                "decision_type": decision_type,
                "total_decisions": len(records),
                "attributed_decisions": 0,
                "avg_reward": None,
                "outcome_distribution": {},
            }

        total_reward = sum(float(rec.reward or 0.0) for rec in completed)
        counts: dict[str, int] = {}
        for rec in completed:
            counts[rec.outcome] = counts.get(rec.outcome, 0) + 1
        outcome_dist = {
            outcome: {
                "count": count,
                "share": round(count / len(completed), 4),
            }
            for outcome, count in sorted(counts.items())
        }
        return {
            "workflow_id": workflow_id,
            "decision_type": decision_type,
            "total_decisions": len(records),
            "attributed_decisions": len(completed),
            "avg_reward": round(total_reward / len(completed), 4),
            "outcome_distribution": outcome_dist,
        }

    def verify_audit_integrity(
        self, workflow_id: str | None = None
    ) -> AuditVerificationReport:
        records = self.store.list_decisions(workflow_id=workflow_id)
        tampered = [rec.decision_id for rec in records if not rec.verify_integrity()]
        return AuditVerificationReport(
            total_records=len(records),
            verified_records=len(records) - len(tampered),
            tampered_decision_ids=tuple(tampered),
        )


DecisionService = DecisionEngine


def create_default_engine(
    store: DecisionStore, *, seed: int | None = None
) -> DecisionEngine:
    """Create a ``DecisionEngine`` wired with a seeded ``ContextualBandit``."""
    bandit = ContextualBandit(seed=seed)
    return DecisionEngine(
        store=store,
        next_step_policy=NextStepPolicy(store, bandit=bandit),
        stop_continue_policy=StopContinuePolicy(),
    )
