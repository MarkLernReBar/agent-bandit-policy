"""Bounded next-step and stop/continue decision policies for multi-step workflows."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .bandits import BaseBandit, ContextualBandit, ExplorationBounds
from .store import DecisionStore
from .types import BanditArm, BanditContext, DecisionContext, PolicyDecision


class BasePolicy(ABC):
    """Abstract base class for pure workflow decision policies."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config or {})

    @abstractmethod
    def decide(self, context: DecisionContext) -> PolicyDecision:
        """Evaluate ``context`` and return an explainable ``PolicyDecision``."""

    def validate_context(self, context: DecisionContext) -> None:
        if not context.run_id:
            raise ValueError("DecisionContext must have a non-empty run_id.")
        if not context.workflow_id:
            raise ValueError("DecisionContext must have a non-empty workflow_id.")

    def calculate_engagement_score(self, context: DecisionContext) -> float:
        """Return weighted interaction score in [0.0, 1.0]."""
        if context.steps_executed <= 0:
            return 0.0
        weights = {"conversion": 1.0, "interaction": 0.5, "ack": 0.2}
        score = (
            context.conversion_rate * weights["conversion"]
            + context.interaction_rate * weights["interaction"]
            + context.ack_rate * weights["ack"]
        )
        return min(1.0, score / sum(weights.values()))

    def calculate_fatigue_score(self, context: DecisionContext) -> float:
        """Return workflow fatigue score in [0.0, 1.0] based on step volume and recency."""
        if context.steps_executed <= 0:
            return 0.0
        base_fatigue = min(1.0, context.steps_executed / 10.0)
        engagement = self.calculate_engagement_score(context)
        adjusted = base_fatigue * (1.0 - engagement * 0.5)
        if (
            context.last_signal
            and context.days_since_last_step is not None
            and context.days_since_last_step < 3
        ):
            adjusted *= 0.7
        return round(min(1.0, adjusted), 6)

    def classify_engagement_level(self, context: DecisionContext) -> str:
        score = self.calculate_engagement_score(context)
        if score >= 0.7:
            return "high"
        if score >= 0.3:
            return "medium"
        if score > 0.0:
            return "low"
        return "none"


class NextStepPolicy(BasePolicy):
    """Select the next workflow action/arm using a contextual bandit and store."""

    def __init__(
        self,
        store: DecisionStore,
        *,
        bandit: BaseBandit | None = None,
        arm_type: str = "next_step",
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.store = store
        self.arm_type = arm_type
        if bandit is not None:
            self.bandit: BaseBandit = bandit
        else:
            bounds = ExplorationBounds(
                min_arm_probability=float(self.config.get("min_arm_probability", 0.05)),
                max_arm_probability=float(self.config.get("max_arm_probability", 0.90)),
                min_pulls_per_arm=int(self.config.get("min_pulls_per_arm", 3)),
                exploration_temperature=float(
                    self.config.get("exploration_temperature", 1.0)
                ),
            )
            self.bandit = ContextualBandit(
                bounds=bounds,
                use_context_adjustment=bool(
                    self.config.get("use_context_adjustment", True)
                ),
                seed=self.config.get("seed"),
            )

    def build_bandit_context(self, context: DecisionContext) -> BanditContext:
        features: dict[str, Any] = {
            "segment": context.segment or "unknown",
            "fit_score": context.fit_score if context.fit_score is not None else 0.5,
            "workflow_mode": context.workflow_mode or "standard",
            "engagement_level": self.classify_engagement_level(context),
            "steps_executed": context.steps_executed,
            "last_signal": context.last_signal or "none",
            **context.custom_features,
        }
        return BanditContext(
            workflow_id=context.workflow_id,
            arm_type=self.arm_type,
            features=features,
            valid_arms=(),
            metadata={"run_id": context.run_id},
        )

    def decide(self, context: DecisionContext) -> PolicyDecision:
        self.validate_context(context)
        bandit_context = self.build_bandit_context(context)
        arms = self.store.list_arms(
            context.workflow_id, arm_type=self.arm_type, active_only=True
        )
        valid_arms = self.bandit.filter_valid_arms(arms, bandit_context)
        if not valid_arms:
            return PolicyDecision(
                decision={"action": "continue_default"},
                decision_type=self.arm_type,
                confidence=0.5,
                reasoning="No active arms matched this context; using default next step.",
                alternatives=(),
                metadata={"fallback": True},
            )

        selection = self.bandit.select_arm(bandit_context, valid_arms)
        selected = selection.arm
        alternatives = self._build_alternatives(valid_arms, selected, selection.arm_probabilities)
        reasoning = self._build_reasoning(selected, selection.probability, context)

        decision_payload: dict[str, Any] = {
            "arm_id": selected.arm_id,
            "arm_key": selected.arm_key,
            "arm_type": selected.arm_type,
            **selected.arm_metadata,
        }
        return PolicyDecision(
            decision=decision_payload,
            decision_type=self.arm_type,
            confidence=selection.probability,
            reasoning=reasoning,
            alternatives=tuple(alternatives),
            metadata={
                "arm_pulls": selected.pulls,
                "arm_avg_reward": selected.avg_reward if selected.avg_reward is not None else 0.0,
                "cold_start_forced": selection.cold_start_forced,
                "arm_probabilities": selection.arm_probabilities,
            },
        )

    def _build_alternatives(
        self,
        arms: list[BanditArm],
        selected: BanditArm,
        arm_probabilities: dict[str, float],
    ) -> list[dict[str, Any]]:
        others = [arm for arm in arms if arm.arm_id != selected.arm_id]
        others.sort(
            key=lambda item: arm_probabilities.get(item.arm_key, 0.0), reverse=True
        )
        return [
            {
                "arm_key": arm.arm_key,
                "pulls": arm.pulls,
                "avg_reward": arm.avg_reward if arm.avg_reward is not None else 0.0,
                "selection_probability": arm_probabilities.get(arm.arm_key, 0.0),
                "confidence_lower": arm.confidence_lower,
                "confidence_upper": arm.confidence_upper,
            }
            for arm in others[:5]
        ]

    def _build_reasoning(
        self, arm: BanditArm, probability: float, context: DecisionContext
    ) -> str:
        parts = [
            f"Selected arm '{arm.arm_key}' with {probability * 100:.1f}% probability."
        ]
        if arm.pulls > 0 and arm.avg_reward is not None:
            parts.append(
                f"Historical stats: {arm.pulls} pulls, mean reward {arm.avg_reward:.3f}."
            )
        else:
            parts.append("Exploring under-sampled arm.")
        level = self.classify_engagement_level(context)
        parts.append(
            f"Engagement level: {level} ({context.steps_executed} steps executed)."
        )
        if context.segment:
            parts.append(f"Segment: {context.segment}.")
        return " ".join(parts)


class StopContinuePolicy(BasePolicy):
    """Bounded early-exit guardrail policy for multi-step workflow runs.

    Enforces hard caps and fatigue/non-engagement exit rules while honoring two
    structural invariants:
    1. ``has_next_step`` is three-state (``True`` / ``False`` / ``None`` = unknown);
       only explicit ``False`` stops for end-of-workflow.
    2. ``current_step_number`` is never compared against ``total_steps`` so
       sparse step numbering (e.g., steps 1, 5, 9) never triggers premature stops
       or emits negative remaining step counts.
    """

    TERMINAL_NEGATIVE_SIGNALS: frozenset[str] = frozenset({"opted_out", "abuse_report"})

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self.max_steps_without_engagement: int = int(
            self.config.get("max_steps_without_engagement", 5)
        )
        self.fatigue_threshold: float = float(self.config.get("fatigue_threshold", 0.8))
        self.min_engagement_score: float = float(
            self.config.get("min_engagement_score", 0.1)
        )
        self.min_steps_before_low_engagement_stop: int = int(
            self.config.get("min_steps_before_low_engagement_stop", 3)
        )
        self.max_total_steps: int = int(self.config.get("max_total_steps", 10))

    def decide(self, context: DecisionContext) -> PolicyDecision:
        self.validate_context(context)

        hard_stop, reason, guardrail = self._check_hard_stops(context)
        if hard_stop:
            return self._build_stop_decision(
                reason=reason,
                guardrail=guardrail,
                confidence=1.0,
                context=context,
            )

        soft_stop, reason, guardrail, confidence = self._check_engagement_stops(context)
        if soft_stop:
            return self._build_stop_decision(
                reason=reason,
                guardrail=guardrail,
                confidence=confidence,
                context=context,
            )

        return self._build_continue_decision(context)

    def _check_hard_stops(self, context: DecisionContext) -> tuple[bool, str, str]:
        if context.terminal_signal in self.TERMINAL_NEGATIVE_SIGNALS:
            return (
                True,
                f"Terminal negative signal observed: {context.terminal_signal}.",
                "terminal_signal",
            )
        if context.steps_executed >= self.max_total_steps:
            return (
                True,
                f"Reached maximum step cap of {self.max_total_steps} steps.",
                "max_total_steps",
            )
        if context.has_next_step is False:
            return (
                True,
                "Workflow scheduler reported no remaining next step.",
                "end_of_workflow",
            )
        return False, "", ""

    def _check_engagement_stops(
        self, context: DecisionContext
    ) -> tuple[bool, str, str, float]:
        engagement_score = self.calculate_engagement_score(context)
        fatigue_score = self.calculate_fatigue_score(context)

        if fatigue_score >= self.fatigue_threshold:
            return (
                True,
                f"Fatigue score {fatigue_score:.2f} reached threshold {self.fatigue_threshold:.2f}.",
                "fatigue_threshold",
                min(1.0, fatigue_score),
            )

        unacknowledged = max(0, context.steps_executed - context.steps_acknowledged)
        if unacknowledged >= self.max_steps_without_engagement:
            return (
                True,
                f"No acknowledgement across {unacknowledged} steps.",
                "max_steps_without_engagement",
                0.85,
            )

        if (
            context.steps_executed >= self.min_steps_before_low_engagement_stop
            and engagement_score < self.min_engagement_score
        ):
            return (
                True,
                (
                    f"Low engagement score ({engagement_score:.2f}) after "
                    f"{context.steps_executed} steps."
                ),
                "min_engagement_score",
                0.75,
            )

        return False, "", "", 0.0

    def _build_stop_decision(
        self,
        *,
        reason: str,
        guardrail: str,
        confidence: float,
        context: DecisionContext,
    ) -> PolicyDecision:
        engagement = self.calculate_engagement_score(context)
        fatigue = self.calculate_fatigue_score(context)
        reasoning = (
            f"Stop workflow run. {reason} Summary: {context.steps_executed} executed, "
            f"{context.steps_acknowledged} acknowledged ({context.ack_rate * 100:.0f}%), "
            f"{context.steps_converted} converted ({context.conversion_rate * 100:.0f}%)."
        )
        return PolicyDecision(
            decision={"action": "stop", "reason": reason, "guardrail": guardrail},
            decision_type="stop_continue",
            confidence=round(confidence, 6),
            reasoning=reasoning,
            alternatives=({"action": "continue", "risk": "excess step spend or opt-out"},),
            metadata={
                "guardrail": guardrail,
                "engagement_score": round(engagement, 6),
                "fatigue_score": fatigue,
                "steps_executed": context.steps_executed,
                "steps_remaining": context.steps_after_current_step,
            },
        )

    def _build_continue_decision(self, context: DecisionContext) -> PolicyDecision:
        engagement = self.calculate_engagement_score(context)
        fatigue = self.calculate_fatigue_score(context)
        confidence = max(0.5, min(0.95, (engagement + (1.0 - fatigue)) / 2.0))
        total_label = str(context.total_steps) if context.total_steps else "unknown"
        reasoning = (
            f"Continue workflow run. Executed {context.steps_executed} of {total_label} "
            f"steps with engagement {engagement:.2f} and fatigue {fatigue:.2f}."
        )
        return PolicyDecision(
            decision={"action": "continue"},
            decision_type="stop_continue",
            confidence=round(confidence, 6),
            reasoning=reasoning,
            alternatives=(
                {
                    "action": "stop",
                    "reason": "Early exit to preserve budget",
                    "confidence": round(1.0 - confidence, 6),
                },
            ),
            metadata={
                "engagement_score": round(engagement, 6),
                "fatigue_score": fatigue,
                "steps_executed": context.steps_executed,
                "steps_remaining": context.steps_after_current_step,
            },
        )
