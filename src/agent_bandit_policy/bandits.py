"""Pure-Python contextual bandits with deterministic seeding and bounded exploration."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .types import BanditArm, BanditContext, ContextBucketStats, utc_now_iso


@dataclass(frozen=True)
class ExplorationBounds:
    """Safety guardrails bounding arm selection probabilities and cold-start warm-up."""

    min_arm_probability: float = 0.0
    max_arm_probability: float = 1.0
    min_pulls_per_arm: int = 0
    exploration_temperature: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_arm_probability <= 1.0:
            raise ValueError("min_arm_probability must be in [0.0, 1.0].")
        if not 0.0 < self.max_arm_probability <= 1.0:
            raise ValueError("max_arm_probability must be in (0.0, 1.0].")
        if self.min_arm_probability > self.max_arm_probability:
            raise ValueError("min_arm_probability cannot exceed max_arm_probability.")
        if self.min_pulls_per_arm < 0:
            raise ValueError("min_pulls_per_arm must be non-negative.")
        if self.exploration_temperature <= 0.0:
            raise ValueError("exploration_temperature must be positive.")


@dataclass(frozen=True)
class ArmSelection:
    """Result of one bandit selection call with bounded selection probabilities."""

    arm: BanditArm
    probability: float
    arm_probabilities: dict[str, float]
    cold_start_forced: bool = False


class RewardNormalizer:
    """Map raw workflow rewards onto [0.0, 1.0] for Beta posterior updates."""

    def __init__(self, *, min_reward: float = -2.0, max_reward: float = 3.0) -> None:
        if max_reward <= min_reward:
            raise ValueError("max_reward must be strictly greater than min_reward.")
        self.min_reward = float(min_reward)
        self.max_reward = float(max_reward)

    def normalize(self, reward: float) -> float:
        value = float(reward)
        if value <= self.min_reward:
            return 0.0
        if value >= self.max_reward:
            return 1.0
        return (value - self.min_reward) / (self.max_reward - self.min_reward)


def project_bounded_simplex(
    raw_probs: Sequence[float],
    *,
    floor: float,
    ceiling: float,
) -> list[float]:
    """Project a probability vector onto ``{q : sum(q) == 1, floor <= q_i <= ceiling}``.

    If ``floor * n > 1`` or ``ceiling * n < 1`` because of the arm count ``n``,
    clamps the infeasible bound to ``1 / n`` so the simplex remains non-empty.
    """
    n = len(raw_probs)
    if n == 0:
        raise ValueError("Cannot project an empty probability vector.")
    if n == 1:
        return [1.0]

    eff_floor = min(floor, 1.0 / n)
    eff_ceiling = max(ceiling, 1.0 / n)

    total = sum(raw_probs)
    base = [p / total for p in raw_probs] if total > 0.0 else [1.0 / n] * n

    lo = eff_floor - max(base) - 1.0
    hi = eff_ceiling - min(base) + 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = sum(min(eff_ceiling, max(eff_floor, p + mid)) for p in base)
        if s < 1.0:
            lo = mid
        else:
            hi = mid

    lam = 0.5 * (lo + hi)
    projected = [min(eff_ceiling, max(eff_floor, p + lam)) for p in base]
    # Normalize rounding error on the last float digit.
    residual = 1.0 - sum(projected)
    if abs(residual) > 0.0:
        for idx in range(n):
            candidate = projected[idx] + residual
            if eff_floor <= candidate <= eff_ceiling:
                projected[idx] = candidate
                break
    return projected


def _sample_categorical(
    rng: random.Random, probs: Sequence[float]
) -> int:
    draw = rng.random()
    cumulative = 0.0
    for index, prob in enumerate(probs):
        cumulative += prob
        if draw <= cumulative:
            return index
    return len(probs) - 1


def _matches_context_filters(
    filters: dict[str, Any], features: dict[str, Any]
) -> bool:
    for key, expected in filters.items():
        actual = features.get(key)
        if isinstance(expected, (list, tuple, set, frozenset)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class BaseBandit(ABC):
    """Abstract base class for pure-Python seeded bandits with bounded exploration."""

    def __init__(
        self,
        *,
        bounds: ExplorationBounds | None = None,
        normalizer: RewardNormalizer | None = None,
        seed: int | None = None,
    ) -> None:
        self.bounds = bounds or ExplorationBounds()
        self.normalizer = normalizer or RewardNormalizer()
        self._rng = random.Random(seed)

    def filter_valid_arms(
        self, arms: Sequence[BanditArm], context: BanditContext
    ) -> list[BanditArm]:
        valid: list[BanditArm] = []
        valid_keys = set(context.valid_arms)
        for arm in arms:
            if not arm.is_active:
                continue
            if valid_keys and arm.arm_key not in valid_keys:
                continue
            if arm.context_filters and not _matches_context_filters(
                arm.context_filters, context.features
            ):
                continue
            valid.append(arm)
        return valid

    @abstractmethod
    def select_arm(
        self, context: BanditContext, arms: Sequence[BanditArm]
    ) -> ArmSelection:
        """Select one valid arm and return its bounded selection probability."""

    @abstractmethod
    def update_arm(
        self,
        arm: BanditArm,
        reward: float,
        context: BanditContext | None = None,
    ) -> BanditArm:
        """Update arm posterior statistics from an observed reward."""


class ThompsonSamplingBandit(BaseBandit):
    """Seeded Beta-Bernoulli Thompson sampling with bounded exploration guardrails."""

    def __init__(
        self,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        bounds: ExplorationBounds | None = None,
        normalizer: RewardNormalizer | None = None,
        monte_carlo_samples: int = 256,
        seed: int | None = None,
    ) -> None:
        super().__init__(bounds=bounds, normalizer=normalizer, seed=seed)
        if prior_alpha <= 0.0 or prior_beta <= 0.0:
            raise ValueError("prior_alpha and prior_beta must be positive.")
        if monte_carlo_samples < 16:
            raise ValueError("monte_carlo_samples must be at least 16.")
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.monte_carlo_samples = monte_carlo_samples

    def _effective_beta_params(
        self, arm: BanditArm, context: BanditContext
    ) -> tuple[float, float]:
        """Compute temperature-scaled Beta(alpha, beta) parameters.

        Higher ``exploration_temperature`` reduces posterior concentration toward
        the prior, widening variance and increasing exploration.
        """
        temp = self.bounds.exploration_temperature
        alpha = max(0.05, self.prior_alpha + (arm.alpha - self.prior_alpha) / temp)
        beta = max(0.05, self.prior_beta + (arm.beta - self.prior_beta) / temp)
        return alpha, beta

    def _estimate_thompson_probs(
        self, valid_arms: Sequence[BanditArm], context: BanditContext
    ) -> list[float]:
        params = [self._effective_beta_params(arm, context) for arm in valid_arms]
        wins = [0] * len(valid_arms)
        for _ in range(self.monte_carlo_samples):
            best_idx = 0
            best_val = -1.0
            for idx, (alpha, beta) in enumerate(params):
                draw = self._rng.betavariate(alpha, beta)
                if draw > best_val:
                    best_val = draw
                    best_idx = idx
            wins[best_idx] += 1
        return [count / self.monte_carlo_samples for count in wins]

    def select_arm(
        self, context: BanditContext, arms: Sequence[BanditArm]
    ) -> ArmSelection:
        valid_arms = self.filter_valid_arms(arms, context)
        if not valid_arms:
            raise ValueError(
                f"No valid arms for workflow={context.workflow_id!r}, "
                f"arm_type={context.arm_type!r}."
            )

        # Cold-start warm-up floor: guarantee every arm gets at least min_pulls_per_arm.
        if self.bounds.min_pulls_per_arm > 0:
            under_pulled = [
                arm for arm in valid_arms if arm.pulls < self.bounds.min_pulls_per_arm
            ]
            if under_pulled:
                under_pulled.sort(key=lambda item: (item.pulls, item.arm_key))
                chosen = under_pulled[0]
                prob_map = {
                    arm.arm_key: (1.0 if arm.arm_key == chosen.arm_key else 0.0)
                    for arm in valid_arms
                }
                return ArmSelection(
                    arm=chosen,
                    probability=1.0,
                    arm_probabilities=prob_map,
                    cold_start_forced=True,
                )

        raw_probs = self._estimate_thompson_probs(valid_arms, context)
        bounded_probs = project_bounded_simplex(
            raw_probs,
            floor=self.bounds.min_arm_probability,
            ceiling=self.bounds.max_arm_probability,
        )
        chosen_idx = _sample_categorical(self._rng, bounded_probs)
        chosen = valid_arms[chosen_idx]
        prob_map = {
            arm.arm_key: round(prob, 6)
            for arm, prob in zip(valid_arms, bounded_probs)
        }
        return ArmSelection(
            arm=chosen,
            probability=round(bounded_probs[chosen_idx], 6),
            arm_probabilities=prob_map,
            cold_start_forced=False,
        )

    def update_arm(
        self,
        arm: BanditArm,
        reward: float,
        context: BanditContext | None = None,
    ) -> BanditArm:
        normalized = self.normalizer.normalize(reward)
        arm.alpha = round(arm.alpha + normalized, 6)
        arm.beta = round(arm.beta + (1.0 - normalized), 6)
        arm.pulls += 1
        arm.total_reward = round(arm.total_reward + float(reward), 6)
        arm.last_pulled_at = utc_now_iso()
        arm.refresh_metrics()
        return arm


class ContextualBandit(ThompsonSamplingBandit):
    """Context-aware Thompson sampling using hierarchical similarity-weighted Beta posteriors.

    Each arm stores global ``(alpha, beta)`` parameters plus per-context-bucket
    posteriors in ``arm.context_stats``. At selection time, the effective Beta
    posterior pools the weighted global evidence with context-specific evidence
    weighted by feature similarity, so arms that succeed in one segment and fail
    in another specialize automatically without boosting poor performers.
    """

    DEFAULT_CONTEXT_FEATURES: tuple[str, ...] = (
        "segment",
        "fit_score",
        "workflow_mode",
        "engagement_level",
    )

    def __init__(
        self,
        *,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        bounds: ExplorationBounds | None = None,
        normalizer: RewardNormalizer | None = None,
        monte_carlo_samples: int = 256,
        use_context_adjustment: bool = True,
        global_pooling_weight: float = 0.25,
        context_evidence_weight: float = 1.5,
        context_features: Sequence[str] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
            bounds=bounds,
            normalizer=normalizer,
            monte_carlo_samples=monte_carlo_samples,
            seed=seed,
        )
        self.use_context_adjustment = use_context_adjustment
        self.global_pooling_weight = global_pooling_weight
        self.context_evidence_weight = context_evidence_weight
        self.context_features: tuple[str, ...] = (
            tuple(context_features)
            if context_features is not None
            else self.DEFAULT_CONTEXT_FEATURES
        )

    def _context_key(self, features: dict[str, Any]) -> str:
        parts = [str(features.get(name, "unknown")) for name in self.context_features]
        return "|".join(parts)

    def _context_similarity(
        self, current: dict[str, Any], historical: dict[str, Any]
    ) -> float:
        if not current or not historical:
            return 0.0
        matches = 0.0
        total = 0
        for feature in self.context_features:
            if feature not in current or feature not in historical:
                continue
            total += 1
            val1 = current[feature]
            val2 = historical[feature]
            if val1 == val2:
                matches += 1.0
            elif (
                isinstance(val1, (int, float))
                and not isinstance(val1, bool)
                and isinstance(val2, (int, float))
                and not isinstance(val2, bool)
            ):
                scale = max(abs(float(val1)), abs(float(val2)), 1.0)
                if abs(float(val1) - float(val2)) / scale < 0.2:
                    matches += 0.5
        if total == 0:
            return 0.0
        return matches / total

    def _effective_beta_params(
        self, arm: BanditArm, context: BanditContext
    ) -> tuple[float, float]:
        if not self.use_context_adjustment or not arm.context_stats:
            return super()._effective_beta_params(arm, context)

        ctx_alpha_delta = 0.0
        ctx_beta_delta = 0.0
        total_sim = 0.0

        for stats in arm.context_stats.values():
            sim = self._context_similarity(context.features, stats.features)
            if sim <= 0.0:
                continue
            ctx_alpha_delta += sim * max(0.0, stats.alpha - self.prior_alpha)
            ctx_beta_delta += sim * max(0.0, stats.beta - self.prior_beta)
            total_sim += sim

        if total_sim <= 0.0:
            return super()._effective_beta_params(arm, context)

        global_alpha_delta = max(0.0, arm.alpha - self.prior_alpha)
        global_beta_delta = max(0.0, arm.beta - self.prior_beta)

        pooled_alpha = (
            self.prior_alpha
            + self.global_pooling_weight * global_alpha_delta
            + self.context_evidence_weight * ctx_alpha_delta
        )
        pooled_beta = (
            self.prior_beta
            + self.global_pooling_weight * global_beta_delta
            + self.context_evidence_weight * ctx_beta_delta
        )

        temp = self.bounds.exploration_temperature
        alpha = max(0.05, self.prior_alpha + (pooled_alpha - self.prior_alpha) / temp)
        beta = max(0.05, self.prior_beta + (pooled_beta - self.prior_beta) / temp)
        return alpha, beta

    def update_arm(
        self,
        arm: BanditArm,
        reward: float,
        context: BanditContext | None = None,
    ) -> BanditArm:
        super().update_arm(arm, reward, context)
        if context is not None and self.use_context_adjustment:
            normalized = self.normalizer.normalize(reward)
            key = self._context_key(context.features)
            bucket = arm.context_stats.get(key)
            if bucket is None:
                bucket = ContextBucketStats(
                    context_key=key,
                    features={
                        k: context.features[k]
                        for k in self.context_features
                        if k in context.features
                    },
                    alpha=self.prior_alpha,
                    beta=self.prior_beta,
                )
                arm.context_stats[key] = bucket
            bucket.alpha = round(bucket.alpha + normalized, 6)
            bucket.beta = round(bucket.beta + (1.0 - normalized), 6)
            bucket.pulls += 1
            bucket.total_reward = round(bucket.total_reward + float(reward), 6)
            bucket.avg_reward = round(bucket.total_reward / bucket.pulls, 6)
        return arm


@dataclass
class EpsilonGreedyBandit(BaseBandit):
    """Deterministic seeded epsilon-greedy baseline respecting ``ExplorationBounds``."""

    epsilon: float = 0.15
    bounds: ExplorationBounds = field(default_factory=ExplorationBounds)
    normalizer: RewardNormalizer = field(default_factory=RewardNormalizer)
    seed: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0.0, 1.0].")
        super().__init__(bounds=self.bounds, normalizer=self.normalizer, seed=self.seed)

    def select_arm(
        self, context: BanditContext, arms: Sequence[BanditArm]
    ) -> ArmSelection:
        valid_arms = self.filter_valid_arms(arms, context)
        if not valid_arms:
            raise ValueError(
                f"No valid arms for workflow={context.workflow_id!r}, "
                f"arm_type={context.arm_type!r}."
            )

        if self.bounds.min_pulls_per_arm > 0:
            under_pulled = [
                arm for arm in valid_arms if arm.pulls < self.bounds.min_pulls_per_arm
            ]
            if under_pulled:
                under_pulled.sort(key=lambda item: (item.pulls, item.arm_key))
                chosen = under_pulled[0]
                return ArmSelection(
                    arm=chosen,
                    probability=1.0,
                    arm_probabilities={
                        arm.arm_key: (1.0 if arm.arm_key == chosen.arm_key else 0.0)
                        for arm in valid_arms
                    },
                    cold_start_forced=True,
                )

        n = len(valid_arms)
        best_score = max(
            (arm.avg_reward if arm.avg_reward is not None else 0.0) for arm in valid_arms
        )
        best_indices = [
            i
            for i, arm in enumerate(valid_arms)
            if (arm.avg_reward if arm.avg_reward is not None else 0.0) == best_score
        ]
        raw_probs = [self.epsilon / n] * n
        exploit_share = (1.0 - self.epsilon) / len(best_indices)
        for idx in best_indices:
            raw_probs[idx] += exploit_share

        bounded_probs = project_bounded_simplex(
            raw_probs,
            floor=self.bounds.min_arm_probability,
            ceiling=self.bounds.max_arm_probability,
        )
        chosen_idx = _sample_categorical(self._rng, bounded_probs)
        chosen = valid_arms[chosen_idx]
        return ArmSelection(
            arm=chosen,
            probability=round(bounded_probs[chosen_idx], 6),
            arm_probabilities={
                arm.arm_key: round(prob, 6)
                for arm, prob in zip(valid_arms, bounded_probs)
            },
            cold_start_forced=False,
        )

    def update_arm(
        self,
        arm: BanditArm,
        reward: float,
        context: BanditContext | None = None,
    ) -> BanditArm:
        normalized = self.normalizer.normalize(reward)
        arm.alpha = round(arm.alpha + normalized, 6)
        arm.beta = round(arm.beta + (1.0 - normalized), 6)
        arm.pulls += 1
        arm.total_reward = round(arm.total_reward + float(reward), 6)
        arm.last_pulled_at = utc_now_iso()
        arm.refresh_metrics()
        return arm
