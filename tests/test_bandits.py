"""Behavioral tests for pure-Python Beta math, bounded exploration, and contextual bandits."""

from __future__ import annotations

import pytest

from agent_bandit_policy import (
    BanditArm,
    BanditContext,
    ContextualBandit,
    EpsilonGreedyBandit,
    ExplorationBounds,
    RewardNormalizer,
    ThompsonSamplingBandit,
    beta_credible_interval,
    beta_quantile,
    project_bounded_simplex,
)


def _arm(arm_key: str, *, alpha: float = 1.0, beta: float = 1.0, pulls: int = 0, **kw: object) -> BanditArm:
    return BanditArm(
        arm_id=f"id-{arm_key}",
        workflow_id="wf-1",
        arm_type="next_step",
        arm_key=arm_key,
        alpha=alpha,
        beta=beta,
        pulls=pulls,
        **kw,  # type: ignore[arg-type]
    )


def test_beta_credible_interval_matches_exact_analytical_cases() -> None:
    # Beta(1, 1) is Uniform(0, 1): 95% equal-tailed interval is exactly [0.025, 0.975].
    low, high = beta_credible_interval(1.0, 1.0, level=0.95)
    assert low == pytest.approx(0.025, abs=1e-4)
    assert high == pytest.approx(0.975, abs=1e-4)

    # Symmetric Beta(10, 10) has median exactly 0.5 and narrow symmetric tails.
    assert beta_quantile(0.5, 10.0, 10.0) == pytest.approx(0.5, abs=1e-5)
    sym_low, sym_high = beta_credible_interval(10.0, 10.0)
    assert sym_low + sym_high == pytest.approx(1.0, abs=1e-4)
    assert 0.25 < sym_low < 0.35

    # Skewed Beta(50, 5) has mean 50/55 (~0.909) strictly inside its 95% interval.
    hi_low, hi_high = beta_credible_interval(50.0, 5.0)
    assert hi_low < (50.0 / 55.0) < hi_high
    assert hi_low > 0.80


def test_project_bounded_simplex_enforces_floor_ceiling_and_sum_one() -> None:
    projected = project_bounded_simplex([0.98, 0.01, 0.01], floor=0.10, ceiling=0.75)
    assert sum(projected) == pytest.approx(1.0, abs=1e-9)
    assert max(projected) <= 0.75 + 1e-9
    assert min(projected) >= 0.10 - 1e-9
    assert projected[0] == pytest.approx(0.75, abs=1e-6)

    # Single arm always gets probability 1.0.
    assert project_bounded_simplex([0.4], floor=0.1, ceiling=0.8) == [1.0]

    # When floor * n > 1, clamps to uniform 1/n rather than crashing.
    clamped = project_bounded_simplex([0.9, 0.05, 0.05], floor=0.5, ceiling=0.9)
    assert all(p == pytest.approx(1.0 / 3.0, abs=1e-6) for p in clamped)


def test_seeded_thompson_sampling_is_deterministic_and_exploits_winner() -> None:
    arms_a = [
        _arm("winner", alpha=40.0, beta=4.0, pulls=42),
        _arm("loser", alpha=4.0, beta=40.0, pulls=42),
    ]
    arms_b = [
        _arm("winner", alpha=40.0, beta=4.0, pulls=42),
        _arm("loser", alpha=4.0, beta=40.0, pulls=42),
    ]
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")

    b1 = ThompsonSamplingBandit(seed=42, monte_carlo_samples=64)
    b2 = ThompsonSamplingBandit(seed=42, monte_carlo_samples=64)

    picks_1 = [b1.select_arm(ctx, arms_a).arm.arm_key for _ in range(25)]
    picks_2 = [b2.select_arm(ctx, arms_b).arm.arm_key for _ in range(25)]
    assert picks_1 == picks_2
    assert picks_1.count("winner") == 25


def test_exploration_bounds_enforce_floor_ceiling_and_cold_start_warmup() -> None:
    bounds = ExplorationBounds(
        min_arm_probability=0.12,
        max_arm_probability=0.72,
        min_pulls_per_arm=2,
    )
    bandit = ThompsonSamplingBandit(bounds=bounds, seed=7, monte_carlo_samples=64)
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")

    # Cold-start: arm_b has 0 pulls, arm_a has 50 pulls -> arm_b must be forced.
    arm_a = _arm("arm_a", alpha=45.0, beta=5.0, pulls=50)
    arm_b = _arm("arm_b", alpha=1.0, beta=1.0, pulls=0)
    arm_c = _arm("arm_c", alpha=2.0, beta=20.0, pulls=20)
    sel = bandit.select_arm(ctx, [arm_a, arm_b, arm_c])
    assert sel.cold_start_forced is True
    assert sel.arm.arm_key == "arm_b"

    # Once every arm meets min_pulls_per_arm, floor and ceiling govern probabilities.
    arm_b.pulls = 2
    sel_bounded = bandit.select_arm(ctx, [arm_a, arm_b, arm_c])
    assert sel_bounded.cold_start_forced is False
    probs = sel_bounded.arm_probabilities
    assert probs["arm_a"] <= 0.72 + 1e-6
    assert probs["arm_b"] >= 0.12 - 1e-6
    assert probs["arm_c"] >= 0.12 - 1e-6
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ValueError):
        ExplorationBounds(min_arm_probability=0.8, max_arm_probability=0.5)


def test_higher_exploration_temperature_increases_exploration_rate() -> None:
    arms = [
        _arm("strong", alpha=22.0, beta=8.0, pulls=28),
        _arm("weak", alpha=8.0, beta=22.0, pulls=28),
    ]
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")

    low_temp = ThompsonSamplingBandit(
        bounds=ExplorationBounds(exploration_temperature=0.3),
        seed=123,
        monte_carlo_samples=128,
    )
    high_temp = ThompsonSamplingBandit(
        bounds=ExplorationBounds(exploration_temperature=4.0),
        seed=123,
        monte_carlo_samples=128,
    )

    low_weak_prob = low_temp.select_arm(ctx, arms).arm_probabilities["weak"]
    high_weak_prob = high_temp.select_arm(ctx, arms).arm_probabilities["weak"]
    assert high_weak_prob > low_weak_prob


def test_contextual_bandit_specializes_per_segment_and_filters_arms() -> None:
    bandit = ContextualBandit(
        bounds=ExplorationBounds(min_arm_probability=0.05, max_arm_probability=0.90),
        context_features=("segment",),
        global_pooling_weight=0.1,
        context_evidence_weight=2.0,
        monte_carlo_samples=128,
        seed=99,
    )
    ent_arm = _arm("exec_brief")
    smb_arm = _arm("self_serve")
    restricted = _arm("vip_only", context_filters={"segment": ["vip"]})
    inactive = _arm("deprecated", is_active=False)

    ent_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", features={"segment": "enterprise"}
    )
    smb_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", features={"segment": "smb"}
    )

    # Train: exec_brief excels on enterprise and fails on smb; self_serve is the mirror image.
    for _ in range(20):
        bandit.update_arm(ent_arm, reward=3.0, context=ent_ctx)
        bandit.update_arm(ent_arm, reward=-2.0, context=smb_ctx)
        bandit.update_arm(smb_arm, reward=-2.0, context=ent_ctx)
        bandit.update_arm(smb_arm, reward=3.0, context=smb_ctx)

    all_arms = [ent_arm, smb_arm, restricted, inactive]
    ent_sel = bandit.select_arm(ent_ctx, all_arms)
    smb_sel = bandit.select_arm(smb_ctx, all_arms)

    assert set(ent_sel.arm_probabilities) == {"exec_brief", "self_serve"}
    assert ent_sel.arm_probabilities["exec_brief"] > 0.80
    assert smb_sel.arm_probabilities["self_serve"] > 0.80


def test_epsilon_greedy_respects_bounds_and_normalizer() -> None:
    norm = RewardNormalizer(min_reward=-2.0, max_reward=3.0)
    assert norm.normalize(-5.0) == 0.0
    assert norm.normalize(0.5) == pytest.approx(0.5)
    assert norm.normalize(10.0) == 1.0

    bandit = EpsilonGreedyBandit(
        epsilon=0.2,
        bounds=ExplorationBounds(min_arm_probability=0.10, max_arm_probability=0.80),
        seed=11,
    )
    a1 = _arm("a1", pulls=10, total_reward=15.0, avg_reward=1.5)
    a2 = _arm("a2", pulls=10, total_reward=2.0, avg_reward=0.2)
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")
    sel = bandit.select_arm(ctx, [a1, a2])
    assert sel.arm_probabilities["a1"] == pytest.approx(0.80, abs=1e-6)
    assert sel.arm_probabilities["a2"] == pytest.approx(0.20, abs=1e-6)

    # Cold-start forces under-sampled arm on epsilon-greedy too.
    cs_bandit = EpsilonGreedyBandit(
        epsilon=0.1, bounds=ExplorationBounds(min_pulls_per_arm=2), seed=11
    )
    a3 = _arm("a3", pulls=0)
    cs_sel = cs_bandit.select_arm(ctx, [a1, a2, a3])
    assert cs_sel.cold_start_forced is True
    assert cs_sel.arm.arm_key == "a3"

    # valid_arms restriction filters candidates strictly.
    restricted_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", valid_arms=("a2",)
    )
    assert bandit.select_arm(restricted_ctx, [a1, a2]).arm.arm_key == "a2"

    with pytest.raises(ValueError):
        EpsilonGreedyBandit(epsilon=1.5)


@pytest.mark.parametrize("num_arms", [2, 3, 4, 5])
def test_five_percent_floor_and_85_percent_ceiling_clamping_across_arm_counts(
    num_arms: int,
) -> None:
    raw = [1.0] + [0.0] * (num_arms - 1)
    projected = project_bounded_simplex(raw, floor=0.05, ceiling=0.85)
    assert len(projected) == num_arms
    assert sum(projected) == pytest.approx(1.0, abs=1e-9)
    assert max(projected) <= 0.85 + 1e-9
    assert min(projected) >= 0.05 - 1e-9
    assert projected[0] == pytest.approx(min(0.85, 1.0 - 0.05 * (num_arms - 1)), abs=1e-6)

    # All-zero raw probabilities fall back cleanly to uniform within bounds.
    uniform = project_bounded_simplex([0.0] * num_arms, floor=0.05, ceiling=0.85)
    assert all(p == pytest.approx(1.0 / num_arms, abs=1e-9) for p in uniform)

    # Infeasible ceiling (ceiling * n < 1) clamps cleanly to uniform 1/n.
    tight = project_bounded_simplex(raw, floor=0.0, ceiling=0.10)
    assert all(p == pytest.approx(1.0 / num_arms, abs=1e-6) for p in tight)


def test_cold_start_tie_breaking_orders_by_pulls_then_lexicographic_arm_key() -> None:
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")
    bounds = ExplorationBounds(min_pulls_per_arm=2)

    for bandit in (
        ThompsonSamplingBandit(bounds=bounds, seed=1, monte_carlo_samples=32),
        EpsilonGreedyBandit(epsilon=0.2, bounds=bounds, seed=1),
    ):
        arms = [_arm("zeta", pulls=0), _arm("alpha", pulls=0), _arm("mid", pulls=0)]
        picked_order: list[str] = []
        for _ in range(6):
            sel = bandit.select_arm(ctx, arms)
            assert sel.cold_start_forced is True
            assert sel.probability == 1.0
            picked_order.append(sel.arm.arm_key)
            sel.arm.pulls += 1

        # Round 1 (pulls=0): alpha, mid, zeta; Round 2 (pulls=1): alpha, mid, zeta.
        assert picked_order == ["alpha", "mid", "zeta", "alpha", "mid", "zeta"]
        # Once all arms reach min_pulls_per_arm=2, cold-start forcing turns off.
        assert bandit.select_arm(ctx, arms).cold_start_forced is False


def test_epsilon_greedy_tied_best_arms_split_exploitation_equally() -> None:
    bandit = EpsilonGreedyBandit(
        epsilon=0.10,
        bounds=ExplorationBounds(min_arm_probability=0.05, max_arm_probability=0.85),
        seed=5,
    )
    a1 = _arm("a1", pulls=10, total_reward=10.0, avg_reward=1.0)
    a2 = _arm("a2", pulls=10, total_reward=10.0, avg_reward=1.0)
    a3 = _arm("a3", pulls=10, total_reward=1.0, avg_reward=0.1)
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")

    sel = bandit.select_arm(ctx, [a1, a2, a3])
    assert sel.arm_probabilities["a1"] == pytest.approx(sel.arm_probabilities["a2"], abs=1e-5)
    assert sel.arm_probabilities["a3"] >= 0.05 - 1e-6
    assert sum(sel.arm_probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_contextual_bandit_numeric_similarity_and_unseen_context_fallback() -> None:
    bandit = ContextualBandit(
        bounds=ExplorationBounds(min_arm_probability=0.05, max_arm_probability=0.85),
        context_features=("segment", "fit_score"),
        global_pooling_weight=0.05,
        context_evidence_weight=2.0,
        monte_carlo_samples=128,
        seed=44,
    )
    arm_hi = _arm("high_touch")
    arm_lo = _arm("low_touch")

    train_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", features={"segment": "enterprise", "fit_score": 0.90}
    )
    for _ in range(15):
        bandit.update_arm(arm_hi, reward=3.0, context=train_ctx)
        bandit.update_arm(arm_lo, reward=-2.0, context=train_ctx)

    # Nearby numeric fit_score (0.82 is within 20% of 0.90) transfers context evidence.
    near_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", features={"segment": "enterprise", "fit_score": 0.82}
    )
    near_sel = bandit.select_arm(near_ctx, [arm_hi, arm_lo])
    assert near_sel.arm_probabilities["high_touch"] >= 0.80

    # Completely unseen feature values fall back cleanly to global Beta posterior.
    unseen_ctx = BanditContext(
        workflow_id="wf-1", arm_type="next_step", features={"segment": "gov", "fit_score": 0.10}
    )
    unseen_sel = bandit.select_arm(unseen_ctx, [arm_hi, arm_lo])
    assert unseen_sel.arm_probabilities["high_touch"] > unseen_sel.arm_probabilities["low_touch"]


def test_bandit_validation_and_empty_candidate_errors() -> None:
    with pytest.raises(ValueError):
        ExplorationBounds(min_arm_probability=-0.1)
    with pytest.raises(ValueError):
        ExplorationBounds(max_arm_probability=0.0)
    with pytest.raises(ValueError):
        ExplorationBounds(min_pulls_per_arm=-1)
    with pytest.raises(ValueError):
        ExplorationBounds(exploration_temperature=0.0)
    with pytest.raises(ValueError):
        RewardNormalizer(min_reward=2.0, max_reward=2.0)
    with pytest.raises(ValueError):
        ThompsonSamplingBandit(prior_alpha=0.0)
    with pytest.raises(ValueError):
        ThompsonSamplingBandit(monte_carlo_samples=8)
    with pytest.raises(ValueError):
        project_bounded_simplex([], floor=0.05, ceiling=0.85)
    with pytest.raises(ValueError):
        beta_quantile(1.2, 1.0, 1.0)

    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")
    with pytest.raises(ValueError, match="No valid arms"):
        ThompsonSamplingBandit(seed=1).select_arm(ctx, [_arm("off", is_active=False)])
    with pytest.raises(ValueError, match="No valid arms"):
        EpsilonGreedyBandit(seed=1).select_arm(ctx, [])


def test_arm_refresh_metrics_respects_min_pulls_threshold_for_ci() -> None:
    bandit = ThompsonSamplingBandit(seed=1)
    arm = _arm("ci_arm")
    for pull_num in range(1, 5):
        bandit.update_arm(arm, reward=2.0)
        assert arm.pulls == pull_num
        assert arm.confidence_lower is None
        assert arm.confidence_upper is None

    bandit.update_arm(arm, reward=2.0)
    assert arm.pulls == 5
    assert arm.confidence_lower is not None and arm.confidence_upper is not None
    assert arm.confidence_lower < arm.expected_posterior_mean < arm.confidence_upper


def test_multi_arm_thompson_convergence_across_four_arms() -> None:
    import random

    bounds = ExplorationBounds(
        min_arm_probability=0.05,
        max_arm_probability=0.85,
        min_pulls_per_arm=3,
        exploration_temperature=0.8,
    )
    bandit = ThompsonSamplingBandit(bounds=bounds, monte_carlo_samples=128, seed=77)
    arms = [_arm("arm_0"), _arm("arm_1"), _arm("arm_2"), _arm("arm_3")]
    true_rates = {"arm_0": 0.10, "arm_1": 0.25, "arm_2": 0.50, "arm_3": 0.90}
    env_rng = random.Random(2026)
    ctx = BanditContext(workflow_id="wf-1", arm_type="next_step")

    for _ in range(160):
        sel = bandit.select_arm(ctx, arms)
        reward = 3.0 if env_rng.random() < true_rates[sel.arm.arm_key] else -2.0
        bandit.update_arm(sel.arm, reward, ctx)

    final_sel = bandit.select_arm(ctx, arms)
    probs = final_sel.arm_probabilities
    assert probs["arm_3"] >= 0.70
    assert probs["arm_3"] <= 0.85 + 1e-6
    assert all(p >= 0.05 - 1e-6 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-4)
