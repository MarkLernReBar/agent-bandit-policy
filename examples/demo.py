"""Offline 200-episode multi-step workflow simulation comparing static vs bandit policy.

Runs completely offline in <1s using a SQLiteDecisionStore:
- 200 multi-step workflow episodes across two segments (enterprise, smb) with
  both receptive and non-responsive runs.
- Baseline: uniform random arm selection across 4 candidate workflow actions,
  executing all 6 steps with no early-stop fatigue guardrails.
- agent-bandit-policy: ContextualBandit with ExplorationBounds (5% floor, 85%
  ceiling, 3-pull cold-start warm-up) + StopContinuePolicy early-exit guardrails
  + delayed reward attribution + SHA-256 audit log verification.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from agent_bandit_policy import (
    ContextBuilder,
    ContextualBandit,
    DecisionEngine,
    ExplorationBounds,
    NextStepPolicy,
    RewardConfig,
    SQLiteDecisionStore,
    StepEvent,
    StopContinuePolicy,
    WorkflowSignal,
)

WORKFLOW_ID = "wf-onboarding-v1"
MAX_STEPS = 6
EPISODE_COUNT = 200
ARMS = (
    "executive_brief",
    "self_serve_walkthrough",
    "generic_followup",
    "aggressive_pitch",
)

# True outcome probabilities (goal, reply, engage, ack, opt_out) per (segment, arm)
# for receptive workflow runs.
RECEPTIVE_PROBS: dict[tuple[str, str], tuple[float, float, float, float, float]] = {
    ("enterprise", "executive_brief"): (0.30, 0.28, 0.16, 0.14, 0.01),
    ("enterprise", "self_serve_walkthrough"): (0.04, 0.08, 0.12, 0.16, 0.06),
    ("enterprise", "generic_followup"): (0.06, 0.10, 0.12, 0.15, 0.05),
    ("enterprise", "aggressive_pitch"): (0.02, 0.05, 0.06, 0.10, 0.24),
    ("smb", "executive_brief"): (0.04, 0.07, 0.10, 0.15, 0.06),
    ("smb", "self_serve_walkthrough"): (0.32, 0.26, 0.16, 0.14, 0.01),
    ("smb", "generic_followup"): (0.06, 0.09, 0.12, 0.15, 0.05),
    ("smb", "aggressive_pitch"): (0.02, 0.05, 0.06, 0.10, 0.24),
}


@dataclass(frozen=True)
class EpisodeProfile:
    run_id: str
    segment: str
    receptive: bool
    fit_score: float
    step_draws: tuple[float, ...]


@dataclass
class SimSummary:
    name: str
    episodes: int
    total_reward: float
    total_steps: int
    early_stops: int
    goal_completions: int
    opt_outs: int
    segment_arm_counts: dict[str, dict[str, int]]


def _generate_episodes(count: int, seed: int) -> list[EpisodeProfile]:
    rng = random.Random(seed)
    episodes: list[EpisodeProfile] = []
    for idx in range(count):
        segment = "enterprise" if idx % 2 == 0 else "smb"
        receptive = rng.random() < 0.65
        fit_score = round(0.75 + rng.random() * 0.20 if receptive else 0.25 + rng.random() * 0.30, 2)
        draws = tuple(rng.random() for _ in range(MAX_STEPS))
        episodes.append(
            EpisodeProfile(
                run_id=f"run-{idx:03d}",
                segment=segment,
                receptive=receptive,
                fit_score=fit_score,
                step_draws=draws,
            )
        )
    return episodes


def _sample_signal(
    profile: EpisodeProfile,
    arm_key: str,
    step_idx: int,
) -> WorkflowSignal:
    u = profile.step_draws[step_idx]
    if not profile.receptive:
        # Unresponsive runs ignore steps and opt out aggressively if spammed past step 2.
        opt_out_prob = 0.08 + 0.10 * step_idx + (0.14 if arm_key == "aggressive_pitch" else 0.0)
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            opted_out=(u < opt_out_prob),
        )

    p_goal, p_reply, p_engage, p_ack, p_opt = RECEPTIVE_PROBS[(profile.segment, arm_key)]
    # Late-step opt-out pressure grows slightly with step depth.
    p_opt = min(0.60, p_opt + 0.015 * step_idx)
    if u < p_opt:
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            opted_out=True,
        )
    cursor = p_opt
    if u < cursor + p_goal:
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            acknowledged=True,
            engaged=True,
            positive_response=True,
            goal_completed=True,
        )
    cursor += p_goal
    if u < cursor + p_reply:
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            acknowledged=True,
            engaged=True,
            positive_response=True,
        )
    cursor += p_reply
    if u < cursor + p_engage:
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            acknowledged=True,
            engaged=True,
        )
    cursor += p_engage
    if u < cursor + p_ack:
        return WorkflowSignal(
            run_id=profile.run_id,
            step_id=f"step-{step_idx + 1}",
            executed=True,
            acknowledged=True,
        )
    return WorkflowSignal(
        run_id=profile.run_id,
        step_id=f"step-{step_idx + 1}",
        executed=True,
    )


def _run_static_baseline(
    episodes: list[EpisodeProfile], reward_cfg: RewardConfig, seed: int
) -> SimSummary:
    rng = random.Random(seed)
    total_reward = 0.0
    total_steps = 0
    goals = 0
    opt_outs = 0
    counts: dict[str, dict[str, int]] = {
        "enterprise": {arm: 0 for arm in ARMS},
        "smb": {arm: 0 for arm in ARMS},
    }

    for ep in episodes:
        for step_idx in range(MAX_STEPS):
            arm_key = rng.choice(ARMS)
            counts[ep.segment][arm_key] += 1
            signal = _sample_signal(ep, arm_key, step_idx)
            total_steps += 1
            total_reward += reward_cfg.calculate_reward(signal)
            if signal.goal_completed:
                goals += 1
                break
            if signal.opted_out:
                opt_outs += 1
                break

    return SimSummary(
        name="static_uniform_no_guardrails",
        episodes=len(episodes),
        total_reward=round(total_reward, 2),
        total_steps=total_steps,
        early_stops=0,
        goal_completions=goals,
        opt_outs=opt_outs,
        segment_arm_counts=counts,
    )


def _run_bandit_policy(
    episodes: list[EpisodeProfile],
    reward_cfg: RewardConfig,
    seed: int,
) -> tuple[SimSummary, int, int]:
    store = SQLiteDecisionStore(":memory:")
    bounds = ExplorationBounds(
        min_arm_probability=0.05,
        max_arm_probability=0.85,
        min_pulls_per_arm=3,
        exploration_temperature=0.8,
    )
    bandit = ContextualBandit(
        bounds=bounds,
        context_features=("segment",),
        global_pooling_weight=0.1,
        context_evidence_weight=2.0,
        monte_carlo_samples=128,
        seed=seed,
    )
    next_policy = NextStepPolicy(store, bandit=bandit)
    stop_policy = StopContinuePolicy(
        config={
            "max_steps_without_engagement": 2,
            "min_steps_before_low_engagement_stop": 2,
            "min_engagement_score": 0.10,
            "fatigue_threshold": 0.75,
            "max_total_steps": MAX_STEPS,
        }
    )
    engine = DecisionEngine(
        store=store,
        next_step_policy=next_policy,
        stop_continue_policy=stop_policy,
        reward_config=reward_cfg,
        context_builder=ContextBuilder(),
    )

    for arm_key in ARMS:
        engine.register_arm(workflow_id=WORKFLOW_ID, arm_key=arm_key)
    engine.register_policy_version(
        workflow_id=WORKFLOW_ID,
        policy_type="next_step",
        version=1,
        description="Contextual Thompson sampling with bounded exploration",
    )
    engine.register_policy_version(
        workflow_id=WORKFLOW_ID,
        policy_type="stop_continue",
        version=1,
        description="Early-exit fatigue and non-engagement guardrail",
    )

    total_reward = 0.0
    total_steps = 0
    early_stops = 0
    goals = 0
    opt_outs = 0
    counts: dict[str, dict[str, int]] = {
        "enterprise": {arm: 0 for arm in ARMS},
        "smb": {arm: 0 for arm in ARMS},
    }

    for ep in episodes:
        history: list[StepEvent] = []
        for step_idx in range(MAX_STEPS):
            step_id = f"step-{step_idx + 1}"
            context = engine.context_builder.build(
                run_id=ep.run_id,
                workflow_id=WORKFLOW_ID,
                current_step_number=step_idx + 1,
                total_steps=MAX_STEPS,
                has_next_step=(step_idx < MAX_STEPS),
                steps_after_current_step=MAX_STEPS - (step_idx + 1),
                attributes={"segment": ep.segment, "fit_score": ep.fit_score},
                events=history,
            )

            stop_record = engine.decide_stop_continue(context, step_id=step_id)
            if stop_record.decision["action"] == "stop":
                early_stops += 1
                engine.attribute_reward(stop_record.decision_id, outcome="stopped", reward=0.0)
                break

            step_record = engine.decide_next_step(context, step_id=step_id)
            arm_key = str(step_record.selected_arm_key)
            counts[ep.segment][arm_key] += 1

            # Step runs and emits a delayed signal attributed to pending decisions.
            signal = _sample_signal(ep, arm_key, step_idx)
            attributions = engine.attribute_run_signal(signal)
            # Count step reward once (from the next_step decision attribution).
            step_reward = next(
                (a.reward for a in attributions if a.decision_id == step_record.decision_id),
                0.0,
            )
            total_steps += 1
            total_reward += step_reward

            history.append(
                StepEvent(
                    executed=True,
                    acknowledged=signal.acknowledged,
                    interacted=signal.engaged,
                    converted=signal.positive_response or signal.goal_completed,
                    terminal_signal="opted_out" if signal.opted_out else None,
                    days_ago=1,
                )
            )
            if signal.goal_completed:
                goals += 1
                break
            if signal.opted_out:
                opt_outs += 1
                break

    audit = engine.verify_audit_integrity(workflow_id=WORKFLOW_ID)
    assert audit.ok, f"Audit log integrity failed: {audit.tampered_decision_ids}"
    store.close()

    return (
        SimSummary(
            name="agent_bandit_policy",
            episodes=len(episodes),
            total_reward=round(total_reward, 2),
            total_steps=total_steps,
            early_stops=early_stops,
            goal_completions=goals,
            opt_outs=opt_outs,
            segment_arm_counts=counts,
        ),
        audit.verified_records,
        audit.total_records,
    )


def main() -> int:
    t0 = time.perf_counter()
    reward_cfg = RewardConfig()
    episodes = _generate_episodes(EPISODE_COUNT, seed=2026)

    baseline = _run_static_baseline(episodes, reward_cfg, seed=101)
    bandit_summary, verified_records, total_records = _run_bandit_policy(
        episodes, reward_cfg, seed=202
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    reward_delta = round(bandit_summary.total_reward - baseline.total_reward, 2)
    steps_saved = baseline.total_steps - bandit_summary.total_steps
    step_savings_pct = (steps_saved / baseline.total_steps) * 100.0 if baseline.total_steps else 0.0
    opt_outs_avoided = baseline.opt_outs - bandit_summary.opt_outs

    print(f"200-EPISODE MULTI-STEP WORKFLOW SIMULATION ({elapsed_ms:.1f} ms, SQLite-backed)")
    print("-" * 74)
    print(
        f"{'Policy':<30} {'CumReward':>10} {'Mean/Ep':>9} {'Steps':>7} "
        f"{'Goals':>7} {'OptOuts':>8}"
    )
    print(
        f"{baseline.name:<30} {baseline.total_reward:>10.2f} "
        f"{baseline.total_reward / baseline.episodes:>9.3f} {baseline.total_steps:>7d} "
        f"{baseline.goal_completions:>7d} {baseline.opt_outs:>8d}"
    )
    print(
        f"{bandit_summary.name:<30} {bandit_summary.total_reward:>10.2f} "
        f"{bandit_summary.total_reward / bandit_summary.episodes:>9.3f} "
        f"{bandit_summary.total_steps:>7d} "
        f"{bandit_summary.goal_completions:>7d} {bandit_summary.opt_outs:>8d}"
    )
    print("-" * 74)
    print(f"Cumulative reward lift: +{reward_delta:.2f} (+{reward_delta / EPISODE_COUNT:.3f}/episode)")
    print(
        f"Early-stop savings:     {steps_saved} steps saved ({step_savings_pct:.1f}% reduction), "
        f"{bandit_summary.early_stops} runs stopped early, {opt_outs_avoided} opt-outs avoided"
    )
    print("\nContextual arm specialization (bounded 5% floor / 85% ceiling):")
    for segment in ("enterprise", "smb"):
        seg_counts = bandit_summary.segment_arm_counts[segment]
        seg_total = sum(seg_counts.values())
        formatted = ", ".join(
            f"{arm}={cnt} ({cnt / seg_total:.0%})" for arm, cnt in seg_counts.items()
        )
        print(f"  {segment:<10}: {formatted}")
    print(
        f"\nSQLite audit log integrity: {verified_records}/{total_records} "
        "SHA-256 decision records verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
