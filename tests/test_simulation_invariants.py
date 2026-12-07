"""End-to-end simulation and CLI invariant tests for agent-bandit-policy."""

from __future__ import annotations

from pathlib import Path

from agent_bandit_policy import (
    ContextBuilder,
    ContextualBandit,
    DecisionEngine,
    ExplorationBounds,
    InMemoryDecisionStore,
    NextStepPolicy,
    RewardConfig,
    StepEvent,
    StopContinuePolicy,
    WorkflowSignal,
)
from agent_bandit_policy.cli import main as cli_main


def test_contextual_bandit_beats_uniform_baseline_with_delayed_rewards() -> None:
    store = InMemoryDecisionStore()
    bandit = ContextualBandit(
        bounds=ExplorationBounds(
            min_arm_probability=0.05,
            max_arm_probability=0.85,
            min_pulls_per_arm=2,
            exploration_temperature=0.75,
        ),
        context_features=("segment",),
        global_pooling_weight=0.1,
        context_evidence_weight=2.0,
        monte_carlo_samples=64,
        seed=303,
    )
    engine = DecisionEngine(
        store=store,
        next_step_policy=NextStepPolicy(store, bandit=bandit),
        stop_continue_policy=StopContinuePolicy(),
        reward_config=RewardConfig(),
        context_builder=ContextBuilder(),
    )
    engine.register_arm(workflow_id="wf-sim", arm_key="arm_ent")
    engine.register_arm(workflow_id="wf-sim", arm_key="arm_smb")

    total_reward = 0.0
    for idx in range(80):
        segment = "enterprise" if idx % 2 == 0 else "smb"
        ctx = engine.context_builder.build(
            run_id=f"r-{idx}",
            workflow_id="wf-sim",
            attributes={"segment": segment},
        )
        rec = engine.decide_next_step(ctx, step_id="s-1")
        chosen = str(rec.selected_arm_key)

        matched = (segment == "enterprise" and chosen == "arm_ent") or (
            segment == "smb" and chosen == "arm_smb"
        )
        signal = WorkflowSignal(
            run_id=f"r-{idx}",
            step_id="s-1",
            executed=True,
            goal_completed=matched,
            opted_out=not matched,
        )
        results = engine.attribute_run_signal(signal)
        total_reward += results[0].reward

    # Uniform baseline expects 0.5 * 3.0 + 0.5 * (-2.0) = +0.5/ep (+40 over 80 episodes).
    assert total_reward > 120.0

    # After learning, each segment puts its winning arm at the 0.85 ceiling and the other at 0.15.
    arms = store.list_arms("wf-sim", arm_type="next_step")
    ent_ctx = engine.next_step_policy.build_bandit_context(  # type: ignore[union-attr]
        engine.context_builder.build(
            run_id="check-ent", workflow_id="wf-sim", attributes={"segment": "enterprise"}
        )
    )
    smb_ctx = engine.next_step_policy.build_bandit_context(  # type: ignore[union-attr]
        engine.context_builder.build(
            run_id="check-smb", workflow_id="wf-sim", attributes={"segment": "smb"}
        )
    )
    assert bandit.select_arm(ent_ctx, arms).arm_probabilities["arm_ent"] == 0.85
    assert bandit.select_arm(smb_ctx, arms).arm_probabilities["arm_smb"] == 0.85
    assert engine.verify_audit_integrity("wf-sim").ok is True


def test_stop_continue_saves_steps_on_unresponsive_workflow_runs() -> None:
    policy = StopContinuePolicy(
        config={"max_steps_without_engagement": 2, "max_total_steps": 6}
    )
    builder = ContextBuilder()

    executed_with_guardrail = 0
    history: list[StepEvent] = []
    for step_idx in range(6):
        ctx = builder.build(
            run_id="cold-run",
            workflow_id="wf-sim",
            current_step_number=step_idx + 1,
            total_steps=6,
            has_next_step=True,
            steps_after_current_step=6 - (step_idx + 1),
            events=history,
        )
        if policy.decide(ctx).decision["action"] == "stop":
            break
        executed_with_guardrail += 1
        history.append(StepEvent(executed=True, acknowledged=False))

    assert executed_with_guardrail == 2


def test_cli_verify_db_rejects_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.sqlite"
    assert cli_main(["verify-db", str(missing)]) == 1
