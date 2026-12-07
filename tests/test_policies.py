"""Behavioral tests for StopContinuePolicy guardrails, NextStepPolicy, and ContextBuilder."""

from __future__ import annotations

import pytest

from agent_bandit_policy import (
    BanditArm,
    ContextBuilder,
    DecisionContext,
    InMemoryDecisionStore,
    NextStepPolicy,
    StepEvent,
    StopContinuePolicy,
)


def test_stop_continue_hard_stops_on_max_steps_terminal_signal_and_explicit_end() -> None:
    policy = StopContinuePolicy(config={"max_total_steps": 5})

    # Max total steps cap triggers hard stop at confidence 1.0.
    maxed = DecisionContext(run_id="r1", workflow_id="wf", steps_executed=5)
    res_max = policy.decide(maxed)
    assert res_max.decision["action"] == "stop"
    assert res_max.decision["guardrail"] == "max_total_steps"
    assert res_max.confidence == 1.0

    # Explicit terminal negative signal stops immediately even on step 1.
    opted_out = DecisionContext(
        run_id="r2", workflow_id="wf", steps_executed=1, terminal_signal="opted_out"
    )
    res_opt = policy.decide(opted_out)
    assert res_opt.decision["action"] == "stop"
    assert res_opt.decision["guardrail"] == "terminal_signal"
    assert res_opt.confidence == 1.0

    # Explicit has_next_step=False stops for end_of_workflow.
    ended = DecisionContext(
        run_id="r3", workflow_id="wf", steps_executed=2, has_next_step=False
    )
    res_end = policy.decide(ended)
    assert res_end.decision["action"] == "stop"
    assert res_end.decision["guardrail"] == "end_of_workflow"
    assert res_end.confidence == 1.0


def test_stop_continue_respects_three_state_terminality_and_sparse_step_numbers() -> None:
    policy = StopContinuePolicy(config={"max_total_steps": 10})

    # Sparse workflow numbered 1, 5, 9: total_steps is 3 (a count), current_step_number is 5
    # (an ordinal), and step 9 is still pending (steps_after_current_step=1, has_next_step=True).
    # Must NOT stop early and must NOT report negative steps_remaining (-2).
    sparse_ctx = DecisionContext(
        run_id="r-sparse",
        workflow_id="wf",
        current_step_number=5,
        total_steps=3,
        has_next_step=True,
        steps_after_current_step=1,
        steps_executed=2,
        steps_acknowledged=2,
        ack_rate=1.0,
    )
    res = policy.decide(sparse_ctx)
    assert res.decision["action"] == "continue"
    assert res.metadata["steps_remaining"] == 1
    assert "of 3 steps" in res.reasoning

    # Unknown terminality (has_next_step=None) must never synthesize an end-of-workflow stop.
    unknown_ctx = DecisionContext(
        run_id="r-unknown",
        workflow_id="wf",
        current_step_number=9,
        total_steps=3,
        has_next_step=None,
        steps_executed=1,
        steps_acknowledged=1,
        ack_rate=1.0,
    )
    res_unknown = policy.decide(unknown_ctx)
    assert res_unknown.decision["action"] == "continue"
    assert res_unknown.metadata["steps_remaining"] is None


def test_stop_continue_early_exits_on_fatigue_and_non_engagement() -> None:
    policy = StopContinuePolicy(
        config={
            "max_steps_without_engagement": 3,
            "min_steps_before_low_engagement_stop": 3,
            "min_engagement_score": 0.10,
            "fatigue_threshold": 0.80,
            "max_total_steps": 10,
        }
    )

    # 3 unacknowledged steps -> stopped early to save remaining 7 steps.
    cold = DecisionContext(
        run_id="r-cold",
        workflow_id="wf",
        steps_executed=3,
        steps_acknowledged=0,
        ack_rate=0.0,
    )
    res_cold = policy.decide(cold)
    assert res_cold.decision["action"] == "stop"
    assert res_cold.decision["guardrail"] == "max_steps_without_engagement"

    # High fatigue (9 steps sent with low engagement) triggers fatigue guardrail.
    fatigued = DecisionContext(
        run_id="r-fatigued",
        workflow_id="wf",
        steps_executed=9,
        steps_acknowledged=8,
        ack_rate=8 / 9,
        days_since_last_step=5,
    )
    res_fat = policy.decide(fatigued)
    assert res_fat.decision["action"] == "stop"
    assert res_fat.decision["guardrail"] == "fatigue_threshold"

    # Low engagement score guardrail fires after min_steps_before_low_engagement_stop
    # even when unacknowledged count is still below max_steps_without_engagement.
    low_eng = DecisionContext(
        run_id="r-low",
        workflow_id="wf",
        steps_executed=3,
        steps_acknowledged=1,
        ack_rate=1 / 3,
        interaction_rate=0.0,
        conversion_rate=0.0,
    )
    res_low = policy.decide(low_eng)
    assert res_low.decision["action"] == "stop"
    assert res_low.decision["guardrail"] == "min_engagement_score"


def test_next_step_policy_fallback_and_ranked_alternatives() -> None:
    store = InMemoryDecisionStore()
    policy = NextStepPolicy(store, config={"seed": 17, "min_pulls_per_arm": 0})
    ctx = DecisionContext(run_id="r1", workflow_id="wf-1", segment="enterprise")

    # No registered arms -> explicit fallback decision.
    fallback = policy.decide(ctx)
    assert fallback.decision == {"action": "continue_default"}
    assert fallback.metadata["fallback"] is True

    # Register two active arms -> selects one and includes the other in alternatives.
    store.upsert_arm(
        BanditArm(arm_id="a1", workflow_id="wf-1", arm_type="next_step", arm_key="arm_alpha")
    )
    store.upsert_arm(
        BanditArm(arm_id="a2", workflow_id="wf-1", arm_type="next_step", arm_key="arm_beta")
    )
    picked = policy.decide(ctx)
    assert picked.decision["arm_key"] in {"arm_alpha", "arm_beta"}
    assert len(picked.alternatives) == 1
    assert picked.alternatives[0]["arm_key"] != picked.decision["arm_key"]


def test_context_builder_aggregates_events_and_validates_required_ids() -> None:
    builder = ContextBuilder()
    ctx = builder.build(
        run_id="run-42",
        workflow_id="wf-1",
        current_step_number=2,
        total_steps=5,
        has_next_step=True,
        steps_after_current_step=3,
        attributes={"segment": "enterprise", "fit_score": 0.9, "region": "us-east"},
        events=[
            StepEvent(executed=True, acknowledged=True, days_ago=4),
            StepEvent(executed=True, acknowledged=True, interacted=True, days_ago=1),
        ],
    )
    assert ctx.steps_executed == 2
    assert ctx.ack_rate == 1.0
    assert ctx.interaction_rate == 0.5
    assert ctx.last_signal == "interaction"
    assert ctx.days_since_last_step == 1
    assert ctx.custom_features == {"region": "us-east"}

    with pytest.raises(ValueError):
        StopContinuePolicy().decide(DecisionContext(run_id="", workflow_id="wf-1"))


def test_stop_continue_guardrail_precedence_and_abuse_report() -> None:
    policy = StopContinuePolicy(config={"max_total_steps": 5})

    # terminal_signal beats max_total_steps and has_next_step=False.
    both_terminal_and_max = DecisionContext(
        run_id="r1",
        workflow_id="wf",
        steps_executed=5,
        has_next_step=False,
        terminal_signal="abuse_report",
    )
    res = policy.decide(both_terminal_and_max)
    assert res.decision["action"] == "stop"
    assert res.decision["guardrail"] == "terminal_signal"
    assert res.confidence == 1.0

    # max_total_steps beats has_next_step=False when no terminal signal exists.
    max_and_end = DecisionContext(
        run_id="r2",
        workflow_id="wf",
        steps_executed=5,
        has_next_step=False,
    )
    assert policy.decide(max_and_end).decision["guardrail"] == "max_total_steps"


def test_stop_continue_recent_signal_damps_fatigue_below_threshold() -> None:
    policy = StopContinuePolicy(
        config={"fatigue_threshold": 0.75, "max_steps_without_engagement": 10, "max_total_steps": 12}
    )
    base_kwargs = dict(
        run_id="r-recency",
        workflow_id="wf",
        steps_executed=8,
        steps_acknowledged=8,
        ack_rate=1.0,
        last_signal="ack",
    )
    stale = DecisionContext(**base_kwargs, days_since_last_step=5)
    fresh = DecisionContext(**base_kwargs, days_since_last_step=1)

    stale_decision = policy.decide(stale)
    fresh_decision = policy.decide(fresh)
    assert stale_decision.decision["action"] == "stop"
    assert stale_decision.decision["guardrail"] == "fatigue_threshold"
    assert fresh_decision.decision["action"] == "continue"
    assert fresh_decision.metadata["fatigue_score"] < stale_decision.metadata["fatigue_score"]


def test_stop_continue_below_min_steps_does_not_fire_low_engagement_stop() -> None:
    policy = StopContinuePolicy(
        config={
            "max_steps_without_engagement": 4,
            "min_steps_before_low_engagement_stop": 3,
            "min_engagement_score": 0.25,
            "max_total_steps": 10,
        }
    )
    early_ctx = DecisionContext(
        run_id="r-early",
        workflow_id="wf",
        steps_executed=2,
        steps_acknowledged=1,
        ack_rate=0.5,
    )
    assert policy.decide(early_ctx).decision["action"] == "continue"

    at_threshold_ctx = DecisionContext(
        run_id="r-threshold",
        workflow_id="wf",
        steps_executed=3,
        steps_acknowledged=1,
        ack_rate=1 / 3,
    )
    res = policy.decide(at_threshold_ctx)
    assert res.decision["action"] == "stop"
    assert res.decision["guardrail"] == "min_engagement_score"


def test_next_step_policy_caps_alternatives_at_five_and_ranks_descending() -> None:
    store = InMemoryDecisionStore()
    for idx in range(8):
        store.upsert_arm(
            BanditArm(
                arm_id=f"a{idx}",
                workflow_id="wf-1",
                arm_type="next_step",
                arm_key=f"arm_{idx}",
                alpha=float(idx + 1),
                beta=float(9 - idx),
                pulls=10,
            )
        )
    policy = NextStepPolicy(store, config={"seed": 12, "min_pulls_per_arm": 0})
    decision = policy.decide(DecisionContext(run_id="r1", workflow_id="wf-1"))
    assert len(decision.alternatives) == 5
    alt_keys = [alt["arm_key"] for alt in decision.alternatives]
    assert decision.decision["arm_key"] not in alt_keys
    alt_probs = [alt["selection_probability"] for alt in decision.alternatives]
    assert alt_probs == sorted(alt_probs, reverse=True)


def test_context_builder_handles_empty_events_and_latest_terminal_signal() -> None:
    builder = ContextBuilder()
    empty = builder.build(run_id="r-empty", workflow_id="wf-1")
    assert empty.steps_executed == 0
    assert empty.ack_rate == 0.0
    assert empty.last_signal is None
    assert empty.days_since_last_step is None

    multi = builder.build(
        run_id="r-multi",
        workflow_id="wf-1",
        events=[
            StepEvent(executed=True, acknowledged=True, terminal_signal="opted_out", days_ago=6),
            StepEvent(executed=True, converted=True, terminal_signal="abuse_report", days_ago=2),
        ],
    )
    assert multi.last_signal == "conversion"
    assert multi.terminal_signal == "abuse_report"
    assert multi.days_since_last_step == 2

    with pytest.raises(ValueError):
        StopContinuePolicy().decide(DecisionContext(run_id="r1", workflow_id=""))
