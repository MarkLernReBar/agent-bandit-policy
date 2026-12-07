"""Behavioral tests for DecisionStore backends, delayed rewards, idempotency, and audit integrity."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from agent_bandit_policy import (
    DecisionContext,
    DecisionEngine,
    DecisionStore,
    ImmutableDecisionError,
    InMemoryDecisionStore,
    RewardConfig,
    SQLiteDecisionStore,
    WorkflowSignal,
    create_default_engine,
)
from agent_bandit_policy.cli import main as cli_main


@pytest.fixture(params=["memory", "sqlite_memory", "sqlite_file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> DecisionStore:
    if request.param == "memory":
        return InMemoryDecisionStore()
    if request.param == "sqlite_memory":
        s = SQLiteDecisionStore(":memory:")
        request.addfinalizer(s.close)
        return s
    db_file = tmp_path / "decisions.sqlite"
    s = SQLiteDecisionStore(db_file)
    request.addfinalizer(s.close)
    return s


def test_store_conforms_to_protocol_and_supports_delayed_reward_idempotency(
    store: DecisionStore,
) -> None:
    assert isinstance(store, DecisionStore)
    engine = create_default_engine(store, seed=55)

    arm_a = engine.register_arm(workflow_id="wf-1", arm_key="exec_brief")
    arm_b = engine.register_arm(workflow_id="wf-1", arm_key="self_serve")
    pv = engine.register_policy_version(
        workflow_id="wf-1", policy_type="next_step", version=1
    )

    ctx = DecisionContext(
        run_id="run-1", workflow_id="wf-1", segment="enterprise", fit_score=0.88
    )
    decision_rec = engine.decide_next_step(ctx, step_id="step-1")
    assert decision_rec.outcome == "pending"
    assert decision_rec.policy_version_id == pv.version_id
    assert decision_rec.verify_integrity() is True

    # Attempting to overwrite the existing decision record fails loudly.
    with pytest.raises(ImmutableDecisionError):
        store.append_decision(decision_rec)

    # Delayed signal arrives and attributes the pending decision once.
    signal = WorkflowSignal(
        run_id="run-1",
        step_id="step-1",
        executed=True,
        acknowledged=True,
        engaged=True,
        positive_response=True,
        goal_completed=True,
    )
    first_pass = engine.attribute_run_signal(signal)
    assert len(first_pass) == 1
    assert first_pass[0].attributed is True
    assert first_pass[0].outcome == "goal_completed"
    assert first_pass[0].reward == 3.0
    assert first_pass[0].arm_updated is True
    assert first_pass[0].policy_updated is True

    chosen_arm_id = str(decision_rec.selected_arm_id)
    updated_arm = store.get_arm(chosen_arm_id)
    assert updated_arm is not None
    assert updated_arm.pulls == 1
    assert updated_arm.total_reward == 3.0
    assert len(updated_arm.context_stats) == 1
    # Ensure the unselected arm was untouched.
    other_arm_id = arm_b.arm_id if chosen_arm_id == arm_a.arm_id else arm_a.arm_id
    other_arm = store.get_arm(other_arm_id)
    assert other_arm is not None and other_arm.pulls == 0

    # Re-delivering the exact same delayed attribution is strictly idempotent:
    # arm pulls stay 1 and posterior does not double-count.
    replay = engine.attribute_reward(
        decision_rec.decision_id, outcome="goal_completed", reward=3.0
    )
    assert replay.attributed is False
    assert replay.arm_updated is False
    rechecked_arm = store.get_arm(chosen_arm_id)
    assert rechecked_arm is not None and rechecked_arm.pulls == 1

    # Policy performance and audit integrity both reflect the attributed outcome.
    perf = engine.get_policy_performance("wf-1", "next_step")
    assert perf["attributed_decisions"] == 1
    assert perf["avg_reward"] == 3.0
    assert engine.verify_audit_integrity("wf-1").ok is True

    # Unknown decision id raises KeyError explicitly.
    with pytest.raises(KeyError):
        engine.attribute_reward("dec-does-not-exist", outcome="executed", reward=0.0)

    # Filtered decision queries return only matching outcomes and types.
    assert len(store.list_decisions(workflow_id="wf-1", outcome="goal_completed")) == 1
    assert store.list_decisions(workflow_id="wf-1", outcome="pending") == []


def test_reward_config_enforces_consistent_negative_override_priority() -> None:
    cfg = RewardConfig()
    # Both positive_response and opted_out present -> negative overrides consistently in BOTH methods.
    mixed = WorkflowSignal(
        run_id="run-mix",
        executed=True,
        acknowledged=True,
        positive_response=True,
        opted_out=True,
    )
    assert cfg.determine_outcome(mixed) == "opted_out"
    assert cfg.calculate_reward(mixed) == -2.0

    # Abuse report overrides everything else.
    abuse = WorkflowSignal(
        run_id="run-abuse",
        executed=True,
        goal_completed=True,
        opted_out=True,
        abuse_report=True,
    )
    assert cfg.determine_outcome(abuse) == "abuse_report"
    assert cfg.calculate_reward(abuse) == -5.0


def test_sqlite_roundtrip_across_reopen_and_tamper_detection_via_cli(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "audit.sqlite"

    with SQLiteDecisionStore(db_path) as store:
        engine = create_default_engine(store, seed=21)
        arm = engine.register_arm(workflow_id="wf-persist", arm_key="brief_v1")
        ctx = DecisionContext(run_id="r-1", workflow_id="wf-persist", segment="enterprise")
        for idx in range(6):
            rec = engine.decide_next_step(ctx, step_id=f"s-{idx}")
            engine.attribute_reward(rec.decision_id, outcome="positive_response", reward=1.0)
        assert store.get_arm(arm.arm_id) is not None

    # Reopen database fresh from disk: posteriors, CI bounds, context stats, and logs survive.
    with SQLiteDecisionStore(db_path) as reopened:
        engine2 = DecisionEngine(store=reopened)
        arms = reopened.list_arms("wf-persist")
        assert len(arms) == 1
        assert arms[0].pulls == 6
        assert arms[0].confidence_lower is not None
        assert arms[0].confidence_upper is not None
        assert len(arms[0].context_stats) == 1

        history = engine2.get_decision_history("r-1", limit=10)
        assert len(history) == 6
        report = engine2.verify_audit_integrity("wf-persist")
        assert report.ok is True
        assert report.verified_records == 6

    # CLI verify-db exits 0 on intact SQLite store.
    assert cli_main(["verify-db", str(db_path), "--workflow-id", "wf-persist"]) == 0

    # Simulate out-of-band tampering directly in SQLite -> caught by verify_audit_integrity and CLI.
    raw_conn = sqlite3.connect(str(db_path))
    with raw_conn:
        raw_conn.execute(
            "UPDATE decision_logs SET reasoning = 'tampered post-hoc explanation' "
            "WHERE seq = 1"
        )
    raw_conn.close()

    with SQLiteDecisionStore(db_path) as tampered_store:
        tampered_report = DecisionEngine(store=tampered_store).verify_audit_integrity()
        assert tampered_report.ok is False
        assert len(tampered_report.tampered_decision_ids) == 1

    assert cli_main(["verify-db", str(db_path)]) == 1


def test_delayed_reward_attribution_filters_by_step_id_and_out_of_order_signals() -> None:
    store = SQLiteDecisionStore(":memory:")
    try:
        engine = create_default_engine(store, seed=31)
        engine.register_arm(workflow_id="wf-delay", arm_key="arm_a")
        engine.register_arm(workflow_id="wf-delay", arm_key="arm_b")

        ctx = DecisionContext(run_id="run-order", workflow_id="wf-delay", segment="smb")
        d_step1 = engine.decide_next_step(ctx, step_id="step-1")
        d_step2 = engine.decide_next_step(ctx, step_id="step-2")
        d_global = engine.decide_stop_continue(ctx, step_id=None)

        # Out-of-order delayed signal arrives for step-2 first.
        res_step2 = engine.attribute_run_signal(
            WorkflowSignal(run_id="run-order", step_id="step-2", executed=True, positive_response=True)
        )
        attributed_ids = {r.decision_id for r in res_step2 if r.attributed}
        assert attributed_ids == {d_step2.decision_id, d_global.decision_id}

        # step-1 remains pending until its own delayed signal arrives.
        pending = store.list_pending_decisions("run-order")
        assert [rec.decision_id for rec in pending] == [d_step1.decision_id]

        res_step1 = engine.attribute_run_signal(
            WorkflowSignal(run_id="run-order", step_id="step-1", executed=True, goal_completed=True)
        )
        assert [r.decision_id for r in res_step1] == [d_step1.decision_id]
        assert res_step1[0].reward == 3.0

        # Duplicate replay produces zero additional attributions.
        assert engine.attribute_run_signal(
            WorkflowSignal(run_id="run-order", step_id="step-1", executed=True, goal_completed=True)
        ) == []
        assert engine.verify_audit_integrity("wf-delay").ok is True
    finally:
        store.close()


def test_policy_version_selects_highest_active_and_updates_ema() -> None:
    with SQLiteDecisionStore(":memory:") as store:
        engine = create_default_engine(store, seed=9)
        engine.register_arm(workflow_id="wf-pv", arm_key="arm_1")
        engine.register_policy_version(
            workflow_id="wf-pv", policy_type="next_step", version=1, status="active"
        )
        pv2 = engine.register_policy_version(
            workflow_id="wf-pv", policy_type="next_step", version=2, status="active"
        )
        engine.register_policy_version(
            workflow_id="wf-pv", policy_type="next_step", version=3, status="archived"
        )

        ctx = DecisionContext(run_id="r-pv", workflow_id="wf-pv")
        d1 = engine.decide_next_step(ctx, step_id="s1")
        d2 = engine.decide_next_step(ctx, step_id="s2")
        assert d1.policy_version_id == pv2.version_id
        assert d2.policy_version_id == pv2.version_id

        engine.attribute_reward(d1.decision_id, outcome="positive_response", reward=1.0)
        engine.attribute_reward(d2.decision_id, outcome="goal_completed", reward=3.0)

        active = store.get_active_policy_version("wf-pv", "next_step")
        assert active is not None
        assert active.decisions_made == 2
        assert active.avg_reward == pytest.approx(0.1 * 3.0 + 0.9 * 1.0, abs=1e-6)


@pytest.mark.parametrize(
    ("column", "tampered_value"),
    [
        ("decision_json", '{"arm_key":"forged"}'),
        ("context_snapshot_json", '{"segment":"forged"}'),
        ("confidence", 0.9999),
        ("selected_arm_key", "forged_arm"),
        ("created_at", "1999-01-01T00:00:00+00:00"),
        ("record_hash", "0" * 64),
    ],
)
def test_sqlite_audit_tamper_detection_catches_every_immutable_column(
    tmp_path: Path, column: str, tampered_value: object
) -> None:
    db_path = tmp_path / f"tamper_{column}.sqlite"
    with SQLiteDecisionStore(db_path) as store:
        engine = create_default_engine(store, seed=12)
        engine.register_arm(workflow_id="wf-clean", arm_key="clean_arm")
        engine.register_arm(workflow_id="wf-target", arm_key="target_arm")

        clean_rec = engine.decide_next_step(
            DecisionContext(run_id="r-c", workflow_id="wf-clean"), step_id="s1"
        )
        target_rec = engine.decide_next_step(
            DecisionContext(run_id="r-t", workflow_id="wf-target"), step_id="s1"
        )
        # Legitimate delayed attribution must NOT invalidate record_hash.
        engine.attribute_reward(target_rec.decision_id, outcome="goal_completed", reward=3.0)
        assert engine.verify_audit_integrity().ok is True

    raw = sqlite3.connect(str(db_path))
    with raw:
        raw.execute(
            f"UPDATE decision_logs SET {column} = ? WHERE decision_id = ?",
            (tampered_value, target_rec.decision_id),
        )
    raw.close()

    with SQLiteDecisionStore(db_path) as check_store:
        eng = DecisionEngine(store=check_store)
        target_report = eng.verify_audit_integrity("wf-target")
        clean_report = eng.verify_audit_integrity("wf-clean")
        assert target_report.ok is False
        assert target_report.tampered_decision_ids == (target_rec.decision_id,)
        assert clean_report.ok is True
        assert clean_report.verified_records == 1
        assert clean_rec.decision_id not in target_report.tampered_decision_ids

    assert cli_main(["verify-db", str(db_path), "--workflow-id", "wf-clean"]) == 0
    assert cli_main(["verify-db", str(db_path), "--workflow-id", "wf-target"]) == 1


def test_policy_performance_empty_and_mixed_outcome_distribution() -> None:
    with SQLiteDecisionStore(":memory:") as store:
        engine = create_default_engine(store, seed=4)
        engine.register_arm(workflow_id="wf-perf", arm_key="a1")
        ctx = DecisionContext(run_id="r-1", workflow_id="wf-perf")
        d1 = engine.decide_next_step(ctx, step_id="s1")

        unattributed = engine.get_policy_performance("wf-perf", "next_step")
        assert unattributed["total_decisions"] == 1
        assert unattributed["attributed_decisions"] == 0
        assert unattributed["avg_reward"] is None
        assert unattributed["outcome_distribution"] == {}

        d2 = engine.decide_next_step(ctx, step_id="s2")
        engine.attribute_reward(d1.decision_id, outcome="goal_completed", reward=3.0)
        engine.attribute_reward(d2.decision_id, outcome="opted_out", reward=-2.0)

        perf = engine.get_policy_performance("wf-perf", "next_step")
        assert perf["attributed_decisions"] == 2
        assert perf["avg_reward"] == 0.5
        assert perf["outcome_distribution"]["goal_completed"] == {"count": 1, "share": 0.5}
        assert perf["outcome_distribution"]["opted_out"] == {"count": 1, "share": 0.5}


def test_reward_config_full_outcome_ladder() -> None:
    cfg = RewardConfig()
    cases = [
        (WorkflowSignal(run_id="r", executed=False), "pending", 0.0),
        (WorkflowSignal(run_id="r", executed=True), "executed", 0.0),
        (WorkflowSignal(run_id="r", executed=True, acknowledged=True), "acknowledged", 0.1),
        (WorkflowSignal(run_id="r", executed=True, acknowledged=True, engaged=True), "engaged", 0.2),
        (
            WorkflowSignal(run_id="r", executed=True, engaged=True, positive_response=True),
            "positive_response",
            1.0,
        ),
        (
            WorkflowSignal(run_id="r", executed=True, positive_response=True, goal_completed=True),
            "goal_completed",
            3.0,
        ),
        (
            WorkflowSignal(run_id="r", executed=True, goal_completed=True, failed_delivery=True),
            "failed_delivery",
            -0.5,
        ),
        (
            WorkflowSignal(run_id="r", executed=True, failed_delivery=True, opted_out=True),
            "opted_out",
            -2.0,
        ),
        (
            WorkflowSignal(run_id="r", executed=True, opted_out=True, abuse_report=True),
            "abuse_report",
            -5.0,
        ),
    ]
    for sig, expected_outcome, expected_reward in cases:
        assert cfg.determine_outcome(sig) == expected_outcome
        assert cfg.calculate_reward(sig) == expected_reward
