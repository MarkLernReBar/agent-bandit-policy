"""Storage protocol and built-in InMemory and SQLite backends for bandit policies."""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Protocol, runtime_checkable

from .types import BanditArm, DecisionRecord, PolicyVersion, utc_now_iso


class ImmutableDecisionError(ValueError):
    """Raised when a caller attempts to overwrite an existing decision log entry."""


@runtime_checkable
class DecisionStore(Protocol):
    """Persistence boundary for bandit arms, policy versions, and immutable decision logs."""

    def upsert_arm(self, arm: BanditArm) -> BanditArm:
        """Create or update a bandit arm."""
        ...

    def get_arm(self, arm_id: str) -> BanditArm | None:
        """Fetch one bandit arm by id."""
        ...

    def list_arms(
        self,
        workflow_id: str,
        arm_type: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[BanditArm]:
        """List bandit arms scoped to a workflow and optional arm type."""
        ...

    def save_policy_version(self, policy_version: PolicyVersion) -> PolicyVersion:
        """Create or update a policy version record."""
        ...

    def get_active_policy_version(
        self, workflow_id: str, policy_type: str
    ) -> PolicyVersion | None:
        """Return the highest-version active policy for a workflow and policy type."""
        ...

    def record_policy_reward(
        self, version_id: str, reward: float, *, ema_alpha: float = 0.1
    ) -> PolicyVersion | None:
        """Increment policy decision count and update exponential moving average reward."""
        ...

    def append_decision(self, record: DecisionRecord) -> DecisionRecord:
        """Append a new immutable decision log entry; raise if ``decision_id`` exists."""
        ...

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        """Fetch one decision record by id."""
        ...

    def list_decisions(
        self,
        *,
        workflow_id: str | None = None,
        run_id: str | None = None,
        decision_type: str | None = None,
        outcome: str | None = None,
        limit: int | None = None,
    ) -> list[DecisionRecord]:
        """Query decision records in reverse chronological order."""
        ...

    def list_pending_decisions(self, run_id: str) -> list[DecisionRecord]:
        """Return all pending (unattributed) decision records for a workflow run."""
        ...

    def attribute_decision_outcome(
        self,
        decision_id: str,
        *,
        outcome: str,
        reward: float,
        attributed_at: str | None = None,
    ) -> tuple[bool, DecisionRecord | None]:
        """Atomically transition a ``pending`` decision to an attributed outcome and reward.

        Returns ``(transitioned, updated_record)``. If the decision was already
        attributed, returns ``(False, existing_record)`` without modifying it so
        delayed reward events remain strictly idempotent.
        """
        ...


class InMemoryDecisionStore:
    """In-memory ``DecisionStore`` with deep-copy isolation for tests and offline simulations."""

    def __init__(self) -> None:
        self._arms: dict[str, BanditArm] = {}
        self._policies: dict[str, PolicyVersion] = {}
        self._decisions: dict[str, DecisionRecord] = {}
        self._decision_order: list[str] = []

    def upsert_arm(self, arm: BanditArm) -> BanditArm:
        stored = copy.deepcopy(arm)
        self._arms[stored.arm_id] = stored
        return copy.deepcopy(stored)

    def get_arm(self, arm_id: str) -> BanditArm | None:
        arm = self._arms.get(arm_id)
        return copy.deepcopy(arm) if arm is not None else None

    def list_arms(
        self,
        workflow_id: str,
        arm_type: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[BanditArm]:
        out: list[BanditArm] = []
        for arm in self._arms.values():
            if arm.workflow_id != workflow_id:
                continue
            if arm_type is not None and arm.arm_type != arm_type:
                continue
            if active_only and not arm.is_active:
                continue
            out.append(copy.deepcopy(arm))
        out.sort(key=lambda item: (item.arm_type, item.arm_key))
        return out

    def save_policy_version(self, policy_version: PolicyVersion) -> PolicyVersion:
        stored = copy.deepcopy(policy_version)
        self._policies[stored.version_id] = stored
        return copy.deepcopy(stored)

    def get_active_policy_version(
        self, workflow_id: str, policy_type: str
    ) -> PolicyVersion | None:
        matches = [
            p
            for p in self._policies.values()
            if p.workflow_id == workflow_id
            and p.policy_type == policy_type
            and p.status == "active"
        ]
        if not matches:
            return None
        matches.sort(key=lambda item: item.version, reverse=True)
        return copy.deepcopy(matches[0])

    def record_policy_reward(
        self, version_id: str, reward: float, *, ema_alpha: float = 0.1
    ) -> PolicyVersion | None:
        policy = self._policies.get(version_id)
        if policy is None:
            return None
        policy.decisions_made += 1
        if policy.avg_reward is None:
            policy.avg_reward = round(reward, 6)
        else:
            policy.avg_reward = round(
                ema_alpha * reward + (1.0 - ema_alpha) * policy.avg_reward, 6
            )
        return copy.deepcopy(policy)

    def append_decision(self, record: DecisionRecord) -> DecisionRecord:
        if record.decision_id in self._decisions:
            raise ImmutableDecisionError(
                f"DecisionRecord {record.decision_id!r} already exists and is immutable."
            )
        stored = copy.deepcopy(record)
        self._decisions[stored.decision_id] = stored
        self._decision_order.append(stored.decision_id)
        return copy.deepcopy(stored)

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        record = self._decisions.get(decision_id)
        return copy.deepcopy(record) if record is not None else None

    def list_decisions(
        self,
        *,
        workflow_id: str | None = None,
        run_id: str | None = None,
        decision_type: str | None = None,
        outcome: str | None = None,
        limit: int | None = None,
    ) -> list[DecisionRecord]:
        out: list[DecisionRecord] = []
        for decision_id in reversed(self._decision_order):
            record = self._decisions[decision_id]
            if workflow_id is not None and record.workflow_id != workflow_id:
                continue
            if run_id is not None and record.run_id != run_id:
                continue
            if decision_type is not None and record.decision_type != decision_type:
                continue
            if outcome is not None and record.outcome != outcome:
                continue
            out.append(copy.deepcopy(record))
            if limit is not None and len(out) >= limit:
                break
        return out

    def list_pending_decisions(self, run_id: str) -> list[DecisionRecord]:
        return [
            copy.deepcopy(self._decisions[did])
            for did in self._decision_order
            if self._decisions[did].run_id == run_id
            and self._decisions[did].outcome == "pending"
        ]

    def attribute_decision_outcome(
        self,
        decision_id: str,
        *,
        outcome: str,
        reward: float,
        attributed_at: str | None = None,
    ) -> tuple[bool, DecisionRecord | None]:
        record = self._decisions.get(decision_id)
        if record is None:
            return False, None
        if record.outcome != "pending":
            return False, copy.deepcopy(record)
        record.outcome = outcome
        record.reward = round(float(reward), 6)
        record.reward_attributed_at = attributed_at or utc_now_iso()
        return True, copy.deepcopy(record)


class SQLiteDecisionStore:
    """SQLite-backed ``DecisionStore`` with atomic outcome attribution and audit persistence."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self._path = str(path)
        self._conn = sqlite3.connect(self._path)
        self._conn.row_factory = sqlite3.Row
        if self._path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteDecisionStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS bandit_arms (
                    arm_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    arm_type TEXT NOT NULL,
                    arm_key TEXT NOT NULL,
                    alpha REAL NOT NULL,
                    beta REAL NOT NULL,
                    pulls INTEGER NOT NULL,
                    total_reward REAL NOT NULL,
                    avg_reward REAL,
                    confidence_lower REAL,
                    confidence_upper REAL,
                    is_active INTEGER NOT NULL,
                    context_filters_json TEXT NOT NULL,
                    arm_metadata_json TEXT NOT NULL,
                    context_stats_json TEXT NOT NULL,
                    last_pulled_at TEXT,
                    UNIQUE (workflow_id, arm_type, arm_key)
                );

                CREATE INDEX IF NOT EXISTS idx_arms_wf_type
                    ON bandit_arms (workflow_id, arm_type, is_active);

                CREATE TABLE IF NOT EXISTS policy_versions (
                    version_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    policy_type TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    decisions_made INTEGER NOT NULL,
                    avg_reward REAL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (workflow_id, policy_type, version)
                );

                CREATE INDEX IF NOT EXISTS idx_policy_active
                    ON policy_versions (workflow_id, policy_type, status, version);

                CREATE TABLE IF NOT EXISTS decision_logs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id TEXT NOT NULL UNIQUE,
                    workflow_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    step_id TEXT,
                    decision_type TEXT NOT NULL,
                    policy_version_id TEXT,
                    decision_json TEXT NOT NULL,
                    selected_arm_id TEXT,
                    selected_arm_key TEXT,
                    context_snapshot_json TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    alternatives_json TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    reward REAL,
                    reward_attributed_at TEXT,
                    created_at TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_decisions_run_outcome
                    ON decision_logs (run_id, outcome);
                CREATE INDEX IF NOT EXISTS idx_decisions_wf_type
                    ON decision_logs (workflow_id, decision_type);
                """
            )

    @staticmethod
    def _row_to_arm(row: sqlite3.Row) -> BanditArm:
        return BanditArm.from_dict(
            {
                "arm_id": row["arm_id"],
                "workflow_id": row["workflow_id"],
                "arm_type": row["arm_type"],
                "arm_key": row["arm_key"],
                "alpha": row["alpha"],
                "beta": row["beta"],
                "pulls": row["pulls"],
                "total_reward": row["total_reward"],
                "avg_reward": row["avg_reward"],
                "confidence_lower": row["confidence_lower"],
                "confidence_upper": row["confidence_upper"],
                "is_active": bool(row["is_active"]),
                "context_filters": json.loads(row["context_filters_json"]),
                "arm_metadata": json.loads(row["arm_metadata_json"]),
                "context_stats": json.loads(row["context_stats_json"]),
                "last_pulled_at": row["last_pulled_at"],
            }
        )

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> PolicyVersion:
        return PolicyVersion.from_dict(
            {
                "version_id": row["version_id"],
                "workflow_id": row["workflow_id"],
                "policy_type": row["policy_type"],
                "version": row["version"],
                "status": row["status"],
                "config": json.loads(row["config_json"]),
                "decisions_made": row["decisions_made"],
                "avg_reward": row["avg_reward"],
                "description": row["description"],
                "created_at": row["created_at"],
            }
        )

    @staticmethod
    def _row_to_decision(row: sqlite3.Row) -> DecisionRecord:
        return DecisionRecord.from_dict(
            {
                "decision_id": row["decision_id"],
                "workflow_id": row["workflow_id"],
                "run_id": row["run_id"],
                "step_id": row["step_id"],
                "decision_type": row["decision_type"],
                "policy_version_id": row["policy_version_id"],
                "decision": json.loads(row["decision_json"]),
                "selected_arm_id": row["selected_arm_id"],
                "selected_arm_key": row["selected_arm_key"],
                "context_snapshot": json.loads(row["context_snapshot_json"]),
                "reasoning": row["reasoning"],
                "confidence": row["confidence"],
                "alternatives_considered": json.loads(row["alternatives_json"]),
                "outcome": row["outcome"],
                "reward": row["reward"],
                "reward_attributed_at": row["reward_attributed_at"],
                "created_at": row["created_at"],
                "record_hash": row["record_hash"],
            }
        )

    def upsert_arm(self, arm: BanditArm) -> BanditArm:
        data = arm.to_dict()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO bandit_arms (
                    arm_id, workflow_id, arm_type, arm_key,
                    alpha, beta, pulls, total_reward, avg_reward,
                    confidence_lower, confidence_upper, is_active,
                    context_filters_json, arm_metadata_json, context_stats_json,
                    last_pulled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arm_id) DO UPDATE SET
                    workflow_id=excluded.workflow_id,
                    arm_type=excluded.arm_type,
                    arm_key=excluded.arm_key,
                    alpha=excluded.alpha,
                    beta=excluded.beta,
                    pulls=excluded.pulls,
                    total_reward=excluded.total_reward,
                    avg_reward=excluded.avg_reward,
                    confidence_lower=excluded.confidence_lower,
                    confidence_upper=excluded.confidence_upper,
                    is_active=excluded.is_active,
                    context_filters_json=excluded.context_filters_json,
                    arm_metadata_json=excluded.arm_metadata_json,
                    context_stats_json=excluded.context_stats_json,
                    last_pulled_at=excluded.last_pulled_at
                """,
                (
                    data["arm_id"],
                    data["workflow_id"],
                    data["arm_type"],
                    data["arm_key"],
                    data["alpha"],
                    data["beta"],
                    data["pulls"],
                    data["total_reward"],
                    data["avg_reward"],
                    data["confidence_lower"],
                    data["confidence_upper"],
                    int(data["is_active"]),
                    json.dumps(data["context_filters"], sort_keys=True),
                    json.dumps(data["arm_metadata"], sort_keys=True),
                    json.dumps(data["context_stats"], sort_keys=True),
                    data["last_pulled_at"],
                ),
            )
        reloaded = self.get_arm(arm.arm_id)
        assert reloaded is not None
        return reloaded

    def get_arm(self, arm_id: str) -> BanditArm | None:
        row = self._conn.execute(
            "SELECT * FROM bandit_arms WHERE arm_id = ?", (arm_id,)
        ).fetchone()
        return self._row_to_arm(row) if row is not None else None

    def list_arms(
        self,
        workflow_id: str,
        arm_type: str | None = None,
        *,
        active_only: bool = True,
    ) -> list[BanditArm]:
        clauses = ["workflow_id = ?"]
        params: list[object] = [workflow_id]
        if arm_type is not None:
            clauses.append("arm_type = ?")
            params.append(arm_type)
        if active_only:
            clauses.append("is_active = 1")
        query = (
            f"SELECT * FROM bandit_arms WHERE {' AND '.join(clauses)} "
            "ORDER BY arm_type ASC, arm_key ASC"
        )
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_arm(row) for row in rows]

    def save_policy_version(self, policy_version: PolicyVersion) -> PolicyVersion:
        data = policy_version.to_dict()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO policy_versions (
                    version_id, workflow_id, policy_type, version, status,
                    config_json, decisions_made, avg_reward, description, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version_id) DO UPDATE SET
                    status=excluded.status,
                    config_json=excluded.config_json,
                    decisions_made=excluded.decisions_made,
                    avg_reward=excluded.avg_reward,
                    description=excluded.description
                """,
                (
                    data["version_id"],
                    data["workflow_id"],
                    data["policy_type"],
                    data["version"],
                    data["status"],
                    json.dumps(data["config"], sort_keys=True),
                    data["decisions_made"],
                    data["avg_reward"],
                    data["description"],
                    data["created_at"],
                ),
            )
        row = self._conn.execute(
            "SELECT * FROM policy_versions WHERE version_id = ?",
            (policy_version.version_id,),
        ).fetchone()
        assert row is not None
        return self._row_to_policy(row)

    def get_active_policy_version(
        self, workflow_id: str, policy_type: str
    ) -> PolicyVersion | None:
        row = self._conn.execute(
            """
            SELECT * FROM policy_versions
            WHERE workflow_id = ? AND policy_type = ? AND status = 'active'
            ORDER BY version DESC
            LIMIT 1
            """,
            (workflow_id, policy_type),
        ).fetchone()
        return self._row_to_policy(row) if row is not None else None

    def record_policy_reward(
        self, version_id: str, reward: float, *, ema_alpha: float = 0.1
    ) -> PolicyVersion | None:
        with self._conn:
            row = self._conn.execute(
                "SELECT * FROM policy_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
            if row is None:
                return None
            decisions_made = int(row["decisions_made"]) + 1
            prev_avg = row["avg_reward"]
            if prev_avg is None:
                new_avg = round(float(reward), 6)
            else:
                new_avg = round(
                    ema_alpha * float(reward) + (1.0 - ema_alpha) * float(prev_avg), 6
                )
            self._conn.execute(
                """
                UPDATE policy_versions
                SET decisions_made = ?, avg_reward = ?
                WHERE version_id = ?
                """,
                (decisions_made, new_avg, version_id),
            )
            updated = self._conn.execute(
                "SELECT * FROM policy_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
        return self._row_to_policy(updated) if updated is not None else None

    def append_decision(self, record: DecisionRecord) -> DecisionRecord:
        data = record.to_dict()
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO decision_logs (
                        decision_id, workflow_id, run_id, step_id, decision_type,
                        policy_version_id, decision_json, selected_arm_id, selected_arm_key,
                        context_snapshot_json, reasoning, confidence, alternatives_json,
                        outcome, reward, reward_attributed_at, created_at, record_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        data["decision_id"],
                        data["workflow_id"],
                        data["run_id"],
                        data["step_id"],
                        data["decision_type"],
                        data["policy_version_id"],
                        json.dumps(data["decision"], sort_keys=True),
                        data["selected_arm_id"],
                        data["selected_arm_key"],
                        json.dumps(data["context_snapshot"], sort_keys=True),
                        data["reasoning"],
                        data["confidence"],
                        json.dumps(data["alternatives_considered"], sort_keys=True),
                        data["outcome"],
                        data["reward"],
                        data["reward_attributed_at"],
                        data["created_at"],
                        data["record_hash"],
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ImmutableDecisionError(
                f"DecisionRecord {record.decision_id!r} already exists and is immutable."
            ) from exc
        reloaded = self.get_decision(record.decision_id)
        assert reloaded is not None
        return reloaded

    def get_decision(self, decision_id: str) -> DecisionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM decision_logs WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        return self._row_to_decision(row) if row is not None else None

    def list_decisions(
        self,
        *,
        workflow_id: str | None = None,
        run_id: str | None = None,
        decision_type: str | None = None,
        outcome: str | None = None,
        limit: int | None = None,
    ) -> list[DecisionRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if workflow_id is not None:
            clauses.append("workflow_id = ?")
            params.append(workflow_id)
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if decision_type is not None:
            clauses.append("decision_type = ?")
            params.append(decision_type)
        if outcome is not None:
            clauses.append("outcome = ?")
            params.append(outcome)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            limit_sql = "LIMIT ?"
            params.append(limit)
        query = f"SELECT * FROM decision_logs {where_sql} ORDER BY seq DESC {limit_sql}"
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_decision(row) for row in rows]

    def list_pending_decisions(self, run_id: str) -> list[DecisionRecord]:
        rows = self._conn.execute(
            """
            SELECT * FROM decision_logs
            WHERE run_id = ? AND outcome = 'pending'
            ORDER BY seq ASC
            """,
            (run_id,),
        ).fetchall()
        return [self._row_to_decision(row) for row in rows]

    def attribute_decision_outcome(
        self,
        decision_id: str,
        *,
        outcome: str,
        reward: float,
        attributed_at: str | None = None,
    ) -> tuple[bool, DecisionRecord | None]:
        timestamp = attributed_at or utc_now_iso()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE decision_logs
                SET outcome = ?, reward = ?, reward_attributed_at = ?
                WHERE decision_id = ? AND outcome = 'pending'
                """,
                (outcome, round(float(reward), 6), timestamp, decision_id),
            )
            transitioned = cursor.rowcount == 1
        return transitioned, self.get_decision(decision_id)
