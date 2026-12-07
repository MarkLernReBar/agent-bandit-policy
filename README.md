# agent-bandit-policy

**Static multi-step agent workflows waste 32.2% of step budget on unresponsive runs and lock into one-size-fits-all actions, while unconstrained bandits starve cold arms or double-count delayed rewards.**
`agent-bandit-policy` pairs seeded contextual Thompson sampling, exact bounded-simplex exploration floors and ceilings, early-exit fatigue guardrails, and immutable SHA-256 SQLite audit logs using only the Python 3.11+ standard library.

[![CI](https://github.com/MarkLernReBar/agent-bandit-policy/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/agent-bandit-policy/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Tests: 45 passed](https://img.shields.io/badge/tests-45%20passed-brightgreen.svg)
![Dependencies: stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Why standard approaches break

Hardcoded A/B splits and naive bandit scripts fail in production workflows where rewards arrive hours later, segments prefer opposite actions, and sending step 5 to an unresponsive recipient causes opt-outs.

| Failure mode | What naive setups do | What agent-bandit-policy guarantees mechanically |
| --- | --- | --- |
| Premature arm starvation or runaway exploitation | Let Thompson sampling collapse onto one lucky early arm or skip exploration once pulls grow. | `project_bounded_simplex` projects selection probabilities onto `[min_arm_probability, max_arm_probability]` summing to `1.0`, and `min_pulls_per_arm` enforces cold-start warm-up first. |
| Wasted steps and opt-out penalties on dead runs | Execute every step of a 6-step workflow even after zero acknowledgement or explicit opt-outs. | `StopContinuePolicy` halts runs on hard caps, terminal negative signals, fatigue thresholds, and consecutive unacknowledged steps, cutting 226 of 701 steps and 77 of 107 opt-outs in the 200-episode simulation. |
| Sparse step-number bugs and false end-of-workflow stops | Compare `current_step_number >= total_steps` or default `has_next_step` to `False`, stopping step 5 of a 3-step sparse workflow numbered `1, 5, 9`. | `DecisionContext.has_next_step` is three-state (`True`, `False`, or `None` for unknown). Only an explicit `False` stops for end-of-workflow, and `steps_remaining` never subtracts ordinals from counts. |
| Double-counted delayed rewards and mutable decision logs | Update bandit posteriors every time a webhook replays and overwrite past decision rows in place. | `DecisionStore.attribute_decision_outcome` transitions `pending` rows atomically once, ignoring replays. `append_decision` raises `ImmutableDecisionError` on duplicates, and `verify_audit_integrity` checks SHA-256 `record_hash` digests. |
| Misaligned negative outcome overrides | Score negative overrides in reward math while recording a positive outcome label, skewing audit reports. | `RewardConfig.determine_outcome` and `RewardConfig.calculate_reward` share one negative-override priority order (`abuse_report`, `opted_out`, `failed_delivery` before positive signals). |

## Verify in 30 seconds

Install with dev tools, run all 45 tests, and execute the offline 200-episode SQLite simulation with zero API keys:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q
PYTHONPATH=src python3 examples/demo.py
```

Or install directly from GitHub:

```sh
pip install "git+https://github.com/MarkLernReBar/agent-bandit-policy.git"
agent-bandit-policy verify-db decisions.sqlite
```

Measured output from running `PYTHONPATH=src python3 examples/demo.py`:

```text
200-EPISODE MULTI-STEP WORKFLOW SIMULATION (540.7 ms, SQLite-backed)
--------------------------------------------------------------------------
Policy                          CumReward   Mean/Ep   Steps   Goals  OptOuts
static_uniform_no_guardrails        53.20     0.266     701      63      107
agent_bandit_policy                303.60     1.518     475      90       30
--------------------------------------------------------------------------
Cumulative reward lift: +250.40 (+1.252/episode)
Early-stop savings:     226 steps saved (32.2% reduction), 73 runs stopped early, 77 opt-outs avoided

Contextual arm specialization (bounded 5% floor / 85% ceiling):
  enterprise: executive_brief=165 (68%), self_serve_walkthrough=23 (9%), generic_followup=33 (14%), aggressive_pitch=22 (9%)
  smb       : executive_brief=14 (6%), self_serve_walkthrough=173 (75%), generic_followup=20 (9%), aggressive_pitch=25 (11%)

SQLite audit log integrity: 1023/1023 SHA-256 decision records verified
```

## Architecture and core mechanics

`DecisionEngine` decouples policy logic from storage through the `DecisionStore` protocol. Built-in `InMemoryDecisionStore` and `SQLiteDecisionStore` backends persist arms, per-context Beta posteriors, policy versions, and SHA-256 hashed decision logs without requiring an ORM, NumPy, or SciPy.

```mermaid
flowchart TD
    SNAP["Workflow Snapshot + StepEvent History"]
    CTX["ContextBuilder<br/>rates, fatigue inputs, 3-state has_next_step"]
    STOP["StopContinuePolicy<br/>hard caps, terminal signals, fatigue & silence exits"]
    NEXT["NextStepPolicy + ContextualBandit<br/>hierarchical Beta pooling, simplex floor/ceiling"]
    STORE["DecisionStore (InMemory / SQLite)<br/>append-only DecisionRecord + SHA-256 record_hash"]
    SIG["Delayed WorkflowSignal<br/>negative-override RewardConfig"]
    ATTR["Idempotent Attribution<br/>pending -> attributed once, update arm & policy EMA"]

    SNAP --> CTX --> STOP
    STOP -->|continue| NEXT --> STORE
    STOP -->|stop| STORE
    SIG --> ATTR --> STORE
```

### Bounded exploration and contextual pooling

Each arm tracks global `Beta(alpha, beta)` counts plus per-context `ContextBucketStats` buckets. At selection time, `ContextualBandit` pools global evidence with similarity-weighted context posteriors, scales concentration by `exploration_temperature`, estimates Thompson win shares using a local seeded `random.Random`, and projects the vector onto the bounded simplex `[min_arm_probability, max_arm_probability]` by bisection. Exact 95% credible intervals are computed in pure Python via regularized incomplete beta inversion (`beta_credible_interval`).

### Python API example

```python
from agent_bandit_policy import (
	ContextBuilder,
	ContextualBandit,
	DecisionEngine,
	ExplorationBounds,
	NextStepPolicy,
	SQLiteDecisionStore,
	StepEvent,
	StopContinuePolicy,
	WorkflowSignal,
)

store = SQLiteDecisionStore(":memory:")
bandit = ContextualBandit(
	bounds=ExplorationBounds(
		min_arm_probability=0.05,
		max_arm_probability=0.85,
		min_pulls_per_arm=2,
	),
	seed=42,
)
engine = DecisionEngine(
	store=store,
	next_step_policy=NextStepPolicy(store, bandit=bandit),
	stop_continue_policy=StopContinuePolicy(config={"max_steps_without_engagement": 3}),
	context_builder=ContextBuilder(),
)

engine.register_arm(workflow_id="wf-1", arm_key="executive_brief")
engine.register_arm(workflow_id="wf-1", arm_key="self_serve_walkthrough")

ctx = engine.context_builder.build(
	run_id="run-100",
	workflow_id="wf-1",
	current_step_number=1,
	total_steps=4,
	has_next_step=True,
	steps_after_current_step=3,
	attributes={"segment": "enterprise", "fit_score": 0.9},
	events=[StepEvent(executed=True, acknowledged=True, days_ago=1)],
)

stop_rec = engine.decide_stop_continue(ctx, step_id="step-1")
if stop_rec.decision["action"] == "continue":
	step_rec = engine.decide_next_step(ctx, step_id="step-1")
	engine.attribute_run_signal(
		WorkflowSignal(
			run_id="run-100",
			step_id="step-1",
			executed=True,
			acknowledged=True,
			goal_completed=True,
		)
	)

audit = engine.verify_audit_integrity("wf-1")
print(audit.ok, audit.verified_records, audit.total_records)
store.close()
```

### Project layout

```text
src/agent_bandit_policy/
  types.py      BanditArm, DecisionContext, DecisionRecord, Beta quantile math, SHA-256 hashing
  store.py      DecisionStore Protocol, InMemoryDecisionStore, SQLiteDecisionStore
  bandits.py    ExplorationBounds, simplex projection, Thompson, Contextual, EpsilonGreedy bandits
  policies.py   NextStepPolicy and StopContinuePolicy guardrails
  service.py    RewardConfig, ContextBuilder, DecisionEngine, idempotent delayed attribution
  cli.py        verify-db audit integrity command
  py.typed      PEP 561 type marker
examples/
  demo.py       200-episode multi-step workflow simulation comparing static vs bandit policy
tests/
  test_bandits.py
  test_policies.py
  test_store_and_engine.py
  test_simulation_invariants.py
```

## Development

```sh
ruff check src tests examples
mypy src --ignore-missing-imports
pytest -v
PYTHONPATH=src python3 examples/demo.py
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 6. Fleet operations, durable kernels, billing, and economics** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [deepfleet](https://github.com/MarkLernReBar/deepfleet) | Self-hostable mission control for LangChain Deep Agents with Python worker and code eject |
| [antigravity-plugin-openrouter](https://github.com/MarkLernReBar/antigravity-plugin-openrouter) | Native multi-model OpenRouter subagents and live CoT/cost MCP App telemetry |
| [sender-lifecycle-guard](https://github.com/MarkLernReBar/sender-lifecycle-guard) | Pin-first multi-rep sender identity routing and advisory-locked departed-sender freeze and atomic reassignment engine |
| [pg-stripe-credit-guard](https://github.com/MarkLernReBar/pg-stripe-credit-guard) | Monotonic Stripe webhook watermarks, subscription tombstones, and atomic PostgreSQL credit deduction guards in TypeScript and SQL |
| [agent-motion-runtime](https://github.com/MarkLernReBar/agent-motion-runtime) | Motion-routed LangGraph middleware, prose-first gate, and algebraic capability gates |
| [durable-agent-kernel](https://github.com/MarkLernReBar/durable-agent-kernel) | Crash-resumable batch kernel with fencing tokens, canary circuit breakers, and redaction |
| **agent-bandit-policy** (this repo) | Stdlib contextual-bandit step selection, early-stop guardrails, and SQLite audit logs |
| [bb-change-gate](https://github.com/MarkLernReBar/bb-change-gate) | Zero-LLM flock SHA-256 cron change gate skipping idle wakes at $0 |
| [survive-cap](https://github.com/MarkLernReBar/survive-cap) | Pure-Python Kaplan-Meier survival curves preventing 2.4x multi-step queue overbooking |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

## License

MIT License. Copyright (c) 2026 Mark Lerner. See [LICENSE](LICENSE).
