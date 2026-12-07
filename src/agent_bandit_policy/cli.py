"""Command-line interface for verifying SQLite audit logs and running offline simulations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .service import DecisionEngine
from .store import SQLiteDecisionStore


def _cmd_verify_db(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        print(f"ERROR: database not found: {db_path}", file=sys.stderr)
        return 1

    with SQLiteDecisionStore(db_path) as store:
        engine = DecisionEngine(store=store)
        report = engine.verify_audit_integrity(workflow_id=args.workflow_id)
        payload = {
            "db": str(db_path),
            "ok": report.ok,
            "total_records": report.total_records,
            "verified_records": report.verified_records,
            "tampered_decision_ids": list(report.tampered_decision_ids),
        }
        print(json.dumps(payload, indent=2))
        return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-bandit-policy",
        description="Verify immutable bandit decision logs or inspect workflow policy runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify-db",
        help="Verify SHA-256 audit log integrity for every decision in a SQLite store.",
    )
    p_verify.add_argument("db", help="Path to SQLite decision store file.")
    p_verify.add_argument(
        "--workflow-id",
        default=None,
        help="Optional workflow_id filter.",
    )
    p_verify.set_defaults(func=_cmd_verify_db)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
