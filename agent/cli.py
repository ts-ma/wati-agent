"""
Minimal CLI for the WATI automation agent.
"""

from __future__ import annotations

import argparse

from agent.client import get_client
from agent.executor import execute_sync
from agent.planner import MissingInfoError, plan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wati-agent",
        description="Translate a natural-language WhatsApp workflow instruction into WATI API calls.",
    )
    parser.add_argument("instruction", help="Natural-language instruction to plan and execute.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the execution plan without making API calls.",
    )
    parser.add_argument(
        "--auto-confirm",
        action="store_true",
        help="Skip confirmation prompts for high-risk actions.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    print("Planning instruction...")

    try:
        execution_plan = plan(args.instruction)
    except MissingInfoError as exc:
        print(f"Missing information: {exc.question}")
        return 2
    except Exception as exc:
        print(f"Planner error: {exc}")
        return 1

    try:
        print("Planner ready. Preparing client...")
        client = get_client()
        result = execute_sync(
            execution_plan,
            client,
            dry_run=args.dry_run,
            auto_confirm=args.auto_confirm,
        )
    except Exception as exc:
        print(f"Execution error: {exc}")
        return 1

    return 0 if result.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
