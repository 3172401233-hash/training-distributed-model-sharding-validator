"""Command-line entry point for the shard recovery planner."""

import argparse
import json
import sys
from typing import Any, Dict, Optional, Sequence

from .planner import build_recovery_plan


def load_request(path: str) -> Dict[str, Any]:
    if path == "-":
        return json.load(sys.stdin)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_plan(plan: Dict[str, Any], output_path: Optional[str]) -> None:
    rendered = json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    if output_path:
        with open(output_path, "w", encoding="utf-8") as handle:
            handle.write(rendered)
    else:
        sys.stdout.write(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m shard_recovery",
        description="Plan legal 64-to-80 shard loading, optimizer migration, and rollback scope.",
    )
    parser.add_argument("--input", "-i", required=True, help="Request JSON path; use - for stdin")
    parser.add_argument("--output", "-o", help="Write plan JSON here instead of stdout")
    parser.add_argument("--rank", help="Override request rank; use 'all' for a global plan")
    parser.add_argument(
        "--fail-on-blocking",
        action="store_true",
        help="Exit with status 1 when the plan contains blocking issues",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        request = load_request(args.input)
        rank: Any = args.rank if args.rank is not None else request.get("rank", "all")
        if isinstance(rank, str) and rank.strip().lstrip("-").isdigit():
            rank = int(rank)
        plan = build_recovery_plan(request, rank=rank)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        error = {
            "schema_version": "shard-recovery-plan/1.0",
            "ok": False,
            "error": "%s: %s" % (type(exc).__name__, exc),
        }
        sys.stdout.write(json.dumps(error, ensure_ascii=False, indent=2) + "\n")
        return 2

    write_plan(plan, args.output)
    if args.fail_on_blocking and plan["blocking_issues"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
