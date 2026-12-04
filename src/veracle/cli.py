r"""Command line interface working from counts.

Examples::

    veracle correct --items 3000 --judge-pass 2460 \
        --tp 190 --fn 10 --tn 160 --fp 40 --threshold 0.8

    veracle audit-size --half-width 0.03 --rate 0.7 --sensitivity 0.9 \
        --specificity 0.8 --items 5000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from veracle._version import __version__
from veracle.audit import JudgeAudit, audit_size
from veracle.correction import correct_rate
from veracle.decisions import threshold_decision
from veracle.exceptions import VeracleError

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veracle",
        description="Correct LLM-judge evaluations for judge error and make decisions.",
    )
    parser.add_argument("--version", action="version", version=f"veracle {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    cor = sub.add_parser("correct", help="Correct a judge-based pass rate.")
    cor.add_argument("--items", type=int, required=True, help="Number of judged items.")
    cor.add_argument("--judge-pass", type=int, required=True, help="Items the judge passed.")
    for flag, text in (
        ("--tp", "audit: human pass, judge pass"),
        ("--fn", "audit: human pass, judge fail"),
        ("--tn", "audit: human fail, judge fail"),
        ("--fp", "audit: human fail, judge pass"),
    ):
        cor.add_argument(flag, type=int, required=True, help=text)
    cor.add_argument("--alpha", type=float, default=0.05)
    cor.add_argument("--method", choices=("delta", "bootstrap"), default="delta")
    cor.add_argument("--seed", type=int, default=0)
    cor.add_argument("--threshold", type=float, help="Decide whether the rate exceeds this.")
    cor.add_argument("--json", action="store_true")

    plan = sub.add_parser("audit-size", help="Plan the number of human audit labels.")
    plan.add_argument("--half-width", type=float, required=True)
    plan.add_argument("--rate", type=float, required=True, help="Expected true pass rate.")
    plan.add_argument("--sensitivity", type=float, required=True)
    plan.add_argument("--specificity", type=float, required=True)
    plan.add_argument("--items", type=float, default=math.inf)
    plan.add_argument("--alpha", type=float, default=0.05)
    plan.add_argument("--design", choices=("random", "balanced"), default="random")
    plan.add_argument("--json", action="store_true")
    return parser


def _run(args: argparse.Namespace) -> dict[str, object]:
    if args.command == "audit-size":
        n = audit_size(
            args.half_width,
            args.rate,
            args.sensitivity,
            args.specificity,
            args.items,
            args.alpha,
            args.design,
        )
        return {"audit_size": n, "design": args.design}
    audit = JudgeAudit.from_counts(args.tp, args.fn, args.tn, args.fp)
    result = correct_rate(
        audit,
        n_items=args.items,
        n_pass=args.judge_pass,
        alpha=args.alpha,
        method=args.method,
        seed=args.seed,
    )
    out: dict[str, object] = {"audit": audit.to_dict(), "result": result.to_dict()}
    if args.threshold is not None:
        out["decision"] = threshold_decision(result, args.threshold, args.alpha).to_dict()
    return out


def _format(out: dict[str, object]) -> str:
    lines = []
    for key, value in out.items():
        if isinstance(value, dict):
            lines.append(f"{key}:")
            for k, v in value.items():
                shown = f"{v:.6g}" if isinstance(v, float) else str(v)
                lines.append(f"  {k}: {shown}")
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``veracle`` command. Returns the exit status."""
    args = _build_parser().parse_args(argv)
    try:
        out = _run(args)
    except (VeracleError, ValueError) as exc:
        print(f"veracle: error: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(json.dumps(out, indent=2) + "\n" if args.json else _format(out))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
