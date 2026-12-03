"""Command-line preparation of TRACE recordings and target-only cache export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Entry point for trace-prepare-data and python -m trace_data."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="convert official recordings or export aligned targets")
    prepare.add_argument("--dataset", choices=("bcic2a", "bcic2b", "openbmi"), required=True)
    prepare.add_argument("--protocol", choices=("loso", "cross_session", "cross-session", "cs", "tte"), default="loso")
    prepare.add_argument("--dataset-root", type=Path,
                         help="official GDF/MAT root, or OpenBMI raw_bids directory")
    prepare.add_argument("--cache-root", type=Path, required=True)
    prepare.add_argument("--subjects", type=int, nargs="+")
    prepare.add_argument("--subject-cache-root", type=Path,
                         help="optional existing OpenBMI whole-subject cache for physical CS split")
    verify = commands.add_parser("verify-openbmi", help="compare whole-cache session 2 against aligned targets")
    verify.add_argument("--subject-cache-root", type=Path, required=True)
    verify.add_argument("--aligned-cache-root", type=Path, required=True)
    verify.add_argument("--subjects", type=int, nargs="+", required=True)
    arguments = list(sys.argv[1:] if argv is None else argv)
    # The named executable also accepts flags directly: trace-prepare-data
    # --dataset bcic2a ..., while python -m trace_data prepare ... is explicit.
    if arguments and arguments[0].startswith("--") and arguments[0] != "--help":
        arguments.insert(0, "prepare")
    args = parser.parse_args(arguments)
    if args.command == "verify-openbmi":
        from .target import verify_openbmi_target
        report = [verify_openbmi_target(subject, args.subject_cache_root, args.aligned_cache_root)
                  for subject in args.subjects]
    else:
        subjects = args.subjects or list(range(1, 55 if args.dataset == "openbmi" else 10))
        is_cross_session = args.protocol != "loso"
        if args.subject_cache_root is not None and (args.dataset != "openbmi" or not is_cross_session):
            parser.error("--subject-cache-root applies only to OpenBMI cross_session")
        if args.dataset == "openbmi" and is_cross_session:
            if (args.dataset_root is None) == (args.subject_cache_root is None):
                parser.error("provide exactly one of --dataset-root or --subject-cache-root for OpenBMI cross_session")
            from .openbmi_cross_session.prepare_cache import prepare as export_aligned
            report = export_aligned(args.dataset_root, args.cache_root, subjects,
                                    subject_cache_root=args.subject_cache_root)
        else:
            if args.dataset_root is None:
                parser.error("--dataset-root is required for recording conversion")
            if args.dataset == "bcic2a":
                from .bcic2a.prepare_cache import build_cache
            elif args.dataset == "bcic2b":
                from .bcic2b.prepare_cache import build_cache
            else:
                from .openbmi.data import build_cache
            report = build_cache(args.dataset_root, args.cache_root, subjects)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
