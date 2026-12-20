# SPDX-License-Identifier: Apache-2.0
"""Unified Common Knowledge CLI (`ck`) entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ck_core import __version__
from ck_core.spdx import SpdxError, evaluate_spdx


def _cmd_spdx_check(args: argparse.Namespace) -> int:
    try:
        chosen = evaluate_spdx(
            args.expression,
            category=args.category,
            public_domain_provenance=args.provenance,
        )
    except SpdxError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    payload: dict[str, str] = {
        "status": "OK",
        "category": args.category,
        "expression": args.expression,
        "chosen_branch": chosen,
    }
    if args.provenance is not None:
        payload["public_domain_provenance"] = args.provenance
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_purity(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    ci_dir = repo_root / "ci"
    if str(ci_dir) not in sys.path:
        sys.path.insert(0, str(ci_dir))
    import check_purity

    forwarded: list[str] = ["--repo-root", str(repo_root)]
    if args.static_only:
        forwarded.append("--static-only")
    if args.scan_binaries:
        forwarded.append("--scan-binaries")
    for path in args.scan_binary:
        forwarded.extend(["--scan-elf", path])
    if args.sbom_out:
        forwarded.extend(["--sbom-out", args.sbom_out])
    if args.validate_sbom:
        forwarded.extend(["--validate-sbom", args.validate_sbom])
    return int(check_purity.main(forwarded))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ck", description="Common Knowledge unified CLI (Apache-2.0)")
    parser.add_argument("--version", action="version", version=f"ck {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    spdx_p = sub.add_parser("spdx-check", help="Validate an SPDX 2.2 expression under OL9")
    spdx_p.add_argument("expression", help="SPDX 2.2 expression to evaluate")
    spdx_p.add_argument(
        "--category",
        choices=("first_party", "third_party_code", "dataset_and_base_weights"),
        default="third_party_code",
    )
    spdx_p.add_argument("--provenance", "--pd-provenance", dest="provenance", default=None)
    spdx_p.set_defaults(func=_cmd_spdx_check)

    purity_p = sub.add_parser("purity", help="Run the OL9 license, SBOM, zero-pickle, and binary gate")
    purity_p.add_argument("--repo-root", default=".")
    purity_p.add_argument("--static-only", action="store_true")
    purity_p.add_argument("--scan-binaries", action="store_true")
    purity_p.add_argument("--scan-elf", "--scan-binary", dest="scan_binary", action="append", default=[])
    purity_p.add_argument("--sbom-out", "--emit-sbom", dest="sbom_out", default=None)
    purity_p.add_argument("--validate-sbom", "--check-sbom", dest="validate_sbom", default=None)
    purity_p.set_defaults(func=_cmd_purity)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
