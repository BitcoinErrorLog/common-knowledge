# SPDX-License-Identifier: Apache-2.0
"""Unified Common Knowledge CLI (`ck`) entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from ck_core import __version__
from ck_core.spdx import SpdxError, validate_public_domain_provenance, validate_spdx_expression


def _cmd_spdx_check(args: argparse.Namespace) -> int:
    try:
        chosen = validate_spdx_expression(args.expression, category=args.category)
        if args.pd_provenance is not None:
            validate_public_domain_provenance(args.pd_provenance)
    except SpdxError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    payload = {
        "status": "OK",
        "category": args.category,
        "expression": args.expression,
        "chosen_branch": chosen,
    }
    if args.pd_provenance is not None:
        payload["public_domain_provenance"] = args.pd_provenance
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_purity(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    ci_dir = repo_root / "ci"
    if str(ci_dir) not in sys.path:
        sys.path.insert(0, str(ci_dir))
    import check_purity

    forwarded: list[str] = ["--repo-root", str(repo_root)]
    if args.emit_sbom:
        forwarded.extend(["--emit-sbom", args.emit_sbom])
    if args.check_sbom:
        forwarded.extend(["--check-sbom", args.check_sbom])
    return int(check_purity.main(forwarded))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ck",
        description="Common Knowledge unified CLI (Apache-2.0)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ck {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    spdx_p = sub.add_parser(
        "spdx-check",
        help="Validate an SPDX 2.2 expression against OL9 Three-Ring allowlists",
    )
    spdx_p.add_argument("expression", help="SPDX 2.2 expression to evaluate")
    spdx_p.add_argument(
        "--category",
        choices=("first_party", "third_party_code", "dataset_and_base_weights"),
        default="third_party_code",
        help="OL9 ring/category allowlist",
    )
    spdx_p.add_argument(
        "--pd-provenance",
        default=None,
        help="Optional public_domain_provenance code to validate",
    )
    spdx_p.set_defaults(func=_cmd_spdx_check)

    purity_p = sub.add_parser(
        "purity",
        help="Run the OL9 three-ring license, CycloneDX 1.6 SBOM, zero-pickle, and ELF purity gate",
    )
    purity_p.add_argument(
        "--repo-root",
        default=".",
        help="Path to the Common Knowledge repository root",
    )
    purity_p.add_argument(
        "--emit-sbom",
        default=None,
        help="Write a validated CycloneDX 1.6 JSON SBOM to this path",
    )
    purity_p.add_argument(
        "--check-sbom",
        default=None,
        help="Validate an existing CycloneDX 1.6 JSON SBOM file",
    )
    purity_p.set_defaults(func=_cmd_purity)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
