# SPDX-License-Identifier: Apache-2.0
"""Unified Common Knowledge CLI (`ck`) entrypoint."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Sequence

from ck_core import __version__
from ck_core.spdx import SpdxError, evaluate_spdx


def _cmd_spdx_check(args: argparse.Namespace) -> int:
    try:
        chosen = evaluate_spdx(args.expression, category=args.category, public_domain_provenance=args.provenance)
    except SpdxError as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    payload = {"status": "OK", "category": args.category, "expression": args.expression, "chosen_branch": chosen}
    if args.provenance is not None:
        payload["public_domain_provenance"] = args.provenance
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_contract_gen(args: argparse.Namespace) -> int:
    from ck_core.contract_gen import main as cg_main

    forwarded: list[str] = []
    if args.spec:
        forwarded.extend(["--spec", args.spec])
    if args.schemas_dir:
        forwarded.extend(["--schemas-dir", args.schemas_dir])
    if args.vectors_dir:
        forwarded.extend(["--vectors-dir", args.vectors_dir])
    if args.check:
        forwarded.append("--check")
    return int(cg_main(forwarded))


def _cmd_purity(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve()
    ci_dir = str(repo_root / "ci")
    if ci_dir not in sys.path:
        sys.path.insert(0, ci_dir)
    import check_purity

    fwd = ["--repo-root", str(repo_root)]
    if args.static_only:
        fwd.append("--static-only")
    if args.scan_binaries:
        fwd.append("--scan-binaries")
    for path in args.scan_binary:
        fwd.extend(["--scan-elf", path])
    for flag, val in (("--artifact-dir", args.artifact_dir), ("--sbom-out", args.sbom_out), ("--validate-sbom", args.validate_sbom)):
        if val:
            fwd.extend([flag, val])
    return int(check_purity.main(fwd))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ck", description="Common Knowledge unified CLI (Apache-2.0)")
    p.add_argument("--version", action="version", version=f"ck {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("spdx-check", help="Validate an SPDX 2.2 expression under OL9")
    sp.add_argument("expression")
    sp.add_argument("--category", choices=("first_party", "third_party_code", "dataset_and_base_weights"), default="third_party_code")
    sp.add_argument("--provenance", "--pd-provenance", dest="provenance", default=None)
    sp.set_defaults(func=_cmd_spdx_check)
    pp = sub.add_parser("purity", help="Run the OL9 license, SBOM, zero-pickle, and binary gate")
    pp.add_argument("--repo-root", default=".")
    pp.add_argument("--static-only", action="store_true")
    pp.add_argument("--scan-binaries", action="store_true")
    pp.add_argument("--scan-elf", "--scan-binary", dest="scan_binary", action="append", default=[])
    pp.add_argument("--artifact-dir", default=None)
    pp.add_argument("--sbom-out", "--emit-sbom", dest="sbom_out", default=None)
    pp.add_argument("--validate-sbom", "--check-sbom", dest="validate_sbom", default=None)
    pp.set_defaults(func=_cmd_purity)
    cg = sub.add_parser("contract-gen", help="Emit or verify all 13 canonical Common Knowledge v1 Draft 2020-12 JSON Schemas")
    cg.add_argument("--spec", default=None)
    cg.add_argument("--schemas-dir", default=None)
    cg.add_argument("--vectors-dir", default=None)
    cg.add_argument("--check", action="store_true")
    cg.set_defaults(func=_cmd_contract_gen)
    try:
        importlib.import_module("ck_runtime.cli").register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_runtime", "ck_runtime.cli"}:
            raise
    try:
        importlib.import_module("ck_diloco.cli").register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_diloco", "ck_diloco.cli"}:
            raise
    try:
        importlib.import_module("ck_eval.cli").register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_eval", "ck_eval.cli"}:
            raise
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
