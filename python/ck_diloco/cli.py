# SPDX-License-Identifier: Apache-2.0
"""CLI subcommands for ck spdx-gate and ck diloco architecture introspection."""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
from typing import Any

from ck_core.jcs import loads_strict_ijson
from ck_diloco.codec import CANONICAL_150M_ARCH, CANONICAL_HEADER_BYTES, DENSE_BF16_WIRE_BYTES, SPARSELOCO_WIRE_BYTES
from ck_diloco.records import read_file_bounded_nofollow, read_seed_file_or_env
from ck_diloco.spdx_gate import SpdxGateError, build_permissive_dataset, evaluate_common_pile_document


def _cmd_spdx_gate_check_doc(args: argparse.Namespace) -> int:
    doc: dict[str, Any] = {
        "source": args.source, "doc_id": args.doc_id, "text": "sample document text",
        "license": args.license, "source_commit_sha": args.commit_sha, "source_url": args.source_url,
        "snapshot_identifier": args.snapshot_id, "public_domain_provenance": args.provenance,
        "copyright_notice": args.copyright_notice,
    }
    if args.license_type:
        doc["license_type"] = args.license_type
    if args.repo_name:
        doc["repo_name"] = args.repo_name
    if args.detected_license:
        doc["detected_licenses"] = list(args.detected_license)
    if args.video_id:
        doc["video_id"] = args.video_id
        doc["per_video_license_verified"] = args.per_video_verified
        doc["video_license_snapshot_sha256"] = args.video_snapshot_sha256
    if args.gov_agency:
        doc["gov_agency"] = args.gov_agency
    if args.publication_year is not None:
        doc["publication_year"] = args.publication_year
    if args.evidence_json:
        try:
            doc["provenance_evidence"] = loads_strict_ijson(args.evidence_json)
        except ValueError as exc:
            print(f"SPDX-GATE FAILED: invalid --evidence-json: {exc}", file=sys.stderr)
            return 2
    if args.evidence_sha256:
        doc["provenance_evidence_sha256"] = args.evidence_sha256
    dec = evaluate_common_pile_document(doc)
    print(json.dumps({"accepted": dec.accepted, "reason": dec.reason, "pool": dec.pool, "license_spdx": dec.license_spdx, "public_domain_provenance": dec.public_domain_provenance}, indent=2))
    return 0 if dec.accepted else 2


def _cmd_spdx_gate_build(args: argparse.Namespace) -> int:
    try:
        raw_in = read_file_bounded_nofollow(Path(args.input), max_bytes=args.max_input_bytes)
        docs = [loads_strict_ijson(ln) for ln in raw_in.decode("utf-8").splitlines() if ln.strip()]
        seed = read_seed_file_or_env(args.curator_seed_file, env_var="CK_CURATOR_SEED_HEX")
        created = args.created_at or (time.time_ns() // 1_000)
        res = build_permissive_dataset(
            docs, output_dir=Path(args.output_dir), project_slug=args.project_slug, seed_32b=seed,
            created_at_micros=created, dataset_name=args.name, aggregate_license_spdx=args.aggregate_license,
            include_selection_report=not args.no_selection_report, allow_custom_source=args.allow_custom_source,
        )
    except (SpdxGateError, ValueError, FileNotFoundError) as exc:
        print(f"SPDX-GATE FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "dataset_id": res["manifest"]["dataset_id"], "dataset_urn": res["manifest"]["dataset_urn"],
        "manifest_blake3": res["manifest_blake3"], "bundle_infohash_v2": res["bundle_infohash_v2"],
        "accepted_docs": res["accepted_docs"], "rejected_docs": res["rejected_docs"],
        "pool_counts": res["pool_counts"], "total_tokens": res["total_tokens"],
    }, indent=2))
    return 0


def _cmd_diloco_arch_info(_args: argparse.Namespace) -> int:
    print(json.dumps({
        "architecture": CANONICAL_150M_ARCH.name, **CANONICAL_150M_ARCH.summary(),
        "fixed_header_bytes": CANONICAL_HEADER_BYTES,
        "sparseloco_wire_bytes": {str(k): v for k, v in sorted(SPARSELOCO_WIRE_BYTES.items())},
        "dense_bf16_wire_bytes": DENSE_BF16_WIRE_BYTES,
    }, indent=2))
    return 0


def register_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sg = sub.add_parser("spdx-gate", help="Common Pile v0.1 OL9 SPDX gate, ck-bpe-32k-cp01, and .tok16 builder")
    sg_sub = sg.add_subparsers(dest="spdx_gate_cmd", required=True)
    sg_chk = sg_sub.add_parser("check-doc", help="Evaluate one Common Pile document under affirmative OL9 rules")
    for flag, kw in (
        ("--source", {"required": True}), ("--doc-id", {"default": "doc-0"}), ("--license", {"required": True}),
        ("--provenance", {"default": None}), ("--commit-sha", {"default": "a" * 40}),
        ("--source-url", {"default": "https://data.example.org/common-pile-v0.1"}), ("--snapshot-id", {"default": "snap-v1"}),
        ("--copyright-notice", {"default": None}), ("--license-type", {"default": None}), ("--repo-name", {"default": None}),
        ("--detected-license", {"action": "append", "default": []}), ("--video-id", {"default": None}),
        ("--per-video-verified", {"action": "store_true"}), ("--video-snapshot-sha256", {"default": None}),
        ("--gov-agency", {"default": None}), ("--publication-year", {"type": int, "default": None}),
        ("--evidence-json", {"default": None}), ("--evidence-sha256", {"default": None}),
    ):
        sg_chk.add_argument(flag, **kw)
    sg_chk.set_defaults(func=_cmd_spdx_gate_check_doc)

    sg_bld = sg_sub.add_parser("build", help="Filter JSONL corpus into 3-pool .tok16 shards and signed DatasetManifest")
    for flag, kw in (
        ("--input", {"required": True}), ("--output-dir", {"required": True}), ("--project-slug", {"required": True}),
        ("--curator-seed-file", {"default": None}), ("--max-input-bytes", {"type": int, "default": 67_108_864}),
        ("--name", {"default": "common-pile-v0.1-permissive"}), ("--aggregate-license", {"default": "ODC-By-1.0"}),
        ("--created-at", {"type": int, "default": None}), ("--no-selection-report", {"action": "store_true"}),
        ("--allow-custom-source", {"action": "store_true"}),
    ):
        sg_bld.add_argument(flag, **kw)
    sg_bld.set_defaults(func=_cmd_spdx_gate_build)

    dl = sub.add_parser("diloco", help="Ring 1 Apache-2.0 150M DiLoCo / SparseLoCo architecture")
    dl_sub = dl.add_subparsers(dest="diloco_cmd", required=True)
    dl_sub.add_parser("arch-info", help="Print canonical 149,059,584-param / 200-tensor / 24 KiB wire table").set_defaults(func=_cmd_diloco_arch_info)
