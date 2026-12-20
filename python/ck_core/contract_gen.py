#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single machine-readable contract generator (ck-contract-gen) for Common Knowledge v1."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from jsonschema import Draft202012Validator
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT202012

from ck_core.constants import (
    DATASET_AND_BASE_WEIGHTS_SPDX,
    FIRST_PARTY_SPDX,
    PUBLIC_DOMAIN_PROVENANCE,
    THIRD_PARTY_CODE_SPDX,
)
from ck_core.jcs import loads_strict_ijson

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPEC_REL = Path("docs/spec/common-knowledge-v1.md")
DEFAULT_SCHEMAS_REL = Path("schemas/v1")
DEFAULT_VECTORS_REL = Path("vectors/v1")

EXPECTED_SCHEMA_FILENAMES: tuple[str, ...] = (
    "common-knowledge.common.v1.schema.json",
    "common-knowledge.project.v1.schema.json",
    "common-knowledge.experiment.v1.schema.json",
    "common-knowledge.dataset.v1.schema.json",
    "common-knowledge.checkpoint.v1.schema.json",
    "common-knowledge.contribution.v1.schema.json",
    "common-knowledge.attestation.v1.schema.json",
    "common-knowledge.release.v1.schema.json",
    "common-knowledge.fork.v1.schema.json",
    "common-knowledge.metadata-torrent.v1.schema.json",
    "common-knowledge.priv.node_policy.v1.schema.json",
    "common-knowledge.priv.sponsor_allowances.v1.schema.json",
    "common-knowledge.priv.fsm_state.v1.schema.json",
)

TEST_SEEDS: dict[str, dict[str, str]] = {
    "coordinator": {
        "seed_hex": "11" * 32,
        "pubkey_z32": "4bfmrcuwfq4ksqoupn6wcfxrh5enr1izdeyszmhfrntuf1mzoh5o",
    },
    "authorized_delegate": {
        "seed_hex": "22" * 32,
        "pubkey_z32": "wnpkm7d4c7caym93kzhpamjkn11hu8jdz4m9o3y1x9huopniwuay",
    },
    "volunteer_contributor": {
        "seed_hex": "33" * 32,
        "pubkey_z32": "n9fzu63meroxfcxccz1budmqbn3e7yj97cy6jjyyoqpamacyod8y",
    },
    "independent_verifier": {
        "seed_hex": "44" * 32,
        "pubkey_z32": "47cz1q7hnqtedgwnxt5k5pz5in1ji5oyx7r9fwr3fsc5ojppftry",
    },
    "fork_coordinator": {
        "seed_hex": "55" * 32,
        "pubkey_z32": "a4bncp684ceqai5nxxoyze134jjzj84ki71rehgx9x1uwpxzgjby",
    },
    "coordinator_paykit_app": {
        "seed_hex": "66" * 32,
        "pubkey_z32": "g14p1bbtk5fs5uam7cfn11pzksqjedjm3ps57dnuig3or68dw7dy",
        "pubkey_hex": "34b4d9043156cb6dcf0beb0a2949b7559c940d2bcb6dbe8c53a9b30278e3a746",
        "app_id_z32": "67bga5nc4uyqnhmzopjqwhaiho",
    },
    "fork_paykit_app": {
        "seed_hex": "77" * 32,
        "pubkey_z32": "3bj44dac4k5bumijfuzcj9kswjgsjgqiou881jm6ez87orh5cnuo",
        "pubkey_hex": "c853ad0f0cd2b619aea92ceec4fd56a24d6499d584ce79257e45cfd8139b60a7",
        "app_id_z32": "j1jhnkfes7ptm7a1q7om57qath",
    },
}


class ContractGenError(RuntimeError):
    """Raised when schema extraction, invariant verification, or parity check fails."""


def extract_json_blocks_strict(spec_path: Path) -> list[tuple[str, Any]]:
    """Extract and strictly parse every ```json block from common-knowledge-v1.md."""
    text = spec_path.read_text(encoding="utf-8")
    heading = ""
    in_json = False
    buf: list[str] = []
    blocks: list[tuple[str, Any]] = []
    for line in text.splitlines():
        if not in_json and line.startswith("#"):
            heading = line.strip()
        if not in_json and line.strip() == "```json":
            in_json = True
            buf = []
        elif in_json and line.strip() == "```":
            in_json = False
            blocks.append((heading, loads_strict_ijson("\n".join(buf))))
        elif in_json:
            buf.append(line)
    if in_json:
        raise ContractGenError(f"unclosed ```json block in {spec_path}")
    return blocks


def _collect_patterns(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        if "pattern" in obj and isinstance(obj["pattern"], str):
            out.add(obj["pattern"])
        for v in obj.values():
            _collect_patterns(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_patterns(item, out)


def build_schema_registry(schemas: dict[str, dict[str, Any]]) -> Registry[Any]:
    resources = [
        (schema["$id"], Resource.from_contents(schema, default_specification=DRAFT202012))
        for schema in schemas.values()
    ]
    return Registry().with_resources(resources)


def verify_schema_invariants(schemas: dict[str, dict[str, Any]]) -> None:
    """Assert OL9 enum parity, OL11 schema upgrades, Draft 2020-12 meta-schema, and regex validity."""
    if tuple(schemas.keys()) != EXPECTED_SCHEMA_FILENAMES:
        raise ContractGenError(
            f"schema filename set mismatch: got {tuple(schemas.keys())}, expected {EXPECTED_SCHEMA_FILENAMES}"
        )

    for fname, schema in schemas.items():
        Draft202012Validator.check_schema(schema)
        if schema.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
            raise ContractGenError(f"{fname}: must declare Draft 2020-12 $schema")

    common_defs = schemas["common-knowledge.common.v1.schema.json"]["$defs"]
    if tuple(common_defs["FirstPartyCodeAndWeightsSpdx"]["enum"]) != FIRST_PARTY_SPDX:
        raise ContractGenError("common schema FirstPartyCodeAndWeightsSpdx drifted from OL9")
    if tuple(common_defs["ThirdPartyCodeSpdx"]["enum"]) != THIRD_PARTY_CODE_SPDX:
        raise ContractGenError("common schema ThirdPartyCodeSpdx drifted from OL9")
    if tuple(common_defs["DatasetAndBaseWeightsSpdx"]["enum"]) != DATASET_AND_BASE_WEIGHTS_SPDX:
        raise ContractGenError("common schema DatasetAndBaseWeightsSpdx drifted from OL9")
    if tuple(common_defs["PublicDomainProvenance"]["enum"]) != PUBLIC_DOMAIN_PROVENANCE:
        raise ContractGenError("common schema PublicDomainProvenance drifted from OL9")

    # Verify OL11 DatasetManifest selection_provenance + selection_report_file and role enums.
    dataset_props = schemas["common-knowledge.dataset.v1.schema.json"]["properties"]
    if "selection_provenance" not in dataset_props or "selection_report_file" not in dataset_props:
        raise ContractGenError(
            "DatasetManifest schema missing OL11 selection_provenance / selection_report_file"
        )
    ckpt_roles = (
        schemas["common-knowledge.checkpoint.v1.schema.json"]["properties"]["files"]["items"][
            "properties"
        ]["role"]["enum"]
    )
    rel_roles = (
        schemas["common-knowledge.release.v1.schema.json"]["properties"]["artifacts"]["items"][
            "properties"
        ]["role"]["enum"]
    )
    if "selection_report" not in ckpt_roles or "selection_report" not in rel_roles:
        raise ContractGenError("CheckpointManifest / ReleaseRecord role enum missing 'selection_report'")

    # Verify OL11 ReleaseRecord quantized-copy parent lineage dependentRequired.
    release_schema = schemas["common-knowledge.release.v1.schema.json"]
    dep_req = release_schema.get("dependentRequired", {})
    lineage_fields = {"parent_release_uri", "parent_release_blake3", "parent_artifact_sha256"}
    for field in lineage_fields:
        peers = set(dep_req.get(field, []))
        if peers != (lineage_fields - {field}):
            raise ContractGenError(f"ReleaseRecord dependentRequired mismatch for {field!r}: {peers}")

    # Compile all schema regexes in Python and (when Node is present) ECMA-262 Unicode mode.
    patterns: set[str] = set()
    for schema in schemas.values():
        _collect_patterns(schema, patterns)
    for pat in sorted(patterns):
        re.compile(pat)
    node_bin = shutil.which("node")
    if node_bin is not None:
        proc = subprocess.run(
            [
                node_bin,
                "-e",
                "const pats = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
                "for (const p of pats) { new RegExp(p, 'u'); }",
            ],
            input=json.dumps(sorted(patterns)),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ContractGenError(f"ECMA-262 regex check failed: {proc.stderr.strip()}")


def extract_contracts_and_vectors(
    spec_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Extract all 13 canonical schemas and all golden/BEP52/adversarial test vectors from v1 spec."""
    blocks = extract_json_blocks_strict(spec_path)
    schemas: dict[str, dict[str, Any]] = {}
    public_records: list[dict[str, Any]] = []
    metadata_torrent: dict[str, Any] | None = None
    private_records: list[dict[str, Any]] = []
    bep52_vectors: list[dict[str, Any]] | None = None
    adversarial_vectors: dict[str, Any] | None = None

    for heading, obj in blocks:
        if isinstance(obj, dict) and "$schema" in obj and "$id" in obj:
            fname = str(obj["$id"]).rsplit("/", 1)[-1]
            schemas[fname] = obj
        elif isinstance(obj, dict) and "schema_version" in obj:
            sv = str(obj["schema_version"])
            if sv == "common-knowledge.metadata-torrent.v1":
                metadata_torrent = obj
            elif sv.startswith("common-knowledge.priv."):
                private_records.append(obj)
            elif sv.startswith("common-knowledge."):
                public_records.append(obj)
        elif isinstance(obj, list) and "6.20" in heading:
            bep52_vectors = obj
        elif isinstance(obj, dict) and "non_bmp_utf16_jcs" in obj:
            adversarial_vectors = obj

    ordered_schemas = {
        fname: schemas[fname] for fname in EXPECTED_SCHEMA_FILENAMES if fname in schemas
    }
    verify_schema_invariants(ordered_schemas)

    if len(public_records) != 16:
        raise ContractGenError(f"expected 16 public golden records, found {len(public_records)}")
    if metadata_torrent is None:
        raise ContractGenError("missing MetadataTorrentDescriptor golden vector")
    if len(private_records) != 3:
        raise ContractGenError(f"expected 3 private golden examples, found {len(private_records)}")
    if bep52_vectors is None or len(bep52_vectors) != 7:
        raise ContractGenError("expected 7 BEP 52 golden vectors")
    if adversarial_vectors is None:
        raise ContractGenError("missing Section 6.21 adversarial vectors")

    vectors_bundle = {
        "schema_version": "common-knowledge.golden-vectors.v1",
        "test_seeds": TEST_SEEDS,
        "public_records": public_records,
        "metadata_torrent_descriptor": metadata_torrent,
        "private_records": private_records,
        "bep52_vectors": bep52_vectors,
        "adversarial_vectors": adversarial_vectors,
    }
    return ordered_schemas, vectors_bundle


def _format_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def generate_or_check(
    spec_path: Path,
    schemas_dir: Path,
    vectors_dir: Path,
    check_only: bool = False,
) -> tuple[int, int]:
    schemas, vectors_bundle = extract_contracts_and_vectors(spec_path)
    vectors_path = vectors_dir / "golden-vectors.v1.json"

    if check_only:
        existing_schema_files = sorted(p.name for p in schemas_dir.glob("*.schema.json"))
        if existing_schema_files != sorted(EXPECTED_SCHEMA_FILENAMES):
            raise ContractGenError(
                f"schemas/v1 file set mismatch: {existing_schema_files} != {sorted(EXPECTED_SCHEMA_FILENAMES)}"
            )
        for fname, schema in schemas.items():
            on_disk = schemas_dir / fname
            actual = loads_strict_ijson(on_disk.read_text(encoding="utf-8"))
            if actual != schema or on_disk.read_text(encoding="utf-8") != _format_json(schema):
                raise ContractGenError(f"schema drift detected in {on_disk}")
        if not vectors_path.exists():
            raise ContractGenError(f"missing golden vectors bundle: {vectors_path}")
        actual_vec = loads_strict_ijson(vectors_path.read_text(encoding="utf-8"))
        if actual_vec != vectors_bundle or vectors_path.read_text(encoding="utf-8") != _format_json(vectors_bundle):
            raise ContractGenError(f"golden vectors drift detected in {vectors_path}")
        return len(schemas), len(vectors_bundle["public_records"]) + 1 + len(vectors_bundle["private_records"])

    schemas_dir.mkdir(parents=True, exist_ok=True)
    vectors_dir.mkdir(parents=True, exist_ok=True)
    for fname, schema in schemas.items():
        (schemas_dir / fname).write_text(_format_json(schema), encoding="utf-8")
    vectors_path.write_text(_format_json(vectors_bundle), encoding="utf-8")
    return len(schemas), len(vectors_bundle["public_records"]) + 1 + len(vectors_bundle["private_records"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ck-contract-gen",
        description="Emit or check all 13 canonical Common Knowledge v1 Draft 2020-12 JSON Schemas and golden vectors",
    )
    parser.add_argument(
        "--spec",
        default=str(DEFAULT_REPO_ROOT / DEFAULT_SPEC_REL),
        help="Path to docs/spec/common-knowledge-v1.md",
    )
    parser.add_argument(
        "--schemas-dir",
        default=str(DEFAULT_REPO_ROOT / DEFAULT_SCHEMAS_REL),
        help="Target directory for emitted schemas/v1/*.schema.json files",
    )
    parser.add_argument(
        "--vectors-dir",
        default=str(DEFAULT_REPO_ROOT / DEFAULT_VECTORS_REL),
        help="Target directory for emitted vectors/v1/golden-vectors.v1.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Assert 100% structural and byte-level equivalence without modifying files",
    )
    args = parser.parse_args(argv)

    try:
        n_schemas, n_examples = generate_or_check(
            spec_path=Path(args.spec).resolve(),
            schemas_dir=Path(args.schemas_dir).resolve(),
            vectors_dir=Path(args.vectors_dir).resolve(),
            check_only=args.check,
        )
    except ContractGenError as exc:
        print(f"CONTRACT-GEN FAILED: {exc}", file=sys.stderr)
        return 1

    verb = "VERIFIED" if args.check else "GENERATED"
    print(f"CONTRACT-GEN {verb}: {n_schemas} Draft 2020-12 schemas and {n_examples} golden examples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
