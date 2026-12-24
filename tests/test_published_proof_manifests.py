# SPDX-License-Identifier: Apache-2.0
"""Offline cryptographic, schema, cross-record pin, SBOM, and hygiene tests for published proof manifests."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import blake3
import pytest

from ci.check_purity import validate_cyclonedx_sbom
from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    record_canonical_blake3,
    verify_fetched_public_record,
    verify_public_record_signature,
)
from ck_core.jcs import loads_strict_ijson
from ck_core.paths import build_common_knowledge_uri, parse_common_knowledge_uri

REPO_ROOT = Path(__file__).resolve().parent.parent
PROOFS_DIR = REPO_ROOT / "proofs"
DOCS_PROOFS_DIR = REPO_ROOT / "docs" / "proofs"
SCHEMAS_DIR = REPO_ROOT / "schemas" / "v1"

MAX_FILE_BYTES = 100 * 1024
MAX_TOTAL_PACK_BYTES = 400 * 1024

EXPECTED_SIGNED_RECORDS: dict[str, set[str]] = {
    "exp1-150m-wan": {
        "project_record.json",
        "experiment_record.json",
        "checkpoint_manifest.json",
        "release_record.json",
        "reproduction_attestation.json",
    },
    "exp2-qwen3-coding-loop": {
        "project_record.json",
        "experiment_record.json",
        "dataset_manifest.json",
        "release_record.json",
        "reproduction_attestation.json",
    },
}

SIGNED_SCHEMA_VERSIONS = frozenset({
    "common-knowledge.project.v1",
    "common-knowledge.experiment.v1",
    "common-knowledge.dataset.v1",
    "common-knowledge.checkpoint.v1",
    "common-knowledge.contribution.v1",
    "common-knowledge.attestation.v1",
    "common-knowledge.release.v1",
    "common-knowledge.fork.v1",
})

PRIVATE_LEAK_RE = re.compile(r"/Volumes/|/Users/|" + "/" + "cursor" + "/" + "stores" + "/" + r"|bc-[0-9a-f]{8}\b")


@pytest.fixture(scope="module")
def schemas_and_registry() -> tuple[dict[str, dict[str, Any]], Any]:
    schemas = {
        fname: loads_strict_ijson((SCHEMAS_DIR / fname).read_text(encoding="utf-8"))
        for fname in EXPECTED_SCHEMA_FILENAMES
    }
    return schemas, build_schema_registry(schemas)


def _validate_against_v1_schema(
    obj: dict[str, Any],
    schema_version: str,
    schemas: dict[str, dict[str, Any]],
    registry: Any,
) -> None:
    schema_name = f"{schema_version}.schema.json"
    assert schema_name in schemas, f"unknown v1 schema {schema_name!r}"
    make_ecma_validator(schemas[schema_name], registry).validate(obj)


def test_proofs_pack_size_extensions_and_privacy_hygiene() -> None:
    assert PROOFS_DIR.is_dir(), "proofs/ directory must exist"
    assert DOCS_PROOFS_DIR.is_dir(), "docs/proofs/ directory must exist"

    total_bytes = 0
    proof_files = sorted(p for p in PROOFS_DIR.rglob("*") if p.is_file())
    doc_files = sorted(p for p in DOCS_PROOFS_DIR.rglob("*") if p.is_file())
    assert proof_files, "proofs/ must contain published manifests"
    assert doc_files, "docs/proofs/ must contain published proof reports"

    for path in [*proof_files, *doc_files]:
        assert not path.is_symlink(), f"symlink disallowed: {path}"
        suffix = path.suffix.lower()
        assert suffix not in BANNED_ARTIFACT_EXTENSIONS, f"banned binary extension in {path.relative_to(REPO_ROOT)}"
        assert suffix not in {".safetensors", ".tok16", ".gguf", ".torrent"}, f"bulk artifact disallowed in git: {path}"

        raw = path.read_bytes()
        assert len(raw) <= MAX_FILE_BYTES, f"{path.relative_to(REPO_ROOT)} exceeds 100 KiB ({len(raw)} bytes)"
        total_bytes += len(raw)

        text = raw.decode("utf-8")
        assert not PRIVATE_LEAK_RE.search(text), f"private path or agent ID leaked in {path.relative_to(REPO_ROOT)}"

    assert total_bytes <= MAX_TOTAL_PACK_BYTES, f"proofs/ + docs/proofs/ exceeds 400 KiB ({total_bytes} bytes)"


def test_all_published_signed_records_verify_offline_against_v1_schemas_and_ed25519(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
) -> None:
    schemas, registry = schemas_and_registry
    verified_count = 0

    for exp_dir_name, expected_files in EXPECTED_SIGNED_RECORDS.items():
        exp_dir = PROOFS_DIR / exp_dir_name
        assert exp_dir.is_dir(), f"missing proofs/{exp_dir_name}"

        records: dict[str, dict[str, Any]] = {}
        digests: dict[str, str] = {}
        for fname in sorted(expected_files):
            path = exp_dir / fname
            assert path.is_file(), f"missing signed record {path.relative_to(REPO_ROOT)}"
            rec = loads_strict_ijson(path.read_text(encoding="utf-8"))
            schema_version = rec.get("schema_version")
            assert schema_version in SIGNED_SCHEMA_VERSIONS, f"unexpected schema_version {schema_version!r} in {fname}"

            _validate_against_v1_schema(rec, schema_version, schemas, registry)

            storage_path = rec["signature"]["canonical_storage_path"]
            expected_uri = build_common_knowledge_uri(rec["author_pubkey"], storage_path)
            assert parse_common_knowledge_uri(expected_uri).schema_version == schema_version

            sig_digest = verify_public_record_signature(rec, fetched_uri=expected_uri)
            fetched_digest = verify_fetched_public_record(rec, fetched_uri=expected_uri)
            canonical_digest = record_canonical_blake3(rec)
            assert sig_digest == fetched_digest == canonical_digest

            records[fname] = rec
            digests[fname] = canonical_digest
            verified_count += 1

        # Cross-record JCS BLAKE3 provenance pins within each published experiment pack.
        assert records["experiment_record.json"]["project_record_blake3"] == digests["project_record.json"]
        assert records["release_record.json"]["project_record_blake3"] == digests["project_record.json"]

        if "dataset_manifest.json" in records:
            assert (
                records["experiment_record.json"]["dataset_manifest_ref"]["record_blake3"]
                == digests["dataset_manifest.json"]
            )

        if "checkpoint_manifest.json" in records:
            ckpt = records["checkpoint_manifest.json"]
            assert ckpt["project_record_blake3"] == digests["project_record.json"]
            assert ckpt["experiment_record_blake3"] == digests["experiment_record.json"]
            assert records["release_record.json"]["experiment_record_blake3"] == digests["experiment_record.json"]
            assert records["release_record.json"]["source_checkpoint_blake3"] == digests["checkpoint_manifest.json"]
            assert records["reproduction_attestation.json"]["target_record_blake3"] == digests["checkpoint_manifest.json"]
        else:
            assert records["reproduction_attestation.json"]["target_record_blake3"] == digests["release_record.json"]

    assert verified_count == 10


def test_published_sboms_and_evaluation_receipts_match_signed_records() -> None:
    # Experiment 1 SBOM and benchmark summary pin verification.
    exp1_dir = PROOFS_DIR / "exp1-150m-wan"
    exp1_sbom_path = exp1_dir / "cyclonedx-sbom.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp1_sbom_path.read_text(encoding="utf-8"))) == []
    exp1_sbom_b3 = blake3.blake3(exp1_sbom_path.read_bytes()).hexdigest()

    exp1_rel = loads_strict_ijson((exp1_dir / "release_record.json").read_text(encoding="utf-8"))
    exp1_ckpt = loads_strict_ijson((exp1_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    exp1_att = loads_strict_ijson((exp1_dir / "reproduction_attestation.json").read_text(encoding="utf-8"))
    exp1_bench = loads_strict_ijson((exp1_dir / "benchmark_result.json").read_text(encoding="utf-8"))
    exp1_trace_bytes = (exp1_dir / "parity_reference_trace_751_770.json").read_bytes()

    assert exp1_rel["sbom_blake3"] == exp1_sbom_b3
    assert exp1_ckpt["transitive_license_closure"]["sbom_blake3"] == exp1_sbom_b3
    assert exp1_att["checks"]["continuation_test"]["step1_rel_loss_delta"] == 0
    assert exp1_att["checks"]["continuation_test"]["step1_abs_loss_delta"] == 0
    assert exp1_bench["parity_20step"]["metrics"]["step1_rel_loss_delta"] == 0.0
    assert exp1_bench["tokens_trained"] == exp1_ckpt["tokens_consumed"] == 393_216_000

    artifacts_by_path = {a["relative_path"]: a for a in exp1_rel["artifacts"]}
    assert artifacts_by_path["eval/benchmark_result.json"]["blake3"] == blake3.blake3((exp1_dir / "benchmark_result.json").read_bytes()).hexdigest()
    assert artifacts_by_path["eval/parity_reference_trace_751_770.json"]["blake3"] == blake3.blake3(exp1_trace_bytes).hexdigest()
    assert artifacts_by_path["eval/parity_reference_trace_751_770.json"]["sha256"] == hashlib.sha256(exp1_trace_bytes).hexdigest()

    # Experiment 2 SBOM and OL10 gate report pin verification.
    exp2_dir = PROOFS_DIR / "exp2-qwen3-coding-loop"
    exp2_sbom_path = exp2_dir / "sbom.cdx.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp2_sbom_path.read_text(encoding="utf-8"))) == []
    exp2_sbom_b3 = blake3.blake3(exp2_sbom_path.read_bytes()).hexdigest()

    exp2_rel = loads_strict_ijson((exp2_dir / "release_record.json").read_text(encoding="utf-8"))
    exp2_gate_bytes = (exp2_dir / "exp2_ol10_gate_report.json").read_bytes()
    exp2_gate = loads_strict_ijson(exp2_gate_bytes.decode("utf-8"))

    assert exp2_rel["sbom_blake3"] == exp2_sbom_b3
    assert exp2_rel["release_kind"] == "documentation_bundle"
    assert exp2_gate["ol10_gate"]["promoted"] is False
    assert exp2_gate["ol10_gate"]["recommended_release_kind"] == "documentation_bundle"
    assert exp2_gate["ol10_gate"]["failed_limbs"] == ["lora_latency_overhead_le_15pct"]
    assert exp2_gate["suite"]["total_tasks"] == 320

    exp2_artifacts = {a["relative_path"]: a for a in exp2_rel["artifacts"]}
    assert exp2_artifacts["eval/exp2_ol10_gate_report.json"]["blake3"] == blake3.blake3(exp2_gate_bytes).hexdigest()
    assert exp2_artifacts["eval/exp2_ol10_gate_report.json"]["sha256"] == hashlib.sha256(exp2_gate_bytes).hexdigest()
