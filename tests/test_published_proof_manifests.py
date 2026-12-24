# SPDX-License-Identifier: Apache-2.0
"""Offline cryptographic, schema, cross-record pin, Track C, SBOM, and hygiene tests for published proof manifests."""

from __future__ import annotations

import copy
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
    CryptoContractError,
    decode_canonical_ed25519_sig,
    ed25519_verify_strict,
    record_canonical_blake3,
    verify_fetched_public_record,
    verify_public_record_signature,
    z32_decode,
)
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import build_common_knowledge_uri, parse_common_knowledge_uri
from ck_eval.drill import OPERATOR_APPROVAL_SIG_DOMAIN, _verify_gate_signature
from ck_eval.sandbox import SandboxSecurityError, verify_sandbox_receipt

REPO_ROOT = Path(__file__).resolve().parent.parent
PROOFS_DIR = REPO_ROOT / "proofs"
DOCS_PROOFS_DIR = REPO_ROOT / "docs" / "proofs"
SCHEMAS_DIR = REPO_ROOT / "schemas" / "v1"

MAX_FILE_BYTES = 100 * 1024
MAX_TOTAL_PACK_BYTES = 400 * 1024

EXPECTED_SIGNED_RECORDS: dict[str, set[str]] = {
    "exp1-150m-wan": {
        "project_record.json", "experiment_record.json", "checkpoint_manifest.json",
        "release_record.json", "reproduction_attestation.json",
    },
    "exp2-qwen3-coding-loop": {
        "project_record.json", "experiment_record.json", "dataset_manifest.json",
        "release_record.json", "reproduction_attestation.json",
    },
}

SIGNED_SCHEMA_VERSIONS = frozenset({
    "common-knowledge.project.v1", "common-knowledge.experiment.v1", "common-knowledge.dataset.v1",
    "common-knowledge.checkpoint.v1", "common-knowledge.contribution.v1",
    "common-knowledge.attestation.v1", "common-knowledge.release.v1", "common-knowledge.fork.v1",
})

PRIVATE_LEAK_RE = re.compile(
    r"/Volumes/|/Users/|/root/|/home/|/var/lib/ck|" + "/" + "cursor" + "/" + "stores" + "/"
    + r"|bc-[0-9a-f]{8}\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|[\u2014\u2013]"
)

TRACK_C_NONCE = "ba1ea201c1fc442691bd94be42c0e91cdd6024a2383271e3a2dbffb32cb52643"
TRACK_C_RUNNER_PK = "njjdq9gffwowsgbcp6bxr3gdhbfstfsqi594xf6rgznaugys81yo"
TRACK_C_OBSERVER_PK = "ynnawciaef9txenu47ns1xjgqdnu5rpw7nsoo5ceakdhafd69cxy"
TRACK_C_VERIFIER_PK = "bwkgjka65d8mttkbq15zxj6dxr56wchw6pphu9ouxzim8o41d9jo"


@pytest.fixture(scope="module")
def schemas_and_registry() -> tuple[dict[str, dict[str, Any]], Any]:
    schemas = {f: loads_strict_ijson((SCHEMAS_DIR / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    return schemas, build_schema_registry(schemas)


def _validate_against_v1_schema(obj: dict[str, Any], schema_version: str, schemas: dict[str, dict[str, Any]], registry: Any) -> None:
    schema_name = f"{schema_version}.schema.json"
    assert schema_name in schemas, f"unknown v1 schema {schema_name!r}"
    make_ecma_validator(schemas[schema_name], registry).validate(obj)


def test_proofs_pack_size_extensions_and_privacy_hygiene() -> None:
    proof_files = sorted(p for p in PROOFS_DIR.rglob("*") if p.is_file())
    doc_files = sorted(p for p in DOCS_PROOFS_DIR.rglob("*") if p.is_file())
    assert proof_files and doc_files

    total_bytes = 0
    for path in [*proof_files, *doc_files]:
        assert not path.is_symlink(), f"symlink disallowed: {path}"
        suffix = path.suffix.lower()
        assert suffix not in BANNED_ARTIFACT_EXTENSIONS, f"banned extension in {path.relative_to(REPO_ROOT)}"
        assert suffix not in {".safetensors", ".tok16", ".gguf", ".torrent"}, f"bulk binary disallowed: {path}"
        raw = path.read_bytes()
        assert len(raw) <= MAX_FILE_BYTES, f"{path.relative_to(REPO_ROOT)} exceeds 100 KiB ({len(raw)} bytes)"
        total_bytes += len(raw)
        m = PRIVATE_LEAK_RE.search(raw.decode("utf-8"))
        assert m is None, f"hygiene violation {m.group(0)!r} in {path.relative_to(REPO_ROOT)}"

    assert total_bytes <= MAX_TOTAL_PACK_BYTES, f"proofs/ + docs/proofs/ exceeds 400 KiB ({total_bytes} bytes)"


def test_all_published_signed_records_verify_offline_against_v1_schemas_and_ed25519(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
) -> None:
    schemas, registry = schemas_and_registry
    verified_count = 0

    for exp_dir_name, expected_files in EXPECTED_SIGNED_RECORDS.items():
        exp_dir = PROOFS_DIR / exp_dir_name
        records: dict[str, dict[str, Any]] = {}
        digests: dict[str, str] = {}
        for fname in sorted(expected_files):
            rec = loads_strict_ijson((exp_dir / fname).read_text(encoding="utf-8"))
            sv = rec.get("schema_version")
            assert sv in SIGNED_SCHEMA_VERSIONS
            _validate_against_v1_schema(rec, sv, schemas, registry)

            expected_uri = build_common_knowledge_uri(rec["author_pubkey"], rec["signature"]["canonical_storage_path"])
            assert parse_common_knowledge_uri(expected_uri).schema_version == sv
            sig_digest = verify_public_record_signature(rec, fetched_uri=expected_uri)
            assert sig_digest == verify_fetched_public_record(rec, fetched_uri=expected_uri) == record_canonical_blake3(rec)
            records[fname], digests[fname] = rec, sig_digest
            verified_count += 1

        assert records["experiment_record.json"]["project_record_blake3"] == digests["project_record.json"]
        assert records["release_record.json"]["project_record_blake3"] == digests["project_record.json"]
        if "dataset_manifest.json" in records:
            assert records["experiment_record.json"]["dataset_manifest_ref"]["record_blake3"] == digests["dataset_manifest.json"]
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

    # Tampered-signature negative proof on a v1 signed record (fail-closed).
    tampered = copy.deepcopy(loads_strict_ijson((PROOFS_DIR / "exp1-150m-wan/project_record.json").read_text(encoding="utf-8")))
    tampered["project_slug"] = "tampered-slug"
    with pytest.raises(CryptoContractError):
        verify_public_record_signature(tampered)


def test_published_sboms_and_evaluation_receipts_match_signed_records() -> None:
    exp1_dir = PROOFS_DIR / "exp1-150m-wan"
    exp1_sbom = exp1_dir / "cyclonedx-sbom.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp1_sbom.read_text(encoding="utf-8"))) == []
    exp1_sbom_b3 = blake3.blake3(exp1_sbom.read_bytes()).hexdigest()

    exp1_rel = loads_strict_ijson((exp1_dir / "release_record.json").read_text(encoding="utf-8"))
    exp1_ckpt = loads_strict_ijson((exp1_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    exp1_att = loads_strict_ijson((exp1_dir / "reproduction_attestation.json").read_text(encoding="utf-8"))
    exp1_bench = loads_strict_ijson((exp1_dir / "benchmark_result.json").read_text(encoding="utf-8"))
    exp1_trace_bytes = (exp1_dir / "parity_reference_trace_751_770.json").read_bytes()

    assert exp1_rel["sbom_blake3"] == exp1_ckpt["transitive_license_closure"]["sbom_blake3"] == exp1_sbom_b3
    assert exp1_att["checks"]["continuation_test"]["step1_rel_loss_delta"] == 0
    assert exp1_att["checks"]["continuation_test"]["step1_abs_loss_delta"] == 0
    assert exp1_bench["parity_20step"]["metrics"]["step1_rel_loss_delta"] == 0.0
    assert exp1_bench["tokens_trained"] == exp1_ckpt["tokens_consumed"] == 393_216_000
    exp1_art = {a["relative_path"]: a for a in exp1_rel["artifacts"]}
    assert exp1_art["eval/benchmark_result.json"]["blake3"] == blake3.blake3((exp1_dir / "benchmark_result.json").read_bytes()).hexdigest()
    assert exp1_art["eval/parity_reference_trace_751_770.json"]["blake3"] == blake3.blake3(exp1_trace_bytes).hexdigest()
    assert exp1_art["eval/parity_reference_trace_751_770.json"]["sha256"] == hashlib.sha256(exp1_trace_bytes).hexdigest()

    exp2_dir = PROOFS_DIR / "exp2-qwen3-coding-loop"
    exp2_sbom = exp2_dir / "sbom.cdx.json"
    assert validate_cyclonedx_sbom(loads_strict_ijson(exp2_sbom.read_text(encoding="utf-8"))) == []
    exp2_rel = loads_strict_ijson((exp2_dir / "release_record.json").read_text(encoding="utf-8"))
    exp2_gate_bytes = (exp2_dir / "exp2_ol10_gate_report.json").read_bytes()
    exp2_gate = loads_strict_ijson(exp2_gate_bytes.decode("utf-8"))

    assert exp2_rel["sbom_blake3"] == blake3.blake3(exp2_sbom.read_bytes()).hexdigest()
    assert exp2_rel["release_kind"] == "documentation_bundle"
    assert exp2_gate["ol10_gate"]["promoted"] is False
    assert exp2_gate["ol10_gate"]["failed_limbs"] == ["lora_latency_overhead_le_15pct"]
    assert exp2_gate["suite"]["total_tasks"] == 320
    exp2_art = {a["relative_path"]: a for a in exp2_rel["artifacts"]}
    assert exp2_art["eval/exp2_ol10_gate_report.json"]["blake3"] == blake3.blake3(exp2_gate_bytes).hexdigest()
    assert exp2_art["eval/exp2_ol10_gate_report.json"]["sha256"] == hashlib.sha256(exp2_gate_bytes).hexdigest()


def test_track_c_signed_receipts_and_canonical_sandbox_receipts_verify_offline() -> None:
    tc_dir = PROOFS_DIR / "track-c-credible-exit"
    manifest = loads_strict_ijson((tc_dir / "track-c-manifest.json").read_text(encoding="utf-8"))
    assert manifest["drill_run_nonce"] == TRACK_C_NONCE
    assert manifest["gates_passed"] == manifest["gates_total"] == 7
    assert manifest["signers"]["drill_runner"] == TRACK_C_RUNNER_PK
    assert manifest["signers"]["observer_approval"] == TRACK_C_OBSERVER_PK
    assert manifest["signers"]["c07_sandbox_verifier"] == TRACK_C_VERIFIER_PK

    c01_b3 = manifest["gates"]["C-01"]["bundled_jcs_blake3"]
    host_iso_b3 = manifest["host_isolation_attestations_jcs_blake3"]["clean_exit"]

    # 1. Verify committed Track C gate receipts (C-03, C-04, C-07) + tampered-signature negative proof.
    loaded_gates: dict[str, dict[str, Any]] = {}
    for gid in ("C-03", "C-04", "C-07"):
        entry = manifest["gates"][gid]
        rec = loads_strict_ijson((tc_dir / entry["committed_file"]).read_text(encoding="utf-8"))
        ok, err = _verify_gate_signature(gid, rec, {TRACK_C_RUNNER_PK})
        assert ok and err is None, f"{gid} verification failed: {err}"
        assert blake3.blake3(canonicalize_jcs(rec)).hexdigest() == entry["bundled_jcs_blake3"]
        assert rec["rehearsal_mode"] is False
        assert rec["drill_run_nonce"] == TRACK_C_NONCE
        assert rec["c01_attestation_blake3"] == c01_b3
        assert rec["host_isolation_attestation_blake3"] == host_iso_b3
        loaded_gates[gid] = rec

    tampered_c03 = copy.deepcopy(loaded_gates["C-03"])
    tampered_c03["bt_https_byte_identical"] = False
    ok_bad, _ = _verify_gate_signature("C-03", tampered_c03, {TRACK_C_RUNNER_PK})
    assert ok_bad is False

    # 2. Verify C-06 OperatorForkApproval signature + tampered-signature negative proof.
    obs_app = loads_strict_ijson((tc_dir / "c06_observer_approval.json").read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(obs_app)).hexdigest() == manifest["gates"]["C-06"]["observer_approval_jcs_blake3"]
    assert obs_app["observer_pubkey"] == TRACK_C_OBSERVER_PK
    assert obs_app["observer_state_before"] == "PAUSED" and obs_app["observer_state_after"] == "FORKED"
    assert obs_app["explicit_operator_approval"] is True and obs_app["silent_paykit_transfer"] is False
    assert obs_app["synonym_relays_used"] is False
    unsigned_app = {k: v for k, v in obs_app.items() if k != "signature"}
    ed25519_verify_strict(
        z32_decode(TRACK_C_OBSERVER_PK, 32),
        decode_canonical_ed25519_sig(obs_app["signature"]["sig"]),
        OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(unsigned_app),
    )
    tampered_app = {**unsigned_app, "observer_state_after": "PAUSED"}
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(
            z32_decode(TRACK_C_OBSERVER_PK, 32),
            decode_canonical_ed25519_sig(obs_app["signature"]["sig"]),
            OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(tampered_app),
        )

    # 3. Verify 24/24 closed-world C-07 SandboxReceipt records verbatim + cross-check C-07 summary + tampered proof.
    c07_can = loads_strict_ijson((tc_dir / "c07_task_receipts_canonical.json").read_text(encoding="utf-8"))
    assert blake3.blake3(canonicalize_jcs(c07_can)).hexdigest() == manifest["gates"]["C-07"]["canonical_task_receipts_jcs_blake3"]
    ctx4096, multi_ctx = c07_can["ctx_4096"], c07_can["multi_ctx"]
    assert len(ctx4096) == 20 and len(multi_ctx) == 4

    for rec in [*ctx4096, *multi_ctx]:
        verified = verify_sandbox_receipt(rec, trusted_verifier_pubkeys={TRACK_C_VERIFIER_PK})
        assert verified["verified_by_verifier"] is True and verified["cleanup_ok"] is True

    c07 = loaded_gates["C-07"]
    assert sum(1 for r in ctx4096 if r["passed"]) == c07["smoke_pass_count"] == 10
    assert c07["published_pass_count"] == 9 and abs(c07["smoke_pass_delta"]) == 1
    by_task = {r["task_id"]: r for r in ctx4096}
    for row in c07["per_task_summary_4096"]:
        rec = by_task[row["task_id"]]
        assert rec["passed"] == row["passed"]
        assert rec["candidate_patch_sha256"] == row["candidate_patch_sha256"]
        assert rec["assertions_run"] == row["assertions_run"]
        assert rec["candidate_exit_code"] == row["candidate_exit_code"]

    tampered_sbx = copy.deepcopy(ctx4096[0])
    tampered_sbx["passed"] = not tampered_sbx["passed"]
    with pytest.raises(SandboxSecurityError):
        verify_sandbox_receipt(tampered_sbx, trusted_verifier_pubkeys={TRACK_C_VERIFIER_PK})
