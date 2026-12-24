# SPDX-License-Identifier: Apache-2.0
"""Shared cross-language v1 conformance runner consuming tests/conformance/v1_conformance_pack.json."""

from __future__ import annotations

import base64, hashlib, json
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.contract_gen import build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    CryptoContractError, RECORD_SIG_DOMAIN, decode_canonical_ed25519_sig, ed25519_verify_strict,
    record_canonical_blake3, verify_fetched_public_record, verify_publisher_authorization, z32_decode,
)
from ck_core.jcs import canonicalize_jcs
from ck_core.paths import PathContractError, day_bucket, parse_canonical_storage_path, step_bucket, validate_relative_path
from ck_core.spdx import SpdxError, evaluate_spdx
from ck_core.validators import ArtifactValidationError, validate_gguf_bytes, validate_safetensors_bytes, validate_tok16_bytes

REPO_ROOT = Path(__file__).resolve().parent.parent
PACK_PATH = REPO_ROOT / "tests" / "conformance" / "v1_conformance_pack.json"


def _load_pack() -> dict[str, Any]:
    return json.loads(PACK_PATH.read_text(encoding="utf-8"))


def _validate_record_spdx(rec: dict[str, Any]) -> None:
    sv = rec["schema_version"]
    if sv == "common-knowledge.project.v1":
        lp = rec["license_policy"]
        evaluate_spdx(lp["first_party_code_and_weights_spdx"], "first_party")
        for item in lp["third_party_code_spdx"]:
            evaluate_spdx(item, "third_party_code")
        for item in lp["dataset_and_base_weights_spdx"]:
            prov = "cc0_dedication" if item in ("CC0-1.0", "Unlicense") else ("pdm_1_0" if item == "PDM-1.0" else None)
            evaluate_spdx(item, "dataset_and_base_weights", public_domain_provenance=prov)
    elif sv == "common-knowledge.dataset.v1":
        evaluate_spdx(rec["aggregate_license_spdx"], "dataset_and_base_weights", public_domain_provenance=rec.get("public_domain_provenance"))
    elif sv != "common-knowledge.attestation.v1":
        evaluate_spdx(rec["license_spdx"], "first_party")


def test_positive_eight_v1_records_jcs_schema_ed25519_and_spdx() -> None:
    pack = _load_pack()
    now_us, pos = int(pack["now_unix_us"]), pack["positive_records"]
    assert len(pos) == 8

    schemas = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted((REPO_ROOT / "schemas" / "v1").glob("*.schema.json"))}
    registry = build_schema_registry(schemas)
    schema_by_sv = {f"common-knowledge.{k}.v1": f"common-knowledge.{k}.v1.schema.json"
                    for k in ("project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork")}

    by_kind: dict[str, dict[str, Any]] = {}
    for entry in pos:
        rec, path, author = entry["record"], entry["canonical_path"], entry["author_pubkey"]
        by_kind[entry["kind"]] = rec
        uri = f"pubky://{author}{path}"
        parse_canonical_storage_path(path)
        make_ecma_validator(schemas[schema_by_sv[rec["schema_version"]]], registry).validate(rec)
        _validate_record_spdx(rec)

        jcs_bytes = canonicalize_jcs({k: v for k, v in rec.items() if k != "signature"})
        assert blake3.blake3(jcs_bytes).hexdigest() == entry["expected_payload_blake3"]
        preimage = RECORD_SIG_DOMAIN + path.encode("utf-8") + b"\x00" + jcs_bytes
        assert hashlib.sha256(preimage).hexdigest() == entry["expected_preimage_sha256"]
        assert verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us) == entry["expected_record_blake3"]
        assert record_canonical_blake3(rec) == entry["expected_record_blake3"]
        ed25519_verify_strict(z32_decode(author, 32), decode_canonical_ed25519_sig(rec["signature"]["sig"]), preimage)

    assert set(by_kind) == {"project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork"}
    verify_publisher_authorization(by_kind["checkpoint"], by_kind["project"], by_kind["experiment"], now_unix_us=now_us)
    verify_publisher_authorization(by_kind["release"], by_kind["project"], by_kind["experiment"], now_unix_us=now_us)


def test_path_buckets_and_ol9_spdx_matrix() -> None:
    pack = _load_pack()
    for sb in pack["path_bucket_vectors"]["step_buckets"]:
        assert step_bucket(int(sb["step"])) == sb["expected"]
    for db in pack["path_bucket_vectors"]["day_buckets"]:
        assert day_bucket(int(db["unix_us"])) == db["expected"]
    for v in pack["spdx_vectors"]["valid"]:
        evaluate_spdx(v["expr"], v["category"], public_domain_provenance=v.get("provenance"))
    for v in pack["spdx_vectors"]["invalid"]:
        with pytest.raises(SpdxError):
            evaluate_spdx(v["expr"], v["category"])


def test_adversarial_records_and_binary_artifacts_fail_closed() -> None:
    pack = _load_pack()
    now_us = int(pack["now_unix_us"])
    pos_project = next(e["record"] for e in pack["positive_records"] if e["kind"] == "project")

    for v in pack["adversarial_record_vectors"]:
        rec, fc = v["record"], v["failure_class"]
        uri = f"pubky://{rec['author_pubkey']}{v['canonical_path']}"
        if fc == "signature_preimage_path_mismatch":
            with pytest.raises(CryptoContractError):
                verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us)
        elif fc in ("ed25519_non_canonical_s", "ed25519_small_order_point"):
            pk_bytes, sig_bytes = z32_decode(rec["author_pubkey"], 32), decode_canonical_ed25519_sig(rec["signature"]["sig"])
            preimage = RECORD_SIG_DOMAIN + v["canonical_path"].encode("utf-8") + b"\x00" + canonicalize_jcs({k: val for k, val in rec.items() if k != "signature"})
            with pytest.raises(CryptoContractError):
                ed25519_verify_strict(pk_bytes, sig_bytes, preimage)
            with pytest.raises(CryptoContractError):
                verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us)
        elif fc == "ol9_forbidden_spdx":
            with pytest.raises(SpdxError):
                _validate_record_spdx(rec)
        elif fc == "publisher_authorization_mismatch":
            assert rec["author_pubkey"] != pos_project["author_pubkey"]
            with pytest.raises(CryptoContractError):
                verify_publisher_authorization(v["parent_context"]["bound_checkpoint"], pos_project, rec, now_unix_us=now_us)
        elif fc == "banned_artifact_extension":
            with pytest.raises(PathContractError):
                validate_relative_path(rec["files"][0]["relative_path"], safe_only=True)
        else:
            pytest.fail(f"unhandled failure_class {fc}")

    def _check_bin(fmt: str, raw: bytes, bv: dict[str, Any]) -> None:
        if fmt == "safetensors": validate_safetensors_bytes(raw)
        elif fmt == "gguf": validate_gguf_bytes(raw, require_v3=True, pure_training_profile=False)
        elif fmt == "tok16": validate_tok16_bytes(raw, vocab_size=int(bv["vocab_size"]))
        else: pytest.fail(f"unknown format {fmt}")

    for bv in pack["binary_artifact_vectors"]:
        raw = base64.b64decode(bv["payload_b64"])
        if bv["expect_valid"]:
            _check_bin(bv["format"], raw, bv)
        else:
            with pytest.raises(ArtifactValidationError):
                _check_bin(bv["format"], raw, bv)
