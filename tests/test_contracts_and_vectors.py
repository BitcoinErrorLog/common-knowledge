# SPDX-License-Identifier: Apache-2.0
"""Full Common Knowledge v1 contract, 13-schema, 20-golden-vector, 49-pin, and 24-negative conformance suite."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import blake3
import pytest
from jsonschema import Draft202012Validator, ValidationError

from ck_core.contract_gen import (
    EXPECTED_SCHEMA_FILENAMES,
    build_schema_registry,
    generate_or_check,
)
from ck_core.crypto import (
    CryptoContractError,
    b64url_encode_nopad,
    decode_canonical_ed25519_sig,
    derive_paykit_app_id,
    ed25519_pubkey_from_seed,
    ed25519_sign,
    ed25519_verify_strict,
    record_canonical_blake3,
    verify_metadata_torrent_descriptor,
    verify_mirror_challenge_proof,
    verify_public_record_signature,
    verify_publisher_authorization,
    z32_encode,
)
from ck_core.jcs import JsonContractError, canonicalize_jcs, loads_strict_ijson
from ck_core.paths import (
    PathContractError,
    build_attestation_path,
    build_checkpoint_path,
    build_common_knowledge_uri,
    build_contribution_path,
    build_dataset_path,
    build_experiment_path,
    build_fork_path,
    build_project_path,
    build_release_path,
    compute_bep52_merkle,
    compute_bundle_merkle_blake3,
    compute_dataset_id,
    compute_dataset_urn,
    day_bucket,
    parse_common_knowledge_uri,
    step_bucket,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas" / "v1"
VECTORS_PATH = REPO_ROOT / "vectors" / "v1" / "golden-vectors.v1.json"
SPEC_PATH = REPO_ROOT / "docs" / "spec" / "common-knowledge-v1.md"


@pytest.fixture(scope="module")
def schemas_and_registry() -> tuple[dict[str, dict[str, Any]], Any]:
    schemas: dict[str, dict[str, Any]] = {}
    for fname in EXPECTED_SCHEMA_FILENAMES:
        schemas[fname] = loads_strict_ijson((SCHEMAS_DIR / fname).read_text(encoding="utf-8"))
    return schemas, build_schema_registry(schemas)


@pytest.fixture(scope="module")
def golden_bundle() -> dict[str, Any]:
    return loads_strict_ijson(VECTORS_PATH.read_text(encoding="utf-8"))


def _validate_schema(
    obj: dict[str, Any],
    schema_version: str,
    schemas: dict[str, dict[str, Any]],
    registry: Any,
) -> None:
    schema = schemas[f"{schema_version}.schema.json"]
    Draft202012Validator(schema, registry=registry).validate(obj)


def _resign_public_record(rec: dict[str, Any], seed_hex: str) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    pk_z32 = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(seed_hex)))
    out["author_pubkey"] = pk_z32
    path = out["signature"]["canonical_storage_path"]
    body = {k: v for k, v in out.items() if k != "signature"}
    jcs_bytes = canonicalize_jcs(body)
    preimage = b"common-knowledge-record-v1\x00" + path.encode("utf-8") + b"\x00" + jcs_bytes
    sig = b64url_encode_nopad(ed25519_sign(bytes.fromhex(seed_hex), preimage))
    out["signature"] = {
        "alg": "Ed25519",
        "signer": pk_z32,
        "canonicalization": "JCS-RFC8785",
        "canonical_storage_path": path,
        "payload_blake3": blake3.blake3(jcs_bytes).hexdigest(),
        "sig": sig,
    }
    return out


def test_contract_gen_parity_with_v1_spec() -> None:
    n_schemas, n_examples = generate_or_check(
        spec_path=SPEC_PATH,
        schemas_dir=SCHEMAS_DIR,
        vectors_dir=VECTORS_PATH.parent,
        check_only=True,
    )
    assert n_schemas == 13
    assert n_examples == 20


def test_all_20_golden_examples_validate_against_13_schemas(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
    golden_bundle: dict[str, Any],
) -> None:
    schemas, registry = schemas_and_registry
    assert len(schemas) == 13
    for rec in golden_bundle["public_records"]:
        _validate_schema(rec, rec["schema_version"], schemas, registry)
    mtd = golden_bundle["metadata_torrent_descriptor"]
    _validate_schema(mtd, mtd["schema_version"], schemas, registry)
    for priv in golden_bundle["private_records"]:
        _validate_schema(priv, priv["schema_version"], schemas, registry)


def test_all_16_public_sigs_2_delegations_1_mtd_1_mirror_and_49_pins(
    golden_bundle: dict[str, Any],
) -> None:
    # 7 TEST-ONLY seeds & Paykit AppId derivations
    for role, info in golden_bundle["test_seeds"].items():
        pk = ed25519_pubkey_from_seed(bytes.fromhex(info["seed_hex"]))
        assert z32_encode(pk) == info["pubkey_z32"], f"seed mismatch for {role}"
        if "pubkey_hex" in info:
            assert pk.hex() == info["pubkey_hex"]
        if "app_id_z32" in info:
            assert derive_paykit_app_id(pk) == info["app_id_z32"]

    by_uri: dict[str, dict[str, Any]] = {}
    by_path: dict[str, dict[str, Any]] = {}
    digests: dict[str, str] = {}
    merkles: dict[str, str] = {}

    for rec in golden_bundle["public_records"]:
        path = rec["signature"]["canonical_storage_path"]
        uri = build_common_knowledge_uri(rec["author_pubkey"], path)
        parsed = parse_common_knowledge_uri(uri)
        assert parsed.schema_version == rec["schema_version"]
        digest = verify_public_record_signature(rec, fetched_uri=uri)
        by_uri[uri] = rec
        by_path[path] = rec
        digests[uri] = digest

        for list_key, hash_key in (
            ("files", "bundle_merkle_blake3"),
            ("artifacts", "bundle_merkle_blake3"),
            ("shards", "shards_merkle_blake3"),
        ):
            if list_key in rec:
                computed = compute_bundle_merkle_blake3(rec[list_key])
                assert computed == rec[hash_key]
                merkles[uri] = computed
                if list_key == "shards":
                    did = compute_dataset_id(rec["author_pubkey"], rec["project_slug"], computed)
                    assert did == rec["dataset_id"]
                    assert compute_dataset_urn(rec["author_pubkey"], rec["project_slug"], did) == rec["dataset_urn"]

        if rec.get("kind") == "mirror_receipt":
            verify_mirror_challenge_proof(rec)

    # Publisher authorizations (including both 2 PublisherDelegation signatures)
    delegation_count = 0
    for rec in golden_bundle["public_records"]:
        if rec["schema_version"] in {"common-knowledge.checkpoint.v1", "common-knowledge.release.v1"}:
            proj = by_uri[rec["project_uri"]]
            exp = by_uri[rec["experiment_uri"]] if rec.get("experiment_uri") else None
            verify_publisher_authorization(rec, proj, exp)
            if rec.get("publisher_delegation") is not None:
                delegation_count += 1
    assert delegation_count == 2

    # MetadataTorrentDescriptor signature + 7 member digests
    mtd = golden_bundle["metadata_torrent_descriptor"]
    proj = by_uri[mtd["project_uri"]]
    verify_metadata_torrent_descriptor(mtd, {proj["author_pubkey"]})
    assert len(mtd["records"]) == 7
    for member in mtd["records"]:
        target = by_path[member["canonical_storage_path"]]
        jcs = canonicalize_jcs(target)
        assert member["byte_length"] == len(jcs)
        assert member["blake3"] == blake3.blake3(jcs).hexdigest()
        sha = hashlib.sha256(jcs).hexdigest()
        assert member["sha256"] == sha
        assert member["pieces_root"] == sha

    # 49 cross-record URI/BLAKE3 pins
    dataset_digest = next(
        record_canonical_blake3(r)
        for r in golden_bundle["public_records"]
        if r["schema_version"] == "common-knowledge.dataset.v1"
    )
    pin_pairs = (
        ("project_uri", "project_record_blake3"),
        ("experiment_uri", "experiment_record_blake3"),
        ("parent_project_uri", "parent_project_blake3"),
        ("parent_experiment_uri", "parent_experiment_blake3"),
        ("parent_checkpoint_uri", "parent_checkpoint_blake3"),
        ("parent_checkpoint_uri", "parent_bundle_merkle_blake3"),
        ("source_checkpoint_uri", "source_checkpoint_blake3"),
        ("source_checkpoint_uri", "source_bundle_merkle_blake3"),
        ("parent_release_uri", "parent_release_blake3"),
        ("new_project_uri", "new_project_blake3"),
        ("new_experiment_uri", "new_experiment_blake3"),
        ("new_checkpoint_uri", "new_checkpoint_blake3"),
        ("new_checkpoint_uri", "new_checkpoint_bundle_merkle_blake3"),
        ("target_uri", "target_record_blake3"),
        ("target_uri", "target_bundle_merkle_blake3"),
        ("uri", "record_blake3"),
        ("contribution_uri", "contribution_record_blake3"),
        ("attestation_uri", "attestation_record_blake3"),
    )
    pin_count = 0

    def walk(node: Any) -> None:
        nonlocal pin_count
        if isinstance(node, dict):
            for uk, hk in pin_pairs:
                u, h = node.get(uk), node.get(hk)
                if isinstance(u, str) and isinstance(h, str):
                    expected = merkles[u] if "bundle_merkle" in hk else digests[u]
                    assert h == expected
                    pin_count += 1
            if "parent_release_uri" in node and "parent_artifact_sha256" in node:
                parent_shas = {a["sha256"] for a in by_uri[node["parent_release_uri"]]["artifacts"]}
                assert node["parent_artifact_sha256"] in parent_shas
                pin_count += 1
            if "bep52_challenge_proof" in node:
                assert node["bep52_challenge_proof"]["target_record_blake3"] == digests[node["target_uri"]]
                pin_count += 1
            if "data_stream_cursor" in node:
                assert node["data_stream_cursor"]["dataset_manifest_blake3"] == dataset_digest
                pin_count += 1
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for rec in golden_bundle["public_records"]:
        walk(rec)
    assert pin_count == 49


def test_bep52_vectors_adversarial_vectors_and_buckets(golden_bundle: dict[str, Any]) -> None:
    for vec in golden_bundle["bep52_vectors"]:
        fill = bytes.fromhex(vec["fill_byte_hex"]) if vec["fill_byte_hex"] else b""
        root, layers = compute_bep52_merkle(fill * vec["file_size_bytes"], vec["piece_length"])
        assert root == vec["pieces_root"]
        assert layers == vec["piece_layers"]

    adv = golden_bundle["adversarial_vectors"]
    jcs = canonicalize_jcs({"\uE000": "bmp_private_use", "\U00010000": "non_bmp_surrogate"})
    assert jcs.hex() == adv["non_bmp_utf16_jcs"]["expected_rfc8785_jcs_hex"]
    assert blake3.blake3(jcs).hexdigest() == adv["non_bmp_utf16_jcs"]["expected_blake3"]

    with pytest.raises(JsonContractError):
        loads_strict_ijson(adv["duplicate_json_key_rejection"]["raw_json"])

    decode_canonical_ed25519_sig(adv["non_canonical_base64url_pad_bits"]["valid_sig"])
    with pytest.raises(CryptoContractError):
        decode_canonical_ed25519_sig(adv["non_canonical_base64url_pad_bits"]["mutated_non_canonical_sig"])

    id_pk = bytes.fromhex(adv["small_order_ed25519_identity_point"]["pubkey_hex"])
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(id_pk, id_pk + bytes(32), b"anything")

    # S >= L malleability rejection
    seed = bytes.fromhex("11" * 32)
    pk = ed25519_pubkey_from_seed(seed)
    valid_sig = bytearray(ed25519_sign(seed, b"malleability"))
    valid_sig[32:64] = b"\xff" * 32
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(pk, bytes(valid_sig), b"malleability")

    # Canonical path builders & buckets
    assert step_bucket(0) == "s000000000000"
    assert step_bucket(1_249) == "s000000001000"
    assert step_bucket(999_999_999_999) == "s999999999500"
    assert day_bucket(1_797_773_400_000_000) == "d20261220"
    assert build_project_path("demo") == "/pub/common-knowledge/v1/projects/demo.json"
    assert build_experiment_path("demo", "003663WYSAB00").endswith("/demo/003663WYSAB00.json")
    assert build_dataset_path("demo", "B0TPH2V3XMW4TXR3NW030MQHT8").endswith(".json")
    assert "/s000000000500/" in build_checkpoint_path("demo", "003663WYSAB00", 500, "0036643NBRX00")
    assert "/s000000000500/" in build_contribution_path("demo", "003663WYSAB00", 750, "0036644S46000")
    assert "/d20261220/" in build_attestation_path("demo", 1_797_773_400_000_000, "0036645WWK300")
    assert build_release_path("demo", "v1-0-0").endswith("/demo/v1-0-0.json")
    assert build_fork_path("demo", "003664FYR8Y00").endswith("/demo/003664FYR8Y00.json")
    with pytest.raises(PathContractError):
        step_bucket(-1)


def test_all_24_negative_conformance_cases(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
    golden_bundle: dict[str, Any],
) -> None:
    """Execute all 24 negative conformance tests from common-knowledge-v1.md / v1-contract-verification.json."""
    schemas, registry = schemas_and_registry
    recs = golden_bundle["public_records"]
    by_uri = {
        f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}": r for r in recs
    }
    project = recs[0]
    dataset = recs[1]
    experiment = recs[2]
    step500_ckpt = recs[5]
    mirror_receipt = recs[7]
    attestation = recs[8]
    release_base = recs[9]
    release_quant = recs[11]
    mtd = golden_bundle["metadata_torrent_descriptor"]
    vol_seed = golden_bundle["test_seeds"]["volunteer_contributor"]["seed_hex"]

    # 1. p0_reject_stolen_release_delegation_replay
    stolen = _resign_public_record(release_base, vol_seed)
    verify_public_record_signature(stolen)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(stolen, project, experiment)

    # 2. p0_reject_release_delegation_exp_mismatch
    exp_mismatch = copy.deepcopy(release_base)
    exp_mismatch["experiment_record_blake3"] = "0" * 64
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(exp_mismatch, project, experiment)

    # 3. schema_reject_bin_extension_in_relative_safe_path
    bad_bin = copy.deepcopy(release_base)
    bad_bin["artifacts"][0]["relative_path"] = "weights/model.bin"
    with pytest.raises(ValidationError):
        _validate_schema(bad_bin, "common-knowledge.release.v1", schemas, registry)

    # 4. schema_reject_pkl_extension_in_relative_safe_path
    bad_pkl = copy.deepcopy(step500_ckpt)
    bad_pkl["files"][0]["relative_path"] = "model/optimizer.pkl"
    with pytest.raises(ValidationError):
        _validate_schema(bad_pkl, "common-knowledge.checkpoint.v1", schemas, registry)

    # 5. schema_reject_launch_gate_under_20_steps
    short_lg = copy.deepcopy(attestation)
    short_lg["checks"]["continuation_test"]["resumed_steps"] = 19
    with pytest.raises(ValidationError):
        _validate_schema(short_lg, "common-knowledge.attestation.v1", schemas, registry)

    # 6. schema_reject_same_arch_rel_overflow
    bad_same = copy.deepcopy(attestation)
    bad_same["checks"]["continuation_test"]["hardware_parity_profile"] = "same_arch_deterministic"
    bad_same["checks"]["continuation_test"]["step1_rel_loss_delta"] = 1.0e-4
    with pytest.raises(ValidationError):
        _validate_schema(bad_same, "common-knowledge.attestation.v1", schemas, registry)

    # 7. schema_reject_hetero_max_abs_overflow
    bad_het = copy.deepcopy(attestation)
    bad_het["checks"]["continuation_test"]["hardware_parity_profile"] = "heterogeneous_accel"
    bad_het["checks"]["continuation_test"]["max_abs_loss_delta"] = 0.05
    with pytest.raises(ValidationError):
        _validate_schema(bad_het, "common-knowledge.attestation.v1", schemas, registry)

    # 8. reject_self_challenged_mirror_receipt
    self_ch = copy.deepcopy(mirror_receipt)
    self_ch["bep52_challenge_proof"]["challenger_pubkey"] = self_ch["mirror_operator"]
    with pytest.raises(CryptoContractError):
        verify_mirror_challenge_proof(self_ch)

    # 9. reject_oversized_mirror_challenge_window
    big_win = copy.deepcopy(mirror_receipt)
    big_win["bep52_challenge_proof"]["expires_at"] = (
        big_win["bep52_challenge_proof"]["issued_at"] + 3_600_000_001
    )
    with pytest.raises(CryptoContractError):
        verify_mirror_challenge_proof(big_win)

    # 10. schema_reject_phase0_mainnet_sponsorship
    bad_mainnet = copy.deepcopy(project)
    bad_mainnet["sponsorship"]["network_mode"] = "mainnet"
    with pytest.raises(ValidationError):
        _validate_schema(bad_mainnet, "common-knowledge.project.v1", schemas, registry)

    # 11. reject_cc_by_nc_4_0
    bad_nc = copy.deepcopy(dataset)
    bad_nc["aggregate_license_spdx"] = "CC-BY-NC-4.0"
    with pytest.raises(ValidationError):
        _validate_schema(bad_nc, "common-knowledge.dataset.v1", schemas, registry)

    # 12. reject_mpl_2_0
    bad_mpl = copy.deepcopy(project)
    bad_mpl["license_policy"]["third_party_code_spdx"].append("MPL-2.0")
    with pytest.raises(ValidationError):
        _validate_schema(bad_mpl, "common-knowledge.project.v1", schemas, registry)

    # 13. reject_busl_1_1
    bad_busl = copy.deepcopy(project)
    bad_busl["license_policy"]["third_party_code_spdx"].append("BUSL-1.1")
    with pytest.raises(ValidationError):
        _validate_schema(bad_busl, "common-knowledge.project.v1", schemas, registry)

    # 14. reject_missing_btih_v2
    no_bt = copy.deepcopy(release_base)
    no_bt["bundle_locators"] = [loc for loc in no_bt["bundle_locators"] if loc["scheme"] != "btih-v2"]
    with pytest.raises(ValidationError):
        _validate_schema(no_bt, "common-knowledge.release.v1", schemas, registry)

    # 15. reject_multifile_single_pieces_root
    bad_mf = copy.deepcopy(release_base)
    bt_loc = next(loc for loc in bad_mf["bundle_locators"] if loc["scheme"] == "btih-v2")
    bt_loc["single_file_pieces_root"] = "a" * 64
    with pytest.raises(ValidationError):
        _validate_schema(bad_mf, "common-knowledge.release.v1", schemas, registry)

    # 16. reject_non_pow2_piece_length
    bad_pl = copy.deepcopy(release_base)
    next(loc for loc in bad_pl["bundle_locators"] if loc["scheme"] == "btih-v2")["piece_length"] = 200_000
    with pytest.raises(ValidationError):
        _validate_schema(bad_pl, "common-knowledge.release.v1", schemas, registry)

    # 17. reject_invalid_paykit_app_id
    bad_app = copy.deepcopy(project)
    bad_app["sponsorship"]["required_app_id"] = "ck.sponsor.v1"
    with pytest.raises(ValidationError):
        _validate_schema(bad_app, "common-knowledge.project.v1", schemas, registry)

    # 18. reject_duplicate_json_key
    with pytest.raises(JsonContractError):
        loads_strict_ijson('{"schema_version":"a","schema_version":"b"}')

    # 19. ol11_reject_partial_parent_release_uri_only
    partial_1 = copy.deepcopy(release_quant)
    del partial_1["parent_release_blake3"]
    del partial_1["parent_artifact_sha256"]
    with pytest.raises(ValidationError):
        _validate_schema(partial_1, "common-knowledge.release.v1", schemas, registry)

    # 20. ol11_reject_partial_parent_release_missing_artifact_sha256
    partial_2 = copy.deepcopy(release_quant)
    del partial_2["parent_artifact_sha256"]
    with pytest.raises(ValidationError):
        _validate_schema(partial_2, "common-knowledge.release.v1", schemas, registry)

    # 21. ol11_reject_incomplete_selection_provenance
    bad_sel = copy.deepcopy(dataset)
    del bad_sel["selection_provenance"]["selection_report_sha256"]
    with pytest.raises(ValidationError):
        _validate_schema(bad_sel, "common-knowledge.dataset.v1", schemas, registry)

    # 22. r3_reject_tampered_metadata_torrent_signature
    bad_mtd_sig = copy.deepcopy(mtd)
    bad_mtd_sig["created_at"] += 1
    with pytest.raises(CryptoContractError):
        verify_metadata_torrent_descriptor(bad_mtd_sig, {by_uri[mtd["project_uri"]]["author_pubkey"]})

    # 23. r3_reject_unauthorized_metadata_torrent_publisher
    unauth_mtd = copy.deepcopy(mtd)
    unauth_mtd["publisher_pubkey"] = golden_bundle["test_seeds"]["volunteer_contributor"]["pubkey_z32"]
    with pytest.raises(CryptoContractError):
        verify_metadata_torrent_descriptor(unauth_mtd, {by_uri[mtd["project_uri"]]["author_pubkey"]})

    # 24. reject_unauthorized_checkpoint_publisher
    unauth_ckpt = copy.deepcopy(step500_ckpt)
    unauth_ckpt.pop("publisher_delegation", None)
    unauth_ckpt = _resign_public_record(unauth_ckpt, vol_seed)
    verify_public_record_signature(unauth_ckpt)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(unauth_ckpt, project, experiment)
