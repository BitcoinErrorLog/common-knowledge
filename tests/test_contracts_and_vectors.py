# SPDX-License-Identifier: Apache-2.0
"""Full Common Knowledge v1 contract, 13-schema, 20-golden-vector, 49-pin, and negative conformance suite."""

from __future__ import annotations

import copy, hashlib
from pathlib import Path
from typing import Any

import blake3, pytest
from jsonschema import ValidationError

from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, generate_or_check, make_ecma_validator
from ck_core.crypto import (
    CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig, derive_paykit_app_id,
    ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, record_canonical_blake3,
    verify_fetched_public_record, verify_metadata_torrent_descriptor, verify_mirror_challenge_proof,
    verify_public_record_signature, verify_publisher_authorization, verify_publisher_delegation, z32_encode,
)
from ck_core.jcs import JsonContractError, canonicalize_jcs, loads_strict_ijson
from ck_core.paths import (
    PathContractError, build_attestation_path, build_checkpoint_path, build_common_knowledge_uri,
    build_contribution_path, build_dataset_path, build_experiment_path, build_fork_path,
    build_project_path, build_release_path, compute_bep52_merkle, compute_bundle_merkle_blake3,
    compute_dataset_id, compute_dataset_urn, day_bucket, parse_common_knowledge_uri, step_bucket,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = REPO_ROOT / "schemas" / "v1"
VECTORS_PATH = REPO_ROOT / "vectors" / "v1" / "golden-vectors.v1.json"
SPEC_PATH = REPO_ROOT / "docs" / "spec" / "common-knowledge-v1.md"


@pytest.fixture(scope="module")
def schemas_and_registry() -> tuple[dict[str, dict[str, Any]], Any]:
    schemas = {f: loads_strict_ijson((SCHEMAS_DIR / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    return schemas, build_schema_registry(schemas)


@pytest.fixture(scope="module")
def golden_bundle() -> dict[str, Any]:
    return loads_strict_ijson(VECTORS_PATH.read_text(encoding="utf-8"))


def _validate_schema(obj: dict[str, Any], schema_version: str, schemas: dict[str, dict[str, Any]], registry: Any) -> None:
    make_ecma_validator(schemas[f"{schema_version}.schema.json"], registry).validate(obj)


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
        "alg": "Ed25519", "signer": pk_z32, "canonicalization": "JCS-RFC8785",
        "canonical_storage_path": path, "payload_blake3": blake3.blake3(jcs_bytes).hexdigest(), "sig": sig,
    }
    return out


def test_contract_gen_parity_and_ecma_newline_rejection(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
    golden_bundle: dict[str, Any],
) -> None:
    n_schemas, n_examples = generate_or_check(SPEC_PATH, SCHEMAS_DIR, VECTORS_PATH.parent, check_only=True)
    assert (n_schemas, n_examples) == (13, 20)

    schemas, registry = schemas_and_registry
    for rec in golden_bundle["public_records"]:
        _validate_schema(rec, rec["schema_version"], schemas, registry)
    mtd = golden_bundle["metadata_torrent_descriptor"]
    _validate_schema(mtd, mtd["schema_version"], schemas, registry)
    for priv in golden_bundle["private_records"]:
        _validate_schema(priv, priv["schema_version"], schemas, registry)

    # P1 #5: Trailing '\n' must be rejected on fixed-width and variable-length ECMA-262 string $defs.
    cid = schemas["common-knowledge.common.v1.schema.json"]["$id"]
    coord_pk = golden_bundle["test_seeds"]["coordinator"]["pubkey_z32"]
    for def_name, sample in (
        ("CommitSha40", "1" * 40),
        ("Hex64", "a" * 64),
        ("RelativePath", "model/weights.safetensors"),
        ("RelativeSafePath", "model/weights.safetensors"),
        ("CanonicalStoragePath", "/pub/common-knowledge/v1/projects/demo-run.json"),
        ("SlugId", "demo-run"),
        ("DatasetUrn", f"urn:common-knowledge:dataset:{coord_pk}/demo/B0TPH2V3XMW4TXR3NW030MQHT8"),
    ):
        v = make_ecma_validator({"$ref": f"{cid}#/$defs/{def_name}"}, registry)
        v.validate(sample)
        with pytest.raises(ValidationError):
            v.validate(sample + "\n")

    # Mutating commit_sha in a full ProjectRecord with trailing '\n' must fail schema validation.
    bad_proj = copy.deepcopy(golden_bundle["public_records"][0])
    bad_proj["code_repository"]["commit_sha"] += "\n"
    with pytest.raises(ValidationError):
        _validate_schema(bad_proj, "common-knowledge.project.v1", schemas, registry)


def test_all_16_public_sigs_2_delegations_1_mtd_1_mirror_and_49_pins(golden_bundle: dict[str, Any]) -> None:
    for role, info in golden_bundle["test_seeds"].items():
        pk = ed25519_pubkey_from_seed(bytes.fromhex(info["seed_hex"]))
        assert z32_encode(pk) == info["pubkey_z32"], f"seed mismatch for {role}"
        if "pubkey_hex" in info:
            assert pk.hex() == info["pubkey_hex"]
        if "app_id_z32" in info:
            assert derive_paykit_app_id(pk) == info["app_id_z32"]

    by_uri, by_path, digests, merkles = {}, {}, {}, {}
    for rec in golden_bundle["public_records"]:
        path = rec["signature"]["canonical_storage_path"]
        uri = build_common_knowledge_uri(rec["author_pubkey"], path)
        assert parse_common_knowledge_uri(uri).schema_version == rec["schema_version"]
        digest = verify_fetched_public_record(rec, fetched_uri=uri)
        by_uri[uri], by_path[path], digests[uri] = rec, rec, digest

        for list_key, hash_key in (("files", "bundle_merkle_blake3"), ("artifacts", "bundle_merkle_blake3"), ("shards", "shards_merkle_blake3")):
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

    # Context-bound publisher authorization + parent-checkpoint lineage across all golden checkpoints & releases.
    delegation_count = 0
    for rec in golden_bundle["public_records"]:
        sv = rec["schema_version"]
        if sv in {"common-knowledge.checkpoint.v1", "common-knowledge.release.v1"}:
            proj = by_uri[rec["project_uri"]]
            exp = by_uri[rec["experiment_uri"]] if rec.get("experiment_uri") else None
            parent = by_uri[rec["parent_checkpoint_uri"]] if rec.get("parent_checkpoint_uri") else None
            is_fork_anchor = parent is not None and parent["project_uri"] != rec["project_uri"]
            p_proj = by_uri[parent["project_uri"]] if is_fork_anchor else None
            p_exp = by_uri[parent["experiment_uri"]] if is_fork_anchor else None
            p_rel = by_uri[rec["parent_release_uri"]] if rec.get("parent_release_uri") else None
            verify_publisher_authorization(
                rec, proj, exp, parent_checkpoint=parent, allow_cross_project_fork_anchor=is_fork_anchor,
                parent_project=p_proj, parent_experiment=p_exp, parent_release=p_rel,
            )
            if rec.get("publisher_delegation") is not None:
                delegation_count += 1
    assert delegation_count == 2

    mtd = golden_bundle["metadata_torrent_descriptor"]
    verify_metadata_torrent_descriptor(mtd, {by_uri[mtd["project_uri"]]["author_pubkey"]})
    assert len(mtd["records"]) == 7
    for member in mtd["records"]:
        jcs = canonicalize_jcs(by_path[member["canonical_storage_path"]])
        sha = hashlib.sha256(jcs).hexdigest()
        assert (member["byte_length"], member["blake3"], member["sha256"], member["pieces_root"]) == (len(jcs), blake3.blake3(jcs).hexdigest(), sha, sha)

    dataset_digest = next(record_canonical_blake3(r) for r in golden_bundle["public_records"] if r["schema_version"] == "common-knowledge.dataset.v1")
    pin_pairs = (
        ("project_uri", "project_record_blake3"), ("experiment_uri", "experiment_record_blake3"),
        ("parent_project_uri", "parent_project_blake3"), ("parent_experiment_uri", "parent_experiment_blake3"),
        ("parent_checkpoint_uri", "parent_checkpoint_blake3"), ("parent_checkpoint_uri", "parent_bundle_merkle_blake3"),
        ("source_checkpoint_uri", "source_checkpoint_blake3"), ("source_checkpoint_uri", "source_bundle_merkle_blake3"),
        ("parent_release_uri", "parent_release_blake3"), ("new_project_uri", "new_project_blake3"),
        ("new_experiment_uri", "new_experiment_blake3"), ("new_checkpoint_uri", "new_checkpoint_blake3"),
        ("new_checkpoint_uri", "new_checkpoint_bundle_merkle_blake3"), ("target_uri", "target_record_blake3"),
        ("target_uri", "target_bundle_merkle_blake3"), ("uri", "record_blake3"),
        ("contribution_uri", "contribution_record_blake3"), ("attestation_uri", "attestation_record_blake3"),
    )
    pin_count = 0

    def walk(node: Any) -> None:
        nonlocal pin_count
        if isinstance(node, dict):
            for uk, hk in pin_pairs:
                u, h = node.get(uk), node.get(hk)
                if isinstance(u, str) and isinstance(h, str):
                    assert h == (merkles[u] if "bundle_merkle" in hk else digests[u])
                    pin_count += 1
            if "parent_release_uri" in node and "parent_artifact_sha256" in node:
                assert node["parent_artifact_sha256"] in {a["sha256"] for a in by_uri[node["parent_release_uri"]]["artifacts"]}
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


def test_bep52_adversarial_buckets_and_p1_auth_context_regressions(golden_bundle: dict[str, Any]) -> None:
    for vec in golden_bundle["bep52_vectors"]:
        fill = bytes.fromhex(vec["fill_byte_hex"]) if vec["fill_byte_hex"] else b""
        assert compute_bep52_merkle(fill * vec["file_size_bytes"], vec["piece_length"]) == (vec["pieces_root"], vec["piece_layers"])

    adv = golden_bundle["adversarial_vectors"]
    jcs = canonicalize_jcs({"\uE000": "bmp_private_use", "\U00010000": "non_bmp_surrogate"})
    assert (jcs.hex(), blake3.blake3(jcs).hexdigest()) == (adv["non_bmp_utf16_jcs"]["expected_rfc8785_jcs_hex"], adv["non_bmp_utf16_jcs"]["expected_blake3"])
    with pytest.raises(JsonContractError):
        loads_strict_ijson(adv["duplicate_json_key_rejection"]["raw_json"])
    decode_canonical_ed25519_sig(adv["non_canonical_base64url_pad_bits"]["valid_sig"])
    with pytest.raises(CryptoContractError):
        decode_canonical_ed25519_sig(adv["non_canonical_base64url_pad_bits"]["mutated_non_canonical_sig"])
    id_pk = bytes.fromhex(adv["small_order_ed25519_identity_point"]["pubkey_hex"])
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(id_pk, id_pk + bytes(32), b"anything")

    # S >= L malleability
    seed = bytes.fromhex("11" * 32)
    malleable = bytearray(ed25519_sign(seed, b"m"))
    malleable[32:64] = b"\xff" * 32
    with pytest.raises(CryptoContractError):
        ed25519_verify_strict(ed25519_pubkey_from_seed(seed), bytes(malleable), b"m")

    # Closed-world 6-key SignatureEnvelope regression (extra injected key rejected fail-closed)
    proj = copy.deepcopy(golden_bundle["public_records"][0])
    proj["signature"]["evil_extra"] = "malleate"
    with pytest.raises(CryptoContractError, match="exact 6 canonical keys"):
        verify_public_record_signature(proj)

    # Buckets & canonical path builders
    assert (step_bucket(0), step_bucket(1_249), step_bucket(999_999_999_999)) == ("s000000000000", "s000000001000", "s999999999500")
    assert day_bucket(1_797_773_400_000_000) == "d20261220"
    assert build_project_path("demo").endswith("/projects/demo.json")
    assert build_experiment_path("demo", "003663WYSAB00").endswith("/003663WYSAB00.json")
    assert build_dataset_path("demo", "B0TPH2V3XMW4TXR3NW030MQHT8").endswith(".json")
    assert "/s000000000500/" in build_checkpoint_path("demo", "003663WYSAB00", 500, "0036643NBRX00")
    assert "/s000000000500/" in build_contribution_path("demo", "003663WYSAB00", 750, "0036644S46000")
    assert "/d20261220/" in build_attestation_path("demo", 1_797_773_400_000_000, "0036645WWK300")
    assert build_release_path("demo", "v1-0-0").endswith("/v1-0-0.json")
    assert build_fork_path("demo", "003664FYR8Y00").endswith("/003664FYR8Y00.json")
    with pytest.raises(PathContractError):
        step_bucket(-1)

    # P1 #1 & P1 #2 regressions: context binding, fail-closed experiment=None, parent-checkpoint lineage, timestamps, fetched_uri, MTD order
    recs = golden_bundle["public_records"]
    project, experiment, genesis, step500, release_base, fork_proj, fork_exp, fork_ckpt = (
        recs[0], recs[2], recs[3], recs[5], recs[9], recs[12], recs[13], recs[14]
    )
    coord_seed = golden_bundle["test_seeds"]["coordinator"]["seed_hex"]

    # Unbound project={}, wrong project (fork_proj), and trained release with experiment=None MUST fail closed!
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(genesis, {}, experiment)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(genesis, fork_proj, experiment)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(release_base, project, None)
    # Missing parent_checkpoint for seq=1 MUST fail closed; cross-project fork anchor MUST fail unless explicitly opted in.
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(step500, project, experiment, parent_checkpoint=None)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(fork_ckpt, fork_proj, fork_exp, parent_checkpoint=step500, allow_cross_project_fork_anchor=False)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(fork_ckpt, fork_proj, fork_exp, parent_checkpoint=step500, allow_cross_project_fork_anchor=True)
    verify_publisher_authorization(
        fork_ckpt, fork_proj, fork_exp, parent_checkpoint=step500, allow_cross_project_fork_anchor=True,
        parent_project=project, parent_experiment=experiment,
    )

    # C1: Direct trained release by project.author_pubkey (distinct from experiment.coordinator_pubkey) MUST PASS!
    vol_seed = golden_bundle["test_seeds"]["volunteer_contributor"]["seed_hex"]
    vol_pk = golden_bundle["test_seeds"]["volunteer_contributor"]["pubkey_z32"]
    exp_alt = copy.deepcopy(experiment)
    exp_alt["coordinator_pubkey"] = vol_pk
    exp_alt = _resign_public_record(exp_alt, coord_seed)
    exp_alt_uri = f"pubky://{exp_alt['author_pubkey']}{exp_alt['signature']['canonical_storage_path']}"
    exp_alt_b3 = record_canonical_blake3(exp_alt)
    direct_rel = copy.deepcopy(release_base)
    direct_rel.pop("publisher_delegation", None)
    direct_rel.update({"experiment_uri": exp_alt_uri, "experiment_record_blake3": exp_alt_b3})
    direct_rel = _resign_public_record(direct_rel, coord_seed)
    verify_publisher_authorization(direct_rel, project, exp_alt)

    # C1: Unauthorized self-signed parent (same-chain & cross-project), null parent_bundle_merkle_blake3, string seq, unhashable roles, parent_release check.
    rogue_parent = copy.deepcopy(genesis)
    rogue_parent.pop("publisher_delegation", None)
    rogue_parent = _resign_public_record(rogue_parent, vol_seed)
    rogue_uri = f"pubky://{rogue_parent['author_pubkey']}{rogue_parent['signature']['canonical_storage_path']}"
    rogue_b3 = record_canonical_blake3(rogue_parent)
    child_of_rogue = copy.deepcopy(step500)
    child_of_rogue.pop("publisher_delegation", None)
    child_of_rogue.update({"parent_checkpoint_uri": rogue_uri, "parent_checkpoint_blake3": rogue_b3})
    child_of_rogue = _resign_public_record(child_of_rogue, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(child_of_rogue, project, experiment, parent_checkpoint=rogue_parent)
    fork_of_rogue = copy.deepcopy(fork_ckpt)
    fork_of_rogue.update({"parent_checkpoint_uri": rogue_uri, "parent_checkpoint_blake3": rogue_b3})
    fork_of_rogue = _resign_public_record(fork_of_rogue, golden_bundle["test_seeds"]["fork_coordinator"]["seed_hex"])
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(
            fork_of_rogue, fork_proj, fork_exp, parent_checkpoint=rogue_parent, allow_cross_project_fork_anchor=True,
            parent_project=project, parent_experiment=experiment,
        )
    null_merkle = copy.deepcopy(step500)
    null_merkle.pop("publisher_delegation", None)
    null_merkle["parent_bundle_merkle_blake3"] = None
    null_merkle = _resign_public_record(null_merkle, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(null_merkle, project, experiment, parent_checkpoint=genesis)
    str_parent = copy.deepcopy(genesis)
    str_parent["checkpoint_seq"] = "0"
    str_parent = _resign_public_record(str_parent, coord_seed)
    child_str = copy.deepcopy(step500)
    child_str.pop("publisher_delegation", None)
    child_str["parent_checkpoint_blake3"] = record_canonical_blake3(str_parent)
    child_str = _resign_public_record(child_str, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(child_str, project, experiment, parent_checkpoint=str_parent)
    bad_roles = copy.deepcopy(step500["publisher_delegation"])
    bad_roles["allowed_roles"] = [[]]
    with pytest.raises(CryptoContractError):
        verify_publisher_delegation(bad_roles, experiment["coordinator_pubkey"], step500, "checkpoint")
    rel_quant = recs[11]
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(rel_quant, project, experiment, parent_release=None)
    rogue_rel = copy.deepcopy(release_base)
    rogue_rel.pop("publisher_delegation", None)
    rogue_rel = _resign_public_record(rogue_rel, vol_seed)
    child_rogue_rel = copy.deepcopy(rel_quant)
    child_rogue_rel.update({"parent_release_uri": f"pubky://{rogue_rel['author_pubkey']}{rogue_rel['signature']['canonical_storage_path']}", "parent_release_blake3": record_canonical_blake3(rogue_rel)})
    child_rogue_rel = _resign_public_record(child_rogue_rel, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(child_rogue_rel, project, experiment, parent_release=rogue_rel)
    bad_q = copy.deepcopy(rel_quant)
    bad_q["parent_artifact_sha256"] = "0" * 64
    bad_q = _resign_public_record(bad_q, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(bad_q, project, experiment, parent_release=release_base)
    bad_art_rel = copy.deepcopy(release_base)
    bad_art_rel["artifacts"][0]["sha256"] = []
    bad_art_rel = _resign_public_record(bad_art_rel, coord_seed)
    child_bad_art = copy.deepcopy(rel_quant)
    child_bad_art["parent_release_blake3"] = record_canonical_blake3(bad_art_rel)
    child_bad_art = _resign_public_record(child_bad_art, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(child_bad_art, project, experiment, parent_release=bad_art_rel)

    # C5: JCS exception containment (non-string key, surrogate key, deep nesting) + strict lowercase hex in compute_dataset_id.
    deep: list[Any] = []
    cur = deep
    for _ in range(1500):
        nxt: list[Any] = []
        cur.append(nxt)
        cur = nxt
    for bad_jcs in ({1: "x"}, {"\ud800": 1}, deep):
        with pytest.raises(JsonContractError):
            canonicalize_jcs(bad_jcs)
    with pytest.raises(PathContractError):
        compute_dataset_id(project["author_pubkey"], "demo", "A" * 64)

    # Monotonicity violation: re-signed step500 with checkpoint_seq=2 over parent seq=0 fails.
    bad_seq = copy.deepcopy(step500)
    bad_seq.pop("publisher_delegation", None)
    bad_seq["checkpoint_seq"] = 2
    bad_seq = _resign_public_record(bad_seq, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(bad_seq, project, experiment, parent_checkpoint=genesis)

    # Fetched URI mismatch, updated_at < created_at, and +2h clock-skew check
    with pytest.raises(CryptoContractError):
        verify_fetched_public_record(project, fetched_uri="pubky://" + golden_bundle["test_seeds"]["volunteer_contributor"]["pubkey_z32"] + project["signature"]["canonical_storage_path"])
    bad_ts = copy.deepcopy(project)
    bad_ts["updated_at"] = bad_ts["created_at"] - 1
    bad_ts = _resign_public_record(bad_ts, coord_seed)
    with pytest.raises(CryptoContractError):
        verify_public_record_signature(bad_ts)
    with pytest.raises(CryptoContractError):
        verify_public_record_signature(project, now_unix_us=project["created_at"] - 7_200_000_001)

    # Delegation alg='none' / extra key rejected; unsorted MetadataTorrentDescriptor rejected.
    bad_del = copy.deepcopy(step500["publisher_delegation"])
    bad_del["coordinator_signature"]["alg"] = "none"
    with pytest.raises(CryptoContractError):
        verify_publisher_delegation(bad_del, experiment["coordinator_pubkey"], step500, "checkpoint")
    extra_del = copy.deepcopy(step500["publisher_delegation"])
    extra_del["extra_field"] = 1
    with pytest.raises(CryptoContractError):
        verify_publisher_delegation(extra_del, experiment["coordinator_pubkey"], step500, "checkpoint")
    unsorted_mtd = copy.deepcopy(golden_bundle["metadata_torrent_descriptor"])
    unsorted_mtd["records"] = list(reversed(unsorted_mtd["records"]))
    with pytest.raises(CryptoContractError):
        verify_metadata_torrent_descriptor(unsorted_mtd, {project["author_pubkey"]})


def test_all_24_negative_conformance_cases(
    schemas_and_registry: tuple[dict[str, dict[str, Any]], Any],
    golden_bundle: dict[str, Any],
) -> None:
    """Execute all 24 negative conformance cases from common-knowledge-v1.md."""
    schemas, registry = schemas_and_registry
    recs = golden_bundle["public_records"]
    by_uri = {f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}": r for r in recs}
    project, dataset, experiment, genesis, step500_ckpt, mirror_receipt, attestation, release_base, release_quant = (
        recs[0], recs[1], recs[2], recs[3], recs[5], recs[7], recs[8], recs[9], recs[11]
    )
    mtd = golden_bundle["metadata_torrent_descriptor"]
    vol_seed = golden_bundle["test_seeds"]["volunteer_contributor"]["seed_hex"]

    # 1-2: Stolen release delegation replay & exp mismatch
    stolen = _resign_public_record(release_base, vol_seed)
    verify_public_record_signature(stolen)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(stolen, project, experiment)
    exp_mis = copy.deepcopy(release_base)
    exp_mis["experiment_record_blake3"] = "0" * 64
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(exp_mis, project, experiment)

    # 3-7: Banned extensions, launch_gate < 20 steps, same_arch & hetero parity overflow
    for base, sv, mut in (
        (release_base, "common-knowledge.release.v1", lambda o: o["artifacts"][0].__setitem__("relative_path", "weights/model.bin")),
        (step500_ckpt, "common-knowledge.checkpoint.v1", lambda o: o["files"][0].__setitem__("relative_path", "model/optimizer.pkl")),
        (attestation, "common-knowledge.attestation.v1", lambda o: o["checks"]["continuation_test"].__setitem__("resumed_steps", 19)),
        (attestation, "common-knowledge.attestation.v1", lambda o: o["checks"]["continuation_test"].update({"hardware_parity_profile": "same_arch_deterministic", "step1_rel_loss_delta": 1.0e-4})),
        (attestation, "common-knowledge.attestation.v1", lambda o: o["checks"]["continuation_test"].update({"hardware_parity_profile": "heterogeneous_accel", "max_abs_loss_delta": 0.05})),
    ):
        cand = copy.deepcopy(base)
        mut(cand)
        with pytest.raises(ValidationError):
            _validate_schema(cand, sv, schemas, registry)

    # 8-9: Self-challenged & oversized mirror challenge window
    self_ch = copy.deepcopy(mirror_receipt)
    self_ch["bep52_challenge_proof"]["challenger_pubkey"] = self_ch["mirror_operator"]
    with pytest.raises(CryptoContractError):
        verify_mirror_challenge_proof(self_ch)
    big_win = copy.deepcopy(mirror_receipt)
    big_win["bep52_challenge_proof"]["expires_at"] = big_win["bep52_challenge_proof"]["issued_at"] + 3_600_000_001
    with pytest.raises(CryptoContractError):
        verify_mirror_challenge_proof(big_win)

    # 10-17 & 19-21: Schema rejections (mainnet, CC-BY-NC, MPL, BUSL, locators, Paykit AppId, OL11 lineage & provenance)
    for base, sv, mut in (
        (project, "common-knowledge.project.v1", lambda o: o["sponsorship"].__setitem__("network_mode", "mainnet")),
        (dataset, "common-knowledge.dataset.v1", lambda o: o.__setitem__("aggregate_license_spdx", "CC-BY-NC-4.0")),
        (project, "common-knowledge.project.v1", lambda o: o["license_policy"]["third_party_code_spdx"].append("MPL-2.0")),
        (project, "common-knowledge.project.v1", lambda o: o["license_policy"]["third_party_code_spdx"].append("BUSL-1.1")),
        (release_base, "common-knowledge.release.v1", lambda o: o.__setitem__("bundle_locators", [l for l in o["bundle_locators"] if l["scheme"] != "btih-v2"])),
        (release_base, "common-knowledge.release.v1", lambda o: next(l for l in o["bundle_locators"] if l["scheme"] == "btih-v2").__setitem__("single_file_pieces_root", "a" * 64)),
        (release_base, "common-knowledge.release.v1", lambda o: next(l for l in o["bundle_locators"] if l["scheme"] == "btih-v2").__setitem__("piece_length", 200_000)),
        (project, "common-knowledge.project.v1", lambda o: o["sponsorship"].__setitem__("required_app_id", "ck.sponsor.v1")),
        (release_quant, "common-knowledge.release.v1", lambda o: (o.pop("parent_release_blake3"), o.pop("parent_artifact_sha256"))),
        (release_quant, "common-knowledge.release.v1", lambda o: o.pop("parent_artifact_sha256")),
        (dataset, "common-knowledge.dataset.v1", lambda o: o["selection_provenance"].pop("selection_report_sha256")),
    ):
        cand = copy.deepcopy(base)
        mut(cand)
        with pytest.raises(ValidationError):
            _validate_schema(cand, sv, schemas, registry)

    # 18: Duplicate JSON key
    with pytest.raises(JsonContractError):
        loads_strict_ijson('{"schema_version":"a","schema_version":"b"}')

    # 22-24: Tampered/unauthorized MTD & unauthorized checkpoint publisher
    bad_mtd = copy.deepcopy(mtd)
    bad_mtd["created_at"] += 1
    with pytest.raises(CryptoContractError):
        verify_metadata_torrent_descriptor(bad_mtd, {by_uri[mtd["project_uri"]]["author_pubkey"]})
    unauth_mtd = copy.deepcopy(mtd)
    unauth_mtd["publisher_pubkey"] = golden_bundle["test_seeds"]["volunteer_contributor"]["pubkey_z32"]
    with pytest.raises(CryptoContractError):
        verify_metadata_torrent_descriptor(unauth_mtd, {by_uri[mtd["project_uri"]]["author_pubkey"]})
    unauth_ckpt = copy.deepcopy(step500_ckpt)
    unauth_ckpt.pop("publisher_delegation", None)
    unauth_ckpt = _resign_public_record(unauth_ckpt, vol_seed)
    with pytest.raises(CryptoContractError):
        verify_publisher_authorization(unauth_ckpt, project, experiment, parent_checkpoint=genesis)
