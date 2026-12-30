# SPDX-License-Identifier: Apache-2.0
"""Shared cross-language v1 conformance runner consuming tests/conformance/v1_conformance_pack.json."""
from __future__ import annotations
import base64, hashlib, importlib.metadata as importlib_metadata, json
from pathlib import Path
from typing import Any
import blake3, pytest
from ck_core.constants import THIRD_PARTY_CODE_SPDX
from ck_core.contract_gen import build_schema_registry, make_ecma_validator
from ck_core.crypto import CryptoContractError, RECORD_SIG_DOMAIN, decode_canonical_ed25519_sig, ed25519_verify_strict, record_canonical_blake3, verify_fetched_public_record, verify_public_record_signature, verify_publisher_authorization, verify_publisher_delegation, verify_metadata_torrent_descriptor, verify_mirror_challenge_proof, z32_decode
from ck_core.jcs import JsonContractError, canonicalize_jcs, loads_strict_ijson
from ck_core.paths import PathContractError, day_bucket, parse_canonical_storage_path, step_bucket, validate_relative_path
from ck_core.spdx import SpdxError, canonicalize_pep503, evaluate_spdx, evaluate_spdx_no_denied_leaves, resolve_python_dist_spdx
from ck_core.validators import ArtifactValidationError, MAX_SOURCE_FILE_BYTES, validate_gguf_bytes, validate_jinja_template_bytes, validate_safetensors_bytes, validate_tok16_bytes
REPO_ROOT = Path(__file__).resolve().parent.parent
PACK_PATH = REPO_ROOT / "tests" / "conformance" / "v1_conformance_pack.json"
def _load_pack() -> dict[str, Any]: return json.loads(PACK_PATH.read_text(encoding="utf-8"))
def _build_validators() -> tuple[dict[str, Any], Any, dict[str, str]]:
    schemas = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in sorted((REPO_ROOT / "schemas" / "v1").glob("*.schema.json"))}
    return schemas, build_schema_registry(schemas), {f"common-knowledge.{k}.v1": f"common-knowledge.{k}.v1.schema.json" for k in ("project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork")}
def _validate_record_semantics(rec: dict[str, Any]) -> None:
    sv = rec["schema_version"]
    if sv == "common-knowledge.project.v1":
        lp = rec["license_policy"]; evaluate_spdx(lp["first_party_code_and_weights_spdx"], "first_party")
        for x in lp["third_party_code_spdx"]: evaluate_spdx(x, "third_party_code")
        for x in lp["dataset_and_base_weights_spdx"]: evaluate_spdx(x, "dataset_and_base_weights", public_domain_provenance="cc0_dedication" if x in ("CC0-1.0", "Unlicense") else ("pdm_1_0" if x == "PDM-1.0" else None))
    elif sv == "common-knowledge.dataset.v1":
        evaluate_spdx(rec["aggregate_license_spdx"], "dataset_and_base_weights", public_domain_provenance=rec.get("public_domain_provenance"))
        evaluate_spdx(rec["tokenizer"]["license_spdx"], "dataset_and_base_weights")
        for sh in rec["shards"]: pv = sh["provenance"]; evaluate_spdx(pv["license_spdx"], "dataset_and_base_weights", public_domain_provenance=pv.get("public_domain_provenance"))
    elif sv == "common-knowledge.attestation.v1":
        checks, ct = rec["checks"], rec["checks"]["continuation_test"]
        if rec["verdict"] == "pass":
            for k in ("publisher_authorized", "spdx_transitive_clean", "sbom_verified", "zero_pickle_verified", "bundle_hashes_verified", "state_roles_complete"):
                if checks.get(k) is not True: raise SpdxError(f"checks.{k} must be True")
            for sch in ("btih-v2", "https"):
                if not any(l.get("scheme") == sch and l.get("reachable") is True and isinstance(l.get("bytes_verified"), int) and l["bytes_verified"] >= 1 for l in checks.get("locators_verified", [])): raise SpdxError(f"missing reachable {sch}")
            if not (ct.get("executed") is True and ct.get("passed") is True): raise SpdxError("continuation_test must pass")
    else: evaluate_spdx(rec["license_spdx"], "first_party")
def test_positive_eight_v1_records_jcs_schema_ed25519_and_spdx() -> None:
    pack = _load_pack(); now_us, pos = int(pack["now_unix_us"]), pack["positive_records"]
    assert len(pos) == 8; schemas, reg, by_sv = _build_validators(); by_kind: dict[str, dict[str, Any]] = {}
    for entry in pos:
        rec, path, author = entry["record"], entry["canonical_path"], entry["author_pubkey"]
        by_kind[entry["kind"]] = rec; uri = f"pubky://{author}{path}"
        parse_canonical_storage_path(path); make_ecma_validator(schemas[by_sv[rec["schema_version"]]], reg).validate(rec); _validate_record_semantics(rec)
        jcs_b = canonicalize_jcs({k: v for k, v in rec.items() if k != "signature"}); pre = RECORD_SIG_DOMAIN + path.encode("utf-8") + b"\x00" + jcs_b
        assert blake3.blake3(jcs_b).hexdigest() == entry["expected_payload_blake3"] and hashlib.sha256(pre).hexdigest() == entry["expected_preimage_sha256"]
        assert verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us) == entry["expected_record_blake3"] == record_canonical_blake3(rec)
        ed25519_verify_strict(z32_decode(author, 32), decode_canonical_ed25519_sig(rec["signature"]["sig"]), pre)
    assert set(by_kind) == {"project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork"}
    for k in ("checkpoint", "release"): verify_publisher_authorization(by_kind[k], by_kind["project"], by_kind["experiment"], now_unix_us=now_us)
def test_path_buckets_and_ol9_spdx_matrix() -> None:
    pack = _load_pack()
    for sb in pack["path_bucket_vectors"]["step_buckets"]: assert step_bucket(int(sb["step"])) == sb["expected"]
    for db in pack["path_bucket_vectors"]["day_buckets"]: assert day_bucket(int(db["unix_us"])) == db["expected"]
    for v in pack["spdx_vectors"]["valid"]: evaluate_spdx(v["expr"], v["category"], public_domain_provenance=v.get("provenance"))
    for v in pack["spdx_vectors"]["invalid"]:
        with pytest.raises(SpdxError): evaluate_spdx(v["expr"], v["category"])
def test_adversarial_records_and_binary_artifacts_fail_closed() -> None:
    pack = _load_pack(); now_us = int(pack["now_unix_us"]); schemas, reg, by_sv = _build_validators()
    pos_proj = next(e["record"] for e in pack["positive_records"] if e["kind"] == "project")
    for v in pack["adversarial_record_vectors"]:
        rec, fc, uri = v["record"], v["failure_class"], f"pubky://{v['record']['author_pubkey']}{v['canonical_path']}"
        if fc == "signature_preimage_path_mismatch":
            with pytest.raises(CryptoContractError): verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us)
        elif fc in ("ed25519_non_canonical_s", "ed25519_small_order_point"):
            pre = RECORD_SIG_DOMAIN + v["canonical_path"].encode("utf-8") + b"\x00" + canonicalize_jcs({k: x for k, x in rec.items() if k != "signature"})
            with pytest.raises(CryptoContractError): ed25519_verify_strict(z32_decode(rec["author_pubkey"], 32), decode_canonical_ed25519_sig(rec["signature"]["sig"]), pre)
            with pytest.raises(CryptoContractError): verify_fetched_public_record(rec, fetched_uri=uri, now_unix_us=now_us)
        elif fc in ("ol9_forbidden_spdx", "attestation_semantics"):
            with pytest.raises(SpdxError): _validate_record_semantics(rec)
        elif fc == "schema_invalid":
            with pytest.raises(Exception): make_ecma_validator(schemas[by_sv[rec["schema_version"]]], reg).validate(rec)
        elif fc == "publisher_authorization_mismatch":
            assert rec["author_pubkey"] != pos_proj["author_pubkey"]
            with pytest.raises(CryptoContractError): verify_publisher_authorization(v["parent_context"]["bound_checkpoint"], pos_proj, rec, now_unix_us=now_us)
        elif fc == "banned_artifact_extension":
            with pytest.raises(PathContractError): validate_relative_path(rec["files"][0]["relative_path"], safe_only=True)
        else: pytest.fail(f"unhandled {fc}")
    def _chk(bv: dict[str, Any], raw: bytes) -> None:
        f = bv["format"]
        if f == "safetensors": validate_safetensors_bytes(raw)
        elif f == "gguf": validate_gguf_bytes(raw, require_v3=True, pure_training_profile=False)
        elif f == "tok16": validate_tok16_bytes(raw, vocab_size=int(bv["vocab_size"]))
        elif f == "jinja": validate_jinja_template_bytes(raw)
        else: pytest.fail(f"unknown format {f}")
    for bv in pack["binary_artifact_vectors"]:
        raw = base64.b64decode(bv["payload_b64"])
        if bv["expect_valid"]: _chk(bv, raw)
        else:
            with pytest.raises(ArtifactValidationError): _chk(bv, raw)
    with pytest.raises(ArtifactValidationError): validate_jinja_template_bytes(b"a" * (MAX_SOURCE_FILE_BYTES + 1))


def test_third_party_spdx_16_and_simulated_numpy_2_6_pep639(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ck_diloco import checkpoint as ckpt_mod

    assert len(THIRD_PARTY_CODE_SPDX) == 16 and {"CC0-1.0", "Unlicense", "MIT-0", "BSD-1-Clause"}.issubset(set(THIRD_PARTY_CODE_SPDX))
    common_schema = json.loads((REPO_ROOT / "schemas" / "v1" / "common-knowledge.common.v1.schema.json").read_text(encoding="utf-8"))
    project_schema = json.loads((REPO_ROOT / "schemas" / "v1" / "common-knowledge.project.v1.schema.json").read_text(encoding="utf-8"))
    assert common_schema["$defs"]["ThirdPartyCodeSpdx"]["enum"] == list(THIRD_PARTY_CODE_SPDX)
    assert project_schema["properties"]["license_policy"]["properties"]["third_party_code_spdx"]["maxItems"] == 16

    np_expr = "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"
    assert evaluate_spdx("CC0-1.0", "third_party_code") == "CC0-1.0"
    assert evaluate_spdx("Unlicense", "third_party_code") == "Unlicense"
    assert evaluate_spdx_no_denied_leaves(np_expr, "third_party_code")[1] == frozenset({"BSD-3-Clause", "0BSD", "MIT", "Zlib", "CC0-1.0"})
    assert evaluate_spdx_no_denied_leaves("CC0-1.0 OR MIT-0 OR Apache-2.0", "third_party_code")[1] == frozenset({"CC0-1.0", "MIT-0", "Apache-2.0"})
    assert evaluate_spdx_no_denied_leaves("MIT OR Apache-2.0 OR BSD-1-Clause", "third_party_code")[1] == frozenset({"MIT", "Apache-2.0", "BSD-1-Clause"})
    for bad, cat in (
        ("MPL-2.0", "third_party_code"), ("BSD-3-Clause OR MPL-2.0", "third_party_code"),
        ("MIT OR GPL-3.0-only", "third_party_code"), ("MIT OR CC-BY-4.0", "third_party_code"),
        ("MIT OR DocumentRef-Evil", "third_party_code"), ("MIT OR Apache-2.0+", "third_party_code"),
        ("MIT OR Apache-2.0 WITH LicenseRef-Evil", "third_party_code"),
        ("CC0-1.0 OR AGPL-3.0-only", "third_party_code"),
        ("CC0-1.0 OR Apache-2.0", "first_party"), ("Unlicense OR Apache-2.0", "first_party"),
        ("Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil", "first_party"),
    ):
        with pytest.raises(SpdxError):
            evaluate_spdx_no_denied_leaves(bad, cat)

    def _mk_dist(sub: str, expr: str) -> importlib_metadata.PathDistribution:
        base = tmp_path / sub
        (base / "numpy").mkdir(parents=True, exist_ok=True)
        (base / "numpy" / "__init__.py").write_text('__version__ = "2.6.0"\n', encoding="utf-8")
        di = base / "numpy-2.6.0.dist-info"
        di.mkdir(parents=True, exist_ok=True)
        (di / "METADATA").write_text(f"Metadata-Version: 2.4\nName: numpy\nVersion: 2.6.0\nLicense-Expression: {expr}\n", encoding="utf-8")
        (di / "RECORD").write_text("numpy/__init__.py,,\nnumpy-2.6.0.dist-info/METADATA,,\nnumpy-2.6.0.dist-info/RECORD,,\n", encoding="utf-8")
        return importlib_metadata.PathDistribution(di)

    ok_dist = _mk_dist("ok", np_expr)
    assert resolve_python_dist_spdx(ok_dist, "numpy") == np_expr
    real_dist = importlib_metadata.distribution
    monkeypatch.setattr(ckpt_mod.importlib_metadata, "distribution", lambda n: ok_dist if canonicalize_pep503(n) == "numpy" else real_dist(n))
    fp_spdx, tp_leaves = ckpt_mod.validate_cyclonedx_sbom_bytes(ckpt_mod._default_cyclonedx_sbom())
    assert fp_spdx == "Apache-2.0" and "CC0-1.0" in tp_leaves

    bad_dist = _mk_dist("bad", "BSD-3-Clause OR MPL-2.0")
    with pytest.raises(SpdxError):
        resolve_python_dist_spdx(bad_dist, "numpy")
    monkeypatch.setattr(ckpt_mod.importlib_metadata, "distribution", lambda n: bad_dist if canonicalize_pep503(n) == "numpy" else real_dist(n))
    with pytest.raises(ckpt_mod.CheckpointError):
        ckpt_mod._default_cyclonedx_sbom()

    # Cross-check checkpoint validate_cyclonedx_sbom_bytes against metadata.licenses, dual-key smuggling, and Ring-3 canonicalization.
    base_sbom = {
        "bomFormat": "CycloneDX", "specVersion": "1.6",
        "metadata": {"component": {"type": "application", "name": "ck", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}},
        "components": [{"type": "library", "name": "dep", "version": "1.0.0", "purl": "pkg:pypi/dep@1.0.0", "licenses": [{"expression": "MIT"}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}],
    }
    for bad_sbom in (
        {**base_sbom, "metadata": {**base_sbom["metadata"], "licenses": [{"expression": "GPL-3.0-only"}]}},
        {**base_sbom, "metadata": {**base_sbom["metadata"], "licenses": None}},
        {**base_sbom, "components": [{**base_sbom["components"][0], "licenses": [{"expression": "MIT", "license": {"id": "GPL-3.0-only"}}]}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "licenses": [{"license": {"id": "MIT", "name": "GPL-3.0-only"}}]}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "group": "com.nvidia"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/%6Evidia-cublas@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/%256Evidia-cublas@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/%2563%2575%2564%2561@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:oci/%256e%2576%2569%2564%2569%2561/base@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:oci/foo%2Fnvidia-cublas@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/%25252525256dit@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/foo%2@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "purl": "pkg:pypi/foo%GG@1.0"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": "foo%2"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": " nvidia-cublas "}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": " mkl "}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": " tqdm "}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": " certifi "}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": "nvidia_cublas"}]},
        {**base_sbom, "components": [{**base_sbom["components"][0], "name": "nvidia.cublas"}]},
    ):
        with pytest.raises(ckpt_mod.CheckpointError):
            ckpt_mod.validate_cyclonedx_sbom_bytes(json.dumps(bad_sbom).encode("utf-8"))

    # Verify exact Python <-> Rust Ring-3 banned exact/prefix table parity (zero drift).
    import re as _re
    from ck_core.constants import BANNED_PACKAGE_EXACT, BANNED_PACKAGE_PREFIXES
    from ck_core.spdx import _CDX_RING3_EXACT_SEGMENTS, _CDX_RING3_PREFIXES
    rs_src = (REPO_ROOT / "crates" / "ck-core" / "src" / "validators.rs").read_text(encoding="utf-8")
    rs_exact_m = _re.search(r"const BANNED_RING3_EXACT:\s*&\[&str\]\s*=\s*&\[(.*?)\];", rs_src, _re.S)
    rs_pref_m = _re.search(r"const BANNED_RING3_PREFIXES:\s*&\[&str\]\s*=\s*&\[(.*?)\];", rs_src, _re.S)
    assert rs_exact_m and rs_pref_m
    rs_exact = set(_re.findall(r'"([^"]+)"', rs_exact_m.group(1)))
    rs_prefs = set(_re.findall(r'"([^"]+)"', rs_pref_m.group(1)))
    assert rs_exact == (set(BANNED_PACKAGE_EXACT) | set(_CDX_RING3_EXACT_SEGMENTS))
    assert rs_prefs == (set(BANNED_PACKAGE_PREFIXES) | set(_CDX_RING3_PREFIXES))


def test_rfc7493_safe_integer_boundaries_and_eval_artifact_compatibility() -> None:
    for raw, expected in (('{"n":9007199254740991}', 9_007_199_254_740_991), ('{"n":-9007199254740991}', -9_007_199_254_740_991)):
        assert loads_strict_ijson(raw, reject_unsafe_ints=True)["n"] == expected
    for raw in ('{"n":9007199254740992}', '{"n":9007199254740993}', '{"n":-9007199254740992}', '{"n":1e20}', '{"n":9007199254740992.0}', '{"n":9007199254740993e0}', '{"ext":{"n":999999999999999999999999999999}}'):
        assert isinstance(loads_strict_ijson(raw)["n" if "ext" not in raw else "ext"], (int, float, dict))
        with pytest.raises(JsonContractError, match="safe range"):
            loads_strict_ijson(raw, reject_unsafe_ints=True)

    proof_raw = (REPO_ROOT / "proofs" / "exp2-qwen3-coding-loop" / "exp2_ol10_gate_report.json").read_bytes()
    assert loads_strict_ijson(proof_raw)["pool_b"]["mcnemar"]["p_value_denominator"] == 1 << 54
    with pytest.raises(JsonContractError, match="safe range"):
        loads_strict_ijson(proof_raw, reject_unsafe_ints=True)

    project = _load_pack()["positive_records"][0]["record"]
    for bad_val in (9_007_199_254_740_993, 1e20):
        unsafe = json.loads(json.dumps(project)); unsafe["ext"] = {"n": bad_val}
        with pytest.raises(CryptoContractError, match="safe range"):
            verify_public_record_signature(unsafe)

    with pytest.raises(CryptoContractError, match="safe range"):
        verify_publisher_delegation({"not_before": 1e20}, "", project, "release")
    with pytest.raises(CryptoContractError, match="safe range"):
        verify_metadata_torrent_descriptor({"created_at": 1e20}, set())
    with pytest.raises(CryptoContractError, match="safe range"):
        verify_mirror_challenge_proof({"created_at": 1e20})
    from ck_diloco.records import verify_dataset_revision_record
    with pytest.raises(CryptoContractError, match="safe range"):
        verify_dataset_revision_record({"created_at": 1e20}, parent_dataset={}, new_dataset={})
