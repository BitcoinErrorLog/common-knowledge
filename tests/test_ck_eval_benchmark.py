# SPDX-License-Identifier: Apache-2.0
"""OL17 tests for signed PoolSealEnvelope, identity-bound receipts, Probe A, BEP 52 BTIH, and reachable=False attestation."""

from __future__ import annotations

import copy, hashlib, json
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from ck_core.cli import main as ck_cli_main
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import b64url_encode_nopad, ed25519_pubkey_from_seed, ed25519_sign, record_canonical_blake3, verify_public_record_signature, verify_publisher_authorization, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import compute_bep52_merkle
from ck_eval.benchmark import (
    EvalGateError, SuiteManifestError, compute_bep52_v2_infohash, compute_latency_metrics,
    compute_pool_seal_hash, evaluate_ol10_gate, sign_pool_seal_envelope, validate_benchmark_suite,
    verify_pool_seal_envelope, POOL_SEAL_SIG_DOMAIN,
)
from ck_eval.mcnemar import cluster_bootstrap_ci, exact_mcnemar_fraction, exact_mcnemar_test, pool_c_regression_rejection_prob, trinomial_mcnemar_power
from ck_eval.sandbox import sign_sandbox_receipt

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR, VECTORS_PATH = REPO_ROOT / "schemas" / "v1", REPO_ROOT / "vectors" / "v1" / "golden-vectors.v1.json"
VERIFIER_SEED, SEAL_SEED = "44" * 32, "11" * 32
VERIFIER_PUBKEY = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(VERIFIER_SEED)))
SEAL_PUBKEY = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(SEAL_SEED)))
SUITE_ID, IMG_DIG = "ck-exp2-320-v1", "sha256:" + "d" * 64
ARM_IDS = {
    "base": {"base_model_sha256": "1" * 64, "adapter_sha256": "none", "retrieval_pack_sha256": "none", "decoding_config_sha256": "4" * 64},
    "base_plus_docs": {"base_model_sha256": "1" * 64, "adapter_sha256": "none", "retrieval_pack_sha256": "3" * 64, "decoding_config_sha256": "4" * 64},
    "docs_plus_adapter": {"base_model_sha256": "1" * 64, "adapter_sha256": "2" * 64, "retrieval_pack_sha256": "3" * 64, "decoding_config_sha256": "4" * 64},
    "adapter_only": {"base_model_sha256": "1" * 64, "adapter_sha256": "2" * 64, "retrieval_pack_sha256": "none", "decoding_config_sha256": "4" * 64},
}
_RECEIPT_CACHE: dict[tuple[str, str, int, bool, str], dict[str, Any]] = {}


def _oracle_sha(tid: str) -> str:
    return hashlib.sha256(f"oracle:{tid}".encode()).hexdigest()


def _build_320_suite() -> tuple[dict[str, Any], dict[str, Any]]:
    pool_a = [{"task_id": f"pa-{i:03d}", "repo_family_id": "pubky/agent-skills", "tier": "executed" if i < 30 else "protocol", "license_spdx": "MIT"} for i in range(60)]
    other = ("pubky/pubky-homeserver", "pubky/pubky-social-specs", "pubky/pubky-indexer", "pubky/paykit-rs", "pubky/pubky-marketplace")
    pool_b = (
        [{"task_id": f"pb-as-{i:03d}", "repo_family_id": "pubky/agent-skills", "tier": "executed", "language": "typescript" if i < 20 else "rust", "license_spdx": "MIT", "oracle_manifest_sha256": _oracle_sha(f"pb-as-{i:03d}")} for i in range(40)]
        + [{"task_id": f"pb-ex-{i:03d}", "repo_family_id": other[i % 5], "tier": "executed", "commit_date": "2026-07-01", "license_spdx": "MIT", "oracle_manifest_sha256": _oracle_sha(f"pb-ex-{i:03d}")} for i in range(60)]
        + [{"task_id": f"pb-pr-{i:03d}", "repo_family_id": ("pubky/agent-skills", *other)[i % 6], "tier": "protocol", "commit_date": "2026-08-01", "license_spdx": "Apache-2.0", "oracle_manifest_sha256": _oracle_sha(f"pb-pr-{i:03d}")} for i in range(100)]
    )
    pool_c = (
        [{"task_id": f"pc-rs-{i:03d}", "repo_family_id": "general/rust-stdlib", "language": "rust", "license_spdx": "MIT", "oracle_manifest_sha256": _oracle_sha(f"pc-rs-{i:03d}")} for i in range(30)]
        + [{"task_id": f"pc-ts-{i:03d}", "repo_family_id": "general/ts-stdlib", "language": "typescript", "license_spdx": "Apache-2.0", "oracle_manifest_sha256": _oracle_sha(f"pc-ts-{i:03d}")} for i in range(30)]
    )
    sb, sc = compute_pool_seal_hash(pool_b), compute_pool_seal_hash(pool_c)
    seal_env = sign_pool_seal_envelope(signing_seed_hex=SEAL_SEED, suite_id=SUITE_ID, pool_b_seal_blake3=sb, pool_c_seal_blake3=sc, frozen_at=1_797_775_000_000_000)
    return {"suite_id": SUITE_ID, "pool_a": pool_a, "pool_b": pool_b, "pool_c": pool_c, "pool_b_seal_blake3": sb, "pool_c_seal_blake3": sc}, seal_env


def _sign_rec(tid: str, arm: str, ctx: int, passed: bool, seal_sha: str) -> dict[str, Any]:
    key = (tid, arm, ctx, passed, seal_sha)
    if key not in _RECEIPT_CACHE:
        _RECEIPT_CACHE[key] = sign_sandbox_receipt({
            "example_id": f"{ctx}-{arm}-{tid}", "task_id": tid, "arm": arm, "context_length": ctx, "suite_id": SUITE_ID,
            "suite_seal_sha256": seal_sha, "oracle_manifest_sha256": _oracle_sha(tid), "candidate_patch_sha256": "a" * 64,
            **ARM_IDS[arm], "candidate_image_digest": IMG_DIG, "verifier_image_digest": IMG_DIG,
            "oracle_salt": "00" * 16, "salted_oracle_manifest_blake3": "11" * 32,
            "verifier_exit_code": 0, "candidate_exit_code": 0 if passed else 1,
            "stdout_blake3": "22" * 32, "stderr_blake3": "33" * 32, "assertions_run": 2 if passed else 0,
            "cleanup_ok": True, "passed": passed, "verdict": "pass" if passed else "hard_fail",
            "oracle_tamper": False, "executed_in_candidate": True, "verified_by_verifier": True,
            "evaluator_owned_assertions": True, "admin_port_isolated": True, "errors": [],
        }, VERIFIER_SEED).to_dict()
    return dict(_RECEIPT_CACHE[key])


def _make_arms(suite: dict[str, Any], seal_env: dict[str, Any], *, as_w: int = 4, as_l: int = 0, ex_w: int = 10, ex_l: int = 2, pr_w: int = 12, pr_l: int = 2, c_w: int = 2, c_l: int = 3) -> dict[str, Any]:
    seal_sha = hashlib.sha256(canonicalize_jcs(seal_env)).hexdigest()
    arm0, arm1, arm2, arm3 = {}, {}, {}, {}
    as_ids = [t["task_id"] for t in suite["pool_b"] if t["tier"] == "executed" and t["repo_family_id"] == "pubky/agent-skills"]
    ex_ids = [t["task_id"] for t in suite["pool_b"] if t["tier"] == "executed" and t["repo_family_id"] != "pubky/agent-skills"]
    pr_ids = [t["task_id"] for t in suite["pool_b"] if t["tier"] == "protocol"]
    pb_ids, pc_ids = [t["task_id"] for t in suite["pool_b"]], [t["task_id"] for t in suite["pool_c"]]

    def _fill(tids: list[str], w: int, lo: int, bm: dict[str, int], cm: dict[str, int]) -> None:
        for i, tid in enumerate(tids):
            bm[tid], cm[tid] = (0, 1) if i < w else ((1, 0) if i < w + lo else (1, 1))

    _fill(as_ids, as_w, as_l, arm1, arm2); _fill(ex_ids, ex_w, ex_l, arm1, arm2); _fill(pr_ids, pr_w, pr_l, arm1, arm2)
    for tid in pb_ids: arm0[tid], arm3[tid] = 0, arm2[tid]
    _fill(pc_ids, c_w, c_l, arm0, arm2)
    for tid in pc_ids: arm1[tid], arm3[tid] = arm0[tid], arm2[tid]

    recs = {
        "4096": {
            "base": {tid: _sign_rec(tid, "base", 4096, bool(arm0[tid]), seal_sha) for tid in pb_ids + pc_ids},
            "base_plus_docs": {tid: _sign_rec(tid, "base_plus_docs", 4096, bool(arm1[tid]), seal_sha) for tid in pb_ids},
            "docs_plus_adapter": {tid: _sign_rec(tid, "docs_plus_adapter", 4096, bool(arm2[tid]), seal_sha) for tid in pb_ids + pc_ids},
            "adapter_only": {tid: _sign_rec(tid, "adapter_only", 4096, bool(arm3[tid]), seal_sha) for tid in pb_ids},
        },
        "2048": {"base_plus_docs": {tid: _sign_rec(tid, "base_plus_docs", 2048, bool(arm1[tid]), seal_sha) for tid in pb_ids}, "docs_plus_adapter": {tid: _sign_rec(tid, "docs_plus_adapter", 2048, bool(arm2[tid]), seal_sha) for tid in pb_ids}},
        "8192": {"base_plus_docs": {tid: _sign_rec(tid, "base_plus_docs", 8192, bool(arm1[tid]), seal_sha) for tid in pb_ids}, "docs_plus_adapter": {tid: _sign_rec(tid, "docs_plus_adapter", 8192, bool(arm2[tid]), seal_sha) for tid in pb_ids}},
    }
    return {
        "context_length": 4096, "arm_identities": copy.deepcopy(ARM_IDS),
        "arms": {"base": arm0, "base_plus_docs": arm1, "docs_plus_adapter": arm2, "adapter_only": arm3},
        "execution_receipts": recs,
        "context_ladder": {"2048": {"base_plus_docs": dict(arm1), "docs_plus_adapter": dict(arm2)}, "8192": {"base_plus_docs": dict(arm1), "docs_plus_adapter": dict(arm2)}},
        "latency": {"arm1_tokens_per_sec": 40.0, "arm2_tokens_per_sec": 36.0},
    }


def _make_real_bundle(tmp_path: Path, ledger_preview: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Path, str]:
    golden = loads_strict_ijson(VECTORS_PATH.read_text(encoding="utf-8"))
    proj = golden["public_records"][0]
    coord_seed, coord_pk = golden["test_seeds"]["coordinator"]["seed_hex"], golden["test_seeds"]["coordinator"]["pubkey_z32"]
    bdir = tmp_path / "doc_bundle"
    real_sbom = {"bomFormat": "CycloneDX", "specVersion": "1.6", "serialNumber": "urn:uuid:11111111-2222-4333-8444-555555555555", "version": 1, "metadata": {"component": {"type": "application", "name": "ck-docs", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}}, "components": [{"type": "library", "name": "blake3", "version": "1.0.12", "purl": "pkg:pypi/blake3@1.0.12", "licenses": [{"expression": "CC0-1.0 OR Apache-2.0"}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}]}
    files = (("documentation_bundle", "docs/pubky-corpus.jsonl", "jsonl", b'{"doc_id":"agent-skills-0.20"}\n'), ("retrieval_index", "retrieval/bm25-index.json", "json", b'{"algorithm":"bm25","terms":42}\n'), ("sbom_cyclonedx", "meta/sbom.cdx.json", "json", json.dumps(real_sbom).encode()), ("license_text", "meta/LICENSE", "utf8", b"Apache-2.0\n"), ("attribution_notice", "meta/NOTICE", "utf8", b"Common Knowledge notices\n"))
    specs = [{"role": "eval_bundle", "relative_path": "eval/exp2-paired-ledger.json", "format": "json", "license_spdx": "Apache-2.0"}]
    lb = canonicalize_jcs(ledger_preview); pr_l, _ = compute_bep52_merkle(lb, 262_144)
    art_meta = [{"relative_path": "eval/exp2-paired-ledger.json", "byte_length": len(lb), "pieces_root": pr_l}]
    for role, rel, fmt, raw in files:
        p = bdir / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(raw)
        specs.append({"role": role, "relative_path": rel, "format": fmt, "license_spdx": "Apache-2.0"})
        pr, _ = compute_bep52_merkle(raw, 262_144); art_meta.append({"relative_path": rel, "byte_length": len(raw), "pieces_root": pr})
    btih = compute_bep52_v2_infohash("exp2-docs-v0.1.0", 262_144, art_meta)
    return {
        "release_id": "v0-1-0-exp2-docs-fallback", "semver": "0.1.0", "project_slug": proj["project_slug"],
        "project_uri": f"pubky://{proj['author_pubkey']}{proj['signature']['canonical_storage_path']}",
        "project_record_blake3": record_canonical_blake3(proj), "created_at": 1_797_776_000_000_000,
        "code_commit_sha": "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c", "harness_commit_sha": "9a8b7c6d5e4f3021123456789abcdef012345678",
        "artifact_specs": specs,
        "bundle_locators": [
            {"scheme": "btih-v2", "infohash_v2": btih, "torrent_name": "exp2-docs-v0.1.0", "piece_length": 262_144, "is_multi_file": True},
            {"scheme": "https", "url": "https://mirror-a.common-knowledge.pubky.org/ck/releases/exp2-docs-v0.1.0/", "supports_range": True, "bep19_webseed": True, "mirror_operator": coord_pk},
        ],
    }, proj, bdir, coord_seed


def test_exact_mcnemar_locked_ol10_constants_and_signed_pool_seal() -> None:
    assert exact_mcnemar_fraction(0, 0) == Fraction(1, 1) and exact_mcnemar_test(1200, 0).p_value_exact == Fraction(1, 1 << 1199)
    p8, p0 = trinomial_mcnemar_power(200, 0.16, 0.08, 16), trinomial_mcnemar_power(200, 0.16, 0.0, 16)
    assert (round(p8.pure_power * 100, 2), round(p8.combined_power * 100, 2), round(p0.combined_power * 100, 3)) == (77.68, 53.27, 0.312)
    assert 0.85 < pool_c_regression_rejection_prob(60, 0.20, -0.10, 2) < 0.86
    with pytest.raises(ValueError, match="10000"): cluster_bootstrap_ci([("f1", 1, 0)], n_draws=500)
    suite, seal_env = _build_320_suite()
    assert validate_benchmark_suite(suite, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY})["total_tasks"] == 320
    with pytest.raises(SuiteManifestError): validate_benchmark_suite(suite, expected_pool_seals=seal_env, trusted_seal_pubkeys={VERIFIER_PUBKEY})
    with pytest.raises(SuiteManifestError, match="frozen_at"):
        sign_pool_seal_envelope(signing_seed_hex=SEAL_SEED, suite_id=SUITE_ID, pool_b_seal_blake3="a" * 64, pool_c_seal_blake3="b" * 64, frozen_at=9_007_199_254_740_992)
    unsigned = {k: v for k, v in seal_env.items() if k != "sig"}
    unsigned["frozen_at"] = 9_007_199_254_740_993
    unsigned["sig"] = b64url_encode_nopad(ed25519_sign(bytes.fromhex(SEAL_SEED), POOL_SEAL_SIG_DOMAIN + canonicalize_jcs(unsigned)))
    with pytest.raises(SuiteManifestError, match="safe range"):
        verify_pool_seal_envelope(unsigned, {SEAL_PUBKEY})


def test_ol17_identity_bound_receipts_probe_a_bep52_btih_and_unobserved_attestation(tmp_path: Path) -> None:
    suite, seal_env = _build_320_suite()
    schemas = {f: loads_strict_ijson((SCHEMAS_DIR / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    reg = build_schema_registry(schemas)
    rel_val, att_val = make_ecma_validator(schemas["common-knowledge.release.v1.schema.json"], reg), make_ecma_validator(schemas["common-knowledge.attestation.v1.schema.json"], reg)

    ok_rep = evaluate_ol10_gate(suite, _make_arms(suite, seal_env), expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.4)
    assert ok_rep["ol10_gate"]["promoted"] is True

    # OL17 Item 2b: Wrong oracle_manifest_sha256 or mismatched arm adapter_sha256 MUST fail closed!
    bad_oracle = _make_arms(suite, seal_env)
    bad_oracle["execution_receipts"]["4096"]["docs_plus_adapter"]["pb-as-000"] = sign_sandbox_receipt({**bad_oracle["execution_receipts"]["4096"]["docs_plus_adapter"]["pb-as-000"], "oracle_manifest_sha256": "f" * 64}, VERIFIER_SEED).to_dict()
    with pytest.raises(EvalGateError, match="binding/identity mismatch"):
        evaluate_ol10_gate(suite, bad_oracle, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=4.0)

    bad_arm_id = _make_arms(suite, seal_env)
    bad_arm_id["arm_identities"]["docs_plus_adapter"]["adapter_sha256"] = "9" * 64
    with pytest.raises(EvalGateError, match="binding/identity mismatch"):
        evaluate_ol10_gate(suite, bad_arm_id, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=4.0)

    # Probe A + OL12 fallback + OL17 Item 2d unobserved locators MUST default to reachable=False, bytes_verified=0!
    fail_arms = _make_arms(suite, seal_env, c_w=1, c_l=4)
    pre_rep = {**ok_rep, "review_hours": 8.5, "pool_c": {"arm0_pass_at_1": 59 / 60, "arm2_pass_at_1": 56 / 60, "b": 1, "c": 4, "net_losses": 3}, "ol10_gate": {"promoted": False, "adapter_promotion_blocked": True, "failed_limbs": ["pool_c_general_floor_max_2_net_losses"], "recommended_release_kind": "documentation_bundle"}, "trigger_phase1_retrieval_pivot": True}
    ctx, proj, bdir, coord_seed = _make_real_bundle(tmp_path, pre_rep)

    esc_ctx = copy.deepcopy(ctx); esc_ctx["artifact_specs"][0]["relative_path"] = "../escaped_ledger.json"
    with pytest.raises(EvalGateError, match="unsafe bundle artifact"):
        evaluate_ol10_gate(suite, fail_arms, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=8.5, release_context=esc_ctx, project_record=proj, bundle_dir=bdir, signing_seed_hex=coord_seed)
    assert not (tmp_path / "escaped_ledger.json").exists()

    rep = evaluate_ol10_gate(suite, fail_arms, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=8.5, release_context=ctx, project_record=proj, bundle_dir=bdir, signing_seed_hex=coord_seed, attestation_seed_hex=VERIFIER_SEED)
    fb, att = rep["fallback_release_record"], rep["reproduction_attestation"]
    rel_val.validate(fb); att_val.validate(att); verify_public_record_signature(fb); verify_publisher_authorization(fb, proj, experiment=None); verify_public_record_signature(att)
    assert att["verdict"] == "warn" and att["checks"]["continuation_test"]["executed"] is False
    assert all(l["reachable"] is False and l["bytes_verified"] == 0 for l in att["checks"]["locators_verified"])
    assert "locator_unavailable" in att["failure_reasons"]

    sp, ep = tmp_path / "suite.json", tmp_path / "seal.json"
    sp.write_text(json.dumps(suite)); ep.write_text(json.dumps(seal_env))
    assert ck_cli_main(["eval", "validate-suite", "--suite", str(sp), "--expected-seals", str(ep), "--trusted-seal-pubkey", SEAL_PUBKEY]) == 0


def test_latency_overhead_vs_throughput_drop_math_and_fail_closed(tmp_path: Path) -> None:
    """Verify exact time-per-token latency overhead vs throughput reduction math and fail-closed non-positive cand_tps."""
    import math

    # Experiment 2 measured figures: 125.291 tok/s (Arm 1) vs 98.178 tok/s (Arm 2)
    m = compute_latency_metrics(125.291, 98.178)
    assert m["throughput_drop_ratio"] == pytest.approx(0.21640022, abs=1e-6)
    assert m["throughput_reduction"] == pytest.approx(0.21640022, abs=1e-6)
    assert m["latency_overhead_fraction"] == pytest.approx(0.27616167, abs=1e-6)
    assert m["lora_overhead_fraction"] == pytest.approx(0.27616167, abs=1e-6)
    assert m["arm1_ms_per_token"] == pytest.approx(7.981419, abs=1e-4)
    assert m["arm2_ms_per_token"] == pytest.approx(10.185581, abs=1e-4)

    # Faster candidate clamps both overhead and throughput drop at 0.0
    m_fast = compute_latency_metrics(100.0, 120.0)
    assert m_fast["latency_overhead_fraction"] == 0.0 and m_fast["throughput_drop_ratio"] == 0.0

    # Zero and negative cand_tps fail closed to infinite time-per-token latency overhead
    for bad_cand in (0.0, -5.0):
        m_bad = compute_latency_metrics(125.291, bad_cand)
        assert math.isinf(m_bad["latency_overhead_fraction"]) and m_bad["latency_overhead_fraction"] > 0
        assert math.isinf(m_bad["lora_overhead_fraction"]) and math.isinf(m_bad["arm2_ms_per_token"])
        assert m_bad["throughput_drop_ratio"] == 1.0 and m_bad["throughput_reduction"] == 1.0

    for bad_base in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(EvalGateError, match="tokens_per_sec"):
            compute_latency_metrics(bad_base, 98.178)  # type: ignore[arg-type]

    suite, seal_env = _build_320_suite()
    # Passing boundary: 100 down to 87.5 tok/s is +14.29% time-per-token latency (<= 15% cap) and promotes.
    arms_pass = _make_arms(suite, seal_env)
    arms_pass["latency"] = {"arm1_tokens_per_sec": 100.0, "arm2_tokens_per_sec": 87.5}
    rep_pass = evaluate_ol10_gate(suite, arms_pass, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.0)
    assert rep_pass["ol10_gate"]["promoted"] is True
    assert rep_pass["latency"]["latency_overhead_fraction"] == pytest.approx((100.0 / 87.5) - 1.0, abs=1e-6)

    def _failed_preview(a1_tps: float, a2_tps: float) -> dict[str, Any]:
        lm = compute_latency_metrics(a1_tps, a2_tps)
        ov = lm["latency_overhead_fraction"]
        f_ov = ov if math.isfinite(ov) else None
        f_a2 = lm["arm2_ms_per_token"] if math.isfinite(lm["arm2_ms_per_token"]) else None
        return {
            **rep_pass,
            "latency": {
                "arm1_tokens_per_sec": a1_tps,
                "arm2_tokens_per_sec": a2_tps,
                "arm1_ms_per_token": lm["arm1_ms_per_token"],
                "arm2_ms_per_token": f_a2,
                "lora_overhead_fraction": f_ov,
                "latency_overhead_fraction": f_ov,
                "throughput_drop_ratio": lm["throughput_drop_ratio"],
                "throughput_reduction": lm["throughput_reduction"],
                "unbounded_latency_overhead": not math.isfinite(ov),
            },
            "ol10_gate": {
                "promoted": False,
                "adapter_promotion_blocked": True,
                "failed_limbs": ["lora_latency_overhead_le_15pct"],
                "recommended_release_kind": "documentation_bundle",
            },
            "trigger_phase1_retrieval_pivot": True,
        }

    # Boundary proof: 100 down to 86 tok/s is a 14.0% throughput drop but a +16.28% time-per-token latency increase (> 15% cap).
    arms_boundary = _make_arms(suite, seal_env)
    arms_boundary["latency"] = {"arm1_tokens_per_sec": 100.0, "arm2_tokens_per_sec": 86.0}
    ctx_b, proj_b, bdir_b, seed_b = _make_real_bundle(tmp_path / "fb_boundary", _failed_preview(100.0, 86.0))
    rep_b = evaluate_ol10_gate(suite, arms_boundary, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.0, release_context=ctx_b, project_record=proj_b, bundle_dir=bdir_b, signing_seed_hex=seed_b)
    assert rep_b["ol10_gate"]["promoted"] is False
    assert "lora_latency_overhead_le_15pct" in rep_b["ol10_gate"]["failed_limbs"]
    assert rep_b["ol10_gate"]["recommended_release_kind"] == "documentation_bundle"
    assert rep_b["latency"]["throughput_drop_ratio"] == pytest.approx(0.14, abs=1e-6)
    assert rep_b["latency"]["latency_overhead_fraction"] == pytest.approx((100.0 / 86.0) - 1.0, abs=1e-6)
    assert rep_b["latency"]["lora_overhead_fraction"] == pytest.approx((100.0 / 86.0) - 1.0, abs=1e-6)

    # Experiment 2 measured figures through evaluate_ol10_gate also block promotion and emit documentation_bundle
    arms_exp2 = _make_arms(suite, seal_env)
    arms_exp2["latency"] = {"arm1_tokens_per_sec": 125.291, "arm2_tokens_per_sec": 98.178}
    ctx_e2, proj_e2, bdir_e2, seed_e2 = _make_real_bundle(tmp_path / "fb_exp2", _failed_preview(125.291, 98.178))
    rep_exp2 = evaluate_ol10_gate(suite, arms_exp2, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.0, release_context=ctx_e2, project_record=proj_e2, bundle_dir=bdir_e2, signing_seed_hex=seed_e2)
    assert rep_exp2["ol10_gate"]["promoted"] is False
    assert "lora_latency_overhead_le_15pct" in rep_exp2["ol10_gate"]["failed_limbs"]
    assert rep_exp2["latency"]["throughput_drop_ratio"] == pytest.approx(0.21640022, abs=1e-6)
    assert rep_exp2["latency"]["latency_overhead_fraction"] == pytest.approx(0.27616167, abs=1e-6)

    # Zero arm2_tokens_per_sec fails closed and remains JCS-serializable (no NaN/Infinity in JSON output)
    arms_zero = _make_arms(suite, seal_env)
    arms_zero["latency"] = {"arm1_tokens_per_sec": 125.291, "arm2_tokens_per_sec": 0.0}
    ctx_z, proj_z, bdir_z, seed_z = _make_real_bundle(tmp_path / "fb_zero", _failed_preview(125.291, 0.0))
    rep_zero = evaluate_ol10_gate(suite, arms_zero, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.0, release_context=ctx_z, project_record=proj_z, bundle_dir=bdir_z, signing_seed_hex=seed_z)
    assert rep_zero["ol10_gate"]["promoted"] is False
    assert "lora_latency_overhead_le_15pct" in rep_zero["ol10_gate"]["failed_limbs"]
    assert rep_zero["latency"]["unbounded_latency_overhead"] is True
    assert rep_zero["latency"]["latency_overhead_fraction"] is None
    assert rep_zero["latency"]["throughput_drop_ratio"] == 1.0
    assert canonicalize_jcs(rep_zero)

    # Negative arm2_tokens_per_sec raises EvalGateError
    arms_neg = _make_arms(suite, seal_env)
    arms_neg["latency"] = {"arm1_tokens_per_sec": 125.291, "arm2_tokens_per_sec": -1.0}
    with pytest.raises(EvalGateError, match="invalid latency telemetry"):
        evaluate_ol10_gate(suite, arms_neg, expected_pool_seals=seal_env, trusted_seal_pubkeys={SEAL_PUBKEY}, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, review_hours=12.0)


def test_validate_real_sbom_adversarial_matrix() -> None:
    """Verify _validate_real_sbom enforces shared CycloneDX 1.6 Ring 1/2/3 rules without bypasses."""
    from ck_eval.benchmark import _validate_real_sbom

    base: dict[str, Any] = {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "serialNumber": "urn:uuid:11111111-2222-4333-8444-555555555555",
        "metadata": {"component": {"type": "application", "name": "ck-docs", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}},
        "components": [{"type": "library", "name": "blake3", "version": "1.0.12", "purl": "pkg:pypi/blake3@1.0.12", "licenses": [{"expression": "MIT"}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}],
    }

    # Positive cases + published Exp 2 SBOM
    _validate_real_sbom(json.dumps(base).encode("utf-8"))
    ok_ml = copy.deepcopy(base); ok_ml["metadata"]["licenses"] = [{"expression": "Apache-2.0"}]
    _validate_real_sbom(json.dumps(ok_ml).encode("utf-8"))
    ok_id = copy.deepcopy(base); ok_id["components"][0]["licenses"] = [{"license": {"id": "MIT"}}]
    _validate_real_sbom(json.dumps(ok_id).encode("utf-8"))
    _validate_real_sbom((REPO_ROOT / "proofs/exp2-qwen3-coding-loop/sbom.cdx.json").read_bytes())

    # Negative cases
    bad_docs: list[tuple[str, dict[str, Any]]] = []
    for bad_ml in (
        [{"expression": "GPL-3.0-only"}],
        [{"expression": "CC0-1.0 OR Apache-2.0"}],
        [{"expression": "Apache-2.0 WITH LLVM-exception"}],
        [{"license": {"id": "MIT"}}],
        [{"license": {"name": "Proprietary"}}],
        [], None, {},
    ):
        d = copy.deepcopy(base); d["metadata"]["licenses"] = bad_ml
        bad_docs.append((f"metadata.licenses={bad_ml!r}", d))

    for label, fn in (
        ("missing metadata", lambda d: d.pop("metadata")),
        ("null metadata", lambda d: d.__setitem__("metadata", None)),
        ("missing metadata.component", lambda d: d["metadata"].pop("component")),
        ("null metadata.component", lambda d: d["metadata"].__setitem__("component", None)),
        ("dual expr+lic comp", lambda d: d["components"][0].__setitem__("licenses", [{"expression": "MIT", "license": {"id": "GPL-3.0-only"}}])),
        ("dual expr+lic meta.comp", lambda d: d["metadata"]["component"].__setitem__("licenses", [{"expression": "Apache-2.0", "license": {"id": "GPL-3.0-only"}}])),
        ("dual id+name comp", lambda d: d["components"][0].__setitem__("licenses", [{"license": {"id": "MIT", "name": "GPL-3.0-only"}}])),
        ("nested comp GPL", lambda d: d["components"][0].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "licenses": [{"expression": "GPL-3.0-only"}]}])),
        ("nested comp nvidia", lambda d: d["components"][0].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "name": "nvidia-cublas"}])),
        ("meta.comp nested GPL", lambda d: d["metadata"]["component"].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "licenses": [{"expression": "GPL-3.0-only"}]}])),
        ("nested components null", lambda d: d["components"][0].__setitem__("components", None)),
        ("top comp nvidia", lambda d: d["components"][0].__setitem__("name", "nvidia-cublas")),
        ("top comp group com.nvidia", lambda d: d["components"][0].__setitem__("group", "com.nvidia")),
        ("top comp purl oci/nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/nvidia/base@1.0")),
        ("single-encoded purl nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%6Evidia-cublas@1.0")),
        ("single-encoded purl oci nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/%6e%76%69%64%69%61/base@1.0")),
        ("double-encoded purl nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%256Evidia-cublas@1.0")),
        ("double-encoded purl cuda", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%2563%2575%2564%2561@1.0")),
        ("double-encoded purl oci nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/%256e%2576%2569%2564%2569%2561/base@1.0")),
        ("double-encoded name nvidia", lambda d: d["components"][0].__setitem__("name", "%256Evidia-cublas")),
        ("double-encoded group com.nvidia", lambda d: d["components"][0].__setitem__("group", "%2563%256f%256d%252e%256e%2576%2569%2564%2569%2561")),
        ("encoded delimiter purl", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/foo%2Fnvidia-cublas@1.0")),
        ("over-encoded 6x purl mit", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%25252525256dit@1.0")),
        ("malformed percent purl truncated", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%2@1.0")),
        ("malformed percent purl non-hex", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%GG@1.0")),
        ("malformed percent name", lambda d: d["components"][0].__setitem__("name", "foo%2")),
        ("encoded NUL in purl", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%00bar@1.0")),
        ("whitespace-padded nvidia-cublas", lambda d: d["components"][0].__setitem__("name", " nvidia-cublas ")),
        ("whitespace-padded mkl", lambda d: d["components"][0].__setitem__("name", " mkl ")),
        ("whitespace-padded tqdm", lambda d: d["components"][0].__setitem__("name", " tqdm ")),
        ("whitespace-padded certifi", lambda d: d["components"][0].__setitem__("name", " certifi ")),
        ("pep503 underscore nvidia_cublas", lambda d: d["components"][0].__setitem__("name", "nvidia_cublas")),
        ("pep503 dot nvidia.cublas", lambda d: d["components"][0].__setitem__("name", "nvidia.cublas")),
        ("qualifier banned nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/helper@1.0?vendor=nvidia-cublas")),
        ("subpath banned nvidia_cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/helper@1.0#vendor/nvidia_cublas/lib")),
    ):
        d = copy.deepcopy(base)
        fn(d)
        bad_docs.append((label, d))

    for label, doc in bad_docs:
        with pytest.raises(EvalGateError, match="."):
            _validate_real_sbom(json.dumps(doc).encode("utf-8"))
            pytest.fail(f"_validate_real_sbom must reject {label}")
