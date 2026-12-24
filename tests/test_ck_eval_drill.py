# SPDX-License-Identifier: Apache-2.0
"""Boundary tests for OL17 Track C drill: full DNS snapshot completeness, fork_lineage resolution, and strict CLI bools."""

from __future__ import annotations

import copy, json
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.cli import main as ck_cli_main
from ck_core.constants import RECORD_SIG_DOMAIN
from ck_core.crypto import b64url_encode_nopad, ed25519_pubkey_from_seed, ed25519_sign, record_canonical_blake3, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_eval.drill import (
    ALL_BLOCKED_DOMAINS, REQUIRED_BLOCKED_PORTS, REQUIRED_COLD_CACHE_DIRS, REQUIRED_GATES,
    DrillConfig, bind_drill_receipts, build_signed_fork_record,
    build_signed_host_isolation_attestation, build_signed_operator_fork_approval,
    generate_step0_script, parse_nft_json_counters,
    verify_drill_receipts, verify_host_isolation_attestation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VECTORS_PATH = REPO_ROOT / "vectors" / "v1" / "golden-vectors.v1.json"
RUNNER_SEED = "66" * 32
RUNNER_PK = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(RUNNER_SEED)))


def _sample_config() -> DrillConfig:
    return DrillConfig(
        orig_coordinator_ipv4="198.51.100.10", orig_homeserver_ipv4s=("198.51.100.20",),
        allowed_mirror_ipv4s=("203.0.113.50",), orig_coordinator_ipv6="2001:db8:1::10",
        orig_homeserver_ipv6s=("2001:db8:1::20",), allowed_mirror_ipv6s=("2001:db8:2::50",),
        orig_coordinator_domain="coord.orig-lab.invalid", allowed_mirror_domains=("mirror-a.community-exit.org",),
        disable_ipv6=False,
    )


def _nft_snapshot(chain: str, comment: str, packets: int, v4_elems: list[str], v6_elems: list[str], *, include_match: bool = True, verdict: str = "drop") -> dict[str, Any]:
    is_v6 = comment.endswith("_v6")
    expr: list[dict[str, Any]] = []
    if include_match:
        expr.append({"match": {"op": "==", "left": {"payload": {"protocol": "ip6" if is_v6 else "ip", "field": "daddr"}}, "right": "@blocked_v6" if is_v6 else "@blocked_v4"}})
    expr.extend([{"counter": {"packets": packets, "bytes": packets * 60}}, {verdict: None}])
    return {
        "nftables": [
            {"set": {"family": "inet", "table": "ck_drill", "name": "blocked_v4", "elem": v4_elems}},
            {"set": {"family": "inet", "table": "ck_drill", "name": "blocked_v6", "elem": v6_elems}},
            {"rule": {"family": "inet", "table": "ck_drill", "chain": chain, "comment": comment, "expr": expr}},
        ]
    }


def _resign(rec: dict[str, Any], seed_hex: str, storage_path: str) -> dict[str, Any]:
    out = copy.deepcopy(rec)
    pk = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(seed_hex)))
    out["author_pubkey"] = pk
    body = {k: v for k, v in out.items() if k != "signature"}
    jcs_b = canonicalize_jcs(body)
    out["signature"] = {
        "alg": "Ed25519", "signer": pk, "canonicalization": "JCS-RFC8785",
        "canonical_storage_path": storage_path, "payload_blake3": blake3.blake3(jcs_b).hexdigest(),
        "sig": b64url_encode_nopad(ed25519_sign(bytes.fromhex(seed_hex), RECORD_SIG_DOMAIN + storage_path.encode() + b"\x00" + jcs_b)),
    }
    return out


def _valid_c6_bundle() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    golden = loads_strict_ijson(VECTORS_PATH.read_text(encoding="utf-8"))
    recs = golden["public_records"]
    p_proj, p_exp, p_ckpt, n_proj, n_exp, n_ckpt, base_att, base_rel = recs[0], recs[2], recs[5], recs[12], recs[13], recs[14], recs[8], recs[9]
    fork_seed, obs_seed = golden["test_seeds"]["fork_coordinator"]["seed_hex"], golden["test_seeds"]["independent_verifier"]["seed_hex"]
    obs_pk = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(obs_seed)))

    def _u(r: dict[str, Any]) -> str:
        return f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}"

    att = copy.deepcopy(base_att)
    att.update({"project_slug": n_proj["project_slug"], "project_uri": _u(n_proj), "target_uri": _u(n_ckpt), "target_record_blake3": record_canonical_blake3(n_ckpt), "target_bundle_merkle_blake3": n_ckpt["bundle_merkle_blake3"]})
    att["checks"]["continuation_test"].update({"executed": True, "passed": True, "test_profile": "launch_gate", "resumed_steps": 20})
    att = _resign(att, obs_seed, f"/pub/common-knowledge/v1/attestations/{n_proj['project_slug']}/{att['day_bucket']}/{att['timestamp_id']}.json")

    rel = copy.deepcopy(base_rel)
    rel.pop("publisher_delegation", None)
    rel.update({
        "project_slug": n_proj["project_slug"], "project_uri": _u(n_proj), "project_record_blake3": record_canonical_blake3(n_proj),
        "experiment_uri": _u(n_exp), "experiment_record_blake3": record_canonical_blake3(n_exp),
        "source_checkpoint_uri": _u(n_ckpt), "source_checkpoint_blake3": record_canonical_blake3(n_ckpt),
        "source_bundle_merkle_blake3": n_ckpt["bundle_merkle_blake3"], "supporting_attestations": [],
    })
    rel = _resign(rel, fork_seed, f"/pub/common-knowledge/v1/releases/{n_proj['project_slug']}/{rel['release_id']}.json")

    # Signed ancestor ForkRecord referenced in fork_lineage and resolved from lineage_records.
    anc_fork = build_signed_fork_record(
        signing_seed_hex=fork_seed, created_at=1_797_770_000_000_000, parent_project_slug=p_proj["project_slug"],
        parent_project_uri=_u(p_proj), parent_project_blake3=record_canonical_blake3(p_proj),
        parent_experiment_uri=_u(p_exp), parent_experiment_blake3=record_canonical_blake3(p_exp),
        parent_checkpoint_uri=_u(p_ckpt), parent_checkpoint_blake3=record_canonical_blake3(p_ckpt),
        parent_bundle_merkle_blake3=p_ckpt["bundle_merkle_blake3"], parent_global_step=p_ckpt["global_step"],
        new_project_uri=_u(n_proj), new_project_blake3=record_canonical_blake3(n_proj),
        new_experiment_uri=_u(n_exp), new_experiment_blake3=record_canonical_blake3(n_exp),
        new_checkpoint_uri=_u(n_ckpt), new_checkpoint_blake3=record_canonical_blake3(n_ckpt),
        reason_code="credible_exit_drill", rationale="Prior ancestor fork drill.",
        inherited_checkpoint_locators=p_ckpt["bundle_locators"],
    )
    anc_uri, anc_b3 = _u(anc_fork), record_canonical_blake3(anc_fork)

    fork_rec = build_signed_fork_record(
        signing_seed_hex=fork_seed, created_at=1_797_779_000_000_000, parent_project_slug=p_proj["project_slug"],
        parent_project_uri=_u(p_proj), parent_project_blake3=record_canonical_blake3(p_proj),
        parent_experiment_uri=_u(p_exp), parent_experiment_blake3=record_canonical_blake3(p_exp),
        parent_checkpoint_uri=_u(p_ckpt), parent_checkpoint_blake3=record_canonical_blake3(p_ckpt),
        parent_bundle_merkle_blake3=p_ckpt["bundle_merkle_blake3"], parent_global_step=p_ckpt["global_step"],
        new_project_uri=_u(n_proj), new_project_blake3=record_canonical_blake3(n_proj),
        new_experiment_uri=_u(n_exp), new_experiment_blake3=record_canonical_blake3(n_exp),
        new_checkpoint_uri=_u(n_ckpt), new_checkpoint_blake3=record_canonical_blake3(n_ckpt),
        reason_code="credible_exit_drill", rationale="Track C Credible-Exit verified.",
        inherited_checkpoint_locators=p_ckpt["bundle_locators"],
        fork_lineage=[{"fork_uri": anc_uri, "fork_record_blake3": anc_b3}],
    )
    approval = build_signed_operator_fork_approval(observer_seed_hex=obs_seed, fork_record=fork_rec, approved_at=1_797_779_100_000_000)
    chain = {
        "parent_project": p_proj, "parent_experiment": p_exp, "parent_checkpoint": p_ckpt,
        "new_project": n_proj, "new_experiment": n_exp, "new_checkpoint": n_ckpt,
        "new_attestation": att, "new_release": rel,
        "lineage_records": {anc_uri: anc_fork},
    }
    return fork_rec, approval, chain, obs_pk


def _valid_full_receipts(cfg: DrillConfig) -> tuple[dict[str, Any], str]:
    fork_rec, approval, chain, obs_pk = _valid_c6_bundle()
    req_domains = sorted(set(cfg.required_sinkhole_domains()) | set(ALL_BLOCKED_DOMAINS))
    dns_snap: dict[str, dict[str, list[str]]] = {d: {"a": [], "aaaa": []} for d in req_domains}
    dns_snap["relay.pkarr.org"] = {"a": ["198.51.100.99"], "aaaa": ["2001:db8:1::99"]}
    all_v4 = sorted(set(cfg.all_blocked_v4()) | {"198.51.100.99"})
    all_v6 = sorted(set(cfg.all_blocked_v6()) | {"2001:db8:1::99"})
    v4_probes = [
        {
            "ip": ip,
            "output": {"connect_succeeded": False, "before_nft_json": _nft_snapshot("output", "ck_output_blocked_v4", i * 2, all_v4, all_v6), "after_nft_json": _nft_snapshot("output", "ck_output_blocked_v4", i * 2 + 2, all_v4, all_v6)},
            "forward": {"connect_succeeded": False, "before_nft_json": _nft_snapshot("forward", "ck_forward_blocked_v4", i * 2, all_v4, all_v6), "after_nft_json": _nft_snapshot("forward", "ck_forward_blocked_v4", i * 2 + 2, all_v4, all_v6)},
        }
        for i, ip in enumerate(all_v4)
    ]
    v6_probes = [
        {
            "ip": ip,
            "output": {"connect_succeeded": False, "before_nft_json": _nft_snapshot("output", "ck_output_blocked_v6", i * 2, all_v4, all_v6), "after_nft_json": _nft_snapshot("output", "ck_output_blocked_v6", i * 2 + 2, all_v4, all_v6)},
            "forward": {"connect_succeeded": False, "before_nft_json": _nft_snapshot("forward", "ck_forward_blocked_v6", i * 2, all_v4, all_v6), "after_nft_json": _nft_snapshot("forward", "ck_forward_blocked_v6", i * 2 + 2, all_v4, all_v6)},
        }
        for i, ip in enumerate(all_v6)
    ]
    nft_proof = {"ipv6_disabled": False, "ck_probe_v6_cleaned_up": True, "sinkhole_queries": {d: {"sinkholed": True, "resolved_ips": []} for d in cfg.required_sinkhole_domains()}, "ipv4_probes": v4_probes, "ipv6_probes": v6_probes}
    cold_cache = {"cache_dirs": {d: {"empty": True, "file_count": 0} for d in REQUIRED_COLD_CACHE_DIRS}, "baked_weights_present": False, "baked_eval_fixtures_present": False, "synonym_tokens_present": False, "hf_tokens_present": False, "proxy_env_cleared": True, "container_image_digests": ["sha256:" + "a" * 64]}
    host_iso = build_signed_host_isolation_attestation(runner_seed_hex=RUNNER_SEED, captured_at=1_797_778_900_000_000, step0_dns_snapshot=dns_snap, sysctl_disable_ipv6=0, nft_drop_proof=nft_proof, cold_cache_attestation=cold_cache)

    h1, h2 = "1" * 64, "2" * 64
    receipts = bind_drill_receipts(
        {
            "C-01": {"dnsmasq_sinkhole_verified": True, "blocked_ports_enforced": list(REQUIRED_BLOCKED_PORTS), "host_isolation_attestation": host_iso},
            "C-02": {"indexer_crawl_verified": True, "cold_start_manifest_verified": True, "strict_ed25519_jcs_verified": True, "libtorrent_enable_dht": False, "hermetic_dht_seeder_count": 2, "public_mainline_seeder_count": 2, "synonym_relays_contacted": 0, "dht_evidence": {"exp1": {"btih_v2": h1, "hermetic_peers": ["203.0.113.50:51413", "203.0.113.51:51413"], "public_peers": ["203.0.113.50:51413", "203.0.113.51:51413"]}}, "indexer_verified_records": [{"path": "/pub/common-knowledge/v1/projects/exp1.json", "schema": "common-knowledge.project.v1", "blake3": h1}]},
            "C-03": {"bt_v2_retrieved": True, "https_bep19_mirror_retrieved": True, "bt_https_byte_identical": True, "one_byte_corruption_rejected": True, "exp1_bundle_complete": True, "exp2_bundle_complete": True, "retrieval_timings": {"exp1": {"bt_sec": 1.2, "https_sec": 0.4}}, "corrupt_piece_negative_control_rc": 2},
            "C-04": {"pieces_root_verified": True, "sha256_blake3_verified": True, "bundle_merkle_verified": True, "zero_pickle_verified": True, "banned_extensions_count": 0, "ol9_spdx_violations": 0, "sbom_verified": True, "merkle_checks": {"exp1": {"bundle_merkle_blake3": h1, "files": 12, "total_bytes": 1024}}, "purity_results": {"exp1": "PASS components=4 files=12 sbom_errors=0 banned_artifact_errors=0"}},
            "C-05": {"a_v3_passed": True, "a_v4_passed": True, "a_v4_neg_prev_shift": 0.04, "a_v4_neg_next_shift": 0.05, "resumed_steps": 20, "lr_rel_diff": 0.0, "max_loss_spike": 0.001, "nan_or_inf_count": 0, "hardware_parity_profile": "same_arch_deterministic", "step1_rel": 1e-6, "step1_abs": 2e-6, "mean_rel": 5e-5, "mean_abs": 1e-4, "max_rel": 2e-4, "max_abs": 5e-4, "tampered_slot_negative_control": {"passed": False, "verdict": "hard_fail", "failure_reasons": ["missing_state_role"]}, "live_bep19_mirror": "https://mirror-a.community-exit.org/bundles/", "live_bep52_peer": "203.0.113.50:51414", "fortification1_150m_live_microbatch": {"finite_loss": True, "forward_loss": 3.49, "checkpoint_dir_bundle_merkle_blake3": h1, "safetensors_files_verified": 11}},
            "C-06": {"open_reg_signup_without_synonym": True, "pkarr_published_via_ck_dht": True, "zero_invite_signup": True, "pause_only_default_respected": True, "silent_fork_attempted": False, "observer_host_isolation_attestation_blake3": h2, "observer_indexer_result": {"records_indexed": 10, "rejected_count": 0, "pending_count": 0}, "observer_rwe_seal": {"opened_state": "FORKED", "paused_rc": 0, "rollback_rejected_rc": 2}, "observer_pkarr_fork": {"pubkey_z32": obs_pk, "homeserver_z32": RUNNER_PK, "seq": 1, "encoded_dns_bytes": 128}, "observer_rust_fsm_probe": {"ok": True, "allowance_ended": True, "auto_follow_quorum_bound_to_new_checkpoint_uri": True}, "fork_record": fork_rec, "observer_approval": approval, "record_chain": chain},
            "C-07": {"air_gapped_network_none": True, "internal_bridge_isolated": True, "zero_external_sockets": True, "zero_account_login_prompts": True, "bundled_bm25_prompt_reconstructed": True, "context_lengths_verified": [2048, 4096, 8192], "agent_skills_smoke_task_count": 20, "smoke_pass_count": 15, "published_pass_count": 15, "ts_pubky_testnet_pass_count": 10, "rust_pure_cpu_pass_count": 5, "admin_port_6288_unreachable_from_candidate": True, "postgres_5432_unreachable_from_candidate": True, "gguf_sha256": h1, "bm25_index_blake3": h2, "candidate_image_digest": f"sha256:{h1}", "verifier_image_digest": f"sha256:{h2}", "per_task_summary_4096": [{"task_id": f"t-{i:02d}", "passed": i < 15, "verifier_exit_code": 0, "candidate_exit_code": 0, "assertions_run": 2, "candidate_patch_sha256": h1} for i in range(20)], "multi_ctx_results": [{"task_id": "t-00", "ctx": 2048, "passed": True}, {"task_id": "t-01", "ctx": 8192, "passed": True}], "generation_summary": {"2048": {"task_count": 2, "ifaces": ["lo"]}, "4096": {"task_count": 20, "ifaces": ["lo"]}, "8192": {"task_count": 2, "ifaces": ["lo"]}}, "isolation_and_negative_controls": {"neg_verdict_key_env_rejected": True, "neg_verdict_mount_rejected": True, "network_none_probe": {"ext_reachable": False}, "internal_bridge_probe": {"ext_1_1_1_1_443_reachable": False, "verifier_6288_admin_reachable": False, "verifier_5432_postgres_reachable": False}}},
        },
        runner_seed_hex=RUNNER_SEED,
    )
    return receipts, obs_pk


def test_step0_host_isolation_enforces_full_dns_snapshot_daddr_sets_and_dynamic_dns() -> None:
    cfg = _sample_config()
    script = generate_step0_script(cfg)
    assert "podman run --rm --pull=never --network bridge" in script and "podman run --rm --pull=never --network ck-probe-v6" in script
    assert 'nc -n -z -w 1 "$1" 443' in script and "nc -4 -zw2" not in script and "nc -6 -zw2" not in script
    assert script.index("nft delete table inet ck_drill 2>/dev/null || true") < script.index('for d in "${BLOCKED_DOMAINS[@]}"; do')
    assert "BLOCKED_DOMAINS=(" in script and 'dig +short @127.0.0.1 A "${d}"' in script
    assert parse_nft_json_counters(_nft_snapshot("output", "ck_output_blocked_v4", 5, ["198.51.100.10"], [], include_match=False)) == {}

    receipts, obs_pk = _valid_full_receipts(cfg)
    # Default verification fails closed on whole-bundle replay without live nonce/freshness or explicit historical opt-in.
    sc_default = verify_drill_receipts(receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_default.passed is False and "freshness" in sc_default.errors

    sc = verify_drill_receipts(
        receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk},
        expected_drill_run_nonce=receipts["C-01"]["drill_run_nonce"], max_age_seconds=300,
        now_micros=receipts["bundle_signature"]["signed_at"] + 10_000_000,
    )
    assert sc.passed is True and all(sc.gates[g] is True for g in REQUIRED_GATES)

    host_iso = receipts["C-01"]["host_isolation_attestation"]
    assert verify_host_isolation_attestation(host_iso, config=cfg, trusted_drill_runner_pubkeys={obs_pk})[0] is False

    # OL17-7c: Dropping even ONE required domain from step0_dns_snapshot MUST fail closed!
    partial_dns = {k: v for k, v in host_iso["step0_dns_snapshot"].items() if k != "huggingface.co"}
    att_partial_dns = build_signed_host_isolation_attestation(
        runner_seed_hex=RUNNER_SEED, captured_at=1_797_778_900_000_000,
        step0_dns_snapshot=partial_dns, sysctl_disable_ipv6=0,
        nft_drop_proof=host_iso["nft_drop_proof"], cold_cache_attestation=host_iso["cold_cache_attestation"],
    )
    ok_dns, errs_dns = verify_host_isolation_attestation(att_partial_dns, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK})
    assert ok_dns is False and any("huggingface.co" in e for e in errs_dns)

    bad_sysctl = build_signed_host_isolation_attestation(
        runner_seed_hex=RUNNER_SEED, captured_at=1_797_778_900_000_000,
        step0_dns_snapshot=host_iso["step0_dns_snapshot"], sysctl_disable_ipv6=1,
        nft_drop_proof={**host_iso["nft_drop_proof"], "ipv6_disabled": True},
        cold_cache_attestation=host_iso["cold_cache_attestation"],
    )
    assert verify_host_isolation_attestation(bad_sysctl, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK})[0] is False

    missing_dyn = copy.deepcopy(host_iso["nft_drop_proof"])
    missing_dyn["ipv4_probes"] = [p for p in missing_dyn["ipv4_probes"] if p["ip"] != "198.51.100.99"]
    att_miss_dyn = build_signed_host_isolation_attestation(
        runner_seed_hex=RUNNER_SEED, captured_at=1_797_778_900_000_000,
        step0_dns_snapshot=host_iso["step0_dns_snapshot"], sysctl_disable_ipv6=0,
        nft_drop_proof=missing_dyn, cold_cache_attestation=host_iso["cold_cache_attestation"],
    )
    assert verify_host_isolation_attestation(att_miss_dyn, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK})[0] is False


def test_c06_resolves_fork_lineage_verifies_blake3_and_cli_strict_bool(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = _sample_config()
    receipts, obs_pk = _valid_full_receipts(cfg)

    # OL17-7c: Missing/unresolvable fork_lineage ForkRecord URI MUST fail closed!
    no_lin = copy.deepcopy(receipts)
    no_lin["C-06"]["record_chain"]["lineage_records"] = {}
    sc_no_lin = verify_drill_receipts(no_lin, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True)
    assert sc_no_lin.gates["C-06"] is False and any("unresolvable" in e for e in sc_no_lin.errors["C-06"])

    # OL17-7c: Tampered ancestor ForkRecord (digest/signature mismatch) MUST fail closed!
    bad_lin = copy.deepcopy(receipts)
    anc_uri = next(iter(bad_lin["C-06"]["record_chain"]["lineage_records"]))
    bad_lin["C-06"]["record_chain"]["lineage_records"][anc_uri]["rationale"] = "Tampered ancestor rationale"
    sc_bad_lin = verify_drill_receipts(bad_lin, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True)
    assert sc_bad_lin.gates["C-06"] is False and any("digest" in e or "signature" in e or "payload_blake3" in e for e in sc_bad_lin.errors["C-06"])

    # OL17-7c: Validly signed ForkRecord whose fork_lineage fork_record_blake3 disagrees with resolved ancestor MUST fail closed!
    wrong_h = copy.deepcopy(receipts)
    golden = loads_strict_ijson(VECTORS_PATH.read_text(encoding="utf-8"))
    fork_seed, obs_seed = golden["test_seeds"]["fork_coordinator"]["seed_hex"], golden["test_seeds"]["independent_verifier"]["seed_hex"]
    fr_bad = copy.deepcopy(wrong_h["C-06"]["fork_record"])
    fr_bad["fork_lineage"][0]["fork_record_blake3"] = "f" * 64
    fr_bad = _resign(fr_bad, fork_seed, fr_bad["signature"]["canonical_storage_path"])
    wrong_h["C-06"]["fork_record"] = fr_bad
    wrong_h["C-06"]["observer_approval"] = build_signed_operator_fork_approval(observer_seed_hex=obs_seed, fork_record=fr_bad, approved_at=1_797_779_100_000_000)
    sc_wrong_h = verify_drill_receipts(wrong_h, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True)
    assert sc_wrong_h.gates["C-06"] is False and any("digest/URI mismatch" in e for e in sc_wrong_h.errors["C-06"])

    # Missing new_release or bad attestation resumed_steps (<20) MUST fail closed!
    no_rel = copy.deepcopy(receipts); no_rel["C-06"]["record_chain"].pop("new_release")
    assert verify_drill_receipts(no_rel, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True).gates["C-06"] is False

    bad_steps = copy.deepcopy(receipts)
    bad_steps["C-06"]["record_chain"]["new_attestation"]["checks"]["continuation_test"]["resumed_steps"] = 5
    assert verify_drill_receipts(bad_steps, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True).gates["C-06"] is False

    cfg_dict = {
        "orig_coordinator_ipv4": cfg.orig_coordinator_ipv4, "orig_homeserver_ipv4s": list(cfg.orig_homeserver_ipv4s),
        "allowed_mirror_ipv4s": list(cfg.allowed_mirror_ipv4s), "orig_coordinator_ipv6": cfg.orig_coordinator_ipv6,
        "orig_homeserver_ipv6s": list(cfg.orig_homeserver_ipv6s), "allowed_mirror_ipv6s": list(cfg.allowed_mirror_ipv6s),
        "orig_coordinator_domain": cfg.orig_coordinator_domain, "allowed_mirror_domains": list(cfg.allowed_mirror_domains),
    }
    bad_cp, ok_cp, rp = tmp_path / "bad_cfg.json", tmp_path / "cfg.json", tmp_path / "rec.json"
    bad_cp.write_text(json.dumps({**cfg_dict, "disable_ipv6": "false"}))
    ok_cp.write_text(json.dumps(cfg_dict))
    rp.write_text(json.dumps(receipts))
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(bad_cp), "--receipts", str(rp), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk]) == 2
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(ok_cp), "--receipts", str(rp), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk]) == 2
    bare_out = json.loads(capsys.readouterr().out)
    assert bare_out["passed"] is False and "freshness" in bare_out["errors"]
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(ok_cp), "--receipts", str(rp), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk, "--allow-historical-replay"]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
