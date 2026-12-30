# SPDX-License-Identifier: Apache-2.0
"""3-party E2E: loopback TLS Pubky homeserver fixture (or external CK_3PARTY_HOMESERVER_*_URL) + 3 ck-dht nodes + mTLS DiLoCo + Node indexer + Rust ck-p2p/ck-fsm quorum + ck-verifier subprocess."""
from __future__ import annotations
import base64, dataclasses, hashlib, json, os, select, shutil, socket, struct, subprocess, sys, time
from pathlib import Path
from typing import Any
import blake3, pytest
from ck_core.crypto import derive_paykit_app_id, ed25519_sign, z32_decode
from ck_core.jcs import canonicalize_jcs
from ck_core.paths import build_attestation_path, build_dataset_path, build_experiment_path, build_fork_path, build_project_path, compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn, day_bucket
from ck_diloco.checkpoint import load_and_verify_checkpoint, save_four_slot_checkpoint
from ck_diloco.parity import _verify_bep52_peer
from ck_diloco.records import build_canonical_locators, crockford_encode_timestamp_id, file_digests, pubkey_z32_from_seed, sign_public_record
from ck_diloco.runner import DiLoCoConfig, init_micro_model_weights
from ck_eval.sandbox import compute_verdict_hmac, evaluate_pure_cpu_host_oracle, verify_authenticated_verdict
from tests.integration_3party.homeserver import PubkyTestHomeserver, build_ephemeral_pki, download_bep52_bundle, https_put_record, optional_external_homeserver_urls, quoted_blake3_etag, start_bep52_seeder, start_tls_bep19_mirror
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EMIT_VERDICT_SCRIPT = REPO_ROOT / "containers" / "ck-verifier" / "emit_verdict.py"
COMMIT_40, BASE_US, NOW_US = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678", 1_797_768_000_000_000, 1_797_768_600_000_000
CE_BASE = {"checkpoint_cadence_sec": 3600, "grace_window_sec": 1800, "hardware_parity_profile": "heterogeneous_accel", "max_20step_max_abs_loss_delta": 0.04, "max_20step_max_rel_loss_delta": 0.01, "max_20step_mean_abs_loss_delta": 0.02, "max_20step_mean_rel_loss_delta": 0.005, "max_manifest_staleness_sec": 3600, "max_step1_abs_loss_delta": 0.01, "max_step1_rel_loss_delta": 0.002, "min_independent_mirrors_k": 3, "min_wot_attestations_m": 2}
REQ_ROLES = ["model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals", "data_stream_cursor", "rng_state", "source_file", "sbom_cyclonedx", "license_text", "attribution_notice", "records_bundle"]
def _is_ci_strict() -> bool:
    return os.environ.get("CK_CI_STRICT", "").strip().lower() in {"1", "true", "yes"}
def _rust_bin(name: str) -> Path:
    tdir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    for sub in ("debug", "release"):
        if (c := tdir / sub / name).is_file(): return c
    msg = f"missing Rust binary {name!r} under {tdir}; run 'cargo build --workspace --locked' (set CK_CI_STRICT=1 to fail closed)"
    if _is_ci_strict(): pytest.fail(msg)
    pytest.skip(msg)
def _node_bin() -> str:
    if (node := shutil.which("node")) is not None: return node
    msg = "missing 'node' binary on PATH; install Node 22+ to run ck-indexer E2E (set CK_CI_STRICT=1 to fail closed)"
    if _is_ci_strict(): pytest.fail(msg)
    pytest.skip(msg)
def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s: s.bind(("127.0.0.1", 0)); return int(s.getsockname()[1])
def _stop_proc(p: subprocess.Popen[Any] | None) -> None:
    if p is None or p.poll() is not None: return
    p.terminate()
    try: p.wait(timeout=5)
    except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=5)
def _run_ok(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=timeout)
    assert r.returncode == 0, f"cmd failed ({r.returncode}): {cmd[:4]}\n{r.stderr}\n{r.stdout}"; return r
def _write_tok16(path: Path, n: int = 8192, salt: int = 1) -> Path:
    path.write_bytes(struct.pack(f"<{n}H", *(((i * 13 + (i // 16) * 5 + salt) % 32) for i in range(n)))); return path
def _dns_name(name: str) -> bytes: return b"".join(bytes([len(p)]) + p.encode("ascii") for p in name.split(".")) + b"\x00"
def _make_pkarr_proof(seed: bytes, domain: str, seq_us: int) -> dict[str, Any]:
    pk, rd = pubkey_z32_from_seed(seed), b"\x00\x01" + _dns_name(domain)
    pkt = struct.pack("!HHHHHH", 0, 0x8400, 0, 1, 0, 0) + _dns_name(f"_pubky.{pk}") + struct.pack("!HHIH", 65, 1, 300, len(rd)) + rd
    return {"pkarr_seq_us": seq_us, "pkarr_dns_hex": pkt.hex(), "pkarr_sig_hex": ed25519_sign(seed, f"3:seqi{seq_us}e1:v{len(pkt)}:".encode("ascii") + pkt).hex()}
def _sign_wot_edge(follower_seed: bytes, followee_pk: str) -> dict[str, str]:
    fpk = pubkey_z32_from_seed(follower_seed)
    sig = ed25519_sign(follower_seed, b"common-knowledge-wot-follow-v1\x00" + fpk.encode("ascii") + b"\x00" + followee_pk.encode("ascii"))
    return {"follower_pubkey": fpk, "followee_pubkey": followee_pk, "sig_b64url": base64.urlsafe_b64encode(sig).rstrip(b"=").decode("ascii")}
def _cursor(ds_b3: str, step: int, tokens: int) -> dict[str, Any]:
    return {"schema_version": "1.0.0", "dataset_manifest_blake3": ds_b3, "permutation_seed": 34521, "global_step": step, "global_tokens_consumed": tokens, "global_batch_tokens": 384, "shard_index": 0, "byte_offset": tokens * 2,
            "worker_slot_cursors": [{"slot_index": i, "shard_index": 0, "token_offset": tokens // 4, "microbatches_assigned": 8, "rng_state_blake3": blake3.blake3(f"slot-{i}-{step}".encode()).hexdigest()} for i in range(4)]}
def _sponsorship(pk: str) -> dict[str, Any]:
    return {"paykit_version": "0.2", "network_profile": "phase_0_staging", "network_mode": "regtest", "payee_pubkey": pk, "required_app_id": derive_paykit_app_id(z32_decode(pk, 32)), "accepted_endpoint_identifiers": ["btc-regtest-p2tr", "btc-lightning-bolt12"],
            "allowance_policy_hint": {"pause_on_non_healthy": True, "suggested_per_payment_amount": {"asset": "btc", "value": "0.00025"}, "suggested_period": "weekly", "suggested_period_cap_amount": {"asset": "btc", "value": "0.001"}}}
def _make_lineage(seed: bytes, slug: str, t0: int, coordinator_pubkey: str | None = None) -> tuple[tuple[dict[str, Any], str, str], tuple[dict[str, Any], str, str], tuple[dict[str, Any], str, str]]:
    pk, p_path = pubkey_z32_from_seed(seed), build_project_path(slug)
    proj = sign_public_record({"schema_version": "common-knowledge.project.v1", "project_slug": slug, "name": f"3-Party {slug}", "description": "3-party project", "created_at": t0, "updated_at": t0, "author_pubkey": pk,
        "code_repository": {"url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0"},
        "license_policy": {"first_party_code_and_weights_spdx": "Apache-2.0", "third_party_code_spdx": ["Apache-2.0", "MIT", "BSD-3-Clause"], "dataset_and_base_weights_spdx": ["Apache-2.0", "CC0-1.0"], "allow_non_commercial": False, "allow_pickle": False, "ring3_accel_plugin_isolated": True},
        "credible_exit_defaults": CE_BASE, "sponsorship": _sponsorship(pk)}, p_path, seed)
    p_uri, p_b3 = f"pubky://{pk}{p_path}", blake3.blake3(canonicalize_jcs(proj)).hexdigest()
    tname, dig, tok_d, attr_d = f"{slug}-ds", file_digests(b"ck-3party-shard-0000", piece_length=16_384), file_digests(b'{"vocab_size":32}', piece_length=16_384), file_digests(b'{"source":"ck-3party"}\n', piece_length=16_384)
    shards = [{"shard_index": 0, "relative_path": "pool1/shard_00000.tok16", "format": "tok16", "record_count": 1, "token_count": 16, **dig,
               "provenance": {"source_name": "ck-3party", "source_url": "https://data.example.org/ck/3party", "snapshot_identifier": "snap-1", "license_spdx": "CC0-1.0", "public_domain_provenance": "cc0_dedication", "affirmative_per_doc_verified": True, "pii_scrubbed": True},
               "locators": build_canonical_locators(torrent_name=tname, infohash_v2="a" * 64, https_url=f"https://mirror-a.interop-nodes.org/ck/{tname}/pool1/shard_00000.tok16", piece_length=16_384, is_multi_file=True, mirror_operator=pk, web_seed_base="https://mirror-a.interop-nodes.org/ck/")}]
    merkle = compute_bundle_merkle_blake3(shards); ds_id = compute_dataset_id(pk, slug, merkle); ds_path = build_dataset_path(slug, ds_id)
    ds = sign_public_record({"schema_version": "common-knowledge.dataset.v1", "dataset_id": ds_id, "project_slug": slug, "dataset_urn": compute_dataset_urn(pk, slug, ds_id), "name": f"{slug}-corpus", "created_at": t0 + 10_000, "author_pubkey": pk, "aggregate_license_spdx": "CC0-1.0", "allow_non_commercial": False,
        "tokenizer": {"name": "ck-bpe-32", "format": "json", "vocab_size": 32, "license_spdx": "Apache-2.0", **tok_d, "locators": build_canonical_locators(torrent_name="tokenizer.json", infohash_v2="b" * 64, https_url=f"https://mirror-a.interop-nodes.org/ck/{tname}/tokenizer.json", piece_length=16_384, is_multi_file=False, single_file_pieces_root=tok_d["pieces_root"], mirror_operator=pk)},
        "deterministic_order": {"permutation_algorithm": "feistel_blake3_v1", "permutation_seed": 34521, "packing_mode": "concat_eos", "sequence_length": 16},
        "total_shards": 1, "total_tokens": 16, "total_bytes": dig["byte_length"], "shards_merkle_blake3": merkle, "attribution_notice_file": {"relative_path": "meta/ATTRIBUTIONS.jsonl", "format": "jsonl", **attr_d}, "shards": shards}, ds_path, seed)
    ds_uri, ds_b3 = f"pubky://{pk}{ds_path}", blake3.blake3(canonicalize_jcs(ds)).hexdigest()
    exp_id = crockford_encode_timestamp_id(t0 + 20_000); e_path = build_experiment_path(slug, exp_id); ds_dig = file_digests(canonicalize_jcs(ds), piece_length=16_384)
    exp = sign_public_record({"schema_version": "common-knowledge.experiment.v1", "experiment_id": exp_id, "project_slug": slug, "name": f"{slug}-exp", "project_uri": p_uri, "project_record_blake3": p_b3, "created_at": t0 + 20_000, "author_pubkey": pk, "coordinator_pubkey": coordinator_pubkey or pk, "training_mode": "sparseloco", "license_spdx": "Apache-2.0",
        "code_pin": {"repository_url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0", "lockfile_blake3": "c" * 64, "sbom_blake3": "e" * 64, "sbom_format": "cyclonedx-1.6-json", "source_bundle_locators": build_canonical_locators(torrent_name=f"{slug}-src", infohash_v2="d" * 64, https_url=f"https://mirror-a.interop-nodes.org/ck/{slug}-src/", piece_length=16_384, is_multi_file=True, mirror_operator=pk, web_seed_base="https://mirror-a.interop-nodes.org/ck/")},
        "dataset_manifest_ref": {"manifest_uri": ds_uri, "dataset_urn": ds["dataset_urn"], "record_blake3": ds_b3, "sha256": ds_dig["sha256"], "blake3": ds_dig["blake3"], "byte_length": ds_dig["byte_length"], "locators": build_canonical_locators(torrent_name=f"{ds_id}.json", infohash_v2="a" * 64, https_url=f"https://mirror-a.interop-nodes.org/ck/datasets/{ds_id}.json", piece_length=16_384, is_multi_file=False, single_file_pieces_root=ds_dig["pieces_root"], mirror_operator=pk)},
        "model_architecture": {"family": "olmicro-qk-norm", "parameter_count": 328, "vocab_size": 32, "context_length": 16, "max_position_embeddings": 16, "dtype": "fp32", "base_model_license_spdx": "Apache-2.0"},
        "hyperparameters": {"compression": {"scheme": "sparseloco_topk", "topk_ratio": 0.25, "error_feedback": True}, "global_batch_tokens": 384, "inner_lr": 0.0003, "inner_optimizer": "adamw", "inner_steps_h": 2, "logical_worker_slots": 4, "outer_lr": 0.7, "outer_momentum": 0.9, "outer_optimizer": "nesterov", "total_steps": 60},
        "credible_exit": {**CE_BASE, "checkpoint_cadence_steps": 2, "required_state_roles": REQ_ROLES}}, e_path, seed)
    return (proj, p_uri, p_b3), (ds, ds_uri, ds_b3), (exp, f"pubky://{pk}{e_path}", blake3.blake3(canonicalize_jcs(exp)).hexdigest())
class _NodeIndexerSession:
    def __init__(self, ca_pem: Path | None) -> None:
        script = ('import readline from "node:readline";import { createCommonKnowledgeDomain, parseEventsStreamFrame, EventStreamCursorTracker, computeBlake3Etag } from "./packages/ck-indexer/src/index.mjs";'
            'const dom = createCommonKnowledgeDomain(), st = dom.createEmptyState(), tr = new EventStreamCursorTracker();'
            'for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {'
            '  if (!line.trim()) continue; const cfg = JSON.parse(line), res = { applied: 0, pending: 0, socialIgnored: 0, rejected: 0, errors: [], cursors: {}, recordUris: [], follows: 0 };'
            '  for (const hs of cfg.homeservers) { const r = await fetch(`${hs.baseUrl}/events-stream?cursor=${hs.afterCursor ?? 0}&limit=200`, { signal: AbortSignal.timeout(10000) }); if (!r.ok) throw new Error(`HTTP ${r.status}`);'
            '    for (const blk of (await r.text()).split("\\n\\n").map((b) => b.trim()).filter(Boolean)) { const p = parseEventsStreamFrame(blk); if (!p) continue; tr.advance(hs.key, p); res.cursors[hs.key] = String(p.cursor);'
            '      const o = await fetch(`${hs.baseUrl}${p.path}`, { signal: AbortSignal.timeout(10000) }); if (!o.ok) throw new Error(`GET ${p.path} ${o.status}`); const raw = Buffer.from(await o.arrayBuffer()), etag = o.headers.get("etag"); if (etag !== computeBlake3Etag(raw)) { res.rejected++; continue; }'
            '      try { const out = dom.reduce(st, { type: p.type, fetchedUri: p.uri, path: p.path, rawBytes: raw, etag, contentHash: p.contentHash, cursor: p.cursor, homeserverKey: hs.key, nowUnixUs: cfg.nowUs });'
            '        if (out.action === "skipped_unrelated_social" || out.action === "skipped_non_collection_post") res.socialIgnored++; else if (out.action === "pending_parent") res.pending++; else if (out.accepted) res.applied++; else { res.rejected++; res.errors.push(String(out.action)); }'
            '      } catch (e) { res.rejected++; res.errors.push(String(e?.message ?? e)); } } }'
            '  Object.assign(res, { recordUris: [...st.records.keys()].sort(), follows: st.follows.size, pendingRemaining: st.pending.size, replayedAccepted: st.pendingStats.replayedAccepted }); process.stdout.write(JSON.stringify(res) + "\\n");}')
        env = dict(os.environ, **({"NODE_EXTRA_CA_CERTS": str(ca_pem)} if ca_pem is not None else {}))
        self._proc = subprocess.Popen([_node_bin(), "--input-type=module", "-e", script], cwd=str(REPO_ROOT), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    def crawl(self, hs_specs: list[dict[str, Any]], now_us: int, timeout_sec: float = 20.0) -> dict[str, Any]:
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps({"homeservers": hs_specs, "nowUs": now_us}) + "\n"); self._proc.stdin.flush()
        if not select.select([self._proc.stdout], [], [], timeout_sec)[0]: self.close(); raise AssertionError("Node indexer timeout")
        if not (line := self._proc.stdout.readline()): raise AssertionError(f"Node indexer exited: {self._proc.stderr.read() if self._proc.stderr else ''}")
        return json.loads(line)
    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            try: self._proc.stdin.close()
            except OSError: pass
        _stop_proc(self._proc)
def _loc_pair(m: dict[str, Any]) -> tuple[str, str]: return (next(l["infohash_v2"] for l in m["bundle_locators"] if l["scheme"] == "btih-v2"), next(l["url"] for l in m["bundle_locators"] if l["scheme"] == "https"))
def test_three_party_full_lifecycle_partition_and_sticky_fork_recovery(tmp_path: Path) -> None:
    ext1, ext2 = optional_external_homeserver_urls()
    assert (ext1 is None) == (ext2 is None), "Configure both or neither CK_3PARTY_HOMESERVER_*_URL"
    _node_bin()
    ck_p2p, ck_fsm, pki = _rust_bin("ck-p2p"), _rust_bin("ck-fsm"), build_ephemeral_pki(tmp_path / "pki")
    local_seed, p1_seed, p2_seed, w0_seed, w1_seed, v1_seed, v2_seed, v3_seed, coord2_seed = [bytes([b] * 32) for b in (0x44, 0x11, 0x22, 0x31, 0x32, 0x51, 0x52, 0x53, 0x54)]
    local_pk, p1_pk, p2_pk, w0_pk, w1_pk, v1_pk, v2_pk, v3_pk, coord2_pk = [pubkey_z32_from_seed(s) for s in (local_seed, p1_seed, p2_seed, w0_seed, w1_seed, v1_seed, v2_seed, v3_seed, coord2_seed)]
    hs1 = PubkyTestHomeserver(p1_pk, pki["srv_cert"], pki["srv_key"], initial_cursor=10_000) if ext1 is None else None
    hs2 = PubkyTestHomeserver(p2_pk, pki["srv_cert"], pki["srv_key"], initial_cursor=20_000) if ext1 is None else None
    hs1_url, hs2_url, hs_ca = (hs1.base_url, hs2.base_url, pki["ca_cert"]) if hs1 and hs2 else (str(ext1), str(ext2), None)
    bep19_srvs: list[tuple[Any, Any]] = []; bep52_srvs: list[tuple[Any, Any, Any]] = []; indexer = coord_proc = None
    w_procs: list[subprocess.Popen[str]] = []; dht_procs: list[subprocess.Popen[str]] = []
    try:
        # 1. Social follows + non-collection posts via real HTTPS PUT
        for u, p, o in ((hs1_url, f"/pub/pubky.app/follows/{p2_pk}", {"created_at": BASE_US}), (hs1_url, "/pub/pubky.app/posts/003664POST001", {"content": "noise"}),
                        (hs2_url, f"/pub/pubky.app/follows/{p1_pk}", {"created_at": BASE_US}), (hs2_url, "/pub/pubky.app/posts/003664POST002", {"content": "post"})):
            https_put_record(u, p, json.dumps(o).encode("utf-8"), ca_cert=hs_ca)
        # 2. Standalone mTLS + pinned-cert DiLoCo coordinator + 2 worker daemons
        s1, s2 = _write_tok16(tmp_path / "p1.tok16", salt=1), _write_tok16(tmp_path / "p2.tok16", salt=2)
        cfg_obj = dataclasses.replace(DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2), logical_worker_slots=2)
        cfg_p, slot_f, ready_f, sum_f = tmp_path / "d.json", tmp_path / "sl.json", tmp_path / "r.json", tmp_path / "s.json"
        cfg_p.write_text(json.dumps(cfg_obj.to_dict()), encoding="utf-8"); slot_f.write_text(json.dumps({"0": w0_pk, "1": w1_pk}), encoding="utf-8")
        p1_sf, w0_sf, w1_sf = tmp_path / "p1.seed", tmp_path / "w0.seed", tmp_path / "w1.seed"
        for f, b in ((p1_sf, p1_seed), (w0_sf, w0_seed), (w1_sf, w1_seed)): f.write_text(b.hex(), encoding="utf-8"); os.chmod(f, 0o600)
        (proj1, proj1_uri, proj1_b3), (ds1, ds1_uri, ds1_b3), (exp1, exp1_uri, exp1_b3) = _make_lineage(p1_seed, "ck-3party-main", BASE_US)
        py_env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "python"))
        coord_proc = subprocess.Popen([sys.executable, "-B", "-m", "ck_core.cli", "diloco", "coordinator", "--config-json", str(cfg_p), "--shard", str(s1), "--probe-shard", str(s2), "--coordinator-seed-file", str(p1_sf), "--slot-signers-json", str(slot_f), "--tls-cert", str(pki["srv_cert"]), "--tls-key", str(pki["srv_key"]), "--tls-client-ca", str(pki["ca_cert"]), "--rounds", "1", "--min-workers", "2", "--dataset-manifest-blake3", ds1_b3, "--experiment-uri", exp1_uri, "--ready-file", str(ready_f), "--out-summary", str(sum_f), "--linger-sec", "0.2"], cwd=str(REPO_ROOT), env=py_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        dl = time.monotonic() + 15.0
        while not ready_f.exists() and time.monotonic() < dl: assert coord_proc.poll() is None, coord_proc.stderr.read() if coord_proc.stderr else ""; time.sleep(0.05)
        ready = json.loads(ready_f.read_text(encoding="utf-8")); assert ready["server_cert_sha256"] == pki["srv_cert_sha256"]
        w_procs = [subprocess.Popen([sys.executable, "-B", "-m", "ck_core.cli", "diloco", "worker", "--config-json", str(cfg_p), "--shard", str(s1), "--slot-index", str(idx), "--worker-seed-file", str(sf), "--coordinator-url", ready["base_url"], "--coordinator-pubkey", p1_pk, "--tls-ca", str(pki["ca_cert"]), "--pinned-cert-sha256", pki["srv_cert_sha256"], "--tls-client-cert", str(pki["cli_cert"]), "--tls-client-key", str(pki["cli_key"]), "--rounds", "1", "--dataset-manifest-blake3", ds1_b3, "--experiment-uri", exp1_uri], cwd=str(REPO_ROOT), env=py_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for idx, sf in ((0, w0_sf), (1, w1_sf))]
        for wp in w_procs: wo, we = wp.communicate(timeout=30); assert wp.returncode == 0, f"{we}\n{wo}"
        co, ce = coord_proc.communicate(timeout=30); assert coord_proc.returncode == 0, f"{ce}\n{co}"
        csum = json.loads(sum_f.read_text(encoding="utf-8")); assert csum["outer_round"] == 1 and csum["quarantined"] is False
        # 3-4. Signed 4-slot checkpoints + pack + live TLS BEP 19 mirror + live BEP 52 TCP peer
        w_init = init_micro_model_weights(cfg_obj.vocab_size, cfg_obj.d_model, init_seed=cfg_obj.init_seed)
        ef_s = {i: {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items() if len(sh) == 2} for i in range(4)}
        in_s = {i: {"adamw.step": ([1], [1.0]), **{f"m.{k}": (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()}, **{f"v.{k}": (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()}} for i in range(4)}
        cc = dict(code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.interop-nodes.org/ck/checkpoints/", model_weights=w_init, outer_opt_state={k: (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()}, inner_optim_slots=in_s, ef_residuals_slots=ef_s, config=DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2).to_dict())
        ckpt0_dir, ckpt1_dir = tmp_path / "ckpt0", tmp_path / "ckpt1"
        gen_m, _ = save_four_slot_checkpoint(checkpoint_dir=ckpt0_dir, project_record=proj1, experiment_record=exp1, dataset_manifests=[ds1], seed_32b=p1_seed, created_at_micros=BASE_US + 30_000, checkpoint_seq=0, global_step=0, outer_round=0, tokens_consumed=0, dataset_manifest_blake3=ds1_b3, metrics={"train_loss": 3.45, "val_loss": 3.48, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds1_b3, 0, 0), rng_state={"seed_base": 42}, trainer_state={"global_step": 0, "outer_round": 0}, **cc)
        ckpt1_m, _ = save_four_slot_checkpoint(checkpoint_dir=ckpt1_dir, project_record=proj1, experiment_record=exp1, dataset_manifests=[ds1], parent_checkpoint_record=gen_m, seed_32b=p1_seed, created_at_micros=BASE_US + 40_000, checkpoint_seq=1, global_step=2, outer_round=1, tokens_consumed=64, dataset_manifest_blake3=ds1_b3, metrics={"train_loss": 3.12, "val_loss": 3.15, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds1_b3, 2, 64), rng_state={"seed_base": 43}, trainer_state={"global_step": 2, "outer_round": 1}, **cc)
        desc_p, tor_p, iname_ref, bep19_log = tmp_path / "c1.desc.json", tmp_path / "c1.torrent", [ckpt1_dir.name], []
        bep19_srv, bep19_th, mirror_url = start_tls_bep19_mirror(ckpt1_dir, iname_ref, pki["srv_cert"], pki["srv_key"], req_log=bep19_log); bep19_srvs.append((bep19_srv, bep19_th))
        _run_ok([str(ck_p2p), "p2p", "pack", str(ckpt1_dir), "--piece-length", "16384", "--mirror", mirror_url, "--out", str(desc_p), "--torrent-out", str(tor_p)])
        iname_ref[0] = json.loads(desc_p.read_text(encoding="utf-8"))["info_name"]
        bep52_srv, bep52_stop, bep52_th, bep52_port = start_bep52_seeder(ckpt1_dir, ckpt1_m); bep52_srvs.append((bep52_srv, bep52_stop, bep52_th))
        # 5-6. Out-of-order HTTPS PUT publication + stateful Node indexer crawl across both homeservers
        for r in (ckpt1_m, gen_m, exp1, ds1, proj1): https_put_record(hs1_url, r["signature"]["canonical_storage_path"], canonicalize_jcs(r), ca_cert=hs_ca)
        indexer = _NodeIndexerSession(hs_ca)
        crawl1 = indexer.crawl([{"key": "hs1", "baseUrl": hs1_url, "afterCursor": 0}, {"key": "hs2", "baseUrl": hs2_url, "afterCursor": 0}], NOW_US)
        ckpt1_uri = f"pubky://{p1_pk}{ckpt1_m['signature']['canonical_storage_path']}"
        assert crawl1["socialIgnored"] == 2 and crawl1["follows"] == 2 and crawl1["replayedAccepted"] >= 2 and crawl1["pendingRemaining"] == 0 and crawl1["rejected"] == 0 and ckpt1_uri in crawl1["recordUris"]
        # 7. Rust ck-p2p rustls fetch (HTTP 206 Range) + 3 ck-dht nodes + live BEP 52 TCP peer + checkpoint load
        fetch_r = _run_ok([str(ck_p2p), "p2p", "fetch", str(desc_p), "--torrent", str(tor_p), "--store", str(tmp_path / "p3s"), "--transport", "https", "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"]), "--expect-bundle", ckpt1_m["bundle_merkle_blake3"], "--expect-torrent-sha256", hashlib.sha256(tor_p.read_bytes()).hexdigest()])
        assert "VERIFIED:" in fetch_r.stdout and sum(1 for r in bep19_log if r["status"] == 206 and r["range"] and r["content_range"]) >= 3
        vdir = Path(fetch_r.stdout.strip().split("VERIFIED:", 1)[1].strip().splitlines()[0])
        assert (vdir.parent / f"{vdir.name}.verified.json").is_file() and not (vdir / "verified.json").exists()
        reg_p = tmp_path / "reg.json"
        _run_ok([str(ck_p2p), "seed", "add", str(desc_p), "--verified-dir", str(vdir), "--registry", str(reg_p), "--port", str(bep52_port), "--allow-seeding", "--ack-ip-exposure"])
        p_d1, p_d2, p_d3 = _free_udp_port(), _free_udp_port(), _free_udp_port()
        for bp, boot in ((p_d1, None), (p_d2, f"127.0.0.1:{p_d1}")):
            dht_procs.append(subprocess.Popen([str(ck_p2p), "seed", "run", "--registry", str(reg_p), "--allow-seeding", "--ack-ip-exposure", "--serve-dht", "--allow-private-mirror", "--bind", f"127.0.0.1:{bp}", "--announce-interval-secs", "1", "--duration-secs", "8"] + (["--dht-bootstrap", boot] if boot else []), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        time.sleep(0.4)
        d3_r = _run_ok([str(ck_p2p), "seed", "run", "--registry", str(reg_p), "--allow-seeding", "--ack-ip-exposure", "--serve-dht", "--allow-private-mirror", "--bind", f"127.0.0.1:{p_d3}", "--dht-bootstrap", f"127.0.0.1:{p_d1},127.0.0.1:{p_d2}", "--max-cycles", "1"])
        assert len(json.loads(d3_r.stdout)[0]["announced"]) >= 1
        bt_ok, bt_bytes = _verify_bep52_peer(f"127.0.0.1:{bep52_port}", ckpt1_m, allow_loopback=True, timeout_sec=5.0); assert bt_ok and bt_bytes > 0
        p3_https_dir, p3_bep52_dir = vdir, tmp_path / "p3_bep52"
        assert download_bep52_bundle(f"127.0.0.1:{bep52_port}", ckpt1_m, p3_bep52_dir) == bt_bytes
        loaded = load_and_verify_checkpoint(p3_https_dir, ckpt1_m, expected_project_blake3=proj1_b3)
        assert loaded["publisher_authorized"] is True and loaded["trainer_state"]["outer_round"] == 1 and all(loaded["stages"].values())
        # 8. Real containers/ck-verifier/emit_verdict.py subprocess + secret-stripped candidate + host pure-CPU oracle
        odir, vkd, vod = tmp_path / "oracle", tmp_path / "vkey", tmp_path / "vout"
        (odir / "maintenance").mkdir(parents=True); vkd.mkdir(mode=0o700); vod.mkdir(mode=0o700); stdout_p = b"CK_3PARTY_ORACLE_PASS\n"
        (odir / "pure_cpu_oracle.json").write_text(json.dumps({"schema_version": 1, "task_id": "3party-ckpt-verify", "expected_exit_code": 0, "assertions_run": 3, "expected_stdout_sha256": hashlib.sha256(stdout_p).hexdigest()}), encoding="utf-8")
        assert evaluate_pure_cpu_host_oracle(oracle_dir=odir, task_id="3party-ckpt-verify", cand_rc=0, stdout_bytes=stdout_p, stderr_bytes=b"") == (True, 3)
        sec_h, non_h, psha = "1a" * 32, "2b" * 32, hashlib.sha256(canonicalize_jcs(ckpt1_m)).hexdigest()
        vkf, vof, fvof = vkd / "verdict.key", vod / "verdict.json", vod / "verdict_fail.json"
        vkf.write_text(sec_h + "\n", encoding="utf-8"); os.chmod(vkf, 0o600)
        (odir / "verifier_assertions.json").write_text(json.dumps({"schema_version": 1, "task_id": "3party-ckpt-verify", "expected_exit_code": 0, "assertions_run": 3, "required_files": ["pure_cpu_oracle.json"], "verify_script": "maintenance/verify_ckpt.py"}), encoding="utf-8")
        (odir / "maintenance" / "verify_ckpt.py").write_text("import json,os,sys\nok=('CK_VERDICT_KEY_FILE' not in os.environ) and ('CK_VERDICT_FILE' not in os.environ) and os.environ.get('CK_CANDIDATE_RC')=='0'\nprint(json.dumps({'passed':ok,'assertions_run':3}));sys.exit(0 if ok else 1)\n", encoding="utf-8")
        cand_r = _run_ok([sys.executable, "-c", "import os,sys;assert 'CK_VERDICT_KEY_FILE' not in os.environ;sys.stdout.write('CK_3PARTY_ORACLE_PASS\\n')"], env={k: v for k, v in os.environ.items() if k not in {"CK_VERDICT_KEY_FILE", "CK_VERDICT_FILE"}})
        for rc, outf, exp_r in ((cand_r.returncode, vof, (True, 3, None)), (1, fvof, (False, 3, "verifier_verdict_failed"))):
            _run_ok([sys.executable, str(EMIT_VERDICT_SCRIPT), "--evaluate", "--oracle-dir", str(odir), "--candidate-rc", str(rc), "--task-id", "3party-ckpt-verify", "--run-nonce", non_h, "--candidate-digest", psha, "--key-file", str(vkf), "--out-file", str(outf)])
            rd = _run_ok([sys.executable, str(EMIT_VERDICT_SCRIPT), "--read", "--out-file", str(outf)])
            assert verify_authenticated_verdict(json.loads(rd.stdout), "3party-ckpt-verify", sec_h, expected_run_nonce=non_h, expected_candidate_patch_sha256=psha) == exp_r
        # 9. Sever HS1, publish ForkRecord + coordinator-signed checkpoint + separate BEP52/HTTPS downloads + attestations on HS2
        if hs1 is not None: hs1.stop()
        (proj2, proj2_uri, proj2_b3), (ds2, ds2_uri, ds2_b3), (exp2, exp2_uri, exp2_b3) = _make_lineage(p2_seed, "ck-3party-fork", BASE_US + 100_000, coordinator_pubkey=coord2_pk)
        fckpt_dir, fckpt_https_dir, fckpt_bep52_dir = tmp_path / "fckpt", tmp_path / "fckpt_https", tmp_path / "fckpt_bep52"
        fckpt, _ = save_four_slot_checkpoint(checkpoint_dir=fckpt_dir, project_record=proj2, experiment_record=exp2, dataset_manifests=[ds2], parent_checkpoint_record=ckpt1_m, allow_cross_project_fork_anchor=True, parent_project_record=proj1, parent_experiment_record=exp1, seed_32b=coord2_seed, created_at_micros=BASE_US + 130_000, checkpoint_seq=1, global_step=4, outer_round=2, tokens_consumed=128, dataset_manifest_blake3=ds2_b3, metrics={"train_loss": 2.98, "val_loss": 3.01, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds2_b3, 4, 128), rng_state={"seed_base": 44}, trainer_state={"global_step": 4, "outer_round": 2}, **cc)
        fdesc_p, ftor_p, fname_ref = tmp_path / "f.desc.json", tmp_path / "f.torrent", [fckpt_dir.name]
        fb19_s, fb19_t, f_murl = start_tls_bep19_mirror(fckpt_dir, fname_ref, pki["srv_cert"], pki["srv_key"]); bep19_srvs.append((fb19_s, fb19_t))
        _run_ok([str(ck_p2p), "p2p", "pack", str(fckpt_dir), "--piece-length", "16384", "--mirror", f_murl, "--out", str(fdesc_p), "--torrent-out", str(ftor_p)])
        fname_ref[0] = json.loads(fdesc_p.read_text(encoding="utf-8"))["info_name"]
        fvdir = Path(_run_ok([str(ck_p2p), "p2p", "fetch", str(fdesc_p), "--torrent", str(ftor_p), "--store", str(tmp_path / "f_st"), "--transport", "https", "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"]), "--expect-bundle", fckpt["bundle_merkle_blake3"], "--expect-torrent-sha256", hashlib.sha256(ftor_p.read_bytes()).hexdigest()]).stdout.strip().split("VERIFIED:", 1)[1].strip().splitlines()[0])
        assert (fvdir.parent / f"{fvdir.name}.verified.json").is_file() and not (fvdir / "verified.json").exists()
        fckpt_https_dir = fvdir
        fb52_s, fb52_st, fb52_t, fb52_p = start_bep52_seeder(fckpt_dir, fckpt); bep52_srvs.append((fb52_s, fb52_st, fb52_t))
        assert download_bep52_bundle(f"127.0.0.1:{fb52_p}", fckpt, fckpt_bep52_dir) > 0
        fckpt_uri, fckpt_b3, ckpt1_b3 = f"pubky://{coord2_pk}{fckpt['signature']['canonical_storage_path']}", blake3.blake3(canonicalize_jcs(fckpt)).hexdigest(), blake3.blake3(canonicalize_jcs(ckpt1_m)).hexdigest()
        fid = crockford_encode_timestamp_id(BASE_US + 140_000); fpath = build_fork_path("ck-3party-main", fid); furi = f"pubky://{p2_pk}{fpath}"
        frec = sign_public_record({"schema_version": "common-knowledge.fork.v1", "timestamp_id": fid, "fork_lineage": [], "parent_project_slug": "ck-3party-main", "parent_project_uri": proj1_uri, "parent_project_blake3": proj1_b3, "parent_experiment_uri": exp1_uri, "parent_experiment_blake3": exp1_b3, "parent_checkpoint_uri": ckpt1_uri, "parent_checkpoint_blake3": ckpt1_b3, "parent_bundle_merkle_blake3": ckpt1_m["bundle_merkle_blake3"], "parent_global_step": 2, "new_project_uri": proj2_uri, "new_project_blake3": proj2_b3, "new_experiment_uri": exp2_uri, "new_experiment_blake3": exp2_b3, "new_checkpoint_uri": fckpt_uri, "new_checkpoint_blake3": fckpt_b3, "created_at": BASE_US + 140_000, "author_pubkey": p2_pk, "license_spdx": "Apache-2.0", "reason_code": "infrastructure_outage", "rationale": "HS1 severed; resumed from BEP 52 + HTTPS.", "inherited_checkpoint_locators": ckpt1_m["bundle_locators"], "sponsorship": _sponsorship(p2_pk)}, fpath, p2_seed)
        for r in (proj2, ds2, exp2, fckpt, frec): https_put_record(hs2_url, r["signature"]["canonical_storage_path"], canonicalize_jcs(r), owner_pubkey=r["author_pubkey"], ca_cert=hs_ca)
        loss_s, att_recs, att_uris = [round(2.98 - 0.005 * j, 6) for j in range(20)], [], []
        def _mk_att(vseed: bytes, ts: int, tgt_uri: str = fckpt_uri) -> tuple[dict[str, Any], str]:
            vpk, aid, db = pubkey_z32_from_seed(vseed), crockford_encode_timestamp_id(ts), day_bucket(ts); ap = build_attestation_path("ck-3party-fork", ts, aid)
            return sign_public_record({"schema_version": "common-knowledge.attestation.v1", "timestamp_id": aid, "day_bucket": db, "project_slug": "ck-3party-fork", "project_uri": proj2_uri, "target_uri": tgt_uri, "target_record_blake3": fckpt_b3, "target_bundle_merkle_blake3": fckpt["bundle_merkle_blake3"], "created_at": ts, "author_pubkey": vpk, "verdict": "pass", "failure_reasons": [],
                "checks": {"bundle_hashes_verified": True, "publisher_authorized": True, "sbom_verified": True, "spdx_transitive_clean": True, "state_roles_complete": True, "zero_pickle_verified": True, "locators_verified": [{"scheme": "btih-v2", "reachable": True, "bytes_verified": bt_bytes, "observed_peer_count": 1}, {"scheme": "https", "reachable": True, "bytes_verified": bt_bytes, "observed_mirror_count": 1}], "continuation_test": {"executed": True, "passed": True, "test_profile": "launch_gate", "hardware_parity_profile": "heterogeneous_accel", "hardware_profile": "Pure CPU Host Oracle", "resumed_steps": 20, "reported_loss": 2.98, "reproduced_loss": 2.98, "step1_abs_loss_delta": 0.0, "step1_rel_loss_delta": 0.0, "mean_abs_loss_delta": 0.0, "mean_rel_loss_delta": 0.0, "max_abs_loss_delta": 0.0, "max_rel_loss_delta": 0.0}}}, ap, vseed), f"pubky://{vpk}{ap}"
        for i, vseed in enumerate((v1_seed, v2_seed)):
            att, auri = _mk_att(vseed, BASE_US + 150_000 + i * 1_000)
            https_put_record(hs2_url, att["signature"]["canonical_storage_path"], canonicalize_jcs(att), owner_pubkey=att["author_pubkey"], ca_cert=hs_ca); att_recs.append(att); att_uris.append(auri)
        att_v3, uri_v3 = _mk_att(v3_seed, BASE_US + 152_000); att_v2_baduri, uri_v2_baduri = _mk_att(v2_seed, BASE_US + 153_000, tgt_uri=ckpt1_uri); att_coord2, uri_coord2 = _mk_att(coord2_seed, BASE_US + 154_000)
        crawl2 = indexer.crawl([{"key": "hs2", "baseUrl": hs2_url, "afterCursor": int(crawl1["cursors"]["hs2"])}], NOW_US)
        assert crawl2["rejected"] == 0 and fckpt_uri in crawl2["recordUris"] and all(u in crawl2["recordUris"] for u in att_uris), crawl2["errors"]
        # 10. Unified PKARR+WoT distinct-domain quorum (with P1/P2/P3 negative regressions) -> CredibleExitFsm::tick -> sticky :rwe seal
        fsm_d = tmp_path / "fsm"; fsm_d.mkdir(); id_sf = fsm_d / "id.secret"; id_sf.write_text(("77" * 32) + "\n", encoding="utf-8"); os.chmod(id_sf, 0o600)
        st_path, sbin, ctr_f = "/priv/common-knowledge/v1/state/ck-3party-main.json", fsm_d / "state.bin", fsm_d / "nonce.ctr"
        mk_st = lambda seq, st, tgt, dev, prev=None: {"schema_version": "common-knowledge.priv.fsm_state.v1", "device_id": dev, "project_slug": "ck-3party-main", "project_uri": proj1_uri, "experiment_uri": exp1_uri, "state_seq": seq, "prev_state_blake3": prev, "updated_at": NOW_US + seq, "fsm_state": st, "hard_violation_locked": False, "hard_violation_evidence_blake3": None, "local_connectivity": "ONLINE", "local_checkpoint_seq": 1, "local_step": 2, "last_verified_checkpoint_uri": ckpt1_uri, "last_verified_checkpoint_blake3": ckpt1_b3, "last_verified_bundle_merkle_blake3": ckpt1_m["bundle_merkle_blake3"], "warning_deadline_unix_ms": None, "pause_started_unix_ms": (NOW_US // 1_000) if st == "PAUSED" else None, "allowance_end_deadline_unix_ms": None, "healthy_since_unix_ms": None, "fork_target_uri": tgt, "nonce_write_counter": seq}
        inh_bt, inh_hu = _loc_pair(ckpt1_m); new_bt, new_hu = _loc_pair(fckpt)
        assert p3_bep52_dir != p3_https_dir and fckpt_bep52_dir != fckpt_https_dir
        base_q = {"state": mk_st(1, "PAUSED", None, "1111111111111111"), "now_unix_us": NOW_US + 1_000_000, "min_score": 3, "min_distinct_domains": 2, "parent": {"project": proj1, "experiment": exp1, "checkpoint": ckpt1_m}, "next": {"project": proj2, "experiment": exp2, "checkpoint": fckpt}, "fork_record": frec, "fork_fetched_uri": furi, "inherited_retrieval": {"bep52_infohash_v2": inh_bt, "bep52_dir": str(p3_bep52_dir), "https_url": inh_hu, "https_dir": str(p3_https_dir)}, "new_retrieval": {"bep52_infohash_v2": new_bt, "bep52_dir": str(fckpt_bep52_dir), "https_url": new_hu, "https_dir": str(fckpt_https_dir)}, "wot": {"local_pubkey": local_pk, "hop1_follows": [v1_pk], "hop2_edges": [_sign_wot_edge(v1_seed, pk) for pk in (v2_pk, v3_pk, coord2_pk)], "muted": []}}
        mk_e = lambda rec, u, sd, dom, lp=loss_s: {"record": rec, "fetched_uri": u, **_make_pkarr_proof(sd, dom, NOW_US), "loss_ref": loss_s, "loss_repro": lp}
        e_v1_h1, e_v3_h1 = mk_e(att_recs[0], att_uris[0], v1_seed, "hs1.interop-nodes.org"), mk_e(att_v3, uri_v3, v3_seed, "hs1.interop-nodes.org")
        for lbl, payload in (
            ("sybil", {**base_q, "endorsements": [e_v1_h1, mk_e(att_recs[1], att_uris[1], v2_seed, "hs1.interop-nodes.org")]}),
            ("misbound_uri", {**base_q, "endorsements": [e_v1_h1, e_v3_h1, mk_e(att_v2_baduri, uri_v2_baduri, v2_seed, "hs2.interop-nodes.org")]}),
            ("coord_domain", {**base_q, "endorsements": [e_v1_h1, e_v3_h1, mk_e(att_coord2, uri_coord2, coord2_seed, "hs2.interop-nodes.org")]}),
            ("overflow", {**base_q, "min_score": 4_294_967_296, "endorsements": [e_v1_h1, mk_e(att_recs[1], att_uris[1], v2_seed, "hs2.interop-nodes.org")]}),
            ("bad_loss", {**base_q, "endorsements": [e_v1_h1, mk_e(att_recs[1], att_uris[1], v2_seed, "hs2.interop-nodes.org", lp=[*loss_s, "bad"])]}),
        ):
            qf = fsm_d / f"q_{lbl}.json"; qf.write_text(json.dumps(payload), encoding="utf-8")
            assert subprocess.run([str(ck_fsm), "fsm", "evaluate-fork-quorum", str(qf)], capture_output=True, text=True).returncode != 0, lbl
        q_ok_f = fsm_d / "q_ok.json"; q_ok_f.write_text(json.dumps({**base_q, "endorsements": [e_v1_h1, mk_e(att_recs[1], att_uris[1], v2_seed, "hs2.interop-nodes.org")]}), encoding="utf-8")
        derived = json.loads(_run_ok([str(ck_fsm), "fsm", "evaluate-fork-quorum", str(q_ok_f)]).stdout)
        assert derived["fsm_state"] == "FORKED" and derived["fork_target_uri"] == furi and derived["state_seq"] == 2
        st2_f = fsm_d / "st2.json"; st2_raw = canonicalize_jcs(derived); st2_f.write_bytes(st2_raw); st2_b3 = blake3.blake3(st2_raw).hexdigest()
        seal = lambda pf: subprocess.run([str(ck_fsm), "fsm", "seal", str(pf), "--out", str(sbin), "--owner", local_pk, "--path", st_path, "--counter-file", str(ctr_f), "--secret-file", str(id_sf)], capture_output=True, text=True)
        _run_ok([str(ck_fsm), "fsm", "validate-state", str(st2_f)]); assert "SEALED:" in seal(st2_f).stdout
        hijack_uri = f"pubky://{p1_pk}{build_fork_path('ck-3party-main', crockford_encode_timestamp_id(BASE_US + 999_000))}"
        for lbl, stn, tgt in (("rb", "HEALTHY", None), ("rt", "FORKED", hijack_uri)):
            pf = fsm_d / f"st3_{lbl}.json"; pf.write_bytes(canonicalize_jcs(mk_st(3, stn, tgt, "2222222222222222", st2_b3)))
            rb = seal(pf); assert rb.returncode != 0 and "rollback" in rb.stderr.lower(), rb.stderr
        st3_f = fsm_d / "st3_ok.json"; st3_f.write_bytes(canonicalize_jcs(mk_st(3, "FORKED", furi, "2222222222222222", st2_b3)))
        assert seal(st3_f).returncode == 0
        opened = json.loads(_run_ok([str(ck_fsm), "fsm", "open", str(sbin), "--owner", local_pk, "--path", st_path, "--secret-file", str(id_sf)]).stdout)
        assert opened["fsm_state"] == "FORKED" and opened["fork_target_uri"] == furi and opened["state_seq"] == 3
    finally:
        if indexer is not None: indexer.close()
        for p in (coord_proc, *w_procs, *dht_procs): _stop_proc(p)
        for srv, stp, th in bep52_srvs: stp.set(); srv.close(); th.join(timeout=2.0)
        for srv, th in bep19_srvs: srv.shutdown(); srv.server_close(); th.join(timeout=2.0)
        for h in (hs1, hs2):
            if h is not None:
                try: h.stop()
                except Exception: pass
def test_three_party_fails_closed_on_tampered_etag_and_forged_verdict(tmp_path: Path) -> None:
    _node_bin()
    pki, seed = build_ephemeral_pki(tmp_path / "pki_neg"), bytes([0x66] * 32)
    hs = PubkyTestHomeserver(pubkey_z32_from_seed(seed), pki["srv_cert"], pki["srv_key"])
    try:
        (proj, _, _), _, _ = _make_lineage(seed, "ck-tamper-check", BASE_US)
        hs.put_bytes(proj["signature"]["canonical_storage_path"], canonicalize_jcs(proj), override_etag=quoted_blake3_etag(b"forged-bytes"))
        sess = _NodeIndexerSession(pki["ca_cert"])
        try: res = sess.crawl([{"key": "hs_neg", "baseUrl": hs.base_url, "afterCursor": 0}], NOW_US)
        finally: sess.close()
        assert res["applied"] == 0 and res["rejected"] == 1
    finally: hs.stop()
    sec_h, non_h, psha = "ab" * 32, "cd" * 32, "ef" * 32
    good_mac = compute_verdict_hmac(sec_h, task_id="t1", passed=True, assertions_run=2, run_nonce=non_h, candidate_patch_sha256=psha)
    bad = {"ck_verifier_v1": True, "task_id": "t1", "passed": True, "assertions_run": 2, "run_nonce": non_h, "candidate_patch_sha256": psha, "verdict_hmac": "00" * 32}
    assert verify_authenticated_verdict(bad, "t1", sec_h, expected_run_nonce=non_h, expected_candidate_patch_sha256=psha)[0] is False
    assert verify_authenticated_verdict(dict(bad, verdict_hmac=good_mac), "t1", sec_h, expected_run_nonce="11" * 32, expected_candidate_patch_sha256=psha)[0] is False
