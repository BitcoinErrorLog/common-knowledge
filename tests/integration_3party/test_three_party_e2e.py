# SPDX-License-Identifier: Apache-2.0
"""Repeatable zero-mock 3-party integration suite (2 TLS homeservers + 3 ck-dht nodes + mTLS DiLoCo daemons + Node indexer + Rust ck-p2p/ck-fsm + HMAC verifier)."""

from __future__ import annotations

import dataclasses, hashlib, json, os, shutil, socket, struct, subprocess, sys, time
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.crypto import derive_paykit_app_id, z32_decode
from ck_core.jcs import canonicalize_jcs
from ck_core.paths import (
    build_attestation_path, build_dataset_path, build_experiment_path, build_fork_path, build_project_path,
    compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn, day_bucket,
)
from ck_diloco.checkpoint import load_and_verify_checkpoint, save_four_slot_checkpoint
from ck_diloco.parity import _verify_bep52_peer
from ck_diloco.records import build_canonical_locators, crockford_encode_timestamp_id, file_digests, pubkey_z32_from_seed, sign_public_record
from ck_diloco.runner import DiLoCoConfig, init_micro_model_weights
from ck_eval.sandbox import compute_verdict_hmac, evaluate_pure_cpu_host_oracle, verify_authenticated_verdict
from tests.integration_3party.homeserver import (
    PubkyTestHomeserver, build_ephemeral_pki, optional_external_homeserver_urls,
    quoted_blake3_etag, start_bep52_seeder, start_tls_bep19_mirror,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
COMMIT_40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
BASE_US, NOW_US = 1_797_768_000_000_000, 1_797_768_600_000_000


def _rust_bin(name: str) -> Path:
    tdir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    for sub in ("debug", "release"):
        c = tdir / sub / name
        if c.is_file(): return c
    pytest.fail(f"missing Rust binary {name} under {tdir}")


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0)); return int(s.getsockname()[1])


def _write_tok16(path: Path, n_tokens: int = 8192, salt: int = 1) -> Path:
    path.write_bytes(struct.pack(f"<{n_tokens}H", *(((i * 13 + (i // 16) * 5 + salt) % 32) for i in range(n_tokens))))
    return path


def _cursor(ds_b3: str, step: int, tokens: int) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0", "dataset_manifest_blake3": ds_b3, "permutation_seed": 34521,
        "global_step": step, "global_tokens_consumed": tokens, "global_batch_tokens": 384, "shard_index": 0, "byte_offset": tokens * 2,
        "worker_slot_cursors": [
            {"slot_index": i, "shard_index": 0, "token_offset": tokens // 4, "microbatches_assigned": 8,
             "rng_state_blake3": blake3.blake3(f"slot-{i}-{step}".encode()).hexdigest()}
            for i in range(4)
        ],
    }


def _sponsorship(pk: str) -> dict[str, Any]:
    return {
        "paykit_version": "0.2", "network_profile": "phase_0_staging", "network_mode": "regtest",
        "payee_pubkey": pk, "required_app_id": derive_paykit_app_id(z32_decode(pk, 32)),
        "accepted_endpoint_identifiers": ["btc-regtest-p2tr", "btc-lightning-bolt12"],
        "allowance_policy_hint": {
            "pause_on_non_healthy": True, "suggested_per_payment_amount": {"asset": "btc", "value": "0.00025"},
            "suggested_period": "weekly", "suggested_period_cap_amount": {"asset": "btc", "value": "0.001"},
        },
    }


def _credible_exit_base() -> dict[str, Any]:
    return {
        "checkpoint_cadence_sec": 3600, "grace_window_sec": 1800, "hardware_parity_profile": "heterogeneous_accel",
        "max_20step_max_abs_loss_delta": 0.04, "max_20step_max_rel_loss_delta": 0.01,
        "max_20step_mean_abs_loss_delta": 0.02, "max_20step_mean_rel_loss_delta": 0.005,
        "max_manifest_staleness_sec": 3600, "max_step1_abs_loss_delta": 0.01,
        "max_step1_rel_loss_delta": 0.002, "min_independent_mirrors_k": 3, "min_wot_attestations_m": 2,
    }


def _make_project(seed: bytes, slug: str, created_at: int) -> tuple[dict[str, Any], str, str]:
    pk, path = pubkey_z32_from_seed(seed), build_project_path(slug)
    rec = sign_public_record({
        "schema_version": "common-knowledge.project.v1", "project_slug": slug, "name": f"3-Party {slug}",
        "description": "Zero-mock 3-party integration project", "created_at": created_at, "updated_at": created_at, "author_pubkey": pk,
        "code_repository": {"url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0"},
        "license_policy": {
            "first_party_code_and_weights_spdx": "Apache-2.0", "third_party_code_spdx": ["Apache-2.0", "MIT", "BSD-3-Clause"],
            "dataset_and_base_weights_spdx": ["Apache-2.0", "CC0-1.0"], "allow_non_commercial": False, "allow_pickle": False, "ring3_accel_plugin_isolated": True,
        },
        "credible_exit_defaults": _credible_exit_base(), "sponsorship": _sponsorship(pk),
    }, path, seed)
    return rec, f"pubky://{pk}{path}", blake3.blake3(canonicalize_jcs(rec)).hexdigest()


def _make_dataset(seed: bytes, slug: str, created_at: int) -> tuple[dict[str, Any], str, str]:
    pk, tname = pubkey_z32_from_seed(seed), f"{slug}-ds"
    dig = file_digests(b"ck-3party-shard-0000", piece_length=16_384)
    tok_dig = file_digests(b'{"vocab_size":32}', piece_length=16_384)
    attr_dig = file_digests(b'{"source":"ck-3party"}\n', piece_length=16_384)
    shards = [{
        "shard_index": 0, "relative_path": "pool1/shard_00000.tok16", "format": "tok16", "record_count": 1, "token_count": 16, **dig,
        "provenance": {"source_name": "ck-3party", "source_url": "https://data.example.org/ck/3party", "snapshot_identifier": "snap-1",
                       "license_spdx": "CC0-1.0", "public_domain_provenance": "cc0_dedication", "affirmative_per_doc_verified": True, "pii_scrubbed": True},
        "locators": build_canonical_locators(torrent_name=tname, infohash_v2="a" * 64, https_url=f"https://mirror.example.org/ck/{tname}/pool1/shard_00000.tok16",
                                             piece_length=16_384, is_multi_file=True, mirror_operator=pk, web_seed_base="https://mirror.example.org/ck/"),
    }]
    merkle = compute_bundle_merkle_blake3(shards)
    ds_id = compute_dataset_id(pk, slug, merkle)
    ds_path = build_dataset_path(slug, ds_id)
    rec = sign_public_record({
        "schema_version": "common-knowledge.dataset.v1", "dataset_id": ds_id, "project_slug": slug,
        "dataset_urn": compute_dataset_urn(pk, slug, ds_id), "name": f"{slug}-corpus", "created_at": created_at,
        "author_pubkey": pk, "aggregate_license_spdx": "CC0-1.0", "allow_non_commercial": False,
        "tokenizer": {"name": "ck-bpe-32", "format": "json", "vocab_size": 32, "license_spdx": "Apache-2.0", **tok_dig,
                      "locators": build_canonical_locators(torrent_name="tokenizer.json", infohash_v2="b" * 64, https_url=f"https://mirror.example.org/ck/{tname}/tokenizer.json",
                                                           piece_length=16_384, is_multi_file=False, single_file_pieces_root=tok_dig["pieces_root"], mirror_operator=pk)},
        "deterministic_order": {"permutation_algorithm": "feistel_blake3_v1", "permutation_seed": 34521, "packing_mode": "concat_eos", "sequence_length": 16},
        "total_shards": 1, "total_tokens": 16, "total_bytes": dig["byte_length"], "shards_merkle_blake3": merkle,
        "attribution_notice_file": {"relative_path": "meta/ATTRIBUTIONS.jsonl", "format": "jsonl", **attr_dig}, "shards": shards,
    }, ds_path, seed)
    return rec, f"pubky://{pk}{ds_path}", blake3.blake3(canonicalize_jcs(rec)).hexdigest()


def _make_experiment(seed: bytes, proj: dict[str, Any], proj_uri: str, proj_b3: str, ds: dict[str, Any], ds_uri: str, ds_b3: str, created_at: int) -> tuple[dict[str, Any], str, str]:
    pk, exp_id, slug = pubkey_z32_from_seed(seed), crockford_encode_timestamp_id(created_at), str(proj["project_slug"])
    path, ds_dig = build_experiment_path(slug, exp_id), file_digests(canonicalize_jcs(ds), piece_length=16_384)
    rec = sign_public_record({
        "schema_version": "common-knowledge.experiment.v1", "experiment_id": exp_id, "project_slug": slug, "name": f"{slug}-exp",
        "project_uri": proj_uri, "project_record_blake3": proj_b3, "created_at": created_at,
        "author_pubkey": pk, "coordinator_pubkey": pk, "training_mode": "sparseloco", "license_spdx": "Apache-2.0",
        "code_pin": {
            "repository_url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40,
            "first_party_license_spdx": "Apache-2.0", "lockfile_blake3": "c" * 64, "sbom_blake3": "e" * 64, "sbom_format": "cyclonedx-1.6-json",
            "source_bundle_locators": build_canonical_locators(torrent_name=f"{slug}-src", infohash_v2="d" * 64, https_url=f"https://mirror.example.org/ck/{slug}-src/",
                                                               piece_length=16_384, is_multi_file=True, mirror_operator=pk, web_seed_base="https://mirror.example.org/ck/"),
        },
        "dataset_manifest_ref": {
            "manifest_uri": ds_uri, "dataset_urn": ds["dataset_urn"], "record_blake3": ds_b3,
            "sha256": ds_dig["sha256"], "blake3": ds_dig["blake3"], "byte_length": ds_dig["byte_length"],
            "locators": build_canonical_locators(torrent_name=f"{ds['dataset_id']}.json", infohash_v2="a" * 64,
                                                 https_url=f"https://mirror.example.org/ck/datasets/{ds['dataset_id']}.json",
                                                 piece_length=16_384, is_multi_file=False, single_file_pieces_root=ds_dig["pieces_root"], mirror_operator=pk),
        },
        "model_architecture": {"family": "olmicro-qk-norm", "parameter_count": 328, "vocab_size": 32, "context_length": 16,
                               "max_position_embeddings": 16, "dtype": "fp32", "base_model_license_spdx": "Apache-2.0"},
        "hyperparameters": {"compression": {"scheme": "sparseloco_topk", "topk_ratio": 0.25, "error_feedback": True},
                            "global_batch_tokens": 384, "inner_lr": 0.0003, "inner_optimizer": "adamw", "inner_steps_h": 2,
                            "logical_worker_slots": 4, "outer_lr": 0.7, "outer_momentum": 0.9, "outer_optimizer": "nesterov", "total_steps": 60},
        "credible_exit": {**_credible_exit_base(), "checkpoint_cadence_steps": 2,
                          "required_state_roles": ["model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals",
                                                   "data_stream_cursor", "rng_state", "source_file", "sbom_cyclonedx", "license_text", "attribution_notice", "records_bundle"]},
    }, path, seed)
    return rec, f"pubky://{pk}{path}", blake3.blake3(canonicalize_jcs(rec)).hexdigest()


class _NodeIndexerSession:
    """Persistent live Node 22 packages/ck-indexer process retaining domain state + cursors across partition."""

    def __init__(self, ca_pem: Path) -> None:
        script = r"""
import readline from "node:readline";
import { createCommonKnowledgeDomain, parseEventsStreamFrame, EventStreamCursorTracker, computeBlake3Etag } from "./packages/ck-indexer/src/index.mjs";
const domain = createCommonKnowledgeDomain(), state = domain.createEmptyState(), tracker = new EventStreamCursorTracker();
for await (const line of readline.createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line.trim()) continue;
  const cfg = JSON.parse(line);
  const results = { applied: 0, pending: 0, socialIgnored: 0, rejected: 0, errors: [], cursors: {}, recordUris: [], follows: 0 };
  for (const hs of cfg.homeservers) {
    const res = await fetch(`${hs.baseUrl}/events-stream?cursor=${hs.afterCursor ?? 0}&limit=200`);
    if (!res.ok) throw new Error(`events-stream HTTP ${res.status}`);
    for (const blk of (await res.text()).split("\n\n").map((b) => b.trim()).filter(Boolean)) {
      const parsed = parseEventsStreamFrame(blk);
      if (!parsed) continue;
      tracker.advance(hs.key, parsed);
      results.cursors[hs.key] = String(parsed.cursor);
      const objRes = await fetch(`${hs.baseUrl}${parsed.path}`);
      if (!objRes.ok) throw new Error(`GET ${parsed.path} HTTP ${objRes.status}`);
      const rawBytes = Buffer.from(await objRes.arrayBuffer()), etag = objRes.headers.get("etag");
      if (etag !== computeBlake3Etag(rawBytes)) { results.rejected += 1; continue; }
      try {
        const out = domain.reduce(state, {
          type: parsed.type, fetchedUri: parsed.uri, path: parsed.path, rawBytes,
          etag, contentHash: parsed.contentHash, cursor: parsed.cursor, homeserverKey: hs.key, nowUnixUs: cfg.nowUs,
        });
        if (out.action === "skipped_unrelated_social" || out.action === "skipped_non_collection_post") results.socialIgnored += 1;
        else if (out.action === "pending_parent") results.pending += 1;
        else if (out.accepted) results.applied += 1;
        else { results.rejected += 1; results.errors.push(String(out.action)); }
      } catch (err) { results.rejected += 1; results.errors.push(String(err?.message ?? err)); }
    }
  }
  results.recordUris = [...state.records.keys()].sort();
  results.follows = state.follows.size;
  results.pendingRemaining = state.pending.size;
  results.replayedAccepted = state.pendingStats.replayedAccepted;
  process.stdout.write(JSON.stringify(results) + "\n");
}
"""
        env = dict(os.environ, NODE_EXTRA_CA_CERTS=str(ca_pem))
        self._proc = subprocess.Popen(["node", "--input-type=module", "-e", script], cwd=str(REPO_ROOT), env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def crawl(self, hs_specs: list[dict[str, Any]], now_us: int) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps({"homeservers": hs_specs, "nowUs": now_us}) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise AssertionError(f"Node indexer exited unexpectedly: {self._proc.stderr.read() if self._proc.stderr else ''}")
        return json.loads(line)

    def close(self) -> None:
        if self._proc.stdin: self._proc.stdin.close()
        try: self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired: self._proc.kill()


def _run_node_indexer_crawl(ca_pem: Path, hs_specs: list[dict[str, Any]], now_us: int) -> dict[str, Any]:
    sess = _NodeIndexerSession(ca_pem)
    try: return sess.crawl(hs_specs, now_us)
    finally: sess.close()


def test_three_party_full_lifecycle_partition_and_sticky_fork_recovery(tmp_path: Path) -> None:
    ext1, ext2 = optional_external_homeserver_urls()
    assert (ext1 is None) == (ext2 is None), "Configure both or neither CK_3PARTY_HOMESERVER_*_URL"

    ck_p2p, ck_fsm, pki = _rust_bin("ck-p2p"), _rust_bin("ck-fsm"), build_ephemeral_pki(tmp_path / "pki")
    p1_seed, p2_seed, w0_seed, w1_seed, v1_seed, v2_seed = [bytes([b] * 32) for b in (0x11, 0x22, 0x31, 0x32, 0x51, 0x52)]
    p1_pk, p2_pk, w0_pk, w1_pk = [pubkey_z32_from_seed(s) for s in (p1_seed, p2_seed, w0_seed, w1_seed)]

    hs1 = PubkyTestHomeserver(p1_pk, pki["srv_cert"], pki["srv_key"], initial_cursor=10_000)
    hs2 = PubkyTestHomeserver(p2_pk, pki["srv_cert"], pki["srv_key"], initial_cursor=20_000)
    bep19_srv = bep19_th = bep52_srv = bep52_stop = bep52_th = indexer = None
    dht_procs: list[subprocess.Popen[str]] = []

    try:
        # 1. Party 1 & 2: Pubky Social follows + non-collection posts noise on both homeservers
        hs1.put_bytes(f"/pub/pubky.app/follows/{p2_pk}", json.dumps({"created_at": BASE_US}).encode("utf-8"))
        hs1.put_bytes("/pub/pubky.app/posts/003664POST001", json.dumps({"content": "social noise"}).encode("utf-8"))
        hs2.put_bytes(f"/pub/pubky.app/follows/{p1_pk}", json.dumps({"created_at": BASE_US}).encode("utf-8"))
        hs2.put_bytes("/pub/pubky.app/posts/003664POST002", json.dumps({"content": "non-collection post"}).encode("utf-8"))

        # 2. Party 1 & 2: Standalone mTLS + pinned-cert DiLoCo coordinator + 2 worker daemons (real outer sync round)
        s1, s2 = _write_tok16(tmp_path / "pool1.tok16", salt=1), _write_tok16(tmp_path / "pool2.tok16", salt=2)
        cfg_obj = dataclasses.replace(DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2), logical_worker_slots=2)
        cfg_path = tmp_path / "diloco_cfg.json"
        cfg_path.write_text(json.dumps(cfg_obj.to_dict()), encoding="utf-8")
        p1_seed_f, w0_seed_f, w1_seed_f = tmp_path / "p1.seed", tmp_path / "w0.seed", tmp_path / "w1.seed"
        for f, b in ((p1_seed_f, p1_seed), (w0_seed_f, w0_seed), (w1_seed_f, w1_seed)):
            f.write_text(b.hex(), encoding="utf-8"); os.chmod(f, 0o600)
        slot_signers_f, ready_f, coord_sum_f = tmp_path / "slots.json", tmp_path / "coord.ready.json", tmp_path / "coord.summary.json"
        slot_signers_f.write_text(json.dumps({"0": w0_pk, "1": w1_pk}), encoding="utf-8")

        proj1, proj1_uri, proj1_b3 = _make_project(p1_seed, "ck-3party-main", BASE_US)
        ds1, ds1_uri, ds1_b3 = _make_dataset(p1_seed, "ck-3party-main", BASE_US + 10_000)
        exp1, exp1_uri, exp1_b3 = _make_experiment(p1_seed, proj1, proj1_uri, proj1_b3, ds1, ds1_uri, ds1_b3, BASE_US + 20_000)

        py_env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "python"))
        coord_proc = subprocess.Popen([
            sys.executable, "-B", "-m", "ck_core.cli", "diloco", "coordinator",
            "--config-json", str(cfg_path), "--shard", str(s1), "--probe-shard", str(s2),
            "--coordinator-seed-file", str(p1_seed_f), "--slot-signers-json", str(slot_signers_f),
            "--tls-cert", str(pki["srv_cert"]), "--tls-key", str(pki["srv_key"]), "--tls-client-ca", str(pki["ca_cert"]),
            "--rounds", "1", "--min-workers", "2", "--dataset-manifest-blake3", ds1_b3, "--experiment-uri", exp1_uri,
            "--ready-file", str(ready_f), "--out-summary", str(coord_sum_f), "--linger-sec", "0.2",
        ], cwd=str(REPO_ROOT), env=py_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + 15.0
        while not ready_f.exists() and time.monotonic() < deadline:
            assert coord_proc.poll() is None, f"coordinator exited early: {coord_proc.stderr.read()}"
            time.sleep(0.05)
        ready = json.loads(ready_f.read_text(encoding="utf-8"))
        assert ready["server_cert_sha256"] == pki["srv_cert_sha256"]

        w_procs = [subprocess.Popen([
            sys.executable, "-B", "-m", "ck_core.cli", "diloco", "worker",
            "--config-json", str(cfg_path), "--shard", str(s1), "--slot-index", str(idx),
            "--worker-seed-file", str(sf), "--coordinator-url", ready["base_url"], "--coordinator-pubkey", p1_pk,
            "--tls-ca", str(pki["ca_cert"]), "--pinned-cert-sha256", pki["srv_cert_sha256"],
            "--tls-client-cert", str(pki["cli_cert"]), "--tls-client-key", str(pki["cli_key"]),
            "--rounds", "1", "--dataset-manifest-blake3", ds1_b3, "--experiment-uri", exp1_uri,
        ], cwd=str(REPO_ROOT), env=py_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for idx, sf in ((0, w0_seed_f), (1, w1_seed_f))]
        for wp in w_procs:
            w_out, w_err = wp.communicate(timeout=30); assert wp.returncode == 0, f"worker failed: {w_err}\n{w_out}"
        c_out, c_err = coord_proc.communicate(timeout=30); assert coord_proc.returncode == 0, f"coordinator failed: {c_err}\n{c_out}"
        coord_summary = json.loads(coord_sum_f.read_text(encoding="utf-8"))
        assert coord_summary["outer_round"] == 1 and coord_summary["quarantined"] is False

        # 3. Real signed 4-slot checkpoint bundle (seq=0 genesis + seq=1 round-1)
        w_init = init_micro_model_weights(cfg_obj.vocab_size, cfg_obj.d_model, init_seed=cfg_obj.init_seed)
        ef_slots = {i: {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items() if len(sh) == 2} for i in range(4)}
        inner_slots = {i: {"adamw.step": ([1], [1.0]), **{f"m.{k}": (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()},
                           **{f"v.{k}": (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()}} for i in range(4)}
        outer_opt = {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in w_init.items()}
        cfg_4slot = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2).to_dict()
        ckpt0_dir, ckpt1_dir = tmp_path / "ckpt0", tmp_path / "ckpt1"
        gen_manifest, _ = save_four_slot_checkpoint(
            checkpoint_dir=ckpt0_dir, project_record=proj1, experiment_record=exp1, dataset_manifests=[ds1],
            seed_32b=p1_seed, created_at_micros=BASE_US + 30_000, checkpoint_seq=0, global_step=0, outer_round=0, tokens_consumed=0,
            dataset_manifest_blake3=ds1_b3, code_commit_sha=COMMIT_40,
            metrics={"train_loss": 3.45, "val_loss": 3.48, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds1_b3, 0, 0),
            rng_state={"seed_base": 42}, model_weights=w_init, outer_opt_state=outer_opt,
            inner_optim_slots=inner_slots, ef_residuals_slots=ef_slots, trainer_state={"global_step": 0, "outer_round": 0}, config=cfg_4slot,
        )
        ckpt1_manifest, _ = save_four_slot_checkpoint(
            checkpoint_dir=ckpt1_dir, project_record=proj1, experiment_record=exp1, dataset_manifests=[ds1],
            parent_checkpoint_record=gen_manifest, seed_32b=p1_seed, created_at_micros=BASE_US + 40_000, checkpoint_seq=1, global_step=2, outer_round=1, tokens_consumed=64,
            dataset_manifest_blake3=ds1_b3, code_commit_sha=COMMIT_40,
            metrics={"train_loss": 3.12, "val_loss": 3.15, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds1_b3, 2, 64),
            rng_state={"seed_base": 43}, model_weights=w_init, outer_opt_state=outer_opt,
            inner_optim_slots=inner_slots, ef_residuals_slots=ef_slots, trainer_state={"global_step": 2, "outer_round": 1}, config=cfg_4slot,
        )

        # 4. Pack ckpt1 & serve via live TLS BEP 19 mirror + live BEP 52 TCP peer
        desc_path, tor_path, info_name_ref = tmp_path / "ckpt1.desc.json", tmp_path / "ckpt1.torrent", [ckpt1_dir.name]
        bep19_srv, bep19_th, mirror_url = start_tls_bep19_mirror(ckpt1_dir, info_name_ref, pki["srv_cert"], pki["srv_key"])
        pack_r = subprocess.run([str(ck_p2p), "p2p", "pack", str(ckpt1_dir), "--piece-length", "16384",
                                 "--mirror", mirror_url, "--out", str(desc_path), "--torrent-out", str(tor_path)], capture_output=True, text=True, check=False)
        assert pack_r.returncode == 0, pack_r.stderr
        info_name_ref[0] = json.loads(desc_path.read_text(encoding="utf-8"))["info_name"]
        bep52_srv, bep52_stop, bep52_th, bep52_port = start_bep52_seeder(ckpt1_dir, ckpt1_manifest)

        # 5. Publish Party 1 records deliberately OUT OF ORDER (ckpt1, gen, exp1 BEFORE proj1)
        for r in (ckpt1_manifest, gen_manifest, exp1, ds1, proj1):
            hs1.put_bytes(r["signature"]["canonical_storage_path"], canonicalize_jcs(r))

        # 6. Party 3: Stateful Node 22 ck-indexer crawls BOTH live TLS homeservers (social noise + out-of-order replay)
        indexer = _NodeIndexerSession(pki["ca_cert"])
        crawl1 = indexer.crawl([{"key": "hs1", "baseUrl": hs1.base_url, "afterCursor": 0}, {"key": "hs2", "baseUrl": hs2.base_url, "afterCursor": 0}], NOW_US)
        assert crawl1["socialIgnored"] == 2 and crawl1["follows"] == 2
        assert crawl1["replayedAccepted"] >= 2 and crawl1["pendingRemaining"] == 0 and crawl1["rejected"] == 0
        ckpt1_uri = f"pubky://{p1_pk}{ckpt1_manifest['signature']['canonical_storage_path']}"
        assert ckpt1_uri in crawl1["recordUris"]

        # 7. Party 3: Fetch & verify checkpoint bundle via REAL Rust ck-p2p (rustls), 3 local ck-dht nodes, live BEP 52 TCP peer
        fetch_r = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_path), "--torrent", str(tor_path),
                                  "--store", str(tmp_path / "p3_store"), "--transport", "https",
                                  "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"])], capture_output=True, text=True, check=False)
        assert fetch_r.returncode == 0 and "VERIFIED:" in fetch_r.stdout, fetch_r.stderr
        verified_dir = Path(fetch_r.stdout.strip().split("VERIFIED:", 1)[1].strip().splitlines()[0])
        assert (verified_dir / "verified.json").is_file()

        reg_path = tmp_path / "seed_reg.json"
        add_r = subprocess.run([str(ck_p2p), "seed", "add", str(desc_path), "--verified-dir", str(verified_dir),
                                "--registry", str(reg_path), "--port", str(bep52_port), "--allow-seeding", "--ack-ip-exposure"], capture_output=True, text=True, check=False)
        assert add_r.returncode == 0, add_r.stderr
        p_d1, p_d2, p_d3 = _free_udp_port(), _free_udp_port(), _free_udp_port()
        for bind_p, boot in ((p_d1, None), (p_d2, f"127.0.0.1:{p_d1}")):
            args = [str(ck_p2p), "seed", "run", "--registry", str(reg_path), "--allow-seeding", "--ack-ip-exposure",
                    "--serve-dht", "--allow-private-mirror", "--bind", f"127.0.0.1:{bind_p}", "--announce-interval-secs", "1", "--duration-secs", "8"]
            if boot: args += ["--dht-bootstrap", boot]
            dht_procs.append(subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        time.sleep(0.4)
        d3_res = subprocess.run([str(ck_p2p), "seed", "run", "--registry", str(reg_path), "--allow-seeding", "--ack-ip-exposure",
                                 "--serve-dht", "--allow-private-mirror", "--bind", f"127.0.0.1:{p_d3}",
                                 "--dht-bootstrap", f"127.0.0.1:{p_d1},127.0.0.1:{p_d2}", "--max-cycles", "1"], capture_output=True, text=True, check=False, timeout=15)
        assert d3_res.returncode == 0, d3_res.stderr
        d3_reports = json.loads(d3_res.stdout)
        assert len(d3_reports) == 1 and len(d3_reports[0]["announced"]) >= 1

        bt_ok, bt_bytes = _verify_bep52_peer(f"127.0.0.1:{bep52_port}", ckpt1_manifest, allow_loopback=True, timeout_sec=5.0)
        assert bt_ok and bt_bytes > 0
        p3_unpacked = tmp_path / "p3_unpacked"
        shutil.copytree(verified_dir, p3_unpacked, ignore=shutil.ignore_patterns("verified.json"))
        loaded = load_and_verify_checkpoint(p3_unpacked, ckpt1_manifest, expected_project_blake3=proj1_b3)
        assert loaded["publisher_authorized"] is True and loaded["trainer_state"]["outer_round"] == 1 and all(loaded["stages"].values())

        # 8. Party 3: Real ck-verifier HMAC verdict + host pure-CPU oracle
        oracle_dir = tmp_path / "oracle"; oracle_dir.mkdir()
        stdout_payload = b"CK_3PARTY_ORACLE_PASS\n"
        (oracle_dir / "pure_cpu_oracle.json").write_text(json.dumps({
            "schema_version": 1, "task_id": "3party-ckpt-verify", "expected_exit_code": 0,
            "assertions_run": 3, "expected_stdout_sha256": hashlib.sha256(stdout_payload).hexdigest(),
        }), encoding="utf-8")
        assert evaluate_pure_cpu_host_oracle(oracle_dir=oracle_dir, task_id="3party-ckpt-verify", cand_rc=0, stdout_bytes=stdout_payload, stderr_bytes=b"") == (True, 3)
        secret_hex, nonce_hex, patch_sha = "1a" * 32, "2b" * 32, hashlib.sha256(canonicalize_jcs(ckpt1_manifest)).hexdigest()
        mac = compute_verdict_hmac(secret_hex, task_id="3party-ckpt-verify", passed=True, assertions_run=3, run_nonce=nonce_hex, candidate_patch_sha256=patch_sha)
        verdict = {"ck_verifier_v1": True, "task_id": "3party-ckpt-verify", "passed": True, "assertions_run": 3,
                   "run_nonce": nonce_hex, "candidate_patch_sha256": patch_sha, "verdict_hmac": mac}
        assert verify_authenticated_verdict(verdict, "3party-ckpt-verify", secret_hex, expected_run_nonce=nonce_hex, expected_candidate_patch_sha256=patch_sha) == (True, 3, None)

        # 9. Party 3: Sever HS1, publish ForkRecord + 2 independent ReproductionAttestations bound to fork.new_checkpoint_uri on HS2
        hs1.stop()
        proj2, proj2_uri, proj2_b3 = _make_project(p2_seed, "ck-3party-fork", BASE_US + 100_000)
        ds2, ds2_uri, ds2_b3 = _make_dataset(p2_seed, "ck-3party-fork", BASE_US + 110_000)
        exp2, exp2_uri, exp2_b3 = _make_experiment(p2_seed, proj2, proj2_uri, proj2_b3, ds2, ds2_uri, ds2_b3, BASE_US + 120_000)
        fork_ckpt, _ = save_four_slot_checkpoint(
            checkpoint_dir=tmp_path / "fork_ckpt", project_record=proj2, experiment_record=exp2, dataset_manifests=[ds2],
            parent_checkpoint_record=ckpt1_manifest, allow_cross_project_fork_anchor=True, parent_project_record=proj1, parent_experiment_record=exp1,
            seed_32b=p2_seed, created_at_micros=BASE_US + 130_000, checkpoint_seq=1, global_step=4, outer_round=2, tokens_consumed=128,
            dataset_manifest_blake3=ds2_b3, code_commit_sha=COMMIT_40,
            metrics={"train_loss": 2.98, "val_loss": 3.01, "inner_lr": 0.0003, "outer_lr": 0.7}, data_stream_cursor=_cursor(ds2_b3, 4, 128),
            rng_state={"seed_base": 44}, model_weights=w_init, outer_opt_state=outer_opt,
            inner_optim_slots=inner_slots, ef_residuals_slots=ef_slots, trainer_state={"global_step": 4, "outer_round": 2}, config=cfg_4slot,
        )
        fork_ckpt_uri = f"pubky://{p2_pk}{fork_ckpt['signature']['canonical_storage_path']}"
        fork_ckpt_b3, ckpt1_b3 = blake3.blake3(canonicalize_jcs(fork_ckpt)).hexdigest(), blake3.blake3(canonicalize_jcs(ckpt1_manifest)).hexdigest()
        fork_id = crockford_encode_timestamp_id(BASE_US + 140_000)
        fork_path = build_fork_path("ck-3party-main", fork_id)
        fork_rec = sign_public_record({
            "schema_version": "common-knowledge.fork.v1", "timestamp_id": fork_id, "fork_lineage": [],
            "parent_project_slug": "ck-3party-main", "parent_project_uri": proj1_uri, "parent_project_blake3": proj1_b3,
            "parent_experiment_uri": exp1_uri, "parent_experiment_blake3": exp1_b3, "parent_checkpoint_uri": ckpt1_uri,
            "parent_checkpoint_blake3": ckpt1_b3, "parent_bundle_merkle_blake3": ckpt1_manifest["bundle_merkle_blake3"], "parent_global_step": 2,
            "new_project_uri": proj2_uri, "new_project_blake3": proj2_b3, "new_experiment_uri": exp2_uri, "new_experiment_blake3": exp2_b3,
            "new_checkpoint_uri": fork_ckpt_uri, "new_checkpoint_blake3": fork_ckpt_b3, "created_at": BASE_US + 140_000,
            "author_pubkey": p2_pk, "license_spdx": "Apache-2.0", "reason_code": "infrastructure_outage",
            "rationale": "Parent HS1 severed after step 2; resumed independently from verified BEP 52 + HTTPS bundle.",
            "inherited_checkpoint_locators": ckpt1_manifest["bundle_locators"], "sponsorship": _sponsorship(p2_pk),
        }, fork_path, p2_seed)
        for r in (proj2, ds2, exp2, fork_ckpt, fork_rec):
            hs2.put_bytes(r["signature"]["canonical_storage_path"], canonicalize_jcs(r))

        att_uris = []
        for i, vseed in enumerate((v1_seed, v2_seed)):
            vpk, ts = pubkey_z32_from_seed(vseed), BASE_US + 150_000 + i * 1_000
            aid, db = crockford_encode_timestamp_id(ts), day_bucket(ts)
            apath = build_attestation_path("ck-3party-fork", ts, aid)
            att = sign_public_record({
                "schema_version": "common-knowledge.attestation.v1", "timestamp_id": aid, "day_bucket": db,
                "project_slug": "ck-3party-fork", "project_uri": proj2_uri, "target_uri": fork_ckpt_uri,
                "target_record_blake3": fork_ckpt_b3, "target_bundle_merkle_blake3": fork_ckpt["bundle_merkle_blake3"],
                "created_at": ts, "author_pubkey": vpk, "verdict": "pass", "failure_reasons": [],
                "checks": {
                    "bundle_hashes_verified": True, "publisher_authorized": True, "sbom_verified": True,
                    "spdx_transitive_clean": True, "state_roles_complete": True, "zero_pickle_verified": True,
                    "locators_verified": [{"scheme": "btih-v2", "reachable": True, "bytes_verified": bt_bytes, "observed_peer_count": 1},
                                          {"scheme": "https", "reachable": True, "bytes_verified": bt_bytes, "observed_mirror_count": 1}],
                    "continuation_test": {"executed": True, "passed": True, "test_profile": "launch_gate",
                                          "hardware_parity_profile": "heterogeneous_accel", "hardware_profile": "Pure CPU Host Oracle",
                                          "resumed_steps": 20, "reported_loss": 2.98, "reproduced_loss": 2.98,
                                          "step1_abs_loss_delta": 0.0, "step1_rel_loss_delta": 0.0, "mean_abs_loss_delta": 0.0,
                                          "mean_rel_loss_delta": 0.0, "max_abs_loss_delta": 0.0, "max_rel_loss_delta": 0.0},
                },
            }, apath, vseed)
            hs2.put_bytes(apath, canonicalize_jcs(att), owner_pubkey=vpk)
            att_uris.append(f"pubky://{vpk}{apath}")

        crawl2 = indexer.crawl([{"key": "hs2", "baseUrl": hs2.base_url, "afterCursor": int(crawl1["cursors"]["hs2"])}], NOW_US)
        assert crawl2["rejected"] == 0, crawl2["errors"]
        assert fork_ckpt_uri in crawl2["recordUris"] and all(u in crawl2["recordUris"] for u in att_uris)

        # 10. Party 3: Sticky FORKED multi-device state protection via REAL Rust ck-fsm binary (:rwe AEAD)
        fsm_dir = tmp_path / "fsm"; fsm_dir.mkdir()
        id_secret_f = fsm_dir / "id.secret"; id_secret_f.write_text(("77" * 32) + "\n", encoding="utf-8"); os.chmod(id_secret_f, 0o600)
        v1_pk, state_path = pubkey_z32_from_seed(v1_seed), "/priv/common-knowledge/v1/state/ck-3party-main.json"
        sealed_bin, ctr_file = fsm_dir / "state.bin", fsm_dir / "nonce.ctr"

        def _fsm_json(seq: int, st: str, fork_target: str | None, dev: str, prev_b3: str | None = None) -> tuple[Path, str]:
            raw = canonicalize_jcs({
                "schema_version": "common-knowledge.priv.fsm_state.v1", "device_id": dev, "project_slug": "ck-3party-main",
                "project_uri": proj1_uri, "experiment_uri": exp1_uri, "state_seq": seq, "prev_state_blake3": prev_b3,
                "updated_at": NOW_US + seq, "fsm_state": st, "hard_violation_locked": False, "hard_violation_evidence_blake3": None,
                "local_connectivity": "ONLINE", "local_checkpoint_seq": 1, "local_step": 2,
                "last_verified_checkpoint_uri": ckpt1_uri, "last_verified_checkpoint_blake3": ckpt1_b3,
                "last_verified_bundle_merkle_blake3": ckpt1_manifest["bundle_merkle_blake3"],
                "warning_deadline_unix_ms": None, "pause_started_unix_ms": None,
                "allowance_end_deadline_unix_ms": None, "healthy_since_unix_ms": None,
                "fork_target_uri": fork_target, "nonce_write_counter": seq,
            })
            p = fsm_dir / f"st_{seq}_{st}_{dev[:4]}.json"; p.write_bytes(raw)
            return p, blake3.blake3(raw).hexdigest()

        def _seal(path_f: Path) -> subprocess.CompletedProcess[str]:
            return subprocess.run([str(ck_fsm), "fsm", "seal", str(path_f), "--out", str(sealed_bin), "--owner", v1_pk,
                                   "--path", state_path, "--counter-file", str(ctr_file), "--secret-file", str(id_secret_f)], capture_output=True, text=True)

        st_forked, st1_b3 = _fsm_json(1, "FORKED", proj2_uri, "1111111111111111")
        assert subprocess.run([str(ck_fsm), "fsm", "validate-state", str(st_forked)], capture_output=True, text=True).returncode == 0
        s1_r = _seal(st_forked); assert s1_r.returncode == 0 and "SEALED:" in s1_r.stdout, s1_r.stderr

        # Device B trying to roll FORKED back to HEALTHY or retarget fork_target_uri MUST fail closed
        st_rb, _ = _fsm_json(2, "HEALTHY", None, "2222222222222222", st1_b3)
        rb1 = _seal(st_rb); assert rb1.returncode != 0 and "rollback" in rb1.stderr.lower(), rb1.stderr
        st_rt, _ = _fsm_json(2, "FORKED", f"pubky://{p1_pk}/pub/common-knowledge/v1/projects/hijack.json", "2222222222222222", st1_b3)
        rb2 = _seal(st_rt); assert rb2.returncode != 0 and "rollback" in rb2.stderr.lower(), rb2.stderr

        st_forked_2, _ = _fsm_json(2, "FORKED", proj2_uri, "2222222222222222", st1_b3)
        s2_r = _seal(st_forked_2); assert s2_r.returncode == 0, s2_r.stderr
        opened = subprocess.run([str(ck_fsm), "fsm", "open", str(sealed_bin), "--owner", v1_pk, "--path", state_path, "--secret-file", str(id_secret_f)], capture_output=True, text=True)
        assert opened.returncode == 0, opened.stderr
        opened_obj = json.loads(opened.stdout)
        assert opened_obj["fsm_state"] == "FORKED" and opened_obj["fork_target_uri"] == proj2_uri and opened_obj["state_seq"] == 2
    finally:
        if indexer is not None: indexer.close()
        for p in dht_procs:
            p.terminate()
            try: p.wait(timeout=3)
            except subprocess.TimeoutExpired: p.kill()
        if bep52_stop is not None: bep52_stop.set()
        if bep52_srv is not None: bep52_srv.close()
        if bep52_th is not None: bep52_th.join(timeout=2.0)
        if bep19_srv is not None: bep19_srv.shutdown(); bep19_srv.server_close()
        if bep19_th is not None: bep19_th.join(timeout=2.0)
        for h in (hs1, hs2):
            try: h.stop()
            except Exception: pass


def test_three_party_fails_closed_on_tampered_etag_and_forged_verdict(tmp_path: Path) -> None:
    pki, seed = build_ephemeral_pki(tmp_path / "pki_neg"), bytes([0x66] * 32)
    hs = PubkyTestHomeserver(pubkey_z32_from_seed(seed), pki["srv_cert"], pki["srv_key"])
    try:
        proj, _, _ = _make_project(seed, "ck-tamper-check", BASE_US)
        hs.put_bytes(proj["signature"]["canonical_storage_path"], canonicalize_jcs(proj), override_etag=quoted_blake3_etag(b"forged-bytes"))
        res = _run_node_indexer_crawl(pki["ca_cert"], [{"key": "hs_neg", "baseUrl": hs.base_url, "afterCursor": 0}], NOW_US)
        assert res["applied"] == 0 and res["rejected"] == 1
    finally:
        hs.stop()

    secret_hex, nonce_hex, patch_sha = "ab" * 32, "cd" * 32, "ef" * 32
    good_mac = compute_verdict_hmac(secret_hex, task_id="t1", passed=True, assertions_run=2, run_nonce=nonce_hex, candidate_patch_sha256=patch_sha)
    bad = {"ck_verifier_v1": True, "task_id": "t1", "passed": True, "assertions_run": 2, "run_nonce": nonce_hex, "candidate_patch_sha256": patch_sha, "verdict_hmac": "00" * 32}
    assert verify_authenticated_verdict(bad, "t1", secret_hex, expected_run_nonce=nonce_hex, expected_candidate_patch_sha256=patch_sha)[0] is False
    assert verify_authenticated_verdict(dict(bad, verdict_hmac=good_mac), "t1", secret_hex, expected_run_nonce="11" * 32, expected_candidate_patch_sha256=patch_sha)[0] is False
