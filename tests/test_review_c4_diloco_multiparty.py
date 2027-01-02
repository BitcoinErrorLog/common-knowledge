# SPDX-License-Identifier: Apache-2.0
"""Workstream C4 tests: round-window DoS, authenticated DatasetManifest closure, BEP 52 wire, Nesterov screening, TLS/mTLS daemons, replay isolation, secret provenance, PyTorch 150M, and CLI."""

from __future__ import annotations

import copy, hashlib, http.server, json, os, socket, ssl, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import blake3, pytest

from ck_core.crypto import b64url_encode_nopad, ed25519_sign
from ck_core.jcs import canonicalize_jcs
from ck_diloco.checkpoint import (
    CheckpointError, StreamingBep52Hasher, _default_cyclonedx_sbom,
    derive_transitive_license_closure, load_and_verify_checkpoint,
)
from ck_diloco.codec import CANONICAL_150M_ARCH, DENSE_BF16_WIRE_BYTES, FP32_MASTER_BYTES, SPARSELOCO_WIRE_BYTES, ModelArchSpec, SparseLoCoCodec
from ck_diloco.daemon import CoordinatorDaemon, WorkerDaemon, _codec_for_config, _encode_model_weights
from ck_diloco.parity import (
    DEFAULT_BEP19_RANGE_CHUNK_BYTES, PARITY_PROFILES,
    _verify_bep52_peer, _verify_https_mirror, _verify_spdx_and_sbom, verify_checkpoint_parity,
)
from ck_diloco.records import atomic_write_file_nofollow, pubkey_z32_from_seed, read_secret_file_nofollow, sign_public_record
from ck_diloco.runner import (
    CanaryCommitReveal, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner,
    NumericalFaultHygieneGate, _apply_nesterov_candidate, init_micro_model_weights, micro_forward_and_grad,
)
from ck_diloco.spdx_gate import build_permissive_dataset
from ck_diloco import transport as transport_mod
from ck_diloco.transport import (
    DEFAULT_CONTROL_TIMEOUT_SEC, DEFAULT_MAX_TRANSFER_TIMEOUT_SEC, DEFAULT_TRANSFER_TIMEOUT_SEC,
    HivemindTransportAdapter, SafetensorsHTTPClient, SafetensorsHTTPTransport,
    TransportError, _delta_preimage, _delta_preimage_v2, _validate_slot_signers, compute_transfer_timeout_sec,
)
from test_ck_diloco_runtime_parity import (
    COMMIT_40, COORD_SEED, W0_SEED, W1_SEED, W2_SEED,
    _make_project_and_experiment, _make_signed_dataset_manifest, _make_tok16_shard,
    _serve_bep19_range_mirror, _serve_bep52_peer, _serve_standard_bep52_bt_peer,
)

W3_SEED, ROGUE_SEED = bytes.fromhex("55" * 32), bytes.fromhex("99" * 32)
REPO_PYTHON = str(Path(__file__).resolve().parent.parent / "python")


def _write_secret_0600(path: Path, data: str | bytes) -> Path:
    path.write_bytes(data.encode("ascii") if isinstance(data, str) else data)
    os.chmod(path, 0o600)
    return path


def _generate_mtls_certs(cert_dir: Path) -> dict[str, Path | str]:
    cert_dir.mkdir(parents=True, exist_ok=True)
    files = {k: cert_dir / f"{k}.{ext}" for k, ext in (("ca_key", "key"), ("ca_crt", "crt"), ("srv_key", "key"), ("srv_csr", "csr"), ("srv_crt", "crt"), ("cli_key", "key"), ("cli_csr", "csr"), ("cli_crt", "crt"), ("oca_key", "key"), ("oca_crt", "crt"), ("bcli_key", "key"), ("bcli_csr", "csr"), ("bcli_crt", "crt"))}
    srv_ext, cli_ext = cert_dir / "srv.ext", cert_dir / "cli.ext"
    srv_ext.write_text("subjectAltName=IP:127.0.0.1,DNS:localhost\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n", encoding="ascii")
    cli_ext.write_text("basicConstraints=CA:FALSE\nkeyUsage=digitalSignature\nextendedKeyUsage=clientAuth\n", encoding="ascii")
    run = lambda *cmd: subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(files["ca_key"]), "-out", str(files["ca_crt"]), "-days", "2", "-subj", "/CN=ck-test-ca")
    run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(files["srv_key"]), "-out", str(files["srv_csr"]), "-subj", "/CN=127.0.0.1")
    run("openssl", "x509", "-req", "-in", str(files["srv_csr"]), "-CA", str(files["ca_crt"]), "-CAkey", str(files["ca_key"]), "-CAcreateserial", "-out", str(files["srv_crt"]), "-days", "2", "-extfile", str(srv_ext))
    run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(files["cli_key"]), "-out", str(files["cli_csr"]), "-subj", "/CN=ck-worker-client")
    run("openssl", "x509", "-req", "-in", str(files["cli_csr"]), "-CA", str(files["ca_crt"]), "-CAkey", str(files["ca_key"]), "-CAcreateserial", "-out", str(files["cli_crt"]), "-days", "2", "-extfile", str(cli_ext))
    run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(files["oca_key"]), "-out", str(files["oca_crt"]), "-days", "2", "-subj", "/CN=ck-untrusted-ca")
    run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(files["bcli_key"]), "-out", str(files["bcli_csr"]), "-subj", "/CN=ck-rogue-client")
    run("openssl", "x509", "-req", "-in", str(files["bcli_csr"]), "-CA", str(files["oca_crt"]), "-CAkey", str(files["oca_key"]), "-CAcreateserial", "-out", str(files["bcli_crt"]), "-days", "2", "-extfile", str(cli_ext))
    for k in ("ca_key", "srv_key", "cli_key", "oca_key", "bcli_key"): os.chmod(files[k], 0o600)
    return {"ca_crt": files["ca_crt"], "srv_crt": files["srv_crt"], "srv_key": files["srv_key"], "cli_crt": files["cli_crt"], "cli_key": files["cli_key"], "bad_cli_crt": files["bcli_crt"], "bad_cli_key": files["bcli_key"], "srv_pin": hashlib.sha256(ssl.PEM_cert_to_DER_cert(files["srv_crt"].read_text(encoding="ascii"))).hexdigest()}


def _make_streams(tmp_path: Path, cfg: DiLoCoConfig, *, ds_b3: str, salt1: int = 3, salt2: int = 11, n_tokens: int = 16384) -> tuple[Path, Path, DeterministicTokenStream, DeterministicTokenStream]:
    s1 = _make_tok16_shard(tmp_path / f"p1_{salt1}.tok16", vocab_size=cfg.vocab_size, n_tokens=n_tokens, salt=salt1)
    s2 = _make_tok16_shard(tmp_path / f"p2_{salt2}.tok16", vocab_size=cfg.vocab_size, n_tokens=n_tokens, salt=salt2)
    kw = dict(vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    return s1, s2, DeterministicTokenStream([s1], pool_name="pool1", **kw), DeterministicTokenStream([s2], pool_name="pool2", **kw)


def _serve_tcp_mock(on_conn: Callable[[socket.socket, threading.Event], None]) -> tuple[socket.socket, threading.Event, str]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", 0)); srv.listen(4); srv.settimeout(0.1)
    stop_ev = threading.Event()
    def _loop() -> None:
        while not stop_ev.is_set():
            try: conn, _ = srv.accept()
            except socket.timeout: continue
            except OSError: break
            try: on_conn(conn, stop_ev)
            except OSError: pass
            finally:
                try: conn.close()
                except OSError: pass
    threading.Thread(target=_loop, daemon=True).start()
    return srv, stop_ev, f"127.0.0.1:{srv.getsockname()[1]}"


def _run_multiprocess_cli_sync(tmp_path: Path, prefix: str, cfg: DiLoCoConfig, s1: Path, s2: Path, *, extra_flags: Sequence[str] = (), exp_uri: str = "", timeout_sec: float = 35.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    certs = _generate_mtls_certs(tmp_path / f"{prefix}_certs")
    cfg_p = tmp_path / f"{prefix}_cfg.json"; cfg_p.write_text(json.dumps(cfg.to_dict(), sort_keys=True), encoding="utf-8")
    coord_seed_p = _write_secret_0600(tmp_path / f"{prefix}_coord.seed", COORD_SEED.hex())
    canary_p = _write_secret_0600(tmp_path / f"{prefix}_canary.secret", "44" * 32)
    w_seeds = {0: W0_SEED, 1: W1_SEED, 2: W2_SEED}
    w_seed_ps = {s: _write_secret_0600(tmp_path / f"{prefix}_w{s}.seed", sd.hex()) for s, sd in w_seeds.items()}
    signers_p = tmp_path / f"{prefix}_signers.json"; signers_p.write_text(json.dumps({str(s): pubkey_z32_from_seed(sd) for s, sd in w_seeds.items()}, sort_keys=True), encoding="utf-8")
    ready_p, coord_sum_p = tmp_path / f"{prefix}_ready.json", tmp_path / f"{prefix}_coord_sum.json"
    env = {**os.environ, "PYTHONPATH": REPO_PYTHON}
    uri_args = ["--experiment-uri", exp_uri] if exp_uri else []
    cp = subprocess.Popen(
        [sys.executable, "-B", "-m", "ck_core.cli", "diloco", "coordinator", *extra_flags, "--config-json", str(cfg_p), "--shard", str(s1), "--probe-shard", str(s2), "--coordinator-seed-file", str(coord_seed_p), "--slot-signers-json", str(signers_p), "--tls-cert", str(certs["srv_crt"]), "--tls-key", str(certs["srv_key"]), "--tls-client-ca", str(certs["ca_crt"]), "--rounds", "2", "--min-workers", "3", "--mini-probe-cadence", "1", "--canary-secret-file", str(canary_p), *uri_args, "--ready-file", str(ready_p), "--out-summary", str(coord_sum_p), "--linger-sec", "1.0"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    wps: list[subprocess.Popen[str]] = []
    try:
        deadline = time.monotonic() + 20.0
        while not ready_p.exists():
            assert cp.poll() is None, f"coordinator exited early: {cp.stderr.read() if cp.stderr else ''}"
            assert time.monotonic() < deadline; time.sleep(0.05)
        ready = json.loads(ready_p.read_text(encoding="utf-8"))
        assert ready["base_url"].startswith("https://") and ready["server_cert_sha256"] == certs["srv_pin"]
        w_sum_ps = []
        for s in (0, 1, 2):
            wp = tmp_path / f"{prefix}_w{s}_sum.json"; w_sum_ps.append(wp)
            wps.append(subprocess.Popen(
                [sys.executable, "-B", "-m", "ck_core.cli", "diloco", "worker", *extra_flags, "--config-json", str(cfg_p), "--shard", str(s1), "--slot-index", str(s), "--worker-seed-file", str(w_seed_ps[s]), "--coordinator-url", str(ready["base_url"]), "--coordinator-pubkey", str(ready["coordinator_pubkey"]), "--tls-ca", str(certs["ca_crt"]), "--pinned-cert-sha256", str(ready["server_cert_sha256"]), "--tls-client-cert", str(certs["cli_crt"]), "--tls-client-key", str(certs["cli_key"]), *uri_args, "--rounds", "2", "--out-summary", str(wp)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
        for idx, wp in enumerate(wps):
            out, err = wp.communicate(timeout=timeout_sec)
            assert wp.returncode == 0, f"worker {idx} failed ({wp.returncode}): {err}\n{out}"
        c_out, c_err = cp.communicate(timeout=timeout_sec)
        assert cp.returncode == 0, f"coordinator failed ({cp.returncode}): {c_err}\n{c_out}"
        return json.loads(coord_sum_p.read_text(encoding="utf-8")), [json.loads(p.read_text(encoding="utf-8")) for p in w_sum_ps]
    finally:
        for p in [*wps, cp]:
            if p.poll() is None: p.kill(); p.wait(timeout=5.0)


def _build_test_dataset_manifest(tmp_path: Path, *, seed_32b: bytes) -> dict[str, Any]:
    def _mk(source: str, doc_id: str, lic: str, text: str, pd_prov: str | None = None) -> dict[str, Any]:
        ev = {"source": source, "license": lic}
        d: dict[str, Any] = {"source": source, "doc_id": doc_id, "text": text, "license": lic, "source_commit_sha": COMMIT_40, "snapshot_identifier": f"{source}-2026-12", "source_url": f"https://data.example.org/common-pile-v0.1/{source}", "title": f"Doc {doc_id}", "author": "Example Author", "copyright_notice": "Copyright (c) Example Author 2026", "provenance_evidence": ev, "provenance_evidence_sha256": hashlib.sha256(canonicalize_jcs(ev)).hexdigest()}
        if pd_prov is not None: d["public_domain_provenance"] = pd_prov
        return d
    docs = [_mk("arxiv_papers", f"ccby-{i}", "CC-BY-4.0", f"Open scientific paper number {i} for Common Knowledge permissive corpus pretraining. " * 4) for i in range(12)] + [_mk("pubmed", f"cc0-{i}", "CC0-1.0", f"Public domain biomedical article number {i} dedicated under CC0 terms. " * 4, pd_prov="cc0_dedication") for i in range(12)]
    return build_permissive_dataset(docs, output_dir=tmp_path / "ds_out", project_slug="olmicro-150m-diloco", seed_32b=seed_32b, created_at_micros=1_797_768_500_000_000, dataset_name="c4-permissive-ds", aggregate_license_spdx="CC-BY-4.0", mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/datasets/")["manifest"]


def test_c4_1_round_window_dos_hivemind_lock_and_commit_guard() -> None:
    """Round-window future-eviction DoS, strict commit_round staging, and HivemindTransportAdapter lock serialization."""
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    dense_wire = codec.encode_dense_bf16_wire({sp.name: [((i % 19) - 9) * 0.05 for i in range(sp.numel)] for sp in mini_arch.tensor_specs()})
    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    budget = len(dense_wire) * 3 + 2048

    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_buffered_rounds=2, max_delta_content_length=len(dense_wire) + 512, max_round_buffered_bytes=budget, max_total_buffered_bytes=budget) as tx:
        tx.send_delta(1, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")
        for bad_round in (3, 1000, 10_000_000):
            with pytest.raises(TransportError, match="409"): tx.send_delta(bad_round, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        tx.send_delta(2, 1, dense_wire, step=10, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        tx.send_delta(2, 2, dense_wire, step=10, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
        tx.send_delta(1, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        tx.send_delta(1, 2, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
        assert sorted(tx._deltas[1].keys()) == [0, 1, 2] and tx._win.high_water_round == 0
        with pytest.raises(TransportError, match="and be staged"): tx.commit_round(1)
        with pytest.raises(TransportError, match="must equal active_round"): tx.commit_round(2)
        assert len(tx.collect_round_deltas(1, [0, 1, 2], min_workers=3, timeout_sec=2.0, finalize=False)) == 3
        tx.commit_round(1)
        assert tx._win.high_water_round == 1 and tx._win.active_round == 2 and 1 not in tx._deltas
        for bad_r in (1, 4):
            with pytest.raises(TransportError, match="409"): tx.send_delta(bad_r, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")

    # Deterministic HivemindTransportAdapter race: slot 2 passes pre-DHT check, blocks in dht.store while coordinator commits round 1, then post-DHT lock recheck rejects with zero stale retention!
    in_dht, release_dht = threading.Event(), threading.Event()
    class _SlowFakeDHT:
        def __init__(self, **_kw: Any) -> None: self._store: dict[tuple[str, str | None], bytes] = {}
        def store(self, key: str, value: bytes, expiration_time: float, subkey: str | None = None) -> bool:
            if subkey == "2": in_dht.set(); release_dht.wait(timeout=5.0)
            self._store[(key, subkey)] = value; return True
        def get(self, key: str, latest: bool = True) -> Any:
            return type("R", (), {"value": {sk: type("V", (), {"value": v})() for (k, sk), v in self._store.items() if k == key}})()
        def shutdown(self) -> None: return

    with HivemindTransportAdapter(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, live_dht=True, dht_factory=_SlowFakeDHT, max_buffered_rounds=2, max_delta_content_length=len(dense_wire) + 512, max_round_buffered_bytes=budget, max_total_buffered_bytes=budget) as hm:
        hm.send_delta(1, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")
        hm.send_delta(1, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        race_errs: list[Exception] = []
        def _racer() -> None:
            try: hm.send_delta(1, 2, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
            except TransportError as exc: race_errs.append(exc)
        t = threading.Thread(target=_racer); t.start()
        assert in_dht.wait(timeout=5.0)
        assert len(hm.collect_round_deltas(1, [0, 1, 2], min_workers=2, timeout_sec=1.0, finalize=False)) == 2
        hm.commit_round(1); release_dht.set(); t.join(timeout=5.0)
        assert hm._win.high_water_round == 1 and 1 not in hm._deltas and (1, 2) not in hm._win.seen_delta_keys
        assert race_errs and "stale, staged, or finalized round 1" in str(race_errs[0])


def test_c4_2_authenticated_dataset_manifest_closure_and_parity_gate(tmp_path: Path) -> None:
    """Authenticated DatasetManifest binding across derive_transitive_license_closure, checkpoint save/load, and parity.py."""
    ds_manifest = _build_test_dataset_manifest(tmp_path, seed_32b=COORD_SEED)
    ds_b3, ds_raw_jcs = blake3.blake3(canonicalize_jcs(ds_manifest)).hexdigest(), canonicalize_jcs(ds_manifest)
    proj, exp, _ = _make_project_and_experiment(COORD_SEED)
    exp_body = copy.deepcopy({k: v for k, v in exp.items() if k != "signature"})
    exp_body["dataset_manifest_ref"].update({"dataset_urn": ds_manifest["dataset_urn"], "manifest_uri": f"pubky://{ds_manifest['author_pubkey']}{ds_manifest['signature']['canonical_storage_path']}", "record_blake3": ds_b3, "sha256": hashlib.sha256(ds_raw_jcs).hexdigest(), "blake3": ds_b3, "byte_length": len(ds_raw_jcs)})
    exp_bound = sign_public_record(exp_body, exp["signature"]["canonical_storage_path"], COORD_SEED)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    s1, s2, st1, st2 = _make_streams(tmp_path, cfg, ds_b3=ds_b3)
    runner, valid_sbom_raw = DiLoCoRunner(cfg, st1, probe_stream=st2), _default_cyclonedx_sbom()

    for idx, bad_ds_arg in enumerate((None, [])):
        with pytest.raises(CheckpointError, match="authenticated DatasetManifest"): derive_transitive_license_closure(valid_sbom_raw, dataset_manifests=bad_ds_arg, experiment_record=exp_bound)
        with pytest.raises(CheckpointError, match="authenticated DatasetManifest"): runner.save_checkpoint(checkpoint_dir=tmp_path / f"ckpt_missing_{idx}", project_record=proj, experiment_record=exp_bound, dataset_manifests=bad_ds_arg, seed_32b=COORD_SEED, created_at_micros=1_797_772_500_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/")

    unsigned_ds = {k: v for k, v in ds_manifest.items() if k != "signature"}
    with pytest.raises(CheckpointError, match="unsigned DatasetManifest"): derive_transitive_license_closure(valid_sbom_raw, dataset_manifests=[unsigned_ds], experiment_record=exp_bound)
    tampered_sig_ds = copy.deepcopy(ds_manifest); tampered_sig_ds["signature"]["sig"] = b64url_encode_nopad(b"\x01" * 64)
    with pytest.raises(CheckpointError, match="DatasetManifest"): derive_transitive_license_closure(valid_sbom_raw, dataset_manifests=[tampered_sig_ds], experiment_record=exp_bound)
    other_ds, _, _ = _make_signed_dataset_manifest(W1_SEED, project_slug="olmicro-150m-diloco")
    with pytest.raises(CheckpointError, match="dataset_manifest_ref"): derive_transitive_license_closure(valid_sbom_raw, dataset_manifests=[other_ds], experiment_record=exp_bound)

    ckpt_dir = tmp_path / "ckpt_dynamic_lic"
    manifest, _ = runner.save_checkpoint(checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp_bound, dataset_manifests=[ds_manifest], seed_32b=COORD_SEED, created_at_micros=1_797_772_500_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/")
    tlc = manifest["transitive_license_closure"]
    assert tlc["first_party_spdx"] == "Apache-2.0" and "PSF-2.0" in tlc["third_party_code_spdx_set"] and set(tlc["dataset_and_base_weights_spdx_set"]) == {"Apache-2.0", "CC-BY-4.0", "CC0-1.0"}
    loaded = load_and_verify_checkpoint(ckpt_dir, manifest, expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED))
    assert _verify_spdx_and_sbom(manifest, loaded["loaded_raw"]) == (True, True)

    for field, val in (("third_party_code_spdx_set", ["Apache-2.0", "MIT", "BSD-3-Clause"]), ("dataset_and_base_weights_spdx_set", ["Apache-2.0"])):
        fm = copy.deepcopy(manifest); fm["transitive_license_closure"][field] = val
        assert _verify_spdx_and_sbom(fm, loaded["loaded_raw"]) == (False, True)
    stripped = b"\n".join(ln for ln in loaded["loaded_raw"]["meta/records_bundle.jsonl"].splitlines() if b"common-knowledge.dataset.v1" not in ln) + b"\n"
    assert _verify_spdx_and_sbom(manifest, {**loaded["loaded_raw"], "meta/records_bundle.jsonl": stripped}) == (False, True)
    assert _verify_spdx_and_sbom(manifest, loaded["loaded_raw"], dataset_manifests=[other_ds]) == (False, True)

    base_sbom = json.loads(valid_sbom_raw.decode("utf-8"))
    for bad_lic in ("GPL-3.0-only", "MPL-2.0", "CC-BY-NC-4.0", "NOASSERTION", "LicenseRef-Custom"):
        bs = copy.deepcopy(base_sbom); bs["components"][0]["licenses"] = [{"expression": bad_lic}]
        bs_raw = json.dumps(bs, sort_keys=True).encode("utf-8")
        with pytest.raises(CheckpointError, match="failed permissive third_party_code license gate"): derive_transitive_license_closure(bs_raw, dataset_manifests=[ds_manifest], experiment_record=exp_bound)
        bm = copy.deepcopy(manifest); bm["transitive_license_closure"]["sbom_blake3"] = blake3.blake3(bs_raw).hexdigest()
        assert _verify_spdx_and_sbom(bm, {**loaded["loaded_raw"], "meta/cyclonedx-sbom.json": bs_raw}) == (False, False)

    ref_trace = runner.run_steps(5)
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    bt_srv, bt_stop, bt_addr, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    try:
        bad_ds = copy.deepcopy(ds_manifest); bad_ds.pop("signature", None); bad_ds["shards"][0]["provenance"]["license_spdx"] = "CC-BY-NC-4.0"
        res_bad = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=5, test_profile="smoke", expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), dataset_manifests=[bad_ds], bt_peer_addr=bt_addr, https_mirror_url=http_url, allow_loopback_http=True)
        assert not res_bad["passed"] and "license_violation" in res_bad["failure_reasons"]
    finally:
        http_srv.shutdown(); http_srv.server_close(); bt_stop.set(); bt_srv.close()


def test_c4_3_bep52_rejects_json_legacy_and_missing_v2_bit(tmp_path: Path) -> None:
    """btih-v2 reachable=True requires BEP 52 v2 bit (0x10) + standard wire exchange; JSON, legacy GET_BLOCK, and FAST-only (0x04) peers fail closed."""
    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    s1, s2, st1, st2 = _make_streams(tmp_path, cfg, ds_b3=blake3.blake3(canonicalize_jcs(ds)).hexdigest(), salt1=5, salt2=13)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2)
    ckpt_dir = tmp_path / "ckpt_bep52"
    manifest, _ = runner.save_checkpoint(checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_772_600_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/")
    ref_trace = runner.run_steps(5)
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    ih_v2 = str(bt_loc["infohash_v2"])
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    json_payload = json.dumps({"ok": True, "reachable": True, "bundle_merkle_blake3": manifest["bundle_merkle_blake3"]}).encode("utf-8") + b"\n"
    json_srv, json_stop, json_addr = _serve_tcp_mock(lambda c, _: (c.settimeout(1.0), c.recv(1024), c.sendall(json_payload)))
    fast_srv, fast_stop, fast_addr = _serve_tcp_mock(lambda c, _: (c.settimeout(1.0), c.recv(68), c.sendall(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x00\x00\x04" + bytes.fromhex(ih_v2)[:20] + b"-CK0100-888888888888")))
    legacy_srv, legacy_stop, legacy_addr = _serve_bep52_peer(ckpt_dir, ih_v2)
    std_srv, std_stop, std_addr, std_cnt = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    try:
        for fake_addr in (json_addr, legacy_addr, fast_addr):
            assert _verify_bep52_peer(fake_addr, manifest, allow_loopback=True, timeout_sec=3.0) == (False, 0)
        res_fake = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=5, test_profile="smoke", expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), bt_peer_addr=fast_addr, https_mirror_url=http_url, allow_loopback_http=True)
        assert not res_fake["passed"] and "locator_unavailable" in res_fake["failure_reasons"] and res_fake["locators_verified"][0]["reachable"] is False
        res_std = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=5, test_profile="smoke", expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), bt_peer_addr=std_addr, https_mirror_url=http_url, allow_loopback_http=True)
        assert res_std["passed"] and res_std["locators_verified"][0]["reachable"] is True and std_cnt[0] == 1
    finally:
        http_srv.shutdown(); http_srv.server_close()
        for ev, s in ((json_stop, json_srv), (legacy_stop, legacy_srv), (fast_stop, fast_srv), (std_stop, std_srv)): ev.set(); s.close()


def test_c4_4_dense_warmup_nesterov_activation_and_exact_candidate_screening(tmp_path: Path) -> None:
    """Dense warmup Nesterov activation AND exact Nesterov-candidate screening/rollback (divergence + non-finite velocity)."""
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=4)
    _, _, st1, st2 = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=17, salt2=23)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, canary_secret=bytes.fromhex("11" * 32))
    theta_0 = copy.deepcopy(runner.model_weights)

    tr1 = runner.run_steps(2)
    assert tr1[-1]["outer_synced"] and not tr1[-1]["sparseloco_active"]
    agg_1 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    for k, (_, w0) in theta_0.items():
        assert runner.outer_opt_state[k][1] == pytest.approx(agg_1[k], rel=1e-6, abs=1e-7)
        assert runner.model_weights[k][1] == pytest.approx([w - cfg.outer_lr * (d + cfg.outer_momentum * d) for w, d in zip(w0, agg_1[k])], rel=1e-6, abs=1e-7)

    v1_saved = copy.deepcopy(runner.outer_opt_state)
    tr2 = runner.run_steps(2); agg_2 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert tr2[-1]["outer_synced"] and not tr2[-1]["sparseloco_active"]
    for k in theta_0: assert runner.outer_opt_state[k][1] == pytest.approx([cfg.outer_momentum * vp + d for vp, d in zip(v1_saved[k][1], agg_2[k])], rel=1e-6, abs=1e-7)

    v2_saved, theta_2 = copy.deepcopy(runner.outer_opt_state), copy.deepcopy(runner.model_weights)
    tr3 = runner.run_steps(2); agg_3 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert tr3[-1]["outer_synced"] and tr3[-1]["sparseloco_active"]
    for k, (_, w2) in theta_2.items():
        assert runner.outer_opt_state[k][1] == pytest.approx(v2_saved[k][1], rel=1e-6, abs=1e-7)
        assert runner.model_weights[k][1] == pytest.approx([w - cfg.outer_lr * d for w, d in zip(w2, agg_3[k])], rel=1e-6, abs=1e-7)

    # Exact Nesterov candidate screening: plain step passes while hostile velocity causes Nesterov step divergence -> MUST roll back!
    probe_b, eval_fn = st2.probe_batch_from_indices([0, 1]), (lambda th, b: micro_forward_and_grad(th, b, compute_grads=False)[0])
    base_loss, grads = micro_forward_and_grad(theta_0, probe_b, compute_grads=True)
    good_delta = {k: [0.002 * g for g in grads[k]] for k in theta_0}
    hostile_vel = {k: (list(sh), [-50.0 * g for g in grads[k]]) for k, (sh, _) in theta_0.items()}
    plain_cand, _ = _apply_nesterov_candidate(theta_0, good_delta, outer_lr=0.7, outer_momentum=0.0, outer_velocity=None)
    nest_cand, _ = _apply_nesterov_candidate(theta_0, good_delta, outer_lr=0.7, outer_momentum=0.9, outer_velocity=hostile_vel)
    assert eval_fn(plain_cand, probe_b) <= base_loss + 0.02 and eval_fn(nest_cand, probe_b) > base_loss + 0.02
    hres_div = NumericalFaultHygieneGate().screen_round(round_idx=1, theta_prev=theta_0, peer_deltas={0: good_delta, 1: good_delta, 2: good_delta}, peer_tokens={0: 64, 1: 64, 2: 64}, eval_loss_fn=eval_fn, probe_batch=probe_b, outer_lr=0.7, outer_momentum=0.9, outer_velocity=hostile_vel, min_accepted_workers=3)
    assert hres_div.rolled_back is True and hres_div.combined_probe_loss is not None and (hres_div.combined_probe_loss - base_loss) > 0.02
    for bad_v, bad_lr in (([1e308], 3.0), ([float("nan")], 0.7)):
        bad_vel = {k: (list(sh), bad_v * len(v)) for k, (sh, v) in theta_0.items()}
        assert NumericalFaultHygieneGate().screen_round(round_idx=1, theta_prev=theta_0, peer_deltas={0: good_delta, 1: good_delta, 2: good_delta}, peer_tokens={0: 64, 1: 64, 2: 64}, eval_loss_fn=eval_fn, probe_batch=probe_b, outer_lr=bad_lr, outer_momentum=0.9, outer_velocity=bad_vel, min_accepted_workers=3).rolled_back is True

    try: import torch  # type: ignore[import-not-found]
    except ImportError: return
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    t_cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=4, seqs_per_microbatch=1, use_sparseloco=True)
    _, _, tst1, tst2 = _make_streams(tmp_path, t_cfg, ds_b3="d" * 64, salt1=31, salt2=37, n_tokens=2048)
    tr_runner = DiLoCoRunner(t_cfg, tst1, probe_stream=tst2, use_torch_backend=True, canary_secret=bytes.fromhex("22" * 32))
    t0_w = {k: v.detach().clone() for k, v in tr_runner._torch_global.items()}
    tr_out1 = tr_runner.run_steps(2); t_agg1 = tr_runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert tr_out1[-1]["outer_synced"] and not tr_out1[-1]["sparseloco_active"]
    for k, w0_t in t0_w.items():
        agg_t = torch.tensor(t_agg1[k], dtype=torch.float32).reshape(w0_t.shape)
        assert torch.allclose(tr_runner._torch_outer_v[k], agg_t, atol=1e-6, rtol=1e-5) and torch.allclose(tr_runner._torch_global[k], w0_t - t_cfg.outer_lr * (agg_t + t_cfg.outer_momentum * agg_t), atol=1e-5, rtol=1e-4)


def test_c4_5a_tls_mtls_replay_partitioning_nonced_put_and_secret_provenance(tmp_path: Path) -> None:
    """TLS/mTLS pinning, forged sigs, mandatory nonced PUT, per-signer replay isolation, header caps, and 0o600/nofollow/nlink==1 secret provenance."""
    certs = _generate_mtls_certs(tmp_path / "certs")
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2); cfg.logical_worker_slots = 3; cfg.microbatches_per_step = 6
    codec, coord_pk = _codec_for_config(cfg), pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    _, _, st1, st2 = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=41, salt2=43)

    with pytest.raises(TransportError, match="duplicate worker pubkey"): _validate_slot_signers({0: slot_signers[0], 1: slot_signers[0]}, coord_pk)
    with pytest.raises(TransportError, match="distinct from coordinator_pubkey"): _validate_slot_signers({0: coord_pk, 1: slot_signers[1]}, coord_pk)
    with pytest.raises(TransportError, match="requires https://"): SafetensorsHTTPClient(base_url="http://127.0.0.1:9999", codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED)
    with pytest.raises(TransportError, match="refusing plaintext HTTP"): SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, host="0.0.0.0")

    bad_mode = tmp_path / "world.seed"; bad_mode.write_text(W0_SEED.hex(), encoding="ascii")
    for mode in (0o644, 0o640):
        os.chmod(bad_mode, mode)
        with pytest.raises(ValueError, match="0o600"): read_secret_file_nofollow(bad_mode)
    good_seed = _write_secret_0600(tmp_path / "good.seed", W0_SEED.hex())
    sym_seed = tmp_path / "sym.seed"; sym_seed.symlink_to(good_seed)
    with pytest.raises(ValueError, match="symlink"): read_secret_file_nofollow(sym_seed)
    hl_seed = tmp_path / "hardlink.seed"; os.link(good_seed, hl_seed)
    with pytest.raises(ValueError, match="hardlinked"): read_secret_file_nofollow(hl_seed)
    os.unlink(hl_seed)
    target_out = tmp_path / "real_out.json"; target_out.write_text("{}", encoding="ascii")
    sym_out = tmp_path / "sym_out.json"; sym_out.symlink_to(target_out)
    with pytest.raises(ValueError, match="symlink"): atomic_write_file_nofollow(sym_out, b"{}")

    for k_name, make_fn in (("srv_key", lambda kp: SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, tls_certfile=certs["srv_crt"], tls_keyfile=kp)), ("cli_key", lambda kp: SafetensorsHTTPClient(base_url="https://127.0.0.1:9443", codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, tls_cafile=certs["ca_crt"], tls_client_certfile=certs["cli_crt"], tls_client_keyfile=kp))):
        bk = tmp_path / f"bad_{k_name}"; bk.write_bytes(Path(certs[k_name]).read_bytes()); os.chmod(bk, 0o644)
        with pytest.raises(TransportError, match="provenance check"): make_fn(bk)

    sample_wire = codec.encode_dense_bf16_wire({sp.name: [0.01] * sp.numel for sp in codec.specs})
    with CoordinatorDaemon(config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers, wire_codec=codec, host="127.0.0.1", port=0, tls_certfile=certs["srv_crt"], tls_keyfile=certs["srv_key"], tls_client_cafile=certs["ca_crt"], canary_secret=bytes.fromhex("33" * 32), mini_probe_cadence=1) as coord:
        with pytest.raises(TransportError, match="pin mismatch"): SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, slot_index=0, pinned_cert_sha256="0" * 64, tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"]).fetch_status()
        for bad_kw in ({}, {"tls_client_certfile": certs["bad_cli_crt"], "tls_client_keyfile": certs["bad_cli_key"]}):
            with pytest.raises(TransportError): SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]), **bad_kw).fetch_status()

        ok_cli = SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]), tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"])
        st = ok_cli.fetch_status()
        assert st["active_round"] == 1 and "commitment_blake3" in st["canary_commitment"] and "indices" not in st["canary_commitment"] and len(ok_cli.fetch_global_model(0)) > 0
        with pytest.raises(TransportError, match="403"): SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=ROGUE_SEED, slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]), tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"]).send_delta(1, 0, sample_wire, step=2, tokens_processed=192, wire_mode="dense")

        sha_h, b3_h = hashlib.sha256(sample_wire).hexdigest(), blake3.blake3(sample_wire).hexdigest()
        tls_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(certs["ca_crt"])); tls_ctx.load_cert_chain(certfile=str(certs["cli_crt"]), keyfile=str(certs["cli_key"]))
        v1_hdrs = {"Content-Length": str(len(sample_wire)), "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, "X-CK-Step": "2", "X-CK-Tokens": "192", "X-CK-Mode": "dense", "X-CK-Signer": slot_signers[0], "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage(1, 0, 2, 192, "dense", sha_h, b3_h)))}
        with pytest.raises(urllib.error.HTTPError) as e_v1: urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT", headers=v1_hdrs), context=tls_ctx)
        assert e_v1.value.code == 401
        req_ts, nonce = int(time.time()), "a1b2c3d4e5f60718a1b2c3d4e5f60718"
        hdrs_good = {**v1_hdrs, "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce, "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage_v2(1, 0, 2, 192, "dense", sha_h, b3_h, req_ts, nonce)))}
        with urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT", headers=hdrs_good), context=tls_ctx) as r_ok: assert r_ok.status == 200
        with pytest.raises(urllib.error.HTTPError) as e_rep: urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT", headers=hdrs_good), context=tls_ctx)
        assert e_rep.value.code == 409
        with pytest.raises(urllib.error.HTTPError) as e_hdr: urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/status", method="GET", headers={f"X-Spam-{i}": "v" * 20 for i in range(70)}), context=tls_ctx)
        assert e_hdr.value.code == 431

    # Per-signer partitioned replay caches & post-validation recording!
    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_nonces_per_signer=4) as tx_p:
        tx_p.publish_local_model(0, _encode_model_weights(init_micro_model_weights(cfg.vocab_size, cfg.d_model), round_idx=0, step=0), coordinator_seed_32b=COORD_SEED)
        h0_cli = SafetensorsHTTPClient(base_url=tx_p.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, slot_index=0, allow_insecure_http=True)
        b2_cli = SafetensorsHTTPClient(base_url=tx_p.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W2_SEED, slot_index=2, allow_insecure_http=True)
        assert len(h0_cli.fetch_global_model(0)) > 0
        for _ in range(10):
            with pytest.raises(TransportError, match="404"): b2_cli.fetch_global_model(999)
            with pytest.raises(TransportError, match="409"): b2_cli.send_delta(99, 2, sample_wire, step=2, tokens_processed=192, wire_mode="dense")
        assert len(tx_p._seen_get_nonces.get(slot_signers[2], {})) == 0 and len(tx_p._seen_put_nonces.get(slot_signers[2], {})) == 0
        for _ in range(4): assert len(b2_cli.fetch_global_model(0)) > 0
        with pytest.raises(TransportError, match="409"): b2_cli.fetch_global_model(0)
        assert len(tx_p._seen_get_nonces[slot_signers[2]]) == 4 and len(tx_p._seen_get_nonces[slot_signers[0]]) == 1
        assert len(h0_cli.fetch_global_model(0)) > 0 and len(tx_p._seen_get_nonces[slot_signers[0]]) == 2


def test_c4_5b_cli_multiprocess_tls_daemons_quorum_worker_canary_and_poll_timeout(tmp_path: Path) -> None:
    """`ck diloco coordinator|worker` CLI, multiprocess HTTPS/mTLS sync, --canary-secret-hex rejection, quorum aborts, worker fail-closed canary/reveal, mini-probe=4, and poll timeout."""
    env = {**os.environ, "PYTHONPATH": REPO_PYTHON}
    for sub in ("coordinator", "worker"):
        r_help = subprocess.run([sys.executable, "-B", "-m", "ck_core.cli", "diloco", sub, "--help"], env=env, capture_output=True, text=True, check=False)
        assert r_help.returncode == 0 and "--canary-secret-hex" not in r_help.stdout and (sub != "coordinator" or "--canary-secret-file" in r_help.stdout)
    r_hex = subprocess.run([sys.executable, "-B", "-m", "ck_core.cli", "diloco", "coordinator", "--shard", "a", "--probe-shard", "b", "--coordinator-seed-file", "c", "--slot-signers-json", "d", "--canary-secret-hex", "11" * 32], env=env, capture_output=True, text=True, check=False)
    assert r_hex.returncode == 2 and "unrecognized arguments" in r_hex.stderr

    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True); cfg.logical_worker_slots = 3
    s1, s2, _, _ = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=53, salt2=59, n_tokens=2048)
    exp_uri = "pubky://test-coord/pub/common-knowledge/v1/experiments/exp1/001.json"
    coord_sum, w_sums = _run_multiprocess_cli_sync(tmp_path, "mp", cfg, s1, s2, exp_uri=exp_uri)
    assert coord_sum["outer_round"] == 2 and coord_sum["global_step"] == 4 and not coord_sum["quarantined"]
    assert coord_sum["rounds"][0]["use_sparseloco"] is False and coord_sum["rounds"][1]["use_sparseloco"] is True
    for r_rec in coord_sum["rounds"]:
        assert r_rec["accepted_slots"] == [0, 1, 2] and CanaryCommitReveal.verify_reveal(r_rec["canary_commitment"], r_rec["canary_reveal"], expected_experiment_uri=exp_uri) is True
    for ws in w_sums:
        assert len(ws["rounds"]) == 2 and all(r["canary_reveal_verified"] is True for r in ws["rounds"]) and [r["model_blake3"] for r in ws["rounds"]] == [r["model_blake3"] for r in coord_sum["rounds"]]
        assert ws["model_fetch_count"] == 3 and ws["model_cache_hit_count"] == 1

    # Post-filter & post-hygiene < min_workers aborts (no reveal, no commit), mini-probe=4, worker fail-closed commitment/reveal, poll timeout, and wot_flags!
    sm_cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2); sm_cfg.logical_worker_slots = 3; sm_cfg.microbatches_per_step = 12
    _, _, st1, st2 = _make_streams(tmp_path, sm_cfg, ds_b3="d" * 64, salt1=61, salt2=67)
    codec, w_seeds = _codec_for_config(sm_cfg), {0: W0_SEED, 1: W1_SEED, 2: W2_SEED}
    signers_int = {s: pubkey_z32_from_seed(sd) for s, sd in w_seeds.items()}

    with CoordinatorDaemon(config=sm_cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=signers_int, wire_codec=codec, allow_insecure_http=True, canary_secret=bytes.fromhex("55" * 32), mini_probe_cadence=1, min_workers=3) as c_pf:
        exp_toks, mini_probes = c_pf._round_slot_plan(1, 2)
        assert all(len(v) == 4 for v in mini_probes.values())
        w_before = copy.deepcopy(c_pf.model_weights)
        d_ok = codec.encode_dense_bf16_wire({k: [0.001] * len(v) for k, (_, v) in w_before.items()})
        for s, sd in w_seeds.items(): SafetensorsHTTPClient(base_url=c_pf.base_url, codec=codec, coordinator_pubkey=c_pf.coordinator_pubkey, signer_seed_32b=sd, slot_index=s, allow_insecure_http=True).send_delta(1, s, d_ok, step=2, tokens_processed=(exp_toks[s] if s < 2 else exp_toks[s] + 99), wire_mode="dense")
        r_pf = c_pf.run_round(timeout_sec=5.0)
        assert r_pf["rolled_back"] and r_pf["canary_reveal"] is None and 1 not in c_pf.canary_reveals and c_pf.outer_round == 0 and c_pf.model_weights == w_before

    with CoordinatorDaemon(config=sm_cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=signers_int, wire_codec=codec, allow_insecure_http=True, canary_secret=bytes.fromhex("55" * 32), mini_probe_cadence=1, min_workers=3) as c_ph:
        exp_toks, _ = c_ph._round_slot_plan(1, 2); w_before = copy.deepcopy(c_ph.model_weights)
        _, grads_ok = micro_forward_and_grad(w_before, st1.step_slot_batches(1, {0: 4, 1: 4, 2: 4})[0], compute_grads=True)
        d_ok, d_poison = codec.encode_dense_bf16_wire({k: [0.002 * g for g in grads_ok[k]] for k in w_before}), codec.encode_dense_bf16_wire({k: [100.0 * g for g in grads_ok[k]] for k in w_before})
        for s, sd in w_seeds.items(): SafetensorsHTTPClient(base_url=c_ph.base_url, codec=codec, coordinator_pubkey=c_ph.coordinator_pubkey, signer_seed_32b=sd, slot_index=s, allow_insecure_http=True).send_delta(1, s, d_ok if s < 2 else d_poison, step=2, tokens_processed=exp_toks[s], wire_mode="dense")
        r_ph = c_ph.run_round(timeout_sec=5.0)
        assert r_ph["rolled_back"] and r_ph["canary_reveal"] is None and 1 not in c_ph.canary_reveals and c_ph.outer_round == 0 and c_ph.model_weights == w_before

    with CoordinatorDaemon(config=sm_cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=signers_int, wire_codec=codec, allow_insecure_http=True, canary_secret=bytes.fromhex("55" * 32), mini_probe_cadence=1, min_workers=3) as c_wk:
        c_wk.canary_commitments.pop(1, None)
        w0 = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=c_wk.base_url, coordinator_pubkey=c_wk.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True)
        with pytest.raises(TransportError, match="pre-round canary commitment"): w0.run_round(1, poll_timeout_sec=3.0)
        assert w0.inner_optim["adamw.step"][1][0] == 0.0 and not c_wk.transport._deltas
        c_wk._prepare_round_commitment(1)
        with pytest.raises(TransportError, match="pre-round canary commitment"): WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=c_wk.base_url, coordinator_pubkey=c_wk.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True, experiment_uri="pubky://wrong/exp").run_round(1, poll_timeout_sec=3.0)
        assert not c_wk.transport._deltas

        w_tamper = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=c_wk.base_url, coordinator_pubkey=c_wk.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True)
        fetched_rounds: list[int] = []; orig_fetch = w_tamper.client.fetch_global_model
        w_tamper.client.fetch_global_model = lambda r, **kw: (fetched_rounds.append(r), orig_fetch(r, **kw))[1]  # type: ignore[method-assign]
        def _tamper_commit() -> None:
            while 1 not in c_wk.transport._deltas or 0 not in c_wk.transport._deltas[1]: time.sleep(0.01)
            with c_wk._state_lock:
                c_wk.outer_round = 1
                c_wk.canary_reveals[1] = {**c_wk.canary.reveal(1, st2.num_windows, c_wk._n_probe()), "salt_hex": "00" * 32}
        t_tc = threading.Thread(target=_tamper_commit); t_tc.start()
        with pytest.raises(TransportError, match="canary reveal missing or invalid"): w_tamper.run_round(1, poll_timeout_sec=5.0)
        t_tc.join(timeout=5.0); assert 1 not in fetched_rounds

    tp_srv, tp_stop, tp_addr = _serve_tcp_mock(lambda c, ev: ev.wait(timeout=5.0))
    try:
        w_tp = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=f"http://{tp_addr}", coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True, socket_timeout_sec=10.0)
        t0 = time.monotonic()
        with pytest.raises(TransportError, match="timed out waiting"): w_tp._wait_for_committed_round(1, poll_timeout_sec=0.35)
        assert time.monotonic() - t0 < 1.2
    finally:
        tp_stop.set(); tp_srv.close()

    with CoordinatorDaemon(config=sm_cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=signers_int, wire_codec=codec, allow_insecure_http=True, canary_secret=bytes.fromhex("55" * 32), mini_probe_cadence=1, min_workers=3) as coord:
        rev_probe = coord.canary.reveal(1, st2.num_windows, coord._n_probe(), experiment_uri="", pool2_manifest_blake3="d" * 64, parent_model_blake3=coord._current_model_blake3)
        p2_batch = st2.probe_batch_from_indices(rev_probe["indices"])
        threads = [threading.Thread(target=WorkerDaemon(slot_index=s, worker_seed_32b=sd, coordinator_url=coord.base_url, coordinator_pubkey=coord.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True).run_round, args=(1,)) for s, sd in ((0, W0_SEED), (1, W1_SEED))]
        for t in threads: t.start()
        _, grads_p2 = micro_forward_and_grad(coord.model_weights, p2_batch, compute_grads=True)
        exp_toks, _ = coord._round_slot_plan(1, 2)
        SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord.coordinator_pubkey, signer_seed_32b=W2_SEED, slot_index=2, allow_insecure_http=True).send_delta(1, 2, codec.encode_dense_bf16_wire({k: [0.002 * g for g in grads_p2[k]] for k in coord.model_weights}), step=2, tokens_processed=exp_toks[2], wire_mode="dense")
        r_out = coord.run_round(timeout_sec=10.0)
        for t in threads: t.join(timeout=10.0)
        assert not r_out["rolled_back"] and 2 in r_out["wot_flags"] and 2 in coord.wot_flag_history[1]


def test_c4_6_exp1_150m_parity_calibrations_and_first_step_spike_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """256 KiB BEP 19 chunks, 1e-2 A-V4-NEG floor, first_step_max_above_pre_sync=0.35 ceiling, and nonfinite trailing_losses rejection."""
    from ck_core.paths import compute_bundle_merkle_blake3
    from ck_diloco import parity as parity_mod

    assert DEFAULT_BEP19_RANGE_CHUNK_BYTES == 256 * 1024 and PARITY_PROFILES["same_arch_deterministic"].neg_control_min_shift == 1e-2 and PARITY_PROFILES["same_arch_deterministic"].first_step_max_above_pre_sync == 0.35
    blob = bytes((i * 31) & 0xFF for i in range(300 * 1024))
    h = StreamingBep52Hasher(262_144); h.update(blob); f_entry = {"relative_path": "model.safetensors", **h.digests()}
    mini_manifest = {"files": [f_entry], "bundle_merkle_blake3": compute_bundle_merkle_blake3([f_entry]), "bundle_locators": [{"scheme": "btih-v2", "piece_length": 262_144, "torrent_name": "ck-bep19-256k"}]}
    range_headers: list[str] = []
    class _RangeSpyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a: Any) -> None: return
        def do_GET(self) -> None:
            rh = self.headers.get("Range") or ""; range_headers.append(rh)
            s_s, e_s = rh[6:].split("-", 1); s, e = int(s_s), min(len(blob) - 1, int(e_s)); chunk = blob[s : e + 1]
            self.send_response(206); self.send_header("ETag", '"bep19-strong"'); self.send_header("Content-Range", f"bytes {s}-{e}/{len(blob)}"); self.send_header("Content-Length", str(len(chunk))); self.end_headers(); self.wfile.write(chunk)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeSpyHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/"
        assert _verify_https_mirror(url, mini_manifest, allow_loopback_http=True, timeout_sec=5.0) == (True, len(blob)) and range_headers == ["bytes=0-262143", f"bytes=262144-{len(blob) - 1}"]
        assert _verify_https_mirror(url, mini_manifest, allow_loopback_http=True, timeout_sec=5.0, range_chunk_bytes=0) == (False, 0)
    finally:
        srv.shutdown(); srv.server_close()

    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    s1, s2, st1, st2 = _make_streams(tmp_path, cfg, ds_b3=blake3.blake3(canonicalize_jcs(ds)).hexdigest(), salt1=71, salt2=73)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, trailing_losses=[3.75] * 20)
    ckpt_dir = tmp_path / "ckpt_exp1_cal"
    manifest, _ = runner.save_checkpoint(checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/")
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    bt_srv, bt_stop, bt_addr, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)

    def _run_syn(losses: list[float], neg_prev: float, neg_next: float) -> dict[str, Any]:
        with monkeypatch.context() as mp:
            mp.setattr(parity_mod.DiLoCoRunner, "run_steps", lambda self, n: [{"loss": lv, "inner_lr": 3e-4} for lv in losses[:n]])
            mp.setattr(parity_mod.DiLoCoRunner, "evaluate_step_loss", lambda self, step: neg_prev if step <= 0 else neg_next)
            return verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=[{"loss": lv, "inner_lr": 3e-4} for lv in losses], resumed_steps=len(losses), test_profile="launch_gate", expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), bt_peer_addr=bt_addr, https_mirror_url=http_url, allow_loopback_http=True)

    try:
        exp1_losses = [4.0058 - (4.0058 - 3.8866) * (i / 19.0) for i in range(20)]
        assert _run_syn(exp1_losses, 4.0058 + 0.01684, 4.0058 - 0.012)["passed"] is True
        assert _run_syn(exp1_losses, 4.0058 + 0.01684, 4.0058 - 0.0099)["gates"]["A-V4-NEG_off_by_one"] is False
        assert _run_syn(exp1_losses, 4.0058 + 0.0099, 4.0058 - 0.012)["gates"]["A-V4-NEG_off_by_one"] is False
        assert _run_syn([4.30 - 0.005 * i for i in range(20)], 4.32, 4.28)["gates"]["finite_and_no_spike"] is False
        spiked = list(exp1_losses); spiked[10] = exp1_losses[9] + 0.12
        assert _run_syn(spiked, 4.0058 + 0.01684, 4.0058 - 0.012)["gates"]["finite_and_no_spike"] is False
        assert _run_syn([4.0058 + 0.005 * i for i in range(20)], 4.0058 + 0.01684, 4.0058 - 0.012)["gates"]["finite_and_no_spike"] is False
        nan_l = list(exp1_losses); nan_l[5] = float("nan")
        assert _run_syn(nan_l, 4.0058 + 0.01684, 4.0058 - 0.012)["gates"]["finite_and_no_spike"] is False
        orig_load = parity_mod.load_and_verify_checkpoint
        with monkeypatch.context() as mp:
            mp.setattr(parity_mod, "load_and_verify_checkpoint", lambda *a, **kw: {**orig_load(*a, **kw), "trainer_state": {**orig_load(*a, **kw)["trainer_state"], "trailing_losses": [3.75, float("nan")]}})
            assert _run_syn(exp1_losses, 4.0058 + 0.01684, 4.0058 - 0.012)["gates"]["finite_and_no_spike"] is False
    finally:
        http_srv.shutdown(); http_srv.server_close(); bt_stop.set(); bt_srv.close()


def test_c4_7_pytorch_150m_backend_in_daemons(tmp_path: Path) -> None:
    """PyTorch backend in CoordinatorDaemon & WorkerDaemon: canonical 149,059,584-param 150M construction + multiprocess TLS sync."""
    pytest.importorskip("torch")
    cfg_150m = DiLoCoConfig.canonical_150m(inner_steps_h=2, device="cpu")
    _, _, st1_150, st2_150 = _make_streams(tmp_path, cfg_150m, ds_b3="d" * 64, salt1=81, salt2=83, n_tokens=8192)
    coord_150m = CoordinatorDaemon(config=cfg_150m, stream=st1_150, probe_stream=st2_150, coordinator_seed_32b=COORD_SEED, slot_signers={0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}, allow_insecure_http=True)
    assert coord_150m.uses_torch_backend is True and coord_150m.param_count == 149_059_584
    del coord_150m

    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True, device="cpu"); cfg.logical_worker_slots = 3
    s1, s2, _, _ = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=91, salt2=97, n_tokens=2048)
    cs, w_sums = _run_multiprocess_cli_sync(tmp_path, "torch", cfg, s1, s2, extra_flags=("--use-torch",), timeout_sec=45.0)
    assert cs["uses_torch_backend"] is True and cs["outer_round"] == 2 and not cs["quarantined"]
    for ws in w_sums:
        assert ws["uses_torch_backend"] is True and [r["model_blake3"] for r in ws["rounds"]] == [r["model_blake3"] for r in cs["rounds"]]
        assert ws["model_fetch_count"] == 3 and ws["model_cache_hit_count"] == 1


def test_c4_8_wan_transfer_deadlines_control_vs_bulk_and_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Control RPCs keep 10s deadline while bulk PUT/GET transfers enforce >= 300s payload-scaled deadlines covering 298 MB uploads."""
    assert (DEFAULT_CONTROL_TIMEOUT_SEC, DEFAULT_TRANSFER_TIMEOUT_SEC, DEFAULT_MAX_TRANSFER_TIMEOUT_SEC) == (10.0, 300.0, 1800.0)
    assert compute_transfer_timeout_sec(SPARSELOCO_WIRE_BYTES[128]) == 300.0 and compute_transfer_timeout_sec(DENSE_BF16_WIRE_BYTES) == 329.0 > 145.0
    assert compute_transfer_timeout_sec(FP32_MASTER_BYTES) == 627.0 and compute_transfer_timeout_sec(3_000_000_000) == 1800.0

    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2); cfg.logical_worker_slots = 3; cfg.microbatches_per_step = 6
    codec, coord_pk = _codec_for_config(cfg), pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    _, _, st1, st2 = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=101, salt2=103)
    for bad_kw in ({"control_timeout_sec": 0.0}, {"control_timeout_sec": -1.0}, {"control_timeout_sec": float("nan")}, {"transfer_timeout_sec": 0.0}, {"transfer_timeout_sec": 2000.0, "max_transfer_timeout_sec": 1800.0}):
        with pytest.raises(TransportError): SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, **bad_kw)
        with pytest.raises(TransportError): SafetensorsHTTPClient(base_url="http://127.0.0.1:9999", codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, allow_insecure_http=True, **bad_kw)

    sample_wire = codec.encode_dense_bf16_wire({sp.name: [0.01] * sp.numel for sp in codec.specs})
    put_calls: list[dict[str, Any]] = []; get_calls: list[dict[str, Any]] = []
    orig_put, orig_get = transport_mod._http_put_raw, transport_mod._http_get_status_raw
    def _spy_put(*a: Any, **kw: Any) -> float: put_calls.append({"path": a[1], "timeout_sec": kw.get("timeout_sec"), "connect_timeout_sec": kw.get("connect_timeout_sec")}); return orig_put(*a, **kw)
    def _spy_get(*a: Any, **kw: Any) -> tuple[int, bytes, dict[str, str], float]: get_calls.append({"path": a[1], "timeout_sec": kw.get("timeout_sec"), "connect_timeout_sec": kw.get("connect_timeout_sec"), "body_timeout_fn": kw.get("body_timeout_fn")}); return orig_get(*a, **kw)

    with CoordinatorDaemon(config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers, wire_codec=codec, allow_insecure_http=True) as coord:
        assert (coord.transport.control_timeout_sec, coord.transport.transfer_timeout_sec, coord.transport.max_transfer_timeout_sec) == (10.0, 300.0, 1800.0)
        worker = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=coord.base_url, coordinator_pubkey=coord.coordinator_pubkey, config=cfg, stream=st1, wire_codec=codec, allow_insecure_http=True)
        assert (worker.client.control_timeout_sec, worker.client.transfer_timeout_sec, worker.client.max_transfer_timeout_sec) == (10.0, 300.0, 1800.0)
        assert worker.client.transfer_timeout_for_bytes(DENSE_BF16_WIRE_BYTES) == 329.0 and worker.client.transfer_timeout_for_bytes(FP32_MASTER_BYTES) == 627.0
        with pytest.raises(TransportError): worker.client.fetch_status(timeout_sec=float("nan"))
        with pytest.raises(TransportError): worker.client.send_delta(1, 0, sample_wire, step=2, tokens_processed=192, wire_mode="dense", timeout_sec=0.0)
        with monkeypatch.context() as mp:
            mp.setattr(transport_mod, "_http_put_raw", _spy_put); mp.setattr(transport_mod, "_http_get_status_raw", _spy_get)
            assert worker.client.fetch_status()["committed_round"] == 0
            raw_m0 = worker.client.fetch_global_model(0); assert len(raw_m0) > 0
            worker.client.send_delta(1, 0, sample_wire, step=2, tokens_processed=192, wire_mode="dense")
            coord.transport.broadcast_global_model(1, raw_m0, coordinator_seed_32b=COORD_SEED)
        sc = next(c for c in get_calls if c["path"] == "/status")
        mc = next(c for c in get_calls if c["path"] == "/model/0")
        dp, mput = next(c for c in put_calls if c["path"] == "/delta/1/0"), next(c for c in put_calls if c["path"] == "/model/1")
        assert sc["timeout_sec"] == 10.0 and sc["body_timeout_fn"] is None
        assert mc["connect_timeout_sec"] == 10.0 and callable(mc["body_timeout_fn"]) and mc["body_timeout_fn"](DENSE_BF16_WIRE_BYTES) == 329.0 and mc["body_timeout_fn"](FP32_MASTER_BYTES) == 627.0
        assert dp["timeout_sec"] >= 300.0 and dp["connect_timeout_sec"] == 10.0 and mput["timeout_sec"] >= 300.0 and mput["connect_timeout_sec"] == 10.0

    def _signed_put_hdr(nonce: str) -> bytes:
        sha_w, b3_w, ts_w = hashlib.sha256(sample_wire).hexdigest(), blake3.blake3(sample_wire).hexdigest(), int(time.time())
        sig_w = b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage_v2(1, 0, 2, 192, "dense", sha_w, b3_w, ts_w, nonce)))
        return f"PUT /delta/1/0 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(sample_wire)}\r\nX-CK-Step: 2\r\nX-CK-Tokens: 192\r\nX-CK-Mode: dense\r\nX-CK-Signer: {slot_signers[0]}\r\nX-CK-Request-Timestamp: {ts_w}\r\nX-CK-Request-Nonce: {nonce}\r\nX-CK-Signature: {sig_w}\r\nX-CK-SHA256: {sha_w}\r\nX-CK-BLAKE3: {b3_w}\r\n\r\n".encode("ascii")

    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, control_timeout_sec=0.25, transfer_timeout_sec=1.5, max_transfer_timeout_sec=1.5) as tx_wan:
        h_w, p_w = tx_wan._server.server_address
        with socket.create_connection((h_w, p_w), timeout=1.0) as slow_hdr:
            t_h0 = time.monotonic(); slow_hdr.sendall(b"GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\n"); slow_hdr.settimeout(1.2)
            assert slow_hdr.recv(64) == b"" and time.monotonic() - t_h0 < 1.0
        with socket.create_connection((h_w, p_w), timeout=1.0) as slow_ok:
            slow_ok.sendall(_signed_put_hdr("1122334455667788") + sample_wire[:16]); time.sleep(0.45); slow_ok.sendall(sample_wire[16:]); slow_ok.settimeout(1.5)
            assert b"200 OK" in slow_ok.recv(512)
        hang_srv, hang_stop, hang_addr = _serve_tcp_mock(lambda c, ev: ev.wait(timeout=5.0))
        try:
            cli_hung = SafetensorsHTTPClient(base_url=f"http://{hang_addr}", codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED, slot_index=0, allow_insecure_http=True, control_timeout_sec=0.25, transfer_timeout_sec=1.5, max_transfer_timeout_sec=1.5)
            t_c0 = time.monotonic()
            with pytest.raises(TransportError): cli_hung.fetch_status()
            assert time.monotonic() - t_c0 < 1.0
        finally:
            hang_stop.set(); hang_srv.close()

    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, control_timeout_sec=0.2, transfer_timeout_sec=0.4, max_transfer_timeout_sec=0.4) as tx_drop:
        with socket.create_connection(tx_drop._server.server_address, timeout=1.0) as stalled:
            stalled.sendall(_signed_put_hdr("8877665544332211") + sample_wire[:8]); stalled.settimeout(1.5); assert b"408" in stalled.recv(512)

    env = {**os.environ, "PYTHONPATH": REPO_PYTHON}
    for sub in ("coordinator", "worker"):
        r_help = subprocess.run([sys.executable, "-B", "-m", "ck_core.cli", "diloco", sub, "--help"], env=env, capture_output=True, text=True, check=False)
        assert r_help.returncode == 0 and all(f in r_help.stdout for f in ("--control-timeout-sec", "--transfer-timeout-sec", "--max-transfer-timeout-sec"))


def test_c4_9_round_boundary_model_cache_skip_catchup_and_fail_closed(tmp_path: Path) -> None:
    """3-round HTTP run proves 0 redundant round-boundary model downloads, skipped-round catch-up, restart invalidation, signed 304, and tamper fail-closed."""
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True); cfg.logical_worker_slots = 3
    codec, w_seeds = _codec_for_config(cfg), {0: W0_SEED, 1: W1_SEED, 2: W2_SEED}
    slot_signers = {s: pubkey_z32_from_seed(sd) for s, sd in w_seeds.items()}
    _, _, st1, st2 = _make_streams(tmp_path, cfg, ds_b3="d" * 64, salt1=107, salt2=109, n_tokens=2048)

    with CoordinatorDaemon(config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers, wire_codec=codec, allow_insecure_http=True, canary_secret=bytes.fromhex("66" * 32), mini_probe_cadence=1, min_workers=3) as coord:
        model_sizes: dict[int, int] = {0: len(coord.transport._models[0][0])}
        workers = [WorkerDaemon(slot_index=s, worker_seed_32b=sd, coordinator_url=coord.base_url, coordinator_pubkey=coord.coordinator_pubkey, config=cfg, stream=st1, wire_codec=codec, allow_insecure_http=True) for s, sd in w_seeds.items()]
        fetched_by_worker: dict[int, list[int]] = {s: [] for s in w_seeds}
        for w in workers:
            orig_f = w.client.fetch_global_model
            w.client.fetch_global_model = (lambda s, fn: lambda r, **kw: (fetched_by_worker[s].append(r), fn(r, **kw))[1])(w.slot_index, orig_f)  # type: ignore[method-assign]
        w_out: dict[int, list[dict[str, Any]]] = {}; w_errs: list[Exception] = []
        def _run_w(wk: WorkerDaemon) -> None:
            try: w_out[wk.slot_index] = wk.run_rounds(3, poll_timeout_sec=15.0)
            except Exception as exc: w_errs.append(exc)
        threads = [threading.Thread(target=_run_w, args=(w,)) for w in workers]
        for t in threads: t.start()
        c_hist = []
        for r in range(1, 4):
            rec = coord.run_round(timeout_sec=15.0); c_hist.append(rec); model_sizes[r] = len(coord.transport._models[r][0])
        for t in threads: t.join(timeout=15.0)
        assert not w_errs and len(c_hist) == 3 and all(not rec["rolled_back"] for rec in c_hist)
        assert c_hist[0]["use_sparseloco"] is False and c_hist[1]["use_sparseloco"] is True and c_hist[2]["use_sparseloco"] is True
        exp_bytes = sum(model_sizes[r] for r in (0, 1, 2, 3))
        for w in workers:
            assert fetched_by_worker[w.slot_index] == [0, 1, 2, 3] and w.model_fetch_count == 4 and w.model_cache_hit_count == 2 and w.model_bytes_downloaded == exp_bytes
            assert w.loaded_global_round == 3 and w.loaded_global_step == 6 and w.loaded_global_blake3 == c_hist[-1]["model_blake3"]
            assert [r["model_blake3"] for r in w_out[w.slot_index]] == [rec["model_blake3"] for rec in c_hist]
        b3_latest, bytes_before = c_hist[-1]["model_blake3"], workers[0].client.metrics_snapshot().bytes_received
        assert workers[0].client.fetch_global_model_if_changed(3, known_blake3=b3_latest) is None and workers[0].client.metrics_snapshot().bytes_received == bytes_before
        body_full = workers[0].client.fetch_global_model_if_changed(3, known_blake3="f" * 64)
        assert body_full is not None and blake3.blake3(body_full).hexdigest() == b3_latest

    cfg4 = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=8, seqs_per_microbatch=1, use_sparseloco=True); cfg4.logical_worker_slots = 4
    codec4, w4_seeds = _codec_for_config(cfg4), {0: W0_SEED, 1: W1_SEED, 2: W2_SEED, 3: W3_SEED}
    signers4 = {s: pubkey_z32_from_seed(sd) for s, sd in w4_seeds.items()}
    _, _, st4_1, st4_2 = _make_streams(tmp_path, cfg4, ds_b3="d" * 64, salt1=113, salt2=127, n_tokens=2048)
    with CoordinatorDaemon(config=cfg4, stream=st4_1, probe_stream=st4_2, coordinator_seed_32b=COORD_SEED, slot_signers=signers4, wire_codec=codec4, allow_insecure_http=True, canary_secret=bytes.fromhex("77" * 32), mini_probe_cadence=1, min_workers=3) as coord4:
        w4 = {s: WorkerDaemon(slot_index=s, worker_seed_32b=sd, coordinator_url=coord4.base_url, coordinator_pubkey=coord4.coordinator_pubkey, config=cfg4, stream=st4_1, wire_codec=codec4, allow_insecure_http=True) for s, sd in w4_seeds.items()}
        f4: dict[int, list[int]] = {s: [] for s in w4_seeds}
        for s, wk in w4.items():
            wk.client.fetch_global_model = (lambda sl, fn: lambda r, **kw: (f4[sl].append(r), fn(r, **kw))[1])(s, wk.client.fetch_global_model)  # type: ignore[method-assign]
        def _drive(r_idx: int, slots: Sequence[int], c_to: float) -> dict[str, Any]:
            errs: list[Exception] = []; ts = []
            for s in slots:
                def _go(wk: WorkerDaemon = w4[s]) -> None:
                    try: wk.run_round(r_idx, poll_timeout_sec=15.0)
                    except Exception as exc: errs.append(exc)
                t = threading.Thread(target=_go); t.start(); ts.append(t)
            if len(slots) < 4:
                dl = time.monotonic() + 15.0
                while len(coord4.transport._deltas.get(r_idx, {})) < len(slots) and time.monotonic() < dl: time.sleep(0.02)
            rec = coord4.run_round(timeout_sec=c_to)
            for t in ts: t.join(timeout=15.0)
            assert not errs and not rec["rolled_back"]; return rec
        r1 = _drive(1, (0, 1, 2, 3), 15.0); assert w4[3].loaded_global_round == 1 and w4[3].loaded_global_blake3 == r1["model_blake3"]
        r2 = _drive(2, (0, 1, 2), 0.2); assert set(r2["accepted_slots"]) == {0, 1, 2} and w4[3].loaded_global_round == 1
        r3 = _drive(3, (0, 1, 2, 3), 15.0); assert set(r3["accepted_slots"]) == {0, 1, 2, 3}
        for s in (0, 1, 2): assert f4[s] == [0, 1, 2, 3] and w4[s].model_cache_hit_count == 2
        assert f4[3] == [0, 1, 2, 3] and w4[3].model_cache_hit_count == 0 and w4[3].loaded_global_round == 3 and w4[3].loaded_global_step == 6 and w4[3].loaded_global_blake3 == r3["model_blake3"]

    cfg_a = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True); cfg_a.logical_worker_slots = 3; cfg_a.init_seed = 1001
    cfg_b = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True); cfg_b.logical_worker_slots = 3; cfg_b.init_seed = 2002
    with CoordinatorDaemon(config=cfg_a, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers, wire_codec=codec, allow_insecure_http=True) as ca:
        w_res = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=ca.base_url, coordinator_pubkey=ca.coordinator_pubkey, config=cfg_a, stream=st1, wire_codec=codec, allow_insecure_http=True)
        b3_a, _ = w_res.sync_to_global(0); assert w_res.model_fetch_count == 1 and w_res.model_cache_hit_count == 0
        assert w_res.sync_to_global(0)[0] == b3_a and w_res.model_fetch_count == 1 and w_res.model_cache_hit_count == 1
        with pytest.raises(TransportError, match="BLAKE3 digest mismatch"): w_res.sync_to_global(0, expected_step=0, status={"committed_round": 0, "global_step": 0, "committed_model_blake3": "a" * 64})
        assert w_res.loaded_global_blake3 == b3_a and w_res.model_fetch_count == 1
    with CoordinatorDaemon(config=cfg_b, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers, wire_codec=codec, allow_insecure_http=True) as cb:
        w_res.client.base_url = cb.base_url
        b3_b, _ = w_res.sync_to_global(0)
        assert b3_b != b3_a and w_res.loaded_global_blake3 == b3_b and w_res.model_fetch_count == 2 and w_res.model_cache_hit_count == 1

    bad_304_mode = ["forged_sig"]
    class _Evil304(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a: Any) -> None: return
        def do_GET(self) -> None:
            self.send_response(304); self.send_header("X-CK-SHA256", "1" * 64)
            self.send_header("X-CK-BLAKE3", ("2" * 64) if bad_304_mode[0] == "wrong_b3" else ("3" * 64))
            self.send_header("X-CK-Coordinator-Signer", pubkey_z32_from_seed(COORD_SEED))
            self.send_header("X-CK-Coordinator-Signature", b64url_encode_nopad(b"\x01" * 64)); self.end_headers()
    srv304 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Evil304)
    threading.Thread(target=srv304.serve_forever, daemon=True).start()
    try:
        cli304 = SafetensorsHTTPClient(base_url=f"http://127.0.0.1:{srv304.server_address[1]}", codec=codec, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), signer_seed_32b=W0_SEED, slot_index=0, allow_insecure_http=True)
        for m in ("forged_sig", "wrong_b3"):
            bad_304_mode[0] = m
            with pytest.raises(TransportError, match="304 Not Modified"): cli304.fetch_global_model_if_changed(0, known_blake3="3" * 64)
        with pytest.raises(TransportError, match="304"): cli304.fetch_global_model(0)
    finally:
        srv304.shutdown(); srv304.server_close()


def _build_sparseloco_wire_roundtrip_fixture() -> tuple[
    SparseLoCoCodec,
    dict[str, tuple[list[int], list[float]]],
    dict[int, bytes],
    dict[int, dict[str, list[float]]],
    dict[int, int],
    str,
    str,
]:
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    specs = mini_arch.tensor_specs()
    theta_py = {sp.name: (list(sp.shape), [0.5] * sp.numel) for sp in specs}
    k2d = "model.embed_tokens.weight"
    k1d = "model.norm.weight"
    raw_slots: dict[int, dict[str, list[float]]] = {}
    for slot in (0, 1, 2):
        tmap: dict[str, list[float]] = {}
        for sp in specs:
            if sp.ndim == 2:
                vals = [0.0] * sp.numel
                if sp.name == k2d:
                    # Slot 0 selects indices 0..40 (unique at 0, shared with slot 1 at 40, cancels with slot 2 at 1).
                    # Slot 1 selects indices 40..80 (unique at 41..80).
                    # Slot 2 selects index 1 (canceling slot 0) plus 81..120.
                    if slot == 0:
                        vals[0] = 0.4
                        vals[1] = 0.5
                        for idx in range(2, 40):
                            vals[idx] = 0.15 + 0.005 * idx
                        vals[40] = 0.2
                    elif slot == 1:
                        vals[40] = 0.8
                        for idx in range(41, 81):
                            vals[idx] = 0.15 + 0.005 * (idx - 40)
                    else:
                        vals[1] = -0.25
                        for idx in range(81, 121):
                            vals[idx] = -0.15 - 0.005 * (idx - 80)
                else:
                    for idx in range(41):
                        vals[idx + slot * 41] = 0.12 + 0.002 * idx
                tmap[sp.name] = vals
            else:
                if sp.name == k1d:
                    vals1d = [0.0] * sp.numel
                    if slot == 0:
                        vals1d[0] = 0.6
                    vals1d[1] = 0.1 * (slot + 1)
                    tmap[sp.name] = vals1d
                else:
                    tmap[sp.name] = [0.05 * (slot + 1)] * sp.numel
        raw_slots[slot] = tmap
    wire_by_slot = {s: codec.encode_wire(raw_slots[s], k=41) for s in (0, 1, 2)}
    decoded_by_slot = {s: codec.decode_wire_dense(wire_by_slot[s], expected_k=41) for s in (0, 1, 2)}
    return codec, theta_py, wire_by_slot, decoded_by_slot, {0: 100, 1: 300, 2: 200}, k2d, k1d


def test_sparseloco_2d_support_normalized_mean_python_and_wire_codec() -> None:
    """Pure-Python SparseLoCo 2D peer aggregation averages each coordinate over non-zero peers only
    (including negative and canceling coordinates and SparseLoCoCodec peer_wire_bytes round-trips),
    while 1D tensors and dense warmup rounds average over all accepted peers."""
    theta_py = {
        "w2d": ([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "n1d": ([2], [1.0, 1.0]),
    }

    # Coordinate (0,0): only slot 0 non-zero (0.4) yields 0.4 (NOT 0.0666667, i.e. 0.4 * 100/600).
    # Coordinate (0,1): slot 0 (0.2, tok=100) and slot 1 (0.8, tok=300) yields (100*0.2 + 300*0.8)/400 = 0.65.
    # Coordinate (0,2): negative-canceling slot 0 (+0.5, tok=100) and slot 2 (-0.25, tok=200), den > 0, yields 0.0.
    # Coordinate (1,0): all zero yields 0.0 (no NaN/Inf).
    # Coordinate (1,1): all 3 peers non-zero yields (100*0.1 + 300*0.2 + 200*0.4)/600 = 150/600 = 0.25.
    # Coordinate (1,2): single negative peer on slot 0 (-0.4) yields -0.4 (proves != 0 rather than > 0).
    # 1D tensor n1d[0]: only slot 0 non-zero (0.6) yields dense mean 100*0.6/600 = 0.1 (NOT 0.6).
    # 1D tensor n1d[1]: all 3 peers yields (100*0.1 + 300*0.2 + 200*0.3)/600 = 130/600.
    deltas_py = {
        0: {"w2d": [0.4, 0.2, 0.5, 0.0, 0.1, -0.4], "n1d": [0.6, 0.1]},
        1: {"w2d": [0.0, 0.8, 0.0, 0.0, 0.2, 0.0], "n1d": [0.0, 0.2]},
        2: {"w2d": [0.0, 0.0, -0.25, 0.0, 0.4, 0.0], "n1d": [0.0, 0.3]},
    }
    peer_tokens = {0: 100, 1: 300, 2: 200}
    const_eval = lambda th, b: 1.0

    h_py_sp = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_py, peer_deltas=deltas_py, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.0,
        min_accepted_workers=3, wire_mode="sparse",
    )
    assert not h_py_sp.rolled_back and h_py_sp.aggregated_delta is not None
    expected_w2d_sp = [0.4, 0.65, 0.0, 0.0, 0.25, -0.4]
    expected_n1d = [0.1, 130.0 / 600.0]
    assert h_py_sp.aggregated_delta["w2d"] == pytest.approx(expected_w2d_sp, rel=1e-6, abs=1e-6)
    assert h_py_sp.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)

    h_py_dn = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_py, peer_deltas=deltas_py, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.9,
        outer_velocity={k: (sh, [0.0] * len(v)) for k, (sh, v) in theta_py.items()},
        min_accepted_workers=3, wire_mode="dense",
    )
    assert not h_py_dn.rolled_back and h_py_dn.aggregated_delta is not None
    expected_w2d_dn = [40.0 / 600.0, 260.0 / 600.0, 0.0, 0.0, 0.25, -40.0 / 600.0]
    assert h_py_dn.aggregated_delta["w2d"] == pytest.approx(expected_w2d_dn, rel=1e-6, abs=1e-6)
    assert h_py_dn.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)

    # Wire codec round-trip through peer_wire_bytes into support-normalized aggregation.
    codec, theta_wire, wire_by_slot, dec, wire_toks, k2d, k1d = _build_sparseloco_wire_roundtrip_fixture()
    h_wire = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_wire, peer_deltas=None, peer_tokens=wire_toks,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.0,
        min_accepted_workers=3, peer_wire_bytes=wire_by_slot, wire_codec=codec,
        wire_mode="sparse", expected_k=41,
    )
    assert not h_wire.rolled_back and h_wire.aggregated_delta is not None
    agg_2d = h_wire.aggregated_delta[k2d]
    # Disjoint coordinate 0 (only slot 0 non-zero) keeps full slot-0 value rather than 100/600 dilution.
    assert dec[0][k2d][0] != 0.0 and dec[1][k2d][0] == 0.0 and dec[2][k2d][0] == 0.0
    assert agg_2d[0] == pytest.approx(dec[0][k2d][0], rel=1e-6, abs=1e-6)
    # Overlapping coordinate 40 (slots 0 and 1 non-zero) uses token-weighted mean over slots 0 and 1 only.
    assert dec[0][k2d][40] != 0.0 and dec[1][k2d][40] != 0.0 and dec[2][k2d][40] == 0.0
    exp_overlap = (100 * dec[0][k2d][40] + 300 * dec[1][k2d][40]) / 400.0
    assert agg_2d[40] == pytest.approx(exp_overlap, rel=1e-6, abs=1e-6)
    # Shared opposite-sign coordinate 1 (slots 0 and 2 non-zero) uses non-zero denominator 300.
    assert dec[0][k2d][1] > 0.0 and dec[1][k2d][1] == 0.0 and dec[2][k2d][1] < 0.0
    exp_signed = (100 * dec[0][k2d][1] + 200 * dec[2][k2d][1]) / 300.0
    assert agg_2d[1] == pytest.approx(exp_signed, rel=1e-6, abs=1e-6)
    # 1D tensor stays full-quorum dense token-weighted mean.
    exp_1d_0 = (100 * dec[0][k1d][0]) / 600.0
    assert h_wire.aggregated_delta[k1d][0] == pytest.approx(exp_1d_0, rel=1e-6, abs=1e-6)


def test_sparseloco_2d_support_normalized_mean_torch_and_python_parity() -> None:
    """PyTorch screen_round_torch matches pure-Python support-normalized 2D SparseLoCo aggregation
    (including negative-canceling coordinates, dense warmup, and peer_wire codec round-trips)."""
    torch = pytest.importorskip("torch")
    import numpy as np
    from ck_diloco.runner import screen_round_torch

    theta_py = {
        "w2d": ([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        "n1d": ([2], [1.0, 1.0]),
    }
    theta_t = {
        "w2d": torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32),
        "n1d": torch.tensor([1.0, 1.0], dtype=torch.float32),
    }
    outer_v_t = {k: torch.zeros_like(v) for k, v in theta_t.items()}

    # Coordinate (0,0): only slot 0 non-zero (0.4) yields 0.4 (NOT 0.0666667, i.e. 0.4 * 100/600).
    # Coordinate (0,1): slot 0 (0.2, tok=100) and slot 1 (0.8, tok=300) yields (100*0.2 + 300*0.8)/400 = 0.65.
    # Coordinate (0,2): negative-canceling slot 0 (+0.5, tok=100) and slot 2 (-0.25, tok=200), den > 0, yields 0.0.
    # Coordinate (1,0): all zero yields 0.0 (no NaN/Inf).
    # Coordinate (1,1): all 3 peers non-zero yields (100*0.1 + 300*0.2 + 200*0.4)/600 = 150/600 = 0.25.
    # Coordinate (1,2): single negative peer on slot 0 (-0.4) yields -0.4.
    # 1D tensor n1d[0]: only slot 0 non-zero (0.6) yields dense mean 100*0.6/600 = 0.1 (NOT 0.6).
    # 1D tensor n1d[1]: all 3 peers yields (100*0.1 + 300*0.2 + 200*0.3)/600 = 130/600.
    deltas_py = {
        0: {"w2d": [0.4, 0.2, 0.5, 0.0, 0.1, -0.4], "n1d": [0.6, 0.1]},
        1: {"w2d": [0.0, 0.8, 0.0, 0.0, 0.2, 0.0], "n1d": [0.0, 0.2]},
        2: {"w2d": [0.0, 0.0, -0.25, 0.0, 0.4, 0.0], "n1d": [0.0, 0.3]},
    }
    deltas_np = {
        s: {
            "w2d": np.array(d["w2d"], dtype=np.float32).reshape(2, 3),
            "n1d": np.array(d["n1d"], dtype=np.float32),
        }
        for s, d in deltas_py.items()
    }
    peer_tokens = {0: 100, 1: 300, 2: 200}
    const_eval = lambda th, b: 1.0

    # Sparse mode: pure-Python and PyTorch must agree and match support-normalized mean on 2D, dense mean on 1D.
    h_py_sp = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_py, peer_deltas=deltas_py, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.0,
        min_accepted_workers=3, wire_mode="sparse",
    )
    h_t_sp, staged_g_sp, _ = screen_round_torch(
        torch_mod=torch, hygiene=NumericalFaultHygieneGate(), round_idx=1,
        theta_global=theta_t, outer_v=outer_v_t, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.9,
        use_sparseloco=True, min_accepted_workers=3, peer_deltas=deltas_np, materialize_agg=True,
    )
    assert not h_py_sp.rolled_back and h_py_sp.aggregated_delta is not None
    assert not h_t_sp.rolled_back and h_t_sp.aggregated_delta is not None and staged_g_sp is not None
    expected_w2d_sp = [0.4, 0.65, 0.0, 0.0, 0.25, -0.4]
    expected_n1d = [0.1, 130.0 / 600.0]
    assert h_py_sp.aggregated_delta["w2d"] == pytest.approx(expected_w2d_sp, rel=1e-6, abs=1e-6)
    assert h_t_sp.aggregated_delta["w2d"] == pytest.approx(expected_w2d_sp, rel=1e-6, abs=1e-6)
    assert h_py_sp.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)
    assert h_t_sp.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)
    assert staged_g_sp["w2d"].reshape(-1).tolist() == pytest.approx(
        [w - 0.7 * d for w, d in zip(theta_py["w2d"][1], expected_w2d_sp)], rel=1e-6, abs=1e-6
    )

    # Dense warmup mode: 2D and 1D both use full-peer token-weighted mean (0.0 entries count in denominator).
    h_py_dn = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_py, peer_deltas=deltas_py, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.9,
        outer_velocity={k: (sh, [0.0] * len(v)) for k, (sh, v) in theta_py.items()},
        min_accepted_workers=3, wire_mode="dense",
    )
    h_t_dn, _, _ = screen_round_torch(
        torch_mod=torch, hygiene=NumericalFaultHygieneGate(), round_idx=1,
        theta_global=theta_t, outer_v=outer_v_t, peer_tokens=peer_tokens,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.9,
        use_sparseloco=False, min_accepted_workers=3, peer_deltas=deltas_np, materialize_agg=True,
    )
    assert not h_py_dn.rolled_back and h_py_dn.aggregated_delta is not None
    assert not h_t_dn.rolled_back and h_t_dn.aggregated_delta is not None
    expected_w2d_dn = [40.0 / 600.0, 260.0 / 600.0, 0.0, 0.0, 0.25, -40.0 / 600.0]
    assert h_py_dn.aggregated_delta["w2d"] == pytest.approx(expected_w2d_dn, rel=1e-6, abs=1e-6)
    assert h_t_dn.aggregated_delta["w2d"] == pytest.approx(expected_w2d_dn, rel=1e-6, abs=1e-6)
    assert h_py_dn.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)
    assert h_t_dn.aggregated_delta["n1d"] == pytest.approx(expected_n1d, rel=1e-6, abs=1e-6)

    # Wire codec round-trip parity between screen_round_torch(peer_wire=...) and pure-Python peer_wire_bytes.
    codec, theta_wire, wire_by_slot, _, wire_toks, k2d, k1d = _build_sparseloco_wire_roundtrip_fixture()
    theta_wire_t = {k: torch.tensor(vals, dtype=torch.float32).reshape(*sh) for k, (sh, vals) in theta_wire.items()}
    outer_v_wire_t = {k: torch.zeros_like(v) for k, v in theta_wire_t.items()}
    h_py_wire = NumericalFaultHygieneGate().screen_round(
        round_idx=1, theta_prev=theta_wire, peer_deltas=None, peer_tokens=wire_toks,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.0,
        min_accepted_workers=3, peer_wire_bytes=wire_by_slot, wire_codec=codec,
        wire_mode="sparse", expected_k=41,
    )
    h_t_wire, _, _ = screen_round_torch(
        torch_mod=torch, hygiene=NumericalFaultHygieneGate(), round_idx=1,
        theta_global=theta_wire_t, outer_v=outer_v_wire_t, peer_tokens=wire_toks,
        eval_loss_fn=const_eval, probe_batch=[], outer_lr=0.7, outer_momentum=0.9,
        use_sparseloco=True, min_accepted_workers=3, peer_wire=wire_by_slot, wire_codec=codec,
        expected_k=41, materialize_agg=True,
    )
    assert not h_py_wire.rolled_back and h_py_wire.aggregated_delta is not None
    assert not h_t_wire.rolled_back and h_t_wire.aggregated_delta is not None
    assert h_t_wire.aggregated_delta[k2d] == pytest.approx(h_py_wire.aggregated_delta[k2d], rel=1e-6, abs=1e-6)
    assert h_t_wire.aggregated_delta[k1d] == pytest.approx(h_py_wire.aggregated_delta[k1d], rel=1e-6, abs=1e-6)
