# SPDX-License-Identifier: Apache-2.0
"""Workstream C4 tests: round-window DoS fix, dynamic SBOM/dataset license closure, strict BEP 52 wire, dense-warmup Nesterov, TLS/mTLS multi-host daemons, commit-reveal canary, and mini-probes."""

from __future__ import annotations

import copy, hashlib, json, os, socket, ssl, struct, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.crypto import b64url_encode_nopad, ed25519_sign
from ck_core.jcs import canonicalize_jcs
from ck_diloco.checkpoint import (
    CheckpointError, _default_cyclonedx_sbom, derive_transitive_license_closure,
    load_and_verify_checkpoint, save_four_slot_checkpoint,
)
from ck_diloco.codec import ModelArchSpec, SparseLoCoCodec, encode_safetensors_dict, pack_f32_bytes
from ck_diloco.daemon import CoordinatorDaemon, WorkerDaemon, _codec_for_config
from ck_diloco.parity import (
    DEFAULT_BEP19_RANGE_CHUNK_BYTES, PARITY_PROFILES,
    _verify_bep52_peer, _verify_https_mirror, _verify_spdx_and_sbom, verify_checkpoint_parity,
)
from ck_diloco.records import pubkey_z32_from_seed, sign_public_record
from ck_diloco.runner import (
    CanaryCommitReveal, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner,
    micro_forward_and_grad,
)
from ck_diloco.spdx_gate import build_permissive_dataset
from ck_diloco.transport import (
    HivemindTransportAdapter, SafetensorsHTTPClient, SafetensorsHTTPTransport,
    TransportError, _delta_preimage_v2,
)
from test_ck_diloco_runtime_parity import (
    COMMIT_40, COORD_SEED, W0_SEED, W1_SEED, W2_SEED,
    _make_project_and_experiment, _make_tok16_shard,
    _serve_bep19_range_mirror, _serve_bep52_peer, _serve_standard_bep52_bt_peer,
)

W3_SEED = bytes.fromhex("55" * 32)
ROGUE_SEED = bytes.fromhex("99" * 32)


def _generate_mtls_certs(cert_dir: Path) -> dict[str, Path | str]:
    cert_dir.mkdir(parents=True, exist_ok=True)
    ca_key, ca_crt = cert_dir / "ca.key", cert_dir / "ca.crt"
    srv_key, srv_csr, srv_crt = cert_dir / "server.key", cert_dir / "server.csr", cert_dir / "server.crt"
    cli_key, cli_csr, cli_crt = cert_dir / "client.key", cert_dir / "client.csr", cert_dir / "client.crt"
    other_ca_key, other_ca_crt = cert_dir / "other_ca.key", cert_dir / "other_ca.crt"
    bad_cli_key, bad_cli_csr, bad_cli_crt = cert_dir / "bad_client.key", cert_dir / "bad_client.csr", cert_dir / "bad_client.crt"
    srv_ext = cert_dir / "srv.ext"
    srv_ext.write_text("subjectAltName=IP:127.0.0.1,DNS:localhost\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n", encoding="ascii")
    cli_ext = cert_dir / "cli.ext"
    cli_ext.write_text("basicConstraints=CA:FALSE\nkeyUsage=digitalSignature\nextendedKeyUsage=clientAuth\n", encoding="ascii")

    def _run(*cmd: str) -> None:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    _run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key), "-out", str(ca_crt), "-days", "2", "-subj", "/CN=ck-test-ca")
    _run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(srv_key), "-out", str(srv_csr), "-subj", "/CN=127.0.0.1")
    _run("openssl", "x509", "-req", "-in", str(srv_csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(srv_crt), "-days", "2", "-extfile", str(srv_ext))
    _run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(cli_key), "-out", str(cli_csr), "-subj", "/CN=ck-worker-client")
    _run("openssl", "x509", "-req", "-in", str(cli_csr), "-CA", str(ca_crt), "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(cli_crt), "-days", "2", "-extfile", str(cli_ext))
    _run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(other_ca_key), "-out", str(other_ca_crt), "-days", "2", "-subj", "/CN=ck-untrusted-ca")
    _run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(bad_cli_key), "-out", str(bad_cli_csr), "-subj", "/CN=ck-rogue-client")
    _run("openssl", "x509", "-req", "-in", str(bad_cli_csr), "-CA", str(other_ca_crt), "-CAkey", str(other_ca_key), "-CAcreateserial", "-out", str(bad_cli_crt), "-days", "2", "-extfile", str(cli_ext))
    der = ssl.PEM_cert_to_DER_cert(srv_crt.read_text(encoding="ascii"))
    return {
        "ca_crt": ca_crt, "srv_crt": srv_crt, "srv_key": srv_key,
        "cli_crt": cli_crt, "cli_key": cli_key,
        "bad_cli_crt": bad_cli_crt, "bad_cli_key": bad_cli_key,
        "srv_pin": hashlib.sha256(der).hexdigest(),
    }


def _serve_json_fake_bt_peer(manifest: dict[str, Any]) -> tuple[socket.socket, threading.Event, str]:
    """Fake non-BEP52 JSON-framed TCP server that must NEVER mint btih-v2 reachable=True."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    srv.settimeout(0.1)
    stop_ev = threading.Event()
    payload = json.dumps({"ok": True, "reachable": True, "bundle_merkle_blake3": manifest["bundle_merkle_blake3"]}).encode("utf-8") + b"\n"

    def _loop() -> None:
        while not stop_ev.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(1.0)
                try:
                    conn.recv(1024)
                except OSError:
                    pass
                conn.sendall(payload)
            except OSError:
                pass
            finally:
                conn.close()

    threading.Thread(target=_loop, daemon=True).start()
    return srv, stop_ev, f"127.0.0.1:{srv.getsockname()[1]}"


def _build_test_dataset_manifest(tmp_path: Path, *, seed_32b: bytes) -> dict[str, Any]:
    def _mk_doc(source: str, doc_id: str, lic: str, text: str, pd_prov: str | None = None) -> dict[str, Any]:
        ev = {"source": source, "license": lic}
        ev_sha = hashlib.sha256(canonicalize_jcs(ev)).hexdigest()
        d: dict[str, Any] = {
            "source": source, "doc_id": doc_id, "text": text, "license": lic,
            "source_commit_sha": COMMIT_40, "snapshot_identifier": f"{source}-2026-12",
            "source_url": f"https://data.example.org/common-pile-v0.1/{source}",
            "title": f"Doc {doc_id}", "author": "Example Author",
            "copyright_notice": "Copyright (c) Example Author 2026",
            "provenance_evidence": ev, "provenance_evidence_sha256": ev_sha,
        }
        if pd_prov is not None:
            d["public_domain_provenance"] = pd_prov
        return d

    # Include multiple docs across both licenses so Pool 1 deterministically holds both CC-BY-4.0 and CC0-1.0 shards.
    docs = [
        _mk_doc("arxiv_papers", f"ccby-{i}", "CC-BY-4.0", f"Open scientific paper number {i} for Common Knowledge permissive corpus pretraining. " * 4)
        for i in range(12)
    ] + [
        _mk_doc("pubmed", f"cc0-{i}", "CC0-1.0", f"Public domain biomedical article number {i} dedicated under CC0 terms. " * 4, pd_prov="cc0_dedication")
        for i in range(12)
    ]
    res = build_permissive_dataset(
        docs,
        output_dir=tmp_path / "ds_out",
        project_slug="olmicro-150m-diloco",
        seed_32b=seed_32b,
        created_at_micros=1_797_768_500_000_000,
        dataset_name="c4-permissive-ds",
        aggregate_license_spdx="CC-BY-4.0",
    )
    return res["manifest"]


def test_c4_1_round_window_future_eviction_dos_blocked_http_and_hivemind() -> None:
    """Closure 1: Future-round worker submissions never advance high_water_round or evict active-round state."""
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    tensors = {sp.name: [((i % 19) - 9) * 0.05 for i in range(sp.numel)] for sp in mini_arch.tensor_specs()}
    dense_wire = codec.encode_dense_bf16_wire(tensors)
    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    budget = len(dense_wire) * 3 + 2048

    with SafetensorsHTTPTransport(
        codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk,
        max_buffered_rounds=2, max_delta_content_length=len(dense_wire) + 512,
        max_round_buffered_bytes=budget, max_total_buffered_bytes=budget,
    ) as tx:
        # Honest worker 0 submits active round 1 delta.
        tx.send_delta(1, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")
        assert tx._win.high_water_round == 0 and tx._win.active_round == 1

        # Out-of-window future rounds (3, 1000, 10_000_000) fail closed without advancing high_water_round or evicting round 1.
        for bad_round in (3, 1000, 10_000_000):
            with pytest.raises(TransportError, match="409"):
                tx.send_delta(bad_round, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        assert tx._win.high_water_round == 0 and 0 in tx._deltas[1]

        # Even a valid in-window speculative future round (round 2) CANNOT advance high_water_round or evict round 1.
        tx.send_delta(2, 1, dense_wire, step=10, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        tx.send_delta(2, 2, dense_wire, step=10, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
        assert tx._win.high_water_round == 0 and tx._win.active_round == 1 and 0 in tx._deltas[1]

        # Under tight global budget (3 deltas max), honest active-round workers (slots 1 & 2) reclaim speculative round 2 and succeed!
        tx.send_delta(1, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
        tx.send_delta(1, 2, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
        assert sorted(tx._deltas[1].keys()) == [0, 1, 2]
        assert tx._win.high_water_round == 0

        # Only coordinator commit_round advances high_water_round to 1 and opens [2, 3].
        collected = tx.collect_round_deltas(1, [0, 1, 2], min_workers=3, timeout_sec=2.0, finalize=False)
        assert len(collected) == 3 and tx._win.high_water_round == 0
        tx.commit_round(1)
        assert tx._win.high_water_round == 1 and tx._win.active_round == 2 and 1 not in tx._deltas
        with pytest.raises(TransportError, match="409"):
            tx.send_delta(1, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")
        with pytest.raises(TransportError, match="409"):
            tx.send_delta(4, 0, dense_wire, step=20, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")

    # Verify identical non-evicting guarantee on HivemindTransportAdapter (offline store).
    hm = HivemindTransportAdapter(
        codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk,
        live_dht=False, max_buffered_rounds=2, max_delta_content_length=len(dense_wire) + 512,
        max_round_buffered_bytes=budget, max_total_buffered_bytes=budget,
    )
    hm.send_delta(1, 0, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W0_SEED, wire_mode="dense")
    with pytest.raises(TransportError, match="out-of-window future round"):
        hm.send_delta(500, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
    hm.send_delta(2, 1, dense_wire, step=10, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
    assert hm._win.high_water_round == 0 and 0 in hm._deltas[1]
    hm.send_delta(1, 1, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W1_SEED, wire_mode="dense")
    hm.send_delta(1, 2, dense_wire, step=5, tokens_processed=1024, signer_seed_32b=W2_SEED, wire_mode="dense")
    hm.collect_round_deltas(1, [0, 1, 2], min_workers=3, finalize=True)
    assert hm._win.high_water_round == 1


def test_c4_2_dynamic_sbom_and_dataset_license_closure_and_parity_gate(tmp_path: Path) -> None:
    """Closure 2: transitive_license_closure derives dynamically from CycloneDX SBOM + DatasetManifests and fails closed on forbidden or forged licenses."""
    ds_manifest = _build_test_dataset_manifest(tmp_path, seed_32b=COORD_SEED)
    ds_b3 = blake3.blake3(canonicalize_jcs(ds_manifest)).hexdigest()
    proj, exp = _make_project_and_experiment(COORD_SEED)
    # Bind ExperimentRecord dataset_manifest_ref to our real signed DatasetManifest!
    exp_body = copy.deepcopy({k: v for k, v in exp.items() if k != "signature"})
    ds_raw_jcs = canonicalize_jcs(ds_manifest)
    exp_body["dataset_manifest_ref"].update({
        "dataset_urn": ds_manifest["dataset_urn"],
        "manifest_uri": f"pubky://{ds_manifest['author_pubkey']}{ds_manifest['signature']['canonical_storage_path']}",
        "record_blake3": ds_b3,
        "sha256": hashlib.sha256(ds_raw_jcs).hexdigest(),
        "blake3": ds_b3,
        "byte_length": len(ds_raw_jcs),
    })
    exp_bound = sign_public_record(exp_body, exp["signature"]["canonical_storage_path"], COORD_SEED)

    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", salt=3), _make_tok16_shard(tmp_path / "p2.tok16", salt=11)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2)

    ckpt_dir = tmp_path / "ckpt_dynamic_lic"
    manifest, _ = runner.save_checkpoint(
        checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp_bound,
        dataset_manifests=[ds_manifest], seed_32b=COORD_SEED,
        created_at_micros=1_797_772_500_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40,
    )
    tlc = manifest["transitive_license_closure"]
    # Real SBOM contains typing_extensions (PSF-2.0) and real DatasetManifest contains CC-BY-4.0 + CC0-1.0!
    assert tlc["first_party_spdx"] == "Apache-2.0"
    assert "PSF-2.0" in tlc["third_party_code_spdx_set"]
    assert set(tlc["dataset_and_base_weights_spdx_set"]) == {"Apache-2.0", "CC-BY-4.0", "CC0-1.0"}

    loaded = load_and_verify_checkpoint(ckpt_dir, manifest, expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED))
    assert _verify_spdx_and_sbom(manifest, loaded["loaded_raw"]) == (True, True)

    # Forged transitive_license_closure omitting a real SBOM license (e.g. reverting to old hardcoded list) fails closed in parity.py!
    forged_m = copy.deepcopy(manifest)
    forged_m["transitive_license_closure"]["third_party_code_spdx_set"] = ["Apache-2.0", "MIT", "BSD-3-Clause"]
    assert _verify_spdx_and_sbom(forged_m, loaded["loaded_raw"]) == (False, True)

    # Forged transitive_license_closure omitting CC0-1.0 from DatasetManifest fails closed in parity.py!
    forged_ds_m = copy.deepcopy(manifest)
    forged_ds_m["transitive_license_closure"]["dataset_and_base_weights_spdx_set"] = ["Apache-2.0"]
    assert _verify_spdx_and_sbom(forged_ds_m, loaded["loaded_raw"]) == (False, True)

    # Forbidden copyleft / MPL / NC / unknown licenses in SBOM fail closed in both derive_transitive_license_closure and parity.py!
    base_sbom = json.loads(_default_cyclonedx_sbom().decode("utf-8"))
    for bad_lic in ("GPL-3.0-only", "MPL-2.0", "CC-BY-NC-4.0", "NOASSERTION", "LicenseRef-Custom"):
        bad_sbom = copy.deepcopy(base_sbom)
        bad_sbom["components"][0]["licenses"] = [{"expression": bad_lic}]
        bad_sbom_raw = json.dumps(bad_sbom, sort_keys=True).encode("utf-8")
        with pytest.raises(CheckpointError, match="failed OL9 third_party_code license gate"):
            derive_transitive_license_closure(bad_sbom_raw, dataset_manifests=[ds_manifest], experiment_record=exp_bound)
        bad_m = copy.deepcopy(manifest)
        bad_m["transitive_license_closure"]["sbom_blake3"] = blake3.blake3(bad_sbom_raw).hexdigest()
        assert _verify_spdx_and_sbom(bad_m, {**loaded["loaded_raw"], "meta/cyclonedx-sbom.json": bad_sbom_raw}) == (False, False)

    # Forbidden DatasetManifest licenses (CC-BY-NC-4.0, CC-BY-SA-4.0, allow_non_commercial=True, missing public_domain_provenance) fail closed!
    valid_sbom_raw = _default_cyclonedx_sbom()
    for mut in (
        lambda d: d.__setitem__("allow_non_commercial", True),
        lambda d: d.__setitem__("aggregate_license_spdx", "CC-BY-NC-4.0"),
        lambda d: d["shards"][0]["provenance"].__setitem__("license_spdx", "CC-BY-SA-4.0"),
        lambda d: d["shards"][0]["provenance"].__setitem__("license_spdx", "CC0-1.0"),  # lacks public_domain_provenance
    ):
        bad_ds = copy.deepcopy(ds_manifest)
        bad_ds.pop("signature", None)
        mut(bad_ds)
        with pytest.raises(CheckpointError):
            derive_transitive_license_closure(valid_sbom_raw, dataset_manifests=[bad_ds], experiment_record=exp_bound)
        assert _verify_spdx_and_sbom(manifest, loaded["loaded_raw"], dataset_manifests=[bad_ds]) == (False, True)

    # End-to-end verify_checkpoint_parity surfaces "license_violation" when dataset_manifests carries a forbidden license.
    ref_trace = runner.run_steps(5)
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    bt_srv, bt_stop, bt_addr, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    try:
        bad_ds = copy.deepcopy(ds_manifest)
        bad_ds.pop("signature", None)
        bad_ds["shards"][0]["provenance"]["license_spdx"] = "CC-BY-NC-4.0"
        res_bad = verify_checkpoint_parity(
            checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest,
            dataset_shard_paths=[s1], probe_shard_paths=[s2],
            reference_trace=ref_trace, resumed_steps=5, test_profile="smoke",
            expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED),
            dataset_manifests=[bad_ds],
            bt_peer_addr=bt_addr, https_mirror_url=http_url, allow_loopback_http=True,
        )
        assert not res_bad["passed"] and "license_violation" in res_bad["failure_reasons"]
    finally:
        http_srv.shutdown(); http_srv.server_close()
        bt_stop.set(); bt_srv.close()


def test_c4_3_bep52_rejects_custom_json_and_legacy_ascii_mocks(tmp_path: Path) -> None:
    """Closure 3: btih-v2 reachable=True requires standard BEP 52 wire exchange; JSON and legacy GET_BLOCK mocks fail closed."""
    proj, exp = _make_project_and_experiment(COORD_SEED)
    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", salt=5), _make_tok16_shard(tmp_path / "p2.tok16", salt=13)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2)
    ckpt_dir = tmp_path / "ckpt_bep52"
    manifest, _ = runner.save_checkpoint(
        checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp,
        seed_32b=COORD_SEED, created_at_micros=1_797_772_600_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40,
    )
    ref_trace = runner.run_steps(5)
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    ih_v2 = str(bt_loc["infohash_v2"])
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    json_srv, json_stop, json_addr = _serve_json_fake_bt_peer(manifest)
    legacy_srv, legacy_stop, legacy_addr = _serve_bep52_peer(ckpt_dir, ih_v2)
    std_srv, std_stop, std_addr, std_cnt = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    try:
        # Both custom JSON-framed TCP mock AND legacy GET_BLOCK mock MUST fail closed!
        assert _verify_bep52_peer(json_addr, manifest, allow_loopback=True, timeout_sec=3.0) == (False, 0)
        assert _verify_bep52_peer(legacy_addr, manifest, allow_loopback=True, timeout_sec=3.0) == (False, 0)
        for fake_addr in (json_addr, legacy_addr):
            res_fake = verify_checkpoint_parity(
                checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest,
                dataset_shard_paths=[s1], probe_shard_paths=[s2],
                reference_trace=ref_trace, resumed_steps=5, test_profile="smoke",
                expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED),
                bt_peer_addr=fake_addr, https_mirror_url=http_url, allow_loopback_http=True,
            )
            assert not res_fake["passed"] and "locator_unavailable" in res_fake["failure_reasons"]
            assert res_fake["locators_verified"][0]["scheme"] == "btih-v2"
            assert res_fake["locators_verified"][0]["reachable"] is False
            assert res_fake["locators_verified"][0]["observed_peer_count"] == 0
            assert res_fake["locators_verified"][0]["bytes_verified"] == 0

        # Standard BEP 52 BitTorrent v2 peer succeeds on a single standard wire connection.
        res_std = verify_checkpoint_parity(
            checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest,
            dataset_shard_paths=[s1], probe_shard_paths=[s2],
            reference_trace=ref_trace, resumed_steps=5, test_profile="smoke",
            expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED),
            bt_peer_addr=std_addr, https_mirror_url=http_url, allow_loopback_http=True,
        )
        assert res_std["passed"] and res_std["locators_verified"][0]["reachable"] is True and std_cnt[0] == 1
    finally:
        http_srv.shutdown(); http_srv.server_close()
        for ev, s in ((json_stop, json_srv), (legacy_stop, legacy_srv), (std_stop, std_srv)):
            ev.set(); s.close()


def test_c4_4_dense_warmup_outer_nesterov_momentum_activation(tmp_path: Path) -> None:
    """Closure 4: Dense warmup rounds (step <= ef_warmup_steps) activate full outer Nesterov momentum (mu=0.9) even when use_sparseloco=True."""
    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", salt=17), _make_tok16_shard(tmp_path / "p2.tok16", salt=23)
    # 1. Pure-Python path: inner_steps_h=2, ef_warmup_steps=4 => rounds 1 (step 2) and 2 (step 4) are dense warmup; round 3 (step 6) is SparseLoCo!
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=4)
    assert cfg.use_sparseloco is True and cfg.outer_momentum == 0.9
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, canary_secret=bytes.fromhex("11" * 32))
    theta_0 = copy.deepcopy(runner.model_weights)

    tr1 = runner.run_steps(2)
    assert tr1[-1]["outer_synced"] is True and tr1[-1]["sparseloco_active"] is False
    agg_1 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert agg_1 is not None
    # Verify outer Nesterov velocity buffer v_1 == agg_1 (non-zero!) and theta_1 == theta_0 - outer_lr * (agg_1 + mu * v_1).
    v1_norm = sum(x * x for _, vals in runner.outer_opt_state.values() for x in vals)
    assert v1_norm > 1e-12
    for k, (_, w0) in theta_0.items():
        v1_exp = agg_1[k]
        w1_nesterov = [w - cfg.outer_lr * (d + cfg.outer_momentum * v) for w, d, v in zip(w0, agg_1[k], v1_exp)]
        w1_plain = [w - cfg.outer_lr * d for w, d in zip(w0, agg_1[k])]
        assert runner.outer_opt_state[k][1] == pytest.approx(v1_exp, rel=1e-6, abs=1e-7)
        assert runner.model_weights[k][1] == pytest.approx(w1_nesterov, rel=1e-6, abs=1e-7)
        assert max(abs(a - b) for a, b in zip(runner.model_weights[k][1], w1_plain)) > 1e-5

    # Round 2 (step 4, still dense warmup): velocity accumulates v_2 = mu * v_1 + agg_2.
    v1_saved = copy.deepcopy(runner.outer_opt_state)
    theta_1 = copy.deepcopy(runner.model_weights)
    tr2 = runner.run_steps(2)
    assert tr2[-1]["outer_synced"] is True and tr2[-1]["sparseloco_active"] is False
    agg_2 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert agg_2 is not None
    for k, (_, w1) in theta_1.items():
        v2_exp = [cfg.outer_momentum * vp + d for vp, d in zip(v1_saved[k][1], agg_2[k])]
        w2_exp = [w - cfg.outer_lr * (d + cfg.outer_momentum * v) for w, d, v in zip(w1, agg_2[k], v2_exp)]
        assert runner.outer_opt_state[k][1] == pytest.approx(v2_exp, rel=1e-6, abs=1e-7)
        assert runner.model_weights[k][1] == pytest.approx(w2_exp, rel=1e-6, abs=1e-7)

    # Round 3 (step 6 > ef_warmup_steps=4): SparseLoCo activates; plain outer step (theta_3 = theta_2 - outer_lr * agg_3) and outer_opt_state is not mutated.
    v2_saved = copy.deepcopy(runner.outer_opt_state)
    theta_2 = copy.deepcopy(runner.model_weights)
    tr3 = runner.run_steps(2)
    assert tr3[-1]["outer_synced"] is True and tr3[-1]["sparseloco_active"] is True
    agg_3 = runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert agg_3 is not None
    for k, (_, w2) in theta_2.items():
        w3_exp = [w - cfg.outer_lr * d for w, d in zip(w2, agg_3[k])]
        assert runner.outer_opt_state[k][1] == pytest.approx(v2_saved[k][1], rel=1e-6, abs=1e-7)
        assert runner.model_weights[k][1] == pytest.approx(w3_exp, rel=1e-6, abs=1e-7)

    # 2. Torch fast path (_perform_outer_sync_torch_fast) when torch is installed!
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    ts1, ts2 = _make_tok16_shard(tmp_path / "tp1.tok16", vocab_size=64, n_tokens=2048, salt=31), _make_tok16_shard(tmp_path / "tp2.tok16", vocab_size=64, n_tokens=2048, salt=37)
    t_cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=4, seqs_per_microbatch=1, use_sparseloco=True)
    tst1 = DeterministicTokenStream([ts1], vocab_size=64, seq_len=8, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1)
    tst2 = DeterministicTokenStream([ts2], vocab_size=64, seq_len=8, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1)
    tr_runner = DiLoCoRunner(t_cfg, tst1, probe_stream=tst2, use_torch_backend=True, canary_secret=bytes.fromhex("22" * 32))
    t0_w = {k: v.detach().clone() for k, v in tr_runner._torch_global.items()}
    tr_out1 = tr_runner.run_steps(2)
    assert tr_out1[-1]["outer_synced"] is True and tr_out1[-1]["sparseloco_active"] is False
    t_agg1 = tr_runner.last_hygiene_result.aggregated_delta  # type: ignore[union-attr]
    assert t_agg1 is not None
    v_torch_norm = sum(float((t * t).sum().item()) for t in tr_runner._torch_outer_v.values())
    assert v_torch_norm > 1e-12
    for k, w0_t in t0_w.items():
        agg_t = torch.tensor(t_agg1[k], dtype=torch.float32).reshape(w0_t.shape)
        exp_w1 = w0_t - t_cfg.outer_lr * (agg_t + t_cfg.outer_momentum * agg_t)
        assert torch.allclose(tr_runner._torch_outer_v[k], agg_t, atol=1e-6, rtol=1e-5)
        assert torch.allclose(tr_runner._torch_global[k], exp_w1, atol=1e-5, rtol=1e-4)


def test_c4_5a_tls_mtls_pinning_forged_sig_replay_nonce_and_header_caps(tmp_path: Path) -> None:
    """Closure 5A: HTTPS/TLS, cert pinning, mTLS, forged worker signature rejection, PUT replay nonce rejection, and header caps."""
    certs = _generate_mtls_certs(tmp_path / "certs")
    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", salt=41), _make_tok16_shard(tmp_path / "p2.tok16", salt=43)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    cfg.logical_worker_slots = 3
    cfg.microbatches_per_step = 6
    codec = _codec_for_config(cfg)
    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)

    # Plaintext HTTP refused by default on SafetensorsHTTPClient and non-loopback SafetensorsHTTPTransport.
    with pytest.raises(TransportError, match="requires https://"):
        SafetensorsHTTPClient(base_url="http://127.0.0.1:9999", codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED)
    with pytest.raises(TransportError, match="refusing plaintext HTTP"):
        SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, host="0.0.0.0")

    sample_tensors = {sp.name: [0.01] * sp.numel for sp in codec.specs}
    sample_wire = codec.encode_dense_bf16_wire(sample_tensors)
    wrong_pin = "0" * 64

    with CoordinatorDaemon(
        config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=slot_signers,
        wire_codec=codec, host="127.0.0.1", port=0,
        tls_certfile=certs["srv_crt"], tls_keyfile=certs["srv_key"], tls_client_cafile=certs["ca_crt"],
        canary_secret=bytes.fromhex("33" * 32), mini_probe_cadence=1,
    ) as coord:
        assert coord.base_url.startswith("https://")
        assert coord.server_cert_sha256 == certs["srv_pin"]

        # 1. Wrong cert pin fails closed prior to sending HTTP bytes!
        bad_pin_cli = SafetensorsHTTPClient(
            base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED,
            slot_index=0, pinned_cert_sha256=wrong_pin,
            tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"],
        )
        with pytest.raises(TransportError, match="pin mismatch"):
            bad_pin_cli.fetch_status()

        # 2. Missing or untrusted mTLS client cert fails closed at TLS handshake!
        no_mtls_cli = SafetensorsHTTPClient(
            base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED,
            slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]),
        )
        with pytest.raises(TransportError):
            no_mtls_cli.fetch_status()
        bad_mtls_cli = SafetensorsHTTPClient(
            base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED,
            slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]),
            tls_client_certfile=certs["bad_cli_crt"], tls_client_keyfile=certs["bad_cli_key"],
        )
        with pytest.raises(TransportError):
            bad_mtls_cli.fetch_status()

        # 3. Valid mTLS + CA + pinned cert client succeeds on coordinator-signed GET /status and GET /model/0.
        ok_cli = SafetensorsHTTPClient(
            base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=W0_SEED,
            slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]),
            tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"],
        )
        st = ok_cli.fetch_status()
        assert st["active_round"] == 1 and st["committed_round"] == 0
        # Canary commitment exposes hash ONLY (never indices or salt before round closes!).
        assert "commitment_blake3" in st["canary_commitment"] and "indices" not in st["canary_commitment"] and "salt_hex" not in st["canary_commitment"]
        assert len(ok_cli.fetch_global_model(0)) > 0

        # 4. Forged worker Ed25519 signature (corrupted sig bytes & rogue signer) rejected fail-closed with 403!
        rogue_cli = SafetensorsHTTPClient(
            base_url=coord.base_url, codec=codec, coordinator_pubkey=coord_pk, signer_seed_32b=ROGUE_SEED,
            slot_index=0, tls_cafile=certs["ca_crt"], pinned_cert_sha256=str(certs["srv_pin"]),
            tls_client_certfile=certs["cli_crt"], tls_client_keyfile=certs["cli_key"],
        )
        with pytest.raises(TransportError, match="403"):
            rogue_cli.send_delta(1, 0, sample_wire, step=2, tokens_processed=192, wire_mode="dense")

        # Direct HTTPS PUT with valid worker signer header but forged Ed25519 signature -> 403!
        sha_h, b3_h = hashlib.sha256(sample_wire).hexdigest(), blake3.blake3(sample_wire).hexdigest()
        req_ts, nonce = int(time.time()), "a1b2c3d4e5f60718a1b2c3d4e5f60718"
        forged_sig = b64url_encode_nopad(b"\x01" * 64)
        tls_ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(certs["ca_crt"]))
        tls_ctx.load_cert_chain(certfile=str(certs["cli_crt"]), keyfile=str(certs["cli_key"]))
        req_forged = urllib.request.Request(
            f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT",
            headers={
                "Content-Length": str(len(sample_wire)), "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h,
                "X-CK-Step": "2", "X-CK-Tokens": "192", "X-CK-Mode": "dense",
                "X-CK-Signer": slot_signers[0], "X-CK-Request-Timestamp": str(req_ts),
                "X-CK-Request-Nonce": nonce, "X-CK-Signature": forged_sig,
            },
        )
        with pytest.raises(urllib.error.HTTPError) as e_forged:
            urllib.request.urlopen(req_forged, context=tls_ctx)
        assert e_forged.value.code == 403

        # 5. Valid signed PUT with nonce succeeds; exact replay of the same signed PUT nonce fails closed with 409!
        good_sig = b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage_v2(1, 0, 2, 192, "dense", sha_h, b3_h, req_ts, nonce)))
        hdrs_good = {
            "Content-Length": str(len(sample_wire)), "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h,
            "X-CK-Step": "2", "X-CK-Tokens": "192", "X-CK-Mode": "dense",
            "X-CK-Signer": slot_signers[0], "X-CK-Request-Timestamp": str(req_ts),
            "X-CK-Request-Nonce": nonce, "X-CK-Signature": good_sig,
        }
        with urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT", headers=hdrs_good), context=tls_ctx) as r_ok:
            assert r_ok.status == 200
        with pytest.raises(urllib.error.HTTPError) as e_replay:
            urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/delta/1/0", data=sample_wire, method="PUT", headers=hdrs_good), context=tls_ctx)
        assert e_replay.value.code == 409

        # 6. Oversized HTTP header count (> 64) rejected with 431!
        spam_hdrs = {f"X-Spam-{i}": "v" * 20 for i in range(70)}
        with pytest.raises(urllib.error.HTTPError) as e_hdr:
            urllib.request.urlopen(urllib.request.Request(f"{coord.base_url}/status", method="GET", headers=spam_hdrs), context=tls_ctx)
        assert e_hdr.value.code == 431


def test_c4_5b_multiprocess_tls_coordinator_and_worker_daemons_and_canary_wot_flags(tmp_path: Path) -> None:
    """Closure 5B: Real multi-process `python -m ck_diloco.daemon coordinator|worker` over HTTPS/mTLS with per-host key isolation, commit-reveal canary, and wot_flags."""
    certs = _generate_mtls_certs(tmp_path / "mp_certs")
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    s1 = _make_tok16_shard(tmp_path / "pool1.tok16", vocab_size=64, n_tokens=2048, salt=53)
    s2 = _make_tok16_shard(tmp_path / "pool2.tok16", vocab_size=64, n_tokens=2048, salt=59)
    cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=6, seqs_per_microbatch=1, use_sparseloco=True)
    cfg.logical_worker_slots = 3
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), sort_keys=True), encoding="utf-8")

    # Separate per-host Ed25519 seed files: workers NEVER receive coord.seed!
    coord_seed_p = tmp_path / "coord.seed"
    coord_seed_p.write_text(COORD_SEED.hex(), encoding="ascii")
    w_seeds = {0: W0_SEED, 1: W1_SEED, 2: W2_SEED}
    w_seed_paths = {}
    slot_signers = {}
    for s, sd in w_seeds.items():
        p = tmp_path / f"worker_{s}.seed"
        p.write_text(sd.hex(), encoding="ascii")
        w_seed_paths[s] = p
        slot_signers[str(s)] = pubkey_z32_from_seed(sd)
    signers_path = tmp_path / "slot_signers.json"
    signers_path.write_text(json.dumps(slot_signers, sort_keys=True), encoding="utf-8")
    ready_file = tmp_path / "coord.ready.json"
    coord_summary_p = tmp_path / "coord_summary.json"

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "python")}
    coord_proc = subprocess.Popen(
        [
            sys.executable, "-B", "-m", "ck_diloco.daemon", "coordinator",
            "--config-json", str(cfg_path), "--shard", str(s1), "--probe-shard", str(s2),
            "--coordinator-seed-file", str(coord_seed_p), "--slot-signers-json", str(signers_path),
            "--host", "127.0.0.1", "--port", "0",
            "--tls-cert", str(certs["srv_crt"]), "--tls-key", str(certs["srv_key"]),
            "--tls-client-ca", str(certs["ca_crt"]),
            "--rounds", "2", "--min-workers", "3", "--mini-probe-cadence", "1",
            "--canary-secret-hex", "44" * 32,
            "--ready-file", str(ready_file), "--out-summary", str(coord_summary_p), "--linger-sec", "1.0",
        ],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    worker_procs: list[subprocess.Popen[str]] = []
    try:
        deadline = time.monotonic() + 15.0
        while not ready_file.exists():
            assert coord_proc.poll() is None, f"coordinator exited early: {coord_proc.stderr.read() if coord_proc.stderr else ''}"
            assert time.monotonic() < deadline, "timed out waiting for coordinator ready_file"
            time.sleep(0.05)
        ready = json.loads(ready_file.read_text(encoding="utf-8"))
        assert ready["base_url"].startswith("https://")
        assert ready["server_cert_sha256"] == certs["srv_pin"]

        w_summary_paths = []
        for s in (0, 1, 2):
            wp = tmp_path / f"worker_{s}_summary.json"
            w_summary_paths.append(wp)
            worker_procs.append(subprocess.Popen(
                [
                    sys.executable, "-B", "-m", "ck_diloco.daemon", "worker",
                    "--config-json", str(cfg_path), "--shard", str(s1),
                    "--slot-index", str(s), "--worker-seed-file", str(w_seed_paths[s]),
                    "--coordinator-url", str(ready["base_url"]), "--coordinator-pubkey", str(ready["coordinator_pubkey"]),
                    "--tls-ca", str(certs["ca_crt"]), "--pinned-cert-sha256", str(ready["server_cert_sha256"]),
                    "--tls-client-cert", str(certs["cli_crt"]), "--tls-client-key", str(certs["cli_key"]),
                    "--rounds", "2", "--out-summary", str(wp),
                ],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))

        for idx, wp in enumerate(worker_procs):
            out, err = wp.communicate(timeout=25.0)
            assert wp.returncode == 0, f"worker {idx} failed ({wp.returncode}): {err}\n{out}"
        c_out, c_err = coord_proc.communicate(timeout=25.0)
        assert coord_proc.returncode == 0, f"coordinator failed ({coord_proc.returncode}): {c_err}\n{c_out}"

        coord_sum = json.loads(coord_summary_p.read_text(encoding="utf-8"))
        assert coord_sum["outer_round"] == 2 and coord_sum["global_step"] == 4 and coord_sum["quarantined"] is False
        # Round 1 = dense warmup (use_sparseloco=False), Round 2 = SparseLoCo active (use_sparseloco=True).
        assert coord_sum["rounds"][0]["use_sparseloco"] is False
        assert coord_sum["rounds"][1]["use_sparseloco"] is True
        for r_rec in coord_sum["rounds"]:
            assert r_rec["accepted_slots"] == [0, 1, 2]
            assert CanaryCommitReveal.verify_reveal(r_rec["canary_commitment"], r_rec["canary_reveal"]) is True

        # Every worker verified both commit-reveal canaries and converged to identical model BLAKE3!
        for wp in w_summary_paths:
            ws = json.loads(wp.read_text(encoding="utf-8"))
            assert len(ws["rounds"]) == 2
            assert ws["rounds"][0]["wire_mode"] == "dense" and ws["rounds"][1]["wire_mode"] == "sparse"
            assert all(r["canary_reveal_verified"] is True for r in ws["rounds"])
            assert ws["rounds"][0]["model_blake3"] == coord_sum["rounds"][0]["model_blake3"]
            assert ws["rounds"][1]["model_blake3"] == coord_sum["rounds"][1]["model_blake3"]
    finally:
        for p in [*worker_procs, coord_proc]:
            if p.poll() is None:
                p.kill(); p.wait(timeout=5.0)

    # Verify CanaryCommitReveal secrecy, tamper detection, and CoordinatorDaemon wot_flags on an off-data worker!
    c1, c2 = CanaryCommitReveal(bytes.fromhex("aa" * 32)), CanaryCommitReveal(bytes.fromhex("bb" * 32))
    com1, rev1 = c1.commit(1, 64, 4), c1.reveal(1, 64, 4)
    rev2 = c2.reveal(1, 64, 4)
    assert CanaryCommitReveal.verify_reveal(com1, rev1) is True
    assert rev1["indices"] != rev2["indices"]
    tampered_rev = {**rev1, "indices": [0, 1, 2, 3] if rev1["indices"] != [0, 1, 2, 3] else [4, 5, 6, 7]}
    assert CanaryCommitReveal.verify_reveal(com1, tampered_rev) is False

    # Prove assigned_mini_probes & wot_flags trigger on CoordinatorDaemon when slot 2 submits a Pool-2-only delta (free-rider)!
    sm_s1, sm_s2 = _make_tok16_shard(tmp_path / "wot_p1.tok16", salt=61), _make_tok16_shard(tmp_path / "wot_p2.tok16", salt=67)
    sm_cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    sm_cfg.logical_worker_slots = 3
    sm_cfg.microbatches_per_step = 6
    st1 = DeterministicTokenStream([sm_s1], vocab_size=sm_cfg.vocab_size, seq_len=sm_cfg.seq_len, permutation_seed=sm_cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=sm_cfg.microbatches_per_step, seqs_per_microbatch=sm_cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([sm_s2], vocab_size=sm_cfg.vocab_size, seq_len=sm_cfg.seq_len, permutation_seed=sm_cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=sm_cfg.microbatches_per_step, seqs_per_microbatch=sm_cfg.seqs_per_microbatch)
    codec = _codec_for_config(sm_cfg)
    signers_int = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}
    with CoordinatorDaemon(
        config=sm_cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=COORD_SEED, slot_signers=signers_int,
        wire_codec=codec, host="127.0.0.1", port=0, allow_insecure_http=True,
        canary_secret=bytes.fromhex("55" * 32), mini_probe_cadence=1, min_workers=3,
    ) as coord:
        # Slots 0 & 1 train honestly on their assigned Pool 1 batches; slot 2 trains strictly on Pool 2 (wrong data!).
        rev_probe = coord.canary.reveal(1, st2.num_windows, coord._n_probe())
        p2_batch = st2.probe_batch_from_indices(rev_probe["indices"])
        w_clients = {
            s: SafetensorsHTTPClient(base_url=coord.base_url, codec=codec, coordinator_pubkey=coord.coordinator_pubkey, signer_seed_32b=sd, slot_index=s, allow_insecure_http=True)
            for s, sd in w_seeds.items()
        }
        # Run honest workers 0 and 1 via WorkerDaemon in background while crafting slot 2's Pool-2-overfit delta.
        w0 = WorkerDaemon(slot_index=0, worker_seed_32b=W0_SEED, coordinator_url=coord.base_url, coordinator_pubkey=coord.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True)
        w1 = WorkerDaemon(slot_index=1, worker_seed_32b=W1_SEED, coordinator_url=coord.base_url, coordinator_pubkey=coord.coordinator_pubkey, config=sm_cfg, stream=st1, wire_codec=codec, allow_insecure_http=True)
        t_res: dict[int, Any] = {}
        threads = [
            threading.Thread(target=lambda: t_res.__setitem__(0, w0.run_round(1))),
            threading.Thread(target=lambda: t_res.__setitem__(1, w1.run_round(1))),
        ]
        for t in threads:
            t.start()
        # Craft slot 2 delta strictly descending Pool-2 canary loss (not its assigned Pool-1 mini-probe!).
        _, grads_p2 = micro_forward_and_grad(coord.model_weights, p2_batch, compute_grads=True)
        d_p2 = {k: [0.002 * g for g in grads_p2[k]] for k in coord.model_weights}
        exp_toks, _ = coord._round_slot_plan(1, 2)
        w_clients[2].send_delta(1, 2, codec.encode_dense_bf16_wire(d_p2), step=2, tokens_processed=exp_toks[2], wire_mode="dense")
        r_out = coord.run_round(timeout_sec=10.0)
        for t in threads:
            t.join(timeout=10.0)
        assert r_out["rolled_back"] is False
        assert 2 in r_out["wot_flags"]
        assert 2 in coord.wot_flag_history[1]


def test_c4_6_exp1_150m_parity_calibrations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Experiment 1 150M-scale parity.py calibrations: 256 KiB BEP 19 chunks, 5e-3 A-V4-NEG CLT floor, and max(pre_sync_ema, first_step_loss) spike baseline."""
    import http.server
    from ck_diloco import parity as parity_mod

    # 1. Default BEP 19 Range chunk size is 256 KiB (262_144 B), configurable, and <= 0 fails closed.
    assert DEFAULT_BEP19_RANGE_CHUNK_BYTES == 256 * 1024
    assert PARITY_PROFILES["same_arch_deterministic"].neg_control_min_shift == 5e-3
    assert PARITY_PROFILES["heterogeneous_accel"].neg_control_min_shift == 5e-3

    # Create a 300 KiB synthetic file to prove default 256 KiB chunking issues exactly 2 Range requests (not 19!).
    from ck_core.paths import compute_bundle_merkle_blake3
    from ck_diloco.checkpoint import StreamingBep52Hasher
    blob = bytes((i * 31) & 0xFF for i in range(300 * 1024))
    h = StreamingBep52Hasher(262_144)
    h.update(blob)
    dig = h.digests()
    tname = "ck-bep19-256k-test"
    root = tmp_path / "bep19_root"
    root.mkdir()
    (root / "model.safetensors").write_bytes(blob)
    f_entry = {"relative_path": "model.safetensors", **dig}
    mini_manifest = {
        "files": [f_entry],
        "bundle_merkle_blake3": compute_bundle_merkle_blake3([f_entry]),
        "bundle_locators": [{"scheme": "btih-v2", "piece_length": 262_144, "torrent_name": tname}],
    }
    range_headers: list[str] = []

    class _RangeSpyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a: Any) -> None:
            return
        def do_GET(self) -> None:
            rh = self.headers.get("Range") or ""
            range_headers.append(rh)
            s_s, e_s = rh[6:].split("-", 1)
            s, e = int(s_s), min(len(blob) - 1, int(e_s))
            chunk = blob[s : e + 1]
            self.send_response(206)
            self.send_header("ETag", '"bep19-strong"')
            self.send_header("Content-Range", f"bytes {s}-{e}/{len(blob)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeSpyHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        ok_default, n_bytes = _verify_https_mirror(url, mini_manifest, allow_loopback_http=True, timeout_sec=5.0)
        assert ok_default is True and n_bytes == len(blob)
        assert range_headers == ["bytes=0-262143", f"bytes=262144-{len(blob) - 1}"]
        assert _verify_https_mirror(url, mini_manifest, allow_loopback_http=True, timeout_sec=5.0, range_chunk_bytes=0) == (False, 0)
        range_headers.clear()
        ok_custom, n_custom = _verify_https_mirror(url, mini_manifest, allow_loopback_http=True, timeout_sec=5.0, range_chunk_bytes=100 * 1024)
        assert ok_custom is True and n_custom == len(blob) and len(range_headers) == 3
    finally:
        srv.shutdown(); srv.server_close()

    # 2 & 3. Calibrated A-V4-NEG (5e-3 CLT floor) & post-outer-sync finite_and_no_spike baseline (max(pre_sync_ema, first_step_loss)).
    proj, exp = _make_project_and_experiment(COORD_SEED)
    s1, s2 = _make_tok16_shard(tmp_path / "c6_p1.tok16", salt=71), _make_tok16_shard(tmp_path / "c6_p2.tok16", salt=73)
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, trailing_losses=[3.75] * 20)
    ckpt_dir = tmp_path / "ckpt_exp1_cal"
    manifest, _ = runner.save_checkpoint(
        checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp,
        seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40,
    )
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, str(bt_loc["torrent_name"]))
    bt_srv, bt_stop, bt_addr, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)

    def _run_synthetic(losses: list[float], neg_prev_loss: float, neg_next_loss: float) -> dict[str, Any]:
        ref_trace = [{"loss": lv, "inner_lr": 3e-4} for lv in losses]
        with monkeypatch.context() as mp:
            mp.setattr(parity_mod.DiLoCoRunner, "run_steps", lambda self, n: [{"loss": lv, "inner_lr": 3e-4} for lv in losses[:n]])
            mp.setattr(parity_mod.DiLoCoRunner, "evaluate_step_loss", lambda self, step: neg_prev_loss if step <= 0 else neg_next_loss)
            return verify_checkpoint_parity(
                checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest,
                dataset_shard_paths=[s1], probe_shard_paths=[s2],
                reference_trace=ref_trace, resumed_steps=len(losses),
                test_profile="launch_gate", expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED),
                bt_peer_addr=bt_addr, https_mirror_url=http_url, allow_loopback_http=True,
            )

    try:
        # Experiment 1 real numbers: pre_sync_ema=3.75, step1=4.0058 -> 3.8866 over 20 steps; s-1 shift=0.01684, s+1 shift=0.00896 (>= 0.005)!
        exp1_losses = [4.0058 - (4.0058 - 3.8866) * (i / 19.0) for i in range(20)]
        res_pass = _run_synthetic(exp1_losses, neg_prev_loss=4.0058 + 0.01684, neg_next_loss=4.0058 - 0.00896)
        assert res_pass["passed"] is True
        assert res_pass["gates"]["A-V4-NEG_off_by_one"] is True
        assert res_pass["gates"]["finite_and_no_spike"] is True

        # Unshifted / tiny off-by-one shift (< 0.005) still fails closed!
        res_noop_neg = _run_synthetic(exp1_losses, neg_prev_loss=4.0058 + 0.01684, neg_next_loss=4.0058 + 0.001)
        assert res_noop_neg["passed"] is False and res_noop_neg["gates"]["A-V4-NEG_off_by_one"] is False

        # Genuine mid-window spike (+0.12) still fails closed!
        spiked = list(exp1_losses); spiked[10] = exp1_losses[9] + 0.12
        res_spike = _run_synthetic(spiked, neg_prev_loss=4.0058 + 0.01684, neg_next_loss=4.0058 - 0.00896)
        assert res_spike["passed"] is False and res_spike["gates"]["finite_and_no_spike"] is False

        # Slow upward divergence (+0.005/step -> +0.095 over 20 steps) still fails closed!
        divergent = [4.0058 + 0.005 * i for i in range(20)]
        res_div = _run_synthetic(divergent, neg_prev_loss=4.0058 + 0.01684, neg_next_loss=4.0058 - 0.00896)
        assert res_div["passed"] is False and res_div["gates"]["finite_and_no_spike"] is False

        # NaN loss still fails closed!
        nan_losses = list(exp1_losses); nan_losses[5] = float("nan")
        res_nan = _run_synthetic(nan_losses, neg_prev_loss=4.0058 + 0.01684, neg_next_loss=4.0058 - 0.00896)
        assert res_nan["passed"] is False and res_nan["gates"]["finite_and_no_spike"] is False
    finally:
        http_srv.shutdown(); http_srv.server_close()
        bt_stop.set(); bt_srv.close()
