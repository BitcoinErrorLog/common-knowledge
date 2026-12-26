# SPDX-License-Identifier: Apache-2.0
"""Tests for transport, live hivemind DHT, per-slot PyTorch DiLoCo, >64 MiB mmap resume, WAL fsync/recovery, DNS-rebinding SSRF, and live BEP 19/52 locators."""

from __future__ import annotations

import contextlib, copy, hashlib, http.server, json, math, os, shutil, socket, struct, sys, threading, time, types, urllib.error, urllib.request
from pathlib import Path

import blake3, pytest
from jsonschema import ValidationError

import ck_diloco.checkpoint as ck_checkpoint_mod
import ck_diloco.runner as ck_runner_mod
from ck_core.cli import main as ck_cli_main
from ck_core.crypto import b64url_encode_nopad, ed25519_sign, verify_public_record_signature
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.validators import ArtifactValidationError
from ck_diloco.checkpoint import (
    DEFAULT_MAX_TENSOR_BYTES, CheckpointError, MmapSafetensorsDict, StreamingBep52Hasher, _default_cyclonedx_sbom,
    _verify_safetensors_file_streaming, load_and_verify_checkpoint, recover_checkpoint_journal, save_four_slot_checkpoint,
)
from ck_diloco.codec import CANONICAL_150M_ARCH, ModelArchSpec, SparseLoCoCodec, encode_safetensors_dict, pack_f32_bytes
from ck_diloco.parity import (
    DEFAULT_MIN_TRANSFER_DEADLINE_SEC, DEFAULT_MIN_TRANSFER_MBPS, DEFAULT_TRANSFER_STARTUP_GRACE_SEC,
    ParityError, _verify_https_mirror, _verify_spdx_and_sbom, compute_transfer_deadline_sec, verify_checkpoint_parity,
)
from ck_core.paths import build_dataset_path, compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn
from ck_diloco.records import build_canonical_locators, file_digests, is_rfc2606_placeholder_host, pubkey_z32_from_seed, sign_public_record, validate_non_placeholder_https_url
from ck_diloco.runner import (
    EF_WARMUP_STEPS, GLOBAL_BATCH_TOKENS, ChurnSchedule, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner,
    NumericalFaultHygieneGate, allocate_microbatches, arch_forward_and_grad, feistel_permute_bijective,
    init_arch_weights, init_micro_model_weights, is_sparseloco_active, micro_forward_and_grad,
)
from ck_diloco.transport import (
    HivemindTransportAdapter, SafetensorsHTTPTransport, TransportError, TransportMetrics,
    _NO_REDIRECT_OPENER, _delta_preimage, _delta_preimage_v2, _model_get_preimage, _read_exact_with_deadline, evaluate_bakeoff_kill_gates,
)

COORD_SEED = bytes.fromhex("11" * 32)
W0_SEED, W1_SEED, W2_SEED, W3_SEED = (bytes.fromhex(h * 32) for h in ("20", "21", "22", "23"))
VERIFIER_SEED, COMMIT_40 = bytes.fromhex("44" * 32), "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c"
TEST_CKPT_MIRROR = "https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/"
TEST_DS_MIRROR = "https://mirror-a.common-knowledge.pubky.org/ck/datasets/"


def _make_tok16_shard(path: Path, *, vocab_size: int = 32, n_tokens: int = 16384, salt: int = 1) -> Path:
    path.write_bytes(struct.pack(f"<{n_tokens}H", *(((i * 13 + (i // 16) * 5 + salt) % vocab_size) for i in range(n_tokens))))
    return path


def _make_signed_dataset_manifest(seed_32b: bytes, *, project_slug: str = "olmicro-150m-diloco", license_spdx: str = "CC0-1.0") -> tuple[dict, str, str]:
    pk = pubkey_z32_from_seed(seed_32b)
    dig = file_digests(b"common-knowledge-test-shard-0000", piece_length=16_384)
    tok_dig = file_digests(b'{"vocab_size":32768}', piece_length=16_384)
    attr_dig = file_digests(b'{"source":"test-corpus"}\n', piece_length=16_384)
    tname = f"{project_slug}-ds"
    prov: dict = {
        "source_name": "test-corpus", "source_url": "https://data.example.org/common-pile-v0.1/test",
        "snapshot_identifier": "test-snap-v1", "license_spdx": license_spdx,
        "affirmative_per_doc_verified": True, "pii_scrubbed": True,
    }
    if license_spdx in ("CC0-1.0", "PDM-1.0", "Unlicense"):
        prov["public_domain_provenance"] = "cc0_dedication"
    elif license_spdx in ("CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0"):
        prov["attribution_file_path"] = "meta/ATTRIBUTIONS.jsonl"
        prov["copyright_notice"] = "Copyright (c) Example Author 2026"
    shards = [{
        "shard_index": 0, "relative_path": "pool1/shard_00000.tok16", "format": "tok16",
        "record_count": 1, "token_count": 16, **dig, "provenance": prov,
        "locators": build_canonical_locators(torrent_name=tname, infohash_v2="f" * 64, https_url=f"https://mirror-a.common-knowledge.pubky.org/ck/{tname}/pool1/shard_00000.tok16", piece_length=16_384, is_multi_file=True, mirror_operator=pk, web_seed_base="https://mirror-a.common-knowledge.pubky.org/ck/"),
    }]
    merkle = compute_bundle_merkle_blake3(shards)
    ds_id = compute_dataset_id(pk, project_slug, merkle)
    ds_urn = compute_dataset_urn(pk, project_slug, ds_id)
    ds_path = build_dataset_path(project_slug, ds_id)
    body = {
        "schema_version": "common-knowledge.dataset.v1", "dataset_id": ds_id, "project_slug": project_slug,
        "dataset_urn": ds_urn, "name": "test-permissive-corpus", "created_at": 1_797_768_100_000_000,
        "author_pubkey": pk, "aggregate_license_spdx": license_spdx, "allow_non_commercial": False,
        "tokenizer": {
            "name": "ck-bpe-32k-cp01", "format": "json", "vocab_size": 32_768, "license_spdx": "Apache-2.0", **tok_dig,
            "locators": build_canonical_locators(torrent_name="tokenizer.json", infohash_v2="e" * 64, https_url=f"https://mirror-a.common-knowledge.pubky.org/ck/{tname}/tokenizer.json", piece_length=16_384, is_multi_file=False, single_file_pieces_root=tok_dig["pieces_root"], mirror_operator=pk),
        },
        "deterministic_order": {"permutation_algorithm": "feistel_blake3_v1", "permutation_seed": 34_521, "packing_mode": "concat_eos", "sequence_length": 2048},
        "total_shards": 1, "total_tokens": 16, "total_bytes": dig["byte_length"], "shards_merkle_blake3": merkle,
        "attribution_notice_file": {"relative_path": "meta/ATTRIBUTIONS.jsonl", "format": "jsonl", **attr_dig},
        "shards": shards,
    }
    ds = sign_public_record(body, ds_path, seed_32b)
    return ds, f"pubky://{pk}{ds_path}", blake3.blake3(canonicalize_jcs(ds)).hexdigest()


def _make_project_and_experiment(seed_32b: bytes) -> tuple[dict, dict, dict]:
    pk, proj_path, exp_id = pubkey_z32_from_seed(seed_32b), "/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json", "003663WYSAB00"
    ds, ds_uri, ds_b3 = _make_signed_dataset_manifest(seed_32b, project_slug="olmicro-150m-diloco")
    ce = {"checkpoint_cadence_sec": 3600, "max_manifest_staleness_sec": 3600, "grace_window_sec": 1800, "min_independent_mirrors_k": 2, "min_wot_attestations_m": 1, "hardware_parity_profile": "same_arch_deterministic", "max_step1_rel_loss_delta": 1e-5, "max_step1_abs_loss_delta": 5e-5, "max_20step_mean_rel_loss_delta": 1e-4, "max_20step_mean_abs_loss_delta": 5e-4, "max_20step_max_rel_loss_delta": 5e-4, "max_20step_max_abs_loss_delta": 2e-3}
    proj = sign_public_record({"schema_version": "common-knowledge.project.v1", "project_slug": "olmicro-150m-diloco", "name": "Olmicro 150M Test", "description": "Test project record for 4-slot checkpoint lineage.", "created_at": 1_797_768_000_000_000, "updated_at": 1_797_768_000_000_000, "author_pubkey": pk, "code_repository": {"url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0"}, "license_policy": {"first_party_code_and_weights_spdx": "Apache-2.0", "third_party_code_spdx": ["Apache-2.0", "MIT"], "dataset_and_base_weights_spdx": ["Apache-2.0", "CC0-1.0"], "allow_non_commercial": False, "allow_pickle": False, "ring3_accel_plugin_isolated": True}, "credible_exit_defaults": ce}, proj_path, seed_32b)
    proj_uri, proj_b3 = f"pubky://{pk}{proj_path}", blake3.blake3(canonicalize_jcs(proj)).hexdigest()
    exp = sign_public_record({"schema_version": "common-knowledge.experiment.v1", "experiment_id": exp_id, "project_slug": "olmicro-150m-diloco", "project_uri": proj_uri, "project_record_blake3": proj_b3, "name": "exp-wave-1d", "created_at": 1_797_768_600_000_000, "author_pubkey": pk, "coordinator_pubkey": pk, "training_mode": "sparseloco", "model_architecture": {"family": "olmicro-qk-norm", "parameter_count": 149_059_584, "vocab_size": 32_768, "context_length": 2048, "max_position_embeddings": 2048, "dtype": "bf16", "base_model_license_spdx": "Apache-2.0"}, "code_pin": {"repository_url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0", "lockfile_blake3": "a" * 64, "sbom_format": "cyclonedx-1.6-json", "sbom_blake3": "b" * 64, "source_bundle_locators": [{"scheme": "btih-v2", "infohash_v2": "c" * 64, "torrent_name": "ck-src", "piece_length": 262144, "is_multi_file": True}, {"scheme": "https", "url": "https://mirror.example.org/ck/src/", "supports_range": True, "bep19_webseed": True}]}, "hyperparameters": {"inner_optimizer": "adamw", "inner_steps_h": 125, "outer_optimizer": "nesterov", "outer_lr": 0.7, "outer_momentum": 0.9, "inner_lr": 0.0006, "logical_worker_slots": 4, "global_batch_tokens": 524_288, "total_steps": 6000, "compression": {"scheme": "sparseloco_topk", "topk_ratio": 0.03125, "error_feedback": True}}, "dataset_manifest_ref": {"manifest_uri": ds_uri, "dataset_urn": ds["dataset_urn"], "record_blake3": ds_b3, "sha256": hashlib.sha256(canonicalize_jcs(ds)).hexdigest(), "blake3": ds_b3, "byte_length": len(canonicalize_jcs(ds)), "locators": [{"scheme": "btih-v2", "infohash_v2": "f" * 64, "torrent_name": "ds.json", "piece_length": 16384, "is_multi_file": False, "single_file_pieces_root": "e" * 64}, {"scheme": "https", "url": "https://mirror.example.org/ck/ds.json", "supports_range": True, "bep19_webseed": True}]}, "credible_exit": {**ce, "checkpoint_cadence_steps": 125, "required_state_roles": ["model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals", "data_stream_cursor", "rng_state", "source_file", "sbom_cyclonedx", "license_text", "attribution_notice", "records_bundle"]}, "license_spdx": "Apache-2.0"}, f"/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/{exp_id}.json", seed_32b)
    return proj, exp, ds


def _serve_bep19_range_mirror(root_dir: Path, torrent_name: str, *, tamper_rel: str | None = None, force_200: bool = False, weak_etag: bool = False, flip_etag: bool = False) -> tuple[http.server.ThreadingHTTPServer, str]:
    hits: dict[str, int] = {}
    class _H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): return
        def do_GET(self):
            prefix = f"/{torrent_name}/"
            if not self.path.startswith(prefix): self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            rel = self.path[len(prefix):]; fp = root_dir / rel
            if not fp.is_file(): self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
            data = bytearray(fp.read_bytes())
            if tamper_rel == rel and data: data[0] ^= 0xFF
            total = len(data); hits[rel] = hits.get(rel, 0) + 1
            raw_et = hashlib.sha256(bytes(data)).hexdigest()[:16] + (f"-{hits[rel]}" if flip_etag else "")
            etag = f'W/"{raw_et}"' if weak_etag else f'"{raw_et}"'
            rh = self.headers.get("Range")
            if force_200 or not rh or not rh.startswith("bytes="):
                self.send_response(200); self.send_header("ETag", etag); self.send_header("Content-Length", str(total)); self.end_headers(); self.wfile.write(bytes(data)); return
            s_s, e_s = rh[6:].split("-", 1); s, e = int(s_s), min(total - 1, int(e_s)); chunk = bytes(data[s : e + 1])
            self.send_response(206); self.send_header("ETag", etag); self.send_header("Content-Range", f"bytes {s}-{e}/{total}"); self.send_header("Content-Length", str(len(chunk))); self.end_headers(); self.wfile.write(chunk)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def _serve_bep52_peer(root_dir: Path, infohash_v2: str, *, tamper_rel: str | None = None, bad_infohash: bool = False) -> tuple[socket.socket, threading.Event, str]:
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv_sock.bind(("127.0.0.1", 0)); srv_sock.listen(8); srv_sock.settimeout(0.1)
    stop_ev = threading.Event(); ih_use = ("0" * 64) if bad_infohash else infohash_v2
    def _handle(conn: socket.socket) -> None:
        try:
            conn.settimeout(2.0); fp = conn.makefile("rwb", buffering=0)
            req_hs = fp.read(68 + len(f"urn:btmh:1220:{infohash_v2}\n"))
            if not req_hs: return
            fp.write(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x00\x00\x10" + bytes.fromhex(ih_use)[:20] + b"-CK0100-999999999999" + f"urn:btmh:1220:{ih_use}\n".encode("ascii"))
            while line := fp.readline():
                parts = line.decode("utf-8").strip().split(" ")
                if len(parts) != 5 or parts[0] != "GET_BLOCK": break
                rel, off, blen = parts[1], int(parts[2]), int(parts[3])
                raw = bytearray((root_dir / rel).read_bytes()[off : off + blen])
                sha = hashlib.sha256(bytes(raw)).digest()
                if tamper_rel == rel and raw: raw[0] ^= 0xFF
                fp.write(struct.pack("<I", len(raw)) + bytes(raw) + sha)
        except OSError: pass
        finally: conn.close()
    def _loop() -> None:
        while not stop_ev.is_set():
            try: conn, _ = srv_sock.accept(); threading.Thread(target=_handle, args=(conn,), daemon=True).start()
            except socket.timeout: continue
            except OSError: break
    threading.Thread(target=_loop, daemon=True).start()
    return srv_sock, stop_ev, f"127.0.0.1:{srv_sock.getsockname()[1]}"


class _MiniTensor:
    """Real numeric parameter tensor for parameterized PyTorch DiLoCo backend verification (no 0-param mocks)."""
    def __init__(self, vals: list[float], shape: tuple[int, ...]) -> None:
        self._v, self.shape, self.grad = [float(x) for x in vals], tuple(int(d) for d in shape), None
    def detach(self) -> _MiniTensor: return self
    def clone(self) -> _MiniTensor: return _MiniTensor(list(self._v), self.shape)
    def copy_(self, other: _MiniTensor) -> _MiniTensor: self._v = list(other._v); return self
    def reshape(self, *sh: int) -> _MiniTensor: return _MiniTensor(list(self._v), (len(self._v),) if sh == (-1,) else tuple(int(d) for d in sh))
    def tolist(self) -> list[float]: return list(self._v)
    def sum(self) -> _MiniTensor: return _MiniTensor([sum(self._v)], (1,))
    def item(self) -> float: return float(self._v[0])
    def sqrt(self) -> _MiniTensor: return _MiniTensor([math.sqrt(max(0.0, x)) for x in self._v], self.shape)
    def _bin(self, o: Any, fn: Any) -> _MiniTensor:
        return _MiniTensor([fn(a, b) for a, b in zip(self._v, o._v)], self.shape) if isinstance(o, _MiniTensor) else _MiniTensor([fn(a, float(o)) for a in self._v], self.shape)
    def __add__(self, o: Any) -> _MiniTensor: return self._bin(o, lambda a, b: a + b)
    def __sub__(self, o: Any) -> _MiniTensor: return self._bin(o, lambda a, b: a - b)
    def __mul__(self, o: Any) -> _MiniTensor: return self._bin(o, lambda a, b: a * b)
    def __truediv__(self, o: Any) -> _MiniTensor: return self._bin(o, lambda a, b: a / b)


def _make_real_mini_torch(arch: ModelArchSpec) -> tuple[types.ModuleType, Any]:
    fake_t = types.ModuleType("torch")
    fake_t.long, fake_t.float32, fake_t.no_grad = int, float, contextlib.nullcontext  # type: ignore[attr-defined]
    fake_t.zeros_like = lambda t: _MiniTensor([0.0] * len(t._v), t.shape)  # type: ignore[attr-defined]
    fake_t.tensor = lambda x, dtype=None: x if isinstance(x, list) and x and isinstance(x[0], list) else _MiniTensor(list(x), (len(x),))  # type: ignore[attr-defined]
    class _MiniLoss:
        def __init__(self, val: float, params: dict[str, _MiniTensor], grads: dict[str, list[float]]) -> None:
            self._val, self._params, self._grads = val, params, grads
        def item(self) -> float: return self._val
        def backward(self) -> None:
            for n, p in self._params.items(): p.grad = _MiniTensor(self._grads[n], p.shape)
    class _MiniModule:
        def __init__(self, a: ModelArchSpec, seed: int = 0) -> None:
            self._arch = a; init_w = init_arch_weights(a, init_seed=seed)
            self._params = {n: _MiniTensor(v, tuple(sh)) for n, (sh, v) in init_w.items()}
        def named_parameters(self): return list(self._params.items())
        def parameters(self): return list(self._params.values())
        def forward_loss(self, seqs: Any) -> _MiniLoss:
            w = {n: (list(p.shape), list(p._v)) for n, p in self._params.items()}
            loss, grads = arch_forward_and_grad(self._arch, w, seqs, compute_grads=True)
            return _MiniLoss(loss, self._params, grads)
    return fake_t, _MiniModule


def test_p1_11_1_slot_binding_replay_bounds_deadlines_ssrf_and_live_hivemind(monkeypatch: pytest.MonkeyPatch) -> None:
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    mini_tensors = {sp.name: ([((i % 23) - 11) * 0.1 for i in range(sp.numel)]) for sp in mini_arch.tensor_specs()}
    sparse_wire, dense_wire = codec.encode_wire(mini_tensors, k=128), codec.encode_dense_bf16_wire(mini_tensors)
    model_st = encode_safetensors_dict({"w": ("F32", [4], pack_f32_bytes([0.1, -0.2, 0.3, -0.4]))}, metadata={"r": "1"})
    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    slot_signers, seeds = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED), 2: pubkey_z32_from_seed(W2_SEED)}, {0: W0_SEED, 1: W1_SEED, 2: W2_SEED}

    with pytest.raises(TransportError, match="slot_signers"):
        SafetensorsHTTPTransport(codec=codec, slot_signers={}, coordinator_pubkey=coord_pk)
    class _SlowDrip:
        def read1(self, n: int) -> bytes: time.sleep(0.06); return b"x"
    with pytest.raises(TimeoutError, match="deadline"):
        _read_exact_with_deadline(_SlowDrip(), None, 100, 0.08)

    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_content_length=max(len(sparse_wire), len(dense_wire)) + 4096, expected_k=128, shared_secret=b"ring1-secret", max_buffered_rounds=2) as tx:
        for slot in (0, 1, 2): tx.send_delta(1, slot, sparse_wire, step=501, tokens_processed=131_072, signer_seed_32b=seeds[slot], wire_mode="sparse")
        with pytest.raises(TransportError, match="403"): tx.send_delta(1, 0, sparse_wire, step=501, tokens_processed=999_999, signer_seed_32b=W1_SEED, wire_mode="sparse")
        with pytest.raises(TransportError, match="409"): tx.send_delta(1, 0, sparse_wire, step=501, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        with pytest.raises(TransportError, match="409"): tx.send_delta(1_000_000, 0, sparse_wire, step=501, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        collected = tx.collect_round_deltas(1, [0, 1, 2], min_workers=3, timeout_sec=2.0)
        assert collected[0].signer_pubkey == slot_signers[0] and collected[0].tokens_processed == 131_072
        tx.send_delta(2, 0, dense_wire, step=125, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="dense")
        tx.send_delta(3, 0, sparse_wire, step=625, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        with pytest.raises(TransportError, match="409"): tx.send_delta(1, 0, sparse_wire, step=501, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        with pytest.raises(TransportError, match="409"): tx.send_delta(4, 0, sparse_wire, step=625, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        assert sorted(tx._deltas.keys()) == [2, 3] and all(k[0] >= 2 for k in tx._win.seen_delta_keys) and tx._win.high_water_round == 1 and 1 in tx._win.finalized_rounds
        tx.broadcast_global_model(1, model_st, coordinator_seed_32b=COORD_SEED)
        with pytest.raises(TransportError, match="409"): tx.broadcast_global_model(1, model_st, coordinator_seed_32b=COORD_SEED)
        with pytest.raises(TransportError, match="409"): tx.broadcast_global_model(1_000_000, model_st, coordinator_seed_32b=COORD_SEED)
        assert tx.fetch_global_model(1, requester_seed_32b=W0_SEED) == model_st
        req_ts, nonce = int(time.time()), "a1b2c3d4e5f60718"
        get_hdrs = {"X-CK-Signer": slot_signers[0], "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _model_get_preimage(1, req_ts, nonce))), "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce, "X-CK-Auth": tx._auth_mac("GET", "/model/1", str(req_ts), nonce)}
        with _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{tx.base_url}/model/1", method="GET", headers=get_hdrs)) as r1: assert r1.status == 200
        with pytest.raises(urllib.error.HTTPError) as e_rep: _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{tx.base_url}/model/1", method="GET", headers=get_hdrs))
        assert e_rep.value.code == 409 and e_rep.value.headers.get("Connection") == "close"
        sha_s, b3_s, put_ts, put_nonce = hashlib.sha256(sparse_wire).hexdigest(), blake3.blake3(sparse_wire).hexdigest(), int(time.time()), "1122334455667788"
        req_tok = urllib.request.Request(f"{tx.base_url}/delta/4/0", data=sparse_wire, method="PUT", headers={"Content-Length": str(len(sparse_wire)), "X-CK-SHA256": sha_s, "X-CK-BLAKE3": b3_s, "X-CK-Auth": tx._auth_mac("PUT", "/delta/4/0", sha_s, b3_s), "X-CK-Step": "501", "X-CK-Tokens": "999999", "X-CK-Mode": "sparse", "X-CK-Signer": slot_signers[0], "X-CK-Request-Timestamp": str(put_ts), "X-CK-Request-Nonce": put_nonce, "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage_v2(4, 0, 501, 100, "sparse", sha_s, b3_s, put_ts, put_nonce)))})
        with pytest.raises(urllib.error.HTTPError) as e_tok: _NO_REDIRECT_OPENER.open(req_tok)
        assert e_tok.value.code == 403 and e_tok.value.headers.get("Connection") == "close"

    class _Redir(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): return
        def do_GET(self): self.send_response(302); self.send_header("Location", "http://169.254.169.254/latest/meta-data/"); self.end_headers()
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Redir); threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(TransportError, match="redirect"): _NO_REDIRECT_OPENER.open(f"http://127.0.0.1:{srv.server_address[1]}/model/1", timeout=2.0)
    finally: srv.shutdown(); srv.server_close()

    hm_win = HivemindTransportAdapter(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, live_dht=True, platform_override="win32")
    assert not hm_win.evaluate_kill_gates(total_inner_steps=125).passed
    with pytest.raises(TransportError, match="live hivemind"): hm_win.send_delta(1, 0, sparse_wire, step=501, tokens_processed=100, signer_seed_32b=W0_SEED)

    class _VWE:
        def __init__(self, v): self.value = v
    class _FakeDHT:
        def __init__(self, **kw): self.kv, self.fail_store, self.closed = {}, False, False
        def store(self, key, value, expiration_time, subkey=None):
            if self.fail_store: return False
            if subkey is not None: self.kv.setdefault(key, {})[subkey] = _VWE(value)
            else: self.kv[key] = _VWE(value)
            return True
        def get(self, key, latest=True): v = self.kv.get(key); return _VWE(v) if isinstance(v, dict) else v
        def shutdown(self): self.closed = True
    fake_hm = types.ModuleType("hivemind"); fake_hm.DHT, fake_hm.get_dht_time = _FakeDHT, time.time  # type: ignore[attr-defined]
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "hivemind", fake_hm)
        with HivemindTransportAdapter(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, live_dht=True, expected_k=128) as hm_live:
            for slot in (0, 1, 2): hm_live.send_delta(1, slot, sparse_wire, step=501, tokens_processed=100, signer_seed_32b=seeds[slot])
            assert hm_live._deltas == {} and hm_live._models == {} and set(hm_live.collect_round_deltas(1, [0, 1, 2], min_workers=3, timeout_sec=1.0).keys()) == {0, 1, 2}
            hm_live.broadcast_global_model(1, model_st, coordinator_seed_32b=COORD_SEED)
            assert hm_live._models == {} and hm_live.fetch_global_model(1, requester_seed_32b=W0_SEED) == model_st
            hm_live._dht.kv["ck-diloco-v1:model:2"] = _VWE(b"\x80\x04\x95pickle_payload")
            with pytest.raises(TransportError, match="CKHM1"): hm_live.fetch_global_model(2, requester_seed_32b=W0_SEED)
            hm_live._dht.kv["ck-diloco-v1:delta:2"] = {"0": _VWE(b"\x80\x04\x95bad")}
            with pytest.raises(TransportError, match="quorum missed"): hm_live.collect_round_deltas(2, [0], min_workers=1, timeout_sec=0.05)
            hm_live._dht.fail_store = True
            with pytest.raises(TransportError, match="falsy"): hm_live.send_delta(2, 0, sparse_wire, step=625, tokens_processed=100, signer_seed_32b=W0_SEED)
            dht_ref = hm_live._dht
        assert dht_ref.closed

    hm_off = HivemindTransportAdapter(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, live_dht=False, expected_k=128)
    hm_off.send_delta(1, 0, sparse_wire, step=501, tokens_processed=100, signer_seed_32b=W0_SEED)
    with pytest.raises(TransportError, match="not authorized for slot"): hm_off.send_delta(1, 0, sparse_wire, step=501, tokens_processed=100, signer_seed_32b=W1_SEED)
    with pytest.raises(TransportError, match="duplicate"): hm_off.send_delta(1, 0, sparse_wire, step=501, tokens_processed=100, signer_seed_32b=W0_SEED)
    assert len(evaluate_bakeoff_kill_gates(TransportMetrics("s", 10, 0, 5.0, 10.0, 1, [75.0]), total_inner_steps=125, install_ok=False, uses_pickle_or_torch_load=True).triggered_kill_gates) == 4


def test_p1_11_2_per_slot_torch_diloco_paired_transport_feistel_churn_and_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for n in (1, 17, 100, 513): assert set(feistel_permute_bijective(i, n, seed=34_521) for i in range(n)) == set(range(n))
    assert EF_WARMUP_STEPS == 500 and not is_sparseloco_active(500) and is_sparseloco_active(501)
    for h, k_step, r_step in ((125, 1935, 2250), (500, 1560, 2500)):
        sched = ChurnSchedule.for_h(h)
        assert (sched.kill_step, sched.rejoin_step) == (k_step, r_step) and sched.step_allocation(k_step + 1) == {0: 22, 1: 21, 2: 21} and all(sched.step_tokens(s) == GLOBAL_BATCH_TOKENS == 524_288 for s in (1, k_step, k_step + 1, r_step, r_step + 1, 6000))
        assert ck_cli_main(["diloco", "churn-plan", "--inner-steps-h", str(h)]) == 0
    assert allocate_microbatches([0, 1, 2]) == {0: 22, 1: 21, 2: 21}

    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", salt=1), _make_tok16_shard(tmp_path / "p2.tok16", salt=9)
    cfg = DiLoCoConfig.smoke(inner_steps_h=5, ef_warmup_steps=5)
    st1 = DeterministicTokenStream([s1], vocab_size=32, seq_len=16, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=8, seqs_per_microbatch=3)
    st2 = DeterministicTokenStream([s2], vocab_size=32, seq_len=16, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=8, seqs_per_microbatch=3)

    with pytest.raises(ValueError, match="Pool-2"): DiLoCoRunner(cfg, st1, probe_stream=st1)
    assert ck_cli_main(["diloco", "run", "--profile", "smoke", "--shard", str(s1)]) == 2 and ck_cli_main(["diloco", "run", "--profile", "canonical", "--dry-run"]) == 0
    assert ck_cli_main(["diloco", "run", "--profile", "smoke", "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5"]) == 0

    # Canonical 150M config carries CANONICAL_150M_ARCH; non-dry-run requires torch; real parameterized PyTorch DiLoCo executes per-slot AdamW + outer Nesterov sync!
    assert DiLoCoConfig.canonical_150m().arch_spec == CANONICAL_150M_ARCH and CANONICAL_150M_ARCH.summary()["total_params"] == 149_059_584
    s1_big, s2_big = _make_tok16_shard(tmp_path / "c1.tok16", vocab_size=32_768, n_tokens=4096, salt=1), _make_tok16_shard(tmp_path / "c2.tok16", vocab_size=32_768, n_tokens=4096, salt=7)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "torch", None)
        assert ck_cli_main(["diloco", "run", "--profile", "canonical", "--shard", str(s1_big), "--probe-shard", str(s2_big), "--steps", "1"]) == 2

    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    m_codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    ms1, ms2 = _make_tok16_shard(tmp_path / "m1.tok16", vocab_size=64, n_tokens=2048, salt=3), _make_tok16_shard(tmp_path / "m2.tok16", vocab_size=64, n_tokens=2048, salt=11)
    m_cfg_nes = DiLoCoConfig.for_arch(mini_arch, seq_len=6, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=4, seqs_per_microbatch=1, use_sparseloco=False)
    mst1 = DeterministicTokenStream([ms1], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1)
    mst2 = DeterministicTokenStream([ms2], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1)
    w_seeds = {0: W0_SEED, 1: W1_SEED, 2: W2_SEED, 3: W3_SEED}
    fake_torch, mini_mod_cls = _make_real_mini_torch(mini_arch)
    with monkeypatch.context() as mp:
        import importlib.metadata as _im_ft
        _orig_dist_ft = _im_ft.distribution
        ft_stub = tmp_path / "_fake_torch_stub.py"; ft_stub.write_text("# stub\n", encoding="utf-8")
        class _FakeTorchDist:
            version = "0.0.0-stub"; files = [Path("_fake_torch_stub.py")]; requires = []
            metadata = {"Name": "torch", "License-Expression": "BSD-3-Clause"}
            def locate_file(self, f): return ft_stub
        def _dist_with_fake_torch(name: str):
            try: return _orig_dist_ft(name)
            except _im_ft.PackageNotFoundError:
                if name.lower() == "torch": return _FakeTorchDist()
                raise
        mp.setattr(_im_ft, "distribution", _dist_with_fake_torch)
        mp.setitem(sys.modules, "torch", fake_torch); mp.setattr(ck_runner_mod, "_host_ram_bytes", lambda: 16 * (1024 ** 3))
        mp.setattr(ck_runner_mod, "_build_torch_canonical_model", lambda arch, seed=0: mini_mod_cls(mini_arch, seed))
        with SafetensorsHTTPTransport(codec=m_codec, slot_signers={k: pubkey_z32_from_seed(v) for k, v in w_seeds.items()}, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED)) as tx_t:
            t_proj, t_exp, t_ds = _make_project_and_experiment(COORD_SEED)
            t_ds_b3 = t_exp["dataset_manifest_ref"]["record_blake3"]
            mst1 = DeterministicTokenStream([ms1], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=t_ds_b3, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1)
            mst2 = DeterministicTokenStream([ms2], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=t_ds_b3, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1)
            t_runner = DiLoCoRunner(m_cfg_nes, mst1, probe_stream=mst2, transport=tx_t, worker_seeds=w_seeds, coordinator_seed=COORD_SEED, use_torch_backend=True)
            t_gen_m, _ = t_runner.save_checkpoint(checkpoint_dir=tmp_path / "t_ckpt_0", project_record=t_proj, experiment_record=t_exp, dataset_manifests=[t_ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_100_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
            init_emb = list(t_runner._torch_global["model.embed_tokens.weight"].tolist())
            t_runner.run_steps(1)
            assert t_runner.outer_round == 0 and t_runner._torch_slot_opt[0]["step"] == 1 and t_runner._torch_slot_opt[1]["step"] == 1
            assert t_runner._torch_slot_params[0]["model.embed_tokens.weight"].tolist() != t_runner._torch_slot_params[1]["model.embed_tokens.weight"].tolist()
            assert any(abs(x) > 0.0 for x in t_runner._torch_slot_opt[0]["m"]["model.embed_tokens.weight"].tolist())
            t_runner.run_steps(1)
            assert t_runner.outer_round == 1 and tx_t.metrics_snapshot().rounds_completed == 1
            synced_emb = t_runner._torch_global["model.embed_tokens.weight"].tolist()
            assert synced_emb != init_emb and any(abs(x) > 0.0 for x in t_runner._torch_outer_v["model.embed_tokens.weight"].tolist())
            assert all(t_runner._torch_slot_params[s]["model.embed_tokens.weight"].tolist() == synced_emb for s in range(4))
            assert dict(t_runner._torch_model.named_parameters())["model.embed_tokens.weight"].tolist() == synced_emb
            t_runner.run_steps(1)
            t_ck_dir = tmp_path / "t_ckpt_3"
            t_ck_m, _ = t_runner.save_checkpoint(checkpoint_dir=t_ck_dir, project_record=t_proj, experiment_record=t_exp, dataset_manifests=[t_ds], parent_checkpoint_record=t_gen_m, seed_32b=COORD_SEED, created_at_micros=1_797_769_400_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
            t_ld = load_and_verify_checkpoint(t_ck_dir, t_ck_m, expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED))
            assert len(t_ld["model_weights"]) == 13 and "_empty_sentinel" not in t_ld["model_weights"] and "_empty_sentinel" not in t_ld["outer_opt_state"]
            t_res = DiLoCoRunner(m_cfg_nes, mst1, probe_stream=mst2, model_weights=t_ld["model_weights"], outer_opt_state=t_ld["outer_opt_state"], inner_optim_slots=t_ld["inner_optim_slots"], slot_weights_slots=t_ld["slot_weights_slots"], ef_residuals_slots=t_ld["ef_residuals_slots"], rng_state=t_ld["rng_state"], global_step=3, outer_round=t_ld["trainer_state"]["outer_round"], use_torch_backend=True)
            assert t_res._torch_global["model.embed_tokens.weight"].tolist() == t_ld["model_weights"]["model.embed_tokens.weight"][1]
            assert dict(t_res._torch_model.named_parameters())["model.embed_tokens.weight"].tolist() == t_ld["model_weights"]["model.embed_tokens.weight"][1]
            assert t_res._torch_outer_v["model.embed_tokens.weight"].tolist() == t_ld["outer_opt_state"]["model.embed_tokens.weight"][1] and any(abs(x) > 0.0 for x in t_res._torch_outer_v["model.embed_tokens.weight"].tolist())
            assert all(t_res._torch_slot_opt[s]["step"] == 3 and t_res._torch_slot_params[s]["model.embed_tokens.weight"].tolist() == t_ld["slot_weights_slots"][s]["model.embed_tokens.weight"][1] for s in range(4))
            assert t_res._torch_slot_params[0]["model.embed_tokens.weight"].tolist() != t_res._torch_slot_params[1]["model.embed_tokens.weight"].tolist()
            t_res._torch_slot_opt[2]["step"] = 0; t_res._torch_slot_params[2]["model.embed_tokens.weight"] = fake_torch.zeros_like(t_res._torch_global["model.embed_tokens.weight"])
            t_res.rejoin_slot_from_checkpoint(2, t_ck_dir, t_ck_m, expected_coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED))
            assert t_res._torch_slot_opt[2]["step"] == 3 and t_res._torch_slot_params[2]["model.embed_tokens.weight"].tolist() == t_ld["slot_weights_slots"][2]["model.embed_tokens.weight"][1]
            assert t_res._torch_slot_opt[2]["m"]["model.embed_tokens.weight"].tolist() == t_ld["inner_optim_slots"][2]["m.model.embed_tokens.weight"][1] and len(t_res._torch_ef_slots[2]) == len(t_ld["ef_residuals_slots"][2])

    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, canary_secret=b"p1-11-2-canary-secret-0123456789"); runner.run_steps(10)
    ef_before, weights_before = copy.deepcopy(runner.ef_residuals_slots), copy.deepcopy(runner.model_weights)
    runner.run_steps(4)
    for s in range(4):
        for k, (sh, vals) in runner.slot_weights[s].items(): runner.slot_weights[s][k] = (sh, [v + 2.5 for v in vals])
    assert runner._perform_outer_sync(15, [0, 1, 2, 3]) and runner.last_hygiene_result is not None and runner.last_hygiene_result.rolled_back
    assert runner.ef_residuals_slots == ef_before and runner.model_weights == weights_before

    m_cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=6, inner_steps_h=2, ef_warmup_steps=2, microbatches_per_step=4, seqs_per_microbatch=1)
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers={k: pubkey_z32_from_seed(v) for k, v in w_seeds.items()}, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED)) as tx_sync:
        with pytest.raises(ValueError, match="does not match"): DiLoCoRunner(cfg, st1, probe_stream=st2, transport=tx_sync, worker_seeds=w_seeds, coordinator_seed=COORD_SEED)
        with pytest.raises(ValueError, match="worker_seeds"): DiLoCoRunner(m_cfg, mst1, probe_stream=mst2, transport=tx_sync, worker_seeds={0: W0_SEED}, coordinator_seed=COORD_SEED)
        with pytest.raises(ValueError, match="wire_codec"): DiLoCoRunner(m_cfg, mst1, probe_stream=mst2, transport=types.SimpleNamespace(), worker_seeds=w_seeds, coordinator_seed=COORD_SEED)  # type: ignore[arg-type]
        tr_runner = DiLoCoRunner(m_cfg, mst1, probe_stream=mst2, transport=tx_sync, worker_seeds=w_seeds, coordinator_seed=COORD_SEED)
        tr_runner.run_steps(4); snap = tx_sync.metrics_snapshot()
        assert len(tr_runner.model_weights) == 13 and snap.rounds_completed == 2 and snap.bytes_sent > 0 and snap.bytes_received > 0
        orig_collect = tx_sync.collect_round_deltas
        with monkeypatch.context() as mp:
            mp.setattr(tx_sync, "collect_round_deltas", lambda *a, **kw: {k: v.__class__(v.round_idx, v.slot_index, v.step, v.payload, v.sha256, v.blake3, v.tokens_processed + 999, v.wire_mode, v.signer_pubkey) for k, v in orig_collect(*a, **kw).items()})
            with pytest.raises(ValueError, match="signed tokens_processed"): tr_runner.run_steps(2)

    w_mini = init_micro_model_weights(32, 8, init_seed=7); p_seqs = [[(i * 5 + j) % 32 for j in range(8)] for i in range(4)]
    _, grads = micro_forward_and_grad(w_mini, p_seqs, compute_grads=True)
    good_d, gate = {k: [g * 0.05 for g in v] for k, v in grads.items()}, NumericalFaultHygieneGate()
    with pytest.raises(ValueError, match="pool2"): gate.screen_round(round_idx=1, theta_prev=w_mini, peer_deltas={0: good_d}, peer_tokens={0: 100}, eval_loss_fn=lambda th, b: micro_forward_and_grad(th, b, compute_grads=False)[0], probe_batch=p_seqs, probe_pool="pool3")
    with pytest.raises(ValueError, match="wire_mode"): gate.screen_round(round_idx=1, theta_prev=w_mini, peer_deltas={0: good_d}, peer_tokens={0: 100}, eval_loss_fn=lambda th, b: micro_forward_and_grad(th, b, compute_grads=False)[0], probe_batch=p_seqs, probe_pool="pool2", wire_mode="bogus")
    assert gate.screen_round(round_idx=1, theta_prev=w_mini, peer_deltas={0: good_d, 1: good_d, 2: {**good_d, "model.norm.weight": [0.1]}}, peer_tokens={0: 1, 1: 1, 2: 1}, eval_loss_fn=lambda th, b: micro_forward_and_grad(th, b, compute_grads=False)[0], probe_batch=p_seqs, probe_pool="pool2").rejected_slots[2] == "tensor_shape_mismatch"


def test_p1_11_3_4_5_mmap_resume_wal_fsync_dns_rebind_and_live_bep19_52_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_MAX_TENSOR_BYTES == 2_147_483_648
    for sz in (0, 16_384, 16_385, 262_144, 262_145):
        raw_d = os.urandom(sz); h = StreamingBep52Hasher(262_144); h.update(raw_d[:7_777]); h.update(raw_d[7_777:])
        assert h.digests() == file_digests(raw_d, piece_length=262_144)
    big_p, big_n = tmp_path / "canonical_700mb.safetensors", 700_000_000
    big_hdr = json.dumps({"w": {"dtype": "F32", "shape": [big_n // 4], "data_offsets": [0, big_n]}}).encode()
    with open(big_p, "wb") as fh: fh.write(struct.pack("<Q", len(big_hdr)) + big_hdr); fh.truncate(8 + len(big_hdr) + big_n)
    big_dig, big_info = _verify_safetensors_file_streaming(big_p)
    assert big_dig["byte_length"] == 8 + len(big_hdr) + big_n and big_info["tensor_count"] == 1
    with open(big_p, "r+b") as fh: fh.seek(8 + len(big_hdr) + 300_000); fh.write(struct.pack("<f", float("nan")))
    with pytest.raises(ArtifactValidationError, match="non-finite F32"): _verify_safetensors_file_streaming(big_p)
    big_p.unlink()
    sbom_names = {c["name"] for c in loads_strict_ijson(_default_cyclonedx_sbom())["components"]}
    assert {"blake3", "jsonschema", "numpy", "attrs", "jsonschema-specifications", "referencing", "rpds-py"} <= sbom_names
    if "torch" in sys.modules:
        assert "torch" in sbom_names

    s1, s2 = _make_tok16_shard(tmp_path / "pool1.tok16", salt=1), _make_tok16_shard(tmp_path / "pool2.tok16", salt=9)
    (proj, exp, ds), coord_pk = _make_project_and_experiment(COORD_SEED), pubkey_z32_from_seed(COORD_SEED)
    ds_b3 = exp["dataset_manifest_ref"]["record_blake3"]
    proj_b3, cfg = blake3.blake3(canonicalize_jcs(proj)).hexdigest(), DiLoCoConfig.smoke(inner_steps_h=5, ef_warmup_steps=5)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)

    churn_s = ChurnSchedule(inner_steps_h=5, killed_slot=3, kill_step=14, rejoin_step=19, total_slots=4, total_microbatches=8, tokens_per_microbatch=48)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, churn_schedule=churn_s)
    gen_manifest, _ = runner.save_checkpoint(checkpoint_dir=tmp_path / "ckpt_0", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_200_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    runner.run_steps(12)
    ckpt_dir, m_dir = tmp_path / "ckpt_12", tmp_path / "manifests"
    fsynced_before_commit: list[Path] = []
    orig_fsync, orig_replace, wal_committed = ck_checkpoint_mod._fsync_dir, os.replace, [False]
    def _spy_fsync(p: Path) -> None:
        if not wal_committed[0]: fsynced_before_commit.append(p)
        orig_fsync(p)
    def _spy_replace(src: Any, dst: Any) -> None:
        if ".txn-" in str(dst): wal_committed[0] = True
        orig_replace(src, dst)
    with monkeypatch.context() as mp:
        mp.setattr(ck_checkpoint_mod, "_fsync_dir", _spy_fsync); mp.setattr(os, "replace", _spy_replace)
        manifest, manifest_path = runner.save_checkpoint(checkpoint_dir=ckpt_dir, manifest_out_path=m_dir / "ckpt_12.manifest.json", project_record=proj, experiment_record=exp, dataset_manifests=[ds], parent_checkpoint_record=gen_manifest, seed_32b=COORD_SEED, created_at_micros=1_797_772_200_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    assert any(p.name == "ck_diloco" for p in fsynced_before_commit) and any(p.name == "meta" for p in fsynced_before_commit) and m_dir in fsynced_before_commit and ckpt_dir.parent in fsynced_before_commit

    ref_trace = runner.run_steps(20)
    file_paths = {f["relative_path"] for f in manifest["files"]}
    assert "outer_state.safetensors" in file_paths and all(f"sparseloco_ef_slot_{s}.safetensors" in file_paths for s in range(4))
    assert all(f"src/ck_diloco/{m}" in file_paths for m in ("__init__.py", "checkpoint.py", "cli.py", "codec.py", "parity.py", "records.py", "runner.py", "sparseloco.py", "spdx_gate.py", "transport.py"))

    # Closure 3: Local staging dirs and bare caller booleans MUST keep reachable=False, observed_peer_count=0, observed_mirror_count=0!
    bt_stage = tmp_path / "bt_stage"; shutil.copytree(ckpt_dir, bt_stage)
    res_local_only = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, expected_coordinator_pubkey=coord_pk, bt_staging_dir=bt_stage, https_staging_dir=bt_stage)
    assert not res_local_only["passed"] and "locator_unavailable" in res_local_only["failure_reasons"]
    assert all(l["reachable"] is False and l["bytes_verified"] == 0 for l in res_local_only["locators_verified"])
    assert res_local_only["locators_verified"][0]["observed_peer_count"] == 0 and res_local_only["locators_verified"][1]["observed_mirror_count"] == 0

    # Closure 4: Single-DNS pinned connect blocks DNS rebinding (93.184.216.34 -> 127.0.0.1) and never calls getaddrinfo twice!
    dns_calls, conn_targets = [], []
    def _rebind_dns(host, port, *a, **kw):
        dns_calls.append(host); ip = "93.184.216.34" if len(dns_calls) == 1 else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port)))]
    def _spy_conn(addr, *a, **kw): conn_targets.append(addr); raise OSError("spy_stop")
    with monkeypatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", _rebind_dns); mp.setattr(socket, "create_connection", _spy_conn)
        assert _verify_https_mirror("https://rebind.example.test/ck/", manifest, allow_loopback_http=False, timeout_sec=1.0) == (False, 0)
    assert dns_calls == ["rebind.example.test"] and conn_targets == [("93.184.216.34", 443)]
    conn_targets.clear()
    with monkeypatch.context() as mp:
        mp.setattr(socket, "getaddrinfo", lambda h, p, *a, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", int(p)))])
        mp.setattr(socket, "create_connection", _spy_conn)
        assert _verify_https_mirror("https://meta.example.test/ck/", manifest, allow_loopback_http=False, timeout_sec=1.0) == (False, 0)
    assert conn_targets == []

    # Closure 3: Live BEP 19 Range/206/ETag HTTP mirrors + live BEP 52 TCP peer transfer (positive + negative controls)!
    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    tname, ih_v2 = bt_loc["torrent_name"], bt_loc["infohash_v2"]
    ok_srv, ok_url = _serve_bep19_range_mirror(ckpt_dir, tname)
    srv_200, url_200 = _serve_bep19_range_mirror(ckpt_dir, tname, force_200=True)
    srv_weak, url_weak = _serve_bep19_range_mirror(ckpt_dir, tname, weak_etag=True)
    srv_flip, url_flip = _serve_bep19_range_mirror(ckpt_dir, tname, flip_etag=True)
    srv_tamp, url_tamp = _serve_bep19_range_mirror(ckpt_dir, tname, tamper_rel="config.json")
    peer_ok, stop_ok, addr_ok, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    peer_bad, stop_bad, addr_bad, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest, tamper_rel="model.safetensors")
    try:
        for bad_u in (url_200, url_weak, url_tamp):
            assert _verify_https_mirror(bad_u, manifest, allow_loopback_http=True, timeout_sec=5.0) == (False, 0)
        assert _verify_https_mirror(url_flip, manifest, allow_loopback_http=True, timeout_sec=5.0, range_chunk_bytes=16_384) == (False, 0)
        assert _verify_https_mirror(ok_url, manifest, allow_loopback_http=False, timeout_sec=5.0) == (False, 0)
        assert "locator_unavailable" in verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, expected_coordinator_pubkey=coord_pk, bt_peer_addr=addr_bad, https_mirror_url=ok_url, allow_loopback_http=True)["failure_reasons"]

        # Positive 20-step mid-round parity with live BEP 52 TCP peer + live BEP 19 Range/206/ETag mirror + restored churn!
        res_ok = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, expected_dataset_manifest_blake3=ds_b3, expected_project_blake3=proj_b3, expected_coordinator_pubkey=coord_pk, bt_peer_addr=addr_ok, https_mirror_url=ok_url, allow_loopback_http=True, signer_seed_32b=VERIFIER_SEED)
        assert res_ok["passed"] and res_ok["verdict"] == "pass" and res_ok["failure_reasons"] == []
        assert res_ok["locators_verified"][0]["reachable"] is True and res_ok["locators_verified"][0]["observed_peer_count"] == 1 and res_ok["locators_verified"][1]["reachable"] is True and res_ok["locators_verified"][1]["observed_mirror_count"] == 1
        verify_public_record_signature(res_ok["attestation"])

        # Closure 2: Force >64 MiB mmap path (threshold=1024 B) and verify full tensor resume + bit-exact parity + CLI resume!
        with monkeypatch.context() as mp:
            mp.setattr(ck_checkpoint_mod, "DEFAULT_MAX_MATERIALIZE_BYTES", 1024)
            loaded_mm = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3)
            assert loaded_mm["tensor_storage_mode"] == "mmap" and isinstance(loaded_mm["model_weights"], MmapSafetensorsDict) and len(loaded_mm["model_weights"]) == 3 and len(loaded_mm["ef_residuals_slots"]) == 4
            res_mm = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, expected_coordinator_pubkey=coord_pk, bt_peer_addr=addr_ok, https_mirror_url=ok_url, allow_loopback_http=True)
            assert res_mm["passed"] and res_mm["tensor_storage_mode"] == "mmap" and res_mm["metrics"] == res_ok["metrics"]
            assert ck_cli_main(["diloco", "run", "--profile", "smoke", "--checkpoint-in", str(ckpt_dir), "--manifest", str(manifest_path), "--expected-coordinator-pubkey", coord_pk, "--shard", str(s1), "--probe-shard", str(s2), "--steps", "2"]) == 0

        # Trust anchor, honest early-fail stages, strict SBOM, off-by-one, WAL backup restore, hardlink/symlink, and CLI checks.
        with pytest.raises(CheckpointError, match="external trust anchor"): load_and_verify_checkpoint(ckpt_dir, manifest)
        bad_m = copy.deepcopy(manifest); bad_m["license_spdx"] = "GPL-3.0-only"
        res_early = verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=bad_m, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, expected_coordinator_pubkey=coord_pk, bt_peer_addr=addr_ok, https_mirror_url=ok_url, allow_loopback_http=True, signer_seed_32b=VERIFIER_SEED)
        assert not res_early["passed"] and all(res_early["stages"][f] is False for f in ("schema_valid", "zero_pickle_verified", "bundle_hashes_verified", "state_roles_complete", "publisher_authorized"))
        loaded = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3)
        banned_sbom = json.dumps({"bomFormat": "CycloneDX", "specVersion": "1.6", "metadata": {"component": {"type": "application", "name": "common-knowledge", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}}, "components": [{"type": "library", "name": "nvidia-cublas-cu12", "version": "12.0.0", "purl": "pkg:pypi/nvidia-cublas-cu12@12.0.0", "licenses": [{"expression": "MIT"}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}]}).encode()
        bad_sbom_m = copy.deepcopy(manifest); bad_sbom_m["transitive_license_closure"]["sbom_blake3"] = blake3.blake3(banned_sbom).hexdigest()
        assert _verify_spdx_and_sbom(bad_sbom_m, {**loaded["loaded_raw"], "meta/cyclonedx-sbom.json": banned_sbom}) == (False, False)
        for off in (1, -1):
            assert not verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=20, cursor_step_offset=off, expected_coordinator_pubkey=coord_pk, bt_peer_addr=addr_ok, https_mirror_url=ok_url, allow_loopback_http=True)["passed"]

        # Closure 5: WAL safe recovery — roll-forward when staged target complete, and restore from backup when staged target missing!
        wal_dir, wal_m_path = tmp_path / "wal_ckpt", tmp_path / "wal_ckpt.manifest.json"
        stg_d, bak_d = tmp_path / ".gen-wal_ckpt-deadbeef", tmp_path / ".old-wal_ckpt-deadbeef"
        stg_m, bak_m = tmp_path / "gen-deadbeef-wal_ckpt.manifest.json", tmp_path / "old-deadbeef-wal_ckpt.manifest.json"
        exp_list = [f["relative_path"] for f in manifest["files"]]
        shutil.copytree(tmp_path / "ckpt_0", bak_d); bak_m.write_bytes(canonicalize_jcs(gen_manifest) + b"\n")
        shutil.copytree(ckpt_dir, stg_d); (stg_d / "model.safetensors").unlink(); stg_m.write_bytes(canonicalize_jcs(manifest) + b"\n")
        (tmp_path / ".txn-wal_ckpt.json").write_bytes(canonicalize_jcs({"state": "COMMITTING", "nonce": "deadbeef", "ckpt_dir": str(wal_dir), "m_path": str(wal_m_path), "stage_dir": str(stg_d), "stage_manifest": str(stg_m), "backup_dir": str(bak_d), "backup_manifest": str(bak_m), "manifest_blake3": loaded["manifest_blake3"], "expected_files": exp_list}) + b"\n")
        with pytest.raises(CheckpointError, match="backup restored"): recover_checkpoint_journal(wal_dir)
        assert load_and_verify_checkpoint(wal_dir, gen_manifest, expected_coordinator_pubkey=coord_pk)["publisher_authorized"]
        assert loads_strict_ijson(wal_m_path.read_text(encoding="utf-8"))["checkpoint_id"] == gen_manifest["checkpoint_id"]
        shutil.copytree(ckpt_dir, stg_d); stg_m.write_bytes(canonicalize_jcs(manifest) + b"\n"); os.replace(wal_dir, bak_d)
        (tmp_path / ".txn-wal_ckpt.json").write_bytes(canonicalize_jcs({"state": "COMMITTING", "nonce": "deadbeef", "ckpt_dir": str(wal_dir), "m_path": str(wal_m_path), "stage_dir": str(stg_d), "stage_manifest": str(stg_m), "backup_dir": str(bak_d), "backup_manifest": str(bak_m), "manifest_blake3": loaded["manifest_blake3"], "expected_files": exp_list}) + b"\n")
        assert load_and_verify_checkpoint(wal_dir, manifest, expected_coordinator_pubkey=coord_pk)["publisher_authorized"] and loads_strict_ijson(wal_m_path.read_text(encoding="utf-8"))["checkpoint_id"] == manifest["checkpoint_id"]

        # Symlink ancestor, symlink manifest, input hardlink on load, mid-round missing slot_weights, ValidationError wrap, and CLI!
        evil_real, evil_sym, victim_m, sym_m = tmp_path / "outside_ckpt", tmp_path / "evil_sym", tmp_path / "victim_m.json", tmp_path / "sym_m.json"
        evil_real.mkdir(); evil_sym.symlink_to(evil_real); victim_m.write_text("KEEP_INTACT", encoding="utf-8"); sym_m.symlink_to(victim_m)
        r_runner = DiLoCoRunner(cfg, st1, probe_stream=st2)
        with pytest.raises(CheckpointError, match="symlink"): r_runner.save_checkpoint(checkpoint_dir=evil_sym / "ckpt_evil", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_301_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
        with pytest.raises(CheckpointError, match="symlink"): r_runner.save_checkpoint(checkpoint_dir=tmp_path / "ckpt_sym_m", manifest_out_path=sym_m, project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_302_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
        assert not (evil_real / "ckpt_evil").exists() and victim_m.read_text(encoding="utf-8") == "KEEP_INTACT"
        with pytest.raises(CheckpointError, match="slot_weights_slots"):
            save_four_slot_checkpoint(checkpoint_dir=tmp_path / "mid_nosw", project_record=proj, experiment_record=exp, dataset_manifests=[ds], parent_checkpoint_record=gen_manifest, seed_32b=COORD_SEED, created_at_micros=1_797_772_201_000_000, checkpoint_seq=1, global_step=12, outer_round=2, tokens_consumed=100, dataset_manifest_blake3=ds_b3, code_commit_sha=COMMIT_40, metrics=manifest["metrics"], data_stream_cursor=loaded["data_stream_cursor"], rng_state=loaded["rng_state"], model_weights=loaded["model_weights"], outer_opt_state=loaded["outer_opt_state"], inner_optim_slots=loaded["inner_optim_slots"], ef_residuals_slots=loaded["ef_residuals_slots"], trainer_state=loaded["trainer_state"], config=loaded["config"], slot_weights_slots=None, mirror_base_url=TEST_CKPT_MIRROR)
        hl_copy = tmp_path / "hl_model_alias"; os.link(wal_dir / "model.safetensors", hl_copy)
        with pytest.raises(CheckpointError, match="hardlinked"): load_and_verify_checkpoint(wal_dir, manifest, expected_coordinator_pubkey=coord_pk)
        hl_copy.unlink()
        with monkeypatch.context() as mp:
            mp.setattr(ck_checkpoint_mod, "validate_records_bundle_acyclic", lambda *a, **kw: (_ for _ in ()).throw(ValidationError("bundled schema mismatch")))
            with pytest.raises(CheckpointError, match="bundled schema mismatch"): load_and_verify_checkpoint(ckpt_dir, manifest, expected_coordinator_pubkey=coord_pk)

        ref_p, seed_p, att_p = tmp_path / "ref.json", tmp_path / "ver.seed", tmp_path / "att.json"
        ref_p.write_text(json.dumps(ref_trace), encoding="utf-8"); seed_p.write_text("44" * 32 + "\n", encoding="utf-8")
        assert ck_cli_main(["parity", "verify", "--checkpoint-dir", str(ckpt_dir), "--manifest", str(manifest_path), "--reference-trace", str(ref_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "20"]) == 1
        assert ck_cli_main(["parity", "verify", "--checkpoint-dir", str(ckpt_dir), "--manifest", str(manifest_path), "--reference-trace", str(ref_p), "--shard", str(s1), "--probe-shard", str(s2), "--bt-peer", addr_ok, "--https-mirror-url", ok_url, "--allow-loopback-http-mirror", "--expected-coordinator-pubkey", coord_pk, "--expected-project-blake3", proj_b3, "--steps", "20", "--profile", "same_arch_deterministic", "--signer-seed-file", str(seed_p), "--attestation-out", str(att_p)]) == 0
        verify_public_record_signature(loads_strict_ijson(att_p.read_text(encoding="utf-8")))
    finally:
        for s in (ok_srv, srv_200, srv_weak, srv_flip, srv_tamp): s.shutdown(); s.server_close()
        stop_ok.set(); peer_ok.close(); stop_bad.set(); peer_bad.close()

    with pytest.raises(ParityError, match=">= 20"): verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=19, test_profile="launch_gate")
    with pytest.raises(ParityError, match=">= 5"): verify_checkpoint_parity(checkpoint_dir=ckpt_dir, checkpoint_manifest=manifest, dataset_shard_paths=[s1], probe_shard_paths=[s2], reference_trace=ref_trace, resumed_steps=4, test_profile="smoke")


def test_transport_pre_body_large_reject_wraps_as_transport_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3 / P1-8 / P2-2 / P2-4: Pre-body reject, bounded PUT response cap/redirect/chunked, split limits, retained byte budget, & HTTPError close."""
    import numpy as np
    from ck_diloco.sparseloco import encode_wire_fast

    big_arch = ModelArchSpec("mid-64", vocab_size=4096, d_model=256, n_layers=1, n_q_heads=4, n_kv_heads=2, head_dim=64, ffn_dim=256)
    codec = SparseLoCoCodec(big_arch, fixed_header_json_bytes=4096)
    zeros = {sp.name: np.zeros(sp.shape, dtype=np.float32) for sp in big_arch.tensor_specs()}
    big_wire = encode_wire_fast(codec, zeros, k=128)
    assert len(big_wire) > 100_000
    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    slot_signers = {0: pubkey_z32_from_seed(W0_SEED), 1: pubkey_z32_from_seed(W1_SEED)}

    # Separate default model (768 MiB) vs delta (64 MiB) limits.
    tx_def = SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk)
    assert tx_def.max_delta_content_length == 64 * 1024 * 1024 and tx_def.max_model_content_length == 768 * 1024 * 1024

    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_content_length=16_777_216, expected_k=128) as tx:
        with pytest.raises(TransportError, match="403"): tx.send_delta(1, 0, big_wire, step=501, tokens_processed=131_072, signer_seed_32b=W1_SEED, wire_mode="sparse")
        big_model = encode_safetensors_dict({"w": ("F32", [3_145_728], b"\x00" * 12_582_912)}, metadata={"r": "1"})
        with pytest.raises(TransportError, match="403"): tx.broadcast_global_model(1, big_model, coordinator_seed_32b=W1_SEED)
        with pytest.raises(TransportError, match="404"): tx.fetch_global_model(99, requester_seed_32b=W0_SEED)

    # Aggregate and per-round retained byte budgets + prompt eviction on collect_round_deltas.
    with SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_delta_content_length=len(big_wire) + 1024, max_total_buffered_bytes=len(big_wire) + 1024, max_round_buffered_bytes=len(big_wire) + 1024, expected_k=128) as tx_b:
        tx_b.send_delta(1, 0, big_wire, step=501, tokens_processed=131_072, signer_seed_32b=W0_SEED, wire_mode="sparse")
        with pytest.raises(TransportError, match="413"): tx_b.send_delta(1, 1, big_wire, step=501, tokens_processed=131_072, signer_seed_32b=W1_SEED, wire_mode="sparse")
        got = tx_b.collect_round_deltas(1, [0], min_workers=1, timeout_sec=1.0)
        assert 0 in got and 1 not in tx_b._deltas

    # Malicious PUT server responses (oversized > 64 KiB, chunked Transfer-Encoding, 302 redirect, slow-drip deadline) rejected before unbounded read!
    mode_ref = ["oversize"]
    class _EvilPut(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): return
        def do_PUT(self):
            if cl := int(self.headers.get("Content-Length") or "0"): self.rfile.read(cl)
            m = mode_ref[0]
            if m == "oversize": self.send_response(200); self.send_header("Content-Length", str(2 * 1024 * 1024)); self.end_headers()
            elif m == "chunked": self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); self.wfile.write(b"2\r\nok\r\n0\r\n\r\n")
            elif m == "redirect": self.send_response(302); self.send_header("Location", "http://169.254.169.254/"); self.send_header("Content-Length", str(2 * 1024 * 1024)); self.end_headers()
            elif m == "slow": self.send_response(200); self.send_header("Content-Length", "10"); self.end_headers(); self.wfile.write(b"12345"); self.wfile.flush(); time.sleep(0.5)
    evil_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EvilPut); threading.Thread(target=evil_srv.serve_forever, daemon=True).start()
    try:
        tx_evil = SafetensorsHTTPTransport(codec=codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, socket_timeout_sec=0.2, max_put_response_bytes=1024)
        with monkeypatch.context() as mp:
            mp.setattr(type(tx_evil), "base_url", property(lambda self: f"http://127.0.0.1:{evil_srv.server_address[1]}"))
            small_m = encode_safetensors_dict({"w": ("F32", [2], pack_f32_bytes([1.0, 2.0]))}, metadata={"r": "1"})
            for m_name, err_pat in (("oversize", "exceeds cap"), ("chunked", "Transfer-Encoding"), ("redirect", "redirect"), ("slow", "deadline|timed out|transport error")):
                mode_ref[0] = m_name
                with pytest.raises(TransportError, match=err_pat): tx_evil.broadcast_global_model(1, small_m, coordinator_seed_32b=COORD_SEED)
    finally: evil_srv.shutdown(); evil_srv.server_close()


def test_canonical_fp32_packer_and_real_torch_microbatch_accum_amp_grad_ckpt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Crash-atomic safetensors, mmap iterator close, grad-accum, quarantine rollback, and eval guard."""
    import numpy as np
    from ck_diloco.checkpoint import _pack_f32_state_dict, save_canonical_fp32_safetensors
    from ck_diloco.codec import CodecValidationError

    arr_a = np.asarray([1.0, -2.5, 3.25, 0.0], dtype=np.float32)
    raw1, tc1 = _pack_f32_state_dict({"z": ([2, 2], arr_a), "a": ([4], arr_a)}, {"step": "0", "arch": "test", "role": "model_weights"})
    raw2, tc2 = _pack_f32_state_dict({"a": ([4], arr_a), "z": ([2, 2], arr_a)}, {"role": "model_weights", "step": "0", "arch": "test"})
    assert tc1 == tc2 == 2 and raw1 == raw2
    hl = struct.unpack_from("<Q", raw1, 0)[0]
    assert raw1[8 : 8 + hl].decode("ascii").startswith('{"__metadata__":{"arch":"test","role":"model_weights","step":"0"},"a":')
    dig, tc_s = save_canonical_fp32_safetensors(tmp_path, "streamed.safetensors", {"z": ([2, 2], arr_a), "a": ([4], arr_a)}, {"role": "model_weights", "step": "0", "arch": "test"})
    assert tc_s == 2 and dig["sha256"] == hashlib.sha256(raw1).hexdigest()
    orig_bytes = (tmp_path / "streamed.safetensors").read_bytes()
    with monkeypatch.context() as mp:
        mp.setattr(ck_checkpoint_mod, "_verify_safetensors_file_streaming", lambda *a, **kw: (_ for _ in ()).throw(ArtifactValidationError("simulated verify crash")))
        with pytest.raises(ArtifactValidationError, match="simulated verify crash"):
            save_canonical_fp32_safetensors(tmp_path, "streamed.safetensors", {"a": ([4], arr_a * 2.0)}, {"role": "model_weights"})
    assert (tmp_path / "streamed.safetensors").read_bytes() == orig_bytes and not list(tmp_path.glob(".*.tmp"))
    with MmapSafetensorsDict(tmp_path / "streamed.safetensors") as mm_d:
        it = iter(mm_d["a"][1]); assert next(it) == 1.0
    assert mm_d._mm.closed and next(it) == -2.5
    with pytest.raises(CodecValidationError, match="non-finite"):
        _pack_f32_state_dict({"bad": ([2], np.asarray([1.0, float("nan")], dtype=np.float32))}, {"role": "x"})

    torch = pytest.importorskip("torch")
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=2, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    s1, s2 = _make_tok16_shard(tmp_path / "mb1.tok16", vocab_size=64, n_tokens=2048, salt=3), _make_tok16_shard(tmp_path / "mb2.tok16", vocab_size=64, n_tokens=2048, salt=11)
    st1 = DeterministicTokenStream([s1], vocab_size=64, seq_len=8, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=5)
    st2 = DeterministicTokenStream([s2], vocab_size=64, seq_len=8, permutation_seed=34_521, dataset_manifest_blake3="d" * 64, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=5)
    with pytest.raises(ValueError, match="unsupported device"): DiLoCoRunner(DiLoCoConfig.for_arch(mini_arch, seq_len=8, microbatches_per_step=4, seqs_per_microbatch=5, device="tpu:0"), st1, probe_stream=st2, use_torch_backend=True)
    with pytest.raises(ValueError, match="microbatch_size"): DiLoCoRunner(DiLoCoConfig.for_arch(mini_arch, seq_len=8, microbatches_per_step=4, seqs_per_microbatch=5, microbatch_size=0), st1, probe_stream=st2, use_torch_backend=True)

    # Non-divisible batch_size % microbatch_size != 0 (5 seqs / mb=2) matches mb=5 AND isolated grad_checkpoint parity!
    cfg_mb5 = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=5, microbatch_size=5, grad_checkpoint=False, use_bf16_amp=False, device="cpu")
    cfg_mb2_nc = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=5, microbatch_size=2, grad_checkpoint=False, use_bf16_amp=False, device="cpu")
    cfg_mb2_gc = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=5, microbatch_size=2, grad_checkpoint=True, use_bf16_amp=False, device="cpu")
    assert cfg_mb2_nc.grad_accum_steps_for(5) == 3 and cfg_mb5.grad_accum_steps_for(5) == 1
    r_mb5, r_mb2_nc, r_mb2_gc = (DiLoCoRunner(c, st1, probe_stream=st2, use_torch_backend=True) for c in (cfg_mb5, cfg_mb2_nc, cfg_mb2_gc))
    t5, t2_nc, t2_gc = r_mb5.run_steps(2), r_mb2_nc.run_steps(2), r_mb2_gc.run_steps(2)
    assert abs(t5[0]["loss"] - t2_nc[0]["loss"]) < 1e-5 and abs(t2_nc[1]["loss"] - t2_gc[1]["loss"]) < 1e-5
    for name in r_mb5._torch_global:
        assert float((r_mb5._torch_global[name] - r_mb2_nc._torch_global[name]).abs().max().item()) < 1e-5
        assert float((r_mb2_nc._torch_global[name] - r_mb2_gc._torch_global[name]).abs().max().item()) < 1e-5
    assert r_mb5.last_hygiene_result is not None and not r_mb5.last_hygiene_result.rolled_back and r_mb5.last_hygiene_result.aggregated_delta is not None and "torch_cpu_rng_hex" in r_mb5.rng_state

    # Canary rollback restores FULL round-start snapshot AND enters quarantine halting run_steps + save_checkpoint!
    r_q = DiLoCoRunner(cfg_mb2_gc, st1, probe_stream=st2, use_torch_backend=True, canary_secret=b"torch-q-canary-secret-0123456789"); r_q.run_steps(2)
    snap_step, snap_round, snap_opt_step = r_q.global_step, r_q.outer_round, r_q._torch_slot_opt[0]["step"]
    snap_m0, snap_g = r_q._torch_slot_opt[0]["m"]["model.embed_tokens.weight"].clone(), r_q._torch_global["model.embed_tokens.weight"].clone()
    r_q.run_steps(1); assert r_q._torch_slot_opt[0]["step"] == snap_opt_step + 1
    for s in range(4):
        for n in r_q._torch_slot_params[s]: r_q._torch_slot_params[s][n] = r_q._torch_slot_params[s][n] + 3.0
    tr_halt = r_q.run_steps(3)
    assert len(tr_halt) == 1 and tr_halt[0]["rolled_back"] is True and tr_halt[0]["quarantined"] is True and r_q.quarantined is True
    assert r_q.global_step == snap_step and r_q.outer_round == snap_round and r_q._torch_slot_opt[0]["step"] == snap_opt_step
    assert torch.equal(r_q._torch_slot_opt[0]["m"]["model.embed_tokens.weight"], snap_m0) and torch.equal(r_q._torch_global["model.embed_tokens.weight"], snap_g)
    with pytest.raises(RuntimeError, match="quarantined"): r_q.run_steps(1)
    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    with pytest.raises(RuntimeError, match="quarantined"): r_q.save_checkpoint(checkpoint_dir=tmp_path / "blocked_q", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_999_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    r_q.clear_quarantine(); assert not r_q.quarantined and len(r_q.run_steps(1)) == 1

    # _torch_eval_loss mid-load exception restores _torch_global onto _torch_model!
    bad_cand = {n: t.clone() + 5.0 for n, t in r_q._torch_global.items()}; bad_cand["model.norm.weight"] = torch.zeros(3)
    with pytest.raises(ValueError, match="shape mismatch"): r_q._torch_eval_loss(bad_cand, st2.probe_batch(0, n_seqs=2))
    assert torch.equal(dict(r_q._torch_model.named_parameters())["model.embed_tokens.weight"].detach().cpu(), r_q._torch_global["model.embed_tokens.weight"])

    # Transport broadcast failure mid-outer-sync leaves global/EF/outer_round rolled back cleanly!
    m_codec, w_seeds = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=4096), {0: W0_SEED, 1: W1_SEED, 2: W2_SEED, 3: W3_SEED}
    cfg_amp = DiLoCoConfig.for_arch(mini_arch, seq_len=8, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=2, microbatch_size=1, grad_checkpoint=True, use_bf16_amp=True, device="cpu")
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers={k: pubkey_z32_from_seed(v) for k, v in w_seeds.items()}, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), expected_k=128) as tx_amp:
        r_amp = DiLoCoRunner(cfg_amp, st1, probe_stream=st2, transport=tx_amp, worker_seeds=w_seeds, coordinator_seed=COORD_SEED, use_torch_backend=True)
        g_init = r_amp._torch_global["model.embed_tokens.weight"].clone()
        with monkeypatch.context() as mp:
            mp.setattr(tx_amp, "broadcast_global_model", lambda *a, **kw: (_ for _ in ()).throw(TransportError("injected broadcast drop")))
            with pytest.raises(TransportError, match="injected broadcast drop"): r_amp.run_steps(2)
        assert r_amp.outer_round == 0 and r_amp.global_step == 0 and torch.equal(r_amp._torch_global["model.embed_tokens.weight"], g_init)
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers={k: pubkey_z32_from_seed(v) for k, v in w_seeds.items()}, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED), expected_k=128) as tx_ok:
        r_ok = DiLoCoRunner(cfg_amp, st1, probe_stream=st2, transport=tx_ok, worker_seeds=w_seeds, coordinator_seed=COORD_SEED, use_torch_backend=True)
        tr_ok = r_ok.run_steps(2)
        assert tr_ok[-1]["outer_synced"] and tr_ok[-1]["sparseloco_active"] and tx_ok.metrics_snapshot().rounds_completed == 1 and all(math.isfinite(x["loss"]) for x in tr_ok)


def test_calibrated_transport_budgets_eviction_prethread_singleflight_sbom_and_tx_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codec-derived 150M caps, non-destructive eviction, pre-thread 503, single-flight, GET framing, fail-closed SBOM, inner-slot rollback, and transport-backed retry."""
    import importlib.metadata as _im
    from ck_diloco.codec import DENSE_BF16_WIRE_BYTES, FP32_MASTER_BYTES

    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    w_seeds = {0: W0_SEED, 1: W1_SEED, 2: W2_SEED, 3: W3_SEED}
    slot_signers = {s: pubkey_z32_from_seed(sd) for s, sd in w_seeds.items()}

    # 1. Codec-derived 150M defaults support 4-worker dense BF16 warmup + 2 FP32 models; inconsistent overrides fail fast!
    c150 = SparseLoCoCodec(CANONICAL_150M_ARCH)
    tx150 = SafetensorsHTTPTransport(codec=c150, slot_signers=slot_signers, coordinator_pubkey=coord_pk)
    assert tx150.max_delta_content_length >= DENSE_BF16_WIRE_BYTES
    assert tx150.max_round_buffered_bytes >= 4 * DENSE_BF16_WIRE_BYTES
    assert tx150.max_total_buffered_bytes >= 4 * DENSE_BF16_WIRE_BYTES + 2 * FP32_MASTER_BYTES
    with pytest.raises(TransportError, match="inconsistent"):
        SafetensorsHTTPTransport(codec=c150, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_delta_content_length=200, max_round_buffered_bytes=100, max_total_buffered_bytes=500)
    with pytest.raises(TransportError, match="inconsistent"):
        SafetensorsHTTPTransport(codec=c150, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_model_content_length=600, max_total_buffered_bytes=500)

    # 2. Non-destructive eviction + P2 #2 incomplete-round eviction prunes replay metadata for retransmission!
    mini_arch = ModelArchSpec("mini-64", vocab_size=64, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    m_codec = SparseLoCoCodec(mini_arch, fixed_header_json_bytes=2048)
    m_small = encode_safetensors_dict({"w": ("F32", [16], pack_f32_bytes([0.5] * 16))}, metadata={"r": "1"})
    m_over = encode_safetensors_dict({"w": ("F32", [512], pack_f32_bytes([0.5] * 512))}, metadata={"r": "2"})
    budget = len(m_small) + 64
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_delta_content_length=budget, max_model_content_length=budget, max_round_buffered_bytes=budget, max_total_buffered_bytes=budget) as tx_ev:
        tx_ev.broadcast_global_model(1, m_small, coordinator_seed_32b=COORD_SEED)
        with pytest.raises(TransportError): tx_ev.broadcast_global_model(2, m_over, coordinator_seed_32b=COORD_SEED)
        assert tx_ev.fetch_global_model(1, requester_seed_32b=W0_SEED) == m_small
        m_small2 = encode_safetensors_dict({"w": ("F32", [16], pack_f32_bytes([0.25] * 16))}, metadata={"r": "2"})
        tx_ev.broadcast_global_model(2, m_small2, coordinator_seed_32b=COORD_SEED)  # evicts non-finalized round 1 + prunes seen_model_rounds
        tx_ev.broadcast_global_model(1, m_small, coordinator_seed_32b=COORD_SEED)  # retransmission succeeds!

    # 3. Pre-thread connection cap: 10 incomplete-header TCP sockets against cap=4 spawn <= 4 threads and excess get 503/close!
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_concurrent_requests=4, socket_timeout_sec=1.5) as tx_cap:
        host, port = tx_cap._server.server_address; t_before, socks, got_503 = threading.active_count(), [], 0
        try:
            for _ in range(10): sk = socket.create_connection((host, port), timeout=1.0); sk.settimeout(0.3); socks.append(sk)
            time.sleep(0.15)
            assert (threading.active_count() - t_before) <= 4
            for sk in socks:
                try: got_503 += int(b"503" in sk.recv(256))
                except OSError: pass
            assert got_503 >= 1
        finally:
            for sk in socks:
                try: sk.close()
                except OSError: pass

    # 4. P3 #7 Real concurrent HTTP PUT single-flight (409) & in-flight byte cap (413) over actual sockets!
    mini_tensors = {sp.name: [0.01] * sp.numel for sp in mini_arch.tensor_specs()}
    sp_wire = m_codec.encode_wire(mini_tensors, k=128)
    with SafetensorsHTTPTransport(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, max_delta_content_length=len(sp_wire) + 512, max_round_buffered_bytes=len(sp_wire) + 512, max_total_buffered_bytes=len(sp_wire) + 512, expected_k=128, socket_timeout_sec=2.0) as tx_sf:
        h_sf, p_sf = tx_sf._server.server_address
        slow_sk = socket.create_connection((h_sf, p_sf), timeout=1.0)
        try:
            sha_sf, b3_sf, ts_sf, nonce_sf = hashlib.sha256(sp_wire).hexdigest(), blake3.blake3(sp_wire).hexdigest(), int(time.time()), "aabbccddeeff0011"
            sig_sf = b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage_v2(1, 0, 501, 100, "sparse", sha_sf, b3_sf, ts_sf, nonce_sf)))
            hdrs = f"PUT /delta/1/0 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {len(sp_wire)}\r\nX-CK-Step: 501\r\nX-CK-Tokens: 100\r\nX-CK-Mode: sparse\r\nX-CK-Signer: {slot_signers[0]}\r\nX-CK-Request-Timestamp: {ts_sf}\r\nX-CK-Request-Nonce: {nonce_sf}\r\nX-CK-Signature: {sig_sf}\r\nX-CK-SHA256: {sha_sf}\r\nX-CK-BLAKE3: {b3_sf}\r\n\r\n"
            slow_sk.sendall(hdrs.encode("ascii") + sp_wire[:16])
            for _ in range(50):
                if ("delta", 1, 0) in tx_sf._inflight_keys: break
                time.sleep(0.01)
            assert ("delta", 1, 0) in tx_sf._inflight_keys
            with pytest.raises(TransportError, match="409"):
                tx_sf.send_delta(1, 0, sp_wire, step=501, tokens_processed=100, signer_seed_32b=W0_SEED, wire_mode="sparse")
            with pytest.raises(TransportError, match="413"):
                tx_sf.send_delta(1, 1, sp_wire, step=501, tokens_processed=100, signer_seed_32b=W1_SEED, wire_mode="sparse")
        finally:
            slow_sk.close()

    # 5. fetch_global_model single monotonic deadline + Transfer-Encoding + 302 redirect rejection!
    get_mode = ["redirect"]
    class _EvilGet(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): return
        def do_GET(self):
            gm = get_mode[0]
            if gm == "redirect": self.send_response(302); self.send_header("Location", "http://169.254.169.254/"); self.send_header("Content-Length", "0"); self.end_headers()
            elif gm == "chunked": self.send_response(200); self.send_header("Transfer-Encoding", "chunked"); self.end_headers(); self.wfile.write(b"2\r\nok\r\n0\r\n\r\n")
            elif gm == "slow": self.send_response(200); self.send_header("Content-Length", "10"); self.end_headers(); self.wfile.write(b"123"); self.wfile.flush(); time.sleep(0.5)
    g_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EvilGet); threading.Thread(target=g_srv.serve_forever, daemon=True).start()
    try:
        tx_eg = SafetensorsHTTPTransport(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, socket_timeout_sec=0.2)
        with monkeypatch.context() as mp:
            mp.setattr(type(tx_eg), "base_url", property(lambda self: f"http://127.0.0.1:{g_srv.server_address[1]}"))
            for gm, pat in (("redirect", "redirect"), ("chunked", "Transfer-Encoding"), ("slow", "deadline|timed out|failed")):
                get_mode[0] = gm
                with pytest.raises(TransportError, match=pat): tx_eg.fetch_global_model(1, requester_seed_32b=W0_SEED)
    finally: g_srv.shutdown(); g_srv.server_close()

    # 6. Fail-closed SBOM (legacy License, classifiers, OR-denied, missing/symlink files, stdlib PEP 508 markers + banned wildcard certifi)!
    from ck_diloco.checkpoint import _eval_sbom_dep_marker, _strict_dist_spdx
    orig_dist = _im.distribution
    def _mk_dist(meta: dict[str, Any], files: list[Path] | None = None, loc_fn: Any = None, reqs: list[str] | None = None) -> Any:
        class _FD:
            version = "1.0.0"
            def __init__(self) -> None: self.metadata, self.files, self.requires = meta, (files if files is not None else []), (reqs or [])
            def locate_file(self, f: Path) -> Path: return loc_fn(f) if loc_fn else Path(f)
        return _FD()
    for bad_meta in (
        {"Name": "x", "License-Expression": "GPL-3.0-only"}, {"Name": "x", "License-Expression": "MIT OR GPL-3.0-only"},
        {"Name": "x", "License": "GPL-3.0-only", "Classifier": ["License :: OSI Approved :: MIT License"]},
        {"Name": "x", "License": "GNU General Public License\nVersion 3\nCopyleft text", "Classifier": ["License :: OSI Approved :: MIT License"]},
        {"Name": "x", "License": "MIT", "Classifier": ["License :: OSI Approved :: GNU General Public License v3 (GPLv3)"]},
        {"Name": "x", "License": "MIT", "Classifier": ["License :: OSI Approved :: Apache Software License"]},
    ):
        with pytest.raises(CheckpointError): _strict_dist_spdx(_mk_dist(bad_meta), "x")
    with monkeypatch.context() as mp:
        mp.setattr(_im, "distribution", lambda n: (_ for _ in ()).throw(_im.PackageNotFoundError(n)) if n.lower() == "blake3" else orig_dist(n))
        with pytest.raises(CheckpointError, match="metadata missing"): _default_cyclonedx_sbom()
    missing_d = _mk_dist({"Name": "blake3", "License-Expression": "Apache-2.0"}, files=[Path("missing.py")], loc_fn=lambda f: tmp_path / "does_not_exist.py")
    with monkeypatch.context() as mp:
        mp.setattr(_im, "distribution", lambda n: missing_d if n.lower() == "blake3" else orig_dist(n))
        with pytest.raises(CheckpointError, match="missing or symlinked"): _default_cyclonedx_sbom()
    stub_f = tmp_path / "b3_stub.py"; stub_f.write_text("# stub\n", encoding="utf-8")
    certifi_d = _mk_dist({"Name": "blake3", "License-Expression": "Apache-2.0"}, files=[Path("b3_stub.py")], loc_fn=lambda f: stub_f, reqs=['certifi; python_full_version == "3.12.*"'])
    with monkeypatch.context() as mp:
        for mod in ("packaging", "packaging.requirements", "packaging.markers", "packaging.specifiers", "packaging.version"): mp.setitem(sys.modules, mod, None)
        assert _eval_sbom_dep_marker('demo ; extra == "x" or python_version >= "3.11"', set()) == (True, "demo", set())
        assert _eval_sbom_dep_marker('demo ; extra == "x"', set()) == (False, "demo", set())
        for bad_dep in ('demo ; unknown_var == "1"', 'demo ; (broken', 'demo garbage'):
            with pytest.raises(CheckpointError, match="PEP 508"): _eval_sbom_dep_marker(bad_dep, set())
        mp.setattr(_im, "distribution", lambda n: certifi_d if n.lower() == "blake3" else orig_dist(n))
        with pytest.raises(CheckpointError, match="banned"): _default_cyclonedx_sbom()

    # 7. Inner-slot exception rollback, pre-commit staging, abort retry, and checkpoint integrity!
    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    ds_r3_b3 = exp["dataset_manifest_ref"]["record_blake3"]
    s1, s2 = _make_tok16_shard(tmp_path / "r3_1.tok16", vocab_size=64, n_tokens=2048, salt=5), _make_tok16_shard(tmp_path / "r3_2.tok16", vocab_size=64, n_tokens=2048, salt=13)
    st1 = DeterministicTokenStream([s1], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=ds_r3_b3, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1)
    st2 = DeterministicTokenStream([s2], vocab_size=64, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=ds_r3_b3, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1)
    m_cfg = DiLoCoConfig.for_arch(mini_arch, seq_len=6, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=1)
    r_inner = DiLoCoRunner(m_cfg, st1, probe_stream=st2)
    orig_fg, calls_fg = r_inner._forward_and_grad, [0]
    def _boom_slot1(*a, **kw):
        calls_fg[0] += 1
        if calls_fg[0] == 2: raise RuntimeError("slot 1 boom")
        return orig_fg(*a, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(r_inner, "_forward_and_grad", _boom_slot1)
        with pytest.raises(RuntimeError, match="slot 1 boom"): r_inner.run_steps(1)
    assert r_inner.quarantined is True and r_inner.global_step == 0 and r_inner._round_tokens[0] == 0 and r_inner.inner_optim_slots[0]["adamw.step"][1][0] == 0.0
    with pytest.raises(RuntimeError, match="quarantined"): r_inner.rejoin_slot_from_checkpoint(0, tmp_path / "none", {})
    r_inner.clear_quarantine(); assert not r_inner.quarantined
    # Tampered trainer_state.outer_round & bad optimizer tensor shape fail load_and_verify_checkpoint; bad rejoin leaves slot intact & quarantines!
    ck_ok_dir = tmp_path / "r4_ck_ok"
    ck_ok_m, ck_ok_mp = r_inner.save_checkpoint(checkpoint_dir=ck_ok_dir, project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_500_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    assert len(r_inner.run_steps(1)) == 1
    def _resign_ckpt(dst: Path, mut_fn: Any) -> dict[str, Any]:
        from ck_core.paths import compute_bundle_merkle_blake3
        shutil.copytree(ck_ok_dir, dst); mut_fn(dst)
        m2 = copy.deepcopy(ck_ok_m)
        for fe in m2["files"]:
            d = file_digests((dst / fe["relative_path"]).read_bytes(), piece_length=262_144)
            fe.update({k: d[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")})
        m2["bundle_merkle_blake3"] = compute_bundle_merkle_blake3(m2["files"])
        return sign_public_record(m2, m2["signature"]["canonical_storage_path"], COORD_SEED)
    bad_round_m = _resign_ckpt(tmp_path / "r4_ck_bad_round", lambda d: (d / "trainer_state.json").write_text(json.dumps({**loads_strict_ijson((d / "trainer_state.json").read_bytes()), "outer_round": 99}), encoding="utf-8"))
    with pytest.raises(CheckpointError, match="outer_round"): load_and_verify_checkpoint(tmp_path / "r4_ck_bad_round", bad_round_m, expected_coordinator_pubkey=coord_pk)
    bad_round_mp = tmp_path / "r4_bad_round_m.json"; bad_round_mp.write_bytes(canonicalize_jcs(bad_round_m))
    assert ck_cli_main(["diloco", "run", "--profile", "smoke", "--shard", str(s1), "--probe-shard", str(s2), "--checkpoint-in", str(tmp_path / "r4_ck_bad_round"), "--manifest", str(bad_round_mp), "--expected-coordinator-pubkey", coord_pk, "--steps", "1"]) == 2
    bad_shape_m = _resign_ckpt(tmp_path / "r4_ck_bad_shape", lambda d: (d / "inner_optim_slot_0.safetensors").write_bytes(encode_safetensors_dict({"adamw.step": ("F32", [1], pack_f32_bytes([1.0])), "m.model.embed_tokens.weight": ("F32", [2, 2], pack_f32_bytes([0.0]*4))}, metadata={"role": "inner_optim_slot"})))
    with pytest.raises(CheckpointError, match="shape"): load_and_verify_checkpoint(tmp_path / "r4_ck_bad_shape", bad_shape_m, expected_coordinator_pubkey=coord_pk)
    # Rejoin with a valid checkpoint of a DIFFERENT arch fails pre-validation, preserves live slot 0 weights, and quarantines!
    other_arch = ModelArchSpec("mini-128", vocab_size=128, d_model=64, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=64, ffn_dim=64)
    so1, so2 = _make_tok16_shard(tmp_path / "ro1.tok16", vocab_size=128, n_tokens=2048, salt=3), _make_tok16_shard(tmp_path / "ro2.tok16", vocab_size=128, n_tokens=2048, salt=7)
    r_other = DiLoCoRunner(DiLoCoConfig.for_arch(other_arch, seq_len=6, inner_steps_h=2, ef_warmup_steps=1, microbatches_per_step=4, seqs_per_microbatch=1), DeterministicTokenStream([so1], vocab_size=128, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=ds_r3_b3, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1), probe_stream=DeterministicTokenStream([so2], vocab_size=128, seq_len=6, permutation_seed=34_521, dataset_manifest_blake3=ds_r3_b3, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1))
    ck_other_m, _ = r_other.save_checkpoint(checkpoint_dir=tmp_path / "r4_ck_other", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_769_600_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    pre_slot0 = copy.deepcopy(r_inner.slot_weights[0])
    with pytest.raises(ValueError, match="disagree|mismatch"): r_inner.rejoin_slot_from_checkpoint(0, tmp_path / "r4_ck_other", ck_other_m, expected_coordinator_pubkey=coord_pk)
    assert r_inner.quarantined is True and r_inner.slot_weights[0] == pre_slot0
    r_inner.clear_quarantine()

    # Transport-backed rollback & retry on HTTP + Hivemind (broadcast drop, fetch drop, pre-commit snapshot failure, abort retry, canary rollback)!
    for tx_kind in ("http", "hivemind"):
        ctx_mgr = SafetensorsHTTPTransport(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, expected_k=128) if tx_kind == "http" else HivemindTransportAdapter(codec=m_codec, slot_signers=slot_signers, coordinator_pubkey=coord_pk, live_dht=False, expected_k=128)
        with ctx_mgr as tx_r:
            r_tx = DiLoCoRunner(m_cfg, st1, probe_stream=st2, transport=tx_r, worker_seeds=w_seeds, coordinator_seed=COORD_SEED, canary_secret=b"r4-tx-canary-secret-0123456789ab")
            for meth, msg in (("broadcast_global_model", "bcast drop"), ("fetch_global_model", "fetch drop")):
                with monkeypatch.context() as mp:
                    mp.setattr(tx_r, meth, lambda *a, _m=msg, **kw: (_ for _ in ()).throw(TransportError(_m)))
                    with pytest.raises(TransportError, match=msg): r_tx.run_steps(2)
                assert r_tx.quarantined is True and r_tx.outer_round == 0 and r_tx.global_step == 0 and r_tx.last_hygiene_result is None
                r_tx.clear_quarantine()
            # Snapshot failure BEFORE commit_round leaves transport unfinalized so retry succeeds on same transport!
            with monkeypatch.context() as mp:
                mp.setattr(r_tx, "_capture_round_snapshot", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("snap oom")))
                with pytest.raises(RuntimeError, match="snap oom"): r_tx.run_steps(2)
            assert r_tx.quarantined is True and r_tx.outer_round == 0 and 1 not in tx_r._win.finalized_rounds
            r_tx.clear_quarantine()
            # P2 #3: transient abort_round error retains _pending_transport_round so clear_quarantine retries abort!
            with monkeypatch.context() as mp:
                mp.setattr(tx_r, "broadcast_global_model", lambda *a, **kw: (_ for _ in ()).throw(TransportError("bcast2")))
                mp.setattr(tx_r, "abort_round", lambda *a, **kw: (_ for _ in ()).throw(TransportError("abort down")))
                with pytest.raises(TransportError, match="bcast2"): r_tx.run_steps(2)
                assert r_tx._pending_transport_round == 1
                with pytest.raises(TransportError, match="abort down"): r_tx.clear_quarantine()
                assert r_tx.quarantined is True and r_tx._pending_transport_round == 1
            r_tx.clear_quarantine(); assert r_tx._pending_transport_round is None and not r_tx.quarantined
            # Canary rollback preserves rejected last_hygiene_result, then clear_quarantine + retry succeeds!
            r_tx.run_steps(1)
            for s in range(4):
                for kn, (sh, vals) in r_tx.slot_weights[s].items(): r_tx.slot_weights[s][kn] = (sh, [v + 3.0 for v in vals])
            tr_c = r_tx.run_steps(1)
            assert tr_c[0]["rolled_back"] is True and r_tx.quarantined is True and r_tx.last_hygiene_result is not None and r_tx.last_hygiene_result.rolled_back is True
            r_tx.clear_quarantine()
            tr_ok2 = r_tx.run_steps(2)
            assert tr_ok2[-1]["outer_synced"] is True and tr_ok2[-1]["rolled_back"] is False and tx_r.metrics_snapshot().rounds_completed == 1


def _decode_bencode(buf: bytes, pos: int = 0) -> tuple[Any, int]:
    ch = buf[pos : pos + 1]
    if ch == b"i":
        end = buf.index(b"e", pos + 1)
        return int(buf[pos + 1 : end]), end + 1
    if ch == b"l":
        out, pos = [], pos + 1
        while buf[pos : pos + 1] != b"e":
            val, pos = _decode_bencode(buf, pos)
            out.append(val)
        return out, pos + 1
    if ch == b"d":
        out_d, pos = {}, pos + 1
        while buf[pos : pos + 1] != b"e":
            k, pos = _decode_bencode(buf, pos)
            v, pos = _decode_bencode(buf, pos)
            out_d[k] = v
        return out_d, pos + 1
    col = buf.index(b":", pos)
    n = int(buf[pos:col])
    return buf[col + 1 : col + 1 + n], col + 1 + n


def _bencoded_file_tree_order(tree: dict[bytes, Any], prefix: tuple[str, ...] = ()) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for k, v in tree.items():
        if k == b"":
            out.append(("/".join(prefix), int(v[b"length"])))
        else:
            out.extend(_bencoded_file_tree_order(v, prefix + (k.decode("utf-8"),)))
    return out


def _serve_standard_bep52_bt_peer(
    root_dir: Path,
    manifest: dict,
    *,
    tamper_rel: str | None = None,
    early_close_on_tail: bool = False,
    flood_keepalives: int = 0,
) -> tuple[socket.socket, threading.Event, str, list[int]]:
    """Serve a standard BEP 52 BitTorrent v2 TCP peer deriving piece order independently from the bencoded file tree."""
    from ck_diloco.records import bencode, build_bep52_v2_info_dict

    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    ih, tname, piece_len = str(bt_loc["infohash_v2"]), str(bt_loc["torrent_name"]), int(bt_loc["piece_length"])
    info_obj, _ = build_bep52_v2_info_dict(
        tname,
        [(e["relative_path"], int(e["byte_length"]), e["pieces_root"]) for e in manifest["files"]],
        piece_len,
        is_multi_file=bool(bt_loc.get("is_multi_file", True)),
    )
    info_d, _ = _decode_bencode(bencode(info_obj))
    ft_order = _bencoded_file_tree_order(info_d[b"file tree"])
    piece_map: dict[int, tuple[str, int]] = {}
    p_cur = 0
    for rel, exp_len in ft_order:
        if exp_len > 0:
            n_pcs = (exp_len + piece_len - 1) // piece_len
            for k in range(n_pcs):
                piece_map[p_cur + k] = (rel, k * piece_len)
            p_cur += n_pcs

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.1)
    stop_ev = threading.Event()
    ih_trunc = bytes.fromhex(ih)[:20]
    conn_count = [0]

    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            c = conn.recv(n - len(out))
            if not c:
                break
            out.extend(c)
        return bytes(out)

    def _handle(conn: socket.socket) -> None:
        conn_count[0] += 1
        try:
            conn.settimeout(3.0)
            hs = _recv_exact(conn, 68)
            if len(hs) != 68 or hs[:20] != b"\x13BitTorrent protocol" or hs[28:48] != ih_trunc:
                return
            conn.settimeout(0.05)
            try:
                peek = conn.recv(4, socket.MSG_PEEK)
            except socket.timeout:
                peek = b""
            conn.settimeout(3.0)
            if early_close_on_tail and peek:
                return
            conn.sendall(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x14" + ih_trunc + b"-LT20A0-123456789012")
            if peek.startswith(b"urn:"):
                return
            mlen_b = _recv_exact(conn, 4)
            if len(mlen_b) != 4:
                return
            mlen = struct.unpack(">I", mlen_b)[0]
            _ = _recv_exact(conn, mlen)
            if flood_keepalives > 0:
                conn.sendall(b"\x00\x00\x00\x00" * flood_keepalives)
                return
            conn.sendall(struct.pack(">IB", 1, 14) + struct.pack(">IB", 1, 1))
            while True:
                lb = _recv_exact(conn, 4)
                if len(lb) != 4:
                    break
                ln = struct.unpack(">I", lb)[0]
                if ln == 0:
                    continue
                body = _recv_exact(conn, ln)
                if len(body) != ln or body[0] != 6 or len(body) != 13:
                    break
                p_idx, p_off, blen = struct.unpack(">III", body[1:])
                rel, file_base = piece_map[p_idx]
                raw = bytearray((root_dir / rel).read_bytes()[file_base + p_off : file_base + p_off + blen])
                if tamper_rel == rel and raw:
                    raw[0] ^= 0xFF
                conn.sendall(struct.pack(">IBII", 9 + len(raw), 7, p_idx, p_off) + bytes(raw))
        except OSError:
            pass
        finally:
            conn.close()

    def _loop() -> None:
        while not stop_ev.is_set():
            try:
                c, _ = srv.accept()
                threading.Thread(target=_handle, args=(c,), daemon=True).start()
            except socket.timeout:
                continue
            except OSError:
                break

    threading.Thread(target=_loop, daemon=True).start()
    return srv, stop_ev, f"127.0.0.1:{srv.getsockname()[1]}", conn_count


def test_cross_project_fork_checkpoint_anchor_and_standard_bep52_wire_peer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as _time
    from ck_core.cli import main as ck_main
    from ck_core.crypto import CryptoContractError, verify_publisher_authorization
    from ck_diloco import parity as parity_mod
    from ck_diloco.parity import _resolve_and_pin_host, _verify_bep52_peer
    from ck_diloco.records import crockford_encode_timestamp_id

    proj_a, exp_a, ds_a = _make_project_and_experiment(COORD_SEED)
    ds_a_b3 = exp_a["dataset_manifest_ref"]["record_blake3"]
    proj_a_uri = f"pubky://{proj_a['author_pubkey']}{proj_a['signature']['canonical_storage_path']}"
    coord_pk = str(proj_a["author_pubkey"])
    fork_seed = bytes.fromhex("77" * 32)
    fork_pk = pubkey_z32_from_seed(fork_seed)
    # Intentionally reuse the EXACT SAME project_slug and experiment_id under a different owner key!
    same_slug = str(proj_a["project_slug"])
    same_exp_id = str(exp_a["experiment_id"])
    proj_b_path = f"/pub/common-knowledge/v1/projects/{same_slug}.json"
    proj_b = sign_public_record(
        {**{k: v for k, v in proj_a.items() if k != "signature"}, "project_slug": same_slug, "author_pubkey": fork_pk},
        proj_b_path, fork_seed,
    )
    proj_b_uri, proj_b_b3 = f"pubky://{fork_pk}{proj_b_path}", blake3.blake3(canonicalize_jcs(proj_b)).hexdigest()
    exp_b_path = f"/pub/common-knowledge/v1/experiments/{same_slug}/{same_exp_id}.json"
    exp_b = sign_public_record(
        {**{k: v for k, v in exp_a.items() if k != "signature"}, "experiment_id": same_exp_id, "project_slug": same_slug, "project_uri": proj_b_uri, "project_record_blake3": proj_b_b3, "author_pubkey": fork_pk, "coordinator_pubkey": fork_pk},
        exp_b_path, fork_seed,
    )

    s1 = _make_tok16_shard(tmp_path / "p1.tok16", salt=11)
    s2 = _make_tok16_shard(tmp_path / "p2.tok16", salt=22)
    cfg = DiLoCoConfig.smoke(inner_steps_h=4, ef_warmup_steps=4)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_a_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_a_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2)
    gen_m, _ = runner.save_checkpoint(checkpoint_dir=tmp_path / "gen", project_record=proj_a, experiment_record=exp_a, dataset_manifests=[ds_a], seed_32b=COORD_SEED, created_at_micros=1_797_770_000_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    runner.run_steps(4)
    parent_m, _ = runner.save_checkpoint(checkpoint_dir=tmp_path / "parent_s4", project_record=proj_a, experiment_record=exp_a, dataset_manifests=[ds_a], parent_checkpoint_record=gen_m, seed_32b=COORD_SEED, created_at_micros=1_797_771_000_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    parent_b3 = blake3.blake3(canonicalize_jcs(parent_m)).hexdigest()

    # 1. Default allow_cross_project_fork_anchor=False MUST reject cross-project anchor!
    with pytest.raises(CryptoContractError, match="different project"):
        runner.save_checkpoint(checkpoint_dir=tmp_path / "fork_denied", project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a], parent_checkpoint_record=parent_m, seed_32b=fork_seed, created_at_micros=1_797_772_000_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    assert not (tmp_path / "fork_denied").exists()

    # 2. allow_cross_project_fork_anchor=True without parent project/experiment records MUST still fail closed!
    with pytest.raises(CryptoContractError, match="parent_project and parent_experiment"):
        runner.save_checkpoint(checkpoint_dir=tmp_path / "fork_no_ctx", project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a], parent_checkpoint_record=parent_m, allow_cross_project_fork_anchor=True, seed_32b=fork_seed, created_at_micros=1_797_772_050_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)

    # 3. Same-slug cross-owner fork anchor at equal step (seq=1, step=4) succeeds and passes external parent pins!
    fork_dir = tmp_path / "fork_ok"
    fork_m, fork_m_path = runner.save_checkpoint(
        checkpoint_dir=fork_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=parent_m, allow_cross_project_fork_anchor=True,
        parent_project_record=proj_a, parent_experiment_record=exp_a,
        seed_32b=fork_seed, created_at_micros=1_797_772_100_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    verify_publisher_authorization(fork_m, proj_b, exp_b, parent_checkpoint=parent_m, allow_cross_project_fork_anchor=True, parent_project=proj_a, parent_experiment=exp_a)
    with pytest.raises(CheckpointError, match="different project"):
        load_and_verify_checkpoint(fork_dir, fork_m, expected_coordinator_pubkey=fork_pk)
    loaded_fork = load_and_verify_checkpoint(
        fork_dir, fork_m, expected_coordinator_pubkey=fork_pk, allow_cross_project_fork_anchor=True,
        expected_parent_project_uri=proj_a_uri, expected_parent_checkpoint_blake3=parent_b3,
        expected_parent_coordinator_pubkey=coord_pk,
    )
    assert loaded_fork["publisher_authorized"] is True
    with pytest.raises(CheckpointError, match="external parent trust anchor pin mismatch"):
        load_and_verify_checkpoint(fork_dir, fork_m, expected_coordinator_pubkey=fork_pk, allow_cross_project_fork_anchor=True, expected_parent_checkpoint_blake3="0" * 64)

    # 4. Successor checkpoint (seq=2, step=8) carrying parent A (seq=1, step=4) + fork B (seq=1, step=4) passes DAG and provenance closure!
    ref_trace = runner.run_steps(5)
    child_dir = tmp_path / "fork_child_s9"
    child_m, _ = runner.save_checkpoint(
        checkpoint_dir=child_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[parent_m, proj_a, exp_a],
        seed_32b=fork_seed, created_at_micros=1_797_772_200_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    assert load_and_verify_checkpoint(child_dir, child_m, expected_coordinator_pubkey=fork_pk)["publisher_authorized"] is True

    # 5. Unreferenced self-signed record in meta/records_bundle.jsonl and conflicting duplicate URI fail closed!
    rogue_seed = bytes.fromhex("99" * 32)
    rogue_pk = pubkey_z32_from_seed(rogue_seed)
    rogue_proj = sign_public_record(
        {**{k: v for k, v in proj_a.items() if k != "signature"}, "project_slug": "rogue-unreferenced", "author_pubkey": rogue_pk},
        "/pub/common-knowledge/v1/projects/rogue-unreferenced.json", rogue_seed,
    )
    uncorr_dir = tmp_path / "fork_unreferenced"
    uncorr_m, _ = runner.save_checkpoint(
        checkpoint_dir=uncorr_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[rogue_proj],
        seed_32b=fork_seed, created_at_micros=1_797_772_250_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    with pytest.raises(CheckpointError, match="unreferenced record"):
        load_and_verify_checkpoint(uncorr_dir, uncorr_m, expected_coordinator_pubkey=fork_pk)

    conflict_proj = sign_public_record(
        {**{k: v for k, v in proj_b.items() if k != "signature"}, "name": "Conflicting Duplicate"},
        proj_b_path, fork_seed,
    )
    dup_parent = tmp_path / "dup_stage_check"
    dup_parent.mkdir()
    with pytest.raises(CheckpointError, match="conflicting duplicate record URI"):
        runner.save_checkpoint(
            checkpoint_dir=dup_parent / "fork_dup_conflict", project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
            parent_checkpoint_record=fork_m, prior_records=[conflict_proj],
            seed_32b=fork_seed, created_at_micros=1_797_772_260_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
            mirror_base_url=TEST_CKPT_MIRROR,
        )
    assert list(dup_parent.iterdir()) == []

    # 5b. Bundled AND omitted DatasetManifest binding: matching exp dataset_manifest_ref and manifest dataset_manifest_blake3 passes; mismatch or omission fails closed at save AND load!
    from ck_diloco.spdx_gate import build_permissive_dataset
    ds_docs = []
    for i in range(12):
        ev_obj = {"source": "peS2o", "license": "CC-BY-4.0"}
        ev_sha = hashlib.sha256(canonicalize_jcs(ev_obj)).hexdigest()
        ds_docs.append({
            "source": "peS2o", "doc_id": f"ds-bind-{i}", "license": "CC-BY-4.0",
            "source_commit_sha": COMMIT_40, "snapshot_identifier": "peS2o-2026-12",
            "source_url": "https://data.example.org/common-pile-v0.1/peS2o",
            "copyright_notice": "Copyright (c) Example Author", "title": f"Doc {i}", "author": "Example Author",
            "provenance_evidence": ev_obj, "provenance_evidence_sha256": ev_sha,
            "text": f"Open permissive sample {i} for Common Knowledge checkpoint binding.\n" * 6,
        })
    ds_res = build_permissive_dataset(ds_docs, output_dir=tmp_path / "ds_bind", project_slug=same_slug, seed_32b=fork_seed, created_at_micros=1_797_769_000_000_000, mirror_base_url=TEST_DS_MIRROR, tokenizer_max_merges=8)
    ds_m = ds_res["manifest"]
    ds_b3 = blake3.blake3(canonicalize_jcs(ds_m)).hexdigest()
    ds_uri = f"pubky://{ds_m['author_pubkey']}{ds_m['signature']['canonical_storage_path']}"
    exp_ds_id = crockford_encode_timestamp_id(1_797_769_050_000_000)
    exp_ds_path = f"/pub/common-knowledge/v1/experiments/{same_slug}/{exp_ds_id}.json"
    exp_ds = sign_public_record(
        {
            **{k: v for k, v in exp_b.items() if k != "signature"},
            "experiment_id": exp_ds_id, "created_at": 1_797_769_050_000_000,
            "dataset_manifest_ref": {**exp_b["dataset_manifest_ref"], "manifest_uri": ds_uri, "dataset_urn": ds_m["dataset_urn"], "record_blake3": ds_b3, "blake3": ds_b3},
        },
        exp_ds_path, fork_seed,
    )
    st_ds_ok = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    r_ds_ok = DiLoCoRunner(cfg, st_ds_ok, probe_stream=st2)
    ds_ok_dir = tmp_path / "ds_ckpt_ok"
    ds_ok_m, _ = r_ds_ok.save_checkpoint(checkpoint_dir=ds_ok_dir, project_record=proj_b, experiment_record=exp_ds, prior_records=[ds_m], seed_32b=fork_seed, created_at_micros=1_797_772_300_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    assert load_and_verify_checkpoint(ds_ok_dir, ds_ok_m, expected_coordinator_pubkey=fork_pk)["publisher_authorized"] is True
    # Mismatched manifest dataset_manifest_blake3 and omitted DatasetManifest fail closed at save_checkpoint AND load_and_verify_checkpoint!
    st_ds_bad = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3="a" * 64, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    r_ds_bad = DiLoCoRunner(cfg, st_ds_bad, probe_stream=st2)
    with pytest.raises(CheckpointError, match="disagrees with dataset_manifest_blake3"):
        r_ds_bad.save_checkpoint(checkpoint_dir=tmp_path / "ds_ckpt_bad", project_record=proj_b, experiment_record=exp_ds, prior_records=[ds_m], seed_32b=fork_seed, created_at_micros=1_797_772_350_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    with pytest.raises(CheckpointError, match="must be supplied"):
        r_ds_ok.save_checkpoint(checkpoint_dir=tmp_path / "ds_ckpt_omit_bad", project_record=proj_b, experiment_record=exp_ds, prior_records=[], seed_32b=fork_seed, created_at_micros=1_797_772_360_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    ds_omit_load = tmp_path / "ds_ckpt_omit_load"
    shutil.copytree(ds_ok_dir, ds_omit_load)
    rb_lines = [ln for ln in (ds_omit_load / "meta/records_bundle.jsonl").read_bytes().splitlines() if loads_strict_ijson(ln).get("schema_version") != "common-knowledge.dataset.v1"]
    (ds_omit_load / "meta/records_bundle.jsonl").write_bytes(b"\n".join(rb_lines) + b"\n")
    m_omit_load = copy.deepcopy(ds_ok_m)
    for fe in m_omit_load["files"]:
        if fe["relative_path"] == "meta/records_bundle.jsonl":
            fe.update({k: v for k, v in file_digests((ds_omit_load / "meta/records_bundle.jsonl").read_bytes(), piece_length=262_144).items() if k in ("byte_length", "sha256", "blake3", "pieces_root")})
    m_omit_load["bundle_merkle_blake3"] = compute_bundle_merkle_blake3(m_omit_load["files"])
    m_omit_load = sign_public_record(m_omit_load, m_omit_load["signature"]["canonical_storage_path"], fork_seed)
    with pytest.raises(CheckpointError, match="required provenance record missing"):
        load_and_verify_checkpoint(ds_omit_load, m_omit_load, expected_coordinator_pubkey=fork_pk)

    # 5c. Bundled ContributionRecord (gradient_step) verifies without KeyError and rejects tampered artifact_blake3!
    from ck_core.paths import build_contribution_path, step_bucket
    contrib_seed = bytes.fromhex("66" * 32)
    contrib_pk = pubkey_z32_from_seed(contrib_seed)
    contrib_ts = 1_797_772_150_000_000
    contrib_tid = crockford_encode_timestamp_id(contrib_ts)
    contrib_path = build_contribution_path(same_slug, same_exp_id, 9, contrib_tid)
    art_b3 = "7" * 64
    contrib_rec = sign_public_record(
        {
            "schema_version": "common-knowledge.contribution.v1",
            "timestamp_id": contrib_tid,
            "author_pubkey": contrib_pk,
            "project_slug": same_slug,
            "project_uri": proj_b_uri,
            "experiment_id": same_exp_id,
            "experiment_uri": f"pubky://{fork_pk}{exp_b_path}",
            "created_at": contrib_ts,
            "step_bucket": step_bucket(9),
            "target_step": 9,
            "kind": "gradient_step",
            "license_spdx": "Apache-2.0",
            "parent_checkpoint_uri": f"pubky://{fork_pk}{fork_m['signature']['canonical_storage_path']}",
            "parent_checkpoint_blake3": blake3.blake3(canonicalize_jcs(fork_m)).hexdigest(),
            "parent_bundle_merkle_blake3": fork_m["bundle_merkle_blake3"],
            "base_step": 4,
            "worker_slot": 0,
            "inner_steps_completed": 5,
            "tokens_processed": 1024,
            "local_train_loss": 3.5,
            "compression": {"scheme": "none"},
            "artifact": {
                "relative_path": "delta_slot_0.safetensors",
                "format": "safetensors",
                "byte_length": 1024,
                "sha256": "5" * 64,
                "blake3": art_b3,
                "pieces_root": "6" * 64,
                "locators": [
                    {"scheme": "btih-v2", "infohash_v2": "8" * 64, "torrent_name": "delta.safetensors", "piece_length": 16384, "is_multi_file": False, "single_file_pieces_root": "6" * 64},
                    {"scheme": "https", "url": "https://mirror.example.org/ck/delta.safetensors", "supports_range": True, "bep19_webseed": True},
                ],
            },
            "hardware_attestation": {"accelerator": "cpu", "precision": "fp32", "wall_time_sec": 1.0},
        },
        contrib_path, contrib_seed,
    )
    contrib_uri = f"pubky://{contrib_pk}{contrib_path}"
    contrib_b3 = blake3.blake3(canonicalize_jcs(contrib_rec)).hexdigest()
    contrib_ok_dir = tmp_path / "fork_with_contrib_ok"
    contrib_ok_m, _ = runner.save_checkpoint(
        checkpoint_dir=contrib_ok_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[contrib_rec],
        included_contributions=[{"contribution_uri": contrib_uri, "contribution_record_blake3": contrib_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": art_b3}],
        seed_32b=fork_seed, created_at_micros=1_797_772_370_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    assert load_and_verify_checkpoint(contrib_ok_dir, contrib_ok_m, expected_coordinator_pubkey=fork_pk)["publisher_authorized"] is True
    contrib_bad_dir = tmp_path / "fork_with_contrib_bad"
    contrib_bad_m, _ = runner.save_checkpoint(
        checkpoint_dir=contrib_bad_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[contrib_rec],
        included_contributions=[{"contribution_uri": contrib_uri, "contribution_record_blake3": contrib_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": "9" * 64}],
        seed_32b=fork_seed, created_at_micros=1_797_772_380_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    with pytest.raises(CheckpointError, match="artifact\\.blake3 disagrees"):
        load_and_verify_checkpoint(contrib_bad_dir, contrib_bad_m, expected_coordinator_pubkey=fork_pk)

    # 5c-2. Missing included_contributions record fails closed on BOTH save and load!
    with pytest.raises(CheckpointError, match="included_contributions record missing from prior_records"):
        runner.save_checkpoint(
            checkpoint_dir=tmp_path / "fork_missing_contrib_save", project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
            parent_checkpoint_record=fork_m, prior_records=[],
            included_contributions=[{"contribution_uri": contrib_uri, "contribution_record_blake3": contrib_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": art_b3}],
            seed_32b=fork_seed, created_at_micros=1_797_772_382_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
            mirror_base_url=TEST_CKPT_MIRROR,
        )
    # Signed manifest referencing an absent contribution record while meta/records_bundle.jsonl omits it must fail closed on load.
    absent_contrib_dir = tmp_path / "fork_missing_contrib_load"
    shutil.copytree(child_dir, absent_contrib_dir)
    absent_m_body = {
        **{k: v for k, v in child_m.items() if k != "signature"},
        "included_contributions": [{"contribution_uri": contrib_uri, "contribution_record_blake3": contrib_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": art_b3}],
    }
    absent_m = sign_public_record(absent_m_body, child_m["signature"]["canonical_storage_path"], fork_seed)
    with pytest.raises(CheckpointError, match="required provenance record missing"):
        load_and_verify_checkpoint(absent_contrib_dir, absent_m, expected_coordinator_pubkey=fork_pk)

    # 5c-3. Valid mirror_receipt ContributionRecord (no artifact field) passes when target_bundle_merkle_blake3 matches and fails on mismatch!
    mr_ts = 1_797_772_160_000_000
    mr_tid = crockford_encode_timestamp_id(mr_ts)
    mr_path = build_contribution_path(same_slug, same_exp_id, 9, mr_tid)
    mr_sig_b64 = b64url_encode_nopad(ed25519_sign(fork_seed, b"test-mirror-challenge"))
    mr_rec = sign_public_record(
        {
            "schema_version": "common-knowledge.contribution.v1",
            "timestamp_id": mr_tid,
            "author_pubkey": contrib_pk,
            "project_slug": same_slug,
            "project_uri": proj_b_uri,
            "experiment_id": same_exp_id,
            "experiment_uri": f"pubky://{fork_pk}{exp_b_path}",
            "created_at": mr_ts,
            "step_bucket": step_bucket(9),
            "target_step": 9,
            "kind": "mirror_receipt",
            "license_spdx": "Apache-2.0",
            "target_uri": f"pubky://{fork_pk}{fork_m['signature']['canonical_storage_path']}",
            "target_record_blake3": blake3.blake3(canonicalize_jcs(fork_m)).hexdigest(),
            "target_bundle_merkle_blake3": fork_m["bundle_merkle_blake3"],
            "mirror_operator": contrib_pk,
            "served_locators": fork_m["bundle_locators"],
            "total_bytes_hosted": 4096,
            "bep52_challenge_proof": {
                "challenger_pubkey": fork_pk,
                "challenge_nonce": "1" * 64,
                "target_record_blake3": blake3.blake3(canonicalize_jcs(fork_m)).hexdigest(),
                "endpoint_uri": "https://mirror.example.org/ck/checkpoints/",
                "issued_at": mr_ts - 10_000,
                "expires_at": mr_ts + 60_000_000,
                "challenger_signature": {"alg": "Ed25519", "signer": fork_pk, "canonicalization": "JCS-RFC8785", "sig": mr_sig_b64},
                "challenged_file_path": "model.safetensors",
                "block_index": 0,
                "block_byte_length": 16384,
                "block_sha256": "2" * 64,
                "block_blake3": "3" * 64,
                "merkle_audit_path": ["4" * 64],
                "verified_at": mr_ts,
            },
        },
        mr_path, contrib_seed,
    )
    mr_uri = f"pubky://{contrib_pk}{mr_path}"
    mr_b3 = blake3.blake3(canonicalize_jcs(mr_rec)).hexdigest()
    mr_ok_dir = tmp_path / "fork_with_mirror_ok"
    mr_ok_m, _ = runner.save_checkpoint(
        checkpoint_dir=mr_ok_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[mr_rec],
        included_contributions=[{"contribution_uri": mr_uri, "contribution_record_blake3": mr_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": fork_m["bundle_merkle_blake3"]}],
        seed_32b=fork_seed, created_at_micros=1_797_772_384_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    assert load_and_verify_checkpoint(mr_ok_dir, mr_ok_m, expected_coordinator_pubkey=fork_pk)["publisher_authorized"] is True
    mr_bad_dir = tmp_path / "fork_with_mirror_bad"
    mr_bad_m, _ = runner.save_checkpoint(
        checkpoint_dir=mr_bad_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
        parent_checkpoint_record=fork_m, prior_records=[mr_rec],
        included_contributions=[{"contribution_uri": mr_uri, "contribution_record_blake3": mr_b3, "contributor_pubkey": contrib_pk, "artifact_blake3": "f" * 64}],
        seed_32b=fork_seed, created_at_micros=1_797_772_385_000_000, checkpoint_seq=2, code_commit_sha=COMMIT_40,
        mirror_base_url=TEST_CKPT_MIRROR,
    )
    with pytest.raises(CheckpointError, match="target_bundle_merkle_blake3 disagrees"):
        load_and_verify_checkpoint(mr_bad_dir, mr_bad_m, expected_coordinator_pubkey=fork_pk)

    # 5c-4. Signed ExperimentRecord omitting dataset_manifest_ref fails v1 schema validation in bundle AND loader; empty/malformed expected_dataset_manifest_blake3 fails closed!
    from ck_diloco.records import serialize_records_bundle_jsonl, validate_records_bundle_acyclic
    bad_exp_nods = sign_public_record(
        {k: v for k, v in exp_b.items() if k not in ("signature", "dataset_manifest_ref")},
        exp_b_path, fork_seed,
    )
    with pytest.raises(CryptoContractError, match="failed v1 schema validation"):
        serialize_records_bundle_jsonl([proj_b, bad_exp_nods])
    with pytest.raises(CryptoContractError, match="failed v1 schema validation"):
        validate_records_bundle_acyclic(canonicalize_jcs(bad_exp_nods) + b"\n")
    with pytest.raises(CheckpointError, match="dataset_manifest_ref"):
        load_and_verify_checkpoint(fork_dir, fork_m, project_record=proj_b, experiment_record=bad_exp_nods, allow_cross_project_fork_anchor=True)
    for bad_ds_pin in ("", "not-hex", "D" * 64):
        with pytest.raises(CheckpointError, match="invalid expected_dataset_manifest_blake3"):
            load_and_verify_checkpoint(fork_dir, fork_m, expected_coordinator_pubkey=fork_pk, allow_cross_project_fork_anchor=True, expected_dataset_manifest_blake3=bad_ds_pin)

    # 5d. Project-only trust anchors accept expected_project_uri for project-authored experiment and reject attacker-authored bundled ExperimentRecord!
    assert load_and_verify_checkpoint(fork_dir, fork_m, expected_project_uri=proj_b_uri, allow_cross_project_fork_anchor=True)["publisher_authorized"] is True
    evil_seed = bytes.fromhex("88" * 32)
    evil_pk = pubkey_z32_from_seed(evil_seed)
    proj_a_b3 = blake3.blake3(canonicalize_jcs(proj_a)).hexdigest()
    evil_exp_id = crockford_encode_timestamp_id(1_797_769_100_000_000)
    evil_exp_path = f"/pub/common-knowledge/v1/experiments/{same_slug}/{evil_exp_id}.json"
    evil_exp = sign_public_record(
        {**{k: v for k, v in exp_a.items() if k != "signature"}, "experiment_id": evil_exp_id, "created_at": 1_797_769_100_000_000, "author_pubkey": evil_pk, "coordinator_pubkey": evil_pk},
        evil_exp_path, evil_seed,
    )
    r_evil = DiLoCoRunner(cfg, st1, probe_stream=st2)
    evil_dir = tmp_path / "evil_proj_anchor"
    with pytest.raises(CryptoContractError, match="does not belong to supplied ProjectRecord"):
        r_evil.save_checkpoint(checkpoint_dir=evil_dir, project_record=proj_a, experiment_record=evil_exp, dataset_manifests=[ds_a], seed_32b=evil_seed, created_at_micros=1_797_772_390_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)

    def _forge_bundle_dir(src_dir: Path, dst_dir: Path, base_m: dict[str, Any], records: list[dict[str, Any]], updates: dict[str, Any], storage_path: str, signer_seed: bytes) -> dict[str, Any]:
        shutil.copytree(src_dir, dst_dir)
        rb_bytes = serialize_records_bundle_jsonl(records)
        (dst_dir / "meta/records_bundle.jsonl").write_bytes(rb_bytes)
        forged = {**copy.deepcopy(base_m), **updates}
        forged.pop("signature", None)
        for fe in forged["files"]:
            if fe["relative_path"] == "meta/records_bundle.jsonl":
                fe.update({k: v for k, v in file_digests(rb_bytes, piece_length=262_144).items() if k in ("byte_length", "sha256", "blake3", "pieces_root")})
        forged["bundle_merkle_blake3"] = compute_bundle_merkle_blake3(forged["files"])
        return sign_public_record(forged, storage_path, signer_seed)

    evil_exp_uri, evil_exp_b3 = f"pubky://{evil_pk}{evil_exp_path}", blake3.blake3(canonicalize_jcs(evil_exp)).hexdigest()
    evil_ckpt_path = gen_m["signature"]["canonical_storage_path"].replace(f"/{same_exp_id}/", f"/{evil_exp_id}/")
    evil_m = _forge_bundle_dir(
        tmp_path / "gen", evil_dir, gen_m, [proj_a, evil_exp, ds_a],
        {"author_pubkey": evil_pk, "experiment_id": evil_exp_id, "experiment_uri": evil_exp_uri, "experiment_record_blake3": evil_exp_b3},
        evil_ckpt_path, evil_seed,
    )
    for bad_anchor_kw in (
        {"expected_project_uri": proj_a_uri},
        {"expected_project_blake3": proj_a_b3},
        {"project_record": proj_a},
    ):
        with pytest.raises(CheckpointError, match="bundled ExperimentRecord not authored by pinned ProjectRecord owner"):
            load_and_verify_checkpoint(evil_dir, evil_m, **bad_anchor_kw)
    evil_fork_dir = tmp_path / "evil_parent_anchor"
    r_evil.run_steps(4)
    with pytest.raises(CryptoContractError, match="does not belong to supplied ProjectRecord"):
        r_evil.save_checkpoint(
            checkpoint_dir=evil_fork_dir, project_record=proj_b, experiment_record=exp_b, dataset_manifests=[ds_a],
            parent_checkpoint_record=evil_m, allow_cross_project_fork_anchor=True,
            parent_project_record=proj_a, parent_experiment_record=evil_exp,
            seed_32b=fork_seed, created_at_micros=1_797_772_400_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40,
            mirror_base_url=TEST_CKPT_MIRROR,
        )
    evil_m_uri, evil_m_b3 = f"pubky://{evil_pk}{evil_ckpt_path}", blake3.blake3(canonicalize_jcs(evil_m)).hexdigest()
    evil_fork_m = _forge_bundle_dir(
        fork_dir, evil_fork_dir, fork_m, [proj_b, exp_b, ds_a, proj_a, evil_exp, evil_m],
        {"parent_checkpoint_uri": evil_m_uri, "parent_checkpoint_blake3": evil_m_b3, "parent_bundle_merkle_blake3": evil_m["bundle_merkle_blake3"]},
        fork_m["signature"]["canonical_storage_path"], fork_seed,
    )
    with pytest.raises(CheckpointError, match="bundled parent ExperimentRecord not authored by parent ProjectRecord owner"):
        load_and_verify_checkpoint(evil_fork_dir, evil_fork_m, expected_coordinator_pubkey=fork_pk, allow_cross_project_fork_anchor=True, expected_parent_project_uri=proj_a_uri)

    # 6 & 7. Standard BEP 52 BitTorrent v2 wire peer (normal, early TCP close before 68B reply, tampered block, control-message flood, CLI opt-in, DNS subprocess isolation)!
    trace_p = tmp_path / "ref_trace.json"
    trace_p.write_text(json.dumps(ref_trace), encoding="utf-8")
    fork_tname = str(next(l for l in fork_m["bundle_locators"] if l["scheme"] == "btih-v2")["torrent_name"])
    http_srv, http_url = _serve_bep19_range_mirror(fork_dir, fork_tname)
    bt_ok, stop_ok, addr_ok, cnt_ok = _serve_standard_bep52_bt_peer(fork_dir, fork_m)
    bt_early, stop_early, addr_early, cnt_early = _serve_standard_bep52_bt_peer(fork_dir, fork_m, early_close_on_tail=True)
    bt_bad, stop_bad, addr_bad, _ = _serve_standard_bep52_bt_peer(fork_dir, fork_m, tamper_rel="model.safetensors")
    bt_flood, stop_flood, addr_flood, _ = _serve_standard_bep52_bt_peer(fork_dir, fork_m, flood_keepalives=4_200)
    try:
        exp_total = sum(int(f["byte_length"]) for f in fork_m["files"])
        ok_res, ok_bytes = _verify_bep52_peer(addr_ok, fork_m, allow_loopback=True, timeout_sec=10.0)
        assert ok_res is True and ok_bytes == exp_total and cnt_ok[0] == 1
        early_res, early_bytes = _verify_bep52_peer(addr_early, fork_m, allow_loopback=True, timeout_sec=10.0)
        assert early_res is True and early_bytes == exp_total and cnt_early[0] == 1
        bad_res, bad_bytes = _verify_bep52_peer(addr_bad, fork_m, allow_loopback=True, timeout_sec=10.0)
        assert bad_res is False and bad_bytes == 0
        flood_res, flood_bytes = _verify_bep52_peer(addr_flood, fork_m, allow_loopback=True, timeout_sec=10.0)
        assert flood_res is False and flood_bytes == 0
        assert _verify_bep52_peer(addr_ok, fork_m, allow_loopback=True, timeout_sec=0.0) == (False, 0)
        assert _verify_https_mirror(http_url, fork_m, allow_loopback_http=True, timeout_sec=0.0) == (False, 0)

        assert ck_main(["diloco", "run", "--profile", "smoke", "--steps", "2", "--shard", str(s1), "--probe-shard", str(s2), "--checkpoint-in", str(fork_dir), "--manifest", str(fork_m_path), "--expected-coordinator-pubkey", fork_pk]) == 2
        assert ck_main(["diloco", "run", "--profile", "smoke", "--steps", "2", "--shard", str(s1), "--probe-shard", str(s2), "--checkpoint-in", str(fork_dir), "--manifest", str(fork_m_path), "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", ds_a_b3, "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3]) == 0
        assert ck_main(["diloco", "run", "--profile", "smoke", "--steps", "2", "--shard", str(s1), "--probe-shard", str(s2), "--checkpoint-in", str(fork_dir), "--manifest", str(fork_m_path), "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", "0" * 64, "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3]) == 2
        assert ck_main(["diloco", "run", "--profile", "smoke", "--steps", "2", "--shard", str(s1), "--probe-shard", str(s2), "--checkpoint-in", str(fork_dir), "--manifest", str(fork_m_path), "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", "", "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3]) == 2
        assert ck_main(["parity", "verify", "--checkpoint-dir", str(fork_dir), "--manifest", str(fork_m_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", fork_pk, "--bt-peer", addr_early, "--https-mirror-url", http_url, "--allow-loopback-http-mirror"]) == 1
        assert ck_main(["parity", "verify", "--checkpoint-dir", str(fork_dir), "--manifest", str(fork_m_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", ds_a_b3, "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3, "--expected-parent-coordinator-pubkey", coord_pk, "--bt-peer", addr_early, "--https-mirror-url", http_url, "--allow-loopback-http-mirror"]) == 0
        assert ck_main(["parity", "verify", "--checkpoint-dir", str(fork_dir), "--manifest", str(fork_m_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", "0" * 64, "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3, "--expected-parent-coordinator-pubkey", coord_pk, "--bt-peer", addr_early, "--https-mirror-url", http_url, "--allow-loopback-http-mirror"]) == 1
        assert ck_main(["parity", "verify", "--checkpoint-dir", str(fork_dir), "--manifest", str(fork_m_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", fork_pk, "--expected-dataset-manifest-blake3", "", "--allow-cross-project-fork-anchor", "--expected-parent-project-uri", proj_a_uri, "--expected-parent-checkpoint-blake3", parent_b3, "--expected-parent-coordinator-pubkey", coord_pk, "--bt-peer", addr_early, "--https-mirror-url", http_url, "--allow-loopback-http-mirror"]) == 1
        assert ck_main(["parity", "verify", "--checkpoint-dir", str(fork_dir), "--manifest", str(fork_m_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", fork_pk, "--allow-cross-project-fork-anchor", "--expected-parent-checkpoint-blake3", "0" * 64, "--bt-peer", addr_early, "--https-mirror-url", http_url, "--allow-loopback-http-mirror"]) == 1
    finally:
        http_srv.shutdown(); http_srv.server_close()
        for ev, s in ((stop_ok, bt_ok), (stop_early, bt_early), (stop_bad, bt_bad), (stop_flood, bt_flood)):
            ev.set(); s.close()

    # 8. Subprocess-isolated DNS deadlines: 0 thread growth, <1.0s child process exit, semaphore saturation, and real subprocess SSRF/multicast checks!
    import subprocess as _sp
    monkeypatch.setattr(parity_mod, "_DNS_HELPER_CODE", "import time; time.sleep(5)")
    base_threads = threading.active_count()
    for _ in range(3):
        t0 = _time.monotonic()
        with pytest.raises(TimeoutError):
            _resolve_and_pin_host("slow-peer.example.invalid", 51413, scheme="bt", allow_loopback=False, deadline=_time.monotonic() + 0.15)
        assert _time.monotonic() - t0 < 1.0
    assert threading.active_count() <= base_threads
    assert parity_mod._DNS_INFLIGHT_SEM._value == parity_mod._MAX_DNS_INFLIGHT

    child_code = (
        "import time; from ck_diloco import parity as p; "
        "p._DNS_HELPER_CODE = 'import time; time.sleep(5)'; "
        "t0 = time.monotonic()\n"
        "try:\n"
        "    p._resolve_and_pin_host('slow.invalid', 443, scheme='https', allow_loopback=False, deadline=time.monotonic() + 0.15)\n"
        "    raise SystemExit(2)\n"
        "except TimeoutError:\n"
        "    assert time.monotonic() - t0 < 1.0\n"
    )
    t_proc = _time.monotonic()
    r_child = _sp.run([sys.executable, "-B", "-c", child_code], env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parent.parent / "python")}, capture_output=True, text=True, check=False)
    assert r_child.returncode == 0, (r_child.returncode, r_child.stderr)
    assert _time.monotonic() - t_proc < 1.0

    sat_sem = threading.BoundedSemaphore(1)
    assert sat_sem.acquire(blocking=False)
    monkeypatch.setattr(parity_mod, "_DNS_INFLIGHT_SEM", sat_sem)
    t_sat = _time.monotonic()
    with pytest.raises(TimeoutError, match="concurrency limit"):
        _resolve_and_pin_host("sat.example.invalid", 443, scheme="https", allow_loopback=False, deadline=_time.monotonic() + 0.15)
    assert _time.monotonic() - t_sat < 1.0
    sat_sem.release()
    monkeypatch.undo()

    monkeypatch.setattr(parity_mod, "_DNS_HELPER_CODE", "import json; print(json.dumps(['93.184.216.34']))")
    assert _resolve_and_pin_host("pub.example.invalid", 443, scheme="https", allow_loopback=False, deadline=_time.monotonic() + 3.0) == "93.184.216.34"
    monkeypatch.setattr(parity_mod, "_DNS_HELPER_CODE", "import json; print(json.dumps(['169.254.169.254']))")
    with pytest.raises(ValueError, match="SSRF"):
        _resolve_and_pin_host("meta.example.invalid", 443, scheme="https", allow_loopback=False, deadline=_time.monotonic() + 3.0)
    monkeypatch.setattr(parity_mod, "_DNS_HELPER_CODE", "import json; print(json.dumps(['224.0.0.1']))")
    with pytest.raises(ValueError, match="SSRF"):
        _resolve_and_pin_host("mcast.example.invalid", 443, scheme="https", allow_loopback=False, deadline=_time.monotonic() + 3.0)
    with pytest.raises(ValueError, match="SSRF"):
        _resolve_and_pin_host("224.0.0.1", 443, scheme="https", allow_loopback=False, deadline=_time.monotonic() + 3.0)


def test_size_aware_transfer_deadline_and_placeholder_locator_rejection(tmp_path: Path) -> None:
    """Verify size-aware residential transfer deadlines on the 8.35 GB Exp 1 manifest, CLI overrides, and RFC 2606 rejection."""
    repo_root = Path(__file__).resolve().parent.parent
    exp1_manifest = loads_strict_ijson((repo_root / "proofs" / "exp1-150m-wan" / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    total_bytes = sum(int(f["byte_length"]) for f in exp1_manifest["files"])
    assert total_bytes == 8_348_884_166

    # Default 10 Mbps residential floor (1,250,000 B/s) plus 15s startup grace = ~6,694.11 s (never 15s).
    default_deadline = compute_transfer_deadline_sec(exp1_manifest)
    expected_default = DEFAULT_TRANSFER_STARTUP_GRACE_SEC + (total_bytes / ((DEFAULT_MIN_TRANSFER_MBPS * 1_000_000.0) / 8.0))
    assert default_deadline == pytest.approx(expected_default, rel=1e-9)
    assert default_deadline > 6_000.0

    # Custom bandwidth floor scales linearly; explicit transfer_timeout_sec overrides cleanly; tiny manifests use floor.
    fast_deadline = compute_transfer_deadline_sec(exp1_manifest, min_transfer_mbps=50.0)
    assert fast_deadline == pytest.approx(15.0 + (total_bytes / 6_250_000.0), rel=1e-9)
    assert compute_transfer_deadline_sec(exp1_manifest, transfer_timeout_sec=120.0) == 120.0
    assert compute_transfer_deadline_sec({"files": [{"byte_length": 1024}]}) == DEFAULT_MIN_TRANSFER_DEADLINE_SEC

    # Invalid timeout or bandwidth floor fails closed.
    for bad in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ParityError, match="transfer_timeout_sec"):
            compute_transfer_deadline_sec(exp1_manifest, transfer_timeout_sec=bad)  # type: ignore[arg-type]
        with pytest.raises(ParityError, match="min_transfer_mbps"):
            compute_transfer_deadline_sec(exp1_manifest, min_transfer_mbps=bad)  # type: ignore[arg-type]

    # RFC 2606 placeholder rejection across records, checkpoint creation, and dataset creation.
    for bad_host in ("example.org", "mirror.example.org", "example.com", "cdn.example.net", "node.example", "bad.invalid", "local.test"):
        assert is_rfc2606_placeholder_host(bad_host) is True
        with pytest.raises(ValueError, match="RFC 2606 placeholder"):
            validate_non_placeholder_https_url(f"https://{bad_host}/ck/")
    assert is_rfc2606_placeholder_host("mirror-a.common-knowledge.pubky.org") is False
    assert validate_non_placeholder_https_url(TEST_CKPT_MIRROR) == TEST_CKPT_MIRROR

    coord_pk = pubkey_z32_from_seed(COORD_SEED)
    with pytest.raises(ValueError, match="RFC 2606 placeholder"):
        build_canonical_locators(
            torrent_name="ck-demo", infohash_v2="a" * 64,
            https_url="https://mirror.example.org/ck/ck-demo/", piece_length=16_384,
            is_multi_file=True, mirror_operator=coord_pk, web_seed_base="https://mirror.example.org/ck/",
        )
    locs_allowed = build_canonical_locators(
        torrent_name="ck-demo", infohash_v2="a" * 64,
        https_url="https://mirror.example.org/ck/ck-demo/", piece_length=16_384,
        is_multi_file=True, mirror_operator=coord_pk, web_seed_base="https://mirror.example.org/ck/",
        allow_placeholder_locators=True,
    )
    assert len(locs_allowed) == 2

    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    ds_b3 = exp["dataset_manifest_ref"]["record_blake3"]
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    s1 = _make_tok16_shard(tmp_path / "dl_p1.tok16", salt=1)
    s2 = _make_tok16_shard(tmp_path / "dl_p2.tok16", salt=2)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2)

    with pytest.raises(CheckpointError, match="mirror_base_url is required"):
        runner.save_checkpoint(checkpoint_dir=tmp_path / "no_mirror", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40)
    with pytest.raises(CheckpointError, match="RFC 2606 placeholder"):
        runner.save_checkpoint(checkpoint_dir=tmp_path / "bad_mirror", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror.example.org/ck/checkpoints/")

    from ck_diloco.spdx_gate import SpdxGateError, build_permissive_dataset
    with pytest.raises(SpdxGateError, match="mirror_base_url is required"):
        build_permissive_dataset([], output_dir=tmp_path / "ds_nomirror", project_slug="demo", seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000)
    with pytest.raises(SpdxGateError, match="RFC 2606 placeholder"):
        build_permissive_dataset([], output_dir=tmp_path / "ds_badmirror", project_slug="demo", seed_32b=COORD_SEED, created_at_micros=1_797_773_000_000_000, mirror_base_url="https://mirror.example.com/ck/datasets/")

    # CLI flags --transfer-timeout-sec, --min-transfer-mbps, --bundle-dir, and --https-url work end-to-end.
    gen_manifest, _ = runner.save_checkpoint(checkpoint_dir=tmp_path / "cli_dl_gen", project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_773_050_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    runner.run_steps(4)
    ckpt_dir = tmp_path / "cli_dl_ckpt"
    manifest, manifest_path = runner.save_checkpoint(checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp, dataset_manifests=[ds], parent_checkpoint_record=gen_manifest, seed_32b=COORD_SEED, created_at_micros=1_797_773_100_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40, mirror_base_url=TEST_CKPT_MIRROR)
    ref_trace = runner.run_steps(5)
    trace_p = tmp_path / "cli_dl_trace.json"
    trace_p.write_text(json.dumps(ref_trace), encoding="utf-8")
    tname = str(next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")["torrent_name"])
    http_srv, http_url = _serve_bep19_range_mirror(ckpt_dir, tname)
    bt_srv, bt_stop, bt_addr, _ = _serve_standard_bep52_bt_peer(ckpt_dir, manifest)
    try:
        assert ck_cli_main(["parity", "verify", "--bundle-dir", str(ckpt_dir), "--manifest", str(manifest_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", coord_pk, "--bt-peer", bt_addr, "--https-url", http_url, "--allow-loopback-http-mirror", "--min-transfer-mbps", "25.0"]) == 0
        assert ck_cli_main(["parity", "verify", "--bundle-dir", str(ckpt_dir), "--manifest", str(manifest_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", coord_pk, "--bt-peer", bt_addr, "--https-url", http_url, "--allow-loopback-http-mirror", "--transfer-timeout-sec", "60"]) == 0
        assert ck_cli_main(["parity", "verify", "--bundle-dir", str(ckpt_dir), "--manifest", str(manifest_path), "--reference-trace", str(trace_p), "--shard", str(s1), "--probe-shard", str(s2), "--steps", "5", "--test-profile", "smoke", "--expected-coordinator-pubkey", coord_pk, "--bt-peer", bt_addr, "--https-url", http_url, "--allow-loopback-http-mirror", "--transfer-timeout-sec", "-1"]) == 2
    finally:
        http_srv.shutdown(); http_srv.server_close()
        bt_stop.set(); bt_srv.close()
