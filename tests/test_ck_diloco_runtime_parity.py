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
from ck_diloco.parity import ParityError, _verify_https_mirror, _verify_spdx_and_sbom, verify_checkpoint_parity
from ck_diloco.records import file_digests, pubkey_z32_from_seed, sign_public_record
from ck_diloco.runner import (
    EF_WARMUP_STEPS, GLOBAL_BATCH_TOKENS, ChurnSchedule, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner,
    NumericalFaultHygieneGate, allocate_microbatches, arch_forward_and_grad, feistel_permute_bijective,
    init_arch_weights, init_micro_model_weights, is_sparseloco_active, micro_forward_and_grad,
)
from ck_diloco.transport import (
    HivemindTransportAdapter, SafetensorsHTTPTransport, TransportError, TransportMetrics,
    _NO_REDIRECT_OPENER, _delta_preimage, _model_get_preimage, _read_exact_with_deadline, evaluate_bakeoff_kill_gates,
)

COORD_SEED = bytes.fromhex("11" * 32)
W0_SEED, W1_SEED, W2_SEED, W3_SEED = (bytes.fromhex(h * 32) for h in ("20", "21", "22", "23"))
VERIFIER_SEED, COMMIT_40 = bytes.fromhex("44" * 32), "1f2e3d4c5b6a79808192a3b4c5d6e7f8091a2b3c"


def _make_tok16_shard(path: Path, *, vocab_size: int = 32, n_tokens: int = 16384, salt: int = 1) -> Path:
    path.write_bytes(struct.pack(f"<{n_tokens}H", *(((i * 13 + (i // 16) * 5 + salt) % vocab_size) for i in range(n_tokens))))
    return path


def _make_project_and_experiment(seed_32b: bytes) -> tuple[dict, dict]:
    pk, proj_path, exp_id = pubkey_z32_from_seed(seed_32b), "/pub/common-knowledge/v1/projects/olmicro-150m-diloco.json", "003663WYSAB00"
    ce = {"checkpoint_cadence_sec": 3600, "max_manifest_staleness_sec": 3600, "grace_window_sec": 1800, "min_independent_mirrors_k": 2, "min_wot_attestations_m": 1, "hardware_parity_profile": "same_arch_deterministic", "max_step1_rel_loss_delta": 1e-5, "max_step1_abs_loss_delta": 5e-5, "max_20step_mean_rel_loss_delta": 1e-4, "max_20step_mean_abs_loss_delta": 5e-4, "max_20step_max_rel_loss_delta": 5e-4, "max_20step_max_abs_loss_delta": 2e-3}
    proj = sign_public_record({"schema_version": "common-knowledge.project.v1", "project_slug": "olmicro-150m-diloco", "name": "Olmicro 150M Test", "description": "Test project record for 4-slot checkpoint lineage.", "created_at": 1_797_768_000_000_000, "updated_at": 1_797_768_000_000_000, "author_pubkey": pk, "code_repository": {"url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0"}, "license_policy": {"first_party_code_and_weights_spdx": "Apache-2.0", "third_party_code_spdx": ["Apache-2.0", "MIT"], "dataset_and_base_weights_spdx": ["Apache-2.0", "CC0-1.0"], "allow_non_commercial": False, "allow_pickle": False, "ring3_accel_plugin_isolated": True}, "credible_exit_defaults": ce}, proj_path, seed_32b)
    proj_uri, proj_b3 = f"pubky://{pk}{proj_path}", blake3.blake3(canonicalize_jcs(proj)).hexdigest()
    exp = sign_public_record({"schema_version": "common-knowledge.experiment.v1", "experiment_id": exp_id, "project_slug": "olmicro-150m-diloco", "project_uri": proj_uri, "project_record_blake3": proj_b3, "name": "exp-wave-1d", "created_at": 1_797_768_600_000_000, "author_pubkey": pk, "coordinator_pubkey": pk, "training_mode": "sparseloco", "model_architecture": {"family": "olmicro-qk-norm", "parameter_count": 149_059_584, "vocab_size": 32_768, "context_length": 2048, "max_position_embeddings": 2048, "dtype": "bf16", "base_model_license_spdx": "Apache-2.0"}, "code_pin": {"repository_url": "https://github.com/BitcoinErrorLog/common-knowledge", "commit_sha": COMMIT_40, "first_party_license_spdx": "Apache-2.0", "lockfile_blake3": "a" * 64, "sbom_format": "cyclonedx-1.6-json", "sbom_blake3": "b" * 64, "source_bundle_locators": [{"scheme": "btih-v2", "infohash_v2": "c" * 64, "torrent_name": "ck-src", "piece_length": 262144, "is_multi_file": True}, {"scheme": "https", "url": "https://mirror.example.org/ck/src/", "supports_range": True, "bep19_webseed": True}]}, "hyperparameters": {"inner_optimizer": "adamw", "inner_steps_h": 125, "outer_optimizer": "nesterov", "outer_lr": 0.7, "outer_momentum": 0.9, "inner_lr": 0.0006, "logical_worker_slots": 4, "global_batch_tokens": 524_288, "total_steps": 6000, "compression": {"scheme": "sparseloco_topk", "topk_ratio": 0.03125, "error_feedback": True}}, "dataset_manifest_ref": {"manifest_uri": f"pubky://{pk}/pub/common-knowledge/v1/datasets/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8.json", "dataset_urn": f"urn:common-knowledge:dataset:{pk}/olmicro-150m-diloco/B0TPH2V3XMW4TXR3NW030MQHT8", "record_blake3": "d" * 64, "sha256": "e" * 64, "blake3": "d" * 64, "byte_length": 1024, "locators": [{"scheme": "btih-v2", "infohash_v2": "f" * 64, "torrent_name": "ds.json", "piece_length": 16384, "is_multi_file": False, "single_file_pieces_root": "e" * 64}, {"scheme": "https", "url": "https://mirror.example.org/ck/ds.json", "supports_range": True, "bep19_webseed": True}]}, "credible_exit": {**ce, "checkpoint_cadence_steps": 125, "required_state_roles": ["model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals", "data_stream_cursor", "rng_state", "source_file", "sbom_cyclonedx", "license_text", "attribution_notice", "records_bundle"]}, "license_spdx": "Apache-2.0"}, f"/pub/common-knowledge/v1/experiments/olmicro-150m-diloco/{exp_id}.json", seed_32b)
    return proj, exp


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
        assert sorted(tx._deltas.keys()) == [2, 3] and all(k[0] >= 2 for k in tx._win.seen_delta_keys) and 1 not in tx._win.finalized_rounds
        tx.broadcast_global_model(1, model_st, coordinator_seed_32b=COORD_SEED)
        with pytest.raises(TransportError, match="409"): tx.broadcast_global_model(1, model_st, coordinator_seed_32b=COORD_SEED)
        with pytest.raises(TransportError, match="409"): tx.broadcast_global_model(1_000_000, model_st, coordinator_seed_32b=COORD_SEED)
        assert tx.fetch_global_model(1, requester_seed_32b=W0_SEED) == model_st
        req_ts, nonce = int(time.time()), "a1b2c3d4e5f60718"
        get_hdrs = {"X-CK-Signer": slot_signers[0], "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _model_get_preimage(1, req_ts, nonce))), "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce, "X-CK-Auth": tx._auth_mac("GET", "/model/1", str(req_ts), nonce)}
        with _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{tx.base_url}/model/1", method="GET", headers=get_hdrs)) as r1: assert r1.status == 200
        with pytest.raises(urllib.error.HTTPError) as e_rep: _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{tx.base_url}/model/1", method="GET", headers=get_hdrs))
        assert e_rep.value.code == 409 and e_rep.value.headers.get("Connection") == "close"
        sha_s, b3_s = hashlib.sha256(sparse_wire).hexdigest(), blake3.blake3(sparse_wire).hexdigest()
        req_tok = urllib.request.Request(f"{tx.base_url}/delta/4/0", data=sparse_wire, method="PUT", headers={"Content-Length": str(len(sparse_wire)), "X-CK-SHA256": sha_s, "X-CK-BLAKE3": b3_s, "X-CK-Auth": tx._auth_mac("PUT", "/delta/4/0", sha_s, b3_s), "X-CK-Step": "501", "X-CK-Tokens": "999999", "X-CK-Mode": "sparse", "X-CK-Signer": slot_signers[0], "X-CK-Signature": b64url_encode_nopad(ed25519_sign(W0_SEED, _delta_preimage(4, 0, 501, 100, "sparse", sha_s, b3_s)))})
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
        mp.setitem(sys.modules, "torch", fake_torch); mp.setattr(ck_runner_mod, "_host_ram_bytes", lambda: 16 * (1024 ** 3))
        mp.setattr(ck_runner_mod, "_build_torch_canonical_model", lambda arch, seed=0: mini_mod_cls(mini_arch, seed))
        with SafetensorsHTTPTransport(codec=m_codec, slot_signers={k: pubkey_z32_from_seed(v) for k, v in w_seeds.items()}, coordinator_pubkey=pubkey_z32_from_seed(COORD_SEED)) as tx_t:
            t_proj, t_exp = _make_project_and_experiment(COORD_SEED)
            t_runner = DiLoCoRunner(m_cfg_nes, mst1, probe_stream=mst2, transport=tx_t, worker_seeds=w_seeds, coordinator_seed=COORD_SEED, use_torch_backend=True)
            t_gen_m, _ = t_runner.save_checkpoint(checkpoint_dir=tmp_path / "t_ckpt_0", project_record=t_proj, experiment_record=t_exp, seed_32b=COORD_SEED, created_at_micros=1_797_769_100_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40)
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
            t_ck_m, _ = t_runner.save_checkpoint(checkpoint_dir=t_ck_dir, project_record=t_proj, experiment_record=t_exp, parent_checkpoint_record=t_gen_m, seed_32b=COORD_SEED, created_at_micros=1_797_769_400_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40)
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

    runner = DiLoCoRunner(cfg, st1, probe_stream=st2); runner.run_steps(10)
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
    assert {c["name"] for c in loads_strict_ijson(_default_cyclonedx_sbom())["components"]} == {"blake3", "jsonschema"}

    s1, s2 = _make_tok16_shard(tmp_path / "pool1.tok16", salt=1), _make_tok16_shard(tmp_path / "pool2.tok16", salt=9)
    ds_b3, (proj, exp), coord_pk = "d" * 64, _make_project_and_experiment(COORD_SEED), pubkey_z32_from_seed(COORD_SEED)
    proj_b3, cfg = blake3.blake3(canonicalize_jcs(proj)).hexdigest(), DiLoCoConfig.smoke(inner_steps_h=5, ef_warmup_steps=5)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ds_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)

    churn_s = ChurnSchedule(inner_steps_h=5, killed_slot=3, kill_step=14, rejoin_step=19, total_slots=4, total_microbatches=8, tokens_per_microbatch=48)
    runner = DiLoCoRunner(cfg, st1, probe_stream=st2, churn_schedule=churn_s)
    gen_manifest, _ = runner.save_checkpoint(checkpoint_dir=tmp_path / "ckpt_0", project_record=proj, experiment_record=exp, seed_32b=COORD_SEED, created_at_micros=1_797_769_200_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40)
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
        manifest, manifest_path = runner.save_checkpoint(checkpoint_dir=ckpt_dir, manifest_out_path=m_dir / "ckpt_12.manifest.json", project_record=proj, experiment_record=exp, parent_checkpoint_record=gen_manifest, seed_32b=COORD_SEED, created_at_micros=1_797_772_200_000_000, checkpoint_seq=1, code_commit_sha=COMMIT_40)
    assert any(p.name == "ck_diloco" for p in fsynced_before_commit) and any(p.name == "meta" for p in fsynced_before_commit) and m_dir in fsynced_before_commit and ckpt_dir.parent in fsynced_before_commit

    ref_trace = runner.run_steps(20)
    file_paths = {f["relative_path"] for f in manifest["files"]}
    assert "outer_state.safetensors" in file_paths and all(f"sparseloco_ef_slot_{s}.safetensors" in file_paths for s in range(4))
    assert all(f"src/ck_diloco/{m}" in file_paths for m in ("__init__.py", "checkpoint.py", "cli.py", "codec.py", "parity.py", "records.py", "runner.py", "spdx_gate.py", "transport.py"))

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
    peer_ok, stop_ok, addr_ok = _serve_bep52_peer(ckpt_dir, ih_v2)
    peer_bad, stop_bad, addr_bad = _serve_bep52_peer(ckpt_dir, ih_v2, tamper_rel="model.safetensors")
    try:
        for bad_u in (url_200, url_weak, url_flip, url_tamp):
            assert _verify_https_mirror(bad_u, manifest, allow_loopback_http=True, timeout_sec=5.0) == (False, 0)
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
        with pytest.raises(CheckpointError, match="symlink"): r_runner.save_checkpoint(checkpoint_dir=evil_sym / "ckpt_evil", project_record=proj, experiment_record=exp, seed_32b=COORD_SEED, created_at_micros=1_797_769_301_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40)
        with pytest.raises(CheckpointError, match="symlink"): r_runner.save_checkpoint(checkpoint_dir=tmp_path / "ckpt_sym_m", manifest_out_path=sym_m, project_record=proj, experiment_record=exp, seed_32b=COORD_SEED, created_at_micros=1_797_769_302_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40)
        assert not (evil_real / "ckpt_evil").exists() and victim_m.read_text(encoding="utf-8") == "KEEP_INTACT"
        with pytest.raises(CheckpointError, match="slot_weights_slots"):
            save_four_slot_checkpoint(checkpoint_dir=tmp_path / "mid_nosw", project_record=proj, experiment_record=exp, parent_checkpoint_record=gen_manifest, seed_32b=COORD_SEED, created_at_micros=1_797_772_201_000_000, checkpoint_seq=1, global_step=12, outer_round=2, tokens_consumed=100, dataset_manifest_blake3=ds_b3, code_commit_sha=COMMIT_40, metrics=manifest["metrics"], data_stream_cursor=loaded["data_stream_cursor"], rng_state=loaded["rng_state"], model_weights=loaded["model_weights"], outer_opt_state=loaded["outer_opt_state"], inner_optim_slots=loaded["inner_optim_slots"], ef_residuals_slots=loaded["ef_residuals_slots"], trainer_state=loaded["trainer_state"], config=loaded["config"], slot_weights_slots=None)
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
