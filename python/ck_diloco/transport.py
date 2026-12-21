# SPDX-License-Identifier: Apache-2.0
"""Authenticated zero-pickle SafetensorsHTTPTransport and live hivemind 1.1.12 DHT adapter (OL3)."""

from __future__ import annotations

import hashlib, hmac, http.server, secrets, struct, sys, threading, time, urllib.error, urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import blake3

from ck_core.crypto import CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig, ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, z32_decode, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import PUBKY_ID_RE
from ck_core.validators import ArtifactValidationError, validate_safetensors_bytes
from ck_diloco.codec import CodecValidationError, SparseLoCoCodec

DELTA_SIG_DOMAIN, MODEL_SIG_DOMAIN, _CKHM_MAGIC, DEFAULT_MAX_CONTENT_LENGTH = b"ck-transport-delta-v1\x00", b"ck-transport-model-v1\x00", b"CKHM1", 320_000_000


class TransportError(RuntimeError):
    """Raised when outer-delta transport fails auth, slot binding, replay, redirect, or wire checks."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise TransportError(f"HTTP redirect ({code} -> {newurl!r}) forbidden by SSRF policy")


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


@dataclass(frozen=True)
class TransportReceipt:
    round_idx: int; slot_index: int; step: int; tokens_processed: int; byte_length: int; sha256: str; blake3: str; wall_time_sec: float


@dataclass(frozen=True)
class VerifiedDeltaEnvelope:
    round_idx: int; slot_index: int; step: int; payload: bytes; sha256: str; blake3: str; tokens_processed: int; wire_mode: str; signer_pubkey: str


@dataclass
class TransportMetrics:
    transport_name: str; bytes_sent: int = 0; bytes_received: int = 0; compute_sec: float = 0.0; comm_sec: float = 0.0; rounds_completed: int = 0
    recovery_latencies_sec: list[float] = field(default_factory=list)
    @property
    def step_utilization(self) -> float: t = self.compute_sec + self.comm_sec; return 0.0 if t <= 0.0 else (self.compute_sec / t)
    def bytes_per_step(self, total_inner_steps: int) -> float: return (self.bytes_sent + self.bytes_received) / max(1, total_inner_steps)
    def max_recovery_latency_sec(self) -> float: return max(self.recovery_latencies_sec, default=0.0)


@dataclass(frozen=True)
class BakeoffVerdict:
    transport_name: str; passed: bool; triggered_kill_gates: tuple[str, ...]; step_utilization: float; bytes_per_step: float; max_recovery_latency_sec: float


def _delta_preimage(r: int, s: int, step: int, tok: int, mode: str, sha: str, b3: str) -> bytes: return DELTA_SIG_DOMAIN + f"{r}:{s}:{step}:{tok}:{mode}:{sha}:{b3}".encode("ascii")
def _model_put_preimage(r: int, sha: str, b3: str) -> bytes: return MODEL_SIG_DOMAIN + f"PUT:{r}:{sha}:{b3}".encode("ascii")
def _model_get_preimage(r: int, ts: int, nonce: str) -> bytes: return MODEL_SIG_DOMAIN + f"GET:{r}:{ts}:{nonce}".encode("ascii")


def _read_exact_with_deadline(stream: Any, sock: Any | None, n_bytes: int, timeout_sec: float) -> bytes:
    deadline, chunks, rem, read_fn = time.monotonic() + max(0.05, timeout_sec), [], n_bytes, (getattr(stream, "read1", None) or stream.read)
    while rem > 0:
        if (left := deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP body read exceeded wall-clock deadline")
        if sock is not None:
            try: sock.settimeout(min(left, timeout_sec))
            except OSError: pass
        if not (chunk := read_fn(min(rem, 65_536))): break
        chunks.append(chunk); rem -= len(chunk)
    return b"".join(chunks)


def _pack_ckhm_envelope(hdr: Mapping[str, Any], payload: bytes) -> bytes:
    hb = canonicalize_jcs(dict(hdr)); return _CKHM_MAGIC + struct.pack("<I", len(hb)) + hb + payload


def _unpack_ckhm_envelope(raw: Any, *, max_bytes: int = DEFAULT_MAX_CONTENT_LENGTH + 65_536) -> tuple[dict[str, Any], bytes]:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 11 or len(raw) > max_bytes or bytes(raw[:5]) != _CKHM_MAGIC:
        raise TransportError("invalid or non-CKHM1 DHT envelope rejected")
    hlen = struct.unpack_from("<I", raw, 5)[0]
    if hlen < 2 or hlen > 65_536 or 9 + hlen > len(raw): raise TransportError("malformed CKHM1 envelope header length")
    try: hdr = loads_strict_ijson(bytes(raw[9 : 9 + hlen]))
    except Exception as exc: raise TransportError(f"invalid CKHM1 header JSON: {exc}") from exc
    if not isinstance(hdr, dict): raise TransportError("CKHM1 header must be a JSON object")
    return hdr, bytes(raw[9 + hlen :])


def _validate_wire_payload(codec: SparseLoCoCodec, payload: bytes, mode: str, expected_k: int | None) -> None:
    try:
        validate_safetensors_bytes(payload)
        if mode == "sparse": codec.validate_and_inspect_wire(payload, expected_k=expected_k)
        elif mode in {"dense", "dense_bf16"}: codec.validate_dense_bf16_wire(payload)
        else: raise TransportError(f"unsupported wire_mode {mode!r}; expected 'sparse', 'dense', or 'dense_bf16'")
    except (ArtifactValidationError, CodecValidationError) as exc: raise TransportError(f"wire payload failed canonical codec check: {exc}") from exc


def _validate_slot_signers(slot_signers: Mapping[int, str], coordinator_pubkey: str) -> dict[int, str]:
    if not slot_signers or not isinstance(coordinator_pubkey, str) or not PUBKY_ID_RE.match(coordinator_pubkey):
        raise TransportError("valid non-empty slot_signers and coordinator_pubkey required")
    out: dict[int, str] = {}
    for slot, pk in slot_signers.items():
        if not isinstance(slot, int) or isinstance(slot, bool) or slot < 0 or not isinstance(pk, str) or not PUBKY_ID_RE.match(pk):
            raise TransportError(f"invalid slot_signers entry: {slot!r} -> {pk!r}")
        out[slot] = pk
    return out


class _RoundWindowState:
    def __init__(self, max_buffered_rounds: int, max_slots_per_round: int) -> None:
        if max_buffered_rounds < 1 or max_slots_per_round < 1: raise TransportError("max_buffered_rounds and max_slots_per_round must be >= 1")
        self.max_buffered_rounds, self.max_slots_per_round, self.high_water_round, self.high_water_model_round = max_buffered_rounds, max_slots_per_round, 0, 0
        self.finalized_rounds: set[int] = set(); self.seen_delta_keys: set[tuple[int, int]] = set(); self.seen_model_rounds: set[int] = set()

    def check_delta(self, r_idx: int, slot: int) -> str | None:
        if r_idx < 1 or slot < 0 or slot >= self.max_slots_per_round: return "invalid round_idx or slot_index"
        min_r, max_r = max(1, self.high_water_round - self.max_buffered_rounds + 1), (self.high_water_round or 1) + self.max_buffered_rounds
        if r_idx > max_r: return f"far-future round {r_idx} exceeds bounded window (high_water={self.high_water_round})"
        if r_idx in self.finalized_rounds or r_idx < min_r: return f"stale or finalized round {r_idx} rejected (high_water={self.high_water_round})"
        return f"duplicate delta for round {r_idx} slot {slot} rejected" if (r_idx, slot) in self.seen_delta_keys else None

    def record_delta(self, r_idx: int, slot: int) -> None:
        self.seen_delta_keys.add((r_idx, slot))
        if r_idx > self.high_water_round:
            self.high_water_round, min_r = r_idx, max(1, r_idx - self.max_buffered_rounds + 1)
            self.finalized_rounds.difference_update({r for r in self.finalized_rounds if r < min_r})
            self.seen_delta_keys.difference_update({k for k in self.seen_delta_keys if k[0] < min_r})

    def check_model(self, r_idx: int) -> str | None:
        if r_idx < 1: return "round_idx must be >= 1"
        min_r, max_r = max(1, self.high_water_model_round - self.max_buffered_rounds + 1), (self.high_water_model_round or 1) + self.max_buffered_rounds
        if r_idx > max_r: return f"far-future model round {r_idx} exceeds bounded window"
        return f"duplicate or stale model round {r_idx} rejected" if (r_idx in self.seen_model_rounds or r_idx < min_r) else None

    def record_model(self, r_idx: int) -> None:
        self.seen_model_rounds.add(r_idx)
        if r_idx > self.high_water_model_round:
            self.high_water_model_round, min_r = r_idx, max(1, r_idx - self.max_buffered_rounds + 1)
            self.seen_model_rounds.difference_update({r for r in self.seen_model_rounds if r < min_r})


class OuterTransport(ABC):
    @abstractmethod
    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt: ...
    @abstractmethod
    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0) -> dict[int, VerifiedDeltaEnvelope]: ...
    @abstractmethod
    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str: ...
    @abstractmethod
    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes) -> bytes: ...
    @abstractmethod
    def metrics_snapshot(self) -> TransportMetrics: ...


class SafetensorsHTTPTransport(OuterTransport):
    """Fail-closed slot-bound Ed25519, replay-resistant, zero-redirect, deadline-bounded HTTP safetensors transport."""
    def __init__(self, *, codec: SparseLoCoCodec, slot_signers: Mapping[int, str], coordinator_pubkey: str, host: str = "127.0.0.1", port: int = 0, max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH, expected_k: int | None = None, shared_secret: bytes | None = None, socket_timeout_sec: float = 10.0, max_buffered_rounds: int = 4, max_slots_per_round: int = 16, max_clock_skew_sec: int = 300) -> None:
        self.slot_signers = _validate_slot_signers(slot_signers, coordinator_pubkey)
        self.allowed_signers, self._win = frozenset(self.slot_signers.values()), _RoundWindowState(max_buffered_rounds, max_slots_per_round)
        self.codec, self.coordinator_pubkey, self.host, self.requested_port, self.max_content_length, self.expected_k, self.shared_secret, self.socket_timeout_sec, self.max_buffered_rounds, self.max_slots_per_round, self.max_clock_skew_sec = codec, coordinator_pubkey, host, port, max_content_length, expected_k, shared_secret, socket_timeout_sec, max_buffered_rounds, max_slots_per_round, max_clock_skew_sec
        self._lock = threading.Lock(); self._cond = threading.Condition(self._lock)
        self._deltas: OrderedDict[int, dict[int, VerifiedDeltaEnvelope]] = OrderedDict(); self._models: OrderedDict[int, tuple[bytes, str, str, str]] = OrderedDict(); self._seen_get_nonces: OrderedDict[str, int] = OrderedDict()
        self._metrics, self._server, self._thread = TransportMetrics(transport_name="SafetensorsHTTPTransport"), None, None

    @property
    def base_url(self) -> str:
        if self._server is None: raise TransportError("SafetensorsHTTPTransport server is not running")
        return f"http://{self._server.server_address[0]}:{self._server.server_address[1]}"

    def _auth_mac(self, method: str, path: str, a: str, b: str) -> str:
        assert self.shared_secret is not None; return hmac.new(self.shared_secret, f"{method}:{path}:{a}:{b}".encode("ascii"), hashlib.sha256).hexdigest()

    def _check_and_record_get_nonce(self, req_ts: int, nonce: str) -> str | None:
        now = int(time.time())
        if abs(now - req_ts) > self.max_clock_skew_sec or not (16 <= len(nonce) <= 64) or any(c not in "0123456789abcdef" for c in nonce): return "invalid GET timestamp or X-CK-Request-Nonce"
        cutoff = now - self.max_clock_skew_sec
        while self._seen_get_nonces and (next(iter(self._seen_get_nonces.values())) < cutoff or len(self._seen_get_nonces) >= 4096): self._seen_get_nonces.popitem(last=False)
        if nonce in self._seen_get_nonces: return "replayed GET request nonce rejected"
        self._seen_get_nonces[nonce] = req_ts; return None

    def _store_delta_bounded(self, env: VerifiedDeltaEnvelope) -> None:
        if err := self._win.check_delta(env.round_idx, env.slot_index): raise TransportError(err)
        bucket = self._deltas.get(env.round_idx)
        if bucket is None:
            while len(self._deltas) >= self.max_buffered_rounds: self._deltas.popitem(last=False)
            bucket = self._deltas[env.round_idx] = {}
        else: self._deltas.move_to_end(env.round_idx)
        if len(bucket) >= self.max_slots_per_round: raise TransportError(f"round {env.round_idx} slot buffer cap exceeded")
        bucket[env.slot_index] = env; self._win.record_delta(env.round_idx, env.slot_index)

    def _store_model_bounded(self, r_idx: int, entry: tuple[bytes, str, str, str]) -> None:
        if err := self._win.check_model(r_idx): raise TransportError(err)
        while len(self._models) >= self.max_buffered_rounds: self._models.popitem(last=False)
        self._models[r_idx] = entry; self._win.record_model(r_idx)

    def start(self) -> str:
        if self._server is not None: return self.base_url
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def setup(self) -> None: self.request.settimeout(parent.socket_timeout_sec); super().setup()
            def log_message(self, format: str, *args: Any) -> None: return
            def _send(self, code: int, body: bytes = b"", headers: Mapping[str, str] | None = None, *, close: bool = False) -> None:
                if close: self.close_connection = True
                self.send_response(code); self.send_header("Content-Length", str(len(body))); self.send_header("Content-Type", "application/octet-stream")
                if close: self.send_header("Connection", "close")
                for k, v in (headers or {}).items(): self.send_header(k, v)
                self.end_headers()
                if body: self.wfile.write(body)

            def _check_pre_body(self) -> tuple[int, str, str, str, str] | None:
                if self.headers.get("Transfer-Encoding") is not None: self._send(400, b"Transfer-Encoding disallowed", close=True); return None
                cl_all = self.headers.get_all("Content-Length") or []
                if len(cl_all) != 1 or not cl_all[0].strip().isdigit(): self._send(411, b"single numeric Content-Length required", close=True); return None
                cl = int(cl_all[0].strip())
                if cl <= 0 or cl > parent.max_content_length: self._send(400 if cl <= 0 else 413, f"invalid Content-Length {cl}".encode(), close=True); return None
                sha_h, b3_h = (self.headers.get("X-CK-SHA256") or "").strip().lower(), (self.headers.get("X-CK-BLAKE3") or "").strip().lower()
                if len(sha_h) != 64 or len(b3_h) != 64: self._send(400, b"missing 64-hex X-CK-SHA256 / X-CK-BLAKE3 headers", close=True); return None
                if parent.shared_secret is not None and not hmac.compare_digest((self.headers.get("X-CK-Auth") or "").strip().lower(), parent._auth_mac("PUT", self.path, sha_h, b3_h)):
                    self._send(403, b"invalid HMAC authentication header", close=True); return None
                signer, sig = (self.headers.get("X-CK-Signer") or "").strip(), (self.headers.get("X-CK-Signature") or "").strip()
                if not signer or not sig: self._send(401, b"Ed25519 X-CK-Signer and X-CK-Signature required", close=True); return None
                return cl, sha_h, b3_h, signer, sig

            def _read_and_commit_put(self, cl: int, exp_sha: str, exp_b3: str, signer: str, sig: str, preimage: bytes, validate_fn: Callable[[bytes], None], commit_fn: Callable[[bytes, str, str], None]) -> None:
                try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig), preimage)
                except CryptoContractError: self._send(403, b"invalid Ed25519 signature", close=True); return
                try: body = _read_exact_with_deadline(self.rfile, self.connection, cl, parent.socket_timeout_sec)
                except TimeoutError: self._send(408, b"request body read deadline exceeded", close=True); return
                if len(body) != cl: self._send(400, b"truncated request body", close=True); return
                act_sha, act_b3 = hashlib.sha256(body).hexdigest(), blake3.blake3(body).hexdigest()
                if not (hmac.compare_digest(exp_sha, act_sha) and hmac.compare_digest(exp_b3, act_b3)): self._send(400, b"payload digest mismatch against signed headers"); return
                try: validate_fn(body)
                except (TransportError, ArtifactValidationError) as exc: self._send(422, str(exc).encode()); return
                with parent._cond:
                    try: commit_fn(body, act_sha, act_b3)
                    except TransportError as exc: self._send(409, str(exc).encode()); return
                    parent._cond.notify_all()
                self._send(200, b"ok", {"X-CK-SHA256": act_sha, "X-CK-BLAKE3": act_b3})

            def do_PUT(self) -> None:
                parts, pre = [p for p in self.path.split("/") if p], self._check_pre_body()
                if pre is None: return
                cl, exp_sha, exp_b3, signer, sig = pre
                if len(parts) == 3 and parts[0] == "delta" and parts[1].isdigit() and parts[2].isdigit():
                    r_idx, slot = int(parts[1]), int(parts[2])
                    if slot >= parent.max_slots_per_round or parent.slot_signers.get(slot) != signer: self._send(403, b"signer not authorized for target slot_index", close=True); return
                    with parent._lock:
                        if err := parent._win.check_delta(r_idx, slot): self._send(409, err.encode(), close=True); return
                    step_s, tok_s, mode = (self.headers.get("X-CK-Step") or "").strip(), (self.headers.get("X-CK-Tokens") or "").strip(), (self.headers.get("X-CK-Mode") or "sparse").strip()
                    if not step_s.isdigit() or not tok_s.isdigit() or int(tok_s) <= 0 or mode not in {"sparse", "dense", "dense_bf16"}: self._send(400, b"valid X-CK-Step, positive X-CK-Tokens, and X-CK-Mode required", close=True); return
                    step_v, tok_v = int(step_s), int(tok_s)
                    self._read_and_commit_put(cl, exp_sha, exp_b3, signer, sig, _delta_preimage(r_idx, slot, step_v, tok_v, mode, exp_sha, exp_b3), lambda b: _validate_wire_payload(parent.codec, b, mode, parent.expected_k if mode == "sparse" else None), lambda b, sh, b3: parent._store_delta_bounded(VerifiedDeltaEnvelope(r_idx, slot, step_v, b, sh, b3, tok_v, mode, signer))); return
                if len(parts) == 2 and parts[0] == "model" and parts[1].isdigit():
                    r_idx = int(parts[1])
                    if signer != parent.coordinator_pubkey: self._send(403, b"only coordinator_pubkey may publish global model", close=True); return
                    with parent._lock:
                        if err := parent._win.check_model(r_idx): self._send(409, err.encode(), close=True); return
                    self._read_and_commit_put(cl, exp_sha, exp_b3, signer, sig, _model_put_preimage(r_idx, exp_sha, exp_b3), validate_safetensors_bytes, lambda b, sh, b3: parent._store_model_bounded(r_idx, (b, sh, b3, sig))); return
                self._send(404, b"unknown route", close=True)

            def do_GET(self) -> None:
                parts = [p for p in self.path.split("/") if p]
                if not (len(parts) == 2 and parts[0] == "model" and parts[1].isdigit()): self._send(404, b"unknown route", close=True); return
                r_idx, signer, sig = int(parts[1]), (self.headers.get("X-CK-Signer") or "").strip(), (self.headers.get("X-CK-Signature") or "").strip()
                ts_s, nonce = (self.headers.get("X-CK-Request-Timestamp") or "").strip(), (self.headers.get("X-CK-Request-Nonce") or "").strip().lower()
                if not signer or not sig or not ts_s.isdigit() or not nonce: self._send(401, b"Ed25519 signer, signature, timestamp, and nonce required", close=True); return
                if signer not in (parent.allowed_signers | {parent.coordinator_pubkey}) or (parent.shared_secret is not None and not hmac.compare_digest((self.headers.get("X-CK-Auth") or "").strip().lower(), parent._auth_mac("GET", self.path, ts_s, nonce))):
                    self._send(403, b"unauthorized model requester or invalid HMAC", close=True); return
                try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig), _model_get_preimage(r_idx, int(ts_s), nonce))
                except CryptoContractError: self._send(403, b"invalid Ed25519 GET signature", close=True); return
                with parent._lock:
                    if err := parent._check_and_record_get_nonce(int(ts_s), nonce): self._send(409, err.encode(), close=True); return
                    item = parent._models.get(r_idx)
                if item is None: self._send(404, b"model round not found"); return
                body, sha_h, b3_h, c_sig = item
                self._send(200, body, {"X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, "X-CK-Coordinator-Signer": parent.coordinator_pubkey, "X-CK-Coordinator-Signature": c_sig})

        self._server = http.server.ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True); self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None: self._server.shutdown(); self._server.server_close(); self._server = None
        if self._thread is not None: self._thread.join(timeout=2.0); self._thread = None
    def __enter__(self) -> SafetensorsHTTPTransport: self.start(); return self
    def __exit__(self, *_: Any) -> None: self.stop()

    def _put_signed(self, path: str, payload: bytes, headers_extra: Mapping[str, str]) -> tuple[str, str, float]:
        if len(payload) > self.max_content_length: raise TransportError(f"payload {len(payload)} B exceeds max_content_length {self.max_content_length}")
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(payload)), "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, **headers_extra}
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("PUT", path, sha_h, b3_h)
        t0 = time.monotonic()
        try:
            with _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{self.base_url}{path}", data=payload, method="PUT", headers=headers), timeout=self.socket_timeout_sec) as resp:
                resp.read()
                if resp.status != 200: raise TransportError(f"HTTP PUT {path} failed with status {resp.status}")
        except urllib.error.HTTPError as exc: raise TransportError(f"HTTP PUT {path} rejected ({exc.code}): {exc.read().decode('utf-8', errors='replace')}") from exc
        elapsed = time.monotonic() - t0
        with self._lock: self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed
        return sha_h, b3_h, elapsed

    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt:
        if tokens_processed <= 0: raise TransportError("tokens_processed must be > 0")
        _validate_wire_payload(self.codec, payload, wire_mode, expected_k if expected_k is not None else (self.expected_k if wire_mode == "sparse" else None))
        sha_h, b3_h, pk_z32 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest(), z32_encode(ed25519_pubkey_from_seed(signer_seed_32b))
        sig_b64 = b64url_encode_nopad(ed25519_sign(signer_seed_32b, _delta_preimage(round_idx, slot_index, step, tokens_processed, wire_mode, sha_h, b3_h)))
        _, _, elapsed = self._put_signed(f"/delta/{round_idx}/{slot_index}", payload, {"X-CK-Step": str(step), "X-CK-Tokens": str(tokens_processed), "X-CK-Mode": wire_mode, "X-CK-Signer": pk_z32, "X-CK-Signature": sig_b64})
        return TransportReceipt(round_idx, slot_index, step, tokens_processed, len(payload), sha_h, b3_h, elapsed)

    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0) -> dict[int, VerifiedDeltaEnvelope]:
        exp_set = set(expected_slots)
        if min_workers < 1 or len(exp_set) < min_workers: raise TransportError(f"invalid quorum request: expected_slots={len(exp_set)} < min_workers={min_workers}")
        deadline = time.monotonic() + timeout_sec
        with self._cond:
            while True:
                bucket = self._deltas.get(round_idx, {}); found, rem = {s: bucket[s] for s in sorted(exp_set) if s in bucket}, deadline - time.monotonic()
                if (len(found) == len(exp_set) or rem <= 0) and len(found) >= min_workers:
                    self._win.finalized_rounds.add(round_idx); self._metrics.rounds_completed += 1; return found
                if rem <= 0: raise TransportError(f"round {round_idx} quorum failed: {len(found)} < min_workers={min_workers}")
                self._cond.wait(timeout=min(rem, 0.05))

    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str:
        try: validate_safetensors_bytes(payload)
        except ArtifactValidationError as exc: raise TransportError(f"refused non-safetensors model broadcast: {exc}") from exc
        sha_h, b3_h, pk_z32 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest(), z32_encode(ed25519_pubkey_from_seed(coordinator_seed_32b))
        return self._put_signed(f"/model/{round_idx}", payload, {"X-CK-Signer": pk_z32, "X-CK-Signature": b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage(round_idx, sha_h, b3_h)))})[1]

    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes) -> bytes:
        path, req_ts, nonce, pk_z32 = f"/model/{round_idx}", int(time.time()), secrets.token_hex(16), z32_encode(ed25519_pubkey_from_seed(requester_seed_32b))
        headers = {"X-CK-Signer": pk_z32, "X-CK-Signature": b64url_encode_nopad(ed25519_sign(requester_seed_32b, _model_get_preimage(round_idx, req_ts, nonce))), "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce}
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("GET", path, str(req_ts), nonce)
        t0 = time.monotonic()
        try:
            with _NO_REDIRECT_OPENER.open(urllib.request.Request(f"{self.base_url}{path}", method="GET", headers=headers), timeout=self.socket_timeout_sec) as resp:
                cl_hdr = resp.headers.get("Content-Length")
                if cl_hdr is None or not cl_hdr.strip().isdigit() or int(cl_hdr.strip()) > self.max_content_length: raise TransportError("missing or oversized Content-Length on model response")
                cl, raw_fp = int(cl_hdr.strip()), getattr(getattr(resp, "fp", None), "raw", None)
                body = _read_exact_with_deadline(resp, getattr(raw_fp, "_sock", None), cl + 1, self.socket_timeout_sec)
                if len(body) != cl: raise TransportError("model response length mismatch")
                exp_sha, exp_b3, c_signer, c_sig = (resp.headers.get("X-CK-SHA256") or "").strip().lower(), (resp.headers.get("X-CK-BLAKE3") or "").strip().lower(), (resp.headers.get("X-CK-Coordinator-Signer") or "").strip(), (resp.headers.get("X-CK-Coordinator-Signature") or "").strip()
        except (urllib.error.HTTPError, TimeoutError) as exc: raise TransportError(f"HTTP GET {path} failed: {exc}") from exc
        act_sha, act_b3 = hashlib.sha256(body).hexdigest(), blake3.blake3(body).hexdigest()
        if not (hmac.compare_digest(exp_sha, act_sha) and hmac.compare_digest(exp_b3, act_b3)) or c_signer != self.coordinator_pubkey:
            raise TransportError("downloaded model failed digest or coordinator signer verification")
        try: ed25519_verify_strict(z32_decode(self.coordinator_pubkey, 32), decode_canonical_ed25519_sig(c_sig), _model_put_preimage(round_idx, act_sha, act_b3)); validate_safetensors_bytes(body)
        except (CryptoContractError, ArtifactValidationError) as exc: raise TransportError(f"downloaded model failed signature or safetensors check: {exc}") from exc
        with self._lock: self._metrics.bytes_received += len(body); self._metrics.comm_sec += time.monotonic() - t0
        return body

    def record_compute_and_recovery(self, compute_sec: float = 0.0, recovery_sec: float | None = None) -> None:
        with self._lock:
            self._metrics.compute_sec += max(0.0, compute_sec)
            if recovery_sec is not None: self._metrics.recovery_latencies_sec.append(max(0.0, recovery_sec))
    def metrics_snapshot(self) -> TransportMetrics:
        with self._lock: return TransportMetrics(self._metrics.transport_name, self._metrics.bytes_sent, self._metrics.bytes_received, self._metrics.compute_sec, self._metrics.comm_sec, self._metrics.rounds_completed, list(self._metrics.recovery_latencies_sec))


def evaluate_bakeoff_kill_gates(metrics: TransportMetrics, *, total_inner_steps: int, install_ok: bool = True, bf16_ok: bool = True, windows_supported: bool = True, uses_pickle_or_torch_load: bool = False, sparseloco_mode: bool = True, state_corrupted: bool = False, rejoin_ok: bool = True) -> BakeoffVerdict:
    util, max_rec = metrics.step_utilization, metrics.max_recovery_latency_sec()
    kills = [k for cond, k in ((not install_ok or not bf16_ok, "K1_install_or_bf16_bitrot"), (not windows_supported, "K2_platform_exclusion"), (uses_pickle_or_torch_load, "K3_serialization_purity_violation"), (util < 0.75, "K4_goodput_utilization_below_75pct"), (max_rec > (60.0 if sparseloco_mode else 240.0) or state_corrupted or not rejoin_ok, "K5_recovery_failure")) if cond]
    return BakeoffVerdict(metrics.transport_name, not kills, tuple(kills), util, metrics.bytes_per_step(total_inner_steps), max_rec)


class HivemindTransportAdapter(OuterTransport):
    """Real hivemind 1.1.12 (MIT) DHT adapter using zero-pickle signed CKHM1 envelopes (live_dht=False is an offline shim)."""
    def __init__(self, *, codec: SparseLoCoCodec, slot_signers: Mapping[int, str], coordinator_pubkey: str, expected_k: int | None = None, live_dht: bool = True, platform_override: str | None = None, max_buffered_rounds: int = 4, max_slots_per_round: int = 16, initial_peers: Sequence[str] = (), dht_host_maddrs: Sequence[str] = (), key_prefix: str = "ck-diloco-v1", dht_expiration_sec: float = 600.0, dht_factory: Callable[..., Any] | None = None) -> None:
        self.slot_signers = _validate_slot_signers(slot_signers, coordinator_pubkey)
        self.allowed_signers, self._win = frozenset(self.slot_signers.values()), _RoundWindowState(max_buffered_rounds, max_slots_per_round)
        self.codec, self.coordinator_pubkey, self.expected_k, self.live_dht, self.platform, self.max_buffered_rounds, self.max_slots_per_round, self.initial_peers, self.dht_host_maddrs, self.key_prefix, self.dht_expiration_sec, self._dht_factory, self._dht = codec, coordinator_pubkey, expected_k, live_dht, platform_override or sys.platform, max_buffered_rounds, max_slots_per_round, tuple(initial_peers), tuple(dht_host_maddrs), key_prefix, dht_expiration_sec, dht_factory, None
        try: import hivemind; self._hivemind_mod, self.install_ok = hivemind, True  # type: ignore[import-not-found]
        except ImportError: self._hivemind_mod, self.install_ok = None, False
        self._metrics, self._deltas, self._models = TransportMetrics(transport_name="HivemindTransportAdapter(1.1.12-MIT)"), OrderedDict(), OrderedDict()

    @property
    def is_available(self) -> bool: return (self.install_ok or self._dht_factory is not None) and self.platform != "win32"

    def _require_dht(self) -> Any:
        if not self.live_dht: return None
        if not self.is_available: raise TransportError("live hivemind 1.1.12 DHT unavailable or unsupported on platform (K1/K2)")
        if self._dht is None:
            try: self._dht = (self._dht_factory or self._hivemind_mod.DHT)(start=True, initial_peers=list(self.initial_peers), host_maddrs=list(self.dht_host_maddrs))
            except Exception as exc: raise TransportError(f"failed to initialize live hivemind DHT: {exc}") from exc
        return self._dht

    def _dht_store(self, dht: Any, key: str, value: bytes, *, subkey: str | None = None) -> None:
        exp = (float(fn()) if callable(fn := getattr(self._hivemind_mod, "get_dht_time", None)) else time.time()) + self.dht_expiration_sec
        try: ok = dht.store(key=key, subkey=subkey, value=value, expiration_time=exp) if subkey is not None else dht.store(key=key, value=value, expiration_time=exp)
        except Exception as exc: raise TransportError(f"hivemind DHT.store failed for {key}: {exc}") from exc
        if not ok: raise TransportError(f"hivemind DHT.store returned falsy for {key}")

    def close(self) -> None:
        if self._dht is not None:
            if callable(getattr(self._dht, "shutdown", None)): self._dht.shutdown()
            self._dht = None
    def __enter__(self) -> HivemindTransportAdapter:
        if self.live_dht: self._require_dht()
        return self
    def __exit__(self, *_: Any) -> None: self.close()

    def evaluate_kill_gates(self, *, total_inner_steps: int, bf16_ok: bool = True, sparseloco_mode: bool = False, state_corrupted: bool = False, rejoin_ok: bool = True) -> BakeoffVerdict:
        return evaluate_bakeoff_kill_gates(self._metrics, total_inner_steps=total_inner_steps, install_ok=self.install_ok, bf16_ok=bf16_ok, windows_supported=False, uses_pickle_or_torch_load=False, sparseloco_mode=sparseloco_mode, state_corrupted=state_corrupted, rejoin_ok=rejoin_ok)

    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt:
        dht, pk_z32 = self._require_dht(), z32_encode(ed25519_pubkey_from_seed(signer_seed_32b))
        if self.slot_signers.get(slot_index) != pk_z32: raise TransportError(f"signer {pk_z32!r} not authorized for slot {slot_index}")
        if tokens_processed <= 0 or (err := self._win.check_delta(round_idx, slot_index)): raise TransportError(err or "tokens_processed must be > 0")
        _validate_wire_payload(self.codec, payload, wire_mode, expected_k if expected_k is not None else (self.expected_k if wire_mode == "sparse" else None))
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        sig_b64 = b64url_encode_nopad(ed25519_sign(signer_seed_32b, _delta_preimage(round_idx, slot_index, step, tokens_processed, wire_mode, sha_h, b3_h)))
        t0 = time.monotonic()
        if self.live_dht:
            self._dht_store(dht, f"{self.key_prefix}:delta:{round_idx}", _pack_ckhm_envelope({"kind": "delta", "round": round_idx, "slot": slot_index, "step": step, "tokens": tokens_processed, "mode": wire_mode, "sha256": sha_h, "blake3": b3_h, "signer": pk_z32, "sig": sig_b64}, payload), subkey=str(slot_index))
        else:
            bucket = self._deltas.get(round_idx)
            if bucket is None:
                while len(self._deltas) >= self.max_buffered_rounds: self._deltas.popitem(last=False)
                bucket = self._deltas[round_idx] = {}
            bucket[slot_index] = VerifiedDeltaEnvelope(round_idx, slot_index, step, payload, sha_h, b3_h, tokens_processed, wire_mode, pk_z32)
        self._win.record_delta(round_idx, slot_index); elapsed = time.monotonic() - t0; self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed
        return TransportReceipt(round_idx, slot_index, step, tokens_processed, len(payload), sha_h, b3_h, elapsed)

    def _decode_dht_delta(self, round_idx: int, slot: int, raw_val: Any) -> VerifiedDeltaEnvelope:
        hdr, payload = _unpack_ckhm_envelope(getattr(raw_val, "value", raw_val))
        signer, sig_b64, step_v, tok_v, mode = str(hdr.get("signer") or ""), str(hdr.get("sig") or ""), hdr.get("step"), hdr.get("tokens"), str(hdr.get("mode") or "")
        act_sha, act_b3 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        if hdr.get("kind") != "delta" or hdr.get("round") != round_idx or hdr.get("slot") != slot or self.slot_signers.get(slot) != signer or not isinstance(step_v, int) or isinstance(step_v, bool) or step_v < 0 or not isinstance(tok_v, int) or isinstance(tok_v, bool) or tok_v <= 0 or mode not in {"sparse", "dense", "dense_bf16"} or not (hmac.compare_digest(str(hdr.get("sha256") or ""), act_sha) and hmac.compare_digest(str(hdr.get("blake3") or ""), act_b3)):
            raise TransportError("CKHM1 delta header, signer, metadata, or digest invalid")
        try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig_b64), _delta_preimage(round_idx, slot, step_v, tok_v, mode, act_sha, act_b3))
        except CryptoContractError as exc: raise TransportError(f"CKHM1 delta Ed25519 signature invalid: {exc}") from exc
        _validate_wire_payload(self.codec, payload, mode, self.expected_k if mode == "sparse" else None)
        return VerifiedDeltaEnvelope(round_idx, slot, step_v, payload, act_sha, act_b3, tok_v, mode, signer)

    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0) -> dict[int, VerifiedDeltaEnvelope]:
        dht, exp_set = self._require_dht(), set(expected_slots)
        if min_workers < 1 or len(exp_set) < min_workers: raise TransportError("invalid min_workers quorum")
        if not self.live_dht:
            bucket = self._deltas.get(round_idx, {}); found = {s: bucket[s] for s in sorted(exp_set) if s in bucket}
            if len(found) < min_workers: raise TransportError(f"hivemind round {round_idx} quorum missed ({len(found)} < {min_workers})")
            self._win.finalized_rounds.add(round_idx); self._metrics.rounds_completed += 1; return found
        deadline, key = time.monotonic() + timeout_sec, f"{self.key_prefix}:delta:{round_idx}"
        while True:
            try: res = dht.get(key, latest=True)
            except Exception as exc: raise TransportError(f"hivemind DHT.get failed for {key}: {exc}") from exc
            subkeys, found = getattr(res, "value", res), {}
            if isinstance(subkeys, Mapping):
                for s in sorted(exp_set):
                    if (raw_entry := subkeys.get(str(s), subkeys.get(s))) is not None:
                        try: found[s] = self._decode_dht_delta(round_idx, s, raw_entry)
                        except TransportError: continue
            rem = deadline - time.monotonic()
            if (len(found) == len(exp_set) or rem <= 0) and len(found) >= min_workers:
                self._win.finalized_rounds.add(round_idx); self._metrics.rounds_completed += 1; self._metrics.bytes_received += sum(len(e.payload) for e in found.values()); return found
            if rem <= 0: raise TransportError(f"hivemind live DHT round {round_idx} quorum missed ({len(found)} < {min_workers})")
            time.sleep(min(rem, 0.02))

    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str:
        dht = self._require_dht()
        if z32_encode(ed25519_pubkey_from_seed(coordinator_seed_32b)) != self.coordinator_pubkey: raise TransportError("only coordinator_pubkey may broadcast global model")
        if err := self._win.check_model(round_idx): raise TransportError(err)
        validate_safetensors_bytes(payload); sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        sig_b64 = b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage(round_idx, sha_h, b3_h)))
        if self.live_dht: self._dht_store(dht, f"{self.key_prefix}:model:{round_idx}", _pack_ckhm_envelope({"kind": "model", "round": round_idx, "sha256": sha_h, "blake3": b3_h, "signer": self.coordinator_pubkey, "sig": sig_b64}, payload))
        else:
            while len(self._models) >= self.max_buffered_rounds: self._models.popitem(last=False)
            self._models[round_idx] = (payload, sha_h, b3_h, sig_b64)
        self._win.record_model(round_idx); self._metrics.bytes_sent += len(payload); return b3_h

    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes) -> bytes:
        dht = self._require_dht()
        if z32_encode(ed25519_pubkey_from_seed(requester_seed_32b)) not in (self.allowed_signers | {self.coordinator_pubkey}): raise TransportError("unauthorized model requester")
        if self.live_dht:
            try: res = dht.get(f"{self.key_prefix}:model:{round_idx}", latest=True)
            except Exception as exc: raise TransportError(f"hivemind DHT.get failed for model round {round_idx}: {exc}") from exc
            if res is None: raise TransportError(f"hivemind live DHT model round {round_idx} missing")
            hdr, raw = _unpack_ckhm_envelope(getattr(res, "value", res))
            sha_h, b3_h, sig_b64 = str(hdr.get("sha256") or ""), str(hdr.get("blake3") or ""), str(hdr.get("sig") or "")
            if hdr.get("kind") != "model" or hdr.get("round") != round_idx or hdr.get("signer") != self.coordinator_pubkey or not (hmac.compare_digest(sha_h, hashlib.sha256(raw).hexdigest()) and hmac.compare_digest(b3_h, blake3.blake3(raw).hexdigest())):
                raise TransportError("CKHM1 model header, signer, or digest mismatch")
        else:
            if round_idx not in self._models: raise TransportError(f"hivemind model round {round_idx} missing")
            raw, sha_h, b3_h, sig_b64 = self._models[round_idx]
        try: ed25519_verify_strict(z32_decode(self.coordinator_pubkey, 32), decode_canonical_ed25519_sig(sig_b64), _model_put_preimage(round_idx, sha_h, b3_h)); validate_safetensors_bytes(raw)
        except (CryptoContractError, ArtifactValidationError) as exc: raise TransportError(f"hivemind model failed signature or safetensors verification: {exc}") from exc
        self._metrics.bytes_received += len(raw); return raw

    def metrics_snapshot(self) -> TransportMetrics:
        return TransportMetrics(self._metrics.transport_name, self._metrics.bytes_sent, self._metrics.bytes_received, self._metrics.compute_sec, self._metrics.comm_sec, self._metrics.rounds_completed, list(self._metrics.recovery_latencies_sec))
