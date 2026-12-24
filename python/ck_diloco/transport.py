# SPDX-License-Identifier: Apache-2.0
"""Authenticated zero-pickle SafetensorsHTTPTransport and live hivemind 1.1.12 DHT adapter."""

from __future__ import annotations

import hashlib, hmac, http.client, http.server, ipaddress, math, secrets, socket, ssl, struct, sys, threading, time, urllib.error, urllib.parse, urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3

from ck_core.crypto import CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig, ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, z32_decode, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import PUBKY_ID_RE
from ck_core.validators import ArtifactValidationError, validate_safetensors_bytes
from ck_diloco.codec import CodecValidationError, SparseLoCoCodec
from ck_diloco.records import read_secret_file_nofollow

DELTA_SIG_DOMAIN, MODEL_SIG_DOMAIN, _CKHM_MAGIC = b"ck-transport-delta-v1\x00", b"ck-transport-model-v1\x00", b"CKHM1"
DELTA_SIG_V2_DOMAIN, MODEL_PUT_V2_DOMAIN = b"ck-transport-delta-v2\x00", b"ck-transport-model-put-v2\x00"
STATUS_GET_DOMAIN, STATUS_RESP_DOMAIN = b"ck-transport-status-get-v1\x00", b"ck-transport-status-resp-v1\x00"
DEFAULT_MAX_DELTA_CONTENT_LENGTH, DEFAULT_MAX_MODEL_CONTENT_LENGTH = 64 * 1024 * 1024, 768 * 1024 * 1024
DEFAULT_MAX_CONTENT_LENGTH = DEFAULT_MAX_MODEL_CONTENT_LENGTH
DEFAULT_MAX_TOTAL_BUFFERED_BYTES, DEFAULT_MAX_PUT_RESPONSE_BYTES, DEFAULT_MAX_CONCURRENT_REQUESTS = 1024 * 1024 * 1024, 65_536, 32
MAX_HTTP_HEADERS, MAX_HTTP_HEADER_BYTES = 64, 16_384
DEFAULT_CONTROL_TIMEOUT_SEC, DEFAULT_TRANSFER_TIMEOUT_SEC, DEFAULT_MAX_TRANSFER_TIMEOUT_SEC = 10.0, 300.0, 1800.0
TRANSFER_SCALING_BYTES_PER_SEC, TRANSFER_SCALING_OVERHEAD_SEC = 1_000_000.0, 30.0


class TransportError(RuntimeError):
    """Raised when outer-delta transport fails auth, slot binding, replay, redirect, budget, or wire checks."""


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
def _delta_preimage_v2(r: int, s: int, step: int, tok: int, mode: str, sha: str, b3: str, ts: int, nonce: str) -> bytes: return DELTA_SIG_V2_DOMAIN + f"{r}:{s}:{step}:{tok}:{mode}:{sha}:{b3}:{ts}:{nonce}".encode("ascii")
def _model_put_preimage(r: int, sha: str, b3: str) -> bytes: return MODEL_SIG_DOMAIN + f"PUT:{r}:{sha}:{b3}".encode("ascii")
def _model_put_preimage_v2(r: int, sha: str, b3: str, ts: int, nonce: str) -> bytes: return MODEL_PUT_V2_DOMAIN + f"PUT:{r}:{sha}:{b3}:{ts}:{nonce}".encode("ascii")
def _model_get_preimage(r: int, ts: int, nonce: str) -> bytes: return MODEL_SIG_DOMAIN + f"GET:{r}:{ts}:{nonce}".encode("ascii")
def _status_get_preimage(ts: int, nonce: str) -> bytes: return STATUS_GET_DOMAIN + f"GET:{ts}:{nonce}".encode("ascii")
def _status_resp_preimage(sha: str, b3: str) -> bytes: return STATUS_RESP_DOMAIN + f"STATUS:{sha}:{b3}".encode("ascii")


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    if h == "localhost": return True
    try: return ipaddress.ip_address(h).is_loopback
    except ValueError: return False


def _validate_cert_pin(pin: str | None) -> str | None:
    if pin is None: return None
    p = pin.strip().lower().replace(":", "")
    if len(p) != 64 or any(c not in "0123456789abcdef" for c in p):
        raise TransportError("pinned_cert_sha256 must be a 64-char hex SHA-256 certificate fingerprint")
    return p


def _load_verified_cert_chain(ctx: ssl.SSLContext, certfile: Path | str, keyfile: Path | str) -> None:
    try:
        _, dev_ino = read_secret_file_nofollow(keyfile, max_bytes=262_144)
    except ValueError as exc:
        raise TransportError(f"TLS private key failed secret-file provenance check: {exc}") from exc
    ctx.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
    try:
        _, post_dev_ino = read_secret_file_nofollow(keyfile, max_bytes=262_144)
    except ValueError as exc:
        raise TransportError(f"TLS private key failed post-load provenance check: {exc}") from exc
    if post_dev_ino != dev_ino:
        raise TransportError(f"TLS private key {keyfile} swapped during load")


def _build_client_ssl_context(*, tls_cafile: Path | str | None = None, pinned_cert_sha256: str | None = None, tls_client_certfile: Path | str | None = None, tls_client_keyfile: Path | str | None = None) -> ssl.SSLContext:
    pin = _validate_cert_pin(pinned_cert_sha256)
    if tls_cafile is not None:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(tls_cafile))
    elif pin is not None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    else:
        ctx = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if (tls_client_certfile is None) != (tls_client_keyfile is None):
        raise TransportError("mTLS requires both tls_client_certfile and tls_client_keyfile")
    if tls_client_certfile is not None and tls_client_keyfile is not None:
        _load_verified_cert_chain(ctx, tls_client_certfile, tls_client_keyfile)
    return ctx


class _PinnedTLSConnection(http.client.HTTPSConnection):
    """HTTPSConnection enforcing TLS >= 1.2 and optional leaf DER SHA-256 cert pinning prior to sending any HTTP bytes."""
    def __init__(self, host: str, port: int, *, timeout: float, context: ssl.SSLContext, pinned_cert_sha256: str | None = None) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_cert_sha256 = _validate_cert_pin(pinned_cert_sha256)

    def connect(self) -> None:
        super().connect()
        if self._pinned_cert_sha256 is not None:
            der = self.sock.getpeercert(binary_form=True) if self.sock is not None else None
            if not der or not hmac.compare_digest(hashlib.sha256(der).hexdigest(), self._pinned_cert_sha256):
                self.close()
                raise TransportError("server TLS certificate SHA-256 pin mismatch")


def _validate_timeout_value(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0.0:
        raise TransportError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _resolve_timeouts(*, socket_timeout_sec: float | None = None, control_timeout_sec: float | None = None, transfer_timeout_sec: float | None = None, max_transfer_timeout_sec: float | None = None) -> tuple[float, float, float]:
    sock_v = _validate_timeout_value("socket_timeout_sec", socket_timeout_sec) if socket_timeout_sec is not None else None
    ctrl_v = _validate_timeout_value("control_timeout_sec", control_timeout_sec) if control_timeout_sec is not None else None
    xfer_v = _validate_timeout_value("transfer_timeout_sec", transfer_timeout_sec) if transfer_timeout_sec is not None else None
    max_v = _validate_timeout_value("max_transfer_timeout_sec", max_transfer_timeout_sec) if max_transfer_timeout_sec is not None else None
    if sock_v is not None:
        ctrl, xfer = (sock_v if ctrl_v is None else ctrl_v), (sock_v if xfer_v is None else xfer_v)
        max_xfer = max_v if max_v is not None else (sock_v if xfer_v is None else max(DEFAULT_MAX_TRANSFER_TIMEOUT_SEC, xfer))
    else:
        ctrl, xfer = (DEFAULT_CONTROL_TIMEOUT_SEC if ctrl_v is None else ctrl_v), (DEFAULT_TRANSFER_TIMEOUT_SEC if xfer_v is None else xfer_v)
        max_xfer = max(DEFAULT_MAX_TRANSFER_TIMEOUT_SEC, xfer) if max_v is None else max_v
    if xfer > max_xfer: raise TransportError(f"transfer_timeout_sec ({xfer}) must be <= max_transfer_timeout_sec ({max_xfer})")
    return ctrl, xfer, max_xfer


def compute_transfer_timeout_sec(payload_bytes: int, *, transfer_timeout_sec: float = DEFAULT_TRANSFER_TIMEOUT_SEC, max_transfer_timeout_sec: float = DEFAULT_MAX_TRANSFER_TIMEOUT_SEC) -> float:
    xfer, max_xfer = _validate_timeout_value("transfer_timeout_sec", transfer_timeout_sec), _validate_timeout_value("max_transfer_timeout_sec", max_transfer_timeout_sec)
    if xfer > max_xfer: raise TransportError(f"transfer_timeout_sec ({xfer}) must be <= max_transfer_timeout_sec ({max_xfer})")
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes < 0:
        raise TransportError(f"payload_bytes must be a non-negative integer, got {payload_bytes!r}")
    return max(0.05, min(max_xfer, max(xfer, float(math.ceil(payload_bytes / TRANSFER_SCALING_BYTES_PER_SEC) + TRANSFER_SCALING_OVERHEAD_SEC))))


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


def _write_exact_with_deadline(stream: Any, sock: Any | None, data: bytes, timeout_sec: float) -> None:
    deadline, mv, off = time.monotonic() + max(0.05, timeout_sec), memoryview(data), 0
    while off < len(mv):
        if (left := deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP body write exceeded wall-clock deadline")
        if sock is not None:
            try: sock.settimeout(min(left, timeout_sec))
            except OSError: pass
        stream.write(mv[off : off + 65_536]); off += 65_536
    stream.flush()


class _HeaderLimitError(Exception):
    """Raised when HTTP request line + headers exceed strict byte or header count caps."""


class _DeadlineLineReader:
    """Wrap socket rfile to enforce a single monotonic wall-clock deadline and header caps across HTTP request line and headers."""
    def __init__(self, raw_file: Any, sock: Any, deadline: float, *, max_header_bytes: int = MAX_HTTP_HEADER_BYTES + 4096, max_header_lines: int = MAX_HTTP_HEADERS + 4) -> None:
        self._raw, self._sock, self._deadline = raw_file, sock, deadline
        self._max_header_bytes, self._max_header_lines = max_header_bytes, max_header_lines
        self._bytes_read, self._lines_read = 0, 0
    def readline(self, limit: int = -1) -> bytes:
        rem = self._deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError("HTTP header read exceeded wall-clock deadline")
        try: self._sock.settimeout(max(0.01, rem))
        except OSError: pass
        rem_bytes = self._max_header_bytes - self._bytes_read
        if rem_bytes <= 0 or self._lines_read >= self._max_header_lines:
            raise _HeaderLimitError("HTTP header cap exceeded")
        cap = rem_bytes + 1 if limit < 0 else min(limit, rem_bytes + 1)
        data = self._raw.readline(cap)
        self._bytes_read += len(data)
        self._lines_read += 1
        if self._bytes_read > self._max_header_bytes or self._lines_read > self._max_header_lines:
            raise _HeaderLimitError("HTTP header cap exceeded")
        if time.monotonic() > self._deadline:
            raise TimeoutError("HTTP header read exceeded wall-clock deadline")
        return data
    def read(self, n: int = -1) -> bytes: return self._raw.read(n)
    def read1(self, n: int = -1) -> bytes: return self._raw.read1(n) if hasattr(self._raw, "read1") else self._raw.read(n)
    def flush(self) -> None: self._raw.flush()
    def close(self) -> None: self._raw.close()
    def readable(self) -> bool: return self._raw.readable()
    def fileno(self) -> int: return self._raw.fileno()
    @property
    def closed(self) -> bool: return bool(self._raw.closed)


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
    seen_pks: dict[str, int] = {}
    for slot, pk in slot_signers.items():
        if not isinstance(slot, int) or isinstance(slot, bool) or slot < 0 or not isinstance(pk, str) or not PUBKY_ID_RE.match(pk):
            raise TransportError(f"invalid slot_signers entry: {slot!r} -> {pk!r}")
        if pk == coordinator_pubkey:
            raise TransportError(f"slot {slot} signer pubkey must be distinct from coordinator_pubkey")
        if pk in seen_pks:
            raise TransportError(f"duplicate worker pubkey across slots {seen_pks[pk]} and {slot}")
        seen_pks[pk] = slot
        out[slot] = pk
    return out


def _resolve_budget_limits(
    codec: SparseLoCoCodec, num_slots: int, *,
    max_content_length: int | None, max_delta_content_length: int | None,
    max_model_content_length: int | None, max_round_buffered_bytes: int | None,
    max_total_buffered_bytes: int | None,
) -> tuple[int, int, int, int]:
    dense_delta = codec.expected_dense_bf16_wire_bytes()
    fp32_model = sum(s.numel * 4 for s in codec.specs) + max(65_536, codec.fixed_header_json_bytes + 8)
    def_d = max(DEFAULT_MAX_DELTA_CONTENT_LENGTH, dense_delta + 65_536)
    def_m = max(DEFAULT_MAX_MODEL_CONTENT_LENGTH, fp32_model + 1024 * 1024)
    d_lim = int(max_delta_content_length) if max_delta_content_length is not None else (int(max_content_length) if max_content_length is not None else def_d)
    m_lim = int(max_model_content_length) if max_model_content_length is not None else (int(max_content_length) if max_content_length is not None else def_m)
    def_r = max(512 * 1024 * 1024, max(1, num_slots) * d_lim)
    r_lim = int(max_round_buffered_bytes) if max_round_buffered_bytes is not None else def_r
    def_tot = max(DEFAULT_MAX_TOTAL_BUFFERED_BYTES, r_lim + 2 * m_lim)
    tot_lim = int(max_total_buffered_bytes) if max_total_buffered_bytes is not None else def_tot
    if max_total_buffered_bytes is not None and max_model_content_length is None and max_content_length is None: m_lim = min(m_lim, tot_lim)
    if max_total_buffered_bytes is not None and max_round_buffered_bytes is None: r_lim = min(r_lim, tot_lim)
    if min(d_lim, m_lim, r_lim, tot_lim) < 1: raise TransportError("content-length and buffered-byte limits must be >= 1")
    if d_lim > r_lim: raise TransportError(f"inconsistent transport budgets: max_delta_content_length ({d_lim}) > max_round_buffered_bytes ({r_lim})")
    if r_lim > tot_lim: raise TransportError(f"inconsistent transport budgets: max_round_buffered_bytes ({r_lim}) > max_total_buffered_bytes ({tot_lim})")
    if m_lim > tot_lim: raise TransportError(f"inconsistent transport budgets: max_model_content_length ({m_lim}) > max_total_buffered_bytes ({tot_lim})")
    return d_lim, m_lim, r_lim, tot_lim


class _RoundWindowState:
    def __init__(self, max_buffered_rounds: int, max_slots_per_round: int) -> None:
        if max_buffered_rounds < 1 or max_slots_per_round < 1: raise TransportError("max_buffered_rounds and max_slots_per_round must be >= 1")
        self.max_buffered_rounds, self.max_slots_per_round, self.high_water_round, self.high_water_model_round = max_buffered_rounds, max_slots_per_round, 0, 0
        self.finalized_rounds: set[int] = set(); self.staged_rounds: set[int] = set()
        self.seen_delta_keys: set[tuple[int, int]] = set(); self.seen_model_rounds: set[int] = set()

    @property
    def active_round(self) -> int:
        return self.high_water_round + 1

    def check_delta(self, r_idx: int, slot: int) -> str | None:
        if r_idx < 1 or slot < 0 or slot >= self.max_slots_per_round: return "invalid round_idx or slot_index"
        min_r, max_r = self.high_water_round + 1, self.high_water_round + self.max_buffered_rounds
        if r_idx > max_r:
            return f"out-of-window future round {r_idx} exceeds active window [{min_r}, {max_r}] (committed high_water={self.high_water_round})"
        if r_idx < min_r or r_idx in self.finalized_rounds or r_idx in self.staged_rounds:
            return f"stale, staged, or finalized round {r_idx} rejected (committed high_water={self.high_water_round})"
        return f"duplicate delta for round {r_idx} slot {slot} rejected" if (r_idx, slot) in self.seen_delta_keys else None

    def record_delta(self, r_idx: int, slot: int) -> None:
        # Worker submissions never advance committed high_water_round or evict active-round state.
        self.seen_delta_keys.add((r_idx, slot))

    def check_model(self, r_idx: int) -> str | None:
        if r_idx < 0: return "round_idx must be >= 0"
        min_r, max_r = max(0, self.high_water_model_round - self.max_buffered_rounds + 1), max(1, self.high_water_model_round) + self.max_buffered_rounds
        if r_idx > max_r: return f"far-future model round {r_idx} exceeds bounded window"
        return f"duplicate or stale model round {r_idx} rejected" if (r_idx in self.seen_model_rounds or r_idx < min_r) else None

    def record_model(self, r_idx: int) -> None:
        self.seen_model_rounds.add(r_idx)
        if r_idx > self.high_water_model_round:
            self.high_water_model_round, min_r = r_idx, max(0, r_idx - self.max_buffered_rounds + 1)
            self.seen_model_rounds.difference_update({r for r in self.seen_model_rounds if r < min_r})

    def stage_round(self, r_idx: int) -> None:
        if r_idx <= self.high_water_round or r_idx in self.finalized_rounds:
            raise TransportError(f"round {r_idx} already finalized")
        self.staged_rounds.add(r_idx)

    def commit_round(self, r_idx: int) -> None:
        if r_idx < 1: raise TransportError("round_idx must be >= 1")
        if r_idx != self.active_round or r_idx not in self.staged_rounds:
            raise TransportError(f"cannot commit round {r_idx}: must equal active_round {self.active_round} and be staged")
        self.staged_rounds.discard(r_idx)
        self.finalized_rounds.add(r_idx)
        self.high_water_round = r_idx
        keep_min = max(1, self.high_water_round - self.max_buffered_rounds + 1)
        self.finalized_rounds.difference_update({r for r in self.finalized_rounds if r < keep_min})
        self.staged_rounds.difference_update({r for r in self.staged_rounds if r < keep_min})
        self.seen_delta_keys.difference_update({k for k in self.seen_delta_keys if k[0] <= self.high_water_round})

    def abort_round(self, r_idx: int) -> None:
        if r_idx <= self.high_water_round or r_idx in self.finalized_rounds:
            raise TransportError(f"cannot abort already-finalized round {r_idx}")
        self.staged_rounds.discard(r_idx)
        self.seen_delta_keys.difference_update({k for k in self.seen_delta_keys if k[0] == r_idx})
        self.evict_model_round(r_idx)

    def evict_delta_round(self, r_idx: int) -> None:
        if r_idx <= self.active_round or r_idx in self.finalized_rounds or r_idx in self.staged_rounds:
            return
        self.seen_delta_keys.difference_update({k for k in self.seen_delta_keys if k[0] == r_idx})

    def evict_model_round(self, r_idx: int) -> None:
        if r_idx not in self.finalized_rounds and r_idx not in self.staged_rounds:
            self.seen_model_rounds.discard(r_idx); self.high_water_model_round = max(self.seen_model_rounds, default=0)


class _BudgetStoreMixin:
    """Shared non-destructive eviction and two-phase round-budget store for HTTP and offline Hivemind adapters."""
    _deltas: OrderedDict[int, dict[int, VerifiedDeltaEnvelope]]; _models: OrderedDict[int, tuple[bytes, str, str, str]]; _win: _RoundWindowState
    max_buffered_rounds: int; max_slots_per_round: int; max_round_buffered_bytes: int; max_total_buffered_bytes: int

    def _retained_total_bytes(self) -> int:
        return sum(len(e.payload) for b in self._deltas.values() for e in b.values()) + sum(len(v[0]) for v in self._models.values())

    def _plan_eviction(self, need_bytes: int, *, protect_delta_round: int | None = None, protect_model_round: int | None = None, extra_reserved_bytes: int = 0) -> tuple[list[int], list[int]] | None:
        if need_bytes + extra_reserved_bytes > self.max_total_buffered_bytes: return None
        cur_total = self._retained_total_bytes()
        if cur_total + extra_reserved_bytes + need_bytes <= self.max_total_buffered_bytes: return [], []
        ev_d, ev_m, freed = [], [], 0
        # Never evict active_round, staged_rounds, or any round <= protect_delta_round.
        # Reclaim speculative future rounds (highest first) before older unpinned models.
        delta_candidates = [
            r for r in sorted(self._deltas.keys(), reverse=True)
            if r > self._win.active_round
            and r not in self._win.staged_rounds
            and (protect_delta_round is None or r > protect_delta_round)
        ]
        for r in delta_candidates:
            bucket = self._deltas[r]
            ev_d.append(r); freed += sum(len(e.payload) for e in bucket.values())
            if cur_total - freed + extra_reserved_bytes + need_bytes <= self.max_total_buffered_bytes: return ev_d, ev_m
        for r, entry in self._models.items():
            if r == protect_model_round or r in self._win.staged_rounds:
                continue
            if protect_delta_round is not None and r >= self._win.high_water_round and r == self._win.high_water_model_round:
                continue
            ev_m.append(r)
            freed += len(entry[0])
            if cur_total - freed + extra_reserved_bytes + need_bytes <= self.max_total_buffered_bytes:
                return ev_d, ev_m
        return None

    def _store_delta_bounded(self, env: VerifiedDeltaEnvelope, *, extra_reserved_bytes: int = 0) -> None:
        if err := self._win.check_delta(env.round_idx, env.slot_index): raise TransportError(err)
        bucket = self._deltas.get(env.round_idx)
        cur_round_bytes = sum(len(e.payload) for e in bucket.values()) if bucket is not None else 0
        if cur_round_bytes + len(env.payload) > self.max_round_buffered_bytes:
            raise TransportError(f"round {env.round_idx} retained byte budget exceeded ({cur_round_bytes + len(env.payload)} > {self.max_round_buffered_bytes})")
        if bucket is not None and len(bucket) >= self.max_slots_per_round:
            raise TransportError(f"round {env.round_idx} slot buffer cap exceeded")
        plan = self._plan_eviction(len(env.payload), protect_delta_round=env.round_idx, extra_reserved_bytes=extra_reserved_bytes)
        if plan is None:
            raise TransportError(f"transport global retained byte budget exceeded ({self.max_total_buffered_bytes} B)")
        ev_d, ev_m = plan
        for r in ev_d: self._deltas.pop(r, None); self._win.evict_delta_round(r)
        for r in ev_m: self._models.pop(r, None); self._win.evict_model_round(r)
        bucket = self._deltas.get(env.round_idx)
        if bucket is None:
            while len(self._deltas) >= self.max_buffered_rounds:
                victim = next(
                    (r for r in sorted(self._deltas.keys(), reverse=True)
                     if r > env.round_idx and r > self._win.active_round and r not in self._win.staged_rounds),
                    None,
                )
                if victim is None:
                    raise TransportError(f"buffered round capacity ({self.max_buffered_rounds}) full with protected earlier rounds")
                self._deltas.pop(victim, None); self._win.evict_delta_round(victim)
            bucket = self._deltas[env.round_idx] = {}
        else:
            self._deltas.move_to_end(env.round_idx)
        bucket[env.slot_index] = env
        self._win.record_delta(env.round_idx, env.slot_index)

    def _store_model_bounded(self, r_idx: int, entry: tuple[bytes, str, str, str], *, extra_reserved_bytes: int = 0) -> None:
        if err := self._win.check_model(r_idx): raise TransportError(err)
        plan = self._plan_eviction(len(entry[0]), protect_model_round=r_idx, extra_reserved_bytes=extra_reserved_bytes)
        if plan is None:
            raise TransportError(f"transport global retained byte budget exceeded ({self.max_total_buffered_bytes} B)")
        ev_d, ev_m = plan
        for r in ev_d: self._deltas.pop(r, None); self._win.evict_delta_round(r)
        for r in ev_m: self._models.pop(r, None); self._win.evict_model_round(r)
        while len(self._models) >= self.max_buffered_rounds:
            victim = next((r for r in self._models if r not in self._win.staged_rounds), None)
            if victim is None: break
            self._models.pop(victim, None); self._win.evict_model_round(victim)
        self._models[r_idx] = entry
        self._win.record_model(r_idx)


class OuterTransport(ABC):
    @abstractmethod
    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt: ...
    @abstractmethod
    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0, finalize: bool = True) -> dict[int, VerifiedDeltaEnvelope]: ...
    @abstractmethod
    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str: ...
    @abstractmethod
    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes) -> bytes: ...
    @abstractmethod
    def metrics_snapshot(self) -> TransportMetrics: ...
    def commit_round(self, round_idx: int) -> None: return
    def abort_round(self, round_idx: int) -> None: return


def _pem_leaf_sha256(cert_path: Path | str) -> str:
    text = Path(cert_path).read_text(encoding="ascii")
    beg, end = "-----BEGIN CERTIFICATE-----", "-----END CERTIFICATE-----"
    i, j = text.find(beg), text.find(end)
    if i < 0 or j < i:
        raise TransportError(f"no PEM certificate block found in {cert_path}")
    der = ssl.PEM_cert_to_DER_cert(text[i : j + len(end)])
    return hashlib.sha256(der).hexdigest()


def _read_bounded_http_response(
    resp: http.client.HTTPResponse, sock: Any, path: str, method: str, deadline: float, max_bytes: int,
    *, body_deadline_fn: Callable[[int], float] | None = None,
) -> bytes:
    if resp.status in (301, 302, 303, 307, 308):
        raise TransportError(f"HTTP redirect ({resp.status} -> {resp.getheader('Location')!r}) forbidden by SSRF policy")
    if resp.getheader("Transfer-Encoding") is not None:
        raise TransportError(f"HTTP {method} {path} disallowed Transfer-Encoding response framing")
    cl_all = resp.headers.get_all("Content-Length") if hasattr(resp.headers, "get_all") else ([resp.getheader("Content-Length")] if resp.getheader("Content-Length") is not None else [])
    if resp.status == 304 and not cl_all:
        return b""
    if not cl_all or len(cl_all) != 1 or not str(cl_all[0]).strip().isdigit():
        raise TransportError(f"HTTP {method} {path} missing or invalid response Content-Length")
    resp_cl = int(str(cl_all[0]).strip())
    if resp_cl < 0 or resp_cl > max_bytes:
        raise TransportError(f"HTTP {method} {path} response Content-Length {resp_cl} exceeds cap {max_bytes}")
    if resp_cl == 0:
        return b""
    eff_deadline = body_deadline_fn(resp_cl) if (body_deadline_fn is not None and resp.status == 200) else deadline
    if (rem := eff_deadline - time.monotonic()) <= 0:
        raise TimeoutError(f"HTTP {method} wall-clock deadline exceeded before reading response body")
    body = _read_exact_with_deadline(resp, sock, resp_cl, rem)
    if len(body) != resp_cl:
        raise TransportError(f"HTTP {method} {path} truncated response body ({len(body)} != {resp_cl})")
    return body


def _open_http_connection(
    base_url: str, *, timeout: float, ssl_ctx: ssl.SSLContext | None = None,
    pinned_cert_sha256: str | None = None, allow_insecure_http: bool = False,
) -> http.client.HTTPConnection:
    parsed = urllib.parse.urlparse(base_url)
    scheme, host = (parsed.scheme or "").lower(), parsed.hostname
    if scheme not in {"http", "https"} or not host:
        raise TransportError(f"invalid transport base_url: {base_url!r}")
    if scheme == "http":
        if not allow_insecure_http:
            raise TransportError(f"plaintext HTTP base_url {base_url!r} rejected (use https:// or explicit allow_insecure_http=True)")
        return http.client.HTTPConnection(host, parsed.port or 80, timeout=max(0.05, timeout))
    ctx = ssl_ctx if ssl_ctx is not None else _build_client_ssl_context(pinned_cert_sha256=pinned_cert_sha256)
    return _PinnedTLSConnection(host, parsed.port or 443, timeout=max(0.05, timeout), context=ctx, pinned_cert_sha256=pinned_cert_sha256)


def _http_put_raw(
    base_url: str, path: str, payload: bytes, headers: Mapping[str, str], *,
    timeout_sec: float, max_resp_bytes: int, ssl_ctx: ssl.SSLContext | None,
    pinned_cert_sha256: str | None, allow_insecure_http: bool,
    connect_timeout_sec: float | None = None,
) -> float:
    t0 = time.monotonic()
    total_timeout = max(0.05, float(timeout_sec))
    deadline = t0 + total_timeout
    conn_to = max(0.05, min(total_timeout, float(connect_timeout_sec))) if connect_timeout_sec is not None else total_timeout
    conn = _open_http_connection(base_url, timeout=conn_to, ssl_ctx=ssl_ctx, pinned_cert_sha256=pinned_cert_sha256, allow_insecure_http=allow_insecure_http)
    resp: http.client.HTTPResponse | None = None
    try:
        conn.connect()
        if (rem := deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP PUT wall-clock deadline exceeded after connect")
        if conn.sock is not None: conn.sock.settimeout(rem)
        conn.putrequest("PUT", path)
        for hk, hv in headers.items(): conn.putheader(hk, hv)
        conn.endheaders()
        mv, off, send_err = memoryview(payload), 0, None
        while off < len(mv):
            if (rem := deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP PUT wall-clock deadline exceeded during body send")
            if conn.sock is not None: conn.sock.settimeout(rem)
            try: conn.send(mv[off : off + 65_536])
            except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError) as exc: send_err = exc; break
            off += 65_536
        if (rem := deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP PUT wall-clock deadline exceeded waiting for response headers")
        if conn.sock is not None: conn.sock.settimeout(rem)
        try: resp = conn.getresponse()
        except (http.client.HTTPException, BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError, TimeoutError) as exc:
            cause = send_err if send_err is not None else exc
            raise TransportError(f"HTTP PUT {path} rejected or aborted pre-body: {cause}") from cause
        resp_body = _read_bounded_http_response(resp, conn.sock, path, "PUT", deadline, max_resp_bytes)
        if resp.status != 200:
            raise TransportError(f"HTTP PUT {path} rejected ({resp.status}): {resp_body.decode('utf-8', errors='replace')}")
        return time.monotonic() - t0
    except TransportError: raise
    except (urllib.error.URLError, BrokenPipeError, ConnectionResetError, TimeoutError, http.client.HTTPException, ssl.SSLError, OSError) as exc:
        raise TransportError(f"HTTP PUT {path} transport error: {exc}") from exc
    finally:
        if resp is not None:
            try: resp.close()
            except Exception: pass
        conn.close()


def _http_get_status_raw(
    base_url: str, path: str, headers: Mapping[str, str], *,
    timeout_sec: float, max_ok_bytes: int, max_err_bytes: int, ssl_ctx: ssl.SSLContext | None,
    pinned_cert_sha256: str | None, allow_insecure_http: bool,
    connect_timeout_sec: float | None = None,
    body_timeout_fn: Callable[[int], float] | None = None,
    allow_not_modified: bool = False,
) -> tuple[int, bytes, dict[str, str], float]:
    t0 = time.monotonic()
    hdr_timeout = max(0.05, float(timeout_sec if connect_timeout_sec is None else connect_timeout_sec))
    hdr_deadline = t0 + hdr_timeout
    conn = _open_http_connection(base_url, timeout=max(0.05, hdr_deadline - time.monotonic()), ssl_ctx=ssl_ctx, pinned_cert_sha256=pinned_cert_sha256, allow_insecure_http=allow_insecure_http)
    resp: http.client.HTTPResponse | None = None
    try:
        conn.connect()
        if (rem := hdr_deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP GET wall-clock deadline exceeded after connect")
        if conn.sock is not None: conn.sock.settimeout(rem)
        conn.putrequest("GET", path)
        for hk, hv in headers.items(): conn.putheader(hk, hv)
        conn.endheaders()
        if (rem := hdr_deadline - time.monotonic()) <= 0: raise TimeoutError("HTTP GET wall-clock deadline exceeded waiting for headers")
        if conn.sock is not None: conn.sock.settimeout(rem)
        resp = conn.getresponse()
        body_deadline_fn = (lambda cl: t0 + max(0.05, float(body_timeout_fn(cl)))) if body_timeout_fn is not None else None
        max_b = max_ok_bytes if resp.status == 200 else (0 if (allow_not_modified and resp.status == 304) else max_err_bytes)
        body = _read_bounded_http_response(resp, conn.sock, path, "GET", hdr_deadline, max_b, body_deadline_fn=body_deadline_fn)
        allowed = (200, 304) if allow_not_modified else (200,)
        if resp.status not in allowed:
            raise TransportError(f"HTTP GET {path} failed ({resp.status}): {body.decode('utf-8', errors='replace')}")
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, body, resp_hdrs, time.monotonic() - t0
    except TransportError: raise
    except (urllib.error.URLError, BrokenPipeError, ConnectionResetError, TimeoutError, http.client.HTTPException, ssl.SSLError, OSError) as exc:
        raise TransportError(f"HTTP GET {path} failed: {exc}") from exc
    finally:
        if resp is not None:
            try: resp.close()
            except Exception: pass
        conn.close()


def _http_get_raw(*args: Any, **kwargs: Any) -> tuple[bytes, dict[str, str], float]:
    _, body, resp_hdrs, elapsed = _http_get_status_raw(*args, allow_not_modified=False, **kwargs)
    return body, resp_hdrs, elapsed


def _validate_hex64(name: str, value: str) -> str:
    norm = value.strip().lower()
    if len(norm) != 64 or any(c not in "0123456789abcdef" for c in norm): raise TransportError(f"{name} must be a 64-char hex digest")
    return norm


def _verify_signed_model_response(round_idx: int, body: bytes, hdrs: Mapping[str, str], coordinator_pubkey: str) -> None:
    exp_sha, exp_b3 = (hdrs.get("x-ck-sha256") or "").strip().lower(), (hdrs.get("x-ck-blake3") or "").strip().lower()
    c_signer, c_sig = (hdrs.get("x-ck-coordinator-signer") or "").strip(), (hdrs.get("x-ck-coordinator-signature") or "").strip()
    act_sha, act_b3 = hashlib.sha256(body).hexdigest(), blake3.blake3(body).hexdigest()
    if not (hmac.compare_digest(exp_sha, act_sha) and hmac.compare_digest(exp_b3, act_b3)) or c_signer != coordinator_pubkey:
        raise TransportError("downloaded model failed digest or coordinator signer verification")
    try:
        ed25519_verify_strict(z32_decode(coordinator_pubkey, 32), decode_canonical_ed25519_sig(c_sig), _model_put_preimage(round_idx, act_sha, act_b3))
        validate_safetensors_bytes(body)
    except (CryptoContractError, ArtifactValidationError) as exc:
        raise TransportError(f"downloaded model failed signature or safetensors check: {exc}") from exc


def _verify_signed_model_not_modified(round_idx: int, expected_blake3: str, hdrs: Mapping[str, str], coordinator_pubkey: str) -> None:
    exp_sha, exp_b3 = (hdrs.get("x-ck-sha256") or "").strip().lower(), (hdrs.get("x-ck-blake3") or "").strip().lower()
    c_signer, c_sig = (hdrs.get("x-ck-coordinator-signer") or "").strip(), (hdrs.get("x-ck-coordinator-signature") or "").strip()
    if len(exp_sha) != 64 or len(exp_b3) != 64 or not hmac.compare_digest(exp_b3, expected_blake3) or c_signer != coordinator_pubkey:
        raise TransportError("304 Not Modified model response failed digest or coordinator signer verification")
    try:
        ed25519_verify_strict(z32_decode(coordinator_pubkey, 32), decode_canonical_ed25519_sig(c_sig), _model_put_preimage(round_idx, exp_sha, exp_b3))
    except CryptoContractError as exc:
        raise TransportError(f"304 Not Modified model response failed signature check: {exc}") from exc


class SafetensorsHTTPTransport(_BudgetStoreMixin, OuterTransport):
    """Fail-closed slot-bound Ed25519, TLS/mTLS-capable, replay-resistant, zero-redirect, deadline- and memory-bounded HTTP(S) safetensors transport."""
    def __init__(
        self, *, codec: SparseLoCoCodec, slot_signers: Mapping[int, str], coordinator_pubkey: str,
        host: str = "127.0.0.1", port: int = 0,
        max_content_length: int | None = None, max_delta_content_length: int | None = None,
        max_model_content_length: int | None = None, max_total_buffered_bytes: int | None = None,
        max_round_buffered_bytes: int | None = None, max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
        max_put_response_bytes: int = DEFAULT_MAX_PUT_RESPONSE_BYTES, expected_k: int | None = None,
        shared_secret: bytes | None = None, socket_timeout_sec: float | None = None,
        control_timeout_sec: float | None = None, transfer_timeout_sec: float | None = None,
        max_transfer_timeout_sec: float | None = None, max_buffered_rounds: int = 4,
        max_slots_per_round: int = 16, max_clock_skew_sec: int = 300,
        tls_certfile: Path | str | None = None, tls_keyfile: Path | str | None = None,
        tls_client_cafile: Path | str | None = None, tls_cafile: Path | str | None = None,
        pinned_cert_sha256: str | None = None, allow_insecure_http: bool | None = None,
        require_put_nonces: bool = True, max_nonces_per_signer: int = 1_024,
        status_provider: Callable[[], tuple[bytes, str, str, str]] | None = None,
    ) -> None:
        self.slot_signers = _validate_slot_signers(slot_signers, coordinator_pubkey)
        self.allowed_signers, self._win = frozenset(self.slot_signers.values()), _RoundWindowState(max_buffered_rounds, max_slots_per_round)
        if min(max_concurrent_requests, max_put_response_bytes, max_nonces_per_signer) < 1:
            raise TransportError("concurrency, PUT response, and nonce caps must be >= 1")
        ctrl_to, xfer_to, max_xfer_to = _resolve_timeouts(
            socket_timeout_sec=socket_timeout_sec, control_timeout_sec=control_timeout_sec,
            transfer_timeout_sec=transfer_timeout_sec, max_transfer_timeout_sec=max_transfer_timeout_sec,
        )
        if (tls_certfile is None) != (tls_keyfile is None):
            raise TransportError("TLS requires both tls_certfile and tls_keyfile")
        if tls_client_cafile is not None and tls_certfile is None:
            raise TransportError("mTLS tls_client_cafile requires server tls_certfile and tls_keyfile")
        self.use_tls = tls_certfile is not None
        self.allow_insecure_http = _is_loopback_host(host) if allow_insecure_http is None else bool(allow_insecure_http)
        if not self.use_tls and not self.allow_insecure_http:
            raise TransportError(f"refusing plaintext HTTP bind on {host!r} without TLS (or explicit allow_insecure_http=True)")
        self._server_ssl_ctx: ssl.SSLContext | None = None
        self.server_cert_sha256: str | None = None
        self._client_ssl_ctx: ssl.SSLContext | None = None
        self._client_pin = _validate_cert_pin(pinned_cert_sha256)
        if self.use_tls:
            srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            srv_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            _load_verified_cert_chain(srv_ctx, tls_certfile, tls_keyfile)
            if tls_client_cafile is not None:
                srv_ctx.verify_mode = ssl.CERT_REQUIRED
                srv_ctx.load_verify_locations(cafile=str(tls_client_cafile))
            self._server_ssl_ctx = srv_ctx
            self.server_cert_sha256 = _pem_leaf_sha256(tls_certfile)
            if self._client_pin is None and tls_cafile is None:
                self._client_pin = self.server_cert_sha256
            self._client_ssl_ctx = _build_client_ssl_context(tls_cafile=tls_cafile, pinned_cert_sha256=self._client_pin)
        d_lim, m_lim, r_lim, tot_lim = _resolve_budget_limits(
            codec, len(self.slot_signers),
            max_content_length=max_content_length, max_delta_content_length=max_delta_content_length,
            max_model_content_length=max_model_content_length, max_round_buffered_bytes=max_round_buffered_bytes,
            max_total_buffered_bytes=max_total_buffered_bytes,
        )
        self.codec, self.coordinator_pubkey, self.host, self.requested_port = codec, coordinator_pubkey, host, port
        self.max_delta_content_length, self.max_model_content_length = d_lim, m_lim
        self.max_content_length = max(d_lim, m_lim) if max_content_length is None else int(max_content_length)
        self.max_total_buffered_bytes, self.max_round_buffered_bytes = tot_lim, r_lim
        self.max_put_response_bytes, self.max_concurrent_requests = int(max_put_response_bytes), int(max_concurrent_requests)
        self._conn_sem = threading.BoundedSemaphore(self.max_concurrent_requests)
        self.expected_k, self.shared_secret, self.max_buffered_rounds, self.max_slots_per_round, self.max_clock_skew_sec = expected_k, shared_secret, max_buffered_rounds, max_slots_per_round, max_clock_skew_sec
        self.control_timeout_sec, self.transfer_timeout_sec, self.max_transfer_timeout_sec = ctrl_to, xfer_to, max_xfer_to
        self.socket_timeout_sec = ctrl_to
        self.require_put_nonces = bool(require_put_nonces)
        self.max_nonces_per_signer = int(max_nonces_per_signer)
        self._max_global_nonces = max(16_384, self.max_nonces_per_signer * (len(self.allowed_signers) + 1))
        self._status_provider = status_provider
        self._lock = threading.Lock(); self._cond = threading.Condition(self._lock)
        self._inflight_bytes: int = 0; self._inflight_keys: set[tuple[str, int, int]] = set()
        self._deltas: OrderedDict[int, dict[int, VerifiedDeltaEnvelope]] = OrderedDict()
        self._models: OrderedDict[int, tuple[bytes, str, str, str]] = OrderedDict()
        self._seen_get_nonces: dict[str, OrderedDict[str, int]] = {}
        self._seen_put_nonces: dict[str, OrderedDict[str, int]] = {}
        self._pending_get_nonces: dict[str, set[str]] = {}
        self._pending_put_nonces: dict[str, set[str]] = {}
        self._metrics, self._server, self._thread = TransportMetrics(transport_name="SafetensorsHTTPTransport"), None, None

    @property
    def base_url(self) -> str:
        if self._server is None: raise TransportError("SafetensorsHTTPTransport server is not running")
        scheme = "https" if self.use_tls else "http"
        return f"{scheme}://{self._server.server_address[0]}:{self._server.server_address[1]}"

    def transfer_timeout_for_bytes(self, payload_bytes: int) -> float:
        return compute_transfer_timeout_sec(payload_bytes, transfer_timeout_sec=self.transfer_timeout_sec, max_transfer_timeout_sec=self.max_transfer_timeout_sec)

    def _auth_mac(self, method: str, path: str, a: str, b: str) -> str:
        assert self.shared_secret is not None; return hmac.new(self.shared_secret, f"{method}:{path}:{a}:{b}".encode("ascii"), hashlib.sha256).hexdigest()

    def _prune_signer_cache(self, cache: OrderedDict[str, int], cutoff: int) -> None:
        while cache and next(iter(cache.values())) < cutoff:
            cache.popitem(last=False)

    def _reserve_nonce(
        self, cache_map: dict[str, OrderedDict[str, int]], pending_map: dict[str, set[str]],
        signer: str, req_ts: int, nonce: str, label: str,
    ) -> str | None:
        now = int(time.time())
        if abs(now - req_ts) > self.max_clock_skew_sec or not (16 <= len(nonce) <= 64) or any(c not in "0123456789abcdef" for c in nonce):
            return f"invalid {label} timestamp or X-CK-Request-Nonce"
        cutoff = now - self.max_clock_skew_sec * 2
        s_cache = cache_map.setdefault(signer, OrderedDict())
        self._prune_signer_cache(s_cache, cutoff)
        s_pending = pending_map.setdefault(signer, set())
        if nonce in s_cache or nonce in s_pending:
            return f"replayed {label} request nonce rejected"
        if len(s_cache) + len(s_pending) >= self.max_nonces_per_signer:
            return f"{label} nonce replay cache saturated for signer"
        total = sum(len(c) for c in cache_map.values()) + sum(len(p) for p in pending_map.values())
        if total >= self._max_global_nonces:
            for c in cache_map.values():
                self._prune_signer_cache(c, cutoff)
            total = sum(len(c) for c in cache_map.values()) + sum(len(p) for p in pending_map.values())
            if total >= self._max_global_nonces:
                return f"{label} global nonce replay cache saturated"
        s_pending.add(nonce)
        return None

    def _commit_nonce(self, cache_map: dict[str, OrderedDict[str, int]], pending_map: dict[str, set[str]], signer: str, nonce: str) -> None:
        pending_map.get(signer, set()).discard(nonce)
        cache_map.setdefault(signer, OrderedDict())[nonce] = int(time.time())

    def _release_pending_nonce(self, pending_map: dict[str, set[str]], signer: str, nonce: str) -> None:
        pending_map.get(signer, set()).discard(nonce)

    def start(self) -> str:
        if self._server is not None: return self.base_url
        parent = self

        class _BoundedThreadingHTTPServer(http.server.ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True
            def process_request(self, request: Any, client_address: Any) -> None:
                if not parent._conn_sem.acquire(blocking=False):
                    try:
                        request.settimeout(0.2)
                        if parent._server_ssl_ctx is None:
                            request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 39\r\nConnection: close\r\n\r\nserver concurrent request limit reached")
                    except OSError:
                        pass
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except Exception:
                    parent._conn_sem.release()
                    raise
            def process_request_thread(self, request: Any, client_address: Any) -> None:
                conn = request
                try:
                    if parent._server_ssl_ctx is not None:
                        request.settimeout(max(0.05, parent.control_timeout_sec))
                        try:
                            conn = parent._server_ssl_ctx.wrap_socket(request, server_side=True)
                        except (ssl.SSLError, OSError, TimeoutError):
                            self.shutdown_request(request)
                            return
                    super().process_request_thread(conn, client_address)
                finally:
                    parent._conn_sem.release()

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def setup(self) -> None:
                self.request.settimeout(max(0.05, parent.control_timeout_sec))
                super().setup()
                self._raw_rfile = self.rfile
                self._req_start = time.monotonic()
                self._req_deadline = self._req_start + max(0.05, parent.control_timeout_sec)
            def handle_one_request(self) -> None:
                self._req_start = time.monotonic()
                self._req_deadline = self._req_start + max(0.05, parent.control_timeout_sec)
                self.rfile = _DeadlineLineReader(self._raw_rfile, self.connection, self._req_deadline)
                try:
                    super().handle_one_request()
                except _HeaderLimitError:
                    try: self._send(431, b"request headers exceed cap", close=True)
                    except (OSError, TimeoutError, ssl.SSLError): pass
                    self.close_connection = True
                except (TimeoutError, ssl.SSLError, BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
            def log_message(self, format: str, *args: Any) -> None: return
            def _send(self, code: int, body: bytes = b"", headers: Mapping[str, str] | None = None, *, close: bool = False, write_timeout_sec: float | None = None) -> None:
                if close: self.close_connection = True
                w_to = max(0.05, parent.control_timeout_sec if write_timeout_sec is None else float(write_timeout_sec))
                try: self.connection.settimeout(w_to)
                except OSError: pass
                self.send_response(code); self.send_header("Content-Length", str(len(body))); self.send_header("Content-Type", "application/octet-stream")
                if close: self.send_header("Connection", "close")
                for k, v in (headers or {}).items(): self.send_header(k, v)
                self.end_headers()
                if body: _write_exact_with_deadline(self.wfile, self.connection, body, w_to)
                if not close:
                    try: self.connection.settimeout(max(0.05, parent.control_timeout_sec))
                    except OSError: pass

            def _check_header_caps(self) -> bool:
                items = self.headers.items()
                if len(items) > MAX_HTTP_HEADERS or sum(len(k) + len(v) + 4 for k, v in items) > MAX_HTTP_HEADER_BYTES:
                    self._send(431, b"request headers exceed cap", close=True)
                    return False
                return True

            def _check_pre_body(self, route_max_cl: int) -> tuple[int, str, str, str, str, tuple[int, str] | None] | None:
                if not self._check_header_caps(): return None
                if self.headers.get("Transfer-Encoding") is not None: self._send(400, b"Transfer-Encoding disallowed", close=True); return None
                cl_all = self.headers.get_all("Content-Length") or []
                if len(cl_all) != 1 or not cl_all[0].strip().isdigit(): self._send(411, b"single numeric Content-Length required", close=True); return None
                cl = int(cl_all[0].strip())
                if cl <= 0 or cl > route_max_cl: self._send(400 if cl <= 0 else 413, f"invalid Content-Length {cl}".encode(), close=True); return None
                sha_h, b3_h = (self.headers.get("X-CK-SHA256") or "").strip().lower(), (self.headers.get("X-CK-BLAKE3") or "").strip().lower()
                if len(sha_h) != 64 or len(b3_h) != 64: self._send(400, b"missing 64-hex X-CK-SHA256 / X-CK-BLAKE3 headers", close=True); return None
                if parent.shared_secret is not None and not hmac.compare_digest((self.headers.get("X-CK-Auth") or "").strip().lower(), parent._auth_mac("PUT", self.path, sha_h, b3_h)):
                    self._send(403, b"invalid HMAC authentication header", close=True); return None
                signer, sig = (self.headers.get("X-CK-Signer") or "").strip(), (self.headers.get("X-CK-Signature") or "").strip()
                if not signer or not sig: self._send(401, b"Ed25519 X-CK-Signer and X-CK-Signature required", close=True); return None
                ts_s = (self.headers.get("X-CK-Request-Timestamp") or "").strip()
                nonce = (self.headers.get("X-CK-Request-Nonce") or "").strip().lower()
                put_nonce_pair: tuple[int, str] | None = None
                if ts_s or nonce or parent.require_put_nonces:
                    if not ts_s.isdigit() or len(ts_s) > 16 or not nonce:
                        self._send(401, b"X-CK-Request-Timestamp and X-CK-Request-Nonce required", close=True); return None
                    put_nonce_pair = (int(ts_s), nonce)
                return cl, sha_h, b3_h, signer, sig, put_nonce_pair

            def _read_and_commit_put(
                self, cl: int, exp_sha: str, exp_b3: str, signer: str, sig: str, preimage: bytes,
                inflight_key: tuple[str, int, int], pre_check_fn: Callable[[], str | None],
                protect_delta_round: int | None, protect_model_round: int | None,
                validate_fn: Callable[[bytes], None], commit_fn: Callable[[bytes, str, str, int], None],
                *, put_nonce_pair: tuple[int, str] | None = None, extra_sig_check: tuple[str, bytes] | None = None,
            ) -> None:
                try:
                    pk_raw = z32_decode(signer, 32)
                    ed25519_verify_strict(pk_raw, decode_canonical_ed25519_sig(sig), preimage)
                    if extra_sig_check is not None:
                        ed25519_verify_strict(pk_raw, decode_canonical_ed25519_sig(extra_sig_check[0]), extra_sig_check[1])
                except CryptoContractError:
                    self._send(403, b"invalid Ed25519 signature", close=True); return
                with parent._lock:
                    if inflight_key in parent._inflight_keys:
                        self._send(409, b"concurrent duplicate upload in progress", close=True); return
                    if err := pre_check_fn():
                        self._send(409, err.encode(), close=True); return
                    if protect_delta_round is not None:
                        cur_rb = sum(len(e.payload) for e in parent._deltas.get(protect_delta_round, {}).values())
                        if cur_rb + cl > parent.max_round_buffered_bytes:
                            self._send(413, b"round retained byte budget exceeded", close=True); return
                    if parent._inflight_bytes + cl > parent.max_total_buffered_bytes or parent._plan_eviction(cl, protect_delta_round=protect_delta_round, protect_model_round=protect_model_round, extra_reserved_bytes=parent._inflight_bytes) is None:
                        self._send(413, b"transport in-flight and retained byte budget exceeded", close=True); return
                    if put_nonce_pair is not None:
                        if n_err := parent._reserve_nonce(parent._seen_put_nonces, parent._pending_put_nonces, signer, put_nonce_pair[0], put_nonce_pair[1], "PUT"):
                            self._send(409, n_err.encode(), close=True); return
                    parent._inflight_keys.add(inflight_key)
                    parent._inflight_bytes += cl
                try:
                    body_deadline = self._req_start + parent.transfer_timeout_for_bytes(cl)
                    rem = body_deadline - time.monotonic()
                    if rem <= 0: self._send(408, b"request deadline exceeded", close=True); return
                    try: body = _read_exact_with_deadline(self._raw_rfile, self.connection, cl, rem)
                    except TimeoutError: self._send(408, b"request body read deadline exceeded", close=True); return
                    if len(body) != cl: self._send(400, b"truncated request body", close=True); return
                    act_sha, act_b3 = hashlib.sha256(body).hexdigest(), blake3.blake3(body).hexdigest()
                    if not (hmac.compare_digest(exp_sha, act_sha) and hmac.compare_digest(exp_b3, act_b3)): self._send(400, b"payload digest mismatch against signed headers"); return
                    try: validate_fn(body)
                    except (TransportError, ArtifactValidationError) as exc: self._send(422, str(exc).encode()); return
                    with parent._cond:
                        try: commit_fn(body, act_sha, act_b3, max(0, parent._inflight_bytes - cl))
                        except TransportError as exc:
                            code = 413 if "budget exceeded" in str(exc) else 409
                            self._send(code, str(exc).encode(), close=(code == 413)); return
                        if put_nonce_pair is not None:
                            parent._commit_nonce(parent._seen_put_nonces, parent._pending_put_nonces, signer, put_nonce_pair[1])
                        parent._cond.notify_all()
                    self._send(200, b"ok", {"X-CK-SHA256": act_sha, "X-CK-BLAKE3": act_b3})
                finally:
                    with parent._lock:
                        if put_nonce_pair is not None:
                            parent._release_pending_nonce(parent._pending_put_nonces, signer, put_nonce_pair[1])
                        parent._inflight_keys.discard(inflight_key)
                        parent._inflight_bytes = max(0, parent._inflight_bytes - cl)

            def do_PUT(self) -> None:
                parts = [p for p in self.path.split("/") if p]
                if len(parts) == 3 and parts[0] == "delta" and parts[1].isdigit() and len(parts[1]) <= 12 and parts[2].isdigit() and len(parts[2]) <= 6:
                    pre = self._check_pre_body(parent.max_delta_content_length)
                    if pre is None: return
                    cl, exp_sha, exp_b3, signer, sig, nonce_pair = pre
                    r_idx, slot = int(parts[1]), int(parts[2])
                    if slot >= parent.max_slots_per_round or parent.slot_signers.get(slot) != signer: self._send(403, b"signer not authorized for target slot_index", close=True); return
                    step_s, tok_s, mode = (self.headers.get("X-CK-Step") or "").strip(), (self.headers.get("X-CK-Tokens") or "").strip(), (self.headers.get("X-CK-Mode") or "sparse").strip()
                    if not step_s.isdigit() or len(step_s) > 12 or not tok_s.isdigit() or len(tok_s) > 18 or int(tok_s) <= 0 or mode not in {"sparse", "dense", "dense_bf16"}: self._send(400, b"valid X-CK-Step, positive X-CK-Tokens, and X-CK-Mode required", close=True); return
                    step_v, tok_v = int(step_s), int(tok_s)
                    preimage = (
                        _delta_preimage_v2(r_idx, slot, step_v, tok_v, mode, exp_sha, exp_b3, nonce_pair[0], nonce_pair[1])
                        if nonce_pair is not None
                        else _delta_preimage(r_idx, slot, step_v, tok_v, mode, exp_sha, exp_b3)
                    )
                    self._read_and_commit_put(
                        cl, exp_sha, exp_b3, signer, sig, preimage,
                        ("delta", r_idx, slot), lambda: parent._win.check_delta(r_idx, slot), r_idx, None,
                        lambda b: _validate_wire_payload(parent.codec, b, mode, parent.expected_k if mode == "sparse" else None),
                        lambda b, sh, b3, ex_res: parent._store_delta_bounded(VerifiedDeltaEnvelope(r_idx, slot, step_v, b, sh, b3, tok_v, mode, signer), extra_reserved_bytes=ex_res),
                        put_nonce_pair=nonce_pair,
                    ); return
                if len(parts) == 2 and parts[0] == "model" and parts[1].isdigit() and len(parts[1]) <= 12:
                    pre = self._check_pre_body(parent.max_model_content_length)
                    if pre is None: return
                    cl, exp_sha, exp_b3, signer, sig, nonce_pair = pre
                    r_idx = int(parts[1])
                    if signer != parent.coordinator_pubkey: self._send(403, b"only coordinator_pubkey may publish global model", close=True); return
                    if nonce_pair is not None:
                        model_sig = (self.headers.get("X-CK-Model-Signature") or "").strip()
                        if not model_sig:
                            self._send(401, b"X-CK-Model-Signature required with nonced model PUT", close=True); return
                        preimage = _model_put_preimage_v2(r_idx, exp_sha, exp_b3, nonce_pair[0], nonce_pair[1])
                        extra_check: tuple[str, bytes] | None = (model_sig, _model_put_preimage(r_idx, exp_sha, exp_b3))
                        stored_sig = model_sig
                    else:
                        preimage, extra_check, stored_sig = _model_put_preimage(r_idx, exp_sha, exp_b3), None, sig
                    self._read_and_commit_put(
                        cl, exp_sha, exp_b3, signer, sig, preimage,
                        ("model", r_idx, -1), lambda: parent._win.check_model(r_idx), None, r_idx,
                        validate_safetensors_bytes,
                        lambda b, sh, b3, ex_res: parent._store_model_bounded(r_idx, (b, sh, b3, stored_sig), extra_reserved_bytes=ex_res),
                        put_nonce_pair=nonce_pair, extra_sig_check=extra_check,
                    ); return
                self._send(404, b"unknown route", close=True)

            def do_GET(self) -> None:
                if not self._check_header_caps(): return
                parts = [p for p in self.path.split("/") if p]
                is_model = len(parts) == 2 and parts[0] == "model" and parts[1].isdigit() and len(parts[1]) <= 12
                is_status = len(parts) == 1 and parts[0] == "status"
                if not (is_model or is_status): self._send(404, b"unknown route", close=True); return
                signer, sig = (self.headers.get("X-CK-Signer") or "").strip(), (self.headers.get("X-CK-Signature") or "").strip()
                ts_s, nonce = (self.headers.get("X-CK-Request-Timestamp") or "").strip(), (self.headers.get("X-CK-Request-Nonce") or "").strip().lower()
                if not signer or not sig or not ts_s.isdigit() or len(ts_s) > 16 or not nonce: self._send(401, b"Ed25519 signer, signature, timestamp, and nonce required", close=True); return
                if signer not in (parent.allowed_signers | {parent.coordinator_pubkey}) or (parent.shared_secret is not None and not hmac.compare_digest((self.headers.get("X-CK-Auth") or "").strip().lower(), parent._auth_mac("GET", self.path, ts_s, nonce))):
                    self._send(403, b"unauthorized requester or invalid HMAC", close=True); return
                req_ts = int(ts_s)
                preimage = _model_get_preimage(int(parts[1]), req_ts, nonce) if is_model else _status_get_preimage(req_ts, nonce)
                try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig), preimage)
                except CryptoContractError: self._send(403, b"invalid Ed25519 GET signature", close=True); return
                with parent._lock:
                    if is_status:
                        if parent._status_provider is None:
                            self._send(404, b"status endpoint unavailable"); return
                        item = None
                    else:
                        item = parent._models.get(int(parts[1]))
                        if item is None:
                            self._send(404, b"model round not found"); return
                    if err := parent._reserve_nonce(parent._seen_get_nonces, parent._pending_get_nonces, signer, req_ts, nonce, "GET"):
                        self._send(409, err.encode(), close=True); return
                    parent._commit_nonce(parent._seen_get_nonces, parent._pending_get_nonces, signer, nonce)
                if is_status:
                    body, sha_h, b3_h, c_sig = parent._status_provider()
                    self._send(200, body, {"X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, "X-CK-Coordinator-Signer": parent.coordinator_pubkey, "X-CK-Coordinator-Signature": c_sig})
                    return
                assert item is not None
                body, sha_h, b3_h, c_sig = item
                model_hdrs = {"ETag": f'"{b3_h}"', "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, "X-CK-Coordinator-Signer": parent.coordinator_pubkey, "X-CK-Coordinator-Signature": c_sig}
                inm_b3 = (self.headers.get("If-None-Match") or "").strip().strip('"').strip().lower()
                if len(inm_b3) == 64 and hmac.compare_digest(inm_b3, b3_h):
                    self._send(304, b"", model_hdrs)
                    return
                self._send(200, body, model_hdrs, write_timeout_sec=parent.transfer_timeout_for_bytes(len(body)))

        self._server = _BoundedThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True); self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None: self._server.shutdown(); self._server.server_close(); self._server = None
        if self._thread is not None: self._thread.join(timeout=2.0); self._thread = None
    def __enter__(self) -> SafetensorsHTTPTransport: self.start(); return self
    def __exit__(self, *_: Any) -> None: self.stop()

    def _read_bounded_http_response(self, resp: http.client.HTTPResponse, sock: Any, path: str, method: str, deadline: float, max_bytes: int) -> bytes:
        return _read_bounded_http_response(resp, sock, path, method, deadline, max_bytes)

    def _put_signed(self, path: str, payload: bytes, headers_extra: Mapping[str, str], *, max_bytes: int | None = None, timeout_sec: float | None = None) -> tuple[str, str, float]:
        lim = self.max_content_length if max_bytes is None else max_bytes
        if len(payload) > lim: raise TransportError(f"payload {len(payload)} B exceeds limit {lim}")
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(payload)), "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, **headers_extra}
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("PUT", path, sha_h, b3_h)
        eff_timeout = self.transfer_timeout_for_bytes(len(payload)) if timeout_sec is None else max(0.05, _validate_timeout_value("timeout_sec", timeout_sec))
        elapsed = _http_put_raw(self.base_url, path, payload, headers, timeout_sec=eff_timeout, connect_timeout_sec=min(self.control_timeout_sec, eff_timeout), max_resp_bytes=self.max_put_response_bytes, ssl_ctx=self._client_ssl_ctx, pinned_cert_sha256=self._client_pin, allow_insecure_http=not self.use_tls)
        with self._lock: self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed
        return sha_h, b3_h, elapsed

    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt:
        if tokens_processed <= 0: raise TransportError("tokens_processed must be > 0")
        _validate_wire_payload(self.codec, payload, wire_mode, expected_k if expected_k is not None else (self.expected_k if wire_mode == "sparse" else None))
        sha_h, b3_h, pk_z32 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest(), z32_encode(ed25519_pubkey_from_seed(signer_seed_32b))
        hdrs: dict[str, str] = {"X-CK-Step": str(step), "X-CK-Tokens": str(tokens_processed), "X-CK-Mode": wire_mode, "X-CK-Signer": pk_z32}
        if self.require_put_nonces:
            req_ts, nonce = int(time.time()), secrets.token_hex(16)
            hdrs["X-CK-Request-Timestamp"], hdrs["X-CK-Request-Nonce"] = str(req_ts), nonce
            hdrs["X-CK-Signature"] = b64url_encode_nopad(ed25519_sign(signer_seed_32b, _delta_preimage_v2(round_idx, slot_index, step, tokens_processed, wire_mode, sha_h, b3_h, req_ts, nonce)))
        else:
            hdrs["X-CK-Signature"] = b64url_encode_nopad(ed25519_sign(signer_seed_32b, _delta_preimage(round_idx, slot_index, step, tokens_processed, wire_mode, sha_h, b3_h)))
        _, _, elapsed = self._put_signed(f"/delta/{round_idx}/{slot_index}", payload, hdrs, max_bytes=self.max_delta_content_length)
        return TransportReceipt(round_idx, slot_index, step, tokens_processed, len(payload), sha_h, b3_h, elapsed)

    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0, finalize: bool = True) -> dict[int, VerifiedDeltaEnvelope]:
        exp_set = set(expected_slots)
        if min_workers < 1 or len(exp_set) < min_workers: raise TransportError(f"invalid quorum request: expected_slots={len(exp_set)} < min_workers={min_workers}")
        deadline = time.monotonic() + timeout_sec
        with self._cond:
            while True:
                bucket = self._deltas.get(round_idx, {}); found, rem = {s: bucket[s] for s in sorted(exp_set) if s in bucket}, deadline - time.monotonic()
                if (len(found) == len(exp_set) or rem <= 0) and len(found) >= min_workers:
                    self._win.stage_round(round_idx)
                    if finalize:
                        self._win.commit_round(round_idx)
                        for stale_r in [r for r in self._deltas if r <= self._win.high_water_round]:
                            self._deltas.pop(stale_r, None)
                        self._metrics.rounds_completed += 1
                    return found
                if rem <= 0: raise TransportError(f"round {round_idx} quorum failed: {len(found)} < min_workers={min_workers}")
                self._cond.wait(timeout=min(rem, 0.05))

    def commit_round(self, round_idx: int) -> None:
        with self._cond:
            if round_idx in self._win.finalized_rounds:
                return
            self._win.commit_round(round_idx)
            for stale_r in [r for r in self._deltas if r <= self._win.high_water_round]:
                self._deltas.pop(stale_r, None)
            self._metrics.rounds_completed += 1

    def abort_round(self, round_idx: int) -> None:
        with self._cond:
            self._win.abort_round(round_idx)
            self._deltas.pop(round_idx, None)
            self._models.pop(round_idx, None)

    def publish_local_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str:
        """Coordinator-local authenticated model publish into the server buffer without self-HTTP loopback."""
        if z32_encode(ed25519_pubkey_from_seed(coordinator_seed_32b)) != self.coordinator_pubkey:
            raise TransportError("only coordinator_pubkey may publish global model")
        if len(payload) > self.max_model_content_length:
            raise TransportError(f"model payload {len(payload)} B exceeds max_model_content_length {self.max_model_content_length}")
        try: validate_safetensors_bytes(payload)
        except ArtifactValidationError as exc: raise TransportError(f"refused non-safetensors model broadcast: {exc}") from exc
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        sig_b64 = b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage(round_idx, sha_h, b3_h)))
        with self._cond:
            self._store_model_bounded(round_idx, (payload, sha_h, b3_h, sig_b64), extra_reserved_bytes=self._inflight_bytes)
            self._metrics.bytes_sent += len(payload)
            self._cond.notify_all()
        return b3_h

    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str:
        try: validate_safetensors_bytes(payload)
        except ArtifactValidationError as exc: raise TransportError(f"refused non-safetensors model broadcast: {exc}") from exc
        sha_h, b3_h, pk_z32 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest(), z32_encode(ed25519_pubkey_from_seed(coordinator_seed_32b))
        model_sig = b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage(round_idx, sha_h, b3_h)))
        hdrs: dict[str, str] = {"X-CK-Signer": pk_z32}
        if self.require_put_nonces:
            req_ts, nonce = int(time.time()), secrets.token_hex(16)
            hdrs["X-CK-Request-Timestamp"], hdrs["X-CK-Request-Nonce"] = str(req_ts), nonce
            hdrs["X-CK-Model-Signature"] = model_sig
            hdrs["X-CK-Signature"] = b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage_v2(round_idx, sha_h, b3_h, req_ts, nonce)))
        else:
            hdrs["X-CK-Signature"] = model_sig
        return self._put_signed(f"/model/{round_idx}", payload, hdrs, max_bytes=self.max_model_content_length)[1]

    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes, timeout_sec: float | None = None) -> bytes:
        res = self.fetch_global_model_if_changed(round_idx, requester_seed_32b=requester_seed_32b, known_blake3=None, timeout_sec=timeout_sec)
        assert res is not None; return res

    def fetch_global_model_if_changed(self, round_idx: int, *, requester_seed_32b: bytes, known_blake3: str | None = None, timeout_sec: float | None = None) -> bytes | None:
        kb3 = _validate_hex64("known_blake3", known_blake3) if known_blake3 is not None else None
        path, req_ts, nonce, pk_z32 = f"/model/{round_idx}", int(time.time()), secrets.token_hex(16), z32_encode(ed25519_pubkey_from_seed(requester_seed_32b))
        headers = {"X-CK-Signer": pk_z32, "X-CK-Signature": b64url_encode_nopad(ed25519_sign(requester_seed_32b, _model_get_preimage(round_idx, req_ts, nonce))), "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce}
        if kb3 is not None: headers["If-None-Match"] = f'"{kb3}"'
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("GET", path, str(req_ts), nonce)
        conn_to, eff_to, body_fn = (min(self.control_timeout_sec, self.transfer_timeout_for_bytes(0)), min(self.control_timeout_sec, self.transfer_timeout_for_bytes(0)), self.transfer_timeout_for_bytes) if timeout_sec is None else (None, max(0.05, _validate_timeout_value("timeout_sec", timeout_sec)), None)
        status, body, resp_hdrs, elapsed = _http_get_status_raw(self.base_url, path, headers, timeout_sec=eff_to, connect_timeout_sec=conn_to, body_timeout_fn=body_fn, max_ok_bytes=self.max_model_content_length, max_err_bytes=self.max_put_response_bytes, ssl_ctx=self._client_ssl_ctx, pinned_cert_sha256=self._client_pin, allow_insecure_http=not self.use_tls, allow_not_modified=(kb3 is not None))
        if status == 304:
            assert kb3 is not None; _verify_signed_model_not_modified(round_idx, kb3, resp_hdrs, self.coordinator_pubkey)
            with self._lock: self._metrics.comm_sec += elapsed
            return None
        _verify_signed_model_response(round_idx, body, resp_hdrs, self.coordinator_pubkey)
        with self._lock: self._metrics.bytes_received += len(body); self._metrics.comm_sec += elapsed
        return body

    def record_compute_and_recovery(self, compute_sec: float = 0.0, recovery_sec: float | None = None) -> None:
        with self._lock:
            self._metrics.compute_sec += max(0.0, compute_sec)
            if recovery_sec is not None: self._metrics.recovery_latencies_sec.append(max(0.0, recovery_sec))
    def metrics_snapshot(self) -> TransportMetrics:
        with self._lock: return TransportMetrics(self._metrics.transport_name, self._metrics.bytes_sent, self._metrics.bytes_received, self._metrics.compute_sec, self._metrics.comm_sec, self._metrics.rounds_completed, list(self._metrics.recovery_latencies_sec))


class SafetensorsHTTPClient:
    """Standalone remote worker client for multi-host authenticated HTTPS/TLS safetensors exchange.

    Holds only the worker's own Ed25519 signing seed and the coordinator's public key; never receives
    or stores the coordinator's private signing key.
    """
    def __init__(
        self, *, base_url: str, codec: SparseLoCoCodec, coordinator_pubkey: str,
        signer_seed_32b: bytes, slot_index: int | None = None,
        tls_cafile: Path | str | None = None, pinned_cert_sha256: str | None = None,
        tls_client_certfile: Path | str | None = None, tls_client_keyfile: Path | str | None = None,
        allow_insecure_http: bool = False, shared_secret: bytes | None = None,
        socket_timeout_sec: float | None = None, control_timeout_sec: float | None = None,
        transfer_timeout_sec: float | None = None, max_transfer_timeout_sec: float | None = None,
        expected_k: int | None = None,
        max_delta_content_length: int | None = None, max_model_content_length: int | None = None,
        max_put_response_bytes: int = DEFAULT_MAX_PUT_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(coordinator_pubkey, str) or not PUBKY_ID_RE.match(coordinator_pubkey):
            raise TransportError("valid coordinator_pubkey required")
        if not isinstance(signer_seed_32b, (bytes, bytearray)) or len(signer_seed_32b) != 32:
            raise TransportError("worker signer_seed_32b must be exactly 32 bytes")
        parsed = urllib.parse.urlparse(base_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            raise TransportError(f"invalid coordinator base_url: {base_url!r}")
        if scheme == "http" and not allow_insecure_http:
            raise TransportError("SafetensorsHTTPClient requires https:// unless allow_insecure_http=True is explicitly set")
        if slot_index is not None and (isinstance(slot_index, bool) or not isinstance(slot_index, int) or slot_index < 0):
            raise TransportError("slot_index must be a non-negative integer")
        ctrl_to, xfer_to, max_xfer_to = _resolve_timeouts(
            socket_timeout_sec=socket_timeout_sec, control_timeout_sec=control_timeout_sec,
            transfer_timeout_sec=transfer_timeout_sec, max_transfer_timeout_sec=max_transfer_timeout_sec,
        )
        d_lim, m_lim, _, _ = _resolve_budget_limits(codec, 1, max_content_length=None, max_delta_content_length=max_delta_content_length, max_model_content_length=max_model_content_length, max_round_buffered_bytes=None, max_total_buffered_bytes=None)
        self.base_url, self.codec, self.coordinator_pubkey, self._signer_seed = base_url.rstrip("/"), codec, coordinator_pubkey, bytes(signer_seed_32b)
        self.signer_pubkey, self.slot_index, self.allow_insecure_http = z32_encode(ed25519_pubkey_from_seed(self._signer_seed)), slot_index, bool(allow_insecure_http)
        self.shared_secret, self.expected_k = shared_secret, expected_k
        self.control_timeout_sec, self.transfer_timeout_sec, self.max_transfer_timeout_sec = ctrl_to, xfer_to, max_xfer_to
        self.socket_timeout_sec = ctrl_to
        self.max_delta_content_length, self.max_model_content_length, self.max_put_response_bytes = d_lim, m_lim, int(max_put_response_bytes)
        self._pinned_cert_sha256 = _validate_cert_pin(pinned_cert_sha256)
        self._ssl_ctx = _build_client_ssl_context(tls_cafile=tls_cafile, pinned_cert_sha256=self._pinned_cert_sha256, tls_client_certfile=tls_client_certfile, tls_client_keyfile=tls_client_keyfile) if scheme == "https" else None
        self._lock, self._metrics = threading.Lock(), TransportMetrics(transport_name="SafetensorsHTTPClient")

    def transfer_timeout_for_bytes(self, payload_bytes: int) -> float:
        return compute_transfer_timeout_sec(payload_bytes, transfer_timeout_sec=self.transfer_timeout_sec, max_transfer_timeout_sec=self.max_transfer_timeout_sec)

    def _auth_mac(self, method: str, path: str, a: str, b: str) -> str:
        assert self.shared_secret is not None
        return hmac.new(self.shared_secret, f"{method}:{path}:{a}:{b}".encode("ascii"), hashlib.sha256).hexdigest()

    def _open_conn(self, timeout: float) -> http.client.HTTPConnection:
        return _open_http_connection(self.base_url, timeout=timeout, ssl_ctx=self._ssl_ctx, pinned_cert_sha256=self._pinned_cert_sha256, allow_insecure_http=self.allow_insecure_http)

    def send_delta(self, round_idx: int, slot_index: int | None, payload: bytes, *, step: int, tokens_processed: int, wire_mode: str = "sparse", expected_k: int | None = None, signer_seed_32b: bytes | None = None, timeout_sec: float | None = None) -> TransportReceipt:
        target_slot = self.slot_index if slot_index is None else slot_index
        if target_slot is None or target_slot < 0: raise TransportError("valid non-negative slot_index required")
        if tokens_processed <= 0: raise TransportError("tokens_processed must be > 0")
        if len(payload) > self.max_delta_content_length: raise TransportError(f"delta payload {len(payload)} B exceeds limit {self.max_delta_content_length}")
        _validate_wire_payload(self.codec, payload, wire_mode, expected_k if expected_k is not None else (self.expected_k if wire_mode == "sparse" else None))
        seed = self._signer_seed if signer_seed_32b is None else bytes(signer_seed_32b)
        pk_z32 = z32_encode(ed25519_pubkey_from_seed(seed))
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        req_ts, nonce, path = int(time.time()), secrets.token_hex(16), f"/delta/{round_idx}/{target_slot}"
        headers = {
            "Content-Type": "application/octet-stream", "Content-Length": str(len(payload)),
            "X-CK-SHA256": sha_h, "X-CK-BLAKE3": b3_h, "X-CK-Step": str(step), "X-CK-Tokens": str(tokens_processed),
            "X-CK-Mode": wire_mode, "X-CK-Signer": pk_z32, "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce,
            "X-CK-Signature": b64url_encode_nopad(ed25519_sign(seed, _delta_preimage_v2(round_idx, target_slot, step, tokens_processed, wire_mode, sha_h, b3_h, req_ts, nonce))),
        }
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("PUT", path, sha_h, b3_h)
        eff_timeout = self.transfer_timeout_for_bytes(len(payload)) if timeout_sec is None else max(0.05, _validate_timeout_value("timeout_sec", timeout_sec))
        elapsed = _http_put_raw(self.base_url, path, payload, headers, timeout_sec=eff_timeout, connect_timeout_sec=min(self.control_timeout_sec, eff_timeout), max_resp_bytes=self.max_put_response_bytes, ssl_ctx=self._ssl_ctx, pinned_cert_sha256=self._pinned_cert_sha256, allow_insecure_http=self.allow_insecure_http)
        with self._lock: self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed; self._metrics.rounds_completed += 1
        return TransportReceipt(round_idx, target_slot, step, tokens_processed, len(payload), sha_h, b3_h, elapsed)

    def _signed_get_with_status(self, path: str, preimage: bytes, *, req_ts: int, nonce: str, max_bytes: int, requester_seed_32b: bytes | None = None, timeout_sec: float | None = None, extra_headers: Mapping[str, str] | None = None, connect_timeout_sec: float | None = None, body_timeout_fn: Callable[[int], float] | None = None, allow_not_modified: bool = False) -> tuple[int, bytes, dict[str, str], float]:
        seed = self._signer_seed if requester_seed_32b is None else bytes(requester_seed_32b)
        headers = {"X-CK-Signer": z32_encode(ed25519_pubkey_from_seed(seed)), "X-CK-Signature": b64url_encode_nopad(ed25519_sign(seed, preimage)), "X-CK-Request-Timestamp": str(req_ts), "X-CK-Request-Nonce": nonce}
        if extra_headers: headers.update(extra_headers)
        if self.shared_secret is not None: headers["X-CK-Auth"] = self._auth_mac("GET", path, str(req_ts), nonce)
        eff_timeout = self.control_timeout_sec if timeout_sec is None else max(0.05, _validate_timeout_value("timeout_sec", timeout_sec))
        return _http_get_status_raw(self.base_url, path, headers, timeout_sec=eff_timeout, max_ok_bytes=max_bytes, max_err_bytes=self.max_put_response_bytes, ssl_ctx=self._ssl_ctx, pinned_cert_sha256=self._pinned_cert_sha256, allow_insecure_http=self.allow_insecure_http, connect_timeout_sec=connect_timeout_sec, body_timeout_fn=body_timeout_fn, allow_not_modified=allow_not_modified)

    def _signed_get(self, path: str, preimage: bytes, *, req_ts: int, nonce: str, max_bytes: int, requester_seed_32b: bytes | None = None, timeout_sec: float | None = None) -> tuple[bytes, dict[str, str], float]:
        return self._signed_get_with_status(path, preimage, req_ts=req_ts, nonce=nonce, max_bytes=max_bytes, requester_seed_32b=requester_seed_32b, timeout_sec=timeout_sec)[1:]

    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes | None = None, timeout_sec: float | None = None) -> bytes:
        res = self.fetch_global_model_if_changed(round_idx, known_blake3=None, requester_seed_32b=requester_seed_32b, timeout_sec=timeout_sec)
        assert res is not None; return res

    def fetch_global_model_if_changed(self, round_idx: int, *, known_blake3: str | None = None, requester_seed_32b: bytes | None = None, timeout_sec: float | None = None) -> bytes | None:
        kb3 = _validate_hex64("known_blake3", known_blake3) if known_blake3 is not None else None
        req_ts, nonce = int(time.time()), secrets.token_hex(16)
        conn_to, eff_to, body_fn = (min(self.control_timeout_sec, self.transfer_timeout_for_bytes(0)), min(self.control_timeout_sec, self.transfer_timeout_for_bytes(0)), self.transfer_timeout_for_bytes) if timeout_sec is None else (None, max(0.05, _validate_timeout_value("timeout_sec", timeout_sec)), None)
        status, body, hdrs, elapsed = self._signed_get_with_status(f"/model/{round_idx}", _model_get_preimage(round_idx, req_ts, nonce), req_ts=req_ts, nonce=nonce, max_bytes=self.max_model_content_length, requester_seed_32b=requester_seed_32b, timeout_sec=eff_to, extra_headers=({"If-None-Match": f'"{kb3}"'} if kb3 is not None else None), connect_timeout_sec=conn_to, body_timeout_fn=body_fn, allow_not_modified=(kb3 is not None))
        if status == 304:
            assert kb3 is not None; _verify_signed_model_not_modified(round_idx, kb3, hdrs, self.coordinator_pubkey)
            with self._lock: self._metrics.comm_sec += elapsed
            return None
        _verify_signed_model_response(round_idx, body, hdrs, self.coordinator_pubkey)
        with self._lock: self._metrics.bytes_received += len(body); self._metrics.comm_sec += elapsed
        return body

    def fetch_status(self, *, requester_seed_32b: bytes | None = None, timeout_sec: float | None = None) -> dict[str, Any]:
        req_ts, nonce = int(time.time()), secrets.token_hex(16)
        body, hdrs, elapsed = self._signed_get("/status", _status_get_preimage(req_ts, nonce), req_ts=req_ts, nonce=nonce, max_bytes=self.max_put_response_bytes, requester_seed_32b=requester_seed_32b, timeout_sec=timeout_sec)
        exp_sha, exp_b3 = (hdrs.get("x-ck-sha256") or "").strip().lower(), (hdrs.get("x-ck-blake3") or "").strip().lower()
        c_signer, c_sig = (hdrs.get("x-ck-coordinator-signer") or "").strip(), (hdrs.get("x-ck-coordinator-signature") or "").strip()
        act_sha, act_b3 = hashlib.sha256(body).hexdigest(), blake3.blake3(body).hexdigest()
        if not (hmac.compare_digest(exp_sha, act_sha) and hmac.compare_digest(exp_b3, act_b3)) or c_signer != self.coordinator_pubkey:
            raise TransportError("coordinator status failed digest or signer verification")
        try:
            ed25519_verify_strict(z32_decode(self.coordinator_pubkey, 32), decode_canonical_ed25519_sig(c_sig), _status_resp_preimage(act_sha, act_b3))
            doc = loads_strict_ijson(body)
        except Exception as exc: raise TransportError(f"coordinator status failed signature or JSON check: {exc}") from exc
        if not isinstance(doc, dict): raise TransportError("coordinator status payload must be a JSON object")
        with self._lock: self._metrics.bytes_received += len(body); self._metrics.comm_sec += elapsed
        return doc

    def metrics_snapshot(self) -> TransportMetrics:
        with self._lock: return TransportMetrics(self._metrics.transport_name, self._metrics.bytes_sent, self._metrics.bytes_received, self._metrics.compute_sec, self._metrics.comm_sec, self._metrics.rounds_completed, list(self._metrics.recovery_latencies_sec))


def evaluate_bakeoff_kill_gates(metrics: TransportMetrics, *, total_inner_steps: int, install_ok: bool = True, bf16_ok: bool = True, windows_supported: bool = True, uses_pickle_or_torch_load: bool = False, sparseloco_mode: bool = True, state_corrupted: bool = False, rejoin_ok: bool = True) -> BakeoffVerdict:
    util, max_rec = metrics.step_utilization, metrics.max_recovery_latency_sec()
    kills = [k for cond, k in ((not install_ok or not bf16_ok, "K1_install_or_bf16_bitrot"), (not windows_supported, "K2_platform_exclusion"), (uses_pickle_or_torch_load, "K3_serialization_purity_violation"), (util < 0.75, "K4_goodput_utilization_below_75pct"), (max_rec > (60.0 if sparseloco_mode else 240.0) or state_corrupted or not rejoin_ok, "K5_recovery_failure")) if cond]
    return BakeoffVerdict(metrics.transport_name, not kills, tuple(kills), util, metrics.bytes_per_step(total_inner_steps), max_rec)


class HivemindTransportAdapter(_BudgetStoreMixin, OuterTransport):
    """Real hivemind 1.1.12 (MIT) DHT adapter using zero-pickle signed CKHM1 envelopes (live_dht=False is an offline shim)."""
    def __init__(self, *, codec: SparseLoCoCodec, slot_signers: Mapping[int, str], coordinator_pubkey: str, expected_k: int | None = None, live_dht: bool = True, platform_override: str | None = None, max_buffered_rounds: int = 4, max_slots_per_round: int = 16, max_content_length: int | None = None, max_delta_content_length: int | None = None, max_model_content_length: int | None = None, max_round_buffered_bytes: int | None = None, max_total_buffered_bytes: int | None = None, initial_peers: Sequence[str] = (), dht_host_maddrs: Sequence[str] = (), key_prefix: str = "ck-diloco-v1", dht_expiration_sec: float = 600.0, dht_factory: Callable[..., Any] | None = None) -> None:
        self.slot_signers = _validate_slot_signers(slot_signers, coordinator_pubkey)
        self.allowed_signers, self._win = frozenset(self.slot_signers.values()), _RoundWindowState(max_buffered_rounds, max_slots_per_round)
        d_lim, m_lim, r_lim, tot_lim = _resolve_budget_limits(
            codec, len(self.slot_signers),
            max_content_length=max_content_length, max_delta_content_length=max_delta_content_length,
            max_model_content_length=max_model_content_length, max_round_buffered_bytes=max_round_buffered_bytes,
            max_total_buffered_bytes=max_total_buffered_bytes,
        )
        self.max_delta_content_length, self.max_model_content_length = d_lim, m_lim
        self.max_round_buffered_bytes, self.max_total_buffered_bytes = r_lim, tot_lim
        self.codec, self.coordinator_pubkey, self.expected_k, self.live_dht, self.platform, self.max_buffered_rounds, self.max_slots_per_round, self.initial_peers, self.dht_host_maddrs, self.key_prefix, self.dht_expiration_sec, self._dht_factory, self._dht = codec, coordinator_pubkey, expected_k, live_dht, platform_override or sys.platform, max_buffered_rounds, max_slots_per_round, tuple(initial_peers), tuple(dht_host_maddrs), key_prefix, dht_expiration_sec, dht_factory, None
        try: import hivemind; self._hivemind_mod, self.install_ok = hivemind, True  # type: ignore[import-not-found]
        except ImportError: self._hivemind_mod, self.install_ok = None, False
        self._lock = threading.Lock()
        self._metrics, self._deltas, self._models = TransportMetrics(transport_name="HivemindTransportAdapter(1.1.12-MIT)"), OrderedDict(), OrderedDict()

    @property
    def is_available(self) -> bool: return (self.install_ok or self._dht_factory is not None) and self.platform != "win32"

    def _require_dht(self) -> Any:
        if not self.live_dht: return None
        if not self.is_available: raise TransportError("live hivemind 1.1.12 DHT unavailable or unsupported on platform (K1/K2)")
        with self._lock:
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
        with self._lock:
            dht, self._dht = self._dht, None
        if dht is not None and callable(getattr(dht, "shutdown", None)):
            dht.shutdown()
    def __enter__(self) -> HivemindTransportAdapter:
        if self.live_dht: self._require_dht()
        return self
    def __exit__(self, *_: Any) -> None: self.close()

    def evaluate_kill_gates(self, *, total_inner_steps: int, bf16_ok: bool = True, sparseloco_mode: bool = False, state_corrupted: bool = False, rejoin_ok: bool = True) -> BakeoffVerdict:
        return evaluate_bakeoff_kill_gates(self.metrics_snapshot(), total_inner_steps=total_inner_steps, install_ok=self.install_ok, bf16_ok=bf16_ok, windows_supported=False, uses_pickle_or_torch_load=False, sparseloco_mode=sparseloco_mode, state_corrupted=state_corrupted, rejoin_ok=rejoin_ok)

    def send_delta(self, round_idx: int, slot_index: int, payload: bytes, *, step: int, tokens_processed: int, signer_seed_32b: bytes, wire_mode: str = "sparse", expected_k: int | None = None) -> TransportReceipt:
        dht, pk_z32 = self._require_dht(), z32_encode(ed25519_pubkey_from_seed(signer_seed_32b))
        if self.slot_signers.get(slot_index) != pk_z32: raise TransportError(f"signer {pk_z32!r} not authorized for slot {slot_index}")
        if tokens_processed <= 0: raise TransportError("tokens_processed must be > 0")
        if len(payload) > self.max_delta_content_length: raise TransportError(f"delta payload {len(payload)} B exceeds max_delta_content_length {self.max_delta_content_length}")
        with self._lock:
            if err := self._win.check_delta(round_idx, slot_index): raise TransportError(err)
        _validate_wire_payload(self.codec, payload, wire_mode, expected_k if expected_k is not None else (self.expected_k if wire_mode == "sparse" else None))
        sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        sig_b64 = b64url_encode_nopad(ed25519_sign(signer_seed_32b, _delta_preimage(round_idx, slot_index, step, tokens_processed, wire_mode, sha_h, b3_h)))
        t0 = time.monotonic()
        if self.live_dht:
            self._dht_store(dht, f"{self.key_prefix}:delta:{round_idx}", _pack_ckhm_envelope({"kind": "delta", "round": round_idx, "slot": slot_index, "step": step, "tokens": tokens_processed, "mode": wire_mode, "sha256": sha_h, "blake3": b3_h, "signer": pk_z32, "sig": sig_b64}, payload), subkey=str(slot_index))
            with self._lock:
                if err := self._win.check_delta(round_idx, slot_index): raise TransportError(err)
                self._win.record_delta(round_idx, slot_index)
                elapsed = time.monotonic() - t0; self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed
        else:
            with self._lock:
                self._store_delta_bounded(VerifiedDeltaEnvelope(round_idx, slot_index, step, payload, sha_h, b3_h, tokens_processed, wire_mode, pk_z32))
                elapsed = time.monotonic() - t0; self._metrics.bytes_sent += len(payload); self._metrics.comm_sec += elapsed
        return TransportReceipt(round_idx, slot_index, step, tokens_processed, len(payload), sha_h, b3_h, elapsed)

    def _decode_dht_delta(self, round_idx: int, slot: int, raw_val: Any) -> VerifiedDeltaEnvelope:
        hdr, payload = _unpack_ckhm_envelope(getattr(raw_val, "value", raw_val), max_bytes=self.max_delta_content_length + 65_536)
        signer, sig_b64, step_v, tok_v, mode = str(hdr.get("signer") or ""), str(hdr.get("sig") or ""), hdr.get("step"), hdr.get("tokens"), str(hdr.get("mode") or "")
        act_sha, act_b3 = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        if hdr.get("kind") != "delta" or hdr.get("round") != round_idx or hdr.get("slot") != slot or self.slot_signers.get(slot) != signer or not isinstance(step_v, int) or isinstance(step_v, bool) or step_v < 0 or not isinstance(tok_v, int) or isinstance(tok_v, bool) or tok_v <= 0 or mode not in {"sparse", "dense", "dense_bf16"} or not (hmac.compare_digest(str(hdr.get("sha256") or ""), act_sha) and hmac.compare_digest(str(hdr.get("blake3") or ""), act_b3)):
            raise TransportError("CKHM1 delta header, signer, metadata, or digest invalid")
        try: ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig_b64), _delta_preimage(round_idx, slot, step_v, tok_v, mode, act_sha, act_b3))
        except CryptoContractError as exc: raise TransportError(f"CKHM1 delta Ed25519 signature invalid: {exc}") from exc
        _validate_wire_payload(self.codec, payload, mode, self.expected_k if mode == "sparse" else None)
        return VerifiedDeltaEnvelope(round_idx, slot, step_v, payload, act_sha, act_b3, tok_v, mode, signer)

    def collect_round_deltas(self, round_idx: int, expected_slots: Sequence[int], *, min_workers: int = 3, timeout_sec: float = 60.0, finalize: bool = True) -> dict[int, VerifiedDeltaEnvelope]:
        dht, exp_set = self._require_dht(), set(expected_slots)
        if min_workers < 1 or len(exp_set) < min_workers: raise TransportError("invalid min_workers quorum")
        if not self.live_dht:
            with self._lock:
                bucket = self._deltas.get(round_idx, {}); found = {s: bucket[s] for s in sorted(exp_set) if s in bucket}
                if len(found) < min_workers: raise TransportError(f"hivemind round {round_idx} quorum missed ({len(found)} < {min_workers})")
                self._win.stage_round(round_idx)
                if finalize:
                    self._win.commit_round(round_idx)
                    for stale_r in [r for r in self._deltas if r <= self._win.high_water_round]:
                        self._deltas.pop(stale_r, None)
                    self._metrics.rounds_completed += 1
                return found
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
                with self._lock:
                    self._win.stage_round(round_idx)
                    if finalize:
                        self._win.commit_round(round_idx)
                        for stale_r in [r for r in self._deltas if r <= self._win.high_water_round]: self._deltas.pop(stale_r, None)
                        self._metrics.rounds_completed += 1
                    self._metrics.bytes_received += sum(len(e.payload) for e in found.values())
                return found
            if rem <= 0: raise TransportError(f"hivemind live DHT round {round_idx} quorum missed ({len(found)} < {min_workers})")
            time.sleep(min(rem, 0.02))

    def commit_round(self, round_idx: int) -> None:
        with self._lock:
            if round_idx in self._win.finalized_rounds:
                return
            self._win.commit_round(round_idx)
            for stale_r in [r for r in self._deltas if r <= self._win.high_water_round]:
                self._deltas.pop(stale_r, None)
            self._metrics.rounds_completed += 1

    def abort_round(self, round_idx: int) -> None:
        with self._lock:
            self._win.abort_round(round_idx)
            self._deltas.pop(round_idx, None)
            self._models.pop(round_idx, None)

    def broadcast_global_model(self, round_idx: int, payload: bytes, *, coordinator_seed_32b: bytes) -> str:
        dht = self._require_dht()
        if z32_encode(ed25519_pubkey_from_seed(coordinator_seed_32b)) != self.coordinator_pubkey: raise TransportError("only coordinator_pubkey may broadcast global model")
        if len(payload) > self.max_model_content_length: raise TransportError(f"model payload {len(payload)} B exceeds max_model_content_length {self.max_model_content_length}")
        with self._lock:
            if err := self._win.check_model(round_idx): raise TransportError(err)
        validate_safetensors_bytes(payload); sha_h, b3_h = hashlib.sha256(payload).hexdigest(), blake3.blake3(payload).hexdigest()
        sig_b64 = b64url_encode_nopad(ed25519_sign(coordinator_seed_32b, _model_put_preimage(round_idx, sha_h, b3_h)))
        if self.live_dht:
            self._dht_store(dht, f"{self.key_prefix}:model:{round_idx}", _pack_ckhm_envelope({"kind": "model", "round": round_idx, "sha256": sha_h, "blake3": b3_h, "signer": self.coordinator_pubkey, "sig": sig_b64}, payload))
            with self._lock:
                if err := self._win.check_model(round_idx): raise TransportError(err)
                self._win.record_model(round_idx)
                self._metrics.bytes_sent += len(payload)
        else:
            with self._lock:
                self._store_model_bounded(round_idx, (payload, sha_h, b3_h, sig_b64))
                self._metrics.bytes_sent += len(payload)
        return b3_h

    def fetch_global_model(self, round_idx: int, *, requester_seed_32b: bytes) -> bytes:
        dht = self._require_dht()
        if z32_encode(ed25519_pubkey_from_seed(requester_seed_32b)) not in (self.allowed_signers | {self.coordinator_pubkey}): raise TransportError("unauthorized model requester")
        if self.live_dht:
            try: res = dht.get(f"{self.key_prefix}:model:{round_idx}", latest=True)
            except Exception as exc: raise TransportError(f"hivemind DHT.get failed for model round {round_idx}: {exc}") from exc
            if res is None: raise TransportError(f"hivemind live DHT model round {round_idx} missing")
            hdr, raw = _unpack_ckhm_envelope(getattr(res, "value", res), max_bytes=self.max_model_content_length + 65_536)
            sha_h, b3_h, sig_b64 = str(hdr.get("sha256") or ""), str(hdr.get("blake3") or ""), str(hdr.get("sig") or "")
            if hdr.get("kind") != "model" or hdr.get("round") != round_idx or hdr.get("signer") != self.coordinator_pubkey or not (hmac.compare_digest(sha_h, hashlib.sha256(raw).hexdigest()) and hmac.compare_digest(b3_h, blake3.blake3(raw).hexdigest())):
                raise TransportError("CKHM1 model header, signer, or digest mismatch")
        else:
            with self._lock:
                if round_idx not in self._models: raise TransportError(f"hivemind model round {round_idx} missing")
                raw, sha_h, b3_h, sig_b64 = self._models[round_idx]
        try: ed25519_verify_strict(z32_decode(self.coordinator_pubkey, 32), decode_canonical_ed25519_sig(sig_b64), _model_put_preimage(round_idx, sha_h, b3_h)); validate_safetensors_bytes(raw)
        except (CryptoContractError, ArtifactValidationError) as exc: raise TransportError(f"hivemind model failed signature or safetensors verification: {exc}") from exc
        with self._lock:
            self._metrics.bytes_received += len(raw)
        return raw

    def metrics_snapshot(self) -> TransportMetrics:
        with self._lock:
            return TransportMetrics(self._metrics.transport_name, self._metrics.bytes_sent, self._metrics.bytes_received, self._metrics.compute_sec, self._metrics.comm_sec, self._metrics.rounds_completed, list(self._metrics.recovery_latencies_sec))
