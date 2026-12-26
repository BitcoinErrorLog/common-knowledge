# SPDX-License-Identifier: Apache-2.0
"""Four-slot continuation parity verifier (ck parity), pinned DNS-safe BEP 19 Range/206/ETag & BEP 52 peer verification, & honest ReproductionAttestation."""

from __future__ import annotations

import hashlib, http.client, ipaddress, json, math, re, socket, ssl, struct, subprocess, sys, threading, time, urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.constants import A_V4_NEG_MIN_SHIFT
from ck_core.crypto import record_canonical_blake3
from ck_core.jcs import loads_strict_ijson
from ck_core.paths import build_attestation_path, compute_bundle_merkle_blake3, day_bucket, validate_relative_path
from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves
from ck_diloco.checkpoint import (
    DEFAULT_MAX_CKPT_FILE_BYTES, DEFAULT_MAX_TENSOR_BYTES, RING1_CHECKPOINT_ROLES,
    CheckpointError, StreamingBep52Hasher, _verify_authenticated_dataset_manifest,
    derive_transitive_license_closure, load_and_verify_checkpoint,
    stream_file_digests_nofollow, validate_cyclonedx_sbom_bytes,
)
from ck_diloco.records import assert_no_symlink_components, bencode, build_bep52_v2_info_dict, crockford_encode_timestamp_id, pubkey_z32_from_seed, sign_public_record, validate_against_v1_schema, verify_public_record_strict
from ck_diloco.runner import ChurnSchedule, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner
from ck_diloco.transport import _read_exact_with_deadline

REQUIRED_CHECKPOINT_ROLES: frozenset[str] = frozenset({"model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals", "data_stream_cursor", "rng_state", "source_file", "sbom_cyclonedx", "license_text", "attribution_notice", "records_bundle"})
_LAST_ATTESTATION_US = 0
_ORIG_GETADDRINFO = socket.getaddrinfo
_MAX_DNS_INFLIGHT = 8
_DEFAULT_DNS_TIMEOUT_SEC = 15.0
_DNS_INFLIGHT_SEM = threading.BoundedSemaphore(_MAX_DNS_INFLIGHT)
_DNS_HELPER_CODE = "import json,socket,sys; print(json.dumps([a[4][0] for a in socket.getaddrinfo(sys.argv[1], int(sys.argv[2]), 0, socket.SOCK_STREAM)]))"
_HEX64_LOWER_RE = re.compile(r"\A[0-9a-f]{64}\Z")
DEFAULT_BEP19_RANGE_CHUNK_BYTES = 256 * 1024
DEFAULT_MIN_TRANSFER_MBPS: float = 10.0
DEFAULT_TRANSFER_STARTUP_GRACE_SEC: float = 15.0
DEFAULT_MIN_TRANSFER_DEADLINE_SEC: float = 30.0


class ParityError(ValueError):
    """Raised when ck parity configuration or mandatory preconditions fail closed."""


def compute_transfer_deadline_sec(
    manifest: Mapping[str, Any],
    *,
    transfer_timeout_sec: float | None = None,
    min_transfer_mbps: float = DEFAULT_MIN_TRANSFER_MBPS,
    startup_grace_sec: float = DEFAULT_TRANSFER_STARTUP_GRACE_SEC,
    min_deadline_sec: float = DEFAULT_MIN_TRANSFER_DEADLINE_SEC,
) -> float:
    """Compute a size-aware per-source transfer deadline from manifest bytes or an explicit caller cap."""
    if transfer_timeout_sec is not None:
        if isinstance(transfer_timeout_sec, bool) or not isinstance(transfer_timeout_sec, (int, float)) or not math.isfinite(float(transfer_timeout_sec)) or float(transfer_timeout_sec) <= 0.0:
            raise ParityError(f"transfer_timeout_sec must be a positive finite number, got {transfer_timeout_sec!r}")
        return float(transfer_timeout_sec)
    if isinstance(min_transfer_mbps, bool) or not isinstance(min_transfer_mbps, (int, float)) or not math.isfinite(float(min_transfer_mbps)) or float(min_transfer_mbps) <= 0.0:
        raise ParityError(f"min_transfer_mbps must be a positive finite number, got {min_transfer_mbps!r}")
    if isinstance(startup_grace_sec, bool) or not isinstance(startup_grace_sec, (int, float)) or not math.isfinite(float(startup_grace_sec)) or float(startup_grace_sec) < 0.0:
        raise ParityError(f"startup_grace_sec must be a non-negative finite number, got {startup_grace_sec!r}")
    if isinstance(min_deadline_sec, bool) or not isinstance(min_deadline_sec, (int, float)) or not math.isfinite(float(min_deadline_sec)) or float(min_deadline_sec) <= 0.0:
        raise ParityError(f"min_deadline_sec must be a positive finite number, got {min_deadline_sec!r}")
    files = manifest.get("files")
    expected_total_bytes = 0
    if isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
        for entry in files:
            if isinstance(entry, Mapping):
                blen = entry.get("byte_length")
                if isinstance(blen, int) and not isinstance(blen, bool) and blen > 0:
                    expected_total_bytes += blen
    min_bytes_per_sec = (float(min_transfer_mbps) * 1_000_000.0) / 8.0
    return max(float(min_deadline_sec), float(startup_grace_sec) + (expected_total_bytes / min_bytes_per_sec))


@dataclass(frozen=True)
class ParityProfileBounds:
    name: str; step1_rel: float; step1_abs: float; mean_rel: float; mean_abs: float; max_rel: float; max_abs: float
    lr_rel_tol: float = 1e-6; spike_max_above_ema: float = 0.05; first_step_max_above_pre_sync: float = 0.35; neg_control_min_shift: float = A_V4_NEG_MIN_SHIFT


PARITY_PROFILES: dict[str, ParityProfileBounds] = {
    "same_arch_deterministic": ParityProfileBounds("same_arch_deterministic", 1e-5, 5e-5, 1e-4, 5e-4, 5e-4, 2e-3),
    "heterogeneous_accel": ParityProfileBounds("heterogeneous_accel", 2e-3, 1e-2, 5e-3, 2e-2, 1e-2, 4e-2),
}


def compute_loss_deltas(loss_resumed: float, loss_ref: float) -> tuple[float, float]:
    abs_d = abs(loss_resumed - loss_ref); return abs_d / max(abs(loss_ref), 1e-8), abs_d


def _next_unique_micros(requested: int | None) -> int:
    global _LAST_ATTESTATION_US
    ts = int(requested) if requested is not None else (time.time_ns() // 1_000)
    if requested is None: ts = _LAST_ATTESTATION_US = max(ts, _LAST_ATTESTATION_US + 1)
    return ts


def _classify_ckpt_error(exc: CheckpointError) -> str:
    low = str(exc).lower()
    if any(t in low for t in ("unauthorized", "publisher", "delegation", "trust anchor")): return "unauthorized_publisher"
    if "pickle" in low or "banned" in low: return "pickle_detected"
    return "missing_state_role" if ("missing" in low or "slot" in low) else ("schema_invalid" if "schema" in low else "hash_mismatch")


def _extract_records_bundle_context(
    manifest: Mapping[str, Any],
    loaded_raw: Mapping[str, bytes],
    *,
    dataset_manifests: Sequence[Mapping[str, Any]] = (),
    experiment_record: Mapping[str, Any] | None = None,
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    exp_uri, exp_b3 = str(manifest.get("experiment_uri") or ""), str(manifest.get("experiment_record_blake3") or "")
    exp_rec: Mapping[str, Any] | None = experiment_record
    bundled_ds: dict[str, tuple[str, Mapping[str, Any]]] = {}
    rb_entry = next((f for f in manifest.get("files", []) if isinstance(f, Mapping) and f.get("role") == "records_bundle"), None)
    if rb_entry is not None and rb_entry.get("relative_path") in loaded_raw:
        for line in loaded_raw[str(rb_entry["relative_path"])].splitlines():
            if not line.strip():
                continue
            rec = loads_strict_ijson(line)
            if not isinstance(rec, dict):
                raise CheckpointError("non-object line in records_bundle.jsonl")
            sv = rec.get("schema_version")
            sig = rec.get("signature")
            uri = f"pubky://{rec['author_pubkey']}{sig['canonical_storage_path']}" if isinstance(rec.get("author_pubkey"), str) and isinstance(sig, Mapping) and isinstance(sig.get("canonical_storage_path"), str) else None
            if sv == "common-knowledge.experiment.v1" and uri == exp_uri and record_canonical_blake3(rec) == exp_b3:
                if exp_rec is None:
                    exp_rec = rec
            elif sv == "common-knowledge.dataset.v1":
                ds_uri, ds_b3 = _verify_authenticated_dataset_manifest(rec)
                if ds_uri in bundled_ds and bundled_ds[ds_uri][0] != ds_b3:
                    raise CheckpointError(f"conflicting DatasetManifest URI in records_bundle.jsonl: {ds_uri!r}")
                bundled_ds[ds_uri] = (ds_b3, rec)
    if exp_rec is None:
        raise CheckpointError(f"ExperimentRecord {exp_uri!r} missing from records_bundle.jsonl and context")
    exp_sig = exp_rec.get("signature")
    exp_rec_uri = f"pubky://{exp_rec['author_pubkey']}{exp_sig['canonical_storage_path']}" if isinstance(exp_rec.get("author_pubkey"), str) and isinstance(exp_sig, Mapping) and isinstance(exp_sig.get("canonical_storage_path"), str) else None
    if exp_rec_uri != exp_uri or verify_public_record_strict(exp_rec) != exp_b3:
        raise CheckpointError("ExperimentRecord URI or signature digest disagrees with CheckpointManifest")
    dref = exp_rec.get("dataset_manifest_ref")
    if not isinstance(dref, Mapping) or not isinstance(dref.get("manifest_uri"), str) or not isinstance(dref.get("record_blake3"), str):
        raise CheckpointError("ExperimentRecord missing dataset_manifest_ref")
    if str(dref["record_blake3"]) != str(manifest.get("dataset_manifest_blake3") or ""):
        raise CheckpointError("ExperimentRecord dataset_manifest_ref.record_blake3 disagrees with CheckpointManifest")

    ext_ds: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for ds in dataset_manifests:
        ds_uri, ds_b3 = _verify_authenticated_dataset_manifest(ds)
        if ds_uri in bundled_ds and bundled_ds[ds_uri][0] != ds_b3:
            raise CheckpointError(f"external DatasetManifest {ds_uri!r} conflicts with bundled record")
        if ds_uri in ext_ds and ext_ds[ds_uri][0] != ds_b3:
            raise CheckpointError(f"conflicting duplicate external DatasetManifest URI: {ds_uri!r}")
        ext_ds[ds_uri] = (ds_b3, ds)
    pool = {**bundled_ds, **ext_ds}

    resolved: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    cur_ref: tuple[str, str, str | None] | None = (str(dref["manifest_uri"]), str(dref["record_blake3"]), dref.get("dataset_urn"))
    while cur_ref is not None:
        r_uri, r_b3, r_urn = cur_ref
        if r_uri in seen:
            raise CheckpointError(f"cyclic parent_dataset_uri chain at {r_uri!r}")
        seen.add(r_uri)
        hit = pool.get(r_uri)
        if hit is None or hit[0] != r_b3:
            raise CheckpointError(f"authenticated DatasetManifest {r_uri!r} ({r_b3!r}) missing or digest mismatch")
        if r_urn is not None and hit[1].get("dataset_urn") != r_urn:
            raise CheckpointError(f"DatasetManifest {r_uri!r} dataset_urn mismatch")
        resolved.append(hit[1])
        p_uri, p_b3 = hit[1].get("parent_dataset_uri"), hit[1].get("parent_dataset_blake3")
        cur_ref = (str(p_uri), str(p_b3), None) if (p_uri and p_b3) else None
    extra_ext = set(ext_ds.keys()) - seen
    if extra_ext:
        raise CheckpointError(f"unreferenced or substituted external DatasetManifest(s): {sorted(extra_ext)!r}")
    return exp_rec, resolved


def _verify_spdx_and_sbom(
    manifest: Mapping[str, Any],
    loaded_raw: Mapping[str, bytes],
    *,
    dataset_manifests: Sequence[Mapping[str, Any]] = (),
    experiment_record: Mapping[str, Any] | None = None,
) -> tuple[bool, bool]:
    sbom_ok = False
    sbom_entry = next((f for f in manifest.get("files", []) if isinstance(f, Mapping) and f.get("role") == "sbom_cyclonedx"), None)
    tlc = manifest.get("transitive_license_closure")
    if not isinstance(tlc, Mapping) or sbom_entry is None or sbom_entry.get("relative_path") not in loaded_raw:
        return False, False
    sbom_raw = loaded_raw[str(sbom_entry["relative_path"])]
    if blake3.blake3(sbom_raw).hexdigest() != tlc.get("sbom_blake3"):
        return False, False
    try:
        validate_cyclonedx_sbom_bytes(sbom_raw)
        sbom_ok = True
    except CheckpointError:
        return False, False
    try:
        evaluate_spdx_no_denied_leaves(str(manifest["license_spdx"]), category="first_party")
        exp_rec, all_ds = _extract_records_bundle_context(
            manifest, loaded_raw, dataset_manifests=dataset_manifests, experiment_record=experiment_record,
        )
        derived = derive_transitive_license_closure(
            sbom_raw,
            dataset_manifests=all_ds,
            experiment_record=exp_rec,
            file_entries=manifest.get("files", ()),
        )
        tlc_exact = (
            set(tlc.keys()) == set(derived.keys())
            and tlc["first_party_spdx"] == derived["first_party_spdx"]
            and tlc["third_party_code_spdx_set"] == derived["third_party_code_spdx_set"]
            and tlc["dataset_and_base_weights_spdx_set"] == derived["dataset_and_base_weights_spdx_set"]
            and tlc["sbom_blake3"] == derived["sbom_blake3"]
        )
        return bool(tlc_exact), sbom_ok
    except (CheckpointError, SpdxError, KeyError, TypeError, ValueError):
        return False, sbom_ok


def _resolve_host_subprocess(host: str, port: int, timeout: float) -> list[str]:
    if timeout <= 0:
        raise TimeoutError(f"DNS deadline already expired for {host!r}")
    port_i = int(port)
    if not (1 <= port_i <= 65_535):
        raise ValueError(f"invalid TCP port for DNS resolution: {port!r}")
    t_start = time.monotonic()
    if not _DNS_INFLIGHT_SEM.acquire(timeout=timeout):
        raise TimeoutError(f"DNS resolver concurrency limit ({_MAX_DNS_INFLIGHT}) saturated for {host!r}")
    try:
        rem = timeout - (time.monotonic() - t_start)
        if rem <= 0:
            raise TimeoutError(f"DNS deadline expired waiting for resolver slot for {host!r}")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _DNS_HELPER_CODE, host, str(port_i)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            try:
                out, err = proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                proc.wait()
                raise TimeoutError(f"DNS resolution timed out for {host!r}") from exc
            if proc.returncode != 0:
                raise OSError(f"DNS resolution failed for {host!r}: {(err or '').strip()}")
            addrs = json.loads(out)
            if not isinstance(addrs, list) or not all(isinstance(a, str) for a in addrs):
                raise ValueError(f"malformed DNS helper response for {host!r}")
            return addrs
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        _DNS_INFLIGHT_SEM.release()


def _resolve_and_pin_host(host: str, port: int, *, scheme: str, allow_loopback: bool, deadline: float | None = None) -> str:
    try:
        ip_lit = ipaddress.ip_address(host)
    except ValueError:
        ip_lit = None
    if ip_lit is not None:
        if not (allow_loopback and ip_lit.is_loopback) and (scheme == "http" or not ip_lit.is_global or ip_lit.is_multicast):
            raise ValueError(f"IP {ip_lit} blocked by SSRF policy")
        return str(ip_lit)
    rem = (deadline - time.monotonic()) if deadline is not None else _DEFAULT_DNS_TIMEOUT_SEC
    if rem <= 0:
        raise TimeoutError("deadline exceeded before DNS resolution")
    if socket.getaddrinfo is _ORIG_GETADDRINFO:
        addrs = _resolve_host_subprocess(host, port, rem)
    else:
        infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        addrs = [sockaddr[0] for _, _, _, _, sockaddr in infos]
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("deadline exceeded after DNS resolution")
    if not addrs:
        raise ValueError("hostname failed DNS resolution")
    pinned: str | None = None
    for addr in addrs:
        ip = ipaddress.ip_address(addr)
        if not (allow_loopback and ip.is_loopback) and (scheme == "http" or not ip.is_global or ip.is_multicast):
            raise ValueError(f"IP {ip} blocked by SSRF policy")
        if pinned is None:
            pinned = str(ip)
    assert pinned is not None
    return pinned


def _check_mirror_url_safe(url: str, *, allow_loopback_http: bool, deadline: float | None = None) -> tuple[str, str, int, str, str]:
    parsed = urllib.parse.urlparse(url); scheme = parsed.scheme.lower()
    if parsed.username or parsed.password or not parsed.hostname or scheme not in {"https", "http"} or (scheme == "http" and not allow_loopback_http):
        raise ValueError(f"disallowed mirror URL: {url!r}")
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, parsed.hostname, port, _resolve_and_pin_host(parsed.hostname, port, scheme=scheme, allow_loopback=allow_loopback_http, deadline=deadline), parsed.path or "/"


class _PinnedHTTPConn(http.client.HTTPConnection):
    def __init__(self, pinned_ip: str, orig_host: str, port: int, timeout: float) -> None:
        super().__init__(orig_host, port=port, timeout=timeout); self._pinned_ip, self._orig_host = pinned_ip, orig_host
    def connect(self) -> None: self.sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)


class _PinnedHTTPSConn(http.client.HTTPSConnection):
    def __init__(self, pinned_ip: str, orig_host: str, port: int, timeout: float) -> None:
        super().__init__(orig_host, port=port, timeout=timeout, context=ssl.create_default_context()); self._pinned_ip, self._orig_host = pinned_ip, orig_host
    def connect(self) -> None:
        self.sock = self._context.wrap_socket(socket.create_connection((self._pinned_ip, self.port), self.timeout), server_hostname=self._orig_host)


def _verify_https_mirror(mirror_url: str, manifest: Mapping[str, Any], *, allow_loopback_http: bool, timeout_sec: float, range_chunk_bytes: int = DEFAULT_BEP19_RANGE_CHUNK_BYTES) -> tuple[bool, int]:
    """Verify BEP 19 mirror over single-DNS pinned socket using Range/206, Content-Range, strong ETag, and full digests."""
    conn: http.client.HTTPConnection | None = None
    try:
        if timeout_sec <= 0 or range_chunk_bytes <= 0 or range_chunk_bytes > DEFAULT_MAX_TENSOR_BYTES:
            return False, 0
        deadline = time.monotonic() + timeout_sec
        scheme, orig_host, port, pinned_ip, raw_path = _check_mirror_url_safe(mirror_url, allow_loopback_http=allow_loopback_http, deadline=deadline)
        files = manifest.get("files")
        if not isinstance(files, list) or not files: return False, 0
        bt_loc = next((l for l in manifest.get("bundle_locators", []) if isinstance(l, Mapping) and l.get("scheme") == "btih-v2"), None)
        piece_len, tname = (int(bt_loc["piece_length"]) if bt_loc and "piece_length" in bt_loc else 262_144), (str(bt_loc["torrent_name"]) if bt_loc and "torrent_name" in bt_loc else "")
        base_path = raw_path.rstrip("/") + ("/" if not tname or raw_path.rstrip("/").endswith(f"/{tname}") else f"/{tname}/")
        host_hdr = orig_host if port == (443 if scheme == "https" else 80) else f"{orig_host}:{port}"
        rem = deadline - time.monotonic()
        if rem <= 0: return False, 0
        conn = (_PinnedHTTPSConn if scheme == "https" else _PinnedHTTPConn)(pinned_ip, orig_host, port, min(timeout_sec, rem))
        verified_entries, total_bytes = [], 0
        for entry in files:
            rel, exp_len = str(entry["relative_path"]), int(entry["byte_length"]); validate_relative_path(rel, safe_only=True)
            hasher, file_etag, start = StreamingBep52Hasher(piece_len), None, 0
            while start < exp_len:
                if (rem := deadline - time.monotonic()) <= 0: return False, 0
                conn.timeout = rem
                if conn.sock is not None:
                    conn.sock.settimeout(rem)
                end = min(exp_len - 1, start + range_chunk_bytes - 1)
                conn.request("GET", f"{base_path}{rel}", headers={"Host": host_hdr, "Range": f"bytes={start}-{end}"})
                resp = conn.getresponse()
                cr, etag = (resp.getheader("Content-Range") or "").strip(), (resp.getheader("ETag") or "").strip()
                if resp.status != 206 or cr != f"bytes {start}-{end}/{exp_len}" or len(etag) < 2 or not (etag.startswith('"') and etag.endswith('"')) or (file_etag is not None and etag != file_etag):
                    return False, 0
                file_etag, need = etag, end - start + 1
                chunk = _read_exact_with_deadline(resp, conn.sock, need, min(rem, timeout_sec))
                if len(chunk) != need: return False, 0
                hasher.update(chunk); start = end + 1
            dig = hasher.digests()
            if any(dig[k] != entry[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")): return False, 0
            total_bytes += int(dig["byte_length"]); verified_entries.append(dict(entry))
        return (compute_bundle_merkle_blake3(verified_entries) == manifest["bundle_merkle_blake3"], total_bytes)
    except (OSError, ValueError, KeyError, http.client.HTTPException, ssl.SSLError): return False, 0
    finally:
        if conn is not None: conn.close()


def _sendall_with_deadline(sock: socket.socket, data: bytes, deadline: float) -> None:
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise TimeoutError("deadline exceeded before socket send")
    sock.settimeout(rem)
    sock.sendall(data)


def _recv_exact_sock(sock: socket.socket, n: int, deadline: float) -> bytes:
    chunks, rem = [], n
    while rem > 0:
        if (left := deadline - time.monotonic()) <= 0: raise TimeoutError("BEP 52 peer transfer exceeded wall-clock deadline")
        sock.settimeout(left)
        if not (c := sock.recv(min(rem, 65_536))): break
        chunks.append(c); rem -= len(c)
    return b"".join(chunks)


_MAX_BT_MSG_BYTES = 65_552
_MAX_BT_CTRL_MSGS = 4_096


def _recv_bt_msg(sock: socket.socket, deadline: float) -> tuple[int | None, bytes]:
    len_b = _recv_exact_sock(sock, 4, deadline)
    if len(len_b) != 4:
        raise OSError("truncated BT message length")
    mlen = struct.unpack(">I", len_b)[0]
    if mlen == 0:
        return None, b""
    if mlen > _MAX_BT_MSG_BYTES:
        raise ValueError(f"BT wire message exceeds {_MAX_BT_MSG_BYTES} bytes: {mlen}")
    payload = _recv_exact_sock(sock, mlen, deadline)
    if len(payload) != mlen:
        raise OSError("truncated BT message payload")
    return payload[0], payload[1:]


def _verify_bep52_via_libtorrent(
    pinned_ip: str, port: int, manifest: Mapping[str, Any], files: Sequence[Mapping[str, Any]],
    ih: str, tname: str, piece_len: int, is_multi: bool, deadline: float,
) -> tuple[bool, int]:
    """Optional libtorrent BEP 52 v2 verifier with DHT/LSD/UPnP/NAT-PMP disabled (fails closed when libtorrent absent)."""
    try:
        import libtorrent as lt  # type: ignore[import-not-found]
    except ImportError:
        return False, 0
    import tempfile
    try:
        info_obj, act_ih = build_bep52_v2_info_dict(
            tname, [(str(e["relative_path"]), int(e["byte_length"]), str(e["pieces_root"])) for e in files],
            piece_len, is_multi_file=is_multi,
        )
        if act_ih != ih:
            return False, 0
        ti = lt.torrent_info(bencode({b"info": info_obj}))
        with tempfile.TemporaryDirectory(prefix="ck-bep52-") as tmp_dir:
            ses = lt.session({
                "enable_dht": False, "enable_lsd": False, "enable_upnp": False,
                "enable_natpmp": False, "listen_interfaces": "127.0.0.1:0",
            })
            h = ses.add_torrent({"ti": ti, "save_path": tmp_dir})
            h.connect_peer((pinned_ip, port))
            while not h.status().is_seeding:
                if time.monotonic() >= deadline:
                    return False, 0
                time.sleep(0.05)
            root = Path(tmp_dir) / tname if is_multi else Path(tmp_dir)
            verified_entries, total_bytes = [], 0
            for entry in files:
                rel = str(entry["relative_path"]); validate_relative_path(rel, safe_only=True)
                dig = stream_file_digests_nofollow(
                    root / rel,
                    max_bytes=DEFAULT_MAX_TENSOR_BYTES if entry.get("format") == "safetensors" else DEFAULT_MAX_CKPT_FILE_BYTES,
                    piece_length=piece_len,
                )
                if any(dig[k] != entry[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")):
                    return False, 0
                total_bytes += int(dig["byte_length"])
                verified_entries.append(dict(entry))
            return compute_bundle_merkle_blake3(verified_entries) == manifest["bundle_merkle_blake3"], total_bytes
    except Exception:
        return False, 0


def _verify_bep52_bt_wire_peer(
    pinned_ip: str, port: int, manifest: Mapping[str, Any], files: Sequence[Mapping[str, Any]],
    ih: str, tname: str, piece_len: int, is_multi: bool, deadline: float,
) -> tuple[bool, int]:
    """Verify standard BEP 52 BitTorrent v2 TCP peer (68B handshake, Interested/Unchoke, Request/Piece, full SHA-256 Merkle + btih_v2)."""
    sock: socket.socket | None = None
    try:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False, 0
        if piece_len < 16_384 or (piece_len & (piece_len - 1)) != 0:
            return False, 0
        sock = socket.create_connection((pinned_ip, port), timeout=rem)
        ih_trunc = bytes.fromhex(ih)[:20]
        # Standard 68-byte BT handshake: BEP 10 (byte 5: 0x10) + BEP 6 Fast (0x04) + BEP 52 v2 (0x10), DHT bit (0x01) = 0.
        hs = b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x14" + ih_trunc + b"-CK0100-000000000000"
        _sendall_with_deadline(sock, hs, deadline)
        peer_hs = _recv_exact_sock(sock, 68, deadline)
        # BEP 52 v2-only seeders (e.g., libtorrent 2.0.10) do not set reserved[7] & 0x10
        # on direct v2 infohash handshakes; enforce protocol header + truncated SHA-256 v2 infohash.
        if len(peer_hs) != 68 or peer_hs[:20] != b"\x13BitTorrent protocol" or peer_hs[28:48] != ih_trunc:
            return False, 0
        _sendall_with_deadline(sock, struct.pack(">IB", 1, 2), deadline)  # Interested
        unchoked, ctrl_seen = False, 0
        while not unchoked:
            if ctrl_seen >= _MAX_BT_CTRL_MSGS:
                return False, 0
            mid, _ = _recv_bt_msg(sock, deadline)
            ctrl_seen += 1
            if mid == 1:
                unchoked = True
            elif mid == 0:
                unchoked = False
            elif mid in (15, 16):  # HaveNone / RejectRequest
                return False, 0

        # BEP 52 aligns every non-empty file to a fresh piece boundary in nested file-tree UTF-8 order.
        ordered = sorted(files, key=lambda e: tuple(seg.encode("utf-8") for seg in str(e["relative_path"]).split("/")))
        verified_entries, total_bytes, p_cursor = [], 0, 0
        for entry in ordered:
            rel, exp_len = str(entry["relative_path"]), int(entry["byte_length"])
            if exp_len < 0:
                return False, 0
            validate_relative_path(rel, safe_only=True)
            hasher, off = StreamingBep52Hasher(piece_len), 0
            while off < exp_len:
                p_idx = p_cursor + (off // piece_len)
                p_off = off % piece_len
                blk_len = min(16_384, exp_len - off, piece_len - p_off)
                _sendall_with_deadline(sock, struct.pack(">IBIII", 13, 6, p_idx, p_off, blk_len), deadline)
                got_blk: bytes | None = None
                while got_blk is None:
                    mid, body = _recv_bt_msg(sock, deadline)
                    if mid in (0, 15, 16):
                        return False, 0
                    if mid == 7 and len(body) >= 8:
                        rx_idx, rx_off = struct.unpack(">II", body[:8])
                        if rx_idx == p_idx and rx_off == p_off:
                            blk = body[8:]
                            if len(blk) != blk_len:
                                return False, 0
                            got_blk = blk
                            continue
                    ctrl_seen += 1
                    if ctrl_seen > _MAX_BT_CTRL_MSGS:
                        return False, 0
                hasher.update(got_blk)
                off += blk_len
            if exp_len > 0:
                p_cursor += (exp_len + piece_len - 1) // piece_len
            dig = hasher.digests()
            if any(dig[k] != entry[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")):
                return False, 0
            total_bytes += int(dig["byte_length"])
            verified_entries.append(dict(entry))
        if compute_bundle_merkle_blake3(verified_entries) != manifest["bundle_merkle_blake3"]:
            return False, 0
        _, act_ih = build_bep52_v2_info_dict(
            tname, [(e["relative_path"], int(e["byte_length"]), e["pieces_root"]) for e in verified_entries],
            piece_len, is_multi_file=is_multi,
        )
        return (act_ih == ih, total_bytes)
    except (OSError, ValueError, KeyError, struct.error):
        return False, 0
    finally:
        if sock is not None:
            sock.close()


def _verify_bep52_peer(peer_addr: str, manifest: Mapping[str, Any], *, allow_loopback: bool, timeout_sec: float) -> tuple[bool, int]:
    """Verify real standard BEP 52 BitTorrent v2 wire exchange ONLY (no custom ASCII/JSON shortcuts)."""
    if timeout_sec <= 0:
        return False, 0
    deadline = time.monotonic() + timeout_sec
    try:
        parsed = urllib.parse.urlparse(peer_addr if "://" in peer_addr else f"bt://{peer_addr}")
        if not parsed.hostname or not parsed.port:
            return False, 0
        port = int(parsed.port)
        pinned_ip = _resolve_and_pin_host(parsed.hostname, port, scheme="bt", allow_loopback=allow_loopback, deadline=deadline)
        files = manifest.get("files")
        bt_loc = next((l for l in manifest.get("bundle_locators", []) if isinstance(l, Mapping) and l.get("scheme") == "btih-v2"), None)
        if not isinstance(files, list) or not files or not isinstance(bt_loc, Mapping):
            return False, 0
        ih = str(bt_loc.get("infohash_v2") or "")
        tname = str(bt_loc.get("torrent_name") or "")
        piece_len = int(bt_loc.get("piece_length", 262_144))
        magnet = str(bt_loc.get("magnet_uri") or "")
        is_multi = bool(bt_loc.get("is_multi_file", True))
        if not _HEX64_LOWER_RE.match(ih) or not tname or f"urn:btmh:1220{ih}" not in magnet:
            return False, 0
        if piece_len < 16_384 or (piece_len & (piece_len - 1)) != 0:
            return False, 0
        _, expected_ih = build_bep52_v2_info_dict(
            tname, [(str(e["relative_path"]), int(e["byte_length"]), str(e["pieces_root"])) for e in files],
            piece_len, is_multi_file=is_multi,
        )
        if expected_ih != ih:
            return False, 0
    except (OSError, ValueError, KeyError, TypeError):
        return False, 0
    return _verify_bep52_bt_wire_peer(pinned_ip, port, manifest, files, ih, tname, piece_len, is_multi, deadline)


def _verify_staged_bundle_dir(root_dir: Path, manifest: Mapping[str, Any]) -> bool:
    """Validate local staging integrity only (NEVER mints network reachability or peer/mirror counts)."""
    try:
        root, files = assert_no_symlink_components(Path(root_dir)), manifest.get("files")
        if not root.is_dir() or not isinstance(files, list) or not files: return False
        bt_loc = next((l for l in manifest.get("bundle_locators", []) if isinstance(l, Mapping) and l.get("scheme") == "btih-v2"), None)
        piece_len, verified_entries = (int(bt_loc["piece_length"]) if bt_loc and "piece_length" in bt_loc else 262_144), []
        for entry in files:
            rel = str(entry["relative_path"]); validate_relative_path(rel, safe_only=True)
            dig = stream_file_digests_nofollow(root / rel, max_bytes=DEFAULT_MAX_TENSOR_BYTES if entry.get("format") == "safetensors" else DEFAULT_MAX_CKPT_FILE_BYTES, piece_length=piece_len)
            if any(dig[k] != entry[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")): return False
            verified_entries.append(dict(entry))
        return compute_bundle_merkle_blake3(verified_entries) == manifest["bundle_merkle_blake3"]
    except Exception: return False


def _verify_bundle_locators(
    manifest: Mapping[str, Any], *, bt_peer_addr: str | None = None, bt_staging_dir: Path | None = None,
    https_mirror_url: str | None = None, https_staging_dir: Path | None = None,
    allow_loopback_http: bool = False, timeout_sec: float | None = None,
    min_transfer_mbps: float = DEFAULT_MIN_TRANSFER_MBPS,
    range_chunk_bytes: int = DEFAULT_BEP19_RANGE_CHUNK_BYTES,
    locator_verifications: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Verify live network BEP 52 peer transfer and BEP 19 Range/206/ETag mirror; local staging dirs never forge reachable=True."""
    effective_timeout = compute_transfer_deadline_sec(
        manifest, transfer_timeout_sec=timeout_sec, min_transfer_mbps=min_transfer_mbps,
    )
    peer_addr, h_url = bt_peer_addr, https_mirror_url
    for obs in (locator_verifications or ()):
        if isinstance(obs, Mapping):
            sch = str(obs.get("scheme", ""))
            if sch == "btih-v2" and peer_addr is None and isinstance(obs.get("peer"), str) and obs["peer"].strip(): peer_addr = str(obs["peer"]).strip()
            elif sch == "https" and h_url is None and isinstance(obs.get("url"), str) and obs["url"].strip(): h_url = str(obs["url"]).strip()
    if bt_staging_dir is not None: _verify_staged_bundle_dir(bt_staging_dir, manifest)
    if https_staging_dir is not None: _verify_staged_bundle_dir(https_staging_dir, manifest)
    bt_ok, bt_bytes = _verify_bep52_peer(peer_addr, manifest, allow_loopback=allow_loopback_http, timeout_sec=effective_timeout) if peer_addr else (False, 0)
    h_ok, h_bytes = _verify_https_mirror(h_url, manifest, allow_loopback_http=allow_loopback_http, timeout_sec=effective_timeout, range_chunk_bytes=range_chunk_bytes) if h_url else (False, 0)
    return [{"scheme": "btih-v2", "reachable": bt_ok, "observed_peer_count": 1 if bt_ok else 0, "bytes_verified": bt_bytes if bt_ok else 0}, {"scheme": "https", "reachable": h_ok, "observed_mirror_count": 1 if h_ok else 0, "bytes_verified": h_bytes if h_ok else 0}], (bt_ok and h_ok)


def verify_checkpoint_parity(
    *, checkpoint_dir: Path, checkpoint_manifest: Mapping[str, Any], dataset_shard_paths: Sequence[Path],
    probe_shard_paths: Sequence[Path], reference_trace: Sequence[Mapping[str, Any]], resumed_steps: int = 20,
    hardware_parity_profile: str = "same_arch_deterministic", test_profile: str = "launch_gate",
    hardware_profile: str = "CPU-FP32-Deterministic", expected_dataset_manifest_blake3: str | None = None,
    project_record: Mapping[str, Any] | None = None, experiment_record: Mapping[str, Any] | None = None,
    parent_checkpoint_record: Mapping[str, Any] | None = None, allow_cross_project_fork_anchor: bool = False,
    parent_project_record: Mapping[str, Any] | None = None, parent_experiment_record: Mapping[str, Any] | None = None,
    expected_project_uri: str | None = None,
    expected_project_blake3: str | None = None, expected_coordinator_pubkey: str | None = None,
    expected_parent_project_uri: str | None = None, expected_parent_checkpoint_blake3: str | None = None,
    expected_parent_coordinator_pubkey: str | None = None,
    dataset_manifests: Sequence[Mapping[str, Any]] = (),
    bt_peer_addr: str | None = None, bt_staging_dir: Path | None = None, https_mirror_url: str | None = None,
    https_staging_dir: Path | None = None, allow_loopback_http: bool = False,
    locator_timeout_sec: float | None = None, transfer_timeout_sec: float | None = None,
    min_transfer_mbps: float = DEFAULT_MIN_TRANSFER_MBPS,
    range_chunk_bytes: int = DEFAULT_BEP19_RANGE_CHUNK_BYTES,
    locator_verifications: Sequence[Mapping[str, Any]] | None = None, permutation_seed_override: int | None = None,
    cursor_step_offset: int = 0, signer_seed_32b: bytes | None = None, created_at_micros: int | None = None,
    allow_readonly_cas_hardlinks: bool = False,
) -> dict[str, Any]:
    if hardware_parity_profile not in PARITY_PROFILES or test_profile not in {"launch_gate", "smoke"}:
        raise ParityError(f"unknown profile ({hardware_parity_profile!r}, {test_profile!r})")
    min_steps = 20 if test_profile == "launch_gate" else 5
    if resumed_steps < min_steps or len(reference_trace) < resumed_steps or not probe_shard_paths:
        raise ParityError(f"{test_profile} requires resumed_steps >= {min_steps}, sufficient reference_trace, and Pool-2 probe_shard_paths")
    if transfer_timeout_sec is not None and locator_timeout_sec is not None and float(transfer_timeout_sec) != float(locator_timeout_sec):
        raise ParityError("conflicting transfer_timeout_sec and locator_timeout_sec values supplied")
    explicit_timeout = transfer_timeout_sec if transfer_timeout_sec is not None else locator_timeout_sec
    effective_transfer_deadline = compute_transfer_deadline_sec(
        checkpoint_manifest, transfer_timeout_sec=explicit_timeout, min_transfer_mbps=min_transfer_mbps,
    )

    bounds, failure_reasons = PARITY_PROFILES[hardware_parity_profile], []
    loc_list, loc_ok = _verify_bundle_locators(checkpoint_manifest, bt_peer_addr=bt_peer_addr, bt_staging_dir=bt_staging_dir, https_mirror_url=https_mirror_url, https_staging_dir=https_staging_dir, allow_loopback_http=allow_loopback_http, timeout_sec=effective_transfer_deadline, min_transfer_mbps=min_transfer_mbps, range_chunk_bytes=range_chunk_bytes, locator_verifications=locator_verifications)
    try:
        loaded = load_and_verify_checkpoint(
            checkpoint_dir, checkpoint_manifest,
            expected_dataset_manifest_blake3=expected_dataset_manifest_blake3,
            project_record=project_record, experiment_record=experiment_record,
            parent_checkpoint_record=parent_checkpoint_record,
            allow_cross_project_fork_anchor=allow_cross_project_fork_anchor,
            parent_project_record=parent_project_record, parent_experiment_record=parent_experiment_record,
            expected_project_uri=expected_project_uri, expected_project_blake3=expected_project_blake3,
            expected_coordinator_pubkey=expected_coordinator_pubkey,
            expected_parent_project_uri=expected_parent_project_uri,
            expected_parent_checkpoint_blake3=expected_parent_checkpoint_blake3,
            expected_parent_coordinator_pubkey=expected_parent_coordinator_pubkey,
            materialize_tensors=True,
            allow_readonly_cas_hardlinks=allow_readonly_cas_hardlinks,
        )
        if not loaded["model_weights"]: raise CheckpointError("checkpoint model_weights failed to load")
    except CheckpointError as exc:
        st, dedup, att = exc.stages, list(dict.fromkeys([_classify_ckpt_error(exc), *([] if loc_ok else ["locator_unavailable"])])), None
        if signer_seed_32b is not None and isinstance(checkpoint_manifest.get("signature"), Mapping) and isinstance(checkpoint_manifest.get("project_slug"), str):
            try: att = _maybe_sign_attestation(signer_seed_32b, _next_unique_micros(created_at_micros), checkpoint_manifest, "hard_fail", dedup, bool(st.get("publisher_authorized")), False, False, bool(st.get("zero_pickle_verified")), bool(st.get("bundle_hashes_verified")), bool(st.get("state_roles_complete")), loc_list, test_profile, hardware_parity_profile, hardware_profile, 0, float(reference_trace[0]["loss"]), float(reference_trace[0]["loss"]), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
            except Exception: att = None
        return {"passed": False, "verdict": "hard_fail", "failure_reasons": dedup, "stages": st, "locators_verified": loc_list, "error": str(exc), "attestation": att}

    try:
        pub_auth_ok = bool(loaded["publisher_authorized"])
        spdx_ok, sbom_ok = _verify_spdx_and_sbom(
            checkpoint_manifest,
            loaded["loaded_raw"],
            dataset_manifests=dataset_manifests,
            experiment_record=experiment_record,
        )
        roles_ok = REQUIRED_CHECKPOINT_ROLES.issubset({str(f["role"]) for f in checkpoint_manifest["files"]})
        failure_reasons.extend(code for ok_f, code in ((pub_auth_ok, "unauthorized_publisher"), (spdx_ok, "license_violation"), (sbom_ok, "sbom_violation"), (roles_ok, "missing_state_role"), (loc_ok, "locator_unavailable")) if not ok_f)

        cfg, cursor, ts = DiLoCoConfig.from_dict(loaded["config"]), loaded["data_stream_cursor"], loaded["trainer_state"]
        effective_seed = int(cursor["permutation_seed"]) if permutation_seed_override is None else int(permutation_seed_override)
        effective_step = int(cursor["global_step"]) + int(cursor_step_offset)
        if effective_step < 0: return {"passed": False, "verdict": "hard_fail", "failure_reasons": list(dict.fromkeys([*failure_reasons, "loss_divergence"])), "error": "negative effective_step", "attestation": None}

        stream = DeterministicTokenStream(dataset_shard_paths, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=effective_seed, dataset_manifest_blake3=str(cursor["dataset_manifest_blake3"]), pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        p_stream = DeterministicTokenStream(probe_shard_paths, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=effective_seed, dataset_manifest_blake3=str(cursor["dataset_manifest_blake3"]), pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        runner = DiLoCoRunner(cfg, stream, probe_stream=p_stream, churn_schedule=ChurnSchedule(**ts["churn_schedule"]) if isinstance(ts.get("churn_schedule"), Mapping) else None, model_weights=loaded["model_weights"], outer_opt_state=loaded["outer_opt_state"], inner_optim_slots=loaded["inner_optim_slots"], slot_weights_slots=loaded["slot_weights_slots"], ef_residuals_slots=loaded["ef_residuals_slots"], rng_state=loaded["rng_state"], global_step=effective_step, outer_round=int(checkpoint_manifest["outer_round"]), g_ema=ts.get("g_ema"), trailing_losses=ts.get("trailing_losses", ()), round_tokens=ts.get("round_tokens"))

        first_step, ref_step1_loss = effective_step + 1, float(reference_trace[0]["loss"])
        neg_prev_shift, neg_next_shift = abs(runner.evaluate_step_loss(max(0, first_step - 1)) - ref_step1_loss), abs(runner.evaluate_step_loss(first_step + 1) - ref_step1_loss)
        neg_ok = (neg_prev_shift >= bounds.neg_control_min_shift) and (neg_next_shift >= bounds.neg_control_min_shift)

        replayed, rel_deltas, abs_deltas, lr_ok, finite_ok, spike_ok = runner.run_steps(resumed_steps), [], [], True, True, True
        raw_trailing = [float(x) for x in list(ts.get("trailing_losses", ()))[-20:]]
        if any(not math.isfinite(x) for x in raw_trailing):
            finite_ok = False
            spike_ok = False
        prior_losses = [x for x in raw_trailing if math.isfinite(x)]
        pre_sync_ema = (sum(prior_losses) / len(prior_losses)) if prior_losses else None
        first_step_loss = float(replayed[0]["loss"])
        if pre_sync_ema is not None and (not math.isfinite(first_step_loss) or (first_step_loss - pre_sync_ema) > bounds.first_step_max_above_pre_sync):
            spike_ok = False
        spike_baseline = (
            max(pre_sync_ema, first_step_loss)
            if (pre_sync_ema is not None and math.isfinite(first_step_loss))
            else (first_step_loss if math.isfinite(first_step_loss) else pre_sync_ema)
        )
        ema_val, ema_alpha = spike_baseline, 2.0 / 21.0
        for idx in range(resumed_steps):
            got_loss, ref_loss, got_lr, ref_lr = float(replayed[idx]["loss"]), float(reference_trace[idx]["loss"]), float(replayed[idx]["inner_lr"]), float(reference_trace[idx]["inner_lr"])
            finite_ok = finite_ok and math.isfinite(got_loss) and math.isfinite(ref_loss) and math.isfinite(got_lr)
            lr_ok = lr_ok and (abs(got_lr - ref_lr) / max(abs(ref_lr), 1e-12) <= bounds.lr_rel_tol)
            spike_ok = spike_ok and math.isfinite(got_loss) and (ema_val is None or (got_loss - ema_val) <= bounds.spike_max_above_ema) and (spike_baseline is None or (got_loss - spike_baseline) <= bounds.spike_max_above_ema)
            if math.isfinite(got_loss):
                ema_val = got_loss if ema_val is None else (ema_alpha * got_loss + (1.0 - ema_alpha) * ema_val)
            rd, ad = compute_loss_deltas(got_loss, ref_loss); rel_deltas.append(rd); abs_deltas.append(ad)

        step1_rel, step1_abs, mean_rel, mean_abs, max_rel, max_abs = rel_deltas[0], abs_deltas[0], sum(rel_deltas) / len(rel_deltas), sum(abs_deltas) / len(abs_deltas), max(rel_deltas), max(abs_deltas)
        gates = {"A-V1_spdx_sbom": spdx_ok and sbom_ok, "A-V3_bundle_hashes": True, "publisher_authorized": pub_auth_ok, "state_roles_complete": roles_ok, "locators_verified": loc_ok, "A-V4_step1": step1_rel <= bounds.step1_rel and step1_abs <= bounds.step1_abs, "A-V4-NEG_off_by_one": neg_ok, "A-V6-LR": lr_ok, "A-V6-20_mean": mean_rel <= bounds.mean_rel and mean_abs <= bounds.mean_abs, "A-V6-20_max": max_rel <= bounds.max_rel and max_abs <= bounds.max_abs, "finite_and_no_spike": finite_ok and spike_ok}
        cont_passed = all(gates[k] for k in ("A-V4_step1", "A-V4-NEG_off_by_one", "A-V6-LR", "A-V6-20_mean", "A-V6-20_max", "finite_and_no_spike"))
        dedup_reasons = list(dict.fromkeys([*failure_reasons, *([] if cont_passed else ["loss_divergence"])]))
        verdict = "pass" if (cont_passed and not dedup_reasons) else "hard_fail"
        attestation = _maybe_sign_attestation(signer_seed_32b, _next_unique_micros(created_at_micros), checkpoint_manifest, verdict, dedup_reasons, pub_auth_ok, spdx_ok, sbom_ok, True, True, roles_ok, loc_list, test_profile, hardware_parity_profile, hardware_profile, resumed_steps, ref_step1_loss, float(replayed[0]["loss"]), step1_rel, step1_abs, mean_rel, mean_abs, max_rel, max_abs, cont_passed)
        return {"passed": verdict == "pass", "verdict": verdict, "failure_reasons": dedup_reasons, "gates": gates, "locators_verified": loc_list, "tensor_storage_mode": loaded["tensor_storage_mode"], "metrics": {"resumed_steps": resumed_steps, "step1_rel_loss_delta": step1_rel, "step1_abs_loss_delta": step1_abs, "mean_rel_loss_delta": mean_rel, "mean_abs_loss_delta": mean_abs, "max_rel_loss_delta": max_rel, "max_abs_loss_delta": max_abs, "neg_prev_shift": neg_prev_shift, "neg_next_shift": neg_next_shift}, "attestation": attestation}
    finally:
        for obj in (loaded.get("model_weights"), loaded.get("outer_opt_state")):
            if hasattr(obj, "close"): obj.close()
        for slot_map in (loaded.get("inner_optim_slots"), loaded.get("slot_weights_slots"), loaded.get("ef_residuals_slots")):
            if isinstance(slot_map, Mapping):
                for obj in slot_map.values():
                    if hasattr(obj, "close"): obj.close()


def _maybe_sign_attestation(signer_seed_32b: bytes | None, created_at_micros: int, checkpoint_manifest: Mapping[str, Any], verdict: str, failure_reasons: Sequence[str], publisher_auth_ok: bool, spdx_ok: bool, sbom_ok: bool, zero_pickle_ok: bool, bundle_hashes_ok: bool, state_roles_ok: bool, locators_verified: list[dict[str, Any]], test_profile: str, hardware_parity_profile: str, hardware_profile: str, resumed_steps: int, reported_loss: float, reproduced_loss: float, step1_rel: float, step1_abs: float, mean_rel: float, mean_abs: float, max_rel: float, max_abs: float, cont_passed: bool) -> dict[str, Any] | None:
    if signer_seed_32b is None: return None
    author, ts_id, db, slug = pubkey_z32_from_seed(signer_seed_32b), crockford_encode_timestamp_id(created_at_micros), day_bucket(created_at_micros), str(checkpoint_manifest["project_slug"])
    body = {
        "schema_version": "common-knowledge.attestation.v1", "timestamp_id": ts_id, "day_bucket": db, "author_pubkey": author, "created_at": created_at_micros,
        "project_slug": slug, "project_uri": str(checkpoint_manifest["project_uri"]), "target_uri": f"pubky://{checkpoint_manifest['author_pubkey']}{checkpoint_manifest['signature']['canonical_storage_path']}",
        "target_record_blake3": record_canonical_blake3(checkpoint_manifest), "target_bundle_merkle_blake3": str(checkpoint_manifest["bundle_merkle_blake3"]), "verdict": verdict, "failure_reasons": list(dict.fromkeys(failure_reasons)),
        "checks": {"publisher_authorized": publisher_auth_ok, "spdx_transitive_clean": spdx_ok, "sbom_verified": sbom_ok, "zero_pickle_verified": zero_pickle_ok, "bundle_hashes_verified": bundle_hashes_ok, "state_roles_complete": state_roles_ok, "locators_verified": locators_verified, "continuation_test": {"executed": resumed_steps > 0, "test_profile": test_profile, "hardware_parity_profile": hardware_parity_profile, "resumed_steps": resumed_steps, "reported_loss": max(0.0, reported_loss), "reproduced_loss": max(0.0, reproduced_loss), "step1_rel_loss_delta": step1_rel, "step1_abs_loss_delta": step1_abs, "mean_rel_loss_delta": mean_rel, "mean_abs_loss_delta": mean_abs, "max_rel_loss_delta": max_rel, "max_abs_loss_delta": max_abs, "passed": cont_passed, "hardware_profile": hardware_profile}},
    }
    signed = sign_public_record(body, build_attestation_path(slug, created_at_micros, ts_id), signer_seed_32b)
    validate_against_v1_schema(signed, "common-knowledge.attestation.v1")
    return signed
