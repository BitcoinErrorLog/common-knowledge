# SPDX-License-Identifier: Apache-2.0
"""Strict RFC 8032 Ed25519 (verify_strict), z-base-32, Crockford TimestampId, and record verifiers."""

from __future__ import annotations

import base64, hashlib, re, time
from typing import Any, Mapping

import blake3

from ck_core.constants import DELEGATION_SIG_DOMAIN, METADATA_TORRENT_SIG_DOMAIN, MIRROR_CHALLENGE_SIG_DOMAIN, RECORD_SIG_DOMAIN
from ck_core.jcs import JsonContractError, assert_ijson_safe_integers, canonicalize_jcs
from ck_core.paths import CROCKFORD_ALPHABET, TIMESTAMP_ID_RE, day_bucket, parse_canonical_storage_path, step_bucket

Z32_ALPHABET = "ybndrfg8ejkmcpqxot1uwisza345h769"
Z32_DECODE = {ch: idx for idx, ch in enumerate(Z32_ALPHABET)}
CROCKFORD_DECODE = {ch: idx for idx, ch in enumerate(CROCKFORD_ALPHABET)}
CANONICAL_SIG_RE = re.compile(r"\A[A-Za-z0-9_-]{85}[AEIMQUYcgkosw048]\Z")
MIN_TIMESTAMP_MICROS, MAX_SAFE_TIMESTAMP_MICROS, MAX_FUTURE_SKEW_MICROS = 1_727_740_800_000_000, 9_007_199_254_740_991, 7_200_000_000
_DELEGATION_KEYS = frozenset({
    "schema_version", "delegation_id", "project_uri", "project_record_blake3",
    "experiment_uri", "experiment_record_blake3", "coordinator_pubkey",
    "delegate_pubkey", "allowed_roles", "not_before", "expires_at", "coordinator_signature",
})
_COMPACT_SIG_KEYS = frozenset({"alg", "signer", "canonicalization", "sig"})
_RECORD_SIG_KEYS = frozenset({"alg", "signer", "canonicalization", "canonical_storage_path", "payload_blake3", "sig"})

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_IDENTITY = (0, 1, 1, 0)


class CryptoContractError(ValueError):
    """Raised when a signature, key, encoding, or publisher authorization check fails."""


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _point_add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * t1 * t2 * _D) % _P
    d = (2 * z1 * z2) % _P
    e, f, g, h = (b - a) % _P, (d - c) % _P, (d + c) % _P, (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    acc, addend, k = _IDENTITY, pt, scalar
    while k > 0:
        if k & 1:
            acc = _point_add(acc, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return acc


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    return ((p1[0] * p2[2] - p2[0] * p1[2]) % _P == 0) and ((p1[1] * p2[2] - p2[1] * p1[2]) % _P == 0)


def _recover_x(y: int, sign: int) -> int:
    if y >= _P:
        raise CryptoContractError("non-canonical Edwards25519 y coordinate >= p")
    y2 = (y * y) % _P
    x2 = ((y2 - 1) * pow(_D * y2 + 1, _P - 2, _P)) % _P
    if x2 == 0:
        if sign == 1:
            raise CryptoContractError("non-canonical zero x coordinate with sign bit 1")
        return 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        raise CryptoContractError("point does not lie on Edwards25519")
    return _P - x if (x & 1) != sign else x


def _point_decompress(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise CryptoContractError(f"compressed Ed25519 point must be 32 bytes, got {len(raw)}")
    val = int.from_bytes(raw, "little")
    y, sign = val & ((1 << 255) - 1), val >> 255
    x = _recover_x(y, sign)
    return (x, y, 1, (x * y) % _P)


def _point_compress(pt: tuple[int, int, int, int]) -> bytes:
    zinv = pow(pt[2], _P - 2, _P)
    ax, ay = (pt[0] * zinv) % _P, (pt[1] * zinv) % _P
    return (ay | ((ax & 1) << 255)).to_bytes(32, "little")


def _is_small_order(pt: tuple[int, int, int, int]) -> bool:
    p2 = _point_add(pt, pt)
    p4 = _point_add(p2, p2)
    return _point_equal(_point_add(p4, p4), _IDENTITY)


_BASE_Y = (4 * pow(5, _P - 2, _P)) % _P
_BASE_X = _recover_x(_BASE_Y, 0)
_BASE = (_BASE_X, _BASE_Y, 1, (_BASE_X * _BASE_Y) % _P)


def ed25519_pubkey_from_seed(seed_32b: bytes) -> bytes:
    if len(seed_32b) != 32:
        raise CryptoContractError("Ed25519 seed must be 32 bytes")
    h = bytearray(hashlib.sha512(seed_32b).digest())
    h[0] &= 248
    h[31] = (h[31] & 127) | 64
    return _point_compress(_point_mul(int.from_bytes(h[:32], "little"), _BASE))


def ed25519_sign(seed_32b: bytes, message: bytes) -> bytes:
    if len(seed_32b) != 32:
        raise CryptoContractError("Ed25519 seed must be 32 bytes")
    h = bytearray(hashlib.sha512(seed_32b).digest())
    h[0] &= 248
    h[31] = (h[31] & 127) | 64
    a, prefix = int.from_bytes(h[:32], "little"), bytes(h[32:])
    pk = _point_compress(_point_mul(a, _BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _point_compress(_point_mul(r, _BASE))
    k = int.from_bytes(hashlib.sha512(r_bytes + pk + message).digest(), "little") % _L
    return r_bytes + ((r + k * a) % _L).to_bytes(32, "little")


def ed25519_verify_strict(pubkey_32b: bytes, sig_64b: bytes, message: bytes) -> None:
    """Strict RFC 8032 Ed25519 verification rejecting small-order A/R, y >= p, and S >= L."""
    if len(pubkey_32b) != 32 or len(sig_64b) != 64:
        raise CryptoContractError("invalid Ed25519 public key or signature length")
    a_pt = _point_decompress(pubkey_32b)
    if _is_small_order(a_pt):
        raise CryptoContractError("rejected small-order Ed25519 public key (RFC 8032 strict)")
    r_bytes = sig_64b[:32]
    r_pt = _point_decompress(r_bytes)
    if _is_small_order(r_pt):
        raise CryptoContractError("rejected small-order Ed25519 R point (RFC 8032 strict)")
    s = int.from_bytes(sig_64b[32:], "little")
    if s >= _L:
        raise CryptoContractError("rejected non-canonical Ed25519 scalar S >= L")
    k = int.from_bytes(hashlib.sha512(r_bytes + pubkey_32b + message).digest(), "little") % _L
    if not _point_equal(_point_mul(s, _BASE), _point_add(r_pt, _point_mul(k, a_pt))):
        raise CryptoContractError("Ed25519 signature verification failed")


def z32_encode(data: bytes) -> str:
    bit_len = len(data) * 8
    out_chars = (bit_len + 4) // 5
    val = int.from_bytes(data, "big") << (out_chars * 5 - bit_len)
    return "".join(Z32_ALPHABET[(val >> (5 * (out_chars - 1 - i))) & 0x1F] for i in range(out_chars))


def z32_decode(text: str, expected_bytes: int) -> bytes:
    expected_chars = (expected_bytes * 8 + 4) // 5
    if not isinstance(text, str) or len(text) != expected_chars:
        raise CryptoContractError(f"expected {expected_chars}-char z32 string, got {text!r}")
    val = 0
    for ch in text:
        if ch not in Z32_DECODE:
            raise CryptoContractError(f"invalid z-base-32 character {ch!r}")
        val = (val << 5) | Z32_DECODE[ch]
    pad_bits = expected_chars * 5 - expected_bytes * 8
    if pad_bits and (val & ((1 << pad_bits) - 1)) != 0:
        raise CryptoContractError("non-zero dangling pad bits in z-base-32 encoding")
    return (val >> pad_bits).to_bytes(expected_bytes, "big")


def derive_paykit_app_id(app_signing_pubkey_32b: bytes) -> str:
    if len(app_signing_pubkey_32b) != 32:
        raise CryptoContractError("app_signing_pubkey must be 32 bytes")
    return z32_encode(blake3.blake3(app_signing_pubkey_32b).digest()[:16])


def crockford_decode_timestamp_id(ts_id: str) -> int:
    if not isinstance(ts_id, str) or len(ts_id) != 13:
        raise CryptoContractError(f"TimestampId must be 13 chars, got {ts_id!r}")
    val = 0
    for ch in ts_id:
        if ch not in CROCKFORD_DECODE:
            raise CryptoContractError(f"invalid Crockford character {ch!r}")
        val = (val << 5) | CROCKFORD_DECODE[ch]
    if val & 1:
        raise CryptoContractError(f"non-zero dangling bit in TimestampId {ts_id!r}")
    return val >> 1


def b64url_encode_nopad(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def decode_canonical_ed25519_sig(sig_str: str) -> bytes:
    if not isinstance(sig_str, str) or not CANONICAL_SIG_RE.match(sig_str):
        raise CryptoContractError(f"non-canonical Base64url Ed25519 signature: {sig_str!r}")
    raw = base64.urlsafe_b64decode(sig_str + "==")
    if len(raw) != 64 or b64url_encode_nopad(raw) != sig_str:
        raise CryptoContractError("Base64url Ed25519 signature failed canonical round-trip")
    return raw


def _check_compact_sig_meta(sig_obj: Any, expected_signer: str, label: str) -> bytes:
    if not isinstance(sig_obj, Mapping) or set(sig_obj.keys()) != _COMPACT_SIG_KEYS:
        raise CryptoContractError(f"{label} must have exact keys {sorted(_COMPACT_SIG_KEYS)}")
    if sig_obj.get("alg") != "Ed25519" or sig_obj.get("canonicalization") != "JCS-RFC8785":
        raise CryptoContractError(f"{label} requires alg='Ed25519' and canonicalization='JCS-RFC8785'")
    if sig_obj.get("signer") != expected_signer:
        raise CryptoContractError(f"{label}.signer does not match {expected_signer!r}")
    return decode_canonical_ed25519_sig(str(sig_obj.get("sig", "")))


def record_canonical_blake3(record: Mapping[str, Any]) -> str:
    return blake3.blake3(canonicalize_jcs(dict(record))).hexdigest()


def _assert_safe_numbers(value: Mapping[str, Any]) -> None:
    try:
        assert_ijson_safe_integers(value)
    except JsonContractError as exc:
        raise CryptoContractError(str(exc)) from exc


def _record_uri(record: Mapping[str, Any]) -> str:
    return f"pubky://{record['author_pubkey']}{record['signature']['canonical_storage_path']}"


def verify_public_record_signature(
    record: Mapping[str, Any],
    fetched_uri: str | None = None,
    now_unix_us: int | None = None,
) -> str:
    """Verify embedded RFC 8785 JCS + strict RFC 8032 Ed25519 signature, timestamps, and path/URI bindings."""
    try:
        assert_ijson_safe_integers(record)
    except JsonContractError as exc:
        raise CryptoContractError(str(exc)) from exc
    sig = record.get("signature")
    if not isinstance(sig, Mapping) or set(sig.keys()) != _RECORD_SIG_KEYS:
        raise CryptoContractError("signature must be an object with exact 6 canonical keys")
    if sig.get("alg") != "Ed25519" or sig.get("canonicalization") != "JCS-RFC8785":
        raise CryptoContractError("unsupported signature alg or canonicalization")

    author, signer = record.get("author_pubkey"), sig.get("signer")
    if not isinstance(author, str) or signer != author:
        raise CryptoContractError("signature.signer must equal record.author_pubkey")

    storage_path = sig.get("canonical_storage_path")
    if not isinstance(storage_path, str):
        raise CryptoContractError("missing signature.canonical_storage_path")

    expected_uri = f"pubky://{author}{storage_path}"
    if fetched_uri is not None and fetched_uri != expected_uri:
        raise CryptoContractError(f"fetched URI mismatch: expected {expected_uri!r}, got {fetched_uri!r}")

    path_schema, params = parse_canonical_storage_path(storage_path)
    if path_schema != record.get("schema_version"):
        raise CryptoContractError(f"storage path schema {path_schema!r} != {record.get('schema_version')!r}")
    for field_name, path_val in params.items():
        if record.get(field_name) != path_val:
            raise CryptoContractError(f"path param {field_name}={path_val!r} != body {record.get(field_name)!r}")

    created_at = record.get("created_at")
    if not _is_int(created_at) or created_at < MIN_TIMESTAMP_MICROS or created_at > MAX_SAFE_TIMESTAMP_MICROS:
        raise CryptoContractError(f"invalid created_at timestamp: {created_at!r}")
    if "updated_at" in record and record["updated_at"] is not None:
        updated_at = record["updated_at"]
        if not _is_int(updated_at) or updated_at < created_at or updated_at > MAX_SAFE_TIMESTAMP_MICROS:
            raise CryptoContractError("updated_at must be an integer >= created_at")
    effective_now = int(time.time() * 1_000_000) if now_unix_us is None else now_unix_us
    if not _is_int(effective_now):
        raise CryptoContractError("now_unix_us must be an integer")
    if created_at > effective_now + MAX_FUTURE_SKEW_MICROS:
        raise CryptoContractError("created_at exceeds allowed +2h clock-skew window")

    if "step_bucket" in params:
        step_val = record.get("global_step") if "global_step" in record else record.get("target_step")
        if not _is_int(step_val) or step_bucket(step_val) != params["step_bucket"]:
            raise CryptoContractError("step_bucket mismatch against record step field")
    if "day_bucket" in params and day_bucket(created_at) != params["day_bucket"]:
        raise CryptoContractError("day_bucket mismatch against created_at")

    own_tid_key = {
        "common-knowledge.experiment.v1": "experiment_id",
        "common-knowledge.checkpoint.v1": "checkpoint_id",
        "common-knowledge.contribution.v1": "timestamp_id",
        "common-knowledge.attestation.v1": "timestamp_id",
        "common-knowledge.fork.v1": "timestamp_id",
        "common-knowledge.key-rotation.v1.1": "rotation_id",
        "common-knowledge.key-delegation.v1.1": "delegation_id",
    }.get(path_schema)
    if own_tid_key is not None and own_tid_key in record:
        if crockford_decode_timestamp_id(str(record[own_tid_key])) != created_at:
            raise CryptoContractError(f"decoded {own_tid_key} does not equal created_at")

    body_without_sig = {k: v for k, v in record.items() if k != "signature"}
    jcs_bytes = canonicalize_jcs(body_without_sig)
    if blake3.blake3(jcs_bytes).hexdigest() != sig.get("payload_blake3"):
        raise CryptoContractError("payload_blake3 mismatch")

    preimage = RECORD_SIG_DOMAIN + storage_path.encode("utf-8") + b"\x00" + jcs_bytes
    ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(str(sig.get("sig", ""))), preimage)
    return record_canonical_blake3(record)


def verify_fetched_public_record(
    record: Mapping[str, Any],
    fetched_uri: str,
    now_unix_us: int | None = None,
) -> str:
    """Stage-1 verifier requiring an explicit fetched URI match against pubky://{author}{path}."""
    if not isinstance(fetched_uri, str) or not fetched_uri:
        raise CryptoContractError("fetched_uri is required")
    return verify_public_record_signature(record, fetched_uri=fetched_uri, now_unix_us=now_unix_us)


def verify_publisher_delegation(
    delegation: Mapping[str, Any],
    expected_coordinator_pubkey: str,
    record: Mapping[str, Any],
    required_role: str,
) -> None:
    """Enforce closed-world PublisherDelegation schema, 7 bindings, and strict RFC 8032 signature."""
    _assert_safe_numbers(delegation)
    _assert_safe_numbers(record)
    if not isinstance(delegation, Mapping) or set(delegation.keys()) != _DELEGATION_KEYS:
        raise CryptoContractError("PublisherDelegation failed closed-world schema key check")
    if delegation.get("schema_version") != "common-knowledge.delegation.v1":
        raise CryptoContractError("invalid delegation.schema_version")
    if not isinstance(delegation.get("delegation_id"), str) or not TIMESTAMP_ID_RE.match(delegation["delegation_id"]):
        raise CryptoContractError("invalid delegation.delegation_id")

    for field, target in (
        ("coordinator_pubkey", expected_coordinator_pubkey),
        ("delegate_pubkey", record.get("author_pubkey")),
        ("project_uri", record.get("project_uri")),
        ("project_record_blake3", record.get("project_record_blake3")),
        ("experiment_uri", record.get("experiment_uri")),
        ("experiment_record_blake3", record.get("experiment_record_blake3")),
    ):
        if delegation.get(field) != target:
            raise CryptoContractError(f"delegation.{field} mismatch")

    roles = delegation.get("allowed_roles")
    if (
        not isinstance(roles, list)
        or not roles
        or not all(isinstance(r, str) for r in roles)
        or len(set(roles)) != len(roles)
        or not set(roles).issubset({"checkpoint", "release"})
        or required_role not in roles
    ):
        raise CryptoContractError(f"invalid delegation.allowed_roles for required role {required_role!r}")

    created_at, nb, exp = record.get("created_at"), delegation.get("not_before"), delegation.get("expires_at")
    if not (_is_int(created_at) and _is_int(nb) and _is_int(exp) and nb <= exp and nb <= created_at <= exp):
        raise CryptoContractError("record.created_at outside delegation validity window")

    sig_bytes = _check_compact_sig_meta(
        delegation.get("coordinator_signature"), expected_coordinator_pubkey, "coordinator_signature"
    )
    unsigned = {k: v for k, v in delegation.items() if k != "coordinator_signature"}
    preimage = DELEGATION_SIG_DOMAIN + canonicalize_jcs(unsigned)
    ed25519_verify_strict(z32_decode(expected_coordinator_pubkey, 32), sig_bytes, preimage)


def _is_direct_or_rotated(rec: Mapping[str, Any], principal: str, key_graph: Any = None) -> bool:
    if key_graph is None: return rec.get("author_pubkey") == principal
    try: return key_graph.resolve_record_authority(rec, expected_principal=principal).mode in {"direct", "rotated"}
    except Exception: return False

def _verify_proj_exp_binding(
    rec: Mapping[str, Any],
    proj: Mapping[str, Any] | None,
    exp: Mapping[str, Any] | None,
    now_unix_us: int | None,
    key_graph: Any = None,
) -> tuple[str, str, str]:
    if not isinstance(proj, Mapping) or proj.get("schema_version") != "common-knowledge.project.v1":
        raise CryptoContractError("valid ProjectRecord context is required")
    proj_b3 = verify_public_record_signature(proj, now_unix_us=now_unix_us)
    proj_uri = _record_uri(proj)
    if rec.get("project_uri") != proj_uri or rec.get("project_record_blake3") != proj_b3:
        raise CryptoContractError("record project_uri/project_record_blake3 does not match verified ProjectRecord")
    if not isinstance(exp, Mapping) or exp.get("schema_version") != "common-knowledge.experiment.v1":
        raise CryptoContractError("valid ExperimentRecord context is required (fail-closed)")
    exp_b3 = verify_public_record_signature(exp, now_unix_us=now_unix_us)
    exp_uri = _record_uri(exp)
    if (
        not _is_direct_or_rotated(exp, str(proj["author_pubkey"]), key_graph)
        or exp.get("project_uri") != proj_uri
        or exp.get("project_record_blake3") != proj_b3
    ):
        raise CryptoContractError("ExperimentRecord does not belong to supplied ProjectRecord")
    if rec.get("experiment_uri") != exp_uri or rec.get("experiment_record_blake3") != exp_b3:
        raise CryptoContractError("record experiment_uri/experiment_record_blake3 does not match verified ExperimentRecord")
    return proj_uri, str(proj["author_pubkey"]), str(exp["coordinator_pubkey"])


def _verify_checkpoint_signer(
    ckpt: Mapping[str, Any],
    coord: str,
    explicit_delegation: Mapping[str, Any] | None = None,
    key_graph: Any = None,
) -> None:
    embedded = ckpt.get("publisher_delegation")
    if explicit_delegation is not None:
        if embedded is not None and embedded != explicit_delegation:
            raise CryptoContractError("parent_delegation disagrees with embedded publisher_delegation")
        deleg = explicit_delegation
    else:
        deleg = embedded
    if _is_direct_or_rotated(ckpt, coord, key_graph) and deleg is None:
        return
    if isinstance(deleg, Mapping):
        verify_publisher_delegation(deleg, coord, ckpt, required_role="checkpoint")
        return
    raise CryptoContractError("unauthorized CheckpointManifest publisher")


def verify_publisher_authorization(
    record: Mapping[str, Any],
    project: Mapping[str, Any],
    experiment: Mapping[str, Any] | None = None,
    parent_checkpoint: Mapping[str, Any] | None = None,
    allow_cross_project_fork_anchor: bool = False,
    now_unix_us: int | None = None,
    parent_project: Mapping[str, Any] | None = None,
    parent_experiment: Mapping[str, Any] | None = None,
    parent_delegation: Mapping[str, Any] | None = None,
    parent_release: Mapping[str, Any] | None = None,
    parent_release_project: Mapping[str, Any] | None = None,
    parent_release_experiment: Mapping[str, Any] | None = None,
    parent_release_delegation: Mapping[str, Any] | None = None,
    parent_release_checkpoint: Mapping[str, Any] | None = None,
    _explicit_delegation: Mapping[str, Any] | None = None,
    _depth: int = 0,
    key_graph: Any = None,
) -> None:
    """Context-bound Stage-2 publisher authorization and parent-checkpoint/release lineage verification."""
    if _depth > 8:
        raise CryptoContractError("parent_release lineage depth exceeds limit")
    verify_public_record_signature(record, now_unix_us=now_unix_us)
    if not isinstance(project, Mapping) or project.get("schema_version") != "common-knowledge.project.v1":
        raise CryptoContractError("valid ProjectRecord context is required")
    proj_blake3 = verify_public_record_signature(project, now_unix_us=now_unix_us)
    proj_uri = _record_uri(project)
    if record.get("project_uri") != proj_uri or record.get("project_record_blake3") != proj_blake3:
        raise CryptoContractError("record project_uri/project_record_blake3 does not match verified ProjectRecord")

    schema = record.get("schema_version")
    emb_del = record.get("publisher_delegation")
    if _explicit_delegation is not None and emb_del is not None and emb_del != _explicit_delegation:
        raise CryptoContractError("explicit delegation disagrees with embedded publisher_delegation")
    delegation = _explicit_delegation if _explicit_delegation is not None else emb_del

    if schema == "common-knowledge.checkpoint.v1":
        _, _, coord = _verify_proj_exp_binding(record, project, experiment, now_unix_us, key_graph=key_graph)
        _verify_checkpoint_signer(record, coord, key_graph=key_graph)

        seq, step = record.get("checkpoint_seq"), record.get("global_step")
        p_uri, p_b3, p_merkle = (
            record.get("parent_checkpoint_uri"),
            record.get("parent_checkpoint_blake3"),
            record.get("parent_bundle_merkle_blake3"),
        )
        if not (_is_int(seq) and seq >= 0 and _is_int(step) and step >= 0):
            raise CryptoContractError("invalid checkpoint_seq or global_step")
        if seq == 0:
            if step != 0 or p_uri is not None or p_b3 is not None or p_merkle is not None or parent_checkpoint is not None:
                raise CryptoContractError("genesis checkpoint (seq=0) must have step=0 and null parent fields")
            return

        if not isinstance(parent_checkpoint, Mapping) or parent_checkpoint.get("schema_version") != "common-knowledge.checkpoint.v1":
            raise CryptoContractError("parent_checkpoint context is required when checkpoint_seq > 0")
        actual_p_b3 = verify_public_record_signature(parent_checkpoint, now_unix_us=now_unix_us)
        actual_p_uri = _record_uri(parent_checkpoint)
        if p_uri != actual_p_uri or p_b3 != actual_p_b3:
            raise CryptoContractError("parent_checkpoint_uri or parent_checkpoint_blake3 mismatch")
        if not isinstance(p_merkle, str) or p_merkle != parent_checkpoint.get("bundle_merkle_blake3"):
            raise CryptoContractError("parent_bundle_merkle_blake3 missing or mismatch")
        p_seq, p_step = parent_checkpoint.get("checkpoint_seq"), parent_checkpoint.get("global_step")
        if not (_is_int(p_seq) and p_seq >= 0 and _is_int(p_step) and p_step >= 0):
            raise CryptoContractError("invalid parent_checkpoint checkpoint_seq or global_step")

        same_chain = (
            parent_checkpoint.get("project_uri") == record.get("project_uri")
            and parent_checkpoint.get("experiment_uri") == record.get("experiment_uri")
        )
        if same_chain:
            _, _, p_coord = _verify_proj_exp_binding(parent_checkpoint, project, experiment, now_unix_us, key_graph=key_graph)
            _verify_checkpoint_signer(parent_checkpoint, p_coord, parent_delegation, key_graph=key_graph)
            if seq != p_seq + 1:
                raise CryptoContractError("checkpoint_seq must equal parent.checkpoint_seq + 1")
            if step <= p_step:
                raise CryptoContractError("global_step must strictly exceed parent.global_step")
        elif allow_cross_project_fork_anchor:
            if parent_checkpoint.get("project_uri") == record.get("project_uri"):
                raise CryptoContractError("cross-project fork anchor requires a distinct parent project")
            if parent_project is None or parent_experiment is None:
                raise CryptoContractError("cross-project fork anchor requires parent_project and parent_experiment")
            _, _, p_coord = _verify_proj_exp_binding(parent_checkpoint, parent_project, parent_experiment, now_unix_us, key_graph=key_graph)
            _verify_checkpoint_signer(parent_checkpoint, p_coord, parent_delegation, key_graph=key_graph)
            if seq != 1 or step < p_step:
                raise CryptoContractError("fork anchor must have checkpoint_seq == 1 and global_step >= parent.global_step")
        else:
            raise CryptoContractError("parent_checkpoint belongs to a different project/experiment")
        return

    if schema == "common-knowledge.release.v1":
        pr_uri, pr_b3, pr_sha = record.get("parent_release_uri"), record.get("parent_release_blake3"), record.get("parent_artifact_sha256")
        if pr_uri is not None:
            if not isinstance(pr_b3, str) or not isinstance(pr_sha, str):
                raise CryptoContractError("parent_release_uri requires non-null parent_release_blake3 and parent_artifact_sha256")
            if not isinstance(parent_release, Mapping) or parent_release.get("schema_version") != "common-knowledge.release.v1":
                raise CryptoContractError("parent_release context is required when parent_release_uri is set")
            act_pr_b3 = verify_public_record_signature(parent_release, now_unix_us=now_unix_us)
            if pr_uri != _record_uri(parent_release) or pr_b3 != act_pr_b3:
                raise CryptoContractError("parent_release_uri or parent_release_blake3 mismatch")
            arts = parent_release.get("artifacts")
            if not isinstance(arts, list) or not all(isinstance(a, Mapping) and isinstance(a.get("sha256"), str) for a in arts):
                raise CryptoContractError("invalid parent_release.artifacts entries")
            if pr_sha not in {a["sha256"] for a in arts}:
                raise CryptoContractError("parent_artifact_sha256 not found in parent_release.artifacts")
            pr_proj = parent_release_project if parent_release_project is not None else (project if parent_release.get("project_uri") == proj_uri else None)
            if pr_proj is None:
                raise CryptoContractError("parent_release_project required for cross-project parent_release")
            pr_exp = parent_release_experiment if parent_release_experiment is not None else (experiment if isinstance(experiment, Mapping) and parent_release.get("experiment_uri") == _record_uri(experiment) else None)
            verify_publisher_authorization(
                parent_release, pr_proj, pr_exp, parent_checkpoint=parent_release_checkpoint,
                now_unix_us=now_unix_us, _explicit_delegation=parent_release_delegation, _depth=_depth + 1, key_graph=key_graph,
            )
        elif pr_b3 is not None or pr_sha is not None or parent_release is not None:
            raise CryptoContractError("parent_release fields require non-null parent_release_uri")

        if record.get("experiment_uri") is not None:
            _, proj_author, coord = _verify_proj_exp_binding(record, project, experiment, now_unix_us, key_graph=key_graph)
            if (_is_direct_or_rotated(record, proj_author, key_graph) or _is_direct_or_rotated(record, coord, key_graph)) and delegation is None:
                return
            if not isinstance(delegation, Mapping):
                raise CryptoContractError("unauthorized trained ReleaseRecord publisher")
            verify_publisher_delegation(delegation, coord, record, required_role="release")
            return

        if record.get("experiment_record_blake3") is not None:
            raise CryptoContractError("untrained release with null experiment_uri must have null experiment_record_blake3")
        proj_author = str(project["author_pubkey"])
        if _is_direct_or_rotated(record, proj_author, key_graph) and delegation is None:
            return
        if not isinstance(delegation, Mapping):
            raise CryptoContractError("unauthorized documentation/base ReleaseRecord publisher")
        verify_publisher_delegation(delegation, proj_author, record, required_role="release")
        return

    raise CryptoContractError(f"unsupported schema for publisher authorization: {schema!r}")


def verify_metadata_torrent_descriptor(
    descriptor: Mapping[str, Any],
    authorized_publishers: set[str],
) -> None:
    """Verify MetadataTorrentDescriptor authorization, sorted unique paths, DHT topic, and signature."""
    _assert_safe_numbers(descriptor)
    publisher = descriptor.get("publisher_pubkey")
    if not isinstance(publisher, str) or publisher not in authorized_publishers:
        raise CryptoContractError(f"unauthorized MetadataTorrentDescriptor publisher: {publisher!r}")

    records = descriptor.get("records")
    if not isinstance(records, list) or not records:
        raise CryptoContractError("MetadataTorrentDescriptor records must be a non-empty list")
    prev_path: bytes | None = None
    for entry in records:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("canonical_storage_path"), str):
            raise CryptoContractError("invalid MetadataTorrentDescriptor record entry")
        cur_bytes = entry["canonical_storage_path"].encode("utf-8")
        if prev_path is not None and cur_bytes <= prev_path:
            raise CryptoContractError("MetadataTorrentDescriptor records must be strictly ascending unique paths")
        prev_path = cur_bytes

    project_uri = str(descriptor.get("project_uri", ""))
    expected_topic = hashlib.sha256(
        b"common-knowledge-project-dht-v1\x00" + project_uri.encode("utf-8")
    ).hexdigest()[:40]
    if descriptor.get("project_dht_topic_hex") != expected_topic:
        raise CryptoContractError("MetadataTorrentDescriptor project_dht_topic_hex mismatch")

    sig_bytes = _check_compact_sig_meta(descriptor.get("publisher_signature"), publisher, "publisher_signature")
    unsigned = {k: v for k, v in descriptor.items() if k != "publisher_signature"}
    preimage = METADATA_TORRENT_SIG_DOMAIN + canonicalize_jcs(unsigned)
    ed25519_verify_strict(z32_decode(publisher, 32), sig_bytes, preimage)


def verify_mirror_challenge_proof(record: Mapping[str, Any]) -> None:
    """Verify external expiring mirror_receipt challenge proof per Section 7.1."""
    _assert_safe_numbers(record)
    if record.get("schema_version") != "common-knowledge.contribution.v1" or record.get("kind") != "mirror_receipt":
        raise CryptoContractError("record is not a mirror_receipt ContributionRecord")
    proof = record.get("bep52_challenge_proof")
    if not isinstance(proof, Mapping):
        raise CryptoContractError("missing bep52_challenge_proof")

    challenger = str(proof.get("challenger_pubkey", ""))
    if challenger in {str(record.get("author_pubkey")), str(record.get("mirror_operator"))}:
        raise CryptoContractError("self-challenged mirror_receipt forbidden")

    issued_at, expires_at, created_at = proof.get("issued_at"), proof.get("expires_at"), record.get("created_at")
    if not (_is_int(issued_at) and _is_int(expires_at) and _is_int(created_at)):
        raise CryptoContractError("mirror challenge timestamps must be integers")
    if expires_at <= issued_at or expires_at - issued_at > 3_600_000_000:
        raise CryptoContractError("mirror challenge window exceeds 3,600,000,000 us or is invalid")
    if not (issued_at <= created_at <= expires_at):
        raise CryptoContractError("mirror_receipt created_at outside challenge validity window")
    if proof.get("target_record_blake3") != record.get("target_record_blake3"):
        raise CryptoContractError("challenge target_record_blake3 mismatch")

    sig_bytes = _check_compact_sig_meta(proof.get("challenger_signature"), challenger, "challenger_signature")
    challenge_obj = {
        "challenger_pubkey": challenger,
        "challenge_nonce": proof["challenge_nonce"],
        "target_record_blake3": proof["target_record_blake3"],
        "endpoint_uri": proof["endpoint_uri"],
        "issued_at": issued_at,
        "expires_at": expires_at,
    }
    preimage = MIRROR_CHALLENGE_SIG_DOMAIN + canonicalize_jcs(challenge_obj)
    ed25519_verify_strict(z32_decode(challenger, 32), sig_bytes, preimage)
