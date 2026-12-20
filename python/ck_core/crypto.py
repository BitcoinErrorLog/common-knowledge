# SPDX-License-Identifier: Apache-2.0
"""Strict RFC 8032 Ed25519 (verify_strict), z-base-32, Crockford TimestampId, and record verifiers."""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Any, Mapping

import blake3

from ck_core.constants import (
    DELEGATION_SIG_DOMAIN,
    METADATA_TORRENT_SIG_DOMAIN,
    MIRROR_CHALLENGE_SIG_DOMAIN,
    RECORD_SIG_DOMAIN,
)
from ck_core.jcs import canonicalize_jcs
from ck_core.paths import (
    CROCKFORD_ALPHABET,
    day_bucket,
    parse_canonical_storage_path,
    step_bucket,
)

Z32_ALPHABET = "ybndrfg8ejkmcpqxot1uwisza345h769"
Z32_DECODE = {ch: idx for idx, ch in enumerate(Z32_ALPHABET)}
CROCKFORD_DECODE = {ch: idx for idx, ch in enumerate(CROCKFORD_ALPHABET)}
CANONICAL_SIG_RE = re.compile(r"\A[A-Za-z0-9_-]{85}[AEIMQUYcgkosw048]\Z")

# Twisted Edwards25519 curve parameters (RFC 8032 Section 5.1).
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_IDENTITY = (0, 1, 1, 0)


class CryptoContractError(ValueError):
    """Raised when a signature, key, encoding, or publisher authorization check fails."""


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * t1 * t2 * _D) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, pt: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    acc = _IDENTITY
    addend = pt
    k = scalar
    while k > 0:
        if k & 1:
            acc = _point_add(acc, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return acc


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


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
    if (x & 1) != sign:
        x = _P - x
    return x


def _point_decompress(raw: bytes) -> tuple[int, int, int, int]:
    if len(raw) != 32:
        raise CryptoContractError(f"compressed Ed25519 point must be 32 bytes, got {len(raw)}")
    val = int.from_bytes(raw, "little")
    sign = val >> 255
    y = val & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    return (x, y, 1, (x * y) % _P)


def _point_compress(pt: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = pt
    zinv = pow(z, _P - 2, _P)
    ax = (x * zinv) % _P
    ay = (y * zinv) % _P
    encoded = ay | ((ax & 1) << 255)
    return encoded.to_bytes(32, "little")


def _is_small_order(pt: tuple[int, int, int, int]) -> bool:
    p2 = _point_add(pt, pt)
    p4 = _point_add(p2, p2)
    p8 = _point_add(p4, p4)
    return _point_equal(p8, _IDENTITY)


_BASE_Y = (4 * pow(5, _P - 2, _P)) % _P
_BASE_X = _recover_x(_BASE_Y, 0)
_BASE = (_BASE_X, _BASE_Y, 1, (_BASE_X * _BASE_Y) % _P)


def ed25519_pubkey_from_seed(seed_32b: bytes) -> bytes:
    """Derive 32-byte compressed RFC 8032 Ed25519 public key from 32-byte seed."""
    if len(seed_32b) != 32:
        raise CryptoContractError("Ed25519 seed must be 32 bytes")
    h = bytearray(hashlib.sha512(seed_32b).digest())
    h[0] &= 248
    h[31] &= 127
    h[31] |= 64
    a = int.from_bytes(h[:32], "little")
    return _point_compress(_point_mul(a, _BASE))


def ed25519_sign(seed_32b: bytes, message: bytes) -> bytes:
    """Compute deterministic RFC 8032 Ed25519 64-byte signature."""
    if len(seed_32b) != 32:
        raise CryptoContractError("Ed25519 seed must be 32 bytes")
    h = bytearray(hashlib.sha512(seed_32b).digest())
    h[0] &= 248
    h[31] &= 127
    h[31] |= 64
    a = int.from_bytes(h[:32], "little")
    prefix = bytes(h[32:])
    pubkey = _point_compress(_point_mul(a, _BASE))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_bytes = _point_compress(_point_mul(r, _BASE))
    k = int.from_bytes(hashlib.sha512(r_bytes + pubkey + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_bytes + s.to_bytes(32, "little")


def ed25519_verify_strict(pubkey_32b: bytes, sig_64b: bytes, message: bytes) -> None:
    """Strict RFC 8032 Ed25519 verification matching ed25519-dalek::VerifyingKey::verify_strict."""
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
    lhs = _point_mul(s, _BASE)
    rhs = _point_add(r_pt, _point_mul(k, a_pt))
    if not _point_equal(lhs, rhs):
        raise CryptoContractError("Ed25519 signature verification failed")


def z32_encode(data: bytes) -> str:
    """Encode arbitrary bytes in unpadded lowercase z-base-32 (matching pkarr/base32::Alphabet::Z)."""
    bit_len = len(data) * 8
    out_chars = (bit_len + 4) // 5
    pad_bits = out_chars * 5 - bit_len
    val = int.from_bytes(data, "big") << pad_bits
    chars = [Z32_ALPHABET[(val >> (5 * (out_chars - 1 - i))) & 0x1F] for i in range(out_chars)]
    return "".join(chars)


def z32_decode(text: str, expected_bytes: int) -> bytes:
    """Decode strict canonical lowercase z-base-32 verifying zero dangling pad bits."""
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
    """Derive canonical 26-char lowercase z-base-32 Paykit AppId from 32-byte app signing pubkey."""
    if len(app_signing_pubkey_32b) != 32:
        raise CryptoContractError("app_signing_pubkey must be 32 bytes")
    return z32_encode(blake3.blake3(app_signing_pubkey_32b).digest()[:16])


def crockford_decode_timestamp_id(ts_id: str) -> int:
    """Decode 13-char uppercase Crockford Base32 TimestampId to unsigned 64-bit UNIX microseconds."""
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
    """Decode 86-char canonical unpadded Base64url 64-byte Ed25519 signature (rejecting non-canonical pad bits)."""
    if not isinstance(sig_str, str) or not CANONICAL_SIG_RE.match(sig_str):
        raise CryptoContractError(f"non-canonical Base64url Ed25519 signature: {sig_str!r}")
    raw = base64.urlsafe_b64decode(sig_str + "==")
    if len(raw) != 64 or b64url_encode_nopad(raw) != sig_str:
        raise CryptoContractError("Base64url Ed25519 signature failed canonical round-trip")
    return raw


def record_canonical_blake3(record: Mapping[str, Any]) -> str:
    """Compute canonical signed record digest BLAKE3(utf8(JCS(full_signed_record)))."""
    return blake3.blake3(canonicalize_jcs(dict(record))).hexdigest()


def verify_public_record_signature(
    record: Mapping[str, Any],
    fetched_uri: str | None = None,
) -> str:
    """Verify embedded RFC 8785 JCS + strict RFC 8032 Ed25519 signature and path/body bindings."""
    sig = record.get("signature")
    if not isinstance(sig, Mapping):
        raise CryptoContractError("missing signature object")
    if sig.get("alg") != "Ed25519" or sig.get("canonicalization") != "JCS-RFC8785":
        raise CryptoContractError("unsupported signature alg or canonicalization")

    author = record.get("author_pubkey")
    signer = sig.get("signer")
    if not isinstance(author, str) or signer != author:
        raise CryptoContractError("signature.signer must equal record.author_pubkey")

    storage_path = sig.get("canonical_storage_path")
    if not isinstance(storage_path, str):
        raise CryptoContractError("missing signature.canonical_storage_path")

    if fetched_uri is not None:
        expected_uri = f"pubky://{author}{storage_path}"
        if fetched_uri != expected_uri:
            raise CryptoContractError(
                f"fetched URI mismatch: expected {expected_uri!r}, got {fetched_uri!r}"
            )

    path_schema, params = parse_canonical_storage_path(storage_path)
    if path_schema != record.get("schema_version"):
        raise CryptoContractError(
            f"storage path schema {path_schema!r} != record.schema_version {record.get('schema_version')!r}"
        )
    for field_name, path_val in params.items():
        if record.get(field_name) != path_val:
            raise CryptoContractError(
                f"path parameter {field_name}={path_val!r} != body {record.get(field_name)!r}"
            )

    # Verify bucket and TimestampId chronology bindings.
    if "step_bucket" in params:
        step_val = record.get("global_step") if "global_step" in record else record.get("target_step")
        if not isinstance(step_val, int) or step_bucket(step_val) != params["step_bucket"]:
            raise CryptoContractError("step_bucket mismatch against record step field")
    if "day_bucket" in params:
        created_at = record.get("created_at")
        if not isinstance(created_at, int) or day_bucket(created_at) != params["day_bucket"]:
            raise CryptoContractError("day_bucket mismatch against created_at")
    own_tid_key = {
        "common-knowledge.experiment.v1": "experiment_id",
        "common-knowledge.checkpoint.v1": "checkpoint_id",
        "common-knowledge.contribution.v1": "timestamp_id",
        "common-knowledge.attestation.v1": "timestamp_id",
        "common-knowledge.fork.v1": "timestamp_id",
    }.get(path_schema)
    if own_tid_key is not None and own_tid_key in record:
        if crockford_decode_timestamp_id(str(record[own_tid_key])) != record.get("created_at"):
            raise CryptoContractError(f"decoded {own_tid_key} does not equal created_at")

    body_without_sig = {k: v for k, v in record.items() if k != "signature"}
    jcs_bytes = canonicalize_jcs(body_without_sig)
    computed_payload_blake3 = blake3.blake3(jcs_bytes).hexdigest()
    if computed_payload_blake3 != sig.get("payload_blake3"):
        raise CryptoContractError(
            f"payload_blake3 mismatch: expected {computed_payload_blake3}, got {sig.get('payload_blake3')}"
        )

    preimage = RECORD_SIG_DOMAIN + storage_path.encode("utf-8") + b"\x00" + jcs_bytes
    pubkey_bytes = z32_decode(signer, 32)
    sig_bytes = decode_canonical_ed25519_sig(str(sig.get("sig", "")))
    ed25519_verify_strict(pubkey_bytes, sig_bytes, preimage)
    return record_canonical_blake3(record)


def verify_publisher_delegation(
    delegation: Mapping[str, Any],
    expected_coordinator_pubkey: str,
    record: Mapping[str, Any],
    required_role: str,
) -> None:
    """Verify all 7 PublisherDelegation bindings and strict RFC 8032 coordinator_signature."""
    if delegation.get("coordinator_pubkey") != expected_coordinator_pubkey:
        raise CryptoContractError("delegation.coordinator_pubkey does not match expected coordinator")
    if delegation.get("delegate_pubkey") != record.get("author_pubkey"):
        raise CryptoContractError("delegation.delegate_pubkey does not match record.author_pubkey")
    if delegation.get("project_uri") != record.get("project_uri"):
        raise CryptoContractError("delegation.project_uri mismatch")
    if delegation.get("project_record_blake3") != record.get("project_record_blake3"):
        raise CryptoContractError("delegation.project_record_blake3 mismatch")
    if delegation.get("experiment_uri") != record.get("experiment_uri"):
        raise CryptoContractError("delegation.experiment_uri mismatch")
    if delegation.get("experiment_record_blake3") != record.get("experiment_record_blake3"):
        raise CryptoContractError("delegation.experiment_record_blake3 mismatch")

    roles = delegation.get("allowed_roles")
    if not isinstance(roles, list) or required_role not in roles:
        raise CryptoContractError(f"delegation.allowed_roles missing required role {required_role!r}")

    created_at = record.get("created_at")
    not_before = delegation.get("not_before")
    expires_at = delegation.get("expires_at")
    if not (
        isinstance(created_at, int)
        and isinstance(not_before, int)
        and isinstance(expires_at, int)
        and not_before <= created_at <= expires_at
    ):
        raise CryptoContractError("record.created_at outside delegation validity window")

    coord_sig = delegation.get("coordinator_signature")
    if not isinstance(coord_sig, Mapping):
        raise CryptoContractError("missing delegation.coordinator_signature")
    if coord_sig.get("signer") != expected_coordinator_pubkey:
        raise CryptoContractError("delegation.coordinator_signature.signer mismatch")
    if coord_sig.get("alg") != "Ed25519" or coord_sig.get("canonicalization") != "JCS-RFC8785":
        raise CryptoContractError("invalid delegation signature metadata")

    unsigned = {k: v for k, v in delegation.items() if k != "coordinator_signature"}
    preimage = DELEGATION_SIG_DOMAIN + canonicalize_jcs(unsigned)
    ed25519_verify_strict(
        z32_decode(expected_coordinator_pubkey, 32),
        decode_canonical_ed25519_sig(str(coord_sig.get("sig", ""))),
        preimage,
    )


def verify_publisher_authorization(
    record: Mapping[str, Any],
    project: Mapping[str, Any],
    experiment: Mapping[str, Any] | None = None,
) -> None:
    """Enforce Section 2.3 CheckpointManifest and ReleaseRecord publisher authorization."""
    schema = record.get("schema_version")
    author = record.get("author_pubkey")
    delegation = record.get("publisher_delegation")

    if schema == "common-knowledge.checkpoint.v1":
        if experiment is None:
            raise CryptoContractError("experiment record required to authorize CheckpointManifest")
        coord = str(experiment["coordinator_pubkey"])
        if author == coord and delegation is None:
            return
        if not isinstance(delegation, Mapping):
            raise CryptoContractError("unauthorized CheckpointManifest publisher without valid delegation")
        verify_publisher_delegation(delegation, coord, record, required_role="checkpoint")
        return

    if schema == "common-knowledge.release.v1":
        has_exp = record.get("experiment_uri") is not None
        expected_coord = (
            str(experiment["coordinator_pubkey"])
            if (has_exp and experiment is not None)
            else str(project["author_pubkey"])
        )
        direct_allowed = {str(project["author_pubkey"])}
        if has_exp and experiment is not None:
            direct_allowed.add(str(experiment["coordinator_pubkey"]))
        if author in direct_allowed and delegation is None:
            return
        if not isinstance(delegation, Mapping):
            raise CryptoContractError("unauthorized ReleaseRecord publisher without valid delegation")
        verify_publisher_delegation(delegation, expected_coord, record, required_role="release")
        return

    raise CryptoContractError(f"unsupported schema for publisher authorization: {schema!r}")


def verify_metadata_torrent_descriptor(
    descriptor: Mapping[str, Any],
    authorized_publishers: set[str],
) -> None:
    """Verify MetadataTorrentDescriptor publisher authorization, DHT topic, and strict Ed25519 signature."""
    publisher = descriptor.get("publisher_pubkey")
    if not isinstance(publisher, str) or publisher not in authorized_publishers:
        raise CryptoContractError(f"unauthorized MetadataTorrentDescriptor publisher: {publisher!r}")

    project_uri = str(descriptor.get("project_uri", ""))
    expected_topic = hashlib.sha256(
        b"common-knowledge-project-dht-v1\x00" + project_uri.encode("utf-8")
    ).hexdigest()[:40]
    if descriptor.get("project_dht_topic_hex") != expected_topic:
        raise CryptoContractError("MetadataTorrentDescriptor project_dht_topic_hex mismatch")

    pub_sig = descriptor.get("publisher_signature")
    if not isinstance(pub_sig, Mapping):
        raise CryptoContractError("missing publisher_signature")
    if pub_sig.get("signer") != publisher:
        raise CryptoContractError("publisher_signature.signer != publisher_pubkey")
    if pub_sig.get("alg") != "Ed25519" or pub_sig.get("canonicalization") != "JCS-RFC8785":
        raise CryptoContractError("invalid publisher_signature metadata")

    unsigned = {k: v for k, v in descriptor.items() if k != "publisher_signature"}
    preimage = METADATA_TORRENT_SIG_DOMAIN + canonicalize_jcs(unsigned)
    ed25519_verify_strict(
        z32_decode(publisher, 32),
        decode_canonical_ed25519_sig(str(pub_sig.get("sig", ""))),
        preimage,
    )


def verify_mirror_challenge_proof(record: Mapping[str, Any]) -> None:
    """Verify external expiring mirror_receipt challenge proof per Section 7.1."""
    if record.get("kind") != "mirror_receipt":
        raise CryptoContractError("record is not a mirror_receipt")
    proof = record.get("bep52_challenge_proof")
    if not isinstance(proof, Mapping):
        raise CryptoContractError("missing bep52_challenge_proof")

    challenger = str(proof.get("challenger_pubkey", ""))
    if challenger in {str(record.get("author_pubkey")), str(record.get("mirror_operator"))}:
        raise CryptoContractError("self-challenged mirror_receipt forbidden")

    issued_at = int(proof["issued_at"])
    expires_at = int(proof["expires_at"])
    created_at = int(record["created_at"])
    if expires_at - issued_at > 3_600_000_000 or expires_at <= issued_at:
        raise CryptoContractError("mirror challenge window exceeds 3,600,000,000 us or is invalid")
    if not (issued_at <= created_at <= expires_at):
        raise CryptoContractError("mirror_receipt created_at outside challenge validity window")
    if proof.get("target_record_blake3") != record.get("target_record_blake3"):
        raise CryptoContractError("challenge target_record_blake3 mismatch")

    csig = proof.get("challenger_signature")
    if not isinstance(csig, Mapping) or csig.get("signer") != challenger:
        raise CryptoContractError("invalid challenger_signature signer")
    challenge_obj = {
        "challenger_pubkey": challenger,
        "challenge_nonce": proof["challenge_nonce"],
        "target_record_blake3": proof["target_record_blake3"],
        "endpoint_uri": proof["endpoint_uri"],
        "issued_at": issued_at,
        "expires_at": expires_at,
    }
    preimage = MIRROR_CHALLENGE_SIG_DOMAIN + canonicalize_jcs(challenge_obj)
    ed25519_verify_strict(
        z32_decode(challenger, 32),
        decode_canonical_ed25519_sig(str(csig.get("sig", ""))),
        preimage,
    )
