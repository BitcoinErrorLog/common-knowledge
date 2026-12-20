# SPDX-License-Identifier: Apache-2.0
"""Canonical 12-digit step buckets, UTC day buckets, Pubky URI parsers, bundle Merkle, and BEP 52."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import blake3

from ck_core.constants import (
    BANNED_ARTIFACT_EXTENSIONS,
    MAX_STORAGE_PATH_BYTES,
    MAX_URI_CODEPOINTS,
    PUB_NAMESPACE,
)

PUBKY_ID_RE = re.compile(r"\A[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]\Z")
TIMESTAMP_ID_RE = re.compile(r"\A[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]\Z")
HASH_ID_RE = re.compile(r"\A[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]\Z")
SLUG_ID_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?\Z")
STEP_BUCKET_RE = re.compile(r"\As[0-9]{12}\Z")
DAY_BUCKET_RE = re.compile(r"\Ad[0-9]{8}\Z")

WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

# Exact 25 Unicode White_Space=Yes code points (pubky-social-specs FROZEN_WHITESPACE).
FROZEN_WHITESPACE: frozenset[int] = frozenset(
    {
        0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0,
        0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006,
        0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F,
        0x3000,
    }
)

PATH_TEMPLATES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "common-knowledge.project.v1",
        re.compile(r"\A/pub/common-knowledge/v1/projects/(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)\.json\Z"),
    ),
    (
        "common-knowledge.experiment.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/experiments/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<experiment_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json\Z"
        ),
    ),
    (
        "common-knowledge.dataset.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/datasets/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<dataset_id>[0-9A-HJKMNP-TV-Z]{25}[048CGMRW])\.json\Z"
        ),
    ),
    (
        "common-knowledge.checkpoint.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/checkpoints/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<experiment_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])/"
            r"(?P<step_bucket>s[0-9]{12})/"
            r"(?P<checkpoint_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json\Z"
        ),
    ),
    (
        "common-knowledge.contribution.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/contributions/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<experiment_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])/"
            r"(?P<step_bucket>s[0-9]{12})/"
            r"(?P<timestamp_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json\Z"
        ),
    ),
    (
        "common-knowledge.attestation.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/attestations/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<day_bucket>d[0-9]{8})/"
            r"(?P<timestamp_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json\Z"
        ),
    ),
    (
        "common-knowledge.release.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/releases/"
            r"(?P<project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<release_id>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)\.json\Z"
        ),
    ),
    (
        "common-knowledge.fork.v1",
        re.compile(
            r"\A/pub/common-knowledge/v1/forks/"
            r"(?P<parent_project_slug>[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)/"
            r"(?P<timestamp_id>[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json\Z"
        ),
    ),
)

CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


class PathContractError(ValueError):
    """Raised when a Common Knowledge storage path, URI, or relative file path is invalid."""


@dataclass(frozen=True)
class ParsedCommonKnowledgeUri:
    schema_version: str
    owner_pubkey: str
    storage_path: str
    params: dict[str, str]


def step_bucket(step: int) -> str:
    """Build canonical 12-digit step bucket s{(step // 500) * 500:012d}."""
    if not isinstance(step, int) or isinstance(step, bool) or step < 0 or step > 999_999_999_999:
        raise PathContractError(f"step out of 12-digit range: {step!r}")
    return f"s{(step // 500) * 500:012d}"


def day_bucket(unix_micros: int) -> str:
    """Build canonical UTC calendar day bucket dYYYYMMDD from UNIX microseconds."""
    if not isinstance(unix_micros, int) or isinstance(unix_micros, bool) or unix_micros < 0:
        raise PathContractError(f"invalid unix_micros: {unix_micros!r}")
    ts_utc = dt.datetime.fromtimestamp(unix_micros / 1_000_000, tz=dt.timezone.utc)
    return f"d{ts_utc.strftime('%Y%m%d')}"


def _require_match(pattern: re.Pattern[str], value: str, label: str) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise PathContractError(f"invalid {label}: {value!r}")
    return value


def _check_path_ceiling(path: str) -> str:
    raw = path.encode("utf-8")
    if len(raw) > MAX_STORAGE_PATH_BYTES:
        raise PathContractError(
            f"canonical storage path exceeds {MAX_STORAGE_PATH_BYTES} UTF-8 bytes ({len(raw)})"
        )
    return path


def build_project_path(project_slug: str) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    return _check_path_ceiling(f"{PUB_NAMESPACE}projects/{slug}.json")


def build_experiment_path(project_slug: str, experiment_id: str) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    eid = _require_match(TIMESTAMP_ID_RE, experiment_id, "experiment_id")
    return _check_path_ceiling(f"{PUB_NAMESPACE}experiments/{slug}/{eid}.json")


def build_dataset_path(project_slug: str, dataset_id: str) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    did = _require_match(HASH_ID_RE, dataset_id, "dataset_id")
    return _check_path_ceiling(f"{PUB_NAMESPACE}datasets/{slug}/{did}.json")


def build_checkpoint_path(
    project_slug: str, experiment_id: str, global_step: int, checkpoint_id: str
) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    eid = _require_match(TIMESTAMP_ID_RE, experiment_id, "experiment_id")
    cid = _require_match(TIMESTAMP_ID_RE, checkpoint_id, "checkpoint_id")
    return _check_path_ceiling(
        f"{PUB_NAMESPACE}checkpoints/{slug}/{eid}/{step_bucket(global_step)}/{cid}.json"
    )


def build_contribution_path(
    project_slug: str, experiment_id: str, target_step: int, timestamp_id: str
) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    eid = _require_match(TIMESTAMP_ID_RE, experiment_id, "experiment_id")
    tid = _require_match(TIMESTAMP_ID_RE, timestamp_id, "timestamp_id")
    return _check_path_ceiling(
        f"{PUB_NAMESPACE}contributions/{slug}/{eid}/{step_bucket(target_step)}/{tid}.json"
    )


def build_attestation_path(project_slug: str, created_at_micros: int, timestamp_id: str) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    tid = _require_match(TIMESTAMP_ID_RE, timestamp_id, "timestamp_id")
    return _check_path_ceiling(
        f"{PUB_NAMESPACE}attestations/{slug}/{day_bucket(created_at_micros)}/{tid}.json"
    )


def build_release_path(project_slug: str, release_id: str) -> str:
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    rid = _require_match(SLUG_ID_RE, release_id, "release_id")
    return _check_path_ceiling(f"{PUB_NAMESPACE}releases/{slug}/{rid}.json")


def build_fork_path(parent_project_slug: str, timestamp_id: str) -> str:
    slug = _require_match(SLUG_ID_RE, parent_project_slug, "parent_project_slug")
    tid = _require_match(TIMESTAMP_ID_RE, timestamp_id, "timestamp_id")
    return _check_path_ceiling(f"{PUB_NAMESPACE}forks/{slug}/{tid}.json")


def build_common_knowledge_uri(owner_pubkey: str, storage_path: str) -> str:
    pk = _require_match(PUBKY_ID_RE, owner_pubkey, "owner_pubkey")
    parse_canonical_storage_path(storage_path)
    uri = f"pubky://{pk}{storage_path}"
    if len(uri) > MAX_URI_CODEPOINTS:
        raise PathContractError(f"URI exceeds {MAX_URI_CODEPOINTS} code points")
    return uri


def parse_canonical_storage_path(storage_path: str) -> tuple[str, dict[str, str]]:
    if not isinstance(storage_path, str):
        raise PathContractError("storage_path must be a string")
    _check_path_ceiling(storage_path)
    for schema_version, pattern in PATH_TEMPLATES:
        m = pattern.match(storage_path)
        if m:
            return schema_version, m.groupdict()
    raise PathContractError(f"invalid canonical Common Knowledge storage path: {storage_path!r}")


def parse_common_knowledge_uri(uri: str) -> ParsedCommonKnowledgeUri:
    if not isinstance(uri, str) or len(uri) > MAX_URI_CODEPOINTS:
        raise PathContractError(f"URI missing or exceeds {MAX_URI_CODEPOINTS} code points")
    if not uri.startswith("pubky://"):
        raise PathContractError(f"URI must start with 'pubky://': {uri!r}")
    rest = uri[len("pubky://") :]
    slash = rest.find("/")
    if slash != 52:
        raise PathContractError(f"invalid PubkyId host in URI: {uri!r}")
    owner = _require_match(PUBKY_ID_RE, rest[:52], "owner_pubkey")
    storage_path = rest[52:]
    schema_version, params = parse_canonical_storage_path(storage_path)
    return ParsedCommonKnowledgeUri(
        schema_version=schema_version,
        owner_pubkey=owner,
        storage_path=storage_path,
        params=params,
    )


def validate_relative_path(path: str, safe_only: bool = True) -> str:
    """Validate a canonical RelativePath / RelativeSafePath per common-knowledge-v1.md Sec 1.1 & 5.1."""
    if not isinstance(path, str) or not path or len(path) > 512:
        raise PathContractError(f"invalid relative path length: {path!r}")
    if path.startswith("/") or path.endswith("/") or "//" in path:
        raise PathContractError(f"relative path must not have leading/trailing/empty slashes: {path!r}")
    for ch in path:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or code in FROZEN_WHITESPACE or ch in "\\?%#":
            raise PathContractError(f"forbidden character {ch!r} in relative path {path!r}")

    segments = path.split("/")
    for seg in segments:
        if not seg or seg in {".", ".."}:
            raise PathContractError(f"forbidden path segment {seg!r} in {path!r}")
        if len(seg.encode("utf-8")) > 255:
            raise PathContractError(f"segment exceeds 255 UTF-8 bytes: {seg!r}")
        if seg.endswith(".") or seg.endswith(" "):
            raise PathContractError(f"segment has trailing dot or space: {seg!r}")
        stem = seg.split(".", 1)[0].upper()
        if stem in WINDOWS_RESERVED_STEMS:
            raise PathContractError(f"Windows reserved device name {seg!r} in {path!r}")
        if not re.match(r"\A[A-Za-z0-9._-]+\Z", seg):
            raise PathContractError(f"non-canonical characters in relative path segment {seg!r}")

    if safe_only:
        dot = segments[-1].rfind(".")
        if dot >= 0:
            ext = segments[-1][dot:].lower()
            if ext in BANNED_ARTIFACT_EXTENSIONS:
                raise PathContractError(f"banned artifact extension {ext!r} in {path!r}")
    return path


def check_bundle_path_collisions(paths: Sequence[str], safe_only: bool = True) -> None:
    """Reject empty bundles, exact duplicates, ASCII case-fold collisions, and NFC/NFD collisions."""
    if not paths:
        raise PathContractError("bundle path list must not be empty")
    seen_exact: set[str] = set()
    seen_fold: dict[str, str] = {}
    seen_nfc: dict[str, str] = {}
    seen_nfd: dict[str, str] = {}
    for p in paths:
        validate_relative_path(p, safe_only=safe_only)
        if p in seen_exact:
            raise PathContractError(f"duplicate relative path in bundle: {p!r}")
        seen_exact.add(p)
        folded = p.lower()
        if folded in seen_fold:
            raise PathContractError(
                f"ASCII case-fold collision between {seen_fold[folded]!r} and {p!r}"
            )
        seen_fold[folded] = p
        nfc = unicodedata.normalize("NFC", p)
        if nfc in seen_nfc:
            raise PathContractError(
                f"Unicode NFC collision between {seen_nfc[nfc]!r} and {p!r}"
            )
        seen_nfc[nfc] = p
        nfd = unicodedata.normalize("NFD", p)
        if nfd in seen_nfd:
            raise PathContractError(
                f"Unicode NFD collision between {seen_nfd[nfd]!r} and {p!r}"
            )
        seen_nfd[nfd] = p


def compute_bundle_merkle_blake3(entries: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical bundle_merkle_blake3 over sorted UTF-8 entries."""
    paths = [str(e["relative_path"]) for e in entries]
    check_bundle_path_collisions(paths, safe_only=False)
    sorted_entries = sorted(entries, key=lambda e: str(e["relative_path"]).encode("utf-8"))
    lines = [
        f"{e['relative_path']}\t{int(e['byte_length'])}\t{e['sha256']}\t{e['blake3']}\n"
        for e in sorted_entries
    ]
    return blake3.blake3("".join(lines).encode("utf-8")).hexdigest()


def crockford_encode_hash_id(digest_16b: bytes) -> str:
    """Encode 16 bytes into canonical 26-char uppercase Crockford Base32 HashId (val << 2)."""
    if len(digest_16b) != 16:
        raise PathContractError(f"HashId requires exactly 16 bytes, got {len(digest_16b)}")
    val = int.from_bytes(digest_16b, "big") << 2
    chars = []
    for shift in range(125, -1, -5):
        chars.append(CROCKFORD_ALPHABET[(val >> shift) & 0x1F])
    return "".join(chars)


def compute_dataset_id(
    author_pubkey: str, project_slug: str, shards_merkle_blake3_hex: str
) -> str:
    """Compute canonical 26-char HashId dataset_id per common-knowledge-v1.md Sec 2.1."""
    pk = _require_match(PUBKY_ID_RE, author_pubkey, "author_pubkey")
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    raw_merkle = bytes.fromhex(shards_merkle_blake3_hex)
    if len(raw_merkle) != 32:
        raise PathContractError("shards_merkle_blake3 must be 32 bytes hex")
    preimage = (
        b"common-knowledge-dataset-id-v1\x00"
        + pk.encode("utf-8")
        + b"\x00"
        + slug.encode("utf-8")
        + b"\x00"
        + raw_merkle
    )
    digest = blake3.blake3(preimage).digest()
    return crockford_encode_hash_id(digest[:16])


def compute_dataset_urn(author_pubkey: str, project_slug: str, dataset_id: str) -> str:
    pk = _require_match(PUBKY_ID_RE, author_pubkey, "author_pubkey")
    slug = _require_match(SLUG_ID_RE, project_slug, "project_slug")
    did = _require_match(HASH_ID_RE, dataset_id, "dataset_id")
    return f"urn:common-knowledge:dataset:{pk}/{slug}/{did}"


def _sha256_merkle_root(leaves: list[bytes], pad_leaf: bytes) -> bytes:
    if not leaves:
        raise PathContractError("cannot compute Merkle root over empty leaves")
    n = 1
    while n < len(leaves):
        n <<= 1
    layer = list(leaves) + [pad_leaf] * (n - len(leaves))
    while len(layer) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(layer), 2):
            nxt.append(hashlib.sha256(layer[i] + layer[i + 1]).digest())
        layer = nxt
    return layer[0]


def compute_bep52_merkle(data: bytes, piece_length: int) -> tuple[str | None, list[str]]:
    """Compute exact BEP 52 (pieces_root, piece_layers) with full blocks_per_piece tail padding."""
    block_size = 16_384
    if piece_length < block_size or piece_length > 67_108_864 or (piece_length & (piece_length - 1)) != 0:
        raise PathContractError(f"piece_length must be a power of 2 in [16384, 67108864]: {piece_length}")
    if len(data) == 0:
        return None, []
    if len(data) <= block_size:
        return hashlib.sha256(data).hexdigest(), []

    zero32 = b"\x00" * 32
    blocks = [
        hashlib.sha256(data[i : i + block_size]).digest()
        for i in range(0, len(data), block_size)
    ]
    blocks_per_piece = piece_length // block_size

    if len(data) <= piece_length:
        root = _sha256_merkle_root(blocks, zero32)
        return root.hex(), []

    # Multi-piece file: ALWAYS pad the final tail piece up to full blocks_per_piece with ZERO32.
    piece_hashes: list[bytes] = []
    for i in range(0, len(blocks), blocks_per_piece):
        chunk = blocks[i : i + blocks_per_piece]
        if len(chunk) < blocks_per_piece:
            chunk = chunk + [zero32] * (blocks_per_piece - len(chunk))
        piece_hashes.append(_sha256_merkle_root(chunk, zero32))

    zero_piece_hash = _sha256_merkle_root([zero32] * blocks_per_piece, zero32)
    root = _sha256_merkle_root(piece_hashes, zero_piece_hash)
    return root.hex(), [h.hex() for h in piece_hashes]
