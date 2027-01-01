# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge v1 signing, curator/revision authority, real BEP 52 infohashes, and acyclic bundles."""

from __future__ import annotations

import copy, hashlib, importlib.resources, os, site, stat, sys, time, urllib.parse
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.constants import RECORD_SIG_DOMAIN
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    CryptoContractError, MIN_TIMESTAMP_MICROS, b64url_encode_nopad, crockford_decode_timestamp_id,
    decode_canonical_ed25519_sig, ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict,
    record_canonical_blake3, verify_public_record_signature, z32_decode, z32_encode,
)
from ck_core.jcs import JsonContractError, assert_ijson_safe_integers, canonicalize_jcs, loads_strict_ijson
from ck_core.paths import (
    CROCKFORD_ALPHABET, build_dataset_path, compute_bep52_merkle, compute_bundle_merkle_blake3,
    compute_dataset_id, compute_dataset_urn, validate_relative_path,
)

DATASET_REVISION_SIG_DOMAIN = b"common-knowledge-dataset-revision-v1\x00"
RECORD_SIG_KEYS: frozenset[str] = frozenset({"alg", "signer", "canonicalization", "canonical_storage_path", "payload_blake3", "sig"})
DATASET_REVISION_KEYS: frozenset[str] = frozenset({
    "schema_version", "revision_seq", "project_slug", "curator_pubkey", "author_pubkey",
    "created_at", "parent_dataset_urn", "parent_dataset_blake3", "new_dataset_urn",
    "new_dataset_blake3", "rationale", "signature",
})
DEFAULT_MAX_JSON_BYTES = 16_777_216
APACHE_LICENSE_MIN_BYTES = 10_000
APACHE_LICENSE_SHA256 = "af784d229e04724f27f4d649a1cb20097083b7a74cbec3644daec765149cd4c9"
_DARWIN_OS_ROOT_LINKS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})


def crockford_encode_timestamp_id(unix_micros: int) -> str:
    if not isinstance(unix_micros, int) or isinstance(unix_micros, bool) or unix_micros < 0:
        raise ValueError(f"invalid unix_micros: {unix_micros!r}")
    val = unix_micros << 1
    if val >= (1 << 65):
        raise ValueError(f"unix_micros exceeds 64-bit TimestampId ceiling: {unix_micros}")
    out = "".join(CROCKFORD_ALPHABET[(val >> shift) & 0x1F] for shift in range(60, -1, -5))
    if crockford_decode_timestamp_id(out) != unix_micros:
        raise ValueError("TimestampId round-trip mismatch")
    return out


def pubkey_z32_from_seed(seed_32b: bytes) -> str:
    return z32_encode(ed25519_pubkey_from_seed(seed_32b))


def read_file_bounded_nofollow(path: Path, *, max_bytes: int = DEFAULT_MAX_JSON_BYTES) -> bytes:
    """Reject symlinks and enforce fstat byte cap BEFORE reading file bytes into memory."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        st0 = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"cannot lstat {path}: {exc}") from exc
    if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode):
        raise ValueError(f"refused non-regular or symlink file: {path}")
    if st0.st_size > max_bytes:
        raise ValueError(f"file {path} size {st0.st_size} exceeds {max_bytes}-byte cap")
    fd = os.open(path, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st0.st_dev, st0.st_ino):
            raise ValueError(f"TOCTOU or non-regular file opening {path}")
        if fst.st_size > max_bytes:
            raise ValueError(f"file {path} fstat size {fst.st_size} exceeds {max_bytes}-byte cap")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, min(65_536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file {path} exceeded {max_bytes}-byte cap during read")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _is_allowed_darwin_root_link(cur: Path) -> bool:
    if sys.platform != "darwin" or cur not in _DARWIN_OS_ROOT_LINKS:
        return False
    try:
        return os.readlink(cur) in {f"private/{cur.name}", f"/private/{cur.name}"}
    except OSError:
        return False


def assert_no_symlink_components(root: Path, rel_path: str | None = None) -> Path:
    """Walk ALL ancestors of abs(root) and every segment of rel_path rejecting symlinks and hardlinked targets."""
    abs_root = Path(os.path.abspath(root))
    cur = Path(abs_root.parts[0])
    for part in abs_root.parts[1:]:
        cur = cur / part
        if os.path.lexists(cur):
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode):
                if not _is_allowed_darwin_root_link(cur):
                    raise ValueError(f"symlink ancestor/root disallowed in output tree: {cur}")
            elif not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"non-directory ancestor/root disallowed: {cur}")
    if rel_path is not None:
        validate_relative_path(rel_path, safe_only=True)
        segs = rel_path.split("/")
        for idx, seg in enumerate(segs):
            cur = cur / seg
            if os.path.lexists(cur):
                st = os.lstat(cur)
                if stat.S_ISLNK(st.st_mode):
                    raise ValueError(f"symlink component disallowed in output tree: {cur}")
                if idx < len(segs) - 1 and not stat.S_ISDIR(st.st_mode):
                    raise ValueError(f"non-directory parent disallowed: {cur}")
                if idx == len(segs) - 1 and stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
                    raise ValueError(f"hardlinked output target disallowed (st_nlink={st.st_nlink}): {cur}")
        if abs_root.exists() and cur.parent.exists():
            if not cur.parent.resolve().is_relative_to(abs_root.resolve()):
                raise ValueError(f"output path escapes root {abs_root}: {cur}")
    return cur


def write_all_fd(fd: int, data: bytes) -> None:
    mv, written = memoryview(data), 0
    while written < len(mv):
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError("short os.write returned 0 bytes")
        written += n
    os.fsync(fd)


def write_file_nofollow(root: Path, rel_path: str, data: bytes) -> Path:
    """Reject ancestor/component symlinks BEFORE mkdir and reject hardlinks BEFORE truncating."""
    target = assert_no_symlink_components(root, rel_path)
    abs_root = Path(os.path.abspath(root))
    cur = Path(abs_root.parts[0])
    for part in (*abs_root.parts[1:], *rel_path.split("/")[:-1]):
        cur = cur / part
        if not os.path.lexists(cur):
            cur.mkdir(mode=0o755)
        else:
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode):
                if not _is_allowed_darwin_root_link(cur):
                    raise ValueError(f"symlink parent rejected: {cur}")
            elif not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"non-directory parent rejected: {cur}")
    # Open WITHOUT O_TRUNC so fstat checks S_ISREG and st_nlink == 1 BEFORE mutating target bytes!
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(target, flags, 0o644)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValueError(f"refused writing non-regular target: {target}")
        if fst.st_nlink > 1:
            raise ValueError(f"hardlinked output target disallowed (st_nlink={fst.st_nlink}): {target}")
        os.ftruncate(fd, 0)
        write_all_fd(fd, data)
    finally:
        os.close(fd)
    return target


def read_secret_file_nofollow(path: Path | str, *, max_bytes: int = 65_536) -> tuple[bytes, tuple[int, int]]:
    """Open secret file via O_NOFOLLOW enforcing regular file, st_nlink==1, uid==euid, mode==0o600, and bounded size."""
    p = Path(path)
    assert_no_symlink_components(p.parent, p.name)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        st0 = os.lstat(p)
    except OSError as exc:
        raise ValueError(f"cannot lstat secret file {p}: {exc}") from exc
    if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode):
        raise ValueError(f"refused non-regular or symlink secret file: {p}")
    fd = os.open(p, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st0.st_dev, st0.st_ino):
            raise ValueError(f"TOCTOU or non-regular secret file: {p}")
        if fst.st_nlink != 1:
            raise ValueError(f"hardlinked secret file disallowed (st_nlink={fst.st_nlink}): {p}")
        if hasattr(os, "geteuid") and fst.st_uid != os.geteuid():
            raise ValueError(f"secret file {p} owner uid {fst.st_uid} != effective uid {os.geteuid()}")
        perm = stat.S_IMODE(fst.st_mode)
        if perm != 0o600:
            raise ValueError(f"secret file {p} permissions {oct(perm)} must be strictly 0o600")
        if fst.st_size > max_bytes:
            raise ValueError(f"secret file {p} size {fst.st_size} exceeds {max_bytes}-byte cap")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, min(65_536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"secret file {p} exceeded {max_bytes}-byte cap during read")
            chunks.append(chunk)
        return b"".join(chunks), (int(fst.st_dev), int(fst.st_ino))
    finally:
        os.close(fd)


def atomic_write_file_nofollow(path: Path | str, data: bytes) -> Path:
    """Atomically write a file without following symlinks on parent, temp, or final target."""
    p = Path(path)
    target = assert_no_symlink_components(p.parent, p.name)
    if os.path.lexists(target):
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(f"refused atomic write over symlink, non-regular, or hardlinked target: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.{os.getpid()}.{time.time_ns()}.tmp"
    tmp_path = write_file_nofollow(target.parent, tmp_name, data)
    try:
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_seed_file_or_env(seed_file: str | None = None, *, env_var: str = "CK_SIGNER_SEED_HEX") -> bytes:
    if seed_file == "-":
        raw_txt = sys.stdin.read(256).strip()
    elif seed_file:
        raw_txt = read_file_bounded_nofollow(Path(seed_file), max_bytes=256).decode("utf-8").strip()
    else:
        raw_txt = (os.environ.get(env_var) or "").strip()
    if len(raw_txt) != 64:
        raise ValueError(f"expected 64-char hex 32-byte Ed25519 seed via --seed-file or {env_var}")
    try:
        return bytes.fromhex(raw_txt)
    except ValueError as exc:
        raise ValueError("invalid hex in Ed25519 seed") from exc


def read_apache_license_bytes(license_path: Path | None = None) -> bytes:
    """Resolve and SHA-256-verify the verbatim Apache-2.0 LICENSE file; fail closed if absent or altered."""
    explicit: list[Path] = []
    if license_path is not None:
        explicit.append(Path(license_path))
    if env_lic := os.environ.get("CK_LICENSE_PATH"):
        explicit.append(Path(env_lic))
    candidates: list[Path] = list(explicit)
    if not explicit:
        for pkg in ("ck_diloco", "ck_core"):
            try:
                ref = importlib.resources.files(pkg).joinpath("LICENSE")
                if isinstance(ref, Path):
                    candidates.append(ref)
            except Exception:
                pass
        here = Path(__file__).resolve()
        candidates.extend([
            Path(sys.prefix) / "share" / "common-knowledge" / "LICENSE",
            Path(site.USER_BASE) / "share" / "common-knowledge" / "LICENSE",
            here.parent.parent.parent / "LICENSE",
        ])
        for anc in here.parents:
            candidates.append(anc / "share" / "common-knowledge" / "LICENSE")
            candidates.append(anc / "LICENSE")
    for cand in candidates:
        if not os.path.lexists(cand):
            continue
        try:
            raw = read_file_bounded_nofollow(cand, max_bytes=65_536)
        except ValueError:
            continue
        if len(raw) >= APACHE_LICENSE_MIN_BYTES and hashlib.sha256(raw).hexdigest() == APACHE_LICENSE_SHA256:
            return raw
    raise FileNotFoundError("unable to locate verbatim Apache-2.0 LICENSE; reinstall package or set CK_LICENSE_PATH")


def bencode(obj: Any) -> bytes:
    if isinstance(obj, bool):
        raise TypeError("booleans are not valid bencode integers")
    if isinstance(obj, int):
        return f"i{obj}e".encode("ascii")
    if isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)
        return f"{len(raw)}:".encode("ascii") + raw
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return f"{len(raw)}:".encode("ascii") + raw
    if isinstance(obj, list):
        return b"l" + b"".join(bencode(x) for x in obj) + b"e"
    if isinstance(obj, Mapping):
        items = sorted(((k.encode("utf-8") if isinstance(k, str) else bytes(k), v) for k, v in obj.items()), key=lambda kv: kv[0])
        return b"d" + b"".join(bencode(k) + bencode(v) for k, v in items) + b"e"
    raise TypeError(f"unsupported bencode type: {type(obj).__name__}")


def build_bep52_v2_info_dict(torrent_name: str, files: Sequence[tuple[str, int, str | None]], piece_length: int, *, is_multi_file: bool) -> tuple[dict[bytes, Any], str]:
    if piece_length < 16_384 or piece_length > 67_108_864 or (piece_length & (piece_length - 1)) != 0 or not files:
        raise ValueError(f"invalid BEP 52 piece_length ({piece_length}) or empty file tree")
    file_tree: dict[bytes, Any] = {}
    for rel_path, byte_len, pieces_root in files:
        if byte_len < 0 or (byte_len > 0 and (not isinstance(pieces_root, str) or len(pieces_root) != 64)):
            raise ValueError(f"invalid BEP 52 entry for {rel_path!r}")
        leaf: dict[bytes, Any] = {b"length": int(byte_len)}
        if byte_len > 0 and pieces_root is not None:
            leaf[b"pieces root"] = bytes.fromhex(pieces_root)
        segs = [torrent_name] if (not is_multi_file and "/" not in rel_path) else rel_path.split("/")
        node = file_tree
        for seg in segs[:-1]:
            nxt = node.setdefault(seg.encode("utf-8"), {})
            if b"" in nxt:
                raise ValueError(f"BEP 52 path collision at {rel_path!r}")
            node = nxt
        leaf_k = segs[-1].encode("utf-8")
        if leaf_k in node:
            raise ValueError(f"duplicate BEP 52 file tree entry: {rel_path!r}")
        node[leaf_k] = {b"": leaf}
    info: dict[bytes, Any] = {b"file tree": file_tree, b"meta version": 2, b"name": torrent_name.encode("utf-8"), b"piece length": int(piece_length)}
    return info, hashlib.sha256(bencode(info)).hexdigest()


def verify_public_record_strict(record: Mapping[str, Any], *, fetched_uri: str | None = None, now_unix_us: int | None = None) -> str:
    sig = record.get("signature")
    if not isinstance(sig, Mapping) or set(sig.keys()) != RECORD_SIG_KEYS:
        raise CryptoContractError(f"signature envelope must have exact 6 keys {sorted(RECORD_SIG_KEYS)}")
    return verify_public_record_signature(record, fetched_uri=fetched_uri, now_unix_us=now_unix_us)


def sign_public_record(record_body: Mapping[str, Any], storage_path: str, seed_32b: bytes) -> dict[str, Any]:
    signer = pubkey_z32_from_seed(seed_32b)
    body = {k: copy.deepcopy(v) for k, v in record_body.items() if k != "signature"}
    try:
        assert_ijson_safe_integers(body)
    except JsonContractError as exc:
        raise CryptoContractError(str(exc)) from exc
    if body.get("author_pubkey") != signer:
        raise CryptoContractError("record_body.author_pubkey must equal signer derived from seed_32b")
    jcs_bytes = canonicalize_jcs(body)
    preimage = RECORD_SIG_DOMAIN + storage_path.encode("utf-8") + b"\x00" + jcs_bytes
    signed = dict(body)
    signed["signature"] = {
        "alg": "Ed25519", "signer": signer, "canonicalization": "JCS-RFC8785",
        "canonical_storage_path": storage_path, "payload_blake3": blake3.blake3(jcs_bytes).hexdigest(),
        "sig": b64url_encode_nopad(ed25519_sign(seed_32b, preimage)),
    }
    verify_public_record_strict(signed, fetched_uri=f"pubky://{signer}{storage_path}")
    return signed


def file_digests(data: bytes, piece_length: int = 262_144) -> dict[str, Any]:
    pieces_root, _ = compute_bep52_merkle(data, piece_length)
    return {"byte_length": len(data), "sha256": hashlib.sha256(data).hexdigest(), "blake3": blake3.blake3(data).hexdigest(), "pieces_root": pieces_root}


RFC2606_PLACEHOLDER_HOSTS: frozenset[str] = frozenset({
    "example.com", "example.org", "example.net", "example", "invalid", "test", "localhost",
})
RFC2606_PLACEHOLDER_SUFFIXES: tuple[str, ...] = (
    ".example.com", ".example.org", ".example.net", ".example", ".invalid", ".test", ".localhost",
)


def is_rfc2606_placeholder_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return h in RFC2606_PLACEHOLDER_HOSTS or h.endswith(RFC2606_PLACEHOLDER_SUFFIXES)


def validate_non_placeholder_https_url(url: str, *, allow_placeholder_locators: bool = False) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("locator URL must be a non-empty https:// URL")
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not host:
        raise ValueError(f"locator URL must be a valid https:// URL, got {url!r}")
    if not allow_placeholder_locators and is_rfc2606_placeholder_host(host):
        raise ValueError(
            f"RFC 2606 placeholder mirror host disallowed on new manifests: {host!r}; "
            "supply a real HTTPS mirror URL or pass allow_placeholder_locators=True for synthetic unit tests"
        )
    return url.strip()


def build_canonical_locators(
    *, torrent_name: str, infohash_v2: str, https_url: str, piece_length: int = 262_144,
    is_multi_file: bool = True, single_file_pieces_root: str | None = None,
    mirror_operator: str | None = None, web_seed_base: str | None = None,
    allow_placeholder_locators: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(infohash_v2, str) or len(infohash_v2) != 64:
        raise ValueError("infohash_v2 must be a 64-char lowercase hex SHA-256 BEP 52 infohash")
    clean_https_url = validate_non_placeholder_https_url(https_url, allow_placeholder_locators=allow_placeholder_locators)
    clean_web_seed = (
        validate_non_placeholder_https_url(web_seed_base, allow_placeholder_locators=allow_placeholder_locators)
        if web_seed_base is not None
        else clean_https_url
    )
    bt_loc: dict[str, Any] = {
        "scheme": "btih-v2", "infohash_v2": infohash_v2, "torrent_name": torrent_name,
        "piece_length": piece_length, "is_multi_file": is_multi_file,
        "magnet_uri": f"magnet:?xt=urn:btmh:1220{infohash_v2}&dn={torrent_name}",
        "web_seeds": [clean_web_seed],
    }
    if not is_multi_file:
        if not single_file_pieces_root:
            raise ValueError("single_file_pieces_root is required when is_multi_file=False")
        bt_loc["single_file_pieces_root"] = single_file_pieces_root
    https_loc: dict[str, Any] = {"scheme": "https", "url": clean_https_url, "supports_range": True, "bep19_webseed": True}
    if mirror_operator:
        https_loc["mirror_operator"] = mirror_operator
    return [bt_loc, https_loc]


def resolve_schemas_dir(schemas_dir: Path | None = None) -> Path:
    candidates: list[Path] = []
    if schemas_dir is not None:
        candidates.append(Path(schemas_dir))
    if env_dir := os.environ.get("CK_SCHEMAS_DIR"):
        candidates.append(Path(env_dir))
    for pkg in ("ck_diloco", "ck_core"):
        try:
            ref = importlib.resources.files(pkg).joinpath("schemas/v1")
            if isinstance(ref, Path):
                candidates.append(ref)
        except Exception:
            pass
    here = Path(__file__).resolve()
    candidates.extend([
        Path(sys.prefix) / "share" / "common-knowledge" / "schemas" / "v1",
        Path(site.USER_BASE) / "share" / "common-knowledge" / "schemas" / "v1",
        here.parent.parent.parent / "schemas" / "v1",
    ])
    for anc in here.parents:
        candidates.append(anc / "share" / "common-knowledge" / "schemas" / "v1")
        candidates.append(anc / "schemas" / "v1")
    for anc in (Path.cwd(), *Path.cwd().parents):
        candidates.append(anc / "schemas" / "v1")
    for cand in candidates:
        if (cand / "common-knowledge.common.v1.schema.json").is_file():
            return cand.resolve()
    raise FileNotFoundError("unable to locate Common Knowledge v1 schemas/v1; set CK_SCHEMAS_DIR")


@lru_cache(maxsize=4)
def _load_schema_cache(schemas_dir: str) -> tuple[dict[str, dict[str, Any]], Any]:
    sdir = Path(schemas_dir)
    schemas = {f: loads_strict_ijson(read_file_bounded_nofollow(sdir / f, max_bytes=1_048_576)) for f in EXPECTED_SCHEMA_FILENAMES}
    return schemas, build_schema_registry(schemas)


def validate_against_v1_schema(record: Mapping[str, Any], schema_version: str, schemas_dir: Path | None = None) -> None:
    schemas, registry = _load_schema_cache(str(resolve_schemas_dir(schemas_dir)))
    fname = f"{schema_version}.schema.json"
    if fname not in schemas:
        raise ValueError(f"unknown Common Knowledge schema_version: {schema_version!r}")
    make_ecma_validator(schemas[fname], registry).validate(dict(record))


def _assert_safe_numbers(value: Mapping[str, Any]) -> None:
    try:
        assert_ijson_safe_integers(value)
    except JsonContractError as exc:
        raise CryptoContractError(str(exc)) from exc


def create_dataset_revision_record(
    *, parent_dataset: Mapping[str, Any], new_dataset: Mapping[str, Any],
    revision_seq: int, curator_seed_32b: bytes, created_at_micros: int, rationale: str,
) -> dict[str, Any]:
    if not isinstance(revision_seq, int) or isinstance(revision_seq, bool) or revision_seq < 1:
        raise CryptoContractError("revision_seq must be integer >= 1")
    if not isinstance(created_at_micros, int) or isinstance(created_at_micros, bool) or created_at_micros < MIN_TIMESTAMP_MICROS:
        raise CryptoContractError("invalid DatasetRevisionRecord created_at")
    curator_pk = pubkey_z32_from_seed(curator_seed_32b)
    p_b3 = verify_dataset_manifest_authority(parent_dataset, expected_curator_pubkey=curator_pk)
    n_b3 = verify_dataset_manifest_authority(new_dataset, expected_curator_pubkey=curator_pk)
    if p_b3 == n_b3:
        raise CryptoContractError("DatasetRevisionRecord new_dataset must differ from parent_dataset")
    if parent_dataset["project_slug"] != new_dataset["project_slug"]:
        raise CryptoContractError("DatasetRevisionRecord cannot cross project_slug boundaries")
    if int(new_dataset["created_at"]) < int(parent_dataset["created_at"]) or created_at_micros < int(new_dataset["created_at"]):
        raise CryptoContractError("DatasetRevisionRecord timestamps must be monotonic (parent <= new <= revision)")
    rat = str(rationale).strip()
    if not rat:
        raise CryptoContractError("DatasetRevisionRecord rationale must be non-empty")
    body = {
        "schema_version": "common-knowledge.dataset-revision.v1", "revision_seq": revision_seq,
        "project_slug": str(new_dataset["project_slug"]), "curator_pubkey": curator_pk, "author_pubkey": curator_pk,
        "created_at": created_at_micros, "parent_dataset_urn": str(parent_dataset["dataset_urn"]),
        "parent_dataset_blake3": p_b3, "new_dataset_urn": str(new_dataset["dataset_urn"]),
        "new_dataset_blake3": n_b3, "rationale": rat,
    }
    _assert_safe_numbers(body)
    sig = b64url_encode_nopad(ed25519_sign(curator_seed_32b, DATASET_REVISION_SIG_DOMAIN + canonicalize_jcs(body)))
    rec = dict(body)
    rec["signature"] = {"alg": "Ed25519", "signer": curator_pk, "canonicalization": "JCS-RFC8785", "sig": sig}
    verify_dataset_revision_record(rec, parent_dataset=parent_dataset, new_dataset=new_dataset, expected_curator_pubkey=curator_pk)
    return rec


def verify_dataset_revision_record(
    revision: Mapping[str, Any], *, parent_dataset: Mapping[str, Any],
    new_dataset: Mapping[str, Any], expected_curator_pubkey: str | None = None,
) -> str:
    _assert_safe_numbers(revision)
    if not isinstance(revision, Mapping) or set(revision.keys()) != DATASET_REVISION_KEYS:
        raise CryptoContractError("DatasetRevisionRecord failed closed-world key check")
    if revision.get("schema_version") != "common-knowledge.dataset-revision.v1":
        raise CryptoContractError("invalid DatasetRevisionRecord schema_version")
    rev_seq, rev_ts = revision.get("revision_seq"), revision.get("created_at")
    if not isinstance(rev_seq, int) or isinstance(rev_seq, bool) or rev_seq < 1:
        raise CryptoContractError("DatasetRevisionRecord revision_seq must be integer >= 1")
    if not isinstance(rev_ts, int) or isinstance(rev_ts, bool) or rev_ts < MIN_TIMESTAMP_MICROS:
        raise CryptoContractError("DatasetRevisionRecord created_at invalid")
    if not isinstance(revision.get("rationale"), str) or not revision["rationale"].strip():
        raise CryptoContractError("DatasetRevisionRecord rationale must be non-empty string")
    curator = str(revision["curator_pubkey"])
    if revision["author_pubkey"] != curator or (expected_curator_pubkey is not None and curator != expected_curator_pubkey):
        raise CryptoContractError("DatasetRevisionRecord curator/author mismatch")
    p_b3 = verify_dataset_manifest_authority(parent_dataset, expected_curator_pubkey=curator)
    n_b3 = verify_dataset_manifest_authority(new_dataset, expected_curator_pubkey=curator)
    if p_b3 == n_b3:
        raise CryptoContractError("DatasetRevisionRecord cycle: parent_dataset_blake3 == new_dataset_blake3")
    if not (parent_dataset["project_slug"] == new_dataset["project_slug"] == revision["project_slug"]):
        raise CryptoContractError("DatasetRevisionRecord cross-project lineage rejected")
    if int(new_dataset["created_at"]) < int(parent_dataset["created_at"]) or rev_ts < int(new_dataset["created_at"]):
        raise CryptoContractError("DatasetRevisionRecord timestamps not monotonic")
    if (
        revision["parent_dataset_urn"] != parent_dataset["dataset_urn"] or revision["parent_dataset_blake3"] != p_b3
        or revision["new_dataset_urn"] != new_dataset["dataset_urn"] or revision["new_dataset_blake3"] != n_b3
    ):
        raise CryptoContractError("DatasetRevisionRecord lineage binding mismatch")
    sig_obj = revision["signature"]
    if not isinstance(sig_obj, Mapping) or set(sig_obj.keys()) != {"alg", "signer", "canonicalization", "sig"}:
        raise CryptoContractError("DatasetRevisionRecord signature failed closed-world check")
    if sig_obj["alg"] != "Ed25519" or sig_obj["canonicalization"] != "JCS-RFC8785" or sig_obj["signer"] != curator:
        raise CryptoContractError("DatasetRevisionRecord signer/alg mismatch")
    unsigned = {k: v for k, v in revision.items() if k != "signature"}
    ed25519_verify_strict(z32_decode(curator, 32), decode_canonical_ed25519_sig(str(sig_obj["sig"])), DATASET_REVISION_SIG_DOMAIN + canonicalize_jcs(unsigned))
    return record_canonical_blake3(revision)


def verify_dataset_manifest_authority(
    manifest: Mapping[str, Any], *, expected_curator_pubkey: str | None = None,
    parent_dataset: Mapping[str, Any] | None = None, revision_record: Mapping[str, Any] | None = None,
    schemas_dir: Path | None = None,
) -> str:
    try:
        validate_against_v1_schema(manifest, "common-knowledge.dataset.v1", schemas_dir=schemas_dir)
    except Exception as exc:
        raise CryptoContractError(f"DatasetManifest failed v1 schema validation: {exc}") from exc
    digest = verify_public_record_strict(manifest)
    author, slug = str(manifest["author_pubkey"]), str(manifest["project_slug"])
    if expected_curator_pubkey is not None and author != expected_curator_pubkey:
        raise CryptoContractError(f"DatasetManifest author_pubkey {author!r} != expected curator {expected_curator_pubkey!r}")
    computed_merkle = compute_bundle_merkle_blake3(manifest["shards"])
    if computed_merkle != manifest["shards_merkle_blake3"]:
        raise CryptoContractError("DatasetManifest shards_merkle_blake3 mismatch")
    expected_id = compute_dataset_id(author, slug, computed_merkle)
    if manifest["dataset_id"] != expected_id:
        raise CryptoContractError("DatasetManifest dataset_id mismatch against recomputed curator HashId")
    expected_urn = compute_dataset_urn(author, slug, expected_id)
    if manifest["dataset_urn"] != expected_urn:
        raise CryptoContractError("DatasetManifest dataset_urn mismatch (cross-curator URN rejected)")
    if manifest["signature"]["canonical_storage_path"] != build_dataset_path(slug, expected_id):
        raise CryptoContractError("DatasetManifest canonical_storage_path mismatch")
    from ck_core.constants import PUBLIC_DOMAIN_SPDX
    from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves
    attr_spdx = frozenset({"CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0"})
    for sh in manifest.get("shards", ()):
        pv = sh.get("provenance") if isinstance(sh, Mapping) else None
        if not isinstance(pv, Mapping):
            raise CryptoContractError("DatasetManifest shard missing provenance")
        lic, pd = pv.get("license_spdx"), pv.get("public_domain_provenance")
        expr, leaves = pv.get("license_expression"), pv.get("license_spdx_leaves")
        try:
            if expr is not None or leaves is not None:
                if not isinstance(expr, str) or not isinstance(leaves, list) or not leaves or not all(isinstance(x, str) for x in leaves):
                    raise CryptoContractError("DatasetManifest shard requires both license_expression and non-empty string license_spdx_leaves")
                sorted_u = sorted(set(leaves))
                if leaves != sorted_u or lic not in sorted_u or expr != " AND ".join(sorted_u):
                    raise CryptoContractError("DatasetManifest shard license_spdx_leaves / license_expression must be sorted unique canonical AND")
                _, parsed_leaves = evaluate_spdx_no_denied_leaves(expr, category="dataset_and_base_weights", public_domain_provenance=pd)
                if parsed_leaves != frozenset(sorted_u):
                    raise CryptoContractError("DatasetManifest shard license_spdx_leaves inconsistent with parsed expression")
                if bool(parsed_leaves & attr_spdx) and (not isinstance(pv.get("attribution_file_path"), str) or not isinstance(pv.get("copyright_notice"), str)):
                    raise CryptoContractError("DatasetManifest conjunctive attribution shard missing attribution_file_path or copyright_notice")
                if bool(parsed_leaves & PUBLIC_DOMAIN_SPDX) and pd is None:
                    raise CryptoContractError("DatasetManifest conjunctive public-domain shard missing public_domain_provenance")
            else:
                evaluate_spdx_no_denied_leaves(str(lic or ""), category="dataset_and_base_weights", public_domain_provenance=pd)
        except SpdxError as exc:
            raise CryptoContractError(f"DatasetManifest shard provenance SPDX check failed: {exc}") from exc
    from ck_core.key_lifecycle import verify_dataset_role_profile
    verify_dataset_role_profile(manifest)
    if revision_record is not None:
        if parent_dataset is None:
            raise CryptoContractError("parent_dataset required to verify DatasetRevisionRecord")
        verify_dataset_revision_record(revision_record, parent_dataset=parent_dataset, new_dataset=manifest, expected_curator_pubkey=expected_curator_pubkey or author)
    return digest


def _check_checkpoint_lineage_dag(records: Sequence[Mapping[str, Any]]) -> None:
    ckpts_by_b3, ckpts_by_uri = {}, {}
    for rec in records:
        if rec.get("schema_version") == "common-knowledge.checkpoint.v1":
            b3 = record_canonical_blake3(rec)
            ckpts_by_b3[b3] = rec
            ckpts_by_uri[f"pubky://{rec['author_pubkey']}{rec['signature']['canonical_storage_path']}"] = rec
    for b3, rec in ckpts_by_b3.items():
        visited, cur = {b3}, rec
        while cur.get("parent_checkpoint_blake3") is not None:
            pb3, puri = str(cur["parent_checkpoint_blake3"]), str(cur.get("parent_checkpoint_uri") or "")
            if pb3 in visited:
                raise CryptoContractError("checkpoint parent lineage cycle detected in records_bundle.jsonl")
            parent = ckpts_by_b3.get(pb3) or ckpts_by_uri.get(puri)
            if parent is None:
                break
            if record_canonical_blake3(parent) != pb3:
                raise CryptoContractError("parent_checkpoint_uri disagrees with parent_checkpoint_blake3 in records_bundle")
            if str(cur.get("project_uri")) == str(parent.get("project_uri")):
                if int(parent["checkpoint_seq"]) >= int(cur["checkpoint_seq"]) or int(parent["global_step"]) >= int(cur["global_step"]):
                    raise CryptoContractError("non-monotonic checkpoint_seq or global_step in records_bundle parent lineage")
            else:
                if (
                    int(cur["checkpoint_seq"]) != 1
                    or int(cur["global_step"]) < int(parent["global_step"])
                    or str(cur.get("experiment_uri")) == str(parent.get("experiment_uri"))
                ):
                    raise CryptoContractError("invalid cross-project fork anchor in records_bundle parent lineage")
            visited.add(pb3)
            cur = parent


def _validate_bundled_record_schema(rec: Mapping[str, Any], *, schemas_dir: Path | None = None) -> None:
    sv = rec.get("schema_version")
    if not isinstance(sv, str) or not sv:
        raise CryptoContractError("bundled record missing schema_version")
    try:
        validate_against_v1_schema(rec, sv, schemas_dir=schemas_dir)
    except Exception as exc:
        raise CryptoContractError(f"bundled record {sv!r} failed v1 schema validation: {exc}") from exc


def serialize_records_bundle_jsonl(
    records: Sequence[Mapping[str, Any]], *, forbidden_storage_path: str | None = None,
    forbidden_author_pubkey: str | None = None,
    forbidden_record_blake3: str | None = None, schemas_dir: Path | None = None,
) -> bytes:
    verified: list[tuple[tuple[bytes, bytes], bytes]] = []
    seen_keys: set[tuple[str, str]] = set()
    for rec in records:
        rec_b3 = verify_public_record_strict(rec)
        if rec.get("schema_version") == "common-knowledge.dataset.v1":
            verify_dataset_manifest_authority(rec, schemas_dir=schemas_dir)
        else:
            _validate_bundled_record_schema(rec, schemas_dir=schemas_dir)
        spath, author = str(rec["signature"]["canonical_storage_path"]), str(rec["author_pubkey"])
        if forbidden_storage_path is not None and spath == forbidden_storage_path and (forbidden_author_pubkey is None or author == forbidden_author_pubkey):
            raise CryptoContractError("meta/records_bundle.jsonl must NEVER contain the current CheckpointManifest")
        if forbidden_record_blake3 is not None and rec_b3 == forbidden_record_blake3:
            raise CryptoContractError("meta/records_bundle.jsonl self-hash cycle detected")
        key = (spath, author)
        if key in seen_keys:
            raise CryptoContractError(f"duplicate canonical record URI in records_bundle: pubky://{author}{spath}")
        seen_keys.add(key)
        verified.append(((spath.encode("utf-8"), author.encode("utf-8")), canonicalize_jcs(dict(rec))))
    _check_checkpoint_lineage_dag(records)
    verified.sort(key=lambda item: item[0])
    return b"".join(line + b"\n" for _, line in verified)


def validate_records_bundle_acyclic(
    raw: bytes, *, forbidden_storage_path: str | None = None,
    forbidden_author_pubkey: str | None = None,
    forbidden_record_blake3: str | None = None,
    forbidden_checkpoint_id: str | None = None, max_bytes: int = DEFAULT_MAX_JSON_BYTES, schemas_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if len(raw) > max_bytes:
        raise CryptoContractError(f"records_bundle.jsonl size {len(raw)} exceeds {max_bytes}-byte cap")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise CryptoContractError(f"records_bundle.jsonl invalid UTF-8: {exc}") from exc
    parsed: list[dict[str, Any]] = []
    prev_key: tuple[bytes, bytes] | None = None
    for idx, line in enumerate(ln for ln in text.splitlines() if ln.strip()):
        if len(line.encode("utf-8")) > 4_194_304:
            raise CryptoContractError(f"records_bundle.jsonl line {idx} exceeds 4 MiB")
        rec = loads_strict_ijson(line, reject_unsafe_ints=True)
        if not isinstance(rec, dict):
            raise CryptoContractError(f"records_bundle.jsonl line {idx} must be a JSON object")
        rec_b3 = verify_public_record_strict(rec)
        if rec.get("schema_version") == "common-knowledge.dataset.v1":
            verify_dataset_manifest_authority(rec, schemas_dir=schemas_dir)
        else:
            _validate_bundled_record_schema(rec, schemas_dir=schemas_dir)
        spath, author = str(rec["signature"]["canonical_storage_path"]), str(rec["author_pubkey"])
        key_b = (spath.encode("utf-8"), author.encode("utf-8"))
        if prev_key is not None and key_b <= prev_key:
            raise CryptoContractError("records_bundle.jsonl (canonical_storage_path, author_pubkey) keys must be strictly ascending unique UTF-8 bytes")
        prev_key = key_b
        if forbidden_storage_path is not None and spath == forbidden_storage_path and (forbidden_author_pubkey is None or author == forbidden_author_pubkey):
            raise CryptoContractError("records_bundle.jsonl contains current CheckpointManifest path (cycle)")
        if forbidden_record_blake3 is not None and rec_b3 == forbidden_record_blake3:
            raise CryptoContractError("records_bundle.jsonl contains current CheckpointManifest digest (cycle)")
        if forbidden_checkpoint_id is not None and rec.get("schema_version") == "common-knowledge.checkpoint.v1" and rec.get("checkpoint_id") == forbidden_checkpoint_id and (forbidden_author_pubkey is None or author == forbidden_author_pubkey):
            raise CryptoContractError("records_bundle.jsonl contains current checkpoint_id (cycle)")
        parsed.append(rec)
    _check_checkpoint_lineage_dag(parsed)
    return parsed


def canonical_record_digest(record: Mapping[str, Any]) -> str:
    return record_canonical_blake3(record)
