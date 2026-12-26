# SPDX-License-Identifier: Apache-2.0
"""Four-slot crash-atomic zero-pickle checkpointing with streaming 2 GiB verification, mmap resume, WAL journal, and real SBOM."""

from __future__ import annotations

import hashlib, importlib.metadata as importlib_metadata, json, math, mmap, os, re, shutil, stat, struct, tempfile, uuid
from collections.abc import Iterator, Mapping as MappingABC, Sequence as SequenceABC
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3, numpy as np
from jsonschema import ValidationError

from ck_core.constants import (
    BANNED_ARTIFACT_EXTENSIONS, BANNED_PACKAGE_EXACT, BANNED_PACKAGE_PREFIXES,
    DATASET_AND_BASE_WEIGHTS_SPDX, PUBLIC_DOMAIN_SPDX, SAFETENSORS_HEADER_HARD_CAP,
    THIRD_PARTY_CODE_SPDX,
)
from ck_core.crypto import CryptoContractError, record_canonical_blake3, verify_publisher_authorization
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import _sha256_merkle_root, build_checkpoint_path, compute_bundle_merkle_blake3, step_bucket, validate_relative_path
from ck_core.spdx import (
    SpdxError, _Parser, _ast_has_denied_leaf, _eval_candidates, _tokenize,
    canonicalize_pep503, evaluate_spdx_no_denied_leaves, evaluate_spdx_with_leaves,
)
from ck_core.validators import ArtifactValidationError, MAX_SOURCE_FILE_BYTES, MAX_SOURCE_TREE_BYTES, MAX_SOURCE_TREE_FILES, MAX_TENSOR_NUMEL, SAFETENSORS_DTYPE_BYTES, _max_json_depth, reject_banned_magic_and_polyglots, validate_safetensors_bytes, validate_unpacked_source_tree
from ck_diloco.codec import CodecValidationError, _check_bf16_bytes_finite, decode_safetensors_dict, encode_safetensors_dict, pack_f32_bytes, unpack_f32_bytes
from ck_diloco.records import assert_no_symlink_components, build_bep52_v2_info_dict, build_canonical_locators, crockford_encode_timestamp_id, file_digests, pubkey_z32_from_seed, read_apache_license_bytes, read_file_bounded_nofollow, serialize_records_bundle_jsonl, sign_public_record, validate_against_v1_schema, validate_non_placeholder_https_url, validate_records_bundle_acyclic, verify_dataset_manifest_authority, verify_public_record_strict, write_file_nofollow

_PKG_DIR = Path(__file__).resolve().parent
_CK_DILOCO_MODULES = ("__init__.py", "checkpoint.py", "cli.py", "codec.py", "daemon.py", "parity.py", "records.py", "runner.py", "sparseloco.py", "spdx_gate.py", "transport.py")
RING1_CHECKPOINT_ROLES: frozenset[str] = frozenset({"model_weights", "outer_optimizer_state", "inner_optimizer_state", "error_feedback_residuals", "data_stream_cursor", "rng_state", "lora_adapter", "config", "source_file", "sbom_cyclonedx", "license_text", "records_bundle"})
_SBOM_PURL_RE = re.compile(r"\Apkg:[a-z][a-z0-9.+-]*/(?:[^/@?#]+/)?([^/@?#]+)@[^?#\s]+\Z")
_SBOM_HASH_LENS = {"SHA-256": 64, "SHA-384": 96, "SHA-512": 128}
_HEX_LOWER_RE = re.compile(r"\A[0-9a-f]+\Z")
DEFAULT_MAX_CKPT_FILE_BYTES, DEFAULT_MAX_TENSOR_BYTES, DEFAULT_MAX_MATERIALIZE_BYTES = 16_777_216, 2_147_483_648, 67_108_864
_FLOAT_DTYPES, _ZERO32, _HEX64_RE = frozenset({"F32", "BF16", "F16", "F64", "F8_E5M2", "F8_E4M3"}), b"\x00" * 32, re.compile(r"\A[0-9a-f]{64}\Z")


class CheckpointError(ValueError):
    """Raised when a 4-slot checkpoint fails integrity, trust-anchor auth, acyclicity, or schema checks."""
    def __init__(self, message: str, *, stages: Mapping[str, bool] | None = None) -> None:
        super().__init__(message)
        self.stages: dict[str, bool] = dict(stages or {"schema_valid": False, "zero_pickle_verified": False, "bundle_hashes_verified": False, "state_roles_complete": False, "publisher_authorized": False})


class _F32MmapView(SequenceABC):
    """Read-only F32 Sequence[float] backed by a verified mmap safetensors slice without pinning live memoryviews."""
    def __init__(self, mm: mmap.mmap, start: int, end: int) -> None:
        self._mm, self._start, self._end, self._n = mm, start, end, (end - start) // 4
    def __len__(self) -> int: return self._n
    def __getitem__(self, idx: int | slice) -> Any:
        if isinstance(idx, slice): return [struct.unpack_from("<f", self._mm, self._start + i * 4)[0] for i in range(*idx.indices(self._n))]
        i = idx + self._n if idx < 0 else idx
        if not (0 <= i < self._n): raise IndexError(idx)
        return struct.unpack_from("<f", self._mm, self._start + i * 4)[0]
    def __iter__(self) -> Iterator[float]:
        pos = self._start
        while pos < self._end:
            nxt = min(self._end, pos + 16_384)
            chunk = self._mm[pos:nxt]
            for (v,) in struct.iter_unpack("<f", chunk):
                yield v
            pos = nxt
    def to_list(self) -> list[float]:
        return [v for (v,) in struct.iter_unpack("<f", self._mm[self._start : self._end])]
    def __deepcopy__(self, memo: dict[int, Any]) -> list[float]: return self.to_list()


def _fd_on_readonly_mount(fd: int) -> bool:
    return hasattr(os, "fstatvfs") and bool(os.fstatvfs(fd).f_flag & getattr(os, "ST_RDONLY", 1))


def _is_allowed_checkpoint_hardlink(st: os.stat_result, allow_readonly_cas_hardlinks: bool) -> bool:
    if st.st_nlink <= 1: return True
    return allow_readonly_cas_hardlinks and stat.S_ISREG(st.st_mode) and (st.st_mode & 0o222) == 0 and ((not hasattr(os, "geteuid")) or st.st_uid == os.geteuid())


def _read_checkpoint_file_nofollow(path: Path, *, max_bytes: int, allow_readonly_cas_hardlinks: bool = False) -> tuple[bytes, int]:
    try: st0 = os.lstat(path)
    except OSError as exc: raise ValueError(f"cannot lstat {path}: {exc}") from exc
    if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode) or not _is_allowed_checkpoint_hardlink(st0, allow_readonly_cas_hardlinks) or st0.st_size > max_bytes:
        raise ValueError(f"disallowed or oversized checkpoint file: {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st0.st_dev, st0.st_ino) or not _is_allowed_checkpoint_hardlink(fst, allow_readonly_cas_hardlinks) or fst.st_size > max_bytes:
            raise ValueError(f"TOCTOU or disallowed checkpoint file opening {path}")
        chunks, total = [], 0
        while chunk := os.read(fd, min(65_536, max_bytes + 1 - total)):
            total += len(chunk)
            if total > max_bytes: raise ValueError(f"file {path} exceeded {max_bytes}-byte cap during read")
            chunks.append(chunk)
        return b"".join(chunks), int(fst.st_mode)
    finally: os.close(fd)


def _validate_inmemory_source_files(loaded_raw: Mapping[str, bytes], loaded_modes: Mapping[str, int]) -> None:
    src_rels = sorted(r for r in loaded_raw if r.startswith("src/"))
    if len(src_rels) > MAX_SOURCE_TREE_FILES: raise ArtifactValidationError(f"unpacked source tree exceeds {MAX_SOURCE_TREE_FILES}-file cap")
    total_bytes = 0
    for rel in src_rels:
        sub_rel, raw = rel[4:], loaded_raw[rel]; validate_relative_path(sub_rel, safe_only=True)
        if Path(sub_rel).suffix.lower() in BANNED_ARTIFACT_EXTENSIONS: raise ArtifactValidationError(f"banned extension in unpacked source tree: {sub_rel}")
        if (loaded_modes.get(rel, 0) & 0o111) != 0: raise ArtifactValidationError(f"executable file disallowed: {sub_rel}")
        if len(raw) > MAX_SOURCE_FILE_BYTES: raise ArtifactValidationError(f"file exceeds {MAX_SOURCE_FILE_BYTES}-byte per-file cap: {sub_rel}")
        total_bytes += len(raw)
        if total_bytes > MAX_SOURCE_TREE_BYTES: raise ArtifactValidationError(f"unpacked source tree exceeds {MAX_SOURCE_TREE_BYTES}-byte cap")
        reject_banned_magic_and_polyglots(raw)
        if b"\x00" in raw: raise ArtifactValidationError(f"NUL byte rejected in unpacked UTF-8 source file: {sub_rel}")
        try: raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc: raise ArtifactValidationError(f"invalid UTF-8 in unpacked source file {sub_rel}: {exc}") from exc


class _VerifiedPrivateMmapSnapshot:
    """Owned private temporary-file (or verified ST_RDONLY dup fd) snapshot from single-pass hashing."""
    def __init__(self, tmp_file: Any | None, expected_size: int, *, ro_fd: int | None = None) -> None:
        self._tmp_file, self._ro_fd, self.expected_size = tmp_file, ro_fd, expected_size
    @property
    def is_ro_mount(self) -> bool: return self._ro_fd is not None
    def fileno(self) -> int:
        if self._ro_fd is not None: return self._ro_fd
        return self._tmp_file.fileno()
    def close(self) -> None:
        if self._ro_fd is not None:
            try: os.close(self._ro_fd)
            except OSError: pass
            self._ro_fd = None
        if self._tmp_file is not None:
            try: self._tmp_file.close()
            except OSError: pass
            self._tmp_file = None


class MmapSafetensorsDict(MappingABC):
    """Lazy mmap-backed F32 state-dict view supporting verified checkpoints up to 2 GiB without list OOM."""
    def __init__(self, path: Path, *, include_prefix: str | None = None, exclude_prefix: str | None = None, strip_prefix: str | None = None, skip_keys: frozenset[str] = frozenset(), allow_readonly_cas_hardlinks: bool = False, _verified_snapshot: _VerifiedPrivateMmapSnapshot | None = None) -> None:
        if _verified_snapshot is not None:
            if not isinstance(_verified_snapshot, _VerifiedPrivateMmapSnapshot):
                raise CheckpointError(f"unsafe private mmap snapshot for {path}")
            vfd = _verified_snapshot.fileno(); st = os.fstat(vfd)
            if _verified_snapshot.is_ro_mount:
                ok_snap = stat.S_ISREG(st.st_mode) and _fd_on_readonly_mount(vfd)
            else:
                nlink_ok = (st.st_nlink == 0) if os.name == "posix" else (st.st_nlink in (0, 1))
                ok_snap = stat.S_ISREG(st.st_mode) and nlink_ok
            if not ok_snap or st.st_size != _verified_snapshot.expected_size or not (10 <= st.st_size <= DEFAULT_MAX_TENSOR_BYTES):
                raise CheckpointError(f"unsafe private mmap descriptor for {path}")
            self._mm = mmap.mmap(vfd, 0, access=mmap.ACCESS_READ)
        else:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            priv_tmp: Any | None = None
            try:
                st = os.fstat(fd); on_ro = _fd_on_readonly_mount(fd)
                if on_ro:
                    ro_hl_ok = st.st_nlink <= 1 or _is_allowed_checkpoint_hardlink(st, allow_readonly_cas_hardlinks)
                    if not stat.S_ISREG(st.st_mode) or not ro_hl_ok or not (10 <= st.st_size <= DEFAULT_MAX_TENSOR_BYTES):
                        raise CheckpointError(f"unsafe mmap safetensors target: {path}")
                    self._mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                else:
                    # Never mmap a writable-FS inode directly; reject CAS hardlinks on path-open and snapshot single-link files privately.
                    if allow_readonly_cas_hardlinks or not stat.S_ISREG(st.st_mode) or st.st_nlink > 1 or not (10 <= st.st_size <= DEFAULT_MAX_TENSOR_BYTES):
                        raise CheckpointError(f"unsafe mmap safetensors target: {path}")
                    priv_tmp = tempfile.TemporaryFile()
                    copied = 0
                    while chunk := os.read(fd, 262_144):
                        copied += len(chunk)
                        if copied > st.st_size: raise CheckpointError(f"TOCTOU size growth reading mmap safetensors target: {path}")
                        priv_tmp.write(chunk)
                    priv_tmp.flush()
                    pst = os.fstat(priv_tmp.fileno())
                    if copied != st.st_size or pst.st_size != st.st_size or (os.name == "posix" and pst.st_nlink != 0):
                        raise CheckpointError(f"private mmap snapshot mismatch for {path}")
                    self._mm = mmap.mmap(priv_tmp.fileno(), 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
                if priv_tmp is not None: priv_tmp.close()
        hdr_len = int(struct.unpack_from("<Q", self._mm, 0)[0]); base = 8 + hdr_len
        hdr = loads_strict_ijson(self._mm[8:base]); self._entries: dict[str, tuple[list[int], int, int]] = {}
        for k, v in hdr.items():
            if k == "__metadata__" or k in skip_keys or (include_prefix and not k.startswith(include_prefix)) or (exclude_prefix and k.startswith(exclude_prefix)):
                continue
            if v["dtype"] != "F32":
                self.close(); raise CheckpointError(f"expected F32 checkpoint tensor for {k!r}, got {v['dtype']!r}")
            out_k = k[len(strip_prefix) :] if (strip_prefix and k.startswith(strip_prefix)) else k
            self._entries[out_k] = (list(v["shape"]), base + int(v["data_offsets"][0]), base + int(v["data_offsets"][1]))
    def __enter__(self) -> MmapSafetensorsDict: return self
    def __exit__(self, *_: Any) -> None: self.close()
    def __getitem__(self, key: str) -> tuple[list[int], _F32MmapView]:
        sh, s0, s1 = self._entries[key]; return list(sh), _F32MmapView(self._mm, s0, s1)
    def __iter__(self) -> Iterator[str]: return iter(self._entries)
    def __len__(self) -> int: return len(self._entries)
    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, tuple[list[int], list[float]]]:
        return {k: (list(sh), _F32MmapView(self._mm, s0, s1).to_list()) for k, (sh, s0, s1) in self._entries.items()}
    def close(self) -> None:
        if getattr(self, "_mm", None) is not None and not self._mm.closed:
            self._mm.close()
    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class StreamingBep52Hasher:
    """O(piece_length)-RAM streaming SHA-256, BLAKE3, and exact BEP 52 pieces_root computer."""
    def __init__(self, piece_length: int = 262_144) -> None:
        self.piece_length, self.blocks_per_piece = piece_length, piece_length // 16_384
        self._sha, self._b3, self.byte_length, self._buf, self._first_blocks, self._piece_hashes = hashlib.sha256(), blake3.blake3(), 0, bytearray(), None, []

    def _flush_piece(self, chunk: bytes | memoryview) -> None:
        blocks = [hashlib.sha256(chunk[i : i + 16_384]).digest() for i in range(0, len(chunk), 16_384)]
        if self._first_blocks is None and not self._piece_hashes:
            self._first_blocks = blocks; return
        if self._first_blocks is not None:
            self._piece_hashes.append(_sha256_merkle_root(self._first_blocks + [_ZERO32] * (self.blocks_per_piece - len(self._first_blocks)), _ZERO32)); self._first_blocks = None
        self._piece_hashes.append(_sha256_merkle_root(blocks + [_ZERO32] * (self.blocks_per_piece - len(blocks)), _ZERO32))

    def update(self, data: bytes | bytearray | memoryview) -> None:
        if not data: return
        self._sha.update(data); self._b3.update(data); self.byte_length += len(data); self._buf.extend(data)
        if len(self._buf) >= (pl := self.piece_length):
            mv, off = memoryview(self._buf), 0
            while len(mv) - off >= pl:
                self._flush_piece(mv[off : off + pl]); off += pl
            mv.release(); del self._buf[:off]

    def digests(self) -> dict[str, Any]:
        if self._buf:
            self._flush_piece(memoryview(self._buf)); self._buf.clear()
        if self.byte_length == 0: root: str | None = None
        elif not self._piece_hashes: assert self._first_blocks is not None; root = _sha256_merkle_root(self._first_blocks, _ZERO32).hex()
        else: root = _sha256_merkle_root(self._piece_hashes, _sha256_merkle_root([_ZERO32] * self.blocks_per_piece, _ZERO32)).hex()
        return {"byte_length": self.byte_length, "sha256": self._sha.hexdigest(), "blake3": self._b3.hexdigest(), "pieces_root": root}


def _check_float_chunk_finite(dtype: str, aligned: bytes) -> None:
    if not aligned: return
    if dtype == "F32":
        for marker in (b"\x7f", b"\xff"):
            pos = aligned.find(marker)
            while pos != -1:
                if (pos & 3) == 3 and aligned[pos - 1] >= 0x80: raise ArtifactValidationError("non-finite F32 value (NaN or Inf) detected")
                pos = aligned.find(marker, pos + 1)
    elif dtype == "BF16": _check_bf16_bytes_finite(aligned)
    elif (dtype == "F16" and any((b & 0x7C00) == 0x7C00 for (b,) in struct.iter_unpack("<H", aligned))) or (dtype == "F64" and any(not math.isfinite(v) for (v,) in struct.iter_unpack("<d", aligned))) or (dtype == "F8_E5M2" and any((b & 0x7C) == 0x7C for b in aligned)) or (dtype == "F8_E4M3" and any((b & 0x7F) == 0x7F for b in aligned)):
        raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")


def _pread_exact(fd: int, n: int, offset: int) -> bytes:
    chunks, rem, pos = [], n, offset
    while rem > 0 and (c := os.pread(fd, rem, pos)): chunks.append(c); rem -= len(c); pos += len(c)
    return b"".join(chunks)


def stream_file_digests_nofollow(path: Path, *, max_bytes: int, piece_length: int = 262_144, allow_readonly_cas_hardlinks: bool = False) -> dict[str, Any]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not _is_allowed_checkpoint_hardlink(st, allow_readonly_cas_hardlinks) or st.st_size > max_bytes:
            raise ValueError(f"disallowed or oversized file {path} (nlink={st.st_nlink}, size={st.st_size})")
        h = StreamingBep52Hasher(piece_length)
        while chunk := os.read(fd, piece_length):
            if h.byte_length + len(chunk) > max_bytes: raise ValueError(f"file {path} exceeded {max_bytes}-byte cap")
            h.update(chunk)
        return h.digests()
    finally: os.close(fd)


def _verify_safetensors_file_streaming(
    path: Path, *, max_bytes: int = DEFAULT_MAX_TENSOR_BYTES, piece_length: int = 262_144,
    allow_readonly_cas_hardlinks: bool = False, capture_bytes: bool = False, isolate_mmap_tmp: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    priv_tmp: Any | None = None
    ro_dup_fd: int | None = None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not _is_allowed_checkpoint_hardlink(st, allow_readonly_cas_hardlinks) or not (10 <= st.st_size <= max_bytes):
            raise ArtifactValidationError(f"invalid safetensors file {path} (nlink={st.st_nlink}, size={st.st_size})")
        size = st.st_size; prefix = _pread_exact(fd, min(size, 65_536), 0); reject_banned_magic_and_polyglots(prefix)
        if size > 65_536 and b"PK\x05\x06" in _pread_exact(fd, min(size, 65_557), max(0, size - 65_557)):
            raise ArtifactValidationError("rejected trailing ZIP EOCD polyglot marker")
        hdr_len = int(struct.unpack_from("<Q", prefix, 0)[0])
        if hdr_len < 2 or hdr_len > SAFETENSORS_HEADER_HARD_CAP or 8 + hdr_len > size:
            raise ArtifactValidationError(f"safetensors header_len {hdr_len} out of bounds")
        try: hdr = loads_strict_ijson(prefix[8 : 8 + hdr_len] if 8 + hdr_len <= len(prefix) else _pread_exact(fd, hdr_len, 8))
        except Exception as exc: raise ArtifactValidationError(f"invalid safetensors JSON header: {exc}") from exc
        if not isinstance(hdr, dict) or _max_json_depth(hdr, limit=4) > 4:
            raise ArtifactValidationError("safetensors header must be JSON object with depth <= 4")
        data_base, data_len, intervals, tensor_count = 8 + hdr_len, size - (8 + hdr_len), [], 0
        for key, val in hdr.items():
            if key == "__metadata__":
                if not isinstance(val, dict) or not all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in val.items()) or len(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65_536:
                    raise ArtifactValidationError("safetensors __metadata__ invalid or > 65,536 bytes")
                continue
            tensor_count += 1
            if tensor_count > 65_536 or not isinstance(val, dict) or set(val.keys()) != {"dtype", "shape", "data_offsets"}:
                raise ArtifactValidationError(f"malformed tensor descriptor for {key!r}")
            dtype, shape, offs = val["dtype"], val["shape"], val["data_offsets"]
            if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BYTES or not isinstance(shape, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape) or not isinstance(offs, list) or len(offs) != 2 or any(not isinstance(o, int) or isinstance(o, bool) or o < 0 for o in offs):
                raise ArtifactValidationError(f"invalid dtype/shape/data_offsets for {key!r}")
            numel = 1
            for d in shape:
                numel *= d
                if numel > MAX_TENSOR_NUMEL: raise ArtifactValidationError(f"tensor element count exceeds 2^62 ceiling for {key!r}")
            s0, s1 = offs
            if s0 > s1 or s1 > data_len or (s1 - s0) != numel * SAFETENSORS_DTYPE_BYTES[dtype]:
                raise ArtifactValidationError(f"invalid data_offsets [{s0}, {s1}) for {key!r}")
            intervals.append((s0, s1, dtype, key, list(shape)))
        intervals.sort(key=lambda it: (it[0], it[1])); cur = 0
        for s0, s1, _, name, _ in intervals:
            if s0 != cur: raise ArtifactValidationError(f"gap or overlap in safetensors offsets at {name!r}")
            cur = s1
        if cur != data_len: raise ArtifactValidationError(f"safetensors trailing unreferenced bytes ({data_len - cur} B)")
        captured: bytearray | None = bytearray() if capture_bytes else None
        if isolate_mmap_tmp:
            if _fd_on_readonly_mount(fd): ro_dup_fd = os.dup(fd)
            else: priv_tmp = tempfile.TemporaryFile()
        hasher, file_pos, iv_idx, carry = StreamingBep52Hasher(piece_length), 0, 0, b""
        while chunk := os.read(fd, piece_length):
            if hasher.byte_length + len(chunk) > max_bytes: raise ArtifactValidationError(f"safetensors exceeded {max_bytes}-byte cap")
            hasher.update(chunk)
            if captured is not None: captured.extend(chunk)
            if priv_tmp is not None: priv_tmp.write(chunk)
            c_start, c_end = file_pos, file_pos + len(chunk); file_pos = c_end
            if c_end <= data_base: continue
            d_off, d_pos = max(0, data_base - c_start), max(0, c_start - data_base)
            while d_off < len(chunk) and iv_idx < len(intervals):
                _, s1, dtype, _, _ = intervals[iv_idx]; take = min(len(chunk) - d_off, s1 - d_pos)
                if dtype in _FLOAT_DTYPES:
                    es, buf = SAFETENSORS_DTYPE_BYTES[dtype], (carry + chunk[d_off : d_off + take]) if carry else chunk[d_off : d_off + take]
                    rem = len(buf) % es; carry, aligned = (buf[len(buf) - rem :], buf[: len(buf) - rem]) if rem else (b"", buf)
                    _check_float_chunk_finite(dtype, aligned)
                d_off += take; d_pos += take
                if d_pos == s1:
                    if carry: raise ArtifactValidationError("unaligned float tail in safetensors stream")
                    iv_idx += 1
        if file_pos != size: raise ArtifactValidationError("TOCTOU file size change during safetensors stream")
        info: dict[str, Any] = {"tensor_count": tensor_count, "header_bytes": hdr_len, "data_bytes": data_len, "tensors": {n: (dt, sh) for _, _, dt, n, sh in intervals}}
        if captured is not None: info["verified_bytes"] = bytes(captured)
        if priv_tmp is not None:
            priv_tmp.flush()
            if os.fstat(priv_tmp.fileno()).st_size != size: raise ArtifactValidationError("isolated mmap copy size mismatch")
            info["private_mmap_snapshot"] = _VerifiedPrivateMmapSnapshot(priv_tmp, size); priv_tmp = None
        elif ro_dup_fd is not None:
            info["private_mmap_snapshot"] = _VerifiedPrivateMmapSnapshot(None, size, ro_fd=ro_dup_fd); ro_dup_fd = None
        return hasher.digests(), info
    except Exception:
        if priv_tmp is not None: priv_tmp.close()
        if ro_dup_fd is not None: os.close(ro_dup_fd)
        raise
    finally: os.close(fd)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def _fsync_tree_dirs(root: Path) -> None:
    for cur, _, _ in os.walk(root, topdown=False, followlinks=False): _fsync_dir(Path(cur))


def _tensor_to_contiguous_f32_bytes(val: Any, shape: Sequence[int] | None = None) -> tuple[list[int], bytes]:
    if hasattr(val, "detach") and callable(val.detach) and hasattr(val, "cpu"):
        arr_le = np.ascontiguousarray(val.detach().cpu().float().contiguous().numpy(), dtype="<f4")
        out_shape = [int(d) for d in (shape if shape is not None else arr_le.shape)]
    elif isinstance(val, np.ndarray):
        arr_le = np.ascontiguousarray(val, dtype="<f4"); out_shape = [int(d) for d in (shape if shape is not None else arr_le.shape)]
    elif isinstance(val, _F32MmapView):
        arr_le = np.frombuffer(bytes(memoryview(val._mm)[val._start : val._end]), dtype="<f4"); out_shape = [int(d) for d in (shape if shape is not None else (len(val),))]
    else:
        arr_le = np.ascontiguousarray(np.asarray(val, dtype="<f4"), dtype="<f4"); out_shape = [int(d) for d in (shape if shape is not None else arr_le.shape)]
    expected_numel = math.prod(out_shape) if out_shape else 1
    if arr_le.size != expected_numel: raise CodecValidationError(f"F32 tensor element count {arr_le.size} != shape product {expected_numel}")
    if not np.isfinite(arr_le).all(): raise CodecValidationError("non-finite F32 value encountered")
    return out_shape, arr_le.tobytes()


def _canonical_f32_header_and_chunks(tensors: Mapping[str, Any], metadata: Mapping[str, str]) -> tuple[bytes, list[bytes], int]:
    hdr: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in sorted(metadata.items())}}
    items = tensors if tensors else {"_empty_sentinel": ([1], [0.0])}
    chunks: list[bytes] = []; offset = 0
    for name in sorted(items.keys(), key=lambda s: s.encode("utf-8")):
        entry = items[name]
        sh, raw = _tensor_to_contiguous_f32_bytes(entry[1], entry[0]) if (isinstance(entry, tuple) and len(entry) == 2) else _tensor_to_contiguous_f32_bytes(entry, None)
        hdr[name] = {"dtype": "F32", "shape": sh, "data_offsets": [offset, offset + len(raw)]}; chunks.append(raw); offset += len(raw)
    hdr_raw = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return struct.pack("<Q", len(hdr_raw)) + hdr_raw, chunks, len(items)


def _pack_f32_state_dict(tensors: Mapping[str, Any], metadata: Mapping[str, str]) -> tuple[bytes, int]:
    prefix, chunks, tc = _canonical_f32_header_and_chunks(tensors, metadata); out = prefix + b"".join(chunks)
    if len(out) <= 32_000_000: validate_safetensors_bytes(out)
    else:
        reject_banned_magic_and_polyglots(out[:65_536])
        if b"PK\x05\x06" in out[max(0, len(out) - 65_557) :]: raise ArtifactValidationError("rejected trailing ZIP EOCD polyglot marker")
    return out, tc


def save_canonical_fp32_safetensors(root: Path, rel_path: str, tensors: Mapping[str, Any], metadata: Mapping[str, str], *, piece_length: int = 262_144) -> tuple[dict[str, Any], int]:
    """Crash-atomically stream deterministic sorted-header FP32 safetensors via O_EXCL sibling temp + verify + os.replace."""
    validate_relative_path(rel_path, safe_only=True)
    target = assert_no_symlink_components(root, rel_path); target.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(target):
        st_ex = os.lstat(target)
        if stat.S_ISLNK(st_ex.st_mode) or not stat.S_ISREG(st_ex.st_mode) or st_ex.st_nlink > 1:
            raise CheckpointError(f"refused overwriting non-regular, symlinked, or hardlinked target: {target}")
    prefix, chunks, tc = _canonical_f32_header_and_chunks(tensors, metadata)
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:12]}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        try:
            for buf in (prefix, *chunks):
                mv, written = memoryview(buf), 0
                while written < len(mv):
                    n = os.write(fd, mv[written:])
                    if n <= 0: raise OSError("short os.write returned 0 bytes")
                    written += n
            os.fsync(fd)
        finally: os.close(fd)
        dig, hinfo = _verify_safetensors_file_streaming(tmp_path, max_bytes=DEFAULT_MAX_TENSOR_BYTES, piece_length=piece_length)
        if hinfo["tensor_count"] != tc: raise CheckpointError(f"written tensor count {hinfo['tensor_count']} != expected {tc}")
        os.replace(tmp_path, target); _fsync_dir(target.parent); return dig, tc
    except Exception:
        try: tmp_path.unlink(missing_ok=True)
        except OSError: pass
        raise


def _unpack_f32_state_dict(raw: bytes) -> dict[str, tuple[list[int], list[float]]]:
    _, tensors, _ = decode_safetensors_dict(raw)
    if any(dt != "F32" for dt, _, _ in tensors.values()): raise CheckpointError("expected F32 checkpoint tensor")
    return {n: (sh, unpack_f32_bytes(buf)) for n, (_, sh, buf) in tensors.items()}


def _encode_rng_and_schedule_safetensors(rng_state: Mapping[str, Any], global_step: int, outer_round: int, inner_lr: float, outer_lr: float) -> tuple[bytes, int]:
    slots = rng_state.get("slots", {}); s_ids = sorted(int(k) for k in slots)
    packed = {"rng.slot_seeds": ("I64", [len(s_ids)], struct.pack(f"<{len(s_ids)}q", *(int(slots[str(s)]["seed"]) for s in s_ids))), "rng.slot_counters": ("I64", [len(s_ids)], struct.pack(f"<{len(s_ids)}q", *(int(slots[str(s)]["counter"]) for s in s_ids))), "schedule.counters": ("I64", [2], struct.pack("<2q", int(global_step), int(outer_round))), "schedule.lrs": ("F32", [2], pack_f32_bytes([float(inner_lr), float(outer_lr)]))}
    return encode_safetensors_dict(packed, metadata={"format": "ck-rng-schedule-v1"}), len(packed)


def _eval_sbom_dep_marker(dep: str, extras: set[str]) -> tuple[bool, str, set[str]]:
    from ck_core.spdx import eval_pep508_requirement
    try:
        return eval_pep508_requirement(dep, extras)
    except Exception as exc:
        raise CheckpointError(f"unparseable PEP 508 dependency marker {dep!r}: {exc}") from exc


def _strict_dist_spdx(dist: importlib_metadata.Distribution, pkg_name: str) -> str:
    from ck_core.spdx import SpdxError, resolve_python_dist_spdx
    try:
        return resolve_python_dist_spdx(dist, pkg_name)
    except SpdxError as exc:
        raise CheckpointError(f"runtime dependency {pkg_name!r} SPDX rejected: {exc}") from exc


def _default_cyclonedx_sbom() -> bytes:
    import sys
    from ck_core.constants import BANNED_PACKAGE_EXACT, BANNED_PACKAGE_PREFIXES
    from ck_core.spdx import canonicalize_pep503

    roots = ["blake3", "jsonschema", "numpy", *(["torch"] if sys.modules.get("torch") is not None else [])]
    queue: list[tuple[str, set[str]]] = [(r, set()) for r in roots]
    visited: dict[str, set[str]] = {}
    emitted: set[str] = set()
    comps: list[dict[str, Any]] = []
    while queue:
        pkg_raw, extras = queue.pop(0)
        norm = canonicalize_pep503(pkg_raw)
        if norm in BANNED_PACKAGE_EXACT or any(norm.startswith(p) for p in BANNED_PACKAGE_PREFIXES):
            raise CheckpointError(f"banned third-party runtime dependency in SBOM closure: {pkg_raw!r}")
        if (prev := visited.get(norm)) is not None and extras.issubset(prev):
            continue
        visited[norm] = (prev or set()) | extras
        try:
            dist = importlib_metadata.distribution(pkg_raw)
        except importlib_metadata.PackageNotFoundError as exc:
            raise CheckpointError(f"required runtime dependency {pkg_raw!r} metadata missing") from exc
        if norm not in emitted:
            emitted.add(norm)
            spdx_expr = _strict_dist_spdx(dist, pkg_raw)
            h, hashed = hashlib.sha256(), 0
            for f in sorted(list(dist.files or []), key=lambda p: p.as_posix()):
                if f.name == "RECORD":
                    continue
                loc = Path(str(dist.locate_file(f)))
                if loc.is_symlink() or not loc.is_file():
                    raise CheckpointError(f"runtime dependency {pkg_raw!r} declared payload file missing or symlinked: {f.as_posix()!r}")
                try:
                    h.update(f.as_posix().encode("utf-8") + b"\x00" + loc.read_bytes())
                except OSError as exc:
                    raise CheckpointError(f"runtime dependency {pkg_raw!r} payload file unreadable: {f.as_posix()!r}") from exc
                hashed += 1
            if hashed == 0:
                raise CheckpointError(f"runtime dependency {pkg_raw!r} has no hashable payload files for SBOM")
            dist_name = str(dist.metadata["Name"])
            comps.append({
                "type": "library", "name": dist_name, "version": dist.version,
                "purl": f"pkg:pypi/{norm}@{dist.version}",
                "licenses": [{"expression": spdx_expr}],
                "hashes": [{"alg": "SHA-256", "content": h.hexdigest()}],
            })
        for dep in dist.requires or []:
            ok, dn, dex = _eval_sbom_dep_marker(dep, extras)
            if ok and dn:
                queue.append((dn, dex))
    comps.sort(key=lambda c: (c["purl"], c["name"], c["version"]))
    seed = hashlib.sha256(json.dumps(comps, sort_keys=True, separators=(",", ":")).encode("utf-8")).digest()
    return json.dumps({"$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json", "bomFormat": "CycloneDX", "specVersion": "1.6", "serialNumber": f"urn:uuid:{uuid.UUID(bytes=seed[:16], version=4)}", "version": 1, "metadata": {"component": {"type": "application", "name": "common-knowledge", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}}, "components": comps}, indent=2, sort_keys=True).encode("utf-8") + b"\n"


def _is_banned_pkg_name(raw_name: str) -> bool:
    norm = canonicalize_pep503(raw_name)
    return norm in BANNED_PACKAGE_EXACT or any(norm.startswith(p) for p in BANNED_PACKAGE_PREFIXES)


def _eval_dataset_spdx_leaves(expr: Any, *, public_domain_provenance: str | None = None, require_pd_provenance: bool = False) -> frozenset[str]:
    if not isinstance(expr, str) or not expr.strip():
        raise CheckpointError("dataset/base-weights SPDX expression must be a non-empty string")
    try:
        ast = _Parser(_tokenize(expr)).parse()
        if _ast_has_denied_leaf(ast):
            raise CheckpointError(f"dataset/base-weights SPDX expression {expr!r} contains hard-denied license leaf")
        if require_pd_provenance:
            _, leaves = evaluate_spdx_with_leaves(expr, category="dataset_and_base_weights", public_domain_provenance=public_domain_provenance)
        else:
            cands = _eval_candidates(ast, "dataset_and_base_weights")
            if not cands:
                raise CheckpointError(f"dataset/base-weights SPDX expression {expr!r} failed OL9 allowlist")
            leaves = cands[0][1]
    except SpdxError as exc:
        raise CheckpointError(f"forbidden or invalid dataset/base-weights SPDX {expr!r}: {exc}") from exc
    if not leaves or not leaves.issubset(DATASET_AND_BASE_WEIGHTS_SPDX):
        raise CheckpointError(f"dataset/base-weights SPDX leaves {sorted(leaves)!r} outside OL9 allowlist")
    return leaves


def _extract_sbom_component_leaves(comp: Any, *, category: str, require_purl_hash: bool, depth: int = 0) -> set[str]:
    if depth > 32 or not isinstance(comp, dict):
        raise CheckpointError("malformed or over-nested CycloneDX component")
    name, ver = comp.get("name"), comp.get("version")
    if not isinstance(name, str) or not name.strip() or not isinstance(ver, str) or not ver.strip():
        raise CheckpointError("CycloneDX component missing non-empty name or version")
    if _is_banned_pkg_name(name):
        raise CheckpointError(f"banned package {name!r} present in CycloneDX SBOM")
    if require_purl_hash:
        purl, hashes = comp.get("purl"), comp.get("hashes")
        m = _SBOM_PURL_RE.match(purl) if isinstance(purl, str) else None
        if m is None or _is_banned_pkg_name(m.group(1)):
            raise CheckpointError(f"invalid or banned CycloneDX component purl: {purl!r}")
        if not isinstance(hashes, list) or not hashes:
            raise CheckpointError(f"CycloneDX component {name!r} missing hashes")
        for h in hashes:
            exp_len, content = (_SBOM_HASH_LENS.get(str(h.get("alg"))), h.get("content")) if isinstance(h, dict) else (None, None)
            if not exp_len or not isinstance(content, str) or len(content) != exp_len or not _HEX_LOWER_RE.match(content) or all(c == "0" for c in content):
                raise CheckpointError(f"CycloneDX component {name!r} has invalid hash entry")
    lics = comp.get("licenses")
    if not isinstance(lics, list) or not lics:
        raise CheckpointError(f"CycloneDX component {name!r} missing SPDX licenses")
    leaves: set[str] = set()
    for entry in lics:
        expr = (
            entry.get("expression")
            if isinstance(entry, dict) and isinstance(entry.get("expression"), str)
            else (
                entry["license"].get("id")
                if isinstance(entry, dict) and isinstance(entry.get("license"), dict) and isinstance(entry["license"].get("id"), str)
                else None
            )
        )
        if not expr or not expr.strip():
            raise CheckpointError(f"CycloneDX component {name!r} contains empty or non-SPDX license entry")
        try:
            evaluate_spdx_no_denied_leaves(expr, category=category)  # type: ignore[arg-type]
            _, chosen = evaluate_spdx_with_leaves(expr, category=category)  # type: ignore[arg-type]
        except SpdxError as exc:
            raise CheckpointError(f"CycloneDX component {name!r} failed OL9 {category} license gate ({expr!r}): {exc}") from exc
        leaves.update(chosen)
    nested = comp.get("components")
    if nested is not None:
        if not isinstance(nested, list):
            raise CheckpointError(f"CycloneDX component {name!r} nested components must be a list")
        for child in nested:
            leaves.update(_extract_sbom_component_leaves(child, category="third_party_code", require_purl_hash=True, depth=depth + 1))
    return leaves


def validate_cyclonedx_sbom_bytes(sbom_raw: bytes) -> tuple[str, list[str]]:
    """Validate CycloneDX 1.6 SBOM bytes against OL9 Ring 1 & Ring 2 rules and return (first_party_spdx, third_party_code_spdx_set)."""
    try:
        sbom = loads_strict_ijson(sbom_raw)
    except Exception as exc:
        raise CheckpointError(f"invalid CycloneDX SBOM JSON: {exc}") from exc
    if not isinstance(sbom, dict) or sbom.get("bomFormat") != "CycloneDX" or sbom.get("specVersion") != "1.6":
        raise CheckpointError("SBOM must be CycloneDX 1.6")
    md = sbom.get("metadata")
    if not isinstance(md, dict):
        raise CheckpointError("CycloneDX SBOM missing metadata object")
    fp_leaves = _extract_sbom_component_leaves(md.get("component"), category="first_party", require_purl_hash=False)
    if fp_leaves != {"Apache-2.0"}:
        raise CheckpointError(f"CycloneDX metadata.component must satisfy Ring 1 Apache-2.0 (got {sorted(fp_leaves)!r})")
    comps = sbom.get("components")
    if not isinstance(comps, list) or not comps:
        raise CheckpointError("CycloneDX SBOM must declare non-empty third-party components")
    tp_leaves: set[str] = set()
    for comp in comps:
        tp_leaves.update(_extract_sbom_component_leaves(comp, category="third_party_code", require_purl_hash=True))
    if not tp_leaves or not tp_leaves.issubset(THIRD_PARTY_CODE_SPDX):
        raise CheckpointError(f"derived third_party_code_spdx_set invalid: {sorted(tp_leaves)!r}")
    return "Apache-2.0", sorted(tp_leaves)


def _extract_dataset_manifest_spdx_leaves(ds: Mapping[str, Any]) -> set[str]:
    if not isinstance(ds, Mapping):
        raise CheckpointError("DatasetManifest entry must be a mapping")
    if ds.get("allow_non_commercial") is not False:
        raise CheckpointError("DatasetManifest must enforce allow_non_commercial=false")
    out: set[str] = set()
    agg_leaves = _eval_dataset_spdx_leaves(ds.get("aggregate_license_spdx"), require_pd_provenance=False)
    out.update(agg_leaves)
    tok = ds.get("tokenizer")
    if not isinstance(tok, Mapping):
        raise CheckpointError("DatasetManifest missing tokenizer object")
    out.update(_eval_dataset_spdx_leaves(tok.get("license_spdx"), require_pd_provenance=False))
    shards = ds.get("shards")
    if not isinstance(shards, list) or not shards:
        raise CheckpointError("DatasetManifest must contain at least one shard")
    saw_pd_prov = False
    for shard in shards:
        if not isinstance(shard, Mapping) or not isinstance(shard.get("provenance"), Mapping):
            raise CheckpointError("DatasetManifest shard missing provenance object")
        prov = shard["provenance"]
        if prov.get("affirmative_per_doc_verified") is not True:
            raise CheckpointError("DatasetManifest shard must set affirmative_per_doc_verified=true")
        pd_prov = prov.get("public_domain_provenance")
        if pd_prov is not None and not isinstance(pd_prov, str):
            raise CheckpointError("DatasetManifest shard public_domain_provenance must be a string")
        shard_leaves = _eval_dataset_spdx_leaves(prov.get("license_spdx"), public_domain_provenance=pd_prov, require_pd_provenance=True)
        out.update(shard_leaves)
        if shard_leaves & PUBLIC_DOMAIN_SPDX:
            saw_pd_prov = True
        if "license_expression" in prov and prov["license_expression"] is not None:
            out.update(_eval_dataset_spdx_leaves(prov["license_expression"], public_domain_provenance=pd_prov, require_pd_provenance=True))
        if "license_spdx_leaves" in prov and prov["license_spdx_leaves"] is not None:
            raw_leaves = prov["license_spdx_leaves"]
            if not isinstance(raw_leaves, list) or not raw_leaves:
                raise CheckpointError("DatasetManifest shard license_spdx_leaves must be a non-empty list")
            for lf in raw_leaves:
                out.update(_eval_dataset_spdx_leaves(lf, public_domain_provenance=pd_prov, require_pd_provenance=bool(lf in PUBLIC_DOMAIN_SPDX)))
    if (agg_leaves & PUBLIC_DOMAIN_SPDX) and not saw_pd_prov:
        raise CheckpointError("DatasetManifest declares public-domain aggregate_license_spdx without shard public_domain_provenance")
    return out


def _verify_authenticated_dataset_manifest(ds: Mapping[str, Any]) -> tuple[str, str]:
    if not isinstance(ds, Mapping) or ds.get("schema_version") != "common-knowledge.dataset.v1":
        raise CheckpointError("DatasetManifest must be a signed common-knowledge.dataset.v1 record")
    sig = ds.get("signature")
    if not isinstance(ds.get("author_pubkey"), str) or not isinstance(sig, Mapping) or not isinstance(sig.get("canonical_storage_path"), str):
        raise CheckpointError("unsigned DatasetManifest rejected (strict Ed25519 signature required)")
    try:
        b3 = verify_dataset_manifest_authority(ds)
    except CryptoContractError as exc:
        raise CheckpointError(f"DatasetManifest authority/signature verification failed: {exc}") from exc
    return f"pubky://{ds['author_pubkey']}{sig['canonical_storage_path']}", b3


def derive_transitive_license_closure(
    sbom_raw: bytes,
    *,
    dataset_manifests: Sequence[Mapping[str, Any]] = (),
    experiment_record: Mapping[str, Any] | None = None,
    file_entries: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Deterministically derive OL9 transitive_license_closure from CycloneDX 1.6 SBOM and authenticated DatasetManifest(s)."""
    first_party_spdx, tp_set = validate_cyclonedx_sbom_bytes(sbom_raw)
    if not dataset_manifests:
        raise CheckpointError("authenticated DatasetManifest(s) are required to derive transitive_license_closure")
    ds_set: set[str] = set()
    verified_by_uri: dict[str, tuple[str, Mapping[str, Any]]] = {}
    for ds in dataset_manifests:
        uri, b3 = _verify_authenticated_dataset_manifest(ds)
        verified_by_uri[uri] = (b3, ds)
        ds_set.update(_extract_dataset_manifest_spdx_leaves(ds))
    if experiment_record is not None:
        dref = experiment_record.get("dataset_manifest_ref")
        if not isinstance(dref, Mapping) or not isinstance(dref.get("manifest_uri"), str) or not isinstance(dref.get("record_blake3"), str):
            raise CheckpointError("ExperimentRecord missing dataset_manifest_ref.manifest_uri or record_blake3")
        ref_uri, ref_b3, ref_urn = str(dref["manifest_uri"]), str(dref["record_blake3"]), dref.get("dataset_urn")
        hit = verified_by_uri.get(ref_uri)
        if hit is None or hit[0] != ref_b3 or (ref_urn is not None and hit[1].get("dataset_urn") != ref_urn):
            raise CheckpointError(f"ExperimentRecord dataset_manifest_ref ({ref_uri!r}, {ref_b3!r}) missing or mismatched in authenticated dataset_manifests")
        arch = experiment_record.get("model_architecture")
        if isinstance(arch, Mapping) and arch.get("base_model_license_spdx") is not None:
            ds_set.update(_eval_dataset_spdx_leaves(arch["base_model_license_spdx"], require_pd_provenance=False))
    for fe in file_entries:
        if not isinstance(fe, Mapping):
            raise CheckpointError("bundle file entry must be a mapping")
        lic = fe.get("license_spdx")
        role = str(fe.get("role") or "")
        rel = str(fe.get("relative_path") or "")
        if role in RING1_CHECKPOINT_ROLES or rel.startswith("src/"):
            try:
                evaluate_spdx_no_denied_leaves(str(lic), category="first_party")
            except SpdxError as exc:
                raise CheckpointError(f"Ring 1 file {rel!r} ({role!r}) failed Apache-2.0 license gate: {exc}") from exc
            if role in {"model_weights", "tokenizer"}:
                ds_set.add("Apache-2.0")
        else:
            ds_set.update(_eval_dataset_spdx_leaves(lic, require_pd_provenance=False))
    if not ds_set or not ds_set.issubset(DATASET_AND_BASE_WEIGHTS_SPDX):
        raise CheckpointError(f"derived dataset_and_base_weights_spdx_set empty or invalid: {sorted(ds_set)!r}")
    return {
        "first_party_spdx": first_party_spdx,
        "third_party_code_spdx_set": tp_set,
        "dataset_and_base_weights_spdx_set": sorted(ds_set),
        "sbom_blake3": blake3.blake3(sbom_raw).hexdigest(),
    }


def _default_ck_diloco_source_map() -> dict[str, str]:
    return {f"src/ck_diloco/{m}": read_file_bounded_nofollow(_PKG_DIR / m, max_bytes=1_048_576).decode("utf-8") for m in _CK_DILOCO_MODULES}


def _dir_complete(root: Path, expected_files: Sequence[str]) -> bool:
    return root.is_dir() and not root.is_symlink() and all((p := root / rel).is_file() and not p.is_symlink() for rel in expected_files)


def _restore_wal_backups(ckpt_dir: Path, m_path: Path, backup_dir: Path, backup_m: Path, stage_dir: Path, stage_m: Path, txn_path: Path) -> None:
    if backup_dir.exists():
        if ckpt_dir.exists(): shutil.rmtree(ckpt_dir, ignore_errors=True)
        os.replace(backup_dir, ckpt_dir)
    if backup_m.exists(): os.replace(backup_m, m_path)
    if stage_dir.exists(): shutil.rmtree(stage_dir, ignore_errors=True)
    stage_m.unlink(missing_ok=True); txn_path.unlink(missing_ok=True); _fsync_dir(ckpt_dir.parent)
    if m_path.parent != ckpt_dir.parent: _fsync_dir(m_path.parent)


def recover_checkpoint_journal(checkpoint_dir: Path) -> bool:
    """Idempotently roll forward committed .txn-<name>.json WAL journal, restoring backups if any target is missing."""
    ckpt_dir = assert_no_symlink_components(Path(checkpoint_dir)); txn_path = ckpt_dir.parent / f".txn-{ckpt_dir.name}.json"
    if not os.path.lexists(txn_path): return False
    txn = loads_strict_ijson(read_file_bounded_nofollow(txn_path, max_bytes=65_536))
    if not isinstance(txn, dict) or txn.get("state") != "COMMITTING": raise CheckpointError(f"corrupt checkpoint WAL journal: {txn_path}")
    t_ckpt, stage_dir, backup_dir = (assert_no_symlink_components(Path(str(txn[k]))) for k in ("ckpt_dir", "stage_dir", "backup_dir"))
    m_path, stage_m, backup_m = (assert_no_symlink_components(Path(str(txn[k])).parent, Path(str(txn[k])).name) for k in ("m_path", "stage_manifest", "backup_manifest"))
    exp_files = [str(f) for f in txn.get("expected_files", ())]
    if t_ckpt != ckpt_dir or stage_dir.parent != ckpt_dir.parent or backup_dir.parent != ckpt_dir.parent or stage_m.parent != m_path.parent or backup_m.parent != m_path.parent:
        raise CheckpointError("WAL journal paths escape checkpoint/manifest parents")
    if stage_dir.exists():
        if not _dir_complete(stage_dir, exp_files):
            _restore_wal_backups(ckpt_dir, m_path, backup_dir, backup_m, stage_dir, stage_m, txn_path)
            raise CheckpointError("WAL recovery aborted: staged checkpoint directory incomplete; backup restored")
        if ckpt_dir.exists() and not backup_dir.exists(): os.replace(ckpt_dir, backup_dir); _fsync_dir(ckpt_dir.parent)
        if not ckpt_dir.exists(): os.replace(stage_dir, ckpt_dir); _fsync_dir(ckpt_dir.parent)
    if stage_m.exists():
        if not (stage_m.is_file() and not stage_m.is_symlink() and stage_m.stat().st_size > 0):
            _restore_wal_backups(ckpt_dir, m_path, backup_dir, backup_m, stage_dir, stage_m, txn_path)
            raise CheckpointError("WAL recovery aborted: staged manifest invalid; backup restored")
        if m_path.exists() and not backup_m.exists(): os.replace(m_path, backup_m); _fsync_dir(m_path.parent)
        if not m_path.exists(): os.replace(stage_m, m_path); _fsync_dir(m_path.parent)
    if not (_dir_complete(ckpt_dir, exp_files) and m_path.is_file() and not m_path.is_symlink() and m_path.stat().st_size > 0):
        _restore_wal_backups(ckpt_dir, m_path, backup_dir, backup_m, stage_dir, stage_m, txn_path)
        raise CheckpointError("WAL recovery aborted: final target files missing; backup restored")
    if backup_dir.exists(): shutil.rmtree(backup_dir)
    backup_m.unlink(missing_ok=True); txn_path.unlink(missing_ok=True); _fsync_dir(ckpt_dir.parent)
    if m_path.parent != ckpt_dir.parent: _fsync_dir(m_path.parent)
    return True


def save_four_slot_checkpoint(
    *, checkpoint_dir: Path, manifest_out_path: Path | None = None,
    project_record: Mapping[str, Any], experiment_record: Mapping[str, Any],
    seed_32b: bytes, created_at_micros: int, checkpoint_seq: int, global_step: int, outer_round: int, tokens_consumed: int,
    dataset_manifest_blake3: str, code_commit_sha: str, metrics: Mapping[str, float],
    data_stream_cursor: Mapping[str, Any], rng_state: Mapping[str, Any],
    model_weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], outer_opt_state: Mapping[str, tuple[Sequence[int], Sequence[float]]],
    inner_optim_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]], ef_residuals_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]],
    trainer_state: Mapping[str, Any], config: Mapping[str, Any], prior_records: Sequence[Mapping[str, Any]] = (),
    slot_weights_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]] | None = None,
    parent_checkpoint_record: Mapping[str, Any] | None = None,
    allow_cross_project_fork_anchor: bool = False,
    parent_project_record: Mapping[str, Any] | None = None,
    parent_experiment_record: Mapping[str, Any] | None = None,
    included_contributions: Sequence[Mapping[str, Any]] = (),
    dataset_manifests: Sequence[Mapping[str, Any]] = (),
    source_files: Mapping[str, str] | None = None,
    sbom_bytes: bytes | None = None, tokenizer_bytes: bytes | None = None, attributions_bytes: bytes | None = None,
    mirror_base_url: str | None = None,
    allow_placeholder_locators: bool = False,
) -> tuple[dict[str, Any], Path]:
    if not mirror_base_url:
        raise CheckpointError(
            "mirror_base_url is required when creating a CheckpointManifest; "
            "supply a real HTTPS BEP 19 mirror URL (placeholder domains are rejected by default)"
        )
    try:
        clean_mirror_base_url = validate_non_placeholder_https_url(
            mirror_base_url, allow_placeholder_locators=allow_placeholder_locators,
        )
    except ValueError as exc:
        raise CheckpointError(str(exc)) from exc
    expected_slots = set(range(int(config.get("logical_worker_slots", 4))))
    if not expected_slots.issubset(inner_optim_slots.keys()) or not expected_slots.issubset(ef_residuals_slots.keys()):
        raise CheckpointError(f"all {len(expected_slots)} logical worker slots required on checkpoint save")
    if global_step % max(1, int(config.get("inner_steps_h", 125))) != 0 and (not slot_weights_slots or not expected_slots.issubset(slot_weights_slots.keys())):
        raise CheckpointError("mid-round checkpoint requires slot_weights_slots for all logical worker slots")
    if (checkpoint_seq > 0 and parent_checkpoint_record is None) or (checkpoint_seq == 0 and (global_step != 0 or parent_checkpoint_record is not None)):
        raise CheckpointError("invalid checkpoint_seq / parent_checkpoint_record / global_step lineage")

    proj_b3, exp_b3 = verify_public_record_strict(project_record), verify_public_record_strict(experiment_record)
    project_slug, experiment_id = str(project_record["project_slug"]), str(experiment_record["experiment_id"])
    project_uri = f"pubky://{project_record['author_pubkey']}{project_record['signature']['canonical_storage_path']}"
    experiment_uri = f"pubky://{experiment_record['author_pubkey']}{experiment_record['signature']['canonical_storage_path']}"
    p_b3 = verify_public_record_strict(parent_checkpoint_record) if parent_checkpoint_record is not None else None
    p_uri = f"pubky://{parent_checkpoint_record['author_pubkey']}{parent_checkpoint_record['signature']['canonical_storage_path']}" if parent_checkpoint_record is not None else None
    p_merkle = str(parent_checkpoint_record["bundle_merkle_blake3"]) if parent_checkpoint_record is not None else None

    author_pubkey, ckpt_id, bucket = pubkey_z32_from_seed(seed_32b), crockford_encode_timestamp_id(created_at_micros), step_bucket(global_step)
    storage_path, raw_ckpt_dir = build_checkpoint_path(project_slug, experiment_id, global_step, ckpt_id), Path(checkpoint_dir)
    raw_m_path = Path(manifest_out_path) if manifest_out_path is not None else raw_ckpt_dir.with_suffix(".manifest.json")
    try: ckpt_dir, m_path = assert_no_symlink_components(raw_ckpt_dir), assert_no_symlink_components(raw_m_path.parent, raw_m_path.name)
    except ValueError as exc: raise CheckpointError(f"unsafe checkpoint or manifest path: {exc}") from exc
    extra_parents = [r for r in (parent_checkpoint_record, *((parent_project_record, parent_experiment_record) if allow_cross_project_fork_anchor else ())) if r is not None]
    ds_inputs = () if dataset_manifests is None else dataset_manifests
    for ds in ds_inputs:
        _verify_authenticated_dataset_manifest(ds)
    all_prior: dict[str, Mapping[str, Any]] = {}
    for r in (project_record, experiment_record, *extra_parents, *prior_records, *ds_inputs):
        uri = f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}"
        if uri in all_prior and canonicalize_jcs(dict(all_prior[uri])) != canonicalize_jcs(dict(r)):
            raise CheckpointError(f"conflicting duplicate record URI in prior_records: {uri!r}")
        all_prior[uri] = r
    dref = experiment_record.get("dataset_manifest_ref")
    if not isinstance(dref, Mapping) or not isinstance(dref.get("manifest_uri"), str) or not isinstance(dref.get("record_blake3"), str):
        raise CheckpointError("ExperimentRecord missing dataset_manifest_ref")
    d_uri, d_b3 = str(dref["manifest_uri"]), str(dref["record_blake3"])
    if d_b3 != str(dataset_manifest_blake3):
        raise CheckpointError("ExperimentRecord dataset_manifest_ref.record_blake3 disagrees with dataset_manifest_blake3")
    ds_primary = all_prior.get(d_uri)
    if ds_primary is None:
        raise CheckpointError(f"authenticated DatasetManifest {d_uri!r} must be supplied via dataset_manifests or prior_records")
    _, ds_primary_b3 = _verify_authenticated_dataset_manifest(ds_primary)
    if ds_primary_b3 != d_b3 or ds_primary.get("dataset_urn") != dref.get("dataset_urn"):
        raise CheckpointError(f"referenced DatasetManifest {d_uri!r} digest or dataset_urn mismatch against ExperimentRecord")
    all_dataset_manifests: list[Mapping[str, Any]] = [
        r for r in all_prior.values() if r.get("schema_version") == "common-knowledge.dataset.v1"
    ]
    for ds in all_dataset_manifests:
        _verify_authenticated_dataset_manifest(ds)
    for ic in included_contributions:
        c_uri = str(ic.get("contribution_uri") or "")
        if not c_uri or c_uri not in all_prior:
            raise CheckpointError(f"included_contributions record missing from prior_records: {c_uri!r}")

    recover_checkpoint_journal(ckpt_dir); ckpt_dir.parent.mkdir(parents=True, exist_ok=True); m_path.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:8]
    stage_dir, backup_dir = ckpt_dir.parent / f".gen-{ckpt_dir.name}-{nonce}", ckpt_dir.parent / f".old-{ckpt_dir.name}-{nonce}"
    stage_m_name, backup_m_name = f"gen-{nonce}-{m_path.name}", f"old-{nonce}-{m_path.name}"
    stage_manifest, backup_manifest = m_path.parent / stage_m_name, m_path.parent / backup_m_name
    tmp_txn_name, txn_path = f"txn-{nonce}-{ckpt_dir.name}.json", ckpt_dir.parent / f".txn-{ckpt_dir.name}.json"
    stage_dir.mkdir(parents=True, exist_ok=False)
    committed_wal = False
    try:
        file_entries: list[dict[str, Any]] = []
        streamed_st: list[tuple[str, str, Mapping[str, Any], Mapping[str, str]]] = [
            ("model_weights", "model.safetensors", model_weights, {"role": "model_weights", "step": str(global_step)}),
            ("outer_optimizer_state", "outer_state.safetensors", outer_opt_state, {"role": "outer_optimizer_state", "step": str(global_step)}),
        ]
        for s_idx in sorted(inner_optim_slots.keys()):
            sc = {**inner_optim_slots[s_idx], **({f"slot_weight.{pn}": pv for pn, pv in slot_weights_slots[s_idx].items()} if (slot_weights_slots and s_idx in slot_weights_slots) else {})}
            streamed_st.append(("inner_optimizer_state", f"inner_optim_slot_{s_idx}.safetensors", sc, {"role": "inner_optimizer_state", "slot": str(s_idx)}))
        for s_idx in sorted(ef_residuals_slots.keys()):
            streamed_st.append(("error_feedback_residuals", f"sparseloco_ef_slot_{s_idx}.safetensors", ef_residuals_slots[s_idx], {"role": "error_feedback_residuals", "slot": str(s_idx)}))
        for role, rel_path, t_map, t_meta in streamed_st:
            dig, tc = save_canonical_fp32_safetensors(stage_dir, rel_path, t_map, t_meta, piece_length=262_144)
            file_entries.append({"role": role, "relative_path": rel_path, "format": "safetensors", **dig, "license_spdx": "Apache-2.0", "tensor_count": tc})

        rs_b, rs_tc = _encode_rng_and_schedule_safetensors(rng_state, global_step, outer_round, float(metrics["inner_lr"]), float(metrics["outer_lr"]))
        tok_raw = tokenizer_bytes if tokenizer_bytes is not None else json.dumps({"schema_version": "ck-bpe-32k-cp01.v1", "name": "ck-bpe-32k-cp01", "vocab_size": int(config.get("vocab_size", 32_768)), "license_spdx": "Apache-2.0"}, sort_keys=True).encode("utf-8") + b"\n"
        records_bytes = serialize_records_bundle_jsonl(list(all_prior.values()), forbidden_storage_path=storage_path, forbidden_author_pubkey=author_pubkey)
        sbom_raw = sbom_bytes if sbom_bytes is not None else _default_cyclonedx_sbom(); sbom_b3 = blake3.blake3(sbom_raw).hexdigest()
        attr_raw = attributions_bytes if attributions_bytes is not None else (json.dumps({"license_spdx": "Apache-2.0", "source": "common-knowledge", "step": global_step}, sort_keys=True) + "\n").encode("utf-8")
        files_to_write: list[tuple[str, str, str, bytes, int | None]] = [
            ("rng_state", "rng_and_schedule.safetensors", "safetensors", rs_b, rs_tc), ("rng_state", "rng_state.json", "json", canonicalize_jcs(dict(rng_state)) + b"\n", None),
            ("data_stream_cursor", "data_stream_cursor.json", "json", canonicalize_jcs(dict(data_stream_cursor)) + b"\n", None), ("config", "trainer_state.json", "json", canonicalize_jcs(dict(trainer_state)) + b"\n", None),
            ("config", "config.json", "json", canonicalize_jcs(dict(config)) + b"\n", None), ("tokenizer", "tokenizer.json", "json", tok_raw, None),
            ("records_bundle", "meta/records_bundle.jsonl", "jsonl", records_bytes, None), ("sbom_cyclonedx", "meta/cyclonedx-sbom.json", "json", sbom_raw, None),
            ("license_text", "meta/LICENSE", "utf8", read_apache_license_bytes(), None), ("attribution_notice", "meta/NOTICE", "utf8", f"Common Knowledge Checkpoint Bundle NOTICE (step {global_step}, SPDX: Apache-2.0)\n".encode("utf-8"), None),
            ("attribution_notice", "meta/ATTRIBUTIONS.jsonl", "jsonl", attr_raw, None),
            *(("source_file", rs, "utf8", cnt.encode("utf-8"), None) for rs, cnt in sorted((dict(source_files) if source_files else _default_ck_diloco_source_map()).items())),
        ]
        for role, rel_path, fmt, raw, tc in files_to_write:
            validate_relative_path(rel_path, safe_only=True); write_file_nofollow(stage_dir, rel_path, raw)
            if fmt == "safetensors":
                validate_safetensors_bytes(raw)
            dig = file_digests(raw, piece_length=262_144)
            entry: dict[str, Any] = {"role": role, "relative_path": rel_path, "format": fmt, **dig, "license_spdx": "Apache-2.0"}
            if tc is not None: entry["tensor_count"] = tc
            file_entries.append(entry)
        if (stage_dir / "src").is_dir(): validate_unpacked_source_tree(stage_dir / "src", allow_executables=False)

        file_entries.sort(key=lambda e: e["relative_path"].encode("utf-8"))
        derived_tlc = derive_transitive_license_closure(
            sbom_raw,
            dataset_manifests=all_dataset_manifests,
            experiment_record=experiment_record,
            file_entries=file_entries,
        )
        bundle_merkle, torrent_name, base_url = compute_bundle_merkle_blake3(file_entries), f"{project_slug}-step-{global_step:012d}", clean_mirror_base_url.rstrip("/") + "/"
        _, infohash_v2 = build_bep52_v2_info_dict(torrent_name, [(e["relative_path"], e["byte_length"], e["pieces_root"]) for e in file_entries], 262_144, is_multi_file=True)
        body: dict[str, Any] = {
            "schema_version": "common-knowledge.checkpoint.v1", "checkpoint_id": ckpt_id, "project_slug": project_slug, "project_uri": project_uri,
            "project_record_blake3": proj_b3, "experiment_id": experiment_id, "experiment_uri": experiment_uri, "experiment_record_blake3": exp_b3,
            "author_pubkey": author_pubkey, "created_at": created_at_micros, "checkpoint_seq": checkpoint_seq, "global_step": global_step,
            "step_bucket": bucket, "outer_round": outer_round, "tokens_consumed": tokens_consumed, "parent_checkpoint_uri": p_uri,
            "parent_checkpoint_blake3": p_b3, "parent_bundle_merkle_blake3": p_merkle, "included_contributions": [dict(c) for c in included_contributions], "license_spdx": "Apache-2.0",
            "transitive_license_closure": derived_tlc,
            "dataset_manifest_blake3": dataset_manifest_blake3, "code_commit_sha": code_commit_sha, "metrics": {k: float(v) for k, v in metrics.items()},
            "data_stream_cursor": dict(data_stream_cursor), "rng_state_summary": {"format": "safetensors", "file_path": "rng_and_schedule.safetensors", "cross_device_deterministic": True, "seed_base": int(rng_state.get("seed_base", 0))},
            "bundle_merkle_blake3": bundle_merkle, "bundle_locators": build_canonical_locators(torrent_name=torrent_name, infohash_v2=infohash_v2, https_url=f"{base_url}{torrent_name}/", piece_length=262_144, is_multi_file=True, mirror_operator=author_pubkey, web_seed_base=base_url, allow_placeholder_locators=allow_placeholder_locators), "files": file_entries,
        }
        manifest = sign_public_record(body, storage_path, seed_32b)
        validate_against_v1_schema(manifest, "common-knowledge.checkpoint.v1")
        verify_publisher_authorization(
            manifest, project_record, experiment_record,
            parent_checkpoint=parent_checkpoint_record,
            allow_cross_project_fork_anchor=allow_cross_project_fork_anchor,
            parent_project=parent_project_record,
            parent_experiment=parent_experiment_record,
        )
        m_b3 = record_canonical_blake3(manifest)
        validate_records_bundle_acyclic(records_bytes, forbidden_storage_path=storage_path, forbidden_author_pubkey=author_pubkey, forbidden_record_blake3=m_b3, forbidden_checkpoint_id=ckpt_id)

        _fsync_tree_dirs(stage_dir)
        write_file_nofollow(m_path.parent, stage_m_name, canonicalize_jcs(manifest) + b"\n"); _fsync_dir(m_path.parent)
        tmp_txn = write_file_nofollow(ckpt_dir.parent, tmp_txn_name, canonicalize_jcs({"state": "COMMITTING", "nonce": nonce, "ckpt_dir": str(ckpt_dir), "m_path": str(m_path), "stage_dir": str(stage_dir), "stage_manifest": str(stage_manifest), "backup_dir": str(backup_dir), "backup_manifest": str(backup_manifest), "manifest_blake3": m_b3, "expected_files": [e["relative_path"] for e in file_entries]}) + b"\n")
        _fsync_dir(ckpt_dir.parent); os.replace(tmp_txn, txn_path); _fsync_dir(ckpt_dir.parent); committed_wal = True
        recover_checkpoint_journal(ckpt_dir)
        return manifest, m_path
    except Exception:
        if not committed_wal:
            if stage_dir.exists(): shutil.rmtree(stage_dir, ignore_errors=True)
            stage_manifest.unlink(missing_ok=True); (ckpt_dir.parent / tmp_txn_name).unlink(missing_ok=True)
        raise


def _audit_checkpoint_tree(root: Path, expected_paths: set[str], stages: dict[str, bool], *, allow_readonly_cas_hardlinks: bool = False) -> None:
    on_disk: set[str] = set()
    for cur, dirs, files in os.walk(root, followlinks=False):
        cpath = Path(cur)
        if any(stat.S_ISLNK(os.lstat(cpath / d).st_mode) for d in dirs): raise CheckpointError("symlink directory disallowed in checkpoint", stages=stages)
        for fname in files:
            fpath = cpath / fname; rel, st = fpath.relative_to(root).as_posix(), os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or not _is_allowed_checkpoint_hardlink(st, allow_readonly_cas_hardlinks): raise CheckpointError(f"symlink, non-regular, or hardlinked file disallowed in checkpoint: {rel!r}", stages=stages)
            if fpath.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS: raise CheckpointError(f"banned pickle/archive extension in checkpoint bundle: {rel!r}", stages=stages)
            on_disk.add(rel)
    if on_disk != expected_paths: raise CheckpointError(f"checkpoint file inventory mismatch (extra={sorted(on_disk - expected_paths)[:3]}, missing={sorted(expected_paths - on_disk)[:3]})", stages=stages)


def _verify_records_bundle_provenance_closure(
    manifest: Mapping[str, Any],
    proj: Mapping[str, Any],
    exp: Mapping[str, Any],
    parent_ckpt: Mapping[str, Any] | None,
    p_proj: Mapping[str, Any] | None,
    p_exp: Mapping[str, Any] | None,
    by_uri: Mapping[str, Mapping[str, Any]],
    stages: dict[str, bool],
) -> None:
    ext_by_uri = {
        f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}": r
        for r in (proj, exp, parent_ckpt, p_proj, p_exp)
        if r is not None
    }
    exp_uri_cur = f"pubky://{exp['author_pubkey']}{exp['signature']['canonical_storage_path']}"
    reachable_uris: set[str] = set()
    visited_b3: set[str] = set()
    queue: list[Mapping[str, Any]] = [manifest]
    while queue:
        cur = queue.pop()
        cur_b3 = record_canonical_blake3(cur)
        if cur_b3 in visited_b3:
            continue
        visited_b3.add(cur_b3)
        sv = cur.get("schema_version")
        edges: list[tuple[str, str | None, str | None, str | None, str | None, bool]] = []
        if sv == "common-knowledge.checkpoint.v1":
            edges.append((str(cur["project_uri"]), str(cur["project_record_blake3"]), "common-knowledge.project.v1", None, None, False))
            edges.append((str(cur["experiment_uri"]), str(cur["experiment_record_blake3"]), "common-knowledge.experiment.v1", None, None, False))
            if cur.get("parent_checkpoint_uri") is not None:
                edges.append((str(cur["parent_checkpoint_uri"]), str(cur["parent_checkpoint_blake3"]), "common-knowledge.checkpoint.v1", None, None, False))
            for ic in cur.get("included_contributions") or ():
                if isinstance(ic, Mapping) and ic.get("contribution_uri"):
                    edges.append((
                        str(ic["contribution_uri"]),
                        str(ic["contribution_record_blake3"]),
                        "common-knowledge.contribution.v1",
                        str(ic.get("contributor_pubkey") or ""),
                        str(ic.get("artifact_blake3") or "") or None,
                        True,
                    ))
        elif sv == "common-knowledge.experiment.v1":
            edges.append((str(cur["project_uri"]), str(cur["project_record_blake3"]), "common-knowledge.project.v1", None, None, False))
            if cur.get("genesis_checkpoint_uri") and cur.get("genesis_checkpoint_blake3"):
                edges.append((str(cur["genesis_checkpoint_uri"]), str(cur["genesis_checkpoint_blake3"]), "common-knowledge.checkpoint.v1", None, None, False))
            dref = cur.get("dataset_manifest_ref")
            cur_uri = f"pubky://{cur['author_pubkey']}{cur['signature']['canonical_storage_path']}"
            if cur_uri == exp_uri_cur:
                if not isinstance(dref, Mapping) or not isinstance(dref.get("manifest_uri"), str) or not isinstance(dref.get("record_blake3"), str):
                    raise CheckpointError("current ExperimentRecord missing dataset_manifest_ref.record_blake3", stages=stages)
                if str(dref["record_blake3"]) != str(manifest["dataset_manifest_blake3"]):
                    raise CheckpointError("ExperimentRecord dataset_manifest_ref.record_blake3 disagrees with CheckpointManifest dataset_manifest_blake3", stages=stages)
            if isinstance(dref, Mapping) and dref.get("manifest_uri"):
                d_uri, d_b3 = str(dref["manifest_uri"]), str(dref["record_blake3"])
                edges.append((d_uri, d_b3, "common-knowledge.dataset.v1", None, None, cur_uri == exp_uri_cur))
                ds_rec = by_uri.get(d_uri) or ext_by_uri.get(d_uri)
                if ds_rec is not None:
                    if ds_rec.get("dataset_urn") != dref.get("dataset_urn"):
                        raise CheckpointError(f"bundled DatasetManifest {d_uri!r} dataset_urn disagrees with ExperimentRecord", stages=stages)
                    _verify_authenticated_dataset_manifest(ds_rec)
        elif sv == "common-knowledge.project.v1":
            if cur.get("parent_fork_uri") and cur.get("parent_fork_blake3"):
                edges.append((str(cur["parent_fork_uri"]), str(cur["parent_fork_blake3"]), "common-knowledge.fork.v1", None, None, False))
        elif sv == "common-knowledge.dataset.v1":
            _verify_authenticated_dataset_manifest(cur)
            if cur.get("project_uri") and cur.get("project_record_blake3"):
                edges.append((str(cur["project_uri"]), str(cur["project_record_blake3"]), "common-knowledge.project.v1", None, None, False))
            if cur.get("parent_dataset_uri") and cur.get("parent_dataset_blake3"):
                edges.append((str(cur["parent_dataset_uri"]), str(cur["parent_dataset_blake3"]), "common-knowledge.dataset.v1", None, None, True))
        elif sv == "common-knowledge.contribution.v1":
            edges.append((str(cur["project_uri"]), None, "common-knowledge.project.v1", None, None, False))
            edges.append((str(cur["experiment_uri"]), None, "common-knowledge.experiment.v1", None, None, False))
            if cur.get("parent_checkpoint_uri") and cur.get("parent_checkpoint_blake3"):
                edges.append((str(cur["parent_checkpoint_uri"]), str(cur["parent_checkpoint_blake3"]), "common-knowledge.checkpoint.v1", None, None, False))
            if cur.get("target_uri") and cur.get("target_record_blake3"):
                edges.append((str(cur["target_uri"]), str(cur["target_record_blake3"]), None, None, None, False))

        for ref_uri, exp_b3, exp_sv, exp_author, exp_artifact_b3, required in edges:
            in_bundle = ref_uri in by_uri
            if in_bundle and ref_uri in ext_by_uri and record_canonical_blake3(by_uri[ref_uri]) != record_canonical_blake3(ext_by_uri[ref_uri]):
                raise CheckpointError(f"bundled record {ref_uri!r} disagrees with external trust context record", stages=stages)
            target = by_uri.get(ref_uri) if in_bundle else ext_by_uri.get(ref_uri)
            if target is None:
                if required:
                    raise CheckpointError(f"required provenance record missing from meta/records_bundle.jsonl: {ref_uri!r}", stages=stages)
                continue
            if exp_sv is not None and target.get("schema_version") != exp_sv:
                raise CheckpointError(f"bundled record {ref_uri!r} schema {target.get('schema_version')!r} disagrees with expected {exp_sv!r}", stages=stages)
            if exp_b3 is not None and record_canonical_blake3(target) != exp_b3:
                raise CheckpointError(f"bundled record {ref_uri!r} digest disagrees with provenance reference", stages=stages)
            if exp_author is not None and str(target.get("author_pubkey")) != exp_author:
                raise CheckpointError(f"bundled record {ref_uri!r} author disagrees with provenance reference", stages=stages)
            if exp_artifact_b3 is not None:
                if target.get("kind") == "mirror_receipt":
                    if str(target.get("target_bundle_merkle_blake3") or "") != exp_artifact_b3:
                        raise CheckpointError(f"bundled mirror_receipt {ref_uri!r} target_bundle_merkle_blake3 disagrees with included_contributions reference", stages=stages)
                else:
                    art = target.get("artifact")
                    if not isinstance(art, Mapping) or str(art.get("blake3") or "") != exp_artifact_b3:
                        raise CheckpointError(f"bundled record {ref_uri!r} artifact.blake3 disagrees with included_contributions reference", stages=stages)
            if in_bundle:
                reachable_uris.add(ref_uri)
            queue.append(target)

    unreferenced = sorted(u for u in by_uri if u not in reachable_uris)
    if unreferenced:
        raise CheckpointError(f"unreferenced record(s) in meta/records_bundle.jsonl: {unreferenced!r}", stages=stages)


def load_and_verify_checkpoint(
    checkpoint_dir: Path, manifest: Mapping[str, Any], *, expected_dataset_manifest_blake3: str | None = None,
    project_record: Mapping[str, Any] | None = None, experiment_record: Mapping[str, Any] | None = None,
    parent_checkpoint_record: Mapping[str, Any] | None = None,
    allow_cross_project_fork_anchor: bool = False,
    parent_project_record: Mapping[str, Any] | None = None,
    parent_experiment_record: Mapping[str, Any] | None = None,
    expected_project_uri: str | None = None,
    expected_project_blake3: str | None = None, expected_coordinator_pubkey: str | None = None,
    expected_parent_project_uri: str | None = None,
    expected_parent_checkpoint_blake3: str | None = None,
    expected_parent_coordinator_pubkey: str | None = None,
    materialize_tensors: bool = True,
    allow_readonly_cas_hardlinks: bool = False,
) -> dict[str, Any]:
    stages: dict[str, bool] = {"schema_valid": False, "zero_pickle_verified": False, "bundle_hashes_verified": False, "state_roles_complete": False, "publisher_authorized": False}
    try: manifest_b3 = verify_public_record_strict(manifest); validate_against_v1_schema(manifest, "common-knowledge.checkpoint.v1"); stages["schema_valid"] = True
    except Exception as exc: raise CheckpointError(f"CheckpointManifest signature or schema invalid: {exc}", stages=stages) from exc
    if expected_dataset_manifest_blake3 is not None:
        if not isinstance(expected_dataset_manifest_blake3, str) or not _HEX64_RE.fullmatch(expected_dataset_manifest_blake3):
            raise CheckpointError("invalid expected_dataset_manifest_blake3: must be 64-char lowercase hex", stages=stages)
        if manifest["dataset_manifest_blake3"] != expected_dataset_manifest_blake3:
            raise CheckpointError("dataset_manifest_blake3 mismatch against CheckpointManifest", stages=stages)
    try: root = assert_no_symlink_components(Path(checkpoint_dir)); recover_checkpoint_journal(root); root_st = os.lstat(root)
    except (OSError, ValueError) as exc: raise CheckpointError(f"checkpoint directory inaccessible or symlinked: {exc}", stages=stages) from exc
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        raise CheckpointError(f"checkpoint directory missing or symlinked: {checkpoint_dir}", stages=stages)

    private_st_files: dict[str, Any] = {}
    try:
        _audit_checkpoint_tree(root, {str(e["relative_path"]) for e in manifest["files"]}, stages, allow_readonly_cas_hardlinks=allow_readonly_cas_hardlinks)
        expected_st_bytes = sum(int(e["byte_length"]) for e in manifest["files"] if e["format"] == "safetensors")
        want_mmap = materialize_tensors and expected_st_bytes > DEFAULT_MAX_MATERIALIZE_BYTES
        verified_entries, loaded_raw, loaded_modes, st_headers, verified_st_bytes, computed_digs, total_st_bytes = [], {}, {}, {}, {}, {}, 0
        for entry in manifest["files"]:
            rel = str(entry["relative_path"]); validate_relative_path(rel, safe_only=True)
            if entry["format"] == "safetensors":
                need_capture = (rel == "rng_and_schedule.safetensors") or (materialize_tensors and not want_mmap)
                dig, hinfo = _verify_safetensors_file_streaming(
                    root / rel, max_bytes=DEFAULT_MAX_TENSOR_BYTES,
                    allow_readonly_cas_hardlinks=allow_readonly_cas_hardlinks,
                    capture_bytes=need_capture, isolate_mmap_tmp=want_mmap,
                )
                if "verified_bytes" in hinfo: verified_st_bytes[rel] = hinfo.pop("verified_bytes")
                if "private_mmap_snapshot" in hinfo: private_st_files[rel] = hinfo.pop("private_mmap_snapshot")
                st_headers[rel], computed_digs[rel], total_st_bytes = hinfo, dig, total_st_bytes + int(dig["byte_length"])
            else:
                raw, fmode = _read_checkpoint_file_nofollow(root / rel, max_bytes=DEFAULT_MAX_CKPT_FILE_BYTES, allow_readonly_cas_hardlinks=allow_readonly_cas_hardlinks)
                loaded_raw[rel], loaded_modes[rel], computed_digs[rel] = raw, fmode, file_digests(raw, piece_length=262_144)
            verified_entries.append(dict(entry))
        if (root / "src").is_dir():
            if allow_readonly_cas_hardlinks: _validate_inmemory_source_files(loaded_raw, loaded_modes)
            else: validate_unpacked_source_tree(root / "src", allow_executables=False)
        stages["zero_pickle_verified"] = True

        for entry in verified_entries:
            rel, dig = str(entry["relative_path"]), computed_digs[str(entry["relative_path"])]
            if any(dig[k] != entry[k] for k in ("byte_length", "sha256", "blake3", "pieces_root")):
                raise CheckpointError(f"cryptographic digest mismatch on checkpoint file {rel!r}", stages=stages)
        if compute_bundle_merkle_blake3(verified_entries) != manifest["bundle_merkle_blake3"] or "meta/records_bundle.jsonl" not in loaded_raw:
            raise CheckpointError("bundle_merkle_blake3 mismatch or missing meta/records_bundle.jsonl", stages=stages)
        prior_records = validate_records_bundle_acyclic(loaded_raw["meta/records_bundle.jsonl"], forbidden_storage_path=str(manifest["signature"]["canonical_storage_path"]), forbidden_author_pubkey=str(manifest["author_pubkey"]), forbidden_record_blake3=manifest_b3, forbidden_checkpoint_id=str(manifest["checkpoint_id"]))
        stages["bundle_hashes_verified"] = True

        cursor = loads_strict_ijson(loaded_raw["data_stream_cursor.json"])
        if cursor != manifest["data_stream_cursor"]: raise CheckpointError("data_stream_cursor.json disagrees with signed CheckpointManifest", stages=stages)
        outer_rel = "outer_state.safetensors" if "outer_state.safetensors" in st_headers else ("outer_opt.safetensors" if "outer_opt.safetensors" in st_headers else None)
        if "model.safetensors" not in st_headers or outer_rel is None or "rng_and_schedule.safetensors" not in st_headers:
            raise CheckpointError("missing required model, outer_state, or rng_and_schedule safetensors file", stages=stages)
        inner_rels = {int(r[17:-12]): r for r in st_headers if r.startswith("inner_optim_slot_") and r.endswith(".safetensors")}
        ef_rels = {int(r[19:-12]): r for r in st_headers if r.startswith("sparseloco_ef_slot_") and r.endswith(".safetensors")}
        _, rng_st_tensors, _ = decode_safetensors_dict(verified_st_bytes["rng_and_schedule.safetensors"])
        sched_step, sched_round = struct.unpack("<2q", rng_st_tensors["schedule.counters"][2])
        if sched_step != int(manifest["global_step"]) or sched_round != int(manifest["outer_round"]) or sched_step != int(cursor["global_step"]):
            raise CheckpointError("rng_and_schedule.safetensors counters disagree with manifest/cursor", stages=stages)
        rng_json, trainer_state, config = loads_strict_ijson(loaded_raw["rng_state.json"]), loads_strict_ijson(loaded_raw["trainer_state.json"]), loads_strict_ijson(loaded_raw["config.json"])
        if not isinstance(trainer_state, dict) or not isinstance(config, dict) or not isinstance(rng_json, dict):
            raise CheckpointError("checkpoint JSON state files must be objects", stages=stages)
        ts_step, ts_round = trainer_state.get("global_step"), trainer_state.get("outer_round")
        if (isinstance(ts_step, bool) or not isinstance(ts_step, int) or ts_step < 0 or ts_step != sched_step
                or isinstance(ts_round, bool) or not isinstance(ts_round, int) or ts_round < 0 or ts_round != sched_round):
            raise CheckpointError(f"trainer_state step/outer_round ({ts_step}, {ts_round}) disagrees with manifest/schedule ({sched_step}, {sched_round})", stages=stages)
        expected_slots = set(range(int(config.get("logical_worker_slots", 4))))
        if not expected_slots.issubset(inner_rels.keys()) or not expected_slots.issubset(ef_rels.keys()):
            raise CheckpointError(f"missing logical worker state slots (inner={sorted(inner_rels)}, ef={sorted(ef_rels)})", stages=stages)
        m_hdr = st_headers["model.safetensors"]["tensors"]
        if not m_hdr or any(dt != "F32" for dt, _ in m_hdr.values()): raise CheckpointError("model.safetensors missing or contains non-F32 tensors", stages=stages)
        m_shapes = {k: tuple(sh) for k, (_, sh) in m_hdr.items()}
        for k, (dt, sh) in st_headers[outer_rel]["tensors"].items():
            if k != "_empty_sentinel" and (dt != "F32" or k not in m_shapes or tuple(sh) != m_shapes[k]):
                raise CheckpointError(f"outer optimizer tensor {k!r} shape/dtype mismatch against model", stages=stages)
        for s_idx, rel in sorted(inner_rels.items()):
            for k, (dt, sh) in st_headers[rel]["tensors"].items():
                if dt != "F32": raise CheckpointError(f"inner_optim slot {s_idx} tensor {k!r} has non-F32 dtype {dt!r}", stages=stages)
                if k == "adamw.step":
                    if tuple(sh) != (1,): raise CheckpointError(f"inner_optim slot {s_idx} adamw.step bad shape {sh}", stages=stages)
                elif k.startswith(("m.", "v.", "slot_weight.")):
                    pname = k[12:] if k.startswith("slot_weight.") else k[2:]
                    if pname not in m_shapes or tuple(sh) != m_shapes[pname]: raise CheckpointError(f"inner_optim slot {s_idx} tensor {k!r} key/shape mismatch against model", stages=stages)
                elif k != "_empty_sentinel": raise CheckpointError(f"inner_optim slot {s_idx} unexpected tensor key {k!r}", stages=stages)
        for s_idx, rel in sorted(ef_rels.items()):
            for k, (dt, sh) in st_headers[rel]["tensors"].items():
                if k != "_empty_sentinel" and (dt != "F32" or k not in m_shapes or len(m_shapes[k]) != 2 or tuple(sh) != m_shapes[k]):
                    raise CheckpointError(f"sparseloco_ef slot {s_idx} tensor {k!r} key/shape/dtype mismatch against 2D model weights", stages=stages)

        storage_mode, model_weights, outer_opt, inner_slots, slot_weights, ef_slots = "none", {}, {}, {}, {}, {}
        if materialize_tensors:
            use_mmap = total_st_bytes > DEFAULT_MAX_MATERIALIZE_BYTES
            storage_mode = "mmap" if use_mmap else "memory"
            def _open_mm(r: str, **kw: Any) -> MmapSafetensorsDict:
                snap = private_st_files.get(r)
                if snap is None: raise CheckpointError(f"missing verified mmap snapshot for {r!r}", stages=stages)
                return MmapSafetensorsDict(root / r, allow_readonly_cas_hardlinks=allow_readonly_cas_hardlinks, _verified_snapshot=snap, **kw)
            _ld = _open_mm if use_mmap else (lambda r, **kw: _unpack_f32_state_dict(verified_st_bytes[r]))
            model_weights, outer_opt = _ld("model.safetensors"), _ld(outer_rel)
            for s_idx, rel in sorted(inner_rels.items()):
                if use_mmap:
                    inner_slots[s_idx] = _open_mm(rel, exclude_prefix="slot_weight.")
                    sw_v = _open_mm(rel, include_prefix="slot_weight.", strip_prefix="slot_weight.")
                    if len(sw_v): slot_weights[s_idx] = sw_v
                    else: sw_v.close()
                else:
                    unp = _ld(rel); inner_slots[s_idx] = {k: v for k, v in unp.items() if not k.startswith("slot_weight.")}
                    if sw_only := {k[12:]: v for k, v in unp.items() if k.startswith("slot_weight.")}: slot_weights[s_idx] = sw_only
            for s_idx, rel in sorted(ef_rels.items()):
                ef_slots[s_idx] = _open_mm(rel, skip_keys=frozenset({"_empty_sentinel"})) if use_mmap else {k: v for k, v in _ld(rel).items() if k != "_empty_sentinel"}
        stages["state_roles_complete"] = True

        if (project_record is None) and (expected_project_uri is None) and (expected_project_blake3 is None) and (expected_coordinator_pubkey is None):
            raise CheckpointError("unauthorized publisher: external trust anchor required (project_record, expected_project_uri, expected_project_blake3, or expected_coordinator_pubkey)", stages=stages)
        by_uri = {f"pubky://{r['author_pubkey']}{r['signature']['canonical_storage_path']}": r for r in prior_records}
        proj = project_record if project_record is not None else by_uri.get(str(manifest["project_uri"]))
        exp = experiment_record if experiment_record is not None else by_uri.get(str(manifest["experiment_uri"]))
        parent_ckpt = parent_checkpoint_record if parent_checkpoint_record is not None else (by_uri.get(str(manifest["parent_checkpoint_uri"])) if manifest.get("parent_checkpoint_uri") is not None else None)
        if proj is None or exp is None: raise CheckpointError("unauthorized publisher: ProjectRecord or ExperimentRecord missing", stages=stages)
        validate_against_v1_schema(proj, "common-knowledge.project.v1")
        validate_against_v1_schema(exp, "common-knowledge.experiment.v1")
        proj_uri_actual, proj_b3_actual = f"pubky://{proj['author_pubkey']}{proj['signature']['canonical_storage_path']}", verify_public_record_strict(proj)
        if (expected_project_uri is not None and proj_uri_actual != expected_project_uri) or (expected_project_blake3 is not None and proj_b3_actual != expected_project_blake3) or (expected_coordinator_pubkey is not None and (str(exp.get("coordinator_pubkey")) != expected_coordinator_pubkey or str(proj.get("author_pubkey")) != expected_coordinator_pubkey)):
            raise CheckpointError("unauthorized publisher: external trust anchor mismatch (expected_project_uri / expected_project_blake3 / expected_coordinator_pubkey)", stages=stages)
        if experiment_record is None and expected_coordinator_pubkey is None and str(exp.get("author_pubkey")) != str(proj.get("author_pubkey")):
            raise CheckpointError("unauthorized publisher: bundled ExperimentRecord not authored by pinned ProjectRecord owner (supply experiment_record or expected_coordinator_pubkey for third-party experiment)", stages=stages)
        p_proj = parent_project_record if parent_project_record is not None else (by_uri.get(str(parent_ckpt["project_uri"])) if (allow_cross_project_fork_anchor and parent_ckpt is not None) else None)
        p_exp = parent_experiment_record if parent_experiment_record is not None else (by_uri.get(str(parent_ckpt["experiment_uri"])) if (allow_cross_project_fork_anchor and parent_ckpt is not None) else None)
        if p_proj is not None:
            validate_against_v1_schema(p_proj, "common-knowledge.project.v1")
        if p_exp is not None:
            validate_against_v1_schema(p_exp, "common-knowledge.experiment.v1")
        if (
            allow_cross_project_fork_anchor
            and p_proj is not None
            and p_exp is not None
            and parent_experiment_record is None
            and expected_parent_coordinator_pubkey is None
            and expected_parent_checkpoint_blake3 is None
            and str(p_exp.get("author_pubkey")) != str(p_proj.get("author_pubkey"))
        ):
            raise CheckpointError("unauthorized publisher: bundled parent ExperimentRecord not authored by parent ProjectRecord owner", stages=stages)
        verify_publisher_authorization(
            manifest, proj, exp, parent_checkpoint=parent_ckpt,
            allow_cross_project_fork_anchor=allow_cross_project_fork_anchor,
            parent_project=p_proj, parent_experiment=p_exp,
        )
        if expected_parent_project_uri is not None or expected_parent_checkpoint_blake3 is not None or expected_parent_coordinator_pubkey is not None:
            if parent_ckpt is None:
                raise CheckpointError("unauthorized publisher: external parent trust pin supplied for checkpoint without parent", stages=stages)
            p_ckpt_b3_actual = verify_public_record_strict(parent_ckpt)
            p_proj_eff = p_proj if p_proj is not None else proj
            p_exp_eff = p_exp if p_exp is not None else exp
            p_proj_uri_actual = f"pubky://{p_proj_eff['author_pubkey']}{p_proj_eff['signature']['canonical_storage_path']}"
            if (
                (expected_parent_checkpoint_blake3 is not None and p_ckpt_b3_actual != expected_parent_checkpoint_blake3)
                or (expected_parent_project_uri is not None and (p_proj_uri_actual != expected_parent_project_uri or str(parent_ckpt.get("project_uri")) != expected_parent_project_uri))
                or (expected_parent_coordinator_pubkey is not None and (str(p_exp_eff.get("coordinator_pubkey")) != expected_parent_coordinator_pubkey or str(p_proj_eff.get("author_pubkey")) != expected_parent_coordinator_pubkey))
            ):
                raise CheckpointError("unauthorized publisher: external parent trust anchor pin mismatch", stages=stages)
        _verify_records_bundle_provenance_closure(manifest, proj, exp, parent_ckpt, p_proj, p_exp, by_uri, stages)
        stages["publisher_authorized"] = True
    except CheckpointError: raise
    except (ArtifactValidationError, CryptoContractError, ValidationError, KeyError, OSError, ValueError, struct.error) as exc:
        raise CheckpointError(f"checkpoint verification failed: {exc}", stages=stages) from exc
    finally:
        for tf in private_st_files.values():
            try: tf.close()
            except Exception: pass

    return {"manifest_blake3": manifest_b3, "publisher_authorized": True, "stages": stages, "tensors_materialized": bool(materialize_tensors), "tensor_storage_mode": storage_mode, "safetensors_headers": st_headers, "safetensors_paths": {rel: root / rel for rel in st_headers}, "model_weights": model_weights, "outer_opt_state": outer_opt, "inner_optim_slots": inner_slots, "slot_weights_slots": slot_weights, "ef_residuals_slots": ef_slots, "rng_state": rng_json, "rng_and_schedule_tensors": rng_st_tensors, "data_stream_cursor": cursor, "trainer_state": trainer_state, "config": config, "prior_records": prior_records, "loaded_raw": loaded_raw}
