# SPDX-License-Identifier: Apache-2.0
"""Hardened zero-pickle structural validators for safetensors, GGUF, .tok16, and unpacked source trees."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
from pathlib import Path
from typing import Any, Sequence

from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS, SAFETENSORS_HEADER_HARD_CAP
from ck_core.jcs import JsonContractError, loads_strict_ijson
from ck_core.paths import PathContractError, check_bundle_path_collisions, validate_relative_path
from ck_core.spdx import SpdxError, validate_spdx_expression

MAX_SOURCE_FILE_BYTES = 1_048_576
MAX_SOURCE_TREE_BYTES = 16_777_216
MAX_SOURCE_TREE_FILES = 4_096
MAX_GGUF_METADATA_BYTES = 67_108_864
MAX_TENSOR_NUMEL = 1 << 62

BANNED_MAGIC_PREFIXES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive"),
    (b"PK\x05\x06", "ZIP empty archive"),
    (b"PK\x07\x08", "ZIP spanned archive"),
    (b"\x80\x02", "Python pickle protocol 2"),
    (b"\x80\x03", "Python pickle protocol 3"),
    (b"\x80\x04", "Python pickle protocol 4"),
    (b"\x80\x05", "Python pickle protocol 5"),
    (b"(dp0", "Python pickle protocol 0"),
    (b"ccopy_reg", "Python pickle global import"),
    (b"cposix", "Python pickle posix import"),
    (b"cos\n", "Python pickle os import"),
    (b"cnt\n", "Python pickle nt import"),
    (b"\x7fELF", "ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary"),
    (b"\xce\xfa\xed\xfe", "Mach-O 32-bit LE binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE binary"),
    (b"\xca\xfe\xba\xbe", "Mach-O fat binary"),
    (b"MZ", "PE/MZ executable"),
    (b"\x00asm", "WebAssembly binary"),
    (b"\x1f\x8b", "GZIP archive"),
    (b"\x28\xb5\x2f\xfd", "ZSTD archive"),
)

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
    28: ("F64", 1, 8), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
}

# Allowed per-tensor ggml_type IDs for each llama.cpp general.file_type profile.
GGUF_FILE_TYPE_ALLOWED_TENSORS: dict[int, frozenset[int]] = {
    0: frozenset({0}),                          # ALL_F32
    1: frozenset({0, 1}),                       # MOSTLY_F16
    2: frozenset({0, 1, 2, 30}),                # MOSTLY_Q4_0 (pure Q4_0 + F32/F16/BF16 norms)
    3: frozenset({0, 1, 3, 30}),                # MOSTLY_Q4_1
    7: frozenset({0, 1, 8, 30}),                # MOSTLY_Q8_0
    8: frozenset({0, 1, 6, 30}),                # MOSTLY_Q5_0
    9: frozenset({0, 1, 7, 30}),                # MOSTLY_Q5_1
    10: frozenset({0, 1, 10, 11, 14, 30}),      # MOSTLY_Q2_K
    11: frozenset({0, 1, 11, 12, 14, 30}),      # MOSTLY_Q3_K_S
    12: frozenset({0, 1, 11, 12, 14, 30}),      # MOSTLY_Q3_K_M
    13: frozenset({0, 1, 11, 12, 13, 14, 30}),  # MOSTLY_Q3_K_L
    14: frozenset({0, 1, 12, 13, 14, 30}),      # MOSTLY_Q4_K_S
    15: frozenset({0, 1, 12, 13, 14, 30}),      # MOSTLY_Q4_K_M
    16: frozenset({0, 1, 13, 14, 30}),          # MOSTLY_Q5_K_S
    17: frozenset({0, 1, 13, 14, 30}),          # MOSTLY_Q5_K_M
    18: frozenset({0, 1, 14, 30}),              # MOSTLY_Q6_K
    32: frozenset({0, 30}),                     # MOSTLY_BF16
    36: frozenset({0, 1, 30, 34}),              # MOSTLY_TQ1_0
    37: frozenset({0, 1, 30, 35}),              # MOSTLY_TQ2_0
}
PURE_TRAINING_GGML_TYPES: frozenset[int] = frozenset({0, 1, 2, 8, 30, 34, 35})

GGUF_SCALAR_SIZES: dict[int, int] = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class ArtifactValidationError(ValueError):
    """Raised when a binary artifact or unpacked source tree fails structural validation."""


def reject_banned_magic_and_polyglots(data: bytes) -> None:
    """Reject banned pickle, archive, executable magic prefixes and trailing ZIP EOCD polyglots."""
    for magic, label in BANNED_MAGIC_PREFIXES:
        if data.startswith(magic):
            raise ArtifactValidationError(f"rejected banned magic header ({label})")
    if len(data) >= 262 and data[257:262] == b"ustar":
        raise ArtifactValidationError("rejected TAR archive (ustar signature at offset 257)")
    if b"PK\x05\x06" in data[max(0, len(data) - 65_557) :]:
        raise ArtifactValidationError("rejected trailing ZIP EOCD polyglot marker")


def _max_json_depth(obj: Any, limit: int = 4) -> int:
    stack: list[tuple[Any, int]] = [(obj, 0)]
    best = 0
    while stack:
        cur, depth = stack.pop()
        if isinstance(cur, dict):
            nd = depth + 1
            if nd > limit:
                return nd
            best = max(best, nd)
            for v in cur.values():
                stack.append((v, nd))
        elif isinstance(cur, list):
            nd = depth + 1
            if nd > limit:
                return nd
            best = max(best, nd)
            for v in cur:
                stack.append((v, nd))
    return best


def _check_finite_floats(dtype: str, raw: memoryview) -> None:
    if dtype == "F32":
        for (val,) in struct.iter_unpack("<f", raw):
            if not math.isfinite(val):
                raise ArtifactValidationError("non-finite F32 value (NaN or Inf) detected")
    elif dtype == "F64":
        for (val,) in struct.iter_unpack("<d", raw):
            if not math.isfinite(val):
                raise ArtifactValidationError("non-finite F64 value (NaN or Inf) detected")
    elif dtype == "F16":
        for (bits,) in struct.iter_unpack("<H", raw):
            if (bits & 0x7C00) == 0x7C00:
                raise ArtifactValidationError("non-finite F16 value (NaN or Inf) detected")
    elif dtype == "BF16":
        for (bits,) in struct.iter_unpack("<H", raw):
            if (bits & 0x7F80) == 0x7F80:
                raise ArtifactValidationError("non-finite BF16 value (NaN or Inf) detected")
    elif dtype == "F8_E5M2":
        if any((b & 0x7C) == 0x7C for b in raw):
            raise ArtifactValidationError("non-finite F8_E5M2 value (NaN or Inf) detected")
    elif dtype == "F8_E4M3":
        if any((b & 0x7F) == 0x7F for b in raw):
            raise ArtifactValidationError("non-finite F8_E4M3 value (NaN or Inf) detected")


def validate_safetensors_bytes(
    data: bytes,
    max_header_bytes: int = SAFETENSORS_HEADER_HARD_CAP,
) -> dict[str, Any]:
    """Validate safetensors bytes per common-knowledge-v1.md Sec 3.2 and Gate 7."""
    reject_banned_magic_and_polyglots(data)
    if len(data) < 10:
        raise ArtifactValidationError("safetensors file too short (< 10 bytes)")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    if header_len < 2 or header_len > min(max_header_bytes, SAFETENSORS_HEADER_HARD_CAP):
        raise ArtifactValidationError(f"safetensors header length {header_len} outside [2, {SAFETENSORS_HEADER_HARD_CAP}]")
    if 8 + header_len > len(data):
        raise ArtifactValidationError("safetensors header_len exceeds file size")

    try:
        header = loads_strict_ijson(data[8 : 8 + header_len])
    except (JsonContractError, RecursionError, OverflowError, ValueError) as exc:
        raise ArtifactValidationError(f"invalid safetensors JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ArtifactValidationError("safetensors header must be a JSON object")
    if _max_json_depth(header, limit=4) > 4:
        raise ArtifactValidationError("safetensors header exceeds max JSON nesting depth of 4")

    data_region = memoryview(data)[8 + header_len :]
    data_len = len(data_region)
    intervals: list[tuple[int, int, str, str]] = []
    tensor_count = 0

    for key, val in header.items():
        if key == "__metadata__":
            if not isinstance(val, dict) or not all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in val.items()):
                raise ArtifactValidationError("safetensors __metadata__ must be flat string-to-string")
            if len(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65_536:
                raise ArtifactValidationError("safetensors __metadata__ serialized JSON exceeds 65,536 bytes")
            continue

        tensor_count += 1
        if tensor_count > 65_536:
            raise ArtifactValidationError("safetensors tensor_count exceeds 65,536")
        if not isinstance(val, dict) or set(val.keys()) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactValidationError(f"malformed tensor descriptor for {key!r}")

        dtype, shape, offsets = val["dtype"], val["shape"], val["data_offsets"]
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_BYTES:
            raise ArtifactValidationError(f"disallowed safetensors dtype {dtype!r}")
        if not isinstance(shape, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape):
            raise ArtifactValidationError(f"invalid tensor shape for {key!r}")
        if not isinstance(offsets, list) or len(offsets) != 2 or any(not isinstance(o, int) or isinstance(o, bool) or o < 0 for o in offsets):
            raise ArtifactValidationError(f"invalid data_offsets for {key!r}")

        begin, end = offsets
        if begin > end or end > data_len:
            raise ArtifactValidationError(f"out-of-bounds data_offsets [{begin}, {end}) for {key!r}")

        numel = 1
        for d in shape:
            numel *= d
            if numel > MAX_TENSOR_NUMEL:
                raise ArtifactValidationError(f"tensor element count exceeds 2^62 ceiling for {key!r}")
        expected_bytes = numel * SAFETENSORS_DTYPE_BYTES[dtype]
        if end - begin != expected_bytes:
            raise ArtifactValidationError(f"tensor {key!r} byte length {end - begin} != shape*dtype ({expected_bytes})")
        intervals.append((begin, end, dtype, key))

    intervals.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for begin, end, dtype, name in intervals:
        if begin < cursor:
            raise ArtifactValidationError(f"overlapping safetensors offsets at {name!r}")
        if begin > cursor:
            raise ArtifactValidationError(f"non-dense gap in safetensors offsets before {name!r}")
        _check_finite_floats(dtype, data_region[begin:end])
        cursor = end

    if cursor != data_len:
        raise ArtifactValidationError(f"safetensors trailing unreferenced bytes ({data_len - cursor} B)")
    return {"tensor_count": tensor_count, "header_bytes": header_len, "data_bytes": data_len}


class _BinReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0
        self.bound = len(data)

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.bound:
            raise ArtifactValidationError("unexpected EOF or metadata budget exceeded while parsing GGUF")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def u32(self) -> int:
        return int(struct.unpack("<I", self.take(4))[0])

    def u64(self) -> int:
        return int(struct.unpack("<Q", self.take(8))[0])

    def string(self) -> str:
        length = self.u64()
        if length > 1_048_576:
            raise ArtifactValidationError(f"GGUF string length {length} exceeds 1,048,576 B")
        raw = self.take(length)
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ArtifactValidationError(f"invalid UTF-8 in GGUF string: {exc}") from exc


def _read_gguf_value(reader: _BinReader, vtype: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ArtifactValidationError("GGUF nested array depth exceeded")
    if vtype == 8:
        return reader.string()
    if vtype == 9:
        elem_type, count = reader.u32(), reader.u64()
        if count > 1_048_576:
            raise ArtifactValidationError(f"GGUF array length {count} exceeds 1,048,576")
        if elem_type in GGUF_SCALAR_SIZES:
            reader.take(count * GGUF_SCALAR_SIZES[elem_type])
            return f"<array[{count}]>"
        if elem_type in {8, 9}:
            return [_read_gguf_value(reader, elem_type, depth + 1) for _ in range(count)]
        raise ArtifactValidationError(f"unknown GGUF array element type {elem_type}")
    if vtype not in GGUF_SCALAR_SIZES:
        raise ArtifactValidationError(f"unknown GGUF KV value type {vtype}")
    raw = reader.take(GGUF_SCALAR_SIZES[vtype])
    if vtype == 4:
        return int(struct.unpack("<I", raw)[0])
    if vtype == 5:
        return int(struct.unpack("<i", raw)[0])
    if vtype == 10:
        return int(struct.unpack("<Q", raw)[0])
    if vtype == 7:
        if raw[0] not in (0, 1):
            raise ArtifactValidationError(f"invalid GGUF bool byte {raw[0]}")
        return bool(raw[0])
    return raw


def validate_gguf_bytes(
    data: bytes,
    require_v3: bool = True,
    pure_training_profile: bool = False,
) -> dict[str, Any]:
    """Validate GGUF binary structure, general.file_type compatibility, incremental metadata cap, and alignment."""
    reject_banned_magic_and_polyglots(data)
    if len(data) < 24:
        raise ArtifactValidationError("GGUF file shorter than 24-byte header")

    reader = _BinReader(data)
    if reader.take(4) != b"GGUF":
        raise ArtifactValidationError("invalid GGUF magic bytes (expected b'GGUF')")
    version = reader.u32()
    if version != 3 and (require_v3 or version != 2):
        raise ArtifactValidationError(f"unsupported GGUF version {version}")

    tensor_count, kv_count = reader.u64(), reader.u64()
    if tensor_count > 65_536 or kv_count > 65_536:
        raise ArtifactValidationError("GGUF tensor_count or metadata_kv_count exceeds 65,536")

    # Enforce 64 MiB metadata cap incrementally BEFORE any string/array allocation.
    kv_start = reader.pos
    reader.bound = min(len(data), kv_start + MAX_GGUF_METADATA_BYTES)
    kv: dict[str, Any] = {}
    for _ in range(kv_count):
        key = reader.string()
        if key in kv:
            raise ArtifactValidationError(f"duplicate GGUF metadata key: {key!r}")
        kv[key] = _read_gguf_value(reader, reader.u32())
    reader.bound = len(data)

    arch = kv.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ArtifactValidationError("GGUF missing required string key 'general.architecture'")

    file_type = kv.get("general.file_type")
    if not isinstance(file_type, int) or isinstance(file_type, bool) or file_type not in GGUF_FILE_TYPE_ALLOWED_TENSORS:
        raise ArtifactValidationError(f"GGUF missing or unsupported 'general.file_type': {file_type!r}")
    allowed_ggml = GGUF_FILE_TYPE_ALLOWED_TENSORS[file_type]

    if "general.license" in kv:
        lic = kv["general.license"]
        if not isinstance(lic, str):
            raise ArtifactValidationError("GGUF general.license must be a string")
        try:
            validate_spdx_expression(lic, category="dataset_and_base_weights")
        except SpdxError as exc:
            raise ArtifactValidationError(f"GGUF general.license rejected under OL9: {exc}") from exc

    alignment = kv.get("general.alignment", 32)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment < 32 or alignment > 4096 or (alignment & (alignment - 1)) != 0:
        raise ArtifactValidationError(f"invalid GGUF general.alignment {alignment!r}")

    seen_tensors: set[str] = set()
    tensor_descs: list[tuple[int, int, str, str]] = []
    for _ in range(tensor_count):
        name = reader.string()
        if name in seen_tensors:
            raise ArtifactValidationError(f"duplicate GGUF tensor name: {name!r}")
        seen_tensors.add(name)
        n_dims = reader.u32()
        if n_dims < 1 or n_dims > 4:
            raise ArtifactValidationError(f"GGUF tensor {name!r} n_dims {n_dims} outside [1, 4]")
        dims = [reader.u64() for _ in range(n_dims)]
        if any(d == 0 for d in dims):
            raise ArtifactValidationError(f"GGUF tensor {name!r} has zero dimension")
        numel = 1
        for d in dims:
            numel *= d
            if numel > MAX_TENSOR_NUMEL:
                raise ArtifactValidationError(f"GGUF tensor {name!r} element count exceeds 2^62")

        ggml_type = reader.u32()
        if ggml_type not in GGML_TYPES:
            raise ArtifactValidationError(f"unknown GGUF ggml_type {ggml_type} for {name!r}")
        if ggml_type not in allowed_ggml:
            raise ArtifactValidationError(f"GGUF tensor {name!r} ggml_type={ggml_type} incompatible with general.file_type={file_type}")
        if pure_training_profile and ggml_type not in PURE_TRAINING_GGML_TYPES:
            raise ArtifactValidationError(f"GGUF tensor {name!r} ggml_type={ggml_type} disallowed in pure-training profile")

        offset = reader.u64()
        if offset % alignment != 0:
            raise ArtifactValidationError(f"GGUF tensor {name!r} offset {offset} not aligned to {alignment}")
        tname, blk_elems, blk_bytes = GGML_TYPES[ggml_type]
        if dims[0] % blk_elems != 0:
            raise ArtifactValidationError(f"GGUF tensor {name!r} dim0={dims[0]} not divisible by {tname} block size {blk_elems}")
        n_rows = 1
        for d in dims[1:]:
            n_rows *= d
        n_bytes = (dims[0] // blk_elems) * blk_bytes * n_rows
        tensor_descs.append((offset, offset + n_bytes, tname, name))

    data_start = ((reader.pos + alignment - 1) // alignment) * alignment
    if data_start > len(data) or any(b != 0 for b in data[reader.pos : data_start]):
        raise ArtifactValidationError("GGUF header alignment padding past EOF or non-zero")

    data_region = memoryview(data)[data_start:]
    data_len = len(data_region)
    tensor_descs.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, tname, name in tensor_descs:
        if start < cursor or end > data_len:
            raise ArtifactValidationError(f"GGUF tensor {name!r} overlaps or exceeds EOF")
        if any(b != 0 for b in data_region[cursor:start]):
            raise ArtifactValidationError(f"non-zero GGUF alignment padding before tensor {name!r}")
        if tname in {"F16", "BF16", "F32", "F64"}:
            _check_finite_floats(tname, data_region[start:end])
        cursor = end

    # Allow only exact unpadded tensor end OR exact next alignment boundary filled with 0x00.
    aligned_end = ((cursor + alignment - 1) // alignment) * alignment
    if data_len not in (cursor, aligned_end) or any(b != 0 for b in data_region[cursor:data_len]):
        raise ArtifactValidationError("GGUF trailing bytes violate exact zero-padded alignment")

    return {"version": version, "architecture": arch, "file_type": file_type, "alignment": alignment, "kv_count": kv_count, "tensor_count": tensor_count}


def validate_tok16_bytes(
    data: bytes,
    vocab_size: int,
    expected_token_count: int | None = None,
) -> dict[str, int]:
    """Validate .tok16 (uint16_le) token shard including common banned-magic/polyglot checks."""
    reject_banned_magic_and_polyglots(data)
    if vocab_size < 1 or vocab_size > 65_536:
        raise ArtifactValidationError(f"invalid vocab_size for .tok16: {vocab_size}")
    if len(data) == 0 or len(data) % 2 != 0:
        raise ArtifactValidationError(".tok16 shard must be non-empty with even byte length")
    token_count = len(data) // 2
    if expected_token_count is not None and token_count != expected_token_count:
        raise ArtifactValidationError(f".tok16 token_count {token_count} != expected {expected_token_count}")
    max_tok = -1
    for (tok,) in struct.iter_unpack("<H", data):
        if tok >= vocab_size:
            raise ArtifactValidationError(f".tok16 token ID {tok} >= vocab_size {vocab_size}")
        if tok > max_tok:
            max_tok = tok
    return {"byte_length": len(data), "token_count": token_count, "max_token_id": max_tok}


def validate_archive_entry_paths(
    entries: Sequence[tuple[str, int]],
    allow_executables: bool = False,
) -> list[str]:
    """Preflight-validate candidate extracted entries (rel_path, posix_mode) before unpacking."""
    rel_paths: list[str] = []
    for rel_path, mode in entries:
        if stat.S_ISLNK(mode):
            raise ArtifactValidationError(f"symlink entry rejected: {rel_path!r}")
        if stat.S_ISFIFO(mode) or stat.S_ISCHR(mode) or stat.S_ISBLK(mode) or stat.S_ISSOCK(mode):
            raise ArtifactValidationError(f"special device/FIFO/socket entry rejected: {rel_path!r}")
        if not stat.S_ISREG(mode):
            raise ArtifactValidationError(f"non-regular file entry rejected: {rel_path!r}")
        if not allow_executables and (mode & 0o111) != 0:
            raise ArtifactValidationError(f"executable permission bits disallowed: {rel_path!r}")
        try:
            validate_relative_path(rel_path, safe_only=True)
        except PathContractError as exc:
            raise ArtifactValidationError(str(exc)) from exc
        rel_paths.append(rel_path)
    try:
        check_bundle_path_collisions(rel_paths, safe_only=True)
    except PathContractError as exc:
        raise ArtifactValidationError(str(exc)) from exc
    return sorted(rel_paths)


def _read_regular_nofollow_fd(path: Path, allow_executables: bool, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ArtifactValidationError(f"refused to open {path}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ArtifactValidationError(f"non-regular file (FIFO/device/socket/dir) rejected: {path}")
        if fst.st_nlink > 1:
            raise ArtifactValidationError(f"hardlinked file (st_nlink={fst.st_nlink}) rejected: {path}")
        if not allow_executables and (fst.st_mode & 0o111) != 0:
            raise ArtifactValidationError(f"executable file disallowed: {path}")
        if fst.st_size > max_bytes:
            raise ArtifactValidationError(f"file exceeds {max_bytes}-byte per-file cap: {path}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65_536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ArtifactValidationError(f"file exceeded {max_bytes}-byte cap during read: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def validate_unpacked_source_tree(
    root_dir: Path,
    allow_executables: bool = False,
    max_file_bytes: int = MAX_SOURCE_FILE_BYTES,
    max_total_bytes: int = MAX_SOURCE_TREE_BYTES,
    max_files: int = MAX_SOURCE_TREE_FILES,
) -> list[str]:
    """TOCTOU-safe, symlink/hardlink-rejecting, byte-capped validator for unpacked UTF-8 source trees."""
    try:
        root_st = os.lstat(root_dir)
    except OSError as exc:
        raise ArtifactValidationError(f"unpacked source root inaccessible: {exc}") from exc
    if stat.S_ISLNK(root_st.st_mode):
        raise ArtifactValidationError(f"symlinked root directory rejected: {root_dir}")
    if not stat.S_ISDIR(root_st.st_mode):
        raise ArtifactValidationError(f"unpacked source root is not a directory: {root_dir}")

    collected: list[str] = []
    total_bytes = 0
    for cur_root, dirnames, filenames in os.walk(root_dir, followlinks=False):
        cur_path = Path(cur_root)
        for dname in sorted(dirnames):
            dpath = cur_path / dname
            dst = os.lstat(dpath)
            if stat.S_ISLNK(dst.st_mode):
                raise ArtifactValidationError(f"symlink directory rejected: {dpath.relative_to(root_dir)}")
            if not stat.S_ISDIR(dst.st_mode):
                raise ArtifactValidationError(f"non-directory entry rejected: {dpath.relative_to(root_dir)}")

        for fname in sorted(filenames):
            fpath = cur_path / fname
            rel = fpath.relative_to(root_dir).as_posix()
            st = os.lstat(fpath)
            if stat.S_ISLNK(st.st_mode):
                raise ArtifactValidationError(f"symlink file rejected: {rel}")
            if stat.S_ISFIFO(st.st_mode) or stat.S_ISCHR(st.st_mode) or stat.S_ISBLK(st.st_mode) or stat.S_ISSOCK(st.st_mode):
                raise ArtifactValidationError(f"FIFO/device/socket rejected: {rel}")
            if not stat.S_ISREG(st.st_mode):
                raise ArtifactValidationError(f"non-regular file rejected: {rel}")
            if st.st_nlink > 1:
                raise ArtifactValidationError(f"hardlinked file rejected: {rel}")

            try:
                validate_relative_path(rel, safe_only=True)
            except PathContractError as exc:
                raise ArtifactValidationError(str(exc)) from exc
            if fpath.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS:
                raise ArtifactValidationError(f"banned extension in unpacked source tree: {rel}")

            if len(collected) >= max_files:
                raise ArtifactValidationError(f"unpacked source tree exceeds {max_files}-file cap")
            raw = _read_regular_nofollow_fd(fpath, allow_executables=allow_executables, max_bytes=max_file_bytes)
            total_bytes += len(raw)
            if total_bytes > max_total_bytes:
                raise ArtifactValidationError(f"unpacked source tree exceeds {max_total_bytes}-byte cap")
            reject_banned_magic_and_polyglots(raw)
            if b"\x00" in raw:
                raise ArtifactValidationError(f"NUL byte rejected in unpacked UTF-8 source file: {rel}")
            try:
                raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise ArtifactValidationError(f"invalid UTF-8 in unpacked source file {rel}: {exc}") from exc
            collected.append(rel)

    try:
        check_bundle_path_collisions(collected, safe_only=True)
    except PathContractError as exc:
        raise ArtifactValidationError(str(exc)) from exc
    return sorted(collected)
