# SPDX-License-Identifier: Apache-2.0
"""Hardened zero-pickle structural validators for safetensors, GGUF, .tok16, and unpacked source trees."""

from __future__ import annotations

from collections import deque
import hashlib, io, json, math, os, pickletools, re, stat, struct, sys
from pathlib import Path
from typing import Any, Callable, Sequence

import blake3

from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS, SAFETENSORS_HEADER_HARD_CAP
from ck_core.jcs import JsonContractError, loads_strict_ijson
from ck_core.paths import PathContractError, check_bundle_path_collisions, validate_relative_path
from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves

MAX_SOURCE_FILE_BYTES, MAX_SOURCE_TREE_BYTES, MAX_SOURCE_TREE_FILES = 1_048_576, 16_777_216, 4_096
MAX_GGUF_METADATA_BYTES, MAX_TENSOR_NUMEL = 67_108_864, 1 << 62

BANNED_MAGIC_PREFIXES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive"), (b"PK\x05\x06", "ZIP empty archive"), (b"PK\x07\x08", "ZIP spanned archive"),
    (b"\x80\x02", "Python pickle protocol 2"), (b"\x80\x03", "Python pickle protocol 3"),
    (b"\x80\x04", "Python pickle protocol 4"), (b"\x80\x05", "Python pickle protocol 5"),
    (b"(dp0", "Python pickle protocol 0"), (b"ccopy_reg", "Python pickle global import"),
    (b"cposix", "Python pickle posix import"), (b"cos\n", "Python pickle os import"), (b"cnt\n", "Python pickle nt import"),
    (b"\x7fELF", "ELF executable"), (b"\xfe\xed\xfa\xce", "Mach-O 32-bit binary"), (b"\xce\xfa\xed\xfe", "Mach-O 32-bit LE binary"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit binary"), (b"\xcf\xfa\xed\xfe", "Mach-O 64-bit LE binary"),
    (b"\xca\xfe\xba\xbe", "Mach-O fat binary"), (b"MZ", "PE/MZ executable"), (b"\x00asm", "WebAssembly binary"),
    (b"\x1f\x8b", "GZIP archive"), (b"\x28\xb5\x2f\xfd", "ZSTD archive"),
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

# Exact ggml-common.h byte layouts for floating-point scale/min fields inside every quantized block:
# name -> (block_bytes, tuple of (byte_offset, "F16" | "F32")).
GGML_QUANTIZED_FLOAT_FIELDS: dict[str, tuple[int, tuple[tuple[int, str], ...]]] = {
    "Q4_0": (18, ((0, "F16"),)),
    "Q4_1": (20, ((0, "F16"), (2, "F16"))),
    "Q5_0": (22, ((0, "F16"),)),
    "Q5_1": (24, ((0, "F16"), (2, "F16"))),
    "Q8_0": (34, ((0, "F16"),)),
    "Q8_1": (36, ((0, "F16"), (2, "F16"))),
    "Q2_K": (84, ((80, "F16"), (82, "F16"))),
    "Q3_K": (110, ((108, "F16"),)),
    "Q4_K": (144, ((0, "F16"), (2, "F16"))),
    "Q5_K": (176, ((0, "F16"), (2, "F16"))),
    "Q6_K": (210, ((208, "F16"),)),
    "Q8_K": (292, ((0, "F32"),)),
    "TQ1_0": (54, ((52, "F16"),)),
    "TQ2_0": (66, ((64, "F16"),)),
}
_GGML_PURE_INT_TYPES: frozenset[str] = frozenset({"I8", "I16", "I32", "I64"})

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
GGUF_FILE_TYPE_PRIMARY_GGML: dict[int, int] = {
    0: 0, 1: 1, 2: 2, 3: 3, 7: 8, 8: 6, 9: 7, 10: 10, 11: 11, 12: 11,
    13: 11, 14: 12, 15: 12, 16: 13, 17: 13, 18: 14, 32: 30, 36: 34, 37: 35,
}
_GGUF_UNQUANT_TYPES: frozenset[int] = frozenset({0, 1, 30})
_GGUF_MIXED_K_FILE_TYPES: frozenset[int] = frozenset(range(10, 18))
_GGUF_UTILITY_SUFFIXES: tuple[str, ...] = (
    ".norm.weight", "_norm.weight", "output_norm.weight", ".bias",
    "rope_freqs.weight", "ffn_gate_inp.weight", "pos_embd.weight",
)
_GGUF_FALLBACK_ROLES: frozenset[str] = frozenset(
    {"token_embd", "output", "attn_v", "attn_output", "ffn_down", "ffn_down_exps", "ssm_out"}
)
PURE_TRAINING_GGML_TYPES: frozenset[int] = frozenset({0, 1, 2, 8, 30, 34, 35})

GGUF_SCALAR_SIZES: dict[int, int] = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_PICKLE_IDENT_PAIR_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_.]* [A-Za-z_][A-Za-z0-9_.]*\Z")
_PICKLE_STR_PUSH_OPS: frozenset[str] = frozenset(
    {"STRING", "BINSTRING", "SHORT_BINSTRING", "UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8"}
)


class ArtifactValidationError(ValueError):
    """Raised when a binary artifact or unpacked source tree fails structural validation."""


def _is_executable_ascii_pickle(data: bytes) -> bool:
    """Non-executing protocol-0..5 pickle detector failing closed on valid-op budget exhaustion."""
    if not data:
        return False
    str_pushes, has_exec, saw_stop, op_count = 0, False, False, 0
    try:
        for op, arg, _ in pickletools.genops(io.BytesIO(data[:65_536])):
            op_count += 1
            if op_count > 512:
                return True
            name = op.name
            if name in _PICKLE_STR_PUSH_OPS:
                str_pushes += 1
            elif (name in {"GLOBAL", "INST"} and isinstance(arg, str) and _PICKLE_IDENT_PAIR_RE.match(arg)) or (
                name == "STACK_GLOBAL" and str_pushes >= 2
            ) or name in {"EXT1", "EXT2", "EXT4"}:
                has_exec = True
            elif name == "STOP":
                saw_stop = True
                break
    except ValueError as exc:
        return len(data) > 65_536 and "exhausted before seeing STOP" in str(exc)
    except Exception:
        return False
    return saw_stop and has_exec


def reject_banned_magic_and_polyglots_head_tail(head: bytes, tail: bytes) -> None:
    """Reject banned pickle, archive, executable magic prefixes on head and ZIP EOCD on tail."""
    for magic, label in BANNED_MAGIC_PREFIXES:
        if head.startswith(magic):
            raise ArtifactValidationError(f"rejected banned magic header ({label})")
    if _is_executable_ascii_pickle(head):
        raise ArtifactValidationError("rejected executable protocol-0/1 Python pickle stream")
    if len(head) >= 262 and head[257:262] == b"ustar":
        raise ArtifactValidationError("rejected TAR archive (ustar signature at offset 257)")
    if b"PK\x05\x06" in tail[-65_557:]:
        raise ArtifactValidationError("rejected trailing ZIP EOCD polyglot marker")


def reject_banned_magic_and_polyglots(data: bytes) -> None:
    """Reject banned pickle, archive, executable magic prefixes and trailing ZIP EOCD polyglots."""
    reject_banned_magic_and_polyglots_head_tail(data[:65_537], data[max(0, len(data) - 65_557) :])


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


_FLOAT_ELEM_WIDTH: dict[str, int] = {"F32": 4, "F64": 8, "F16": 2, "BF16": 2, "F8_E5M2": 1, "F8_E4M3": 1}
_FLOAT_EXP_MASK: dict[str, tuple[str, int]] = {"F16": ("<u2", 0x7C00), "BF16": ("<u2", 0x7F80), "F8_E5M2": ("u1", 0x7C), "F8_E4M3": ("u1", 0x7F)}


def _check_finite_floats(dtype: str, raw: memoryview, *, _force_pure_python: bool = False) -> None:
    nbytes = len(raw)
    if nbytes == 0 or dtype not in _FLOAT_ELEM_WIDTH:
        return
    width = _FLOAT_ELEM_WIDTH[dtype]
    if nbytes % width != 0:
        raise ArtifactValidationError(f"{dtype} buffer length not divisible by {width}")
    np_mod = None if _force_pure_python else sys.modules.get("numpy")
    if np_mod is not None:
        if dtype in ("F32", "F64"):
            if not bool(np_mod.all(np_mod.isfinite(np_mod.frombuffer(raw, dtype="<f4" if dtype == "F32" else "<f8")))):
                raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")
        else:
            np_dt, mask = _FLOAT_EXP_MASK[dtype]
            m = np_mod.uint16(mask) if width == 2 else np_mod.uint8(mask)
            if bool(np_mod.any((np_mod.frombuffer(raw, dtype=np_dt) & m) == m)):
                raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")
        return
    if dtype in ("F32", "F64"):
        for (val,) in struct.iter_unpack("<f" if dtype == "F32" else "<d", raw):
            if not math.isfinite(val):
                raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")
    elif dtype in ("F16", "BF16"):
        mask = _FLOAT_EXP_MASK[dtype][1]
        for (bits,) in struct.iter_unpack("<H", raw):
            if (bits & mask) == mask:
                raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")
    else:
        mask = _FLOAT_EXP_MASK[dtype][1]
        if any((b & mask) == mask for b in raw):
            raise ArtifactValidationError(f"non-finite {dtype} value (NaN or Inf) detected")


_QUANT_FINITE_BLOCK_CHUNK = 65_536


def _check_quantized_finite_scales(tname: str, raw: memoryview, *, _force_pure_python: bool = False) -> None:
    spec = GGML_QUANTIZED_FLOAT_FIELDS.get(tname)
    if spec is None:
        raise ArtifactValidationError(f"unsupported quantized GGUF tensor type {tname!r} for finite-scale check")
    blk_bytes, fields = spec
    nbytes = len(raw)
    if nbytes % blk_bytes != 0:
        raise ArtifactValidationError(f"{tname} tensor length {nbytes} not divisible by block size {blk_bytes}")
    if nbytes == 0:
        return
    # Use NumPy only if already imported so ck_core never pre-imports NumPy before ck_runtime BLAS clamping.
    np_mod = None if _force_pure_python else sys.modules.get("numpy")
    if np_mod is not None:
        n_blocks = nbytes // blk_bytes
        arr_u8 = np_mod.frombuffer(raw, dtype=np_mod.uint8).reshape(n_blocks, blk_bytes)
        mask_f16 = np_mod.uint16(0x7C00)
        for start in range(0, n_blocks, _QUANT_FINITE_BLOCK_CHUNK):
            chunk = arr_u8[start : start + _QUANT_FINITE_BLOCK_CHUNK]
            for off, ftype in fields:
                if ftype == "F16":
                    u16 = np_mod.ascontiguousarray(chunk[:, off : off + 2]).view("<u2")
                    if bool(np_mod.any((u16 & mask_f16) == mask_f16)):
                        raise ArtifactValidationError(f"non-finite F16 scale/min (NaN or Inf) detected in {tname} block")
                elif ftype == "F32":
                    f32 = np_mod.ascontiguousarray(chunk[:, off : off + 4]).view("<f4")
                    if not bool(np_mod.all(np_mod.isfinite(f32))):
                        raise ArtifactValidationError(f"non-finite F32 scale (NaN or Inf) detected in {tname} block")
                else:
                    raise ArtifactValidationError(f"unsupported scale field dtype {ftype!r} for {tname}")
        return
    for blk_off in range(0, nbytes, blk_bytes):
        for off, ftype in fields:
            if ftype == "F16":
                bits = struct.unpack_from("<H", raw, blk_off + off)[0]
                if (bits & 0x7C00) == 0x7C00:
                    raise ArtifactValidationError(f"non-finite F16 scale/min (NaN or Inf) detected in {tname} block")
            elif ftype == "F32":
                val = struct.unpack_from("<f", raw, blk_off + off)[0]
                if not math.isfinite(val):
                    raise ArtifactValidationError(f"non-finite F32 scale (NaN or Inf) detected in {tname} block")
            else:
                raise ArtifactValidationError(f"unsupported scale field dtype {ftype!r} for {tname}")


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


_GGUF_STREAM_CHUNK = 1_048_576


class _GgufReaderBase:
    pos: int
    bound: int
    _kv_hasher: Any

    def take(self, n: int) -> bytes:
        raise NotImplementedError

    def begin_kv_hash(self) -> None:
        self._kv_hasher = hashlib.sha256()

    def end_kv_hash(self) -> bytes:
        h, self._kv_hasher = self._kv_hasher, None
        return h.digest()

    def u32(self) -> int:
        return int(struct.unpack("<I", self.take(4))[0])

    def u64(self) -> int:
        return int(struct.unpack("<Q", self.take(8))[0])

    def string(self) -> str:
        length = self.u64()
        if length > 1_048_576:
            raise ArtifactValidationError(f"GGUF string length {length} exceeds 1,048,576 B")
        try:
            return self.take(length).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ArtifactValidationError(f"invalid UTF-8 in GGUF string: {exc}") from exc

    def stream_skip(self, n: int, *, check_bool: bool = False, check_zero: bool = False, err_msg: str = "non-zero GGUF alignment padding") -> None:
        rem = n
        while rem > 0:
            tk = min(rem, _GGUF_STREAM_CHUNK)
            ch = self.take(tk)
            if check_bool and (ch.count(0) + ch.count(1) != tk):
                raise ArtifactValidationError("invalid GGUF bool byte in array")
            if check_zero and (ch.count(0) != tk):
                raise ArtifactValidationError(err_msg)
            rem -= tk


class _BinReader(_GgufReaderBase):
    def __init__(self, data: bytes) -> None:
        self.data, self.pos, self.bound, self._kv_hasher = data, 0, len(data), None

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.bound:
            raise ArtifactValidationError("unexpected EOF or metadata budget exceeded while parsing GGUF")
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        if self._kv_hasher is not None:
            self._kv_hasher.update(chunk)
        return chunk

    def stream_tensor(self, n_bytes: int, step: int, check_fn: Callable[[memoryview], None]) -> None:
        if n_bytes < 0 or self.pos + n_bytes > self.bound:
            raise ArtifactValidationError("unexpected EOF while validating GGUF tensor")
        mv = memoryview(self.data)[self.pos : self.pos + n_bytes]
        self.pos += n_bytes
        check_fn(mv)


class _StreamingFdReader(_GgufReaderBase):
    """Single-pass forward-only GGUF FD reader (<= 1 MiB chunks, zero backward seeks)."""

    def __init__(self, fd: int, total_size: int, *, hash_digests: bool = False) -> None:
        if total_size < 0:
            raise ArtifactValidationError(f"invalid GGUF total_size {total_size}")
        self.fd, self.total_size, self.pos, self.bound = fd, total_size, 0, total_size
        self._fd_pos, self._rbuf, self._rpos, self._kv_hasher = 0, b"", 0, None
        self.h256 = hashlib.sha256() if hash_digests else None
        self.hb3 = blake3.blake3() if hash_digests else None
        self._head, self._tail_dq, self._tail_len = bytearray(), deque(), 0
        os.lseek(fd, 0, os.SEEK_SET)

    def _feed(self, ch: bytes) -> None:
        if self.h256 is not None:
            self.h256.update(ch); self.hb3.update(ch)
        if self._kv_hasher is not None:
            self._kv_hasher.update(ch)
        if len(self._head) < 65_537:
            self._head.extend(ch[: 65_537 - len(self._head)])
        if len(ch) >= 65_557:
            self._tail_dq.clear(); self._tail_dq.append(ch[-65_557:]); self._tail_len = 65_557
        elif ch:
            self._tail_dq.append(ch); self._tail_len += len(ch)
            while self._tail_len - len(self._tail_dq[0]) >= 65_557:
                self._tail_len -= len(self._tail_dq.popleft())

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.bound:
            raise ArtifactValidationError("unexpected EOF or metadata budget exceeded while parsing GGUF")
        if n == 0:
            return b""
        avail = len(self._rbuf) - self._rpos
        if n <= avail:
            out = self._rbuf[self._rpos : self._rpos + n]
            self._rpos += n; self.pos += n; self._feed(out)
            return out
        parts, need = ([self._rbuf[self._rpos :]] if avail > 0 else []), n - avail
        self._rbuf, self._rpos = b"", 0
        if need < 65_536:
            buf = bytearray()
            while len(buf) < need:
                want = min(65_536, self.total_size - self._fd_pos)
                ch = os.read(self.fd, want) if want > 0 else b""
                if not ch:
                    raise ArtifactValidationError("unexpected EOF while streaming GGUF")
                self._fd_pos += len(ch); buf.extend(ch)
            parts.append(bytes(buf[:need]))
            if len(buf) > need:
                self._rbuf, self._rpos = bytes(buf[need:]), 0
        else:
            while need > 0:
                ch = os.read(self.fd, min(need, _GGUF_STREAM_CHUNK))
                if not ch:
                    raise ArtifactValidationError("unexpected EOF while streaming GGUF")
                self._fd_pos += len(ch); parts.append(ch); need -= len(ch)
        out = parts[0] if len(parts) == 1 else b"".join(parts)
        self.pos += n; self._feed(out)
        return out

    def stream_tensor(self, n_bytes: int, step: int, check_fn: Callable[[memoryview], None]) -> None:
        if n_bytes == 0:
            return
        if n_bytes % step != 0:
            raise ArtifactValidationError(f"GGUF tensor byte length {n_bytes} not divisible by {step}")
        block_chunk, rem = max(step, (_GGUF_STREAM_CHUNK // step) * step), n_bytes
        while rem > 0:
            tk = min(rem, block_chunk)
            check_fn(memoryview(self.take(tk)))
            rem -= tk

    def head_bytes(self) -> bytes:
        return bytes(self._head)

    def tail_bytes(self) -> bytes:
        return b"".join(self._tail_dq)[-65_557:]

    def assert_eof(self) -> None:
        if self.pos != self.total_size or self._rpos != len(self._rbuf) or self._fd_pos != self.total_size or os.read(self.fd, 1) != b"":
            raise ArtifactValidationError("GGUF file size changed or trailing bytes past expected EOF")


def _read_gguf_value(reader: _GgufReaderBase, vtype: int, depth: int = 0) -> Any:
    if depth > 4:
        raise ArtifactValidationError("GGUF nested array depth exceeded")
    if vtype == 8:
        return reader.string()
    if vtype == 9:
        elem_type, count = reader.u32(), reader.u64()
        if count > 1_048_576:
            raise ArtifactValidationError(f"GGUF array length {count} exceeds 1,048,576")
        if elem_type in GGUF_SCALAR_SIZES:
            reader.stream_skip(count * GGUF_SCALAR_SIZES[elem_type], check_bool=(elem_type == 7))
            return None
        if elem_type in {8, 9}:
            for _ in range(count):
                _read_gguf_value(reader, elem_type, depth + 1)
            return None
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


def _validate_gguf_core(
    reader: _BinReader | _StreamingFdReader,
    *,
    total_size: int,
    require_v3: bool = True,
    pure_training_only: bool = False,
    collect_header: bool = False,
    header_only: bool = False,
) -> dict[str, Any]:
    if total_size < 24:
        raise ArtifactValidationError("GGUF file shorter than 24-byte header")
    magic = reader.take(4)
    if magic != b"GGUF":
        for banned, label in BANNED_MAGIC_PREFIXES:
            if magic.startswith(banned[: len(magic)]) and len(banned) <= 4:
                raise ArtifactValidationError(f"rejected banned magic header ({label})")
        raise ArtifactValidationError("invalid GGUF magic bytes (expected b'GGUF')")
    version = reader.u32()
    if version != 3 and (require_v3 or version != 2):
        raise ArtifactValidationError(f"unsupported GGUF version {version}")

    tensor_count, kv_count = reader.u64(), reader.u64()
    if tensor_count > 65_536 or kv_count > 65_536:
        raise ArtifactValidationError("GGUF tensor_count or metadata_kv_count exceeds 65,536")

    kv_start = reader.pos
    reader.bound = min(total_size, kv_start + MAX_GGUF_METADATA_BYTES)
    kv: dict[str, Any] = {}
    kv_types: dict[str, int] = {}
    kv_sha256: dict[str, bytes] = {}
    for _ in range(kv_count):
        key = reader.string()
        if key in kv_types:
            raise ArtifactValidationError(f"duplicate GGUF metadata key: {key!r}")
        vtype = reader.u32()
        kv_types[key] = vtype
        if collect_header:
            reader.begin_kv_hash()
        kv[key] = _read_gguf_value(reader, vtype)
        if collect_header:
            kv_sha256[key] = reader.end_kv_hash()

    arch = kv.get("general.architecture")
    if kv_types.get("general.architecture") != 8 or not isinstance(arch, str) or not arch:
        raise ArtifactValidationError("GGUF missing required string key 'general.architecture'")

    file_type = kv.get("general.file_type")
    if (
        kv_types.get("general.file_type") not in (4, 10)
        or not isinstance(file_type, int)
        or isinstance(file_type, bool)
        or file_type not in GGUF_FILE_TYPE_ALLOWED_TENSORS
    ):
        raise ArtifactValidationError(f"GGUF missing or unsupported 'general.file_type': {file_type!r}")
    allowed_ggml = GGUF_FILE_TYPE_ALLOWED_TENSORS[file_type]

    if "general.license" in kv_types:
        lic = kv["general.license"]
        if kv_types["general.license"] != 8 or not isinstance(lic, str):
            raise ArtifactValidationError("GGUF general.license must be a string")
        try:
            evaluate_spdx_no_denied_leaves(lic, category="dataset_and_base_weights")
        except SpdxError as exc:
            raise ArtifactValidationError(f"GGUF general.license rejected under permissive license policy: {exc}") from exc

    alignment = kv.get("general.alignment", 32)
    if (
        ("general.alignment" in kv_types and kv_types["general.alignment"] not in (4, 10))
        or not isinstance(alignment, int)
        or isinstance(alignment, bool)
        or alignment < 32
        or alignment > 4096
        or (alignment & (alignment - 1)) != 0
    ):
        raise ArtifactValidationError(f"invalid GGUF general.alignment {alignment!r}")

    seen_tensors: set[str] = set()
    tensor_descs: list[tuple[int, int, str, str, int]] = []
    hdr_tensors: list[dict[str, Any]] = []
    primary_ggml = GGUF_FILE_TYPE_PRIMARY_GGML[file_type]
    is_mixed_k = file_type in _GGUF_MIXED_K_FILE_TYPES
    weight_2d_total = 0
    weight_2d_primary = 0
    total_tensor_bytes = 0
    for _ in range(tensor_count):
        name = reader.string()
        if not name:
            raise ArtifactValidationError("empty GGUF tensor name rejected")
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
        if pure_training_only and ggml_type not in PURE_TRAINING_GGML_TYPES:
            raise ArtifactValidationError(f"GGUF tensor {name!r} ggml_type={ggml_type} disallowed in pure-training profile")

        low_name = name.lower()
        segs = low_name.split(".")
        is_util = ggml_type in _GGUF_UNQUANT_TYPES and (
            n_dims == 1
            or any(low_name.endswith(s) if s[0] in "._" else (low_name == s or low_name.endswith("." + s)) for s in _GGUF_UTILITY_SUFFIXES)
        )
        if not is_util:
            weight_2d_total += 1
            if ggml_type == primary_ggml:
                weight_2d_primary += 1
            elif is_mixed_k:
                if not any(s in _GGUF_FALLBACK_ROLES for s in segs):
                    raise ArtifactValidationError(f"GGUF fallback ggml_type={ggml_type} disallowed on core weight {name!r} under file_type={file_type}")
            elif not (not pure_training_only and ggml_type in _GGUF_UNQUANT_TYPES and any(s in {"token_embd", "output"} for s in segs)):
                raise ArtifactValidationError(f"GGUF pure profile file_type={file_type} requires primary ggml_type={primary_ggml} on weight {name!r}")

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
        total_tensor_bytes += n_bytes
        tensor_descs.append((offset, offset + n_bytes, tname, name, blk_bytes))
        if collect_header:
            hdr_tensors.append({"name": name, "dims": dims, "ggml_type": ggml_type, "ggml_type_name": tname, "offset": offset, "n_bytes": n_bytes})

    if is_mixed_k and weight_2d_total > 0 and weight_2d_primary * 2 < weight_2d_total:
        raise ArtifactValidationError(f"GGUF file_type={file_type} requires >=50% primary ggml_type={primary_ggml} ({weight_2d_primary}/{weight_2d_total})")
    if (weight_2d_total > 0 or (tensor_count > 0 and primary_ggml not in _GGUF_UNQUANT_TYPES)) and weight_2d_primary == 0:
        raise ArtifactValidationError(f"GGUF file_type={file_type} requires at least one primary ggml_type={primary_ggml} core weight tensor")

    reader.bound = total_size
    header_end = reader.pos
    data_start = ((header_end + alignment - 1) // alignment) * alignment
    if data_start > total_size:
        raise ArtifactValidationError("GGUF header alignment padding past EOF or non-zero")
    reader.stream_skip(data_start - header_end, check_zero=True, err_msg="GGUF header alignment padding past EOF or non-zero")

    data_len = total_size - data_start
    tensor_descs.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, tname, name, blk_bytes in tensor_descs:
        if start < cursor or end > data_len:
            raise ArtifactValidationError(f"GGUF tensor {name!r} overlaps or exceeds EOF")
        if not header_only:
            if start > cursor:
                reader.stream_skip(start - cursor, check_zero=True, err_msg=f"non-zero GGUF alignment padding before tensor {name!r}")
            if tname in {"F16", "BF16", "F32", "F64"}:
                reader.stream_tensor(end - start, blk_bytes, lambda mv, _t=tname: _check_finite_floats(_t, mv))
            elif tname in GGML_QUANTIZED_FLOAT_FIELDS:
                reader.stream_tensor(end - start, blk_bytes, lambda mv, _t=tname: _check_quantized_finite_scales(_t, mv))
            elif tname in _GGML_PURE_INT_TYPES:
                reader.stream_skip(end - start)
            else:
                raise ArtifactValidationError(f"unsupported GGUF tensor type {tname!r} for finite-value validation")
        cursor = end

    # Allow only exact unpadded tensor end OR exact next alignment boundary filled with 0x00.
    aligned_end = ((cursor + alignment - 1) // alignment) * alignment
    if data_len not in (cursor, aligned_end):
        raise ArtifactValidationError("GGUF trailing bytes violate exact zero-padded alignment")
    if not header_only and data_len > cursor:
        reader.stream_skip(data_len - cursor, check_zero=True, err_msg="GGUF trailing bytes violate exact zero-padded alignment")

    out: dict[str, Any] = {"version": version, "architecture": arch, "file_type": file_type, "alignment": alignment, "kv_count": kv_count, "tensor_count": tensor_count}
    if collect_header:
        out["header"] = {"version": version, "kv_count": kv_count, "tensor_count": tensor_count, "alignment": alignment, "metadata": kv, "kv_types": kv_types, "kv_sha256": kv_sha256, "tensors": hdr_tensors, "header_end_offset": header_end, "data_start_offset": data_start, "total_tensor_bytes": total_tensor_bytes}
    return out


def validate_gguf_bytes(data: bytes, require_v3: bool = True, pure_training_profile: bool = False) -> dict[str, Any]:
    """Validate GGUF binary structure, general.file_type compatibility, incremental metadata cap, and alignment."""
    reject_banned_magic_and_polyglots(data)
    return _validate_gguf_core(_BinReader(data), total_size=len(data), require_v3=require_v3, pure_training_only=pure_training_profile)


def _read_fd_window(fd: int, offset: int, length: int) -> bytes:
    if length <= 0:
        return b""
    os.lseek(fd, offset, os.SEEK_SET)
    parts, rem = [], length
    while rem > 0:
        ch = os.read(fd, min(rem, 65_536))
        if not ch:
            raise ArtifactValidationError("unexpected EOF reading GGUF preflight window")
        parts.append(ch); rem -= len(ch)
    return parts[0] if len(parts) == 1 else b"".join(parts)


def parse_gguf_header_fd(fd: int, *, total_size: int, require_v3: bool = True, pure_training_only: bool = False) -> dict[str, Any]:
    """Zero-copy GGUF header + head/tail polyglot + exact size preflight over an open FD."""
    if total_size < 24:
        raise ArtifactValidationError("GGUF file shorter than 24-byte header")
    head = _read_fd_window(fd, 0, min(total_size, 65_537))
    tail = head if total_size <= 65_537 else _read_fd_window(fd, max(0, total_size - 65_557), min(total_size, 65_557))
    reject_banned_magic_and_polyglots_head_tail(head, tail)
    return _validate_gguf_core(_StreamingFdReader(fd, total_size), total_size=total_size, require_v3=require_v3, pure_training_only=pure_training_only, collect_header=True, header_only=True)


def validate_gguf_fd(fd: int, *, total_size: int, require_v3: bool = True, pure_training_only: bool = False, hash_digests: bool = False, collect_header: bool = False) -> dict[str, Any]:
    """Single-pass forward-only streaming GGUF validator over an open FD (O(1 MiB) RAM)."""
    reader = _StreamingFdReader(fd, total_size, hash_digests=hash_digests)
    out = _validate_gguf_core(reader, total_size=total_size, require_v3=require_v3, pure_training_only=pure_training_only, collect_header=collect_header)
    reader.assert_eof()
    reject_banned_magic_and_polyglots_head_tail(reader.head_bytes(), reader.tail_bytes())
    if hash_digests:
        assert reader.h256 is not None and reader.hb3 is not None
        out.update({"byte_length": total_size, "sha256": reader.h256.hexdigest(), "blake3": reader.hb3.hexdigest()})
    return out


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


def validate_jinja_template_bytes(data: bytes, max_bytes: int = MAX_SOURCE_FILE_BYTES) -> dict[str, int]:
    """Validate bounded UTF-8 .jinja template bytes (no banned magic, polyglots, or NUL)."""
    raw = bytes(data)
    if len(raw) > min(max_bytes, MAX_SOURCE_FILE_BYTES):
        raise ArtifactValidationError("jinja template exceeds 1 MiB cap")
    reject_banned_magic_and_polyglots(raw)
    if b"\x00" in raw:
        raise ArtifactValidationError("NUL byte rejected in .jinja template")
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ArtifactValidationError(f"invalid UTF-8 in .jinja template: {exc}") from exc
    return {"byte_length": len(raw)}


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


def _read_regular_nofollow_fd(
    name: str,
    dir_fd: int,
    expected_id: tuple[int, int],
    label: str,
    allow_executables: bool,
    max_bytes: int,
) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise ArtifactValidationError(f"refused to open {label}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ArtifactValidationError(f"non-regular file (FIFO/device/socket/dir) rejected: {label}")
        if (fst.st_dev, fst.st_ino) != expected_id:
            raise ArtifactValidationError(f"TOCTOU inode mismatch opening {label}")
        if fst.st_nlink > 1:
            raise ArtifactValidationError(f"hardlinked file (st_nlink={fst.st_nlink}) rejected: {label}")
        if not allow_executables and (fst.st_mode & 0o111) != 0:
            raise ArtifactValidationError(f"executable file disallowed: {label}")
        if fst.st_size > max_bytes:
            raise ArtifactValidationError(f"file exceeds {max_bytes}-byte per-file cap: {label}")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65_536, max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ArtifactValidationError(f"file exceeded {max_bytes}-byte cap during read: {label}")
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise ArtifactValidationError(f"I/O failure reading {label}: {exc}") from exc
    finally:
        os.close(fd)


def validate_unpacked_source_tree(
    root_dir: Path,
    allow_executables: bool = False,
    max_file_bytes: int = MAX_SOURCE_FILE_BYTES,
    max_total_bytes: int = MAX_SOURCE_TREE_BYTES,
    max_files: int = MAX_SOURCE_TREE_FILES,
) -> list[str]:
    """dir_fd-anchored TOCTOU-free, symlink/hardlink-rejecting, byte-capped UTF-8 source-tree validator."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        root_st = os.lstat(root_dir)
    except OSError as exc:
        raise ArtifactValidationError(f"unpacked source root inaccessible: {exc}") from exc
    if stat.S_ISLNK(root_st.st_mode):
        raise ArtifactValidationError(f"symlinked root directory rejected: {root_dir}")
    if not stat.S_ISDIR(root_st.st_mode):
        raise ArtifactValidationError(f"unpacked source root is not a directory: {root_dir}")
    try:
        root_fd = os.open(root_dir, dir_flags)
    except OSError as exc:
        raise ArtifactValidationError(f"failed to open source root {root_dir}: {exc}") from exc

    stack: list[tuple[int, str]] = [(root_fd, "")]
    collected: list[str] = []
    total_bytes = 0
    try:
        rfst = os.fstat(root_fd)
        if not stat.S_ISDIR(rfst.st_mode) or (rfst.st_dev, rfst.st_ino) != (root_st.st_dev, root_st.st_ino):
            raise ArtifactValidationError(f"TOCTOU root directory mismatch: {root_dir}")
        while stack:
            cur_fd, rel_prefix = stack.pop()
            subdirs: list[tuple[int, str]] = []
            try:
                names = sorted(os.listdir(cur_fd))
                for name in names:
                    rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    st = os.lstat(name, dir_fd=cur_fd)
                    if stat.S_ISLNK(st.st_mode):
                        raise ArtifactValidationError(f"symlink rejected: {rel}")
                    if stat.S_ISDIR(st.st_mode):
                        sub_fd = os.open(name, dir_flags, dir_fd=cur_fd)
                        try:
                            sub_st = os.fstat(sub_fd)
                            if not stat.S_ISDIR(sub_st.st_mode) or (sub_st.st_dev, sub_st.st_ino) != (st.st_dev, st.st_ino):
                                raise ArtifactValidationError(f"TOCTOU directory swap rejected: {rel}")
                        except Exception:
                            os.close(sub_fd)
                            raise
                        subdirs.append((sub_fd, rel))
                        continue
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
                    if Path(name).suffix.lower() in BANNED_ARTIFACT_EXTENSIONS:
                        raise ArtifactValidationError(f"banned extension in unpacked source tree: {rel}")
                    if len(collected) >= max_files:
                        raise ArtifactValidationError(f"unpacked source tree exceeds {max_files}-file cap")
                    raw = _read_regular_nofollow_fd(
                        name, cur_fd, (st.st_dev, st.st_ino), rel,
                        allow_executables=allow_executables, max_bytes=max_file_bytes,
                    )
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
                stack.extend(reversed(subdirs))
            except OSError as exc:
                for sfd, _ in subdirs:
                    os.close(sfd)
                raise ArtifactValidationError(f"filesystem error traversing source tree: {exc}") from exc
            except Exception:
                for sfd, _ in subdirs:
                    os.close(sfd)
                raise
            finally:
                os.close(cur_fd)
    except OSError as exc:
        raise ArtifactValidationError(f"filesystem error validating source tree: {exc}") from exc
    finally:
        for fd, _ in stack:
            os.close(fd)

    try:
        check_bundle_path_collisions(collected, safe_only=True)
    except PathContractError as exc:
        raise ArtifactValidationError(str(exc)) from exc
    return sorted(collected)
