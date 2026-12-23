# SPDX-License-Identifier: Apache-2.0
"""Canonical 149,059,584-param 200-tensor table, OuterEF state, and 24,576 B SparseLoCo safetensors codec."""

from __future__ import annotations

import array, heapq, json, math, struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ck_core.constants import SAFETENSORS_HEADER_HARD_CAP
from ck_core.jcs import loads_strict_ijson
from ck_core.validators import ArtifactValidationError, MAX_TENSOR_NUMEL, _max_json_depth, reject_banned_magic_and_polyglots, validate_safetensors_bytes
from ck_diloco.records import read_file_bounded_nofollow, write_file_nofollow

BLOCK_SIDE = 64
BLOCK_SIZE = BLOCK_SIDE * BLOCK_SIDE  # 4,096
CANONICAL_HEADER_JSON_BYTES = 24_568
CANONICAL_HEADER_BYTES = 8 + CANONICAL_HEADER_JSON_BYTES  # 24,576 B = 24 KiB

CANONICAL_PARAM_COUNT = 149_059_584
CANONICAL_EMBED_PARAM_COUNT = 25_165_824
CANONICAL_NON_EMBED_PARAM_COUNT = 123_893_760
CANONICAL_TENSOR_COUNT = 200
CANONICAL_2D_TENSOR_COUNT = 127
CANONICAL_1D_TENSOR_COUNT = 73
CANONICAL_2D_BLOCK_COUNT = 36_384
CANONICAL_1D_PARAM_COUNT = 30_720
CANONICAL_1D_BF16_BYTES = 61_440

VALID_SPARSELOCO_KS: frozenset[int] = frozenset({128, 82, 41})
SPARSELOCO_WIRE_BYTES: dict[int, int] = {128: 10_855_680, 82: 7_089_936, 41: 3_734_016}
SPARSELOCO_UNPADDED_HEADER_BYTES: dict[int, int] = {128: 23_195, 82: 23_063, 41: 23_014}
DENSE_BF16_PAYLOAD_BYTES = CANONICAL_PARAM_COUNT * 2  # 298,119,168 B
DENSE_BF16_WIRE_BYTES = CANONICAL_HEADER_BYTES + DENSE_BF16_PAYLOAD_BYTES  # 298,143,744 B
FP32_MASTER_BYTES = CANONICAL_PARAM_COUNT * 4  # 596,238,336 B
DEFAULT_MAX_MATERIALIZE_PARAMS = 4_194_304


class CodecValidationError(ValueError):
    """Raised when a SparseLoCo, dense BF16, OuterEF, or safetensors wire artifact fails invariants."""


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def num_blocks_64x64(self) -> int:
        if self.ndim != 2:
            return 0
        if self.shape[0] % BLOCK_SIDE != 0 or self.shape[1] % BLOCK_SIDE != 0:
            raise CodecValidationError(f"2D tensor {self.name!r} shape {self.shape} not divisible by 64x64")
        return self.numel // BLOCK_SIZE


@dataclass(frozen=True)
class ModelArchSpec:
    name: str; vocab_size: int; d_model: int; n_layers: int; n_q_heads: int; n_kv_heads: int; head_dim: int; ffn_dim: int
    rope_base: float = 500_000.0; rms_norm_eps: float = 1e-6; seq_len: int = 2_048; tied_embeddings: bool = True

    def tensor_specs(self) -> tuple[TensorSpec, ...]:
        kv_dim = self.n_kv_heads * self.head_dim
        specs: list[TensorSpec] = [TensorSpec("model.embed_tokens.weight", (self.vocab_size, self.d_model))]
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            specs.extend([
                TensorSpec(f"{p}.self_attn.q_proj.weight", (self.d_model, self.d_model)),
                TensorSpec(f"{p}.self_attn.k_proj.weight", (kv_dim, self.d_model)),
                TensorSpec(f"{p}.self_attn.v_proj.weight", (kv_dim, self.d_model)),
                TensorSpec(f"{p}.self_attn.o_proj.weight", (self.d_model, self.d_model)),
                TensorSpec(f"{p}.mlp.gate_proj.weight", (self.ffn_dim, self.d_model)),
                TensorSpec(f"{p}.mlp.up_proj.weight", (self.ffn_dim, self.d_model)),
                TensorSpec(f"{p}.mlp.down_proj.weight", (self.d_model, self.ffn_dim)),
                TensorSpec(f"{p}.input_layernorm.weight", (self.d_model,)),
                TensorSpec(f"{p}.post_attention_layernorm.weight", (self.d_model,)),
                TensorSpec(f"{p}.self_attn.q_norm.weight", (self.head_dim,)),
                TensorSpec(f"{p}.self_attn.k_norm.weight", (self.head_dim,)),
            ])
        specs.append(TensorSpec("model.norm.weight", (self.d_model,)))
        if not self.tied_embeddings:
            specs.append(TensorSpec("lm_head.weight", (self.vocab_size, self.d_model)))
        return tuple(specs)

    def summary(self) -> dict[str, int]:
        specs = self.tensor_specs()
        t2, t1 = [s for s in specs if s.ndim == 2], [s for s in specs if s.ndim == 1]
        return {
            "total_tensors": len(specs), "tensors_2d": len(t2), "tensors_1d": len(t1),
            "total_params": sum(s.numel for s in specs), "params_2d": sum(s.numel for s in t2),
            "params_1d": sum(s.numel for s in t1), "blocks_64x64": sum(s.num_blocks_64x64 for s in t2),
            "bf16_1d_bytes": sum(s.numel * 2 for s in t1),
        }


CANONICAL_150M_ARCH = ModelArchSpec("CKLlamaQKNormForCausalLM-150M", 32_768, 768, 18, 12, 4, 64, 2_304)


def _check_bf16_bytes_finite(raw: bytes | bytearray) -> None:
    """C-speed BF16 NaN/Inf scan via bytes.find (high byte 0x7F/0xFF at odd offset with low byte >= 0x80)."""
    if len(raw) % 2 != 0:
        raise CodecValidationError("BF16 byte buffer must have even length")
    for hi in (0x7F, 0xFF):
        pos = raw.find(hi, 1)
        while pos != -1:
            if (pos & 1) == 1 and raw[pos - 1] >= 0x80:
                raise CodecValidationError(f"non-finite BF16 value (NaN/Inf) at element {pos >> 1}")
            pos = raw.find(hi, pos + 1)


def f32_to_bf16_u16(val: float) -> int:
    if not math.isfinite(val):
        raise CodecValidationError(f"non-finite float cannot encode as BF16: {val!r}")
    try:
        u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    except OverflowError as exc:
        raise CodecValidationError(f"float32 overflow cannot encode as BF16: {val!r}") from exc
    bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16) & 0xFFFF
    if (bf16 & 0x7F80) == 0x7F80:
        raise CodecValidationError(f"BF16 overflow for value {val!r}")
    return bf16


def bf16_u16_to_f32(bits: int) -> float:
    if (bits & 0x7F80) == 0x7F80:
        raise CodecValidationError(f"non-finite BF16 bits: 0x{bits:04x}")
    return float(struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0])


def pack_bf16_bytes(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}H", *(f32_to_bf16_u16(float(v)) for v in values))


def unpack_bf16_bytes(raw: bytes | memoryview) -> list[float]:
    if len(raw) % 2 != 0:
        raise CodecValidationError("BF16 byte buffer must have even length")
    return [bf16_u16_to_f32(bits) for (bits,) in struct.iter_unpack("<H", raw)]


def pack_f32_bytes(values: Sequence[float]) -> bytes:
    for v in values:
        if not math.isfinite(v):
            raise CodecValidationError(f"non-finite F32 value: {v!r}")
    return struct.pack(f"<{len(values)}f", *(float(v) for v in values))


def unpack_f32_bytes(raw: bytes | memoryview) -> list[float]:
    if len(raw) % 4 != 0:
        raise CodecValidationError("F32 byte buffer must be multiple of 4 bytes")
    out = [float(v) for (v,) in struct.iter_unpack("<f", raw)]
    for v in out:
        if not math.isfinite(v):
            raise CodecValidationError("non-finite F32 value encountered")
    return out


def blob_byte_length(num_blocks: int, k: int) -> tuple[int, int]:
    raw = num_blocks * k * 2 + (num_blocks * k * 2 + 7) // 8 + num_blocks * 8
    pad = (-raw) % 8
    return raw + pad, pad


def encode_safetensors_dict(
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]], metadata: Mapping[str, str] | None = None,
    *, fixed_header_json_bytes: int | None = None, skip_large_bf16_rescan: bool = False,
) -> bytes:
    hdr: dict[str, Any] = {}
    meta_out: dict[str, str] | None = None
    if metadata is not None or fixed_header_json_bytes is not None:
        meta_out = {str(k): str(v) for k, v in sorted((metadata or {}).items())}
        if fixed_header_json_bytes is not None:
            meta_out = {"_pad": "", **{k: v for k, v in meta_out.items() if k != "_pad"}}
        hdr["__metadata__"] = meta_out

    chunks, offset = [], 0
    for name in sorted(tensors.keys(), key=lambda s: s.encode("utf-8")):
        dtype, shape, raw = tensors[name]
        hdr[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)

    hdr_raw = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if fixed_header_json_bytes is not None:
        if len(hdr_raw) > fixed_header_json_bytes:
            raise CodecValidationError(f"unpadded header ({len(hdr_raw)} B) exceeds fixed target ({fixed_header_json_bytes} B)")
        assert meta_out is not None
        meta_out["_pad"] = " " * (fixed_header_json_bytes - len(hdr_raw))
        hdr["__metadata__"] = {k: meta_out[k] for k in sorted(meta_out.keys())}
        hdr_raw = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        if len(hdr_raw) != fixed_header_json_bytes:
            raise CodecValidationError(f"padded header length {len(hdr_raw)} != {fixed_header_json_bytes}")

    out = struct.pack("<Q", len(hdr_raw)) + hdr_raw + b"".join(chunks)
    if skip_large_bf16_rescan and offset > 32_000_000:
        try:
            reject_banned_magic_and_polyglots(out)
        except ArtifactValidationError as exc:
            raise CodecValidationError(f"encoded safetensors failed magic check: {exc}") from exc
        _check_bf16_bytes_finite(out[8 + len(hdr_raw) :])
    else:
        try:
            validate_safetensors_bytes(out)
        except ArtifactValidationError as exc:
            raise CodecValidationError(f"encoded safetensors failed structural validator: {exc}") from exc
    return out


def decode_safetensors_dict(raw: bytes, *, fast_bf16_large: bool = False) -> tuple[dict[str, str], dict[str, tuple[str, list[int], bytes]], int]:
    if fast_bf16_large and len(raw) > 32_000_000:
        try:
            reject_banned_magic_and_polyglots(raw)
        except ArtifactValidationError as exc:
            raise CodecValidationError(f"safetensors validation failed: {exc}") from exc
        if len(raw) < 10:
            raise CodecValidationError("safetensors file too short")
        hdr_len = int(struct.unpack_from("<Q", raw, 0)[0])
        if hdr_len < 2 or hdr_len > SAFETENSORS_HEADER_HARD_CAP or 8 + hdr_len > len(raw):
            raise CodecValidationError("safetensors header length out of bounds")
        try:
            hdr = loads_strict_ijson(raw[8 : 8 + hdr_len])
        except Exception as exc:
            raise CodecValidationError(f"invalid safetensors JSON header: {exc}") from exc
        if not isinstance(hdr, dict) or _max_json_depth(hdr, limit=4) > 4:
            raise CodecValidationError("safetensors header must be JSON object with depth <= 4")
        meta_raw = hdr.get("__metadata__")
        if meta_raw is not None:
            if not isinstance(meta_raw, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta_raw.items()):
                raise CodecValidationError("safetensors __metadata__ must be flat string-to-string dict")
            if len(json.dumps(meta_raw, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65_536:
                raise CodecValidationError("safetensors __metadata__ exceeds 65,536 bytes")
            meta = dict(meta_raw)
        else:
            meta = {}
        data_base, data_len = 8 + hdr_len, len(raw) - (8 + hdr_len)
        intervals, out, tensor_count = [], {}, 0
        for name, desc in hdr.items():
            if name == "__metadata__":
                continue
            tensor_count += 1
            if tensor_count > 65_536 or not isinstance(desc, dict) or set(desc.keys()) != {"dtype", "shape", "data_offsets"} or desc["dtype"] != "BF16":
                raise CodecValidationError(f"invalid BF16 tensor descriptor for {name!r}")
            shape_raw, offs_raw = desc["shape"], desc["data_offsets"]
            if not isinstance(shape_raw, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shape_raw):
                raise CodecValidationError(f"invalid tensor shape for {name!r}")
            if not isinstance(offs_raw, list) or len(offs_raw) != 2 or any(not isinstance(o, int) or isinstance(o, bool) or o < 0 for o in offs_raw):
                raise CodecValidationError(f"invalid data_offsets for {name!r}")
            numel = 1
            for d in shape_raw:
                numel *= d
                if numel > MAX_TENSOR_NUMEL:
                    raise CodecValidationError(f"tensor element count exceeds 2^62 ceiling for {name!r}")
            s0, s1 = offs_raw
            if s0 > s1 or s1 > data_len or (s1 - s0) != numel * 2:
                raise CodecValidationError(f"invalid data_offsets for {name!r}")
            intervals.append((s0, s1))
            out[name] = ("BF16", list(shape_raw), raw[data_base + s0 : data_base + s1])
        intervals.sort()
        cur = 0
        for s0, s1 in intervals:
            if s0 != cur:
                raise CodecValidationError("gap or overlap in safetensors offsets")
            cur = s1
        if cur != data_len:
            raise CodecValidationError("trailing unreferenced bytes in safetensors")
        _check_bf16_bytes_finite(raw[data_base:])
        return meta, out, hdr_len
    try:
        validate_safetensors_bytes(raw)
    except ArtifactValidationError as exc:
        raise CodecValidationError(f"safetensors validation failed: {exc}") from exc
    hdr_len = int(struct.unpack_from("<Q", raw, 0)[0])
    hdr = loads_strict_ijson(raw[8 : 8 + hdr_len])
    meta, data_base = dict(hdr.get("__metadata__", {})), 8 + hdr_len
    out = {n: (str(d["dtype"]), [int(x) for x in d["shape"]], raw[data_base + d["data_offsets"][0] : data_base + d["data_offsets"][1]]) for n, d in hdr.items() if n != "__metadata__"}
    return meta, out, hdr_len


def _clamp_f16(v: float) -> float:
    return max(-65504.0, min(65504.0, float(v)))


def quantize_selected_topk_f64(vals_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Single canonical float64 statistical 2-bit quantizer shared by codec.py and sparseloco.py.

    Canonicalizes -0.0 -> +0.0 before reductions and F16 casts so pure-Python, NumPy, and Torch
    paths produce 100% bit-exact codes and F16 LUT centroids on all inputs.
    """
    vals = np.ascontiguousarray(vals_2d, dtype=np.float64) + 0.0
    num_blocks = int(vals.shape[0])
    if num_blocks == 0:
        return np.empty((0, vals.shape[1]), dtype=np.uint8), np.empty((0, 4), dtype="<f2")
    k = int(vals.shape[1])
    mu = (vals.sum(axis=1, keepdims=True) / float(k)) + 0.0
    diff = vals - mu
    sigma = np.sqrt(((diff * diff).sum(axis=1, keepdims=True) / float(k)) + 0.0)
    is_const = sigma[:, 0] < 1e-12

    lo = mu - 6.0 * sigma
    hi = mu + 6.0 * sigma
    width = (hi - lo) / 4.0
    safe_width = np.where(is_const[:, None], 1.0, width)
    clamped = np.clip(vals, lo, hi) + 0.0
    codes = np.floor((clamped - lo) / safe_width).astype(np.int64)
    codes = np.clip(codes, 0, 3)
    codes[is_const] = 0

    lut_f64 = np.empty((num_blocks, 4), dtype=np.float64)
    mu_1d = mu[:, 0]
    lo_1d = lo[:, 0]
    w_1d = safe_width[:, 0]
    for c in range(4):
        mask = codes == c
        cnt = mask.sum(axis=1)
        sums = np.where(mask, clamped, 0.0).sum(axis=1)
        emp = np.where(cnt > 0, (sums / np.maximum(cnt, 1)) + 0.0, (lo_1d + (c + 0.5) * w_1d) + 0.0)
        lut_f64[:, c] = np.where(is_const, mu_1d, emp) + 0.0
    lut_f16 = (np.clip(lut_f64, -65504.0, 65504.0) + 0.0).astype("<f2")
    return codes.astype(np.uint8), lut_f16


def encode_block_topk_q2(block_4096: Sequence[float], k: int) -> tuple[list[int], list[int], tuple[float, float, float, float]]:
    if len(block_4096) != BLOCK_SIZE or k < 1 or k > BLOCK_SIZE:
        raise CodecValidationError(f"invalid SparseLoCo block len={len(block_4096)} or k={k}")
    clean = []
    for v in block_4096:
        fv = float(v)
        if not math.isfinite(fv):
            raise CodecValidationError(f"non-finite value {fv!r} in SparseLoCo 2D block")
        clean.append(fv)
    top = heapq.nsmallest(k, ((-abs(v), idx, v) for idx, v in enumerate(clean)))
    top.sort(key=lambda item: item[1])
    indices, vals = [item[1] for item in top], [item[2] for item in top]
    codes_arr, lut_f16 = quantize_selected_topk_f64(np.asarray(vals, dtype=np.float64).reshape(1, k))
    lut = struct.unpack("<4e", lut_f16[0].tobytes())
    return indices, [int(c) for c in codes_arr[0].tolist()], (float(lut[0]), float(lut[1]), float(lut[2]), float(lut[3]))


def decode_block_topk_q2(indices: Sequence[int], codes: Sequence[int], lut: Sequence[float]) -> list[float]:
    if len(indices) != len(codes) or len(lut) != 4 or any(not math.isfinite(c) for c in lut):
        raise CodecValidationError("invalid SparseLoCo block components or non-finite F16 LUT")
    out, prev = [0.0] * BLOCK_SIZE, -1
    for idx, code in zip(indices, codes):
        if idx < 0 or idx >= BLOCK_SIZE or idx <= prev or code < 0 or code > 3:
            raise CodecValidationError(f"invalid index {idx} or 2-bit code {code}")
        out[idx] = float(lut[code])
        prev = idx
    return out


def pack_blocks_blob(encoded_blocks: Sequence[tuple[Sequence[int], Sequence[int], Sequence[float]]], k: int) -> bytes:
    num_blocks = len(encoded_blocks)
    idx_arr, code_bytes, lut_buf, code_pos = array.array("H"), bytearray((num_blocks * k * 2 + 7) // 8), bytearray(num_blocks * 8), 0
    for b_idx, (indices, codes, lut) in enumerate(encoded_blocks):
        if len(indices) != k or len(codes) != k or len(lut) != 4:
            raise CodecValidationError("encoded block arity mismatch")
        idx_arr.extend(indices)
        for c in codes:
            code_bytes[code_pos >> 2] |= (c & 0x3) << ((code_pos & 3) * 2)
            code_pos += 1
        struct.pack_into("<4e", lut_buf, b_idx * 8, float(lut[0]), float(lut[1]), float(lut[2]), float(lut[3]))
    if struct.pack("<H", 1) != array.array("H", [1]).tobytes():
        idx_arr.byteswap()
    expected, pad = blob_byte_length(num_blocks, k)
    out = idx_arr.tobytes() + bytes(code_bytes) + bytes(lut_buf) + (b"\x00" * pad)
    if len(out) != expected:
        raise CodecValidationError(f"packed blob length {len(out)} != expected {expected}")
    return out


def _validate_blocks_blob_fast(blob: bytes | memoryview, num_blocks: int, k: int) -> None:
    expected, pad = blob_byte_length(num_blocks, k)
    if len(blob) != expected:
        raise CodecValidationError(f"blob byte length {len(blob)} != expected {expected}")
    idx_len, code_len, raw_end = num_blocks * k * 2, (num_blocks * k * 2 + 7) // 8, num_blocks * k * 2 + (num_blocks * k * 2 + 7) // 8 + num_blocks * 8
    mv = memoryview(blob)
    if pad and any(b != 0 for b in mv[raw_end:]):
        raise CodecValidationError("non-zero 8-byte alignment padding detected in SparseLoCo blob")
    rem_codes = (num_blocks * k) % 4
    if rem_codes and (mv[idx_len + code_len - 1] >> (rem_codes * 2)) != 0:
        raise CodecValidationError("non-zero unused high bits in packed 2-bit quant codes")
    in_blk, prev = 0, -1
    for (x,) in struct.iter_unpack("<H", mv[:idx_len]):
        if x >= BLOCK_SIZE or x <= prev:
            raise CodecValidationError(f"invalid or unsorted uint16 index {x} in SparseLoCo blob")
        prev, in_blk = x, in_blk + 1
        if in_blk == k:
            in_blk, prev = 0, -1
    for (bits,) in struct.iter_unpack("<H", mv[idx_len + code_len : raw_end]):
        if (bits & 0x7C00) == 0x7C00:
            raise CodecValidationError("non-finite F16 LUT centroid in SparseLoCo blob")


def unpack_blocks_blob(blob: bytes | memoryview, num_blocks: int, k: int) -> list[tuple[list[int], list[int], tuple[float, float, float, float]]]:
    _validate_blocks_blob_fast(blob, num_blocks, k)
    idx_len, code_len = num_blocks * k * 2, (num_blocks * k * 2 + 7) // 8
    mv = memoryview(blob)
    all_idx = [x for (x,) in struct.iter_unpack("<H", mv[:idx_len])]
    code_mv, lut_mv = mv[idx_len : idx_len + code_len], mv[idx_len + code_len : idx_len + code_len + num_blocks * 8]
    blocks, code_pos = [], 0
    for b_idx in range(num_blocks):
        b_codes = [(code_mv[(code_pos + j) >> 2] >> (((code_pos + j) & 3) * 2)) & 0x3 for j in range(k)]
        code_pos += k
        l0, l1, l2, l3 = struct.unpack_from("<4e", lut_mv, b_idx * 8)
        blocks.append((all_idx[b_idx * k : (b_idx + 1) * k], b_codes, (float(l0), float(l1), float(l2), float(l3))))
    return blocks


def encode_tensor_2d_blob(values: Sequence[float], shape: tuple[int, int], k: int) -> bytes:
    rows, cols = shape
    if rows % BLOCK_SIDE != 0 or cols % BLOCK_SIDE != 0 or len(values) != rows * cols:
        raise CodecValidationError(f"invalid 2D tensor shape/length for {shape}: len={len(values)}")
    encoded = []
    for br in range(rows // BLOCK_SIDE):
        for bc in range(cols // BLOCK_SIDE):
            blk = [values[(br * BLOCK_SIDE + dr) * cols + bc * BLOCK_SIDE + dc] for dr in range(BLOCK_SIDE) for dc in range(BLOCK_SIDE)]
            encoded.append(encode_block_topk_q2(blk, k))
    return pack_blocks_blob(encoded, k)


def decode_tensor_2d_blob(blob: bytes | memoryview, shape: tuple[int, int], k: int) -> list[float]:
    rows, cols = shape
    if rows % BLOCK_SIDE != 0 or cols % BLOCK_SIDE != 0:
        raise CodecValidationError(f"invalid 2D shape {shape}")
    blocks, out, b_idx = unpack_blocks_blob(blob, (rows // BLOCK_SIDE) * (cols // BLOCK_SIDE), k), [0.0] * (rows * cols), 0
    for br in range(rows // BLOCK_SIDE):
        for bc in range(cols // BLOCK_SIDE):
            dense_blk = decode_block_topk_q2(*blocks[b_idx])
            for dr in range(BLOCK_SIDE):
                off = (br * BLOCK_SIDE + dr) * cols + bc * BLOCK_SIDE
                out[off : off + BLOCK_SIDE] = dense_blk[dr * BLOCK_SIDE : (dr + 1) * BLOCK_SIDE]
            b_idx += 1
    return out


class SparseLoCoCodec:
    """Canonical 200-entry fixed-24,576 B-header SparseLoCo and dense BF16 safetensors wire codec."""

    def __init__(self, arch: ModelArchSpec = CANONICAL_150M_ARCH, fixed_header_json_bytes: int = CANONICAL_HEADER_JSON_BYTES) -> None:
        self.arch, self.specs, self.fixed_header_json_bytes = arch, arch.tensor_specs(), fixed_header_json_bytes
        self.spec_by_name = {s.name: s for s in self.specs}

    def expected_wire_bytes(self, k: int) -> int:
        if k not in VALID_SPARSELOCO_KS:
            raise CodecValidationError(f"unsupported SparseLoCo k={k}")
        return 8 + self.fixed_header_json_bytes + sum(blob_byte_length(s.num_blocks_64x64, k)[0] if s.ndim == 2 else (s.numel * 2) for s in self.specs)

    def expected_dense_bf16_wire_bytes(self) -> int:
        return 8 + self.fixed_header_json_bytes + sum(s.numel * 2 for s in self.specs)

    def zero_sparse_template(self) -> dict[str, Any]:
        return {s.name: ({} if s.ndim == 2 else (b"\x00" * (s.numel * 2))) for s in self.specs}

    def make_zero_blob(self, num_blocks: int, k: int) -> bytes:
        aligned, pad = blob_byte_length(num_blocks, k)
        out = (struct.pack(f"<{k}H", *range(k)) * num_blocks) + b"\x00" * ((num_blocks * k * 2 + 7) // 8 + num_blocks * 8 + pad)
        if len(out) != aligned:
            raise CodecValidationError("internal zero-blob sizing error")
        return out

    def encode_sparse_blocks_blob(self, num_blocks: int, k: int, active_blocks: Mapping[int, Sequence[float]]) -> bytes:
        if not active_blocks:
            return self.make_zero_blob(num_blocks, k)
        idx_buf, code_buf, lut_buf = bytearray(struct.pack(f"<{k}H", *range(k)) * num_blocks), bytearray((num_blocks * k * 2 + 7) // 8), bytearray(num_blocks * 8)
        for b_idx, blk_vals in active_blocks.items():
            if not isinstance(b_idx, int) or isinstance(b_idx, bool) or b_idx < 0 or b_idx >= num_blocks:
                raise CodecValidationError(f"block index {b_idx!r} out of range [0, {num_blocks})")
            indices, codes, lut = encode_block_topk_q2(blk_vals, k)
            struct.pack_into(f"<{k}H", idx_buf, b_idx * k * 2, *indices)
            for j, c in enumerate(codes):
                pos = b_idx * k + j
                code_buf[pos >> 2] |= (c & 0x3) << ((pos & 3) * 2)
            struct.pack_into("<4e", lut_buf, b_idx * 8, *lut)
        return bytes(idx_buf) + bytes(code_buf) + bytes(lut_buf) + (b"\x00" * blob_byte_length(num_blocks, k)[1])

    def _check_exact_tensor_keys(self, tensors: Mapping[str, Any]) -> None:
        got, exp = set(tensors.keys()), set(self.spec_by_name.keys())
        if got - exp:
            raise CodecValidationError(f"unexpected tensor key(s) rejected: {sorted(got - exp)[:5]}")
        if exp - got:
            raise CodecValidationError(f"missing required tensor key(s): {sorted(exp - got)[:5]}")

    def encode_wire(self, tensors: Mapping[str, Any], *, k: int = 128) -> bytes:
        if k not in VALID_SPARSELOCO_KS:
            raise CodecValidationError(f"unsupported SparseLoCo k={k}")
        self._check_exact_tensor_keys(tensors)
        entries: dict[str, tuple[str, list[int], bytes]] = {}
        for spec in self.specs:
            val = tensors[spec.name]
            if val is None:
                raise CodecValidationError(f"None tensor value rejected for {spec.name!r}")
            if spec.ndim == 2:
                if isinstance(val, (bytes, bytearray, memoryview)):
                    blob = bytes(val)
                    _validate_blocks_blob_fast(blob, spec.num_blocks_64x64, k)
                elif isinstance(val, Mapping):
                    blob = self.encode_sparse_blocks_blob(spec.num_blocks_64x64, k, val)
                else:
                    blob = encode_tensor_2d_blob(val, (spec.shape[0], spec.shape[1]), k)
                entries[f"{spec.name}.sparseloco_blob"] = ("U8", [len(blob)], blob)
            else:
                if isinstance(val, (bytes, bytearray, memoryview)):
                    raw_1d = bytes(val)
                    if len(raw_1d) != spec.numel * 2:
                        raise CodecValidationError(f"1D BF16 buffer {spec.name!r} length mismatch")
                    _check_bf16_bytes_finite(raw_1d)
                else:
                    if len(val) != spec.numel:
                        raise CodecValidationError(f"1D tensor {spec.name!r} len {len(val)} != {spec.numel}")
                    raw_1d = pack_bf16_bytes(val)
                entries[spec.name] = ("BF16", list(spec.shape), raw_1d)
        meta = {"block_size": str(BLOCK_SIZE), "codec": "ck-sparseloco-v1", "index_dtype": "U16_LE", "k": str(k), "lut_dtype": "F16"}
        wire = encode_safetensors_dict(entries, metadata=meta, fixed_header_json_bytes=self.fixed_header_json_bytes)
        if len(wire) != self.expected_wire_bytes(k):
            raise CodecValidationError(f"wire length {len(wire)} != expected {self.expected_wire_bytes(k)}")
        return wire

    def _verify_fixed_header_canonical(self, raw: bytes, hdr_len: int, expected_meta_keys: list[str], expected_entry_names: list[str]) -> dict[str, Any]:
        if hdr_len != self.fixed_header_json_bytes:
            raise CodecValidationError(f"header_len {hdr_len} != fixed {self.fixed_header_json_bytes}")
        hdr_raw_bytes = raw[8 : 8 + hdr_len]
        hdr_obj = loads_strict_ijson(hdr_raw_bytes)
        meta = hdr_obj.get("__metadata__")
        if not isinstance(meta, dict) or list(meta.keys()) != expected_meta_keys:
            raise CodecValidationError(f"wire __metadata__ keys must match exact sorted set {expected_meta_keys}")
        pad = meta.get("_pad")
        if not isinstance(pad, str) or any(ch != " " for ch in pad):
            raise CodecValidationError("tampered __metadata__._pad: must be strictly ASCII spaces (0x20)")
        if hdr_raw_bytes != json.dumps(hdr_obj, separators=(",", ":"), ensure_ascii=True).encode("ascii"):
            raise CodecValidationError("wire header is not exact canonical compact ASCII JSON")
        if list(hdr_obj.keys()) != ["__metadata__", *expected_entry_names]:
            raise CodecValidationError("wire header keys do not match canonical lexicographical order")
        for name in expected_entry_names:
            start, end = hdr_obj[name]["data_offsets"]
            if start % 8 != 0 or end % 8 != 0:
                raise CodecValidationError(f"tensor {name!r} data_offsets [{start}, {end}) not 8-byte aligned")
        return hdr_obj

    def validate_and_inspect_wire(self, raw: bytes, *, expected_k: int | None = None) -> dict[str, Any]:
        meta, tensors, hdr_len = decode_safetensors_dict(raw)
        expected_entries = sorted([f"{s.name}.sparseloco_blob" if s.ndim == 2 else s.name for s in self.specs], key=lambda n: n.encode("utf-8"))
        self._verify_fixed_header_canonical(raw, hdr_len, ["_pad", "block_size", "codec", "index_dtype", "k", "lut_dtype"], expected_entries)
        if meta.get("codec") != "ck-sparseloco-v1" or meta.get("block_size") != str(BLOCK_SIZE) or meta.get("index_dtype") != "U16_LE" or meta.get("lut_dtype") != "F16":
            raise CodecValidationError(f"invalid SparseLoCo wire metadata: {meta!r}")
        k_str = meta.get("k", "")
        if not k_str.isdigit() or int(k_str) not in VALID_SPARSELOCO_KS:
            raise CodecValidationError(f"invalid SparseLoCo metadata k={k_str!r}")
        k = int(k_str)
        if (expected_k is not None and k != expected_k) or len(raw) != self.expected_wire_bytes(k):
            raise CodecValidationError(f"wire k={k} or byte length {len(raw)} mismatch")
        decoded_1d, blobs_2d = {}, {}
        for spec in self.specs:
            if spec.ndim == 2:
                key = f"{spec.name}.sparseloco_blob"
                dtype, shape, blob = tensors[key]
                if dtype != "U8" or shape != [blob_byte_length(spec.num_blocks_64x64, k)[0]]:
                    raise CodecValidationError(f"invalid 2D blob descriptor for {key!r}")
                _validate_blocks_blob_fast(blob, spec.num_blocks_64x64, k)
                blobs_2d[spec.name] = blob
            else:
                dtype, shape, b1d = tensors[spec.name]
                if dtype != "BF16" or shape != list(spec.shape):
                    raise CodecValidationError(f"invalid 1D norm descriptor for {spec.name!r}")
                decoded_1d[spec.name] = unpack_bf16_bytes(b1d)
        return {"k": k, "header_bytes": 8 + hdr_len, "wire_bytes": len(raw), "tensor_count": len(tensors), "blobs_2d": blobs_2d, "tensors_1d": decoded_1d, "metadata": meta}

    def decode_wire_dense(self, raw: bytes, *, expected_k: int | None = None, allow_large_materialization: bool = False) -> dict[str, list[float]]:
        total_params = sum(s.numel for s in self.specs)
        if not allow_large_materialization and total_params > DEFAULT_MAX_MATERIALIZE_PARAMS:
            raise CodecValidationError(f"refusing dense Python list materialization of {total_params} params (> {DEFAULT_MAX_MATERIALIZE_PARAMS})")
        info = self.validate_and_inspect_wire(raw, expected_k=expected_k)
        k, out = int(info["k"]), dict(info["tensors_1d"])
        for spec in self.specs:
            if spec.ndim == 2:
                out[spec.name] = decode_tensor_2d_blob(info["blobs_2d"][spec.name], (spec.shape[0], spec.shape[1]), k)
        return out

    def encode_dense_bf16_wire(self, tensors: Mapping[str, Any]) -> bytes:
        """Encode dense BF16 wire supporting dense sequences, raw BF16 bytes, or sparse 2D block maps (no 149M list alloc)."""
        self._check_exact_tensor_keys(tensors)
        entries: dict[str, tuple[str, list[int], bytes]] = {}
        for spec in self.specs:
            val = tensors[spec.name]
            if val is None:
                raise CodecValidationError(f"None tensor value rejected for {spec.name!r}")
            if isinstance(val, (bytes, bytearray, memoryview)):
                raw_b = bytes(val)
                if len(raw_b) != spec.numel * 2:
                    raise CodecValidationError(f"dense BF16 tensor {spec.name!r} byte length mismatch")
                _check_bf16_bytes_finite(raw_b)
            elif spec.ndim == 2 and isinstance(val, Mapping):
                rows, cols = spec.shape
                c_blocks, max_b = cols // BLOCK_SIDE, spec.num_blocks_64x64
                buf = bytearray(spec.numel * 2)
                for b_idx, blk_vals in val.items():
                    if not isinstance(b_idx, int) or isinstance(b_idx, bool) or b_idx < 0 or b_idx >= max_b:
                        raise CodecValidationError(f"block index {b_idx!r} out of range for {spec.name!r}")
                    if len(blk_vals) != BLOCK_SIZE:
                        raise CodecValidationError(f"block {b_idx} of {spec.name!r} len {len(blk_vals)} != {BLOCK_SIZE}")
                    packed_blk = pack_bf16_bytes(blk_vals)
                    br, bc = divmod(b_idx, c_blocks)
                    for dr in range(BLOCK_SIDE):
                        dst_off = ((br * BLOCK_SIDE + dr) * cols + bc * BLOCK_SIDE) * 2
                        src_off = dr * BLOCK_SIDE * 2
                        buf[dst_off : dst_off + BLOCK_SIDE * 2] = packed_blk[src_off : src_off + BLOCK_SIDE * 2]
                raw_b = bytes(buf)
            else:
                if len(val) != spec.numel:
                    raise CodecValidationError(f"dense BF16 tensor {spec.name!r} element count mismatch")
                raw_b = pack_bf16_bytes(val)
            entries[spec.name] = ("BF16", list(spec.shape), raw_b)
        wire = encode_safetensors_dict(entries, metadata={"codec": "ck-dense-bf16-v1"}, fixed_header_json_bytes=self.fixed_header_json_bytes, skip_large_bf16_rescan=True)
        if len(wire) != self.expected_dense_bf16_wire_bytes():
            raise CodecValidationError(f"dense BF16 wire length {len(wire)} != expected {self.expected_dense_bf16_wire_bytes()}")
        return wire

    def validate_dense_bf16_wire(self, raw: bytes) -> dict[str, Any]:
        meta, tensors, hdr_len = decode_safetensors_dict(raw, fast_bf16_large=True)
        expected_entries = sorted([s.name for s in self.specs], key=lambda n: n.encode("utf-8"))
        self._verify_fixed_header_canonical(raw, hdr_len, ["_pad", "codec"], expected_entries)
        if meta.get("codec") != "ck-dense-bf16-v1" or len(raw) != self.expected_dense_bf16_wire_bytes():
            raise CodecValidationError("invalid dense BF16 wire codec tag or length")
        raw_buffers = {}
        for spec in self.specs:
            dtype, shape, buf = tensors[spec.name]
            if dtype != "BF16" or shape != list(spec.shape) or len(buf) != spec.numel * 2:
                raise CodecValidationError(f"dense BF16 descriptor mismatch for {spec.name!r}")
            raw_buffers[spec.name] = buf
        return {"header_bytes": 8 + hdr_len, "wire_bytes": len(raw), "tensor_count": len(tensors), "raw_bf16": raw_buffers, "metadata": meta}

    def decode_dense_bf16_wire(self, raw: bytes, *, allow_large_materialization: bool = False) -> dict[str, list[float]]:
        total_params = sum(s.numel for s in self.specs)
        if not allow_large_materialization and total_params > DEFAULT_MAX_MATERIALIZE_PARAMS:
            raise CodecValidationError(f"refusing dense Python list materialization of {total_params} params (> {DEFAULT_MAX_MATERIALIZE_PARAMS})")
        info = self.validate_dense_bf16_wire(raw)
        return {spec.name: unpack_bf16_bytes(info["raw_bf16"][spec.name]) for spec in self.specs}


class OuterEFState:
    """Per-slot FP32 2D OuterEF residual state with uncompressed dense BF16 warmup and atomic slot-bound load."""

    def __init__(self, codec: SparseLoCoCodec, *, num_slots: int = 4) -> None:
        if num_slots < 1:
            raise CodecValidationError("num_slots must be >= 1")
        self.codec, self.num_slots = codec, num_slots
        self._specs_2d = tuple(s for s in codec.specs if s.ndim == 2)
        self._specs_1d = tuple(s for s in codec.specs if s.ndim == 1)
        self._residuals: dict[int, dict[str, dict[int, array.array]]] = {s: {sp.name: {} for sp in self._specs_2d} for s in range(num_slots)}

    def slot_block_count(self, slot_idx: int) -> int:
        return sum(len(bmap) for bmap in self._residuals[slot_idx].values())

    def reset_slot(self, slot_idx: int) -> None:
        self._residuals[slot_idx] = {sp.name: {} for sp in self._specs_2d}

    def step_slot_blocks(
        self, slot_idx: int, delta_2d_blocks: Mapping[str, Mapping[int, Sequence[float]]],
        delta_1d: Mapping[str, Sequence[float]], *, k: int = 128, beta_ef: float = 0.95, warmup_active: bool = False,
    ) -> bytes:
        if slot_idx not in self._residuals:
            raise CodecValidationError(f"unknown OuterEF slot {slot_idx}")
        if set(delta_2d_blocks.keys()) != {s.name for s in self._specs_2d} or set(delta_1d.keys()) != {s.name for s in self._specs_1d}:
            raise CodecValidationError("delta_2d_blocks / delta_1d keys must match exact architecture tensor sets")
        wire_in: dict[str, Any] = {}
        for sp in self._specs_1d:
            vals = delta_1d[sp.name]
            if len(vals) != sp.numel:
                raise CodecValidationError(f"1D delta {sp.name!r} length mismatch")
            wire_in[sp.name] = pack_bf16_bytes(vals)

        if warmup_active:
            # Section 2.4: during steps 1..500 emit uncompressed dense BF16 (298,143,744 B) and reset EF ONLY after encode succeeds!
            for sp in self._specs_2d:
                wire_in[sp.name] = delta_2d_blocks[sp.name]
            wire = self.codec.encode_dense_bf16_wire(wire_in)
            self.reset_slot(slot_idx)
            return wire

        slot_res = self._residuals[slot_idx]
        staged_res: dict[str, dict[int, array.array]] = {}
        for sp in self._specs_2d:
            res_map, in_map = dict(slot_res[sp.name]), delta_2d_blocks[sp.name]
            encoded_active: dict[int, list[float]] = {}
            for b_idx in sorted(set(res_map.keys()) | set(in_map.keys())):
                prev, cur = res_map.get(b_idx), in_map.get(b_idx)
                if cur is not None:
                    if len(cur) != BLOCK_SIZE or any(not math.isfinite(float(v)) for v in cur):
                        raise CodecValidationError(f"invalid or non-finite delta in {sp.name!r} block {b_idx}")
                acc = [(beta_ef * prev[i] if prev is not None else 0.0) + (float(cur[i]) if cur is not None else 0.0) for i in range(BLOCK_SIZE)]
                indices, codes, lut = encode_block_topk_q2(acc, k)
                hat = decode_block_topk_q2(indices, codes, lut)
                rem = array.array("f", (acc[i] - hat[i] for i in range(BLOCK_SIZE)))
                if any(v != 0.0 for v in rem):
                    res_map[b_idx] = rem
                else:
                    res_map.pop(b_idx, None)
                encoded_active[b_idx] = acc
            staged_res[sp.name] = res_map
            wire_in[sp.name] = encoded_active
        wire = self.codec.encode_wire(wire_in, k=k)
        self._residuals[slot_idx] = staged_res
        return wire

    def to_safetensors_bytes(self, slot_idx: int) -> bytes:
        tensors: dict[str, tuple[str, list[int], bytes]] = {}
        for sp in self._specs_2d:
            bmap = self._residuals[slot_idx][sp.name]
            if bmap:
                b_ids = sorted(bmap.keys())
                tensors[f"ef.{sp.name}.block_ids"] = ("I64", [len(b_ids)], struct.pack(f"<{len(b_ids)}q", *b_ids))
                tensors[f"ef.{sp.name}.blocks"] = ("F32", [len(b_ids), BLOCK_SIZE], b"".join(pack_f32_bytes(bmap[b]) for b in b_ids))
        if not tensors:
            tensors["ef._empty"] = ("F32", [1], pack_f32_bytes([0.0]))
        return encode_safetensors_dict(tensors, metadata={"format": "ck-outer-ef-v1", "slot": str(slot_idx), "arch": self.codec.arch.name})

    def load_safetensors_bytes(self, slot_idx: int, raw: bytes) -> None:
        """Atomic, slot-bound, fail-closed OuterEF safetensors loader (never mutates self on error)."""
        if slot_idx not in self._residuals:
            raise CodecValidationError(f"unknown OuterEF slot {slot_idx}")
        meta, tensors, _ = decode_safetensors_dict(raw)
        if set(meta.keys()) != {"format", "slot", "arch"} or meta["format"] != "ck-outer-ef-v1" or meta["arch"] != self.codec.arch.name or meta["slot"] != str(slot_idx):
            raise CodecValidationError(f"OuterEF metadata/slot binding mismatch (expected slot={slot_idx}, got {meta!r})")
        staged: dict[str, dict[int, array.array]] = {sp.name: {} for sp in self._specs_2d}
        if "ef._empty" in tensors:
            if set(tensors.keys()) != {"ef._empty"}:
                raise CodecValidationError("ef._empty sentinel cannot coexist with residual tensors")
            dt, sh, buf = tensors["ef._empty"]
            if dt != "F32" or sh != [1]:
                raise CodecValidationError("malformed ef._empty sentinel descriptor")
            unpack_f32_bytes(buf)
            self._residuals[slot_idx] = staged
            return
        if not tensors:
            raise CodecValidationError("empty OuterEF safetensors without ef._empty sentinel")
        valid_2d = {sp.name: sp for sp in self._specs_2d}
        id_names, blk_names = set(), set()
        for key in tensors:
            if key.startswith("ef.") and key.endswith(".block_ids"):
                pname = key[len("ef.") : -len(".block_ids")]
                if pname not in valid_2d:
                    raise CodecValidationError(f"unknown OuterEF tensor {key!r}")
                id_names.add(pname)
            elif key.startswith("ef.") and key.endswith(".blocks"):
                pname = key[len("ef.") : -len(".blocks")]
                if pname not in valid_2d:
                    raise CodecValidationError(f"unknown OuterEF tensor {key!r}")
                blk_names.add(pname)
            else:
                raise CodecValidationError(f"unexpected OuterEF tensor key {key!r}")
        if id_names != blk_names:
            raise CodecValidationError(f"unmatched OuterEF block_ids/blocks pairs: ids={sorted(id_names - blk_names)}, blocks={sorted(blk_names - id_names)}")
        for pname in sorted(id_names):
            idt, ish, ibuf = tensors[f"ef.{pname}.block_ids"]
            if idt != "I64" or len(ish) != 1 or ish[0] < 1 or len(ibuf) != ish[0] * 8:
                raise CodecValidationError(f"malformed OuterEF block_ids for {pname!r}")
            b_ids = [int(x) for (x,) in struct.iter_unpack("<q", ibuf)]
            bdt, bsh, bbuf = tensors[f"ef.{pname}.blocks"]
            if bdt != "F32" or bsh != [len(b_ids), BLOCK_SIZE] or len(bbuf) != len(b_ids) * BLOCK_SIZE * 4:
                raise CodecValidationError(f"malformed OuterEF blocks for {pname!r}")
            max_b, prev_id = valid_2d[pname].num_blocks_64x64, -1
            for i, b_id in enumerate(b_ids):
                if b_id < 0 or b_id >= max_b or b_id <= prev_id:
                    raise CodecValidationError(f"invalid, unsorted, or duplicate OuterEF block_id {b_id} for {pname!r}")
                prev_id = b_id
                staged[pname][b_id] = array.array("f", unpack_f32_bytes(bbuf[i * BLOCK_SIZE * 4 : (i + 1) * BLOCK_SIZE * 4]))
        self._residuals[slot_idx] = staged

    def save_slot_safetensors(self, slot_idx: int, root_dir: Path, rel_path: str) -> Path:
        return write_file_nofollow(root_dir, rel_path, self.to_safetensors_bytes(slot_idx))

    def load_slot_safetensors(self, slot_idx: int, path: Path, *, max_bytes: int = 640_000_000) -> None:
        self.load_safetensors_bytes(slot_idx, read_file_bounded_nofollow(path, max_bytes=max_bytes))
