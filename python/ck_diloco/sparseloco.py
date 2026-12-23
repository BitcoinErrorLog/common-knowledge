# SPDX-License-Identifier: Apache-2.0
"""Vectorized numpy/torch 64x64 Top-k 2-bit SparseLoCo block codec and wire helpers (bit-compatible with codec.py)."""

from __future__ import annotations

import json, math, struct
from typing import Any, Mapping, Sequence
import numpy as np

from ck_core.validators import ArtifactValidationError, reject_banned_magic_and_polyglots
from ck_diloco.codec import (
    BLOCK_SIDE, BLOCK_SIZE, VALID_SPARSELOCO_KS, CodecValidationError, SparseLoCoCodec,
    _check_bf16_bytes_finite, blob_byte_length, quantize_selected_topk_f64,
)


def _as_f32_array(values: Any, shape: Sequence[int]) -> np.ndarray:
    if hasattr(values, "detach") and callable(values.detach) and hasattr(values, "cpu"):
        arr = values.detach().cpu().to(dtype=values.dtype).float().contiguous().numpy()
    elif isinstance(values, np.ndarray): arr = np.ascontiguousarray(values, dtype=np.float32)
    else: arr = np.asarray(values, dtype=np.float32)
    target = tuple(int(d) for d in shape)
    expected = math.prod(target)
    if arr.size != expected: raise CodecValidationError(f"tensor element count {arr.size} != expected {expected} for shape {target}")
    return np.ascontiguousarray(arr.reshape(target), dtype=np.float32)


def pack_bf16_array_fast(values: Any) -> bytes:
    """Vectorized IEEE-754 round-to-nearest-even float32 -> little-endian BF16 bytes with NaN/Inf rejection."""
    if hasattr(values, "detach") and callable(values.detach) and hasattr(values, "cpu"):
        arr = values.detach().cpu().float().contiguous().numpy().reshape(-1)
    else:
        arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32).reshape(-1), dtype="<f4")
    if not np.isfinite(arr).all(): raise CodecValidationError("non-finite float cannot encode as BF16")
    u32 = arr.view("<u4")
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32.astype(np.uint64) + bias.astype(np.uint64)) >> np.uint64(16)).astype("<u2")
    if ((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)).any(): raise CodecValidationError("BF16 overflow encountered during vectorized encode")
    return bf16.tobytes()


def unpack_bf16_array_fast(raw: bytes | bytearray | memoryview, shape: Sequence[int] | None = None) -> np.ndarray:
    """Vectorized little-endian BF16 bytes -> float32 ndarray with NaN/Inf rejection."""
    mv = memoryview(raw)
    if len(mv) % 2 != 0: raise CodecValidationError("BF16 byte buffer must have even length")
    u16 = np.frombuffer(mv, dtype="<u2")
    if ((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)).any(): raise CodecValidationError("non-finite BF16 value (NaN/Inf) encountered")
    out = (u16.astype("<u4") << np.uint32(16)).view("<f4").copy()
    return out.reshape(tuple(int(d) for d in shape)) if shape is not None else out


def _fix_topk_ties(top_idx: np.ndarray, abs_b: np.ndarray, thresh: np.ndarray, need_fix: np.ndarray, k: int) -> None:
    for b in need_fix:
        row_abs, th = abs_b[b], thresh[b, 0]
        gt = np.flatnonzero(row_abs > th)
        top_idx[b] = np.concatenate((gt, np.flatnonzero(row_abs == th)[: k - gt.size]))


def encode_blocks_topk_q2_fast(blocks_2d: np.ndarray, k: int, *, _force_numpy: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact Top-k + statistical 2-bit quantization over shape (B, 4096) float32 blocks (bit-exact with codec.py)."""
    blocks_2d = np.ascontiguousarray(blocks_2d, dtype=np.float32)
    if blocks_2d.ndim != 2 or blocks_2d.shape[1] != BLOCK_SIZE or k < 1 or k > BLOCK_SIZE:
        raise CodecValidationError(f"invalid SparseLoCo blocks shape {blocks_2d.shape} or k={k}")
    if not np.isfinite(blocks_2d).all(): raise CodecValidationError("non-finite value in SparseLoCo 2D block")
    num_blocks = blocks_2d.shape[0]
    if num_blocks == 0: return np.empty((0, k), dtype="<u2"), np.empty((0, k), dtype=np.uint8), np.empty((0, 4), dtype="<f2")
    if k == BLOCK_SIZE:
        top_idx = np.broadcast_to(np.arange(BLOCK_SIZE, dtype=np.intp), (num_blocks, BLOCK_SIZE)).copy()
    else:
        used_torch = False
        if not _force_numpy and num_blocks >= 64:
            try:
                import torch as _torch  # type: ignore[import-not-found]
                if hasattr(_torch, "from_numpy") and hasattr(_torch, "topk"):
                    t_abs = _torch.from_numpy(blocks_2d).abs()
                    t_vals, t_idx = _torch.topk(t_abs, k, dim=1, largest=True, sorted=False)
                    thresh_t = t_vals.amin(dim=1, keepdim=True)
                    need_fix = ((t_abs >= thresh_t).sum(dim=1) > k).nonzero(as_tuple=False).reshape(-1).numpy()
                    top_idx = t_idx.numpy()
                    if need_fix.size: _fix_topk_ties(top_idx, t_abs.numpy(), thresh_t.numpy(), need_fix, k)
                    top_idx.sort(axis=1); used_torch = True
            except Exception: used_torch = False
        if not used_torch:
            abs_b = np.abs(blocks_2d)
            top_idx = np.argpartition(abs_b, BLOCK_SIZE - k, axis=1)[:, BLOCK_SIZE - k :].copy()
            thresh = np.take_along_axis(abs_b, top_idx, axis=1).min(axis=1, keepdims=True)
            _fix_topk_ties(top_idx, abs_b, thresh, np.flatnonzero(np.count_nonzero(abs_b >= thresh, axis=1) > k), k)
            top_idx.sort(axis=1)
    codes, lut_f16 = quantize_selected_topk_f64(np.take_along_axis(blocks_2d, top_idx, axis=1).astype(np.float64))
    return np.ascontiguousarray(top_idx, dtype="<u2"), codes, lut_f16


def pack_blocks_blob_fast(top_idx: np.ndarray, codes: np.ndarray, lut_f16: np.ndarray, k: int) -> bytes:
    num_blocks = int(top_idx.shape[0])
    if top_idx.shape != (num_blocks, k) or codes.shape != (num_blocks, k) or lut_f16.shape != (num_blocks, 4):
        raise CodecValidationError("encoded SparseLoCo block array shape mismatch")
    flat_c = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1)
    if rem := (-flat_c.size) % 4: flat_c = np.concatenate((flat_c, np.zeros(rem, dtype=np.uint8)))
    c4 = flat_c.reshape(-1, 4)
    packed_c = (c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)).astype(np.uint8).tobytes()
    expected, pad = blob_byte_length(num_blocks, k)
    out = np.ascontiguousarray(top_idx, dtype="<u2").tobytes() + packed_c + np.ascontiguousarray(lut_f16, dtype="<f2").tobytes() + (b"\x00" * pad)
    if len(out) != expected: raise CodecValidationError(f"packed blob length {len(out)} != expected {expected}")
    return out


def encode_tensor_2d_blob_fast(values: Any, shape: tuple[int, int], k: int) -> bytes:
    rows, cols = int(shape[0]), int(shape[1])
    if rows % BLOCK_SIDE != 0 or cols % BLOCK_SIDE != 0: raise CodecValidationError(f"invalid 2D tensor shape {shape} for 64x64 blocks")
    blocks = _as_f32_array(values, (rows, cols)).reshape(rows // BLOCK_SIDE, BLOCK_SIDE, cols // BLOCK_SIDE, BLOCK_SIDE).transpose(0, 2, 1, 3).reshape(-1, BLOCK_SIZE)
    return pack_blocks_blob_fast(*encode_blocks_topk_q2_fast(blocks, k), k)


def decode_tensor_2d_blob_fast(blob: bytes | bytearray | memoryview, shape: tuple[int, int], k: int) -> np.ndarray:
    rows, cols = int(shape[0]), int(shape[1])
    if rows % BLOCK_SIDE != 0 or cols % BLOCK_SIDE != 0: raise CodecValidationError(f"invalid 2D shape {shape}")
    r_blk, c_blk = rows // BLOCK_SIDE, cols // BLOCK_SIDE
    num_blocks = r_blk * c_blk
    expected, pad = blob_byte_length(num_blocks, k)
    mv = memoryview(blob)
    if len(mv) != expected: raise CodecValidationError(f"blob byte length {len(mv)} != expected {expected}")
    idx_len, code_len = num_blocks * k * 2, (num_blocks * k * 2 + 7) // 8
    raw_end = idx_len + code_len + num_blocks * 8
    if pad and any(b != 0 for b in mv[raw_end:]): raise CodecValidationError("non-zero 8-byte alignment padding detected in SparseLoCo blob")
    if (rem := (num_blocks * k) % 4) and (mv[idx_len + code_len - 1] >> (rem * 2)) != 0:
        raise CodecValidationError("non-zero unused high bits in packed 2-bit quant codes")
    idx = np.frombuffer(mv[:idx_len], dtype="<u2").reshape(num_blocks, k)
    if (idx >= BLOCK_SIZE).any(): raise CodecValidationError("uint16 index >= 4096 in SparseLoCo blob")
    if k > 1 and (idx[:, 1:] <= idx[:, :-1]).any(): raise CodecValidationError("unsorted or duplicate uint16 index in SparseLoCo blob")
    lut_u16 = np.frombuffer(mv[idx_len + code_len : raw_end], dtype="<u2").reshape(num_blocks, 4)
    if ((lut_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)).any(): raise CodecValidationError("non-finite F16 LUT centroid in SparseLoCo blob")
    lut = np.frombuffer(mv[idx_len + code_len : raw_end], dtype="<f2").reshape(num_blocks, 4).astype(np.float32)
    packed = np.frombuffer(mv[idx_len : idx_len + code_len], dtype=np.uint8)
    unpacked = np.stack((packed & 0x3, (packed >> 2) & 0x3, (packed >> 4) & 0x3, (packed >> 6) & 0x3), axis=1)
    codes = unpacked.reshape(-1)[: num_blocks * k].reshape(num_blocks, k)
    blocks_out = np.zeros((num_blocks, BLOCK_SIZE), dtype=np.float32)
    np.put_along_axis(blocks_out, idx.astype(np.intp), np.take_along_axis(lut, codes, axis=1), axis=1)
    return blocks_out.reshape(r_blk, c_blk, BLOCK_SIDE, BLOCK_SIDE).transpose(0, 2, 1, 3).reshape(rows, cols)


def compress_2d_delta_fast(values: Any, shape: Sequence[int], k: int) -> np.ndarray:
    sh = tuple(int(d) for d in shape)
    if len(sh) == 2 and sh[0] % BLOCK_SIDE == 0 and sh[1] % BLOCK_SIDE == 0:
        return decode_tensor_2d_blob_fast(encode_tensor_2d_blob_fast(values, (sh[0], sh[1]), k), (sh[0], sh[1]), k)
    arr = _as_f32_array(values, sh).reshape(-1)
    if not np.isfinite(arr).all(): raise CodecValidationError("non-finite value in 2D delta")
    n = arr.size; k_eff = max(1, min(n, round(n * (k / BLOCK_SIZE))))
    ranked = np.sort(np.lexsort((np.arange(n, dtype=np.intp), -np.abs(arr)))[:k_eff])
    codes_arr, lut_f16 = quantize_selected_topk_f64(arr[ranked].astype(np.float64).reshape(1, k_eff))
    out = np.zeros(n, dtype=np.float32); out[ranked] = lut_f16[0].astype(np.float32)[codes_arr[0]]
    return out.reshape(sh)


def _frame_fixed_header_safetensors(entries: Mapping[str, tuple[str, list[int], bytes]], metadata: Mapping[str, str], fixed_header_json_bytes: int) -> bytes:
    meta_out = {"_pad": "", **{str(k): str(v) for k, v in sorted(metadata.items()) if k != "_pad"}}
    hdr: dict[str, Any] = {"__metadata__": meta_out}
    chunks: list[bytes] = []; offset = 0
    for name in sorted(entries.keys(), key=lambda s: s.encode("utf-8")):
        dtype, shape, raw = entries[name]
        hdr[name] = {"dtype": dtype, "shape": [int(d) for d in shape], "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw); offset += len(raw)
    hdr_raw = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(hdr_raw) > fixed_header_json_bytes: raise CodecValidationError(f"unpadded header ({len(hdr_raw)} B) exceeds fixed target ({fixed_header_json_bytes} B)")
    meta_out["_pad"] = " " * (fixed_header_json_bytes - len(hdr_raw))
    hdr["__metadata__"] = {k: meta_out[k] for k in sorted(meta_out.keys())}
    hdr_raw = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(hdr_raw) != fixed_header_json_bytes: raise CodecValidationError(f"padded header length {len(hdr_raw)} != {fixed_header_json_bytes}")
    out = struct.pack("<Q", len(hdr_raw)) + hdr_raw + b"".join(chunks)
    try: reject_banned_magic_and_polyglots(out)
    except ArtifactValidationError as exc: raise CodecValidationError(f"encoded safetensors failed magic check: {exc}") from exc
    return out


def encode_wire_fast(codec: SparseLoCoCodec, tensors: Mapping[str, Any], *, k: int = 128) -> bytes:
    if k not in VALID_SPARSELOCO_KS: raise CodecValidationError(f"unsupported SparseLoCo k={k}")
    codec._check_exact_tensor_keys(tensors)
    entries: dict[str, tuple[str, list[int], bytes]] = {}
    for spec in codec.specs:
        val = tensors[spec.name]
        if val is None: raise CodecValidationError(f"None tensor value rejected for {spec.name!r}")
        if spec.ndim == 2:
            if isinstance(val, (bytes, bytearray, memoryview)):
                blob = bytes(val); decode_tensor_2d_blob_fast(blob, (spec.shape[0], spec.shape[1]), k)
            else: blob = encode_tensor_2d_blob_fast(val, (spec.shape[0], spec.shape[1]), k)
            entries[f"{spec.name}.sparseloco_blob"] = ("U8", [len(blob)], blob)
        else:
            raw_1d = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else pack_bf16_array_fast(val)
            if len(raw_1d) != spec.numel * 2: raise CodecValidationError(f"1D tensor {spec.name!r} length mismatch")
            if isinstance(val, (bytes, bytearray, memoryview)): _check_bf16_bytes_finite(raw_1d)
            entries[spec.name] = ("BF16", list(spec.shape), raw_1d)
    wire = _frame_fixed_header_safetensors(entries, {"block_size": str(BLOCK_SIZE), "codec": "ck-sparseloco-v1", "index_dtype": "U16_LE", "k": str(k), "lut_dtype": "F16"}, codec.fixed_header_json_bytes)
    if len(wire) != codec.expected_wire_bytes(k): raise CodecValidationError(f"wire length {len(wire)} != expected {codec.expected_wire_bytes(k)}")
    return wire


def decode_wire_arrays_fast(codec: SparseLoCoCodec, raw: bytes, *, expected_k: int | None = None) -> dict[str, np.ndarray]:
    info = codec.validate_and_inspect_wire(raw, expected_k=expected_k); k = int(info["k"])
    return {sp.name: (decode_tensor_2d_blob_fast(info["blobs_2d"][sp.name], (sp.shape[0], sp.shape[1]), k) if sp.ndim == 2 else np.asarray(info["tensors_1d"][sp.name], dtype=np.float32).reshape(sp.shape)) for sp in codec.specs}


def encode_dense_bf16_wire_fast(codec: SparseLoCoCodec, tensors: Mapping[str, Any]) -> bytes:
    codec._check_exact_tensor_keys(tensors)
    entries: dict[str, tuple[str, list[int], bytes]] = {}
    for spec in codec.specs:
        val = tensors[spec.name]
        if val is None: raise CodecValidationError(f"None tensor value rejected for {spec.name!r}")
        raw_b = bytes(val) if isinstance(val, (bytes, bytearray, memoryview)) else pack_bf16_array_fast(val)
        if len(raw_b) != spec.numel * 2: raise CodecValidationError(f"dense BF16 tensor {spec.name!r} length mismatch")
        if isinstance(val, (bytes, bytearray, memoryview)): _check_bf16_bytes_finite(raw_b)
        entries[spec.name] = ("BF16", list(spec.shape), raw_b)
    wire = _frame_fixed_header_safetensors(entries, {"codec": "ck-dense-bf16-v1"}, codec.fixed_header_json_bytes)
    if len(wire) != codec.expected_dense_bf16_wire_bytes(): raise CodecValidationError(f"dense BF16 wire length {len(wire)} != expected {codec.expected_dense_bf16_wire_bytes()}")
    return wire


def decode_dense_bf16_wire_arrays_fast(codec: SparseLoCoCodec, raw: bytes) -> dict[str, np.ndarray]:
    info = codec.validate_dense_bf16_wire(raw)
    return {sp.name: unpack_bf16_array_fast(info["raw_bf16"][sp.name], sp.shape) for sp in codec.specs}
