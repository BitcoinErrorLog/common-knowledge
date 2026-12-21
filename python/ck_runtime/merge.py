# SPDX-License-Identifier: Apache-2.0
"""Clean-room Ring 1 Apache-2.0 streaming full-delta B@A TIES-DARE + single-thread LAPACK/HMT SVD merger (`ck merge`)."""

from __future__ import annotations

import json, math, os, re, struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

for _blas_env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_blas_env] = "1"

import blake3, jsonschema, numpy as np

from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS
from ck_core.jcs import loads_strict_ijson
from ck_core.spdx import validate_spdx_expression
from ck_core.validators import ArtifactValidationError, GGUF_FILE_TYPE_ALLOWED_TENSORS, reject_banned_magic_and_polyglots, validate_gguf_bytes, validate_safetensors_bytes
from ck_runtime.lora import LoraGateError, export_lora_to_gguf, parse_strict_adapter_config
from ck_runtime.tensor_io import (GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32, RawGgufBytes, TensorData, _GGML_TO_ST, _ST_TO_GGML, assert_no_symlink_components, atomic_write_bytes, canonical_adapter_sha256, canonical_layer_base_from_lora_name, dequant_q4_0_bytes, file_digests, gguf_to_peft_lora_name, hf_to_gguf_base_weight_name, matrix_to_tensor, parse_gguf_header, parse_safetensors_header_prefix, read_gguf_tensor_slice, read_regular_nofollow, read_safetensors_tensor_slice, stream_file_digests, stream_raw_slice, stream_write_gguf_v3, stream_write_safetensors, tensor_from_floats, tensor_to_f64_list, tensor_to_f64_matrix, write_safetensors)

EXIT_CLI_PARSE, EXIT_ENERGY_FLOOR, MIN_ENERGY_FLOOR = 2, 25, 0.95
_HEX64_RE, _INV_2_52 = re.compile(r"\A[0-9a-f]{64}\Z"), 2.0 ** -52

MERGE_MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "additionalProperties": False,
    "required": ["schema", "method", "output_kind", "base_model_sha256", "sorted_adapters", "density", "drop_rate", "lambda", "merge_seed_hex", "out_rank", "min_energy_threshold", "svd_algorithm", "global_retained_frobenius_energy_sq", "layers", "outputs"],
    "properties": {
        "schema": {"const": "common-knowledge.merge.v1"}, "method": {"enum": ["linear", "ties", "dare_ties"]},
        "output_kind": {"enum": ["adapter", "merged-model"]}, "base_model_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "sorted_adapters": {"type": "array", "minItems": 1, "items": {"type": "object", "additionalProperties": False, "required": ["adapter_sha256", "weight", "scaling_mode", "rank", "alpha"], "properties": {"adapter_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}, "weight": {"type": "number", "minimum": 0}, "scaling_mode": {"enum": ["standard", "rslora"]}, "rank": {"type": "integer", "minimum": 1}, "alpha": {"type": "number", "exclusiveMinimum": 0}}}},
        "density": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}, "drop_rate": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
        "lambda": {"type": "number", "exclusiveMinimum": 0}, "merge_seed_hex": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "out_rank": {"type": "integer", "minimum": 1}, "min_energy_threshold": {"type": "number", "minimum": 0.95, "maximum": 1.0},
        "svd_algorithm": {"enum": ["lapack_dgesdd_f64", "hmt_randomized_f64_q2_p16", "none_full_rank"]}, "global_retained_frobenius_energy_sq": {"type": "number", "minimum": 0, "maximum": 1},
        "layers": {"type": "array", "minItems": 1, "items": {"type": "object", "additionalProperties": False, "required": ["layer_name", "shape", "svd_algorithm", "retained_frobenius_energy_sq", "zero_norm"], "properties": {"layer_name": {"type": "string", "minLength": 1}, "shape": {"type": "array", "items": {"type": "integer", "minimum": 1}, "minItems": 2, "maxItems": 2}, "svd_algorithm": {"enum": ["zero_norm_skip", "lapack_dgesdd_f64", "hmt_randomized_f64_q2_p16", "none_full_rank"]}, "retained_frobenius_energy_sq": {"type": "number", "minimum": 0, "maximum": 1}, "zero_norm": {"type": "boolean"}}}},
        "outputs": {"type": "object", "minProperties": 1, "additionalProperties": {"type": "object", "additionalProperties": False, "required": ["byte_length", "sha256", "blake3"], "properties": {"byte_length": {"type": "integer", "minimum": 0}, "sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}, "blake3": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}}}},
    },
}
_MERGE_VALIDATOR = jsonschema.Draft202012Validator(MERGE_MANIFEST_SCHEMA)


class MergeConfigError(ValueError):
    exit_code: int = EXIT_CLI_PARSE


class EnergyFloorError(ValueError):
    exit_code: int = EXIT_ENERGY_FLOOR


def parse_min_energy(raw: str | float) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise MergeConfigError(f"invalid --min-energy value {raw!r}") from exc
    if not math.isfinite(val) or val < MIN_ENERGY_FLOOR or val > 1.0:
        raise MergeConfigError(f"--min-energy must be finite and within [0.95, 1.0], got {val!r}")
    return val


def kbn_sum(values: Iterable[float]) -> float:
    total, comp = 0.0, 0.0
    for x in values:
        t = total + x; comp += ((total - t) + x) if abs(total) >= abs(x) else ((x - t) + total); total = t
    return total + comp


def hmt_u_from_u64(word: int) -> float:
    return ((word >> 12) + 0.5) * _INV_2_52


def generate_hmt_omega(d_in: int, l_cols: int, merge_seed_hex: str, layer_name: str) -> list[list[float]]:
    if not _HEX64_RE.match(merge_seed_hex) or d_in < 1 or l_cols < 1:
        raise MergeConfigError(f"invalid HMT Omega parameters: d_in={d_in}, l_cols={l_cols}")
    stream = blake3.blake3(b"common-knowledge-svd-v1\x00" + merge_seed_hex.encode() + b"\x00" + layer_name.encode()).digest(length=d_in * ((l_cols + 1) // 2) * 16)
    omega, pos, two_pi = [], 0, 2.0 * math.pi
    for _ in range(d_in):
        row = [0.0] * l_cols
        for col in range(0, l_cols, 2):
            w1, w2 = struct.unpack_from("<QQ", stream, pos); pos += 16
            r, ang = math.sqrt(-2.0 * math.log(hmt_u_from_u64(w1))), two_pi * hmt_u_from_u64(w2)
            row[col] = r * math.cos(ang)
            if col + 1 < l_cols:
                row[col + 1] = r * math.sin(ang)
        omega.append(row)
    return omega


def dare_mask_and_rescale_f64(delta: Sequence[Sequence[float]], drop_rate: float, merge_seed_hex: str, adapter_sha256: str, layer_name: str) -> list[list[float]]:
    if not (math.isfinite(drop_rate) and 0.0 <= drop_rate < 1.0) or not _HEX64_RE.match(merge_seed_hex) or not _HEX64_RE.match(adapter_sha256):
        raise MergeConfigError(f"invalid DARE parameters: drop_rate={drop_rate!r}")
    d_out, d_in = len(delta), (len(delta[0]) if delta else 0)
    if d_out * d_in == 0 or drop_rate == 0.0:
        return [[float(x) for x in row] for row in delta]
    raw = blake3.blake3(b"common-knowledge-dare-v1\x00" + merge_seed_hex.encode() + b"\x00" + adapter_sha256.encode() + b"\x00" + layer_name.encode()).digest(length=4 * d_out * d_in)
    thresh, inv_k = math.ceil(drop_rate * 4_294_967_296), 1.0 / (1.0 - drop_rate)
    return [[float(delta[r][c]) * inv_k if struct.unpack_from("<I", raw, (r * d_in + c) * 4)[0] >= thresh else 0.0 for c in range(d_in)] for r in range(d_out)]


def ties_trim_f64(delta: Sequence[Sequence[float]], density: float) -> list[list[float]]:
    if not (math.isfinite(density) and 0.0 < density <= 1.0):
        raise MergeConfigError(f"density must be in (0.0, 1.0], got {density!r}")
    d_out, d_in = len(delta), (len(delta[0]) if delta else 0)
    if d_out * d_in == 0 or density == 1.0:
        return [[float(x) for x in row] for row in delta]
    flat = [(-abs(float(delta[r][c])), r * d_in + c, float(delta[r][c])) for r in range(d_out) for c in range(d_in)]
    if not any(v != 0.0 for _, _, v in flat):
        return [[0.0] * d_in for _ in range(d_out)]
    flat.sort(key=lambda item: (item[0], item[1]))
    out = [[0.0] * d_in for _ in range(d_out)]
    for _, idx, fv in flat[: max(1, math.floor(density * d_out * d_in))]:
        out[idx // d_in][idx % d_in] = fv
    return out


def contract_lora_delta_f64(mat_b: Sequence[Sequence[float]], mat_a: Sequence[Sequence[float]], scale: float) -> list[list[float]]:
    d_out, rank = len(mat_b), (len(mat_b[0]) if mat_b else 0)
    if len(mat_a) != rank:
        raise MergeConfigError(f"LoRA rank mismatch: B has {rank}, A has {len(mat_a)}")
    d_in = len(mat_a[0]) if rank else 0
    return [[scale * kbn_sum(mat_b[r][k] * mat_a[k][c] for k in range(rank)) for c in range(d_in)] for r in range(d_out)]


def reduce_deltas_f64(deltas: Sequence[Sequence[Sequence[float]]], weights: Sequence[float], *, method: str, density: float = 1.0, merge_lambda: float = 1.0) -> list[list[float]]:
    if method not in {"linear", "ties"} or not deltas or len(weights) != len(deltas):
        raise MergeConfigError(f"invalid reduction method={method!r} or mismatched weights")
    m, d_out, d_in = len(deltas), len(deltas[0]), (len(deltas[0][0]) if deltas[0] else 0)
    if method == "linear":
        return [[kbn_sum(weights[i] * deltas[i][r][c] for i in range(m)) for c in range(d_in)] for r in range(d_out)]
    tr = [ties_trim_f64(d, density) for d in deltas]
    out: list[list[float]] = []
    for r in range(d_out):
        row = [0.0] * d_in
        for c in range(d_in):
            mass = kbn_sum(weights[i] * tr[i][r][c] for i in range(m))
            if mass == 0.0:
                continue
            sgn = 1 if mass > 0.0 else -1
            act = [i for i in range(m) if tr[i][r][c] != 0.0 and ((1 if tr[i][r][c] > 0.0 else -1) == sgn)]
            den = kbn_sum(weights[i] for i in act)
            row[c] = 0.0 if den == 0.0 else merge_lambda * (kbn_sum(weights[i] * tr[i][r][c] for i in act) / den)
        out.append(row)
    return out


def _transpose(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[mat[r][c] for r in range(len(mat))] for c in range(len(mat[0]))] if mat else []


def kbn_matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    k_dim = len(a[0]) if a else 0
    if len(b) != k_dim:
        raise MergeConfigError(f"matmul shape mismatch: {k_dim} != {len(b)}")
    bt = _transpose(b)
    return [[kbn_sum(ar[k] * bc[k] for k in range(k_dim)) for bc in bt] for ar in a]


def householder_qr_q(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    m, n = len(mat), (len(mat[0]) if mat else 0)
    k_dim, r_mat, vs = min(m, n), [[float(x) for x in row] for row in mat], []
    for k in range(k_dim):
        norm = math.sqrt(kbn_sum(r_mat[i][k] * r_mat[i][k] for i in range(k, m)))
        if norm == 0.0:
            vs.append((k, [], 0.0)); continue
        v = [r_mat[i][k] for i in range(k, m)]; v[0] -= (-norm if r_mat[k][k] >= 0.0 else norm)
        v_sq = kbn_sum(vi * vi for vi in v)
        beta = (2.0 / v_sq) if v_sq != 0.0 else 0.0
        vs.append((k, v, beta))
        if beta:
            for j in range(k, n):
                sc = beta * kbn_sum(v[i - k] * r_mat[i][j] for i in range(k, m))
                for i in range(k, m):
                    r_mat[i][j] -= sc * v[i - k]
    q_mat = [[1.0 if r == c else 0.0 for c in range(k_dim)] for r in range(m)]
    for k, v, beta in reversed(vs):
        if beta:
            for j in range(k, k_dim):
                sc = beta * kbn_sum(v[i - k] * q_mat[i][j] for i in range(k, m))
                for i in range(k, m):
                    q_mat[i][j] -= sc * v[i - k]
    return q_mat


def exact_svd_lapack_f64(mat: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[float], list[list[float]]]:
    u_np, s_np, vh_np = np.linalg.svd(np.array(mat, dtype=np.float64, order="C"), full_matrices=False)
    return u_np.tolist(), [float(x) for x in s_np.tolist()], vh_np.tolist()


def hmt_randomized_svd_f64(mat: Sequence[Sequence[float]], r_out: int, merge_seed_hex: str, layer_name: str, *, q: int = 2, p: int = 16) -> tuple[list[list[float]], list[float], list[list[float]]]:
    omega, mat_t = generate_hmt_omega(len(mat[0]) if mat else 0, r_out + p, merge_seed_hex, layer_name), _transpose(mat)
    q_mat = householder_qr_q(kbn_matmul(mat, omega))
    for _ in range(q):
        q_mat = householder_qr_q(kbn_matmul(mat, householder_qr_q(kbn_matmul(mat_t, q_mat))))
    u_b, s_vals, vh = exact_svd_lapack_f64(kbn_matmul(_transpose(q_mat), mat))
    return kbn_matmul(q_mat, u_b), s_vals, vh


def canonicalize_svd_signs(u_mat: list[list[float]], vh_mat: list[list[float]], k: int) -> None:
    m, n = len(u_mat), (len(vh_mat[0]) if vh_mat else 0)
    for j in range(min(k, len(vh_mat))):
        if u_mat[max(range(m), key=lambda r: (abs(u_mat[r][j]), -r))][j] < 0.0:
            for r in range(m):
                u_mat[r][j] = -u_mat[r][j]
            for c in range(n):
                vh_mat[j][c] = -vh_mat[j][c]


def refactor_delta_to_lora_f64(delta: Sequence[Sequence[float]], *, out_rank: int, min_energy: float, merge_seed_hex: str, layer_name: str, svd_mode: str = "auto") -> tuple[TensorData, TensorData, dict[str, Any]]:
    min_energy = parse_min_energy(min_energy)
    if out_rank < 1:
        raise MergeConfigError(f"out_rank must be >= 1, got {out_rank}")
    d_out, d_in = len(delta), (len(delta[0]) if delta else 0)
    max_abs = max((abs(v) for row in delta for v in row), default=0.0)
    if not math.isfinite(max_abs):
        raise MergeConfigError(f"non-finite value in merged delta for {layer_name!r}")
    if max_abs == 0.0:
        return matrix_to_tensor([[0.0] * out_rank for _ in range(d_out)], "F32"), matrix_to_tensor([[0.0] * d_in for _ in range(out_rank)], "F32"), {"layer_name": layer_name, "shape": [d_out, d_in], "svd_algorithm": "zero_norm_skip", "retained_frobenius_energy_sq": 1.0, "zero_norm": True}
    inv_s = 1.0 / max_abs
    scaled = [[v * inv_s for v in row] for row in delta]
    s_tot = kbn_sum(v * v for row in scaled for v in row)
    if not math.isfinite(s_tot) or s_tot <= 0.0:
        raise EnergyFloorError(f"invalid scaled norm on {layer_name!r}")
    if svd_mode == "hmt" or (svd_mode == "auto" and min(d_out, d_in) > 4096):
        u_m, s_sc, vh_m, alg = *hmt_randomized_svd_f64(scaled, out_rank, merge_seed_hex, layer_name, q=2, p=16), "hmt_randomized_f64_q2_p16"
    elif svd_mode in {"auto", "lapack", "exact"}:
        u_m, s_sc, vh_m, alg = *exact_svd_lapack_f64(scaled), "lapack_dgesdd_f64"
    else:
        raise MergeConfigError(f"unsupported svd_mode {svd_mode!r}")
    eff_k = min(out_rank, len(s_sc))
    canonicalize_svd_signs(u_m, vh_m, eff_k)
    f64_ratio = kbn_sum(s_sc[j] * s_sc[j] for j in range(eff_k)) / s_tot
    if not math.isfinite(f64_ratio) or f64_ratio < min_energy:
        raise EnergyFloorError(f"layer {layer_name!r} f64 retained={f64_ratio:.6f} < {min_energy:.6f}")
    b_out, a_out = [[0.0] * out_rank for _ in range(d_out)], [[0.0] * d_in for _ in range(out_rank)]
    for j in range(eff_k):
        rs = math.sqrt(max(0.0, s_sc[j] * max_abs))
        for r in range(d_out):
            b_out[r][j] = u_m[r][j] * rs
        for c in range(d_in):
            a_out[j][c] = rs * vh_m[j][c]
    b_t, a_t = matrix_to_tensor(b_out, "F32"), matrix_to_tensor(a_out, "F32")
    bf, af = tensor_to_f64_matrix(b_t), tensor_to_f64_matrix(a_t)
    f32_ratio = 1.0 - (kbn_sum(((kbn_sum(bf[r][k] * af[k][c] for k in range(out_rank)) - delta[r][c]) * inv_s) ** 2 for r in range(d_out) for c in range(d_in)) / s_tot)
    if not math.isfinite(f32_ratio) or f32_ratio < min_energy:
        raise EnergyFloorError(f"layer {layer_name!r} post-F32 retained={f32_ratio:.6f} < {min_energy:.6f}")
    return b_t, a_t, {"layer_name": layer_name, "shape": [d_out, d_in], "svd_algorithm": alg, "retained_frobenius_energy_sq": min(1.0, max(0.0, f32_ratio)), "zero_norm": False}


@dataclass(frozen=True)
class AdapterIndex:
    adapter_sha256: str; base_model_sha256: str; weight: float; rank: int; alpha: float; use_rslora: bool
    rank_pattern: dict[str, int]; alpha_pattern: dict[str, float]; kind: str; tensor_file: Path; data_start: int
    layer_descs: dict[str, tuple[dict[str, Any], dict[str, Any]]]

    def scale_for_layer(self, layer_name: str) -> float:
        pbase = gguf_to_peft_lora_name(f"{layer_name}.lora_a").rsplit(".lora_A.weight", 1)[0]
        r = int(next((self.rank_pattern[k] for k in (layer_name, pbase, pbase.split(".")[-1]) if k in self.rank_pattern), self.rank))
        a = float(next((self.alpha_pattern[k] for k in (layer_name, pbase, pbase.split(".")[-1]) if k in self.alpha_pattern), self.alpha))
        if r < 1 or not math.isfinite(a) or a <= 0.0:
            raise MergeConfigError(f"invalid per-layer rank={r} or alpha={a} on {layer_name!r}")
        return (a / math.sqrt(r)) if self.use_rslora else (a / float(r))

    def read_layer(self, layer_name: str) -> tuple[list[list[float]], list[list[float]]]:
        da, db = self.layer_descs[layer_name]
        fn = read_safetensors_tensor_slice if self.kind == "safetensors" else read_gguf_tensor_slice
        return tensor_to_f64_matrix(fn(self.tensor_file, da, self.data_start)), tensor_to_f64_matrix(fn(self.tensor_file, db, self.data_start))


def _index_adapter_header(path: Path, weight: float) -> AdapterIndex:
    if not (math.isfinite(weight) and weight >= 0.0):
        raise MergeConfigError(f"invalid adapter weight={weight!r}")
    try:
        assert_no_symlink_components(path)
        if path.is_dir():
            if any(ch.is_symlink() or ch.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS for ch in path.iterdir()):
                raise MergeConfigError(f"disallowed symlink or banned file in {path}")
            st_p, cfg_p = path / "adapter_model.safetensors", path / "adapter_config.json"
            st_raw = read_regular_nofollow(st_p, check_hardlink=True); validate_safetensors_bytes(st_raw)
            hdr = parse_safetensors_header_prefix(st_raw, total_size=len(st_raw)); del st_raw
            cfg = loads_strict_ijson(read_regular_nofollow(cfg_p, check_hardlink=True))
            rank, alpha, rsl, r_pat, a_pat = parse_strict_adapter_config(cfg, allow_patterns=True, gate="merge")
            bsha = cfg.get("base_model_sha256")
            if (mp := path / "local_checkpoint_meta.json").exists():
                lm = loads_strict_ijson(read_regular_nofollow(mp, check_hardlink=True))
                if isinstance(lm, dict) and lm.get("base_model_sha256"):
                    if bsha is not None and bsha != lm["base_model_sha256"]:
                        raise MergeConfigError(f"conflicting base_model_sha256 in {path}")
                    bsha = lm["base_model_sha256"]
            kind, tfile, ds, descs = "safetensors", st_p, int(hdr["data_start_offset"]), hdr["tensors"]
        elif path.is_file() and path.suffix.lower() == ".gguf":
            raw = read_regular_nofollow(path, check_hardlink=True); validate_gguf_bytes(raw, require_v3=True)
            hdr = parse_gguf_header(raw, require_v3=True, skip_large_arrays=False, total_size=len(raw)); del raw
            meta, bsha = hdr["metadata"], hdr["metadata"].get("ck.base_model_sha256")
            rv, rsl_v, eav, rav = meta.get("ck.lora.rank", 16), meta.get("ck.lora.use_rslora", False), meta.get("adapter.lora.alpha"), meta.get("ck.lora.raw_alpha")
            if not isinstance(rv, int) or isinstance(rv, bool) or not isinstance(rsl_v, bool) or (eav is not None and (isinstance(eav, bool) or not isinstance(eav, (int, float)))) or (rav is not None and (isinstance(rav, bool) or not isinstance(rav, (int, float)))):
                raise MergeConfigError(f"non-strict GGUF adapter metadata types in {path}")
            rank, rsl = rv, rsl_v
            ea = float(rv if eav is None else eav)
            alpha = float(rav) if rav is not None else (ea / math.sqrt(rank) if rsl else ea)
            r_pat, a_pat, kind, tfile, ds, descs = {}, {}, "gguf", path, int(hdr["data_start_offset"]), hdr["tensors"]
        else:
            raise MergeConfigError(f"adapter path must be a safetensors directory or .gguf file: {path}")
    except (ArtifactValidationError, LoraGateError) as exc:
        raise MergeConfigError(str(exc)) from exc
    if not isinstance(bsha, str) or not _HEX64_RE.match(bsha) or rank < 1 or not math.isfinite(alpha) or alpha <= 0.0 or any(isinstance(v, bool) or v < 1 for v in r_pat.values()) or any(not math.isfinite(v) or v <= 0.0 for v in a_pat.values()):
        raise MergeConfigError(f"missing base_model_sha256 or invalid rank/alpha/patterns in {path}")
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for d in descs:
        dims = d["shape"] if kind == "safetensors" else list(reversed(d["dims"]))
        if len(dims) != 2 or dims[0] <= 0 or dims[1] <= 0:
            raise MergeConfigError(f"non-2D or zero-dim LoRA tensor {d['name']!r}")
        bl, side = canonical_layer_base_from_lora_name(str(d["name"]))
        if side in grouped.setdefault(bl, {}):
            raise MergeConfigError(f"duplicate canonical LoRA layer alias {bl!r}")
        grouped[bl][side] = d
    ld = {}
    for bl, pair in sorted(grouped.items()):
        if set(pair) != {"a", "b"}:
            raise MergeConfigError(f"incomplete LoRA pair for {bl!r}")
        da, db = pair["a"], pair["b"]
        ar, br = (int(da["shape"][0]), int(db["shape"][1])) if kind == "safetensors" else (int(da["dims"][1]), int(db["dims"][0]))
        if ar != br:
            raise MergeConfigError(f"rank mismatch on {bl!r}: A={ar} != B={br}")
        ld[bl] = (da, db)
    return AdapterIndex(canonical_adapter_sha256(kind, tfile, ds, ld), bsha, weight, rank, alpha, rsl, r_pat, a_pat, kind, tfile, ds, ld)


def _compute_layer_delta(indexed: Sequence[AdapterIndex], sorted_w: Sequence[float], lname: str, d_out: int, d_in: int, *, method: str, density: float, drop_rate: float, merge_lambda: float, merge_seed_hex: str) -> list[list[float]]:
    deltas = []
    for ad in indexed:
        if lname not in ad.layer_descs:
            di = [[0.0] * d_in for _ in range(d_out)]
        else:
            ma, mb = ad.read_layer(lname)
            if len(mb) != d_out or len(ma[0]) != d_in:
                raise MergeConfigError(f"shape mismatch on {lname!r}")
            di = contract_lora_delta_f64(mb, ma, ad.scale_for_layer(lname))
        deltas.append(dare_mask_and_rescale_f64(di, drop_rate, merge_seed_hex, ad.adapter_sha256, lname) if method == "dare_ties" else di)
    return reduce_deltas_f64(deltas, sorted_w, method=("ties" if method != "linear" else "linear"), density=density, merge_lambda=merge_lambda)


def _safetensors_base_gguf_kv(base_path: Path, hdr: dict[str, Any]) -> tuple[str, dict[str, tuple[int, Any]]]:
    src: dict[str, Any] = {}
    if isinstance((md := hdr.get("metadata")), dict) and isinstance(md.get("architecture_summary"), str) and isinstance((s := loads_strict_ijson(md["architecture_summary"])), dict):
        src.update(s)
    if (cfg_p := base_path.parent / "config.json").exists() and isinstance((c := loads_strict_ijson(read_regular_nofollow(cfg_p, check_hardlink=True))), dict):
        src.update(c)
    arch, kv = str(src.get("model_type") or src.get("arch") or src.get("general.architecture") or "qwen3").strip().lower(), {}
    for g_suf, keys in (("block_count", ("num_hidden_layers", "num_layers")), ("embedding_length", ("hidden_size",)), ("attention.head_count", ("num_attention_heads", "num_q_heads")), ("attention.head_count_kv", ("num_key_value_heads", "num_kv_heads")), ("attention.key_length", ("head_dim",)), ("feed_forward_length", ("intermediate_size",)), ("context_length", ("max_position_embeddings",)), ("vocab_size", ("vocab_size",)), ("rope.dimension_count", ("head_dim",))):
        for k in keys:
            if isinstance((v := src.get(k)), int) and not isinstance(v, bool) and v > 0:
                kv[f"{arch}.{g_suf}"] = (GGUF_TYPE_UINT32, v); break
    for g_suf, k in (("rope.freq_base", "rope_theta"), ("attention.layer_norm_rms_epsilon", "rms_norm_eps")):
        if not isinstance((v := src.get(k)), bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) > 0.0:
            kv[f"{arch}.{g_suf}"] = (GGUF_TYPE_FLOAT32, float(v))
    if (tok_p := base_path.parent / "tokenizer.json").exists() and isinstance((tobj := loads_strict_ijson(read_regular_nofollow(tok_p, check_hardlink=True))), dict) and isinstance((tmod := tobj.get("model")), dict) and isinstance(tmod.get("vocab"), dict) and tmod["vocab"]:
        kv["tokenizer.ggml.model"] = (GGUF_TYPE_STRING, "gpt2")
        items = [(int(tid), str(tok)) for tok, tid in tmod["vocab"].items() if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0]
        if items:
            toks = [""] * (max(i for i, _ in items) + 1)
            for i, t in items:
                toks[i] = t
            kv["tokenizer.ggml.tokens"] = (GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, toks)); kv.setdefault(f"{arch}.vocab_size", (GGUF_TYPE_UINT32, len(toks)))
        if isinstance(tmod.get("merges"), list):
            kv["tokenizer.ggml.merges"] = (GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [" ".join(m) if isinstance(m, list) else str(m) for m in tmod["merges"] if (isinstance(m, str) and m) or (isinstance(m, list) and len(m) == 2)]))
    return arch, kv


def _stream_merged_model(indexed: Sequence[AdapterIndex], sorted_w: Sequence[float], all_layers: Sequence[str], out_dir: Path, *, base_sha: str, method: str, density: float, drop_rate: float, merge_lambda: float, merge_seed_hex: str, base_gguf_path: Path | None, base_safetensors_path: Path | None, allow_dequant_merge: bool) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    if base_safetensors_path is not None and base_gguf_path is not None and stream_file_digests(base_gguf_path, check_hardlink=True)["sha256"] != base_sha:
        raise MergeConfigError("conflicting dual --base-safetensors and --base-gguf paths")
    base_path = base_safetensors_path if base_safetensors_path is not None else base_gguf_path
    if base_path is None:
        raise MergeConfigError("output_kind='merged-model' requires --base-safetensors or --base-gguf")
    if stream_file_digests(base_path, check_hardlink=True)["sha256"] != base_sha:
        raise MergeConfigError("base weights SHA-256 mismatch against pinned base_model_sha256")
    st_size = base_path.stat().st_size
    prefix = read_regular_nofollow(base_path, max_bytes=min(st_size, 67_108_864), check_hardlink=True)
    reject_banned_magic_and_polyglots(prefix)
    if st_size > 67_108_864 and b"PK\x05\x06" in b"".join(stream_raw_slice(base_path, st_size - min(st_size, 65_557), min(st_size, 65_557))):
        raise ArtifactValidationError("ZIP EOCD polyglot trailer detected in base model")
    is_st = base_safetensors_path is not None
    if is_st:
        hdr = parse_safetensors_header_prefix(prefix, total_size=st_size)
        ds, base_descs = int(hdr["data_start_offset"]), hdr["tensors"]
        gg_arch, base_kv = _safetensors_base_gguf_kv(base_path, hdr)
        by_canon = {hf_to_gguf_base_weight_name(str(d["name"])): d for d in base_descs}
        raw_dts = {str(d["dtype"]) for d in base_descs}
        if not raw_dts <= {"F32", "F16", "BF16", "F64"}:
            raise MergeConfigError(f"unsupported safetensors base dtypes for merged GGUF: {sorted(raw_dts)}")
        dequant_all = not (raw_dts <= {"F32", "F16"} or raw_dts <= {"F32", "BF16"})
        gg_ft = 0 if (dequant_all or raw_dts == {"F32"}) else (1 if raw_dts <= {"F32", "F16"} else 32)
    else:
        hdr = parse_gguf_header(prefix, require_v3=True, skip_large_arrays=False, total_size=st_size)
        ds, base_descs, by_canon = int(hdr["data_start_offset"]), hdr["tensors"], {str(d["name"]): d for d in hdr["tensors"]}
        has_q = any(int(d["ggml_type"]) not in _GGML_TO_ST for d in base_descs)
        if has_q and (not allow_dequant_merge or any(int(d["ggml_type"]) not in _GGML_TO_ST and int(d["ggml_type"]) != 2 for d in base_descs)):
            raise MergeConfigError("quantized GGUF base requires --allow-dequant-merge (Q4_0 + dense tensors only)")
        dequant_all, gg_ft, gg_arch = has_q, (0 if has_q else int(hdr["metadata"].get("general.file_type", 0))), str(hdr["metadata"].get("general.architecture", "qwen3"))
        base_kv = {k: (int(hdr["kv_types"][k]), RawGgufBytes(hdr["kv_raw"][k])) for k in hdr["metadata"] if k not in {"general.alignment", "general.file_type", "general.type", "general.license"}}
    adapted_set, layer_dims = set(all_layers), {}
    for ln in all_layers:
        if ln not in by_canon:
            raise MergeConfigError(f"base model missing adapted target layer {ln!r}")
        bd, fa = by_canon[ln], next(a for a in indexed if ln in a.layer_descs)
        da0, db0 = fa.layer_descs[ln]
        b_shp = tuple(int(x) for x in bd["shape"]) if is_st else tuple(reversed([int(x) for x in bd["dims"]]))
        exp_shp = (int(db0["shape"][0]), int(da0["shape"][1])) if fa.kind == "safetensors" else (int(db0["dims"][1]), int(da0["dims"][0]))
        if b_shp != exp_shp:
            raise MergeConfigError(f"base weight shape {b_shp} != adapter shape {exp_shp} on {ln!r}")
        layer_dims[ln] = exp_shp
    def _merged_bytes(d: dict[str, Any], cname: str, target_dt: str) -> bytes:
        if is_st:
            td = read_safetensors_tensor_slice(base_path, d, ds)
        elif int(d["ggml_type"]) == 2:
            shp = tuple(reversed([int(x) for x in d["dims"]]))
            td = TensorData("F32", shp, dequant_q4_0_bytes(b"".join(stream_raw_slice(base_path, ds + int(d["offset"]), int(d["n_bytes"]))), math.prod(shp)))
        else:
            td = read_gguf_tensor_slice(base_path, d, ds)
        if cname not in adapted_set:
            return td.data if td.dtype == target_dt else tensor_from_floats(tensor_to_f64_list(td), td.shape, target_dt).data
        d_out, d_in = layer_dims[cname]; bm = tensor_to_f64_matrix(td)
        dm = _compute_layer_delta(indexed, sorted_w, cname, d_out, d_in, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex)
        return matrix_to_tensor([[kbn_sum((bm[r][c], dm[r][c])) for c in range(d_in)] for r in range(d_out)], target_dt).data
    gg_specs, gg_items = [], []
    for d in sorted(base_descs, key=lambda x: hf_to_gguf_base_weight_name(str(x["name"])) if is_st else str(x["name"])):
        cn = hf_to_gguf_base_weight_name(str(d["name"])) if is_st else str(d["name"])
        shp = [int(x) for x in d["shape"]] if is_st else list(reversed([int(x) for x in d["dims"]]))
        dt, gt, nb = ("F32", 0, math.prod(shp) * 4) if (dequant_all or (is_st and d["dtype"] not in _ST_TO_GGML)) else ((str(d["dtype"]), _ST_TO_GGML[str(d["dtype"])], int(d["n_bytes"])) if is_st else (_GGML_TO_ST[int(d["ggml_type"])], int(d["ggml_type"]), int(d["n_bytes"])))
        gg_specs.append((cn, list(reversed(shp)), gt, nb)); gg_items.append((cn, d, dt))
    kv_out = {**base_kv, "general.architecture": (GGUF_TYPE_STRING, gg_arch), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, gg_ft), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32), "ck.base_model_sha256": (GGUF_TYPE_STRING, base_sha), "ck.merge_method": (GGUF_TYPE_STRING, method)}
    out_dir.mkdir(parents=True, exist_ok=True); gg_out = out_dir / "model.gguf"
    outputs = {"model.gguf": stream_write_gguf_v3(gg_out, kv_out, gg_specs, ((cn, [_merged_bytes(d, cn, dt)] if (cn in adapted_set or dequant_all or (is_st and dt != str(d["dtype"]))) else stream_raw_slice(base_path, ds + (int(d["begin"]) if is_st else int(d["offset"])), int(d["n_bytes"]))) for cn, d, dt in gg_items), alignment=32)}
    gg_sz = gg_out.stat().st_size
    gg_h = parse_gguf_header(read_regular_nofollow(gg_out, max_bytes=min(gg_sz, 75_497_472)), require_v3=True, skip_large_arrays=True, total_size=gg_sz)
    allowed_gt = GGUF_FILE_TYPE_ALLOWED_TENSORS.get(gg_h["metadata"].get("general.file_type"))
    if allowed_gt is None or any(int(t["ggml_type"]) not in allowed_gt for t in gg_h["tensors"]):
        raise ArtifactValidationError("merged model.gguf tensor types violate general.file_type")
    validate_spdx_expression(str(gg_h["metadata"].get("general.license", "")))
    if is_st:
        sts, mm_out = sorted(base_descs, key=lambda x: str(x["name"])), out_dir / "merged_model.safetensors"
        outputs["merged_model.safetensors"] = stream_write_safetensors(mm_out, [(str(d["name"]), str(d["dtype"]), [int(x) for x in d["shape"]], int(d["n_bytes"])) for d in sts], ((str(d["name"]), str(d["dtype"]), [_merged_bytes(d, hf_to_gguf_base_weight_name(str(d["name"])), str(d["dtype"]))] if hf_to_gguf_base_weight_name(str(d["name"])) in adapted_set else stream_raw_slice(base_path, ds + int(d["begin"]), int(d["n_bytes"]))) for d in sts), metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha, "merge_method": method})
        mm_sz = mm_out.stat().st_size
        parse_safetensors_header_prefix(read_regular_nofollow(mm_out, max_bytes=min(mm_sz, 104_857_608)), total_size=mm_sz)
    return outputs, [{"layer_name": ln, "shape": [layer_dims[ln][0], layer_dims[ln][1]], "svd_algorithm": "none_full_rank", "retained_frobenius_energy_sq": 1.0, "zero_norm": False} for ln in all_layers]


def merge_adapters(adapter_paths: Sequence[Path], out_dir: Path, *, weights: Sequence[float] | None = None, method: str = "dare_ties", out_rank: int | None = None, density: float = 0.5, drop_rate: float = 0.1, merge_lambda: float = 1.0, merge_seed_hex: str = "0" * 64, min_energy: float = MIN_ENERGY_FLOOR, svd_mode: str = "auto", output_kind: str = "adapter", base_gguf_path: Path | None = None, base_safetensors_path: Path | None = None, allow_dequant_merge: bool = False) -> dict[str, Any]:
    min_energy = parse_min_energy(min_energy)
    if method not in {"linear", "ties", "dare_ties"} or output_kind not in {"adapter", "merged-model"} or not adapter_paths or not (math.isfinite(drop_rate) and 0.0 <= drop_rate < 1.0) or not (math.isfinite(density) and 0.0 < density <= 1.0) or not (math.isfinite(merge_lambda) and merge_lambda > 0.0) or not _HEX64_RE.match(merge_seed_hex):
        raise MergeConfigError("invalid merge options, numeric domain, or merge_seed_hex")
    assert_no_symlink_components(out_dir)
    eff_w = [1.0 / len(adapter_paths)] * len(adapter_paths) if weights is None else [float(w) for w in weights]
    if len(eff_w) != len(adapter_paths) or kbn_sum(eff_w) <= 0.0:
        raise MergeConfigError("weights count mismatch or non-positive total weight")
    indexed = [_index_adapter_header(p, w) for p, w in zip(adapter_paths, eff_w)]
    base_sha = indexed[0].base_model_sha256
    if any(a.base_model_sha256 != base_sha for a in indexed[1:]) or len({a.adapter_sha256 for a in indexed}) != len(indexed):
        raise MergeConfigError("base_model_sha256 mismatch or duplicate adapter_sha256")
    indexed.sort(key=lambda a: a.adapter_sha256)
    sorted_w, target_rank, all_layers = [a.weight for a in indexed], (out_rank if out_rank is not None else max(a.rank for a in indexed)), sorted({l for a in indexed for l in a.layer_descs})
    if target_rank < 1 or not all_layers:
        raise MergeConfigError("invalid out_rank or empty adapter layers")
    if output_kind == "merged-model":
        outputs, lreps = _stream_merged_model(indexed, sorted_w, all_layers, out_dir, base_sha=base_sha, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex, base_gguf_path=base_gguf_path, base_safetensors_path=base_safetensors_path, allow_dequant_merge=allow_dequant_merge)
        summary_alg, global_energy = "none_full_rank", 1.0
    else:
        out_st, lreps, le_list, ret_list, used_algs, projs = {}, [], [], [], set(), set()
        for lname in all_layers:
            fa = next(a for a in indexed if lname in a.layer_descs); da0, db0 = fa.layer_descs[lname]
            d_out, d_in = (int(db0["shape"][0]), int(da0["shape"][1])) if fa.kind == "safetensors" else (int(db0["dims"][1]), int(da0["dims"][0]))
            merged = _compute_layer_delta(indexed, sorted_w, lname, d_out, d_in, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex)
            m_abs = max((abs(x) for row in merged for x in row), default=0.0)
            le = (m_abs * m_abs) * kbn_sum((x / m_abs) ** 2 for row in merged for x in row) if m_abs > 0.0 else 0.0
            b_t, a_t, rep = refactor_delta_to_lora_f64(merged, out_rank=target_rank, min_energy=min_energy, merge_seed_hex=merge_seed_hex, layer_name=lname, svd_mode=svd_mode); del merged
            lreps.append(rep); le_list.append(le); ret_list.append(le * float(rep["retained_frobenius_energy_sq"]))
            if rep["svd_algorithm"] != "zero_norm_skip":
                used_algs.add(str(rep["svd_algorithm"]))
            pa, pb = gguf_to_peft_lora_name(f"{lname}.lora_a"), gguf_to_peft_lora_name(f"{lname}.lora_b")
            out_st[pa], out_st[pb] = a_t, b_t; projs.add(pa.split(".")[-3])
        out_dir.mkdir(parents=True, exist_ok=True)
        st_b = write_safetensors(out_st, metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha, "merge_method": method})
        cfg_b = (json.dumps({"peft_type": "LORA", "r": target_rank, "lora_alpha": float(target_rank), "use_rslora": False, "target_modules": sorted(projs), "bias": "none", "base_model_sha256": base_sha}, indent=2, sort_keys=True) + "\n").encode("utf-8")
        atomic_write_bytes(out_dir / "adapter_model.safetensors", st_b); atomic_write_bytes(out_dir / "adapter_config.json", cfg_b)
        export_lora_to_gguf(out_dir, out_dir / "model.gguf", base_gguf_path=base_gguf_path, base_model_sha256=base_sha)
        outputs = {fn: file_digests(raw) for fn, raw in (("adapter_model.safetensors", st_b), ("adapter_config.json", cfg_b), ("model.gguf", read_regular_nofollow(out_dir / "model.gguf")))}
        summary_alg = "hmt_randomized_f64_q2_p16" if "hmt_randomized_f64_q2_p16" in used_algs else "lapack_dgesdd_f64"
        g_den = kbn_sum(le_list); global_energy = 1.0 if g_den == 0.0 else min(1.0, kbn_sum(ret_list) / g_den)
    receipt = {"schema": "common-knowledge.merge.v1", "method": method, "output_kind": output_kind, "base_model_sha256": base_sha, "sorted_adapters": [{"adapter_sha256": a.adapter_sha256, "weight": a.weight, "scaling_mode": "rslora" if a.use_rslora else "standard", "rank": a.rank, "alpha": a.alpha} for a in indexed], "density": float(density), "drop_rate": float(drop_rate), "lambda": float(merge_lambda), "merge_seed_hex": merge_seed_hex, "out_rank": int(target_rank), "min_energy_threshold": float(min_energy), "svd_algorithm": summary_alg, "global_retained_frobenius_energy_sq": global_energy, "layers": lreps, "outputs": outputs}
    _MERGE_VALIDATOR.validate(receipt)
    atomic_write_bytes(out_dir / "merge_manifest.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return receipt
