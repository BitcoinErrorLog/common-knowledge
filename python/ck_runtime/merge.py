# SPDX-License-Identifier: Apache-2.0
"""Clean-room Ring 1 Apache-2.0 streaming full-delta B@A TIES-DARE + single-thread LAPACK/HMT SVD merger (`ck merge`)."""

from __future__ import annotations

import contextlib, errno, hashlib, json, math, os, re, secrets, signal, stat, struct, subprocess, sys, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from ck_runtime import (
    SINGLE_THREAD_BLAS_ENV_VARS,
    _NUMPY_IMPORTED_BEFORE_CK_RUNTIME,
    _PREIMPORT_BLAS_ENV,
    _PREIMPORT_BLAS_MODULES,
)

for _blas_env in SINGLE_THREAD_BLAS_ENV_VARS:
    os.environ[_blas_env] = "1"

import blake3, jsonschema, numpy as np

from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS
from ck_core.jcs import loads_strict_ijson
from ck_core.spdx import evaluate_spdx_no_denied_leaves
from ck_core.validators import ArtifactValidationError, GGUF_FILE_TYPE_ALLOWED_TENSORS, GGUF_FILE_TYPE_PRIMARY_GGML, parse_gguf_header_fd, reject_banned_magic_and_polyglots, validate_gguf_bytes, validate_gguf_fd, validate_safetensors_bytes
from ck_runtime.lora import LoraGateError, export_lora_to_gguf, parse_strict_adapter_config
from ck_runtime.tensor_io import (
    GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32,
    MAX_EAGER_READ_BYTES, RawGgufBytes, TensorData, _DIR_NOFOLLOW_FLAGS, _GGML_TO_ST, _ST_TO_GGML,
    _open_dir_chain_nofollow, _open_regular_at_dir_fd, _open_regular_nofollow, assert_no_symlink_components,
    atomic_write_bytes, canonical_adapter_sha256, canonical_layer_base_from_lora_name, dequant_q4_0_bytes,
    fd_stat_key, file_digests, fsync_dir, gguf_to_peft_lora_name, hf_to_gguf_base_weight_name, parse_gguf_header,
    parse_safetensors_header_prefix, pread_exact, publish_exclusive_at_dir_fd, read_gguf_tensor_slice,
    read_gguf_tensor_slice_fd, read_regular_nofollow, read_safetensors_tensor_slice, read_safetensors_tensor_slice_fd,
    rollback_published_at_dir_fd, stream_fd_digests, stream_fd_raw_slice, stream_file_digests, stream_raw_slice,
    stream_write_gguf_v3, stream_write_safetensors, verify_pinned_fd, write_safetensors,
)

EXIT_CLI_PARSE, EXIT_ENERGY_FLOOR, MIN_ENERGY_FLOOR = 2, 25, 0.95
DEFAULT_QUANTIZE_TIMEOUT_SEC = 1800.0
_HEX64_RE, _INV_2_52, _ROW_BLOCK = re.compile(r"\A[0-9a-f]{64}\Z"), 2.0 ** -52, 512

ALLOWED_QUANTIZE_TYPES: dict[str, frozenset[int]] = {
    "Q4_0": frozenset({2}),
    "Q4_1": frozenset({3}),
    "Q8_0": frozenset({7}),
    "Q5_0": frozenset({8}),
    "Q5_1": frozenset({9}),
    "Q2_K": frozenset({10}),
    "Q3_K_S": frozenset({11}),
    "Q3_K_M": frozenset({12}),
    "Q3_K_L": frozenset({13}),
    "Q4_K": frozenset({14, 15}),
    "Q4_K_S": frozenset({14}),
    "Q4_K_M": frozenset({15}),
    "Q5_K": frozenset({16, 17}),
    "Q5_K_S": frozenset({16}),
    "Q5_K_M": frozenset({17}),
    "Q6_K": frozenset({18}),
    "TQ1_0": frozenset({36}),
    "TQ2_0": frozenset({37}),
}
PURE_QUANTIZE_TYPES: frozenset[str] = frozenset({
    "Q4_0", "Q4_1", "Q8_0", "Q5_0", "Q5_1", "Q6_K", "TQ1_0", "TQ2_0",
})
_TRUSTED_QUANTIZE_BIN_DIRS: tuple[str, ...] = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")
_GGUF_UNQUANT_GGML_TYPES: frozenset[int] = frozenset({0, 1, 28, 30})
MAX_CONFIG_JSON_BYTES = 1_048_576
MAX_TOKENIZER_CONFIG_JSON_BYTES = 1_048_576
MAX_TOKENIZER_JSON_BYTES = 67_108_864
MAX_CHAT_TEMPLATE_BYTES = 65_536
MAX_QUANTIZED_GGUF_OVERHEAD_BYTES = 64 * 1024 * 1024
MAX_QUANTIZED_GGUF_HARD_CAP = 64 * 1024 * 1024 * 1024
_BLK_WEIGHT_RE = re.compile(r"\Ablk\.(\d+)\.(.*)\Z")

MERGE_MANIFEST_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "additionalProperties": False,
    "required": ["schema", "method", "output_kind", "base_model_sha256", "sorted_adapters", "density", "drop_rate", "lambda", "merge_seed_hex", "out_rank", "min_energy_threshold", "svd_algorithm", "global_retained_frobenius_energy_sq", "layers", "outputs"],
    "dependentRequired": {
        "quantize_type": ["unquantized_gguf_sha256", "gguf_sha256", "gguf_blake3"],
        "unquantized_gguf_sha256": ["quantize_type", "gguf_sha256", "gguf_blake3"],
        "gguf_sha256": ["quantize_type", "unquantized_gguf_sha256", "gguf_blake3"],
        "gguf_blake3": ["quantize_type", "unquantized_gguf_sha256", "gguf_sha256"],
    },
    "allOf": [
        {
            "if": {"properties": {"output_kind": {"const": "adapter"}}, "required": ["output_kind"]},
            "then": {
                "not": {
                    "anyOf": [
                        {"required": ["quantize_type"]},
                        {"required": ["unquantized_gguf_sha256"]},
                        {"required": ["gguf_sha256"]},
                        {"required": ["gguf_blake3"]},
                    ]
                }
            },
        },
        {
            "if": {"required": ["quantize_type"]},
            "then": {
                "properties": {
                    "output_kind": {"const": "merged-model"},
                    "outputs": {"required": ["model.gguf"]},
                }
            },
        },
    ],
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
        "quantize_type": {"enum": sorted(ALLOWED_QUANTIZE_TYPES)},
        "unquantized_gguf_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "gguf_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "gguf_blake3": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
    },
}
_MERGE_VALIDATOR = jsonschema.Draft202012Validator(MERGE_MANIFEST_SCHEMA)


def validate_merge_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate merge manifest against Draft 2020-12 schema and cross-field quantization digest invariants."""
    _MERGE_VALIDATOR.validate(manifest)
    if "quantize_type" in manifest:
        if manifest.get("output_kind") != "merged-model":
            raise MergeConfigError("quantization provenance fields require output_kind='merged-model'")
        outputs = manifest.get("outputs")
        if not isinstance(outputs, Mapping) or "model.gguf" not in outputs:
            raise MergeConfigError("quantized merge manifest missing outputs['model.gguf']")
        gg_out = outputs["model.gguf"]
        if manifest.get("gguf_sha256") != gg_out.get("sha256"):
            raise MergeConfigError("merge manifest gguf_sha256 disagrees with outputs['model.gguf']['sha256']")
        if manifest.get("gguf_blake3") != gg_out.get("blake3"):
            raise MergeConfigError("merge manifest gguf_blake3 disagrees with outputs['model.gguf']['blake3']")


class MergeConfigError(RuntimeError, ValueError):
    exit_code: int = EXIT_CLI_PARSE


class EnergyFloorError(ValueError):
    exit_code: int = EXIT_ENERGY_FLOOR


def _load_threadpoolctl() -> Any | None:
    try:
        import threadpoolctl  # type: ignore[import-not-found]
    except ImportError:
        return None
    return threadpoolctl


def _probe_numpy_blas_backend_name() -> str:
    try:
        cfg = np.__config__.show(mode="dicts")
        if isinstance(cfg, dict):
            deps = cfg.get("Build Dependencies")
            if isinstance(deps, dict):
                blas = deps.get("blas")
                if isinstance(blas, dict) and isinstance(blas.get("name"), str):
                    return blas["name"].strip().lower()
    except Exception:
        pass
    return "unknown"


def verify_single_thread_blas(
    *,
    check_preimport: bool = True,
    _threadpoolctl_clamped: bool = False,
) -> dict[str, Any]:
    """Verify deterministic single-thread BLAS env vars, threadpoolctl BLAS pools, and loaded Torch settings."""
    env_snapshot: dict[str, str | None] = {}
    for var in SINGLE_THREAD_BLAS_ENV_VARS:
        val = os.environ.get(var)
        env_snapshot[var] = val
        if val != "1":
            raise MergeConfigError(f"deterministic merge requires {var}=1, got {val!r}")

    backend = _probe_numpy_blas_backend_name()
    tpctl = _load_threadpoolctl()
    tpctl_active = tpctl is not None
    tpctl_proven_single = False
    if tpctl is not None:
        infos = tpctl.threadpool_info()
        bad_pools = [
            f"{p.get('internal_api', p.get('user_api', 'blas'))}={p.get('num_threads')}"
            for p in infos
            if not (
                isinstance(p.get("num_threads"), int)
                and not isinstance(p.get("num_threads"), bool)
                and p.get("num_threads") == 1
            )
        ]
        if bad_pools:
            raise MergeConfigError(f"active BLAS/OpenMP threadpool exceeds 1 thread: {', '.join(bad_pools)}")
        blas_pools = [p for p in infos if p.get("user_api") == "blas"]
        uncontrollable_backend = ("accelerate" in backend) or ("veclib" in backend) or (backend == "unknown")
        backend_matched = True
        for expected_api in ("openblas", "mkl", "blis"):
            if expected_api in backend:
                backend_matched = any(str(p.get("internal_api", "")).lower() == expected_api for p in blas_pools)
                break
        tpctl_proven_single = (not uncontrollable_backend) and bool(blas_pools) and backend_matched

    runtime_probe = "env_pinned_preimport"
    if check_preimport and _NUMPY_IMPORTED_BEFORE_CK_RUNTIME:
        # Any pre-import value != "1" (including unset None) lets a multithreaded BLAS pool initialize before ck_runtime pins env.
        bad_pre = {k: v for k, v in _PREIMPORT_BLAS_ENV.items() if v != "1"}
        if bad_pre:
            if _threadpoolctl_clamped and tpctl_proven_single:
                runtime_probe = "threadpoolctl_clamped"
            elif tpctl_proven_single:
                runtime_probe = "threadpoolctl_verified"
            else:
                mods = ",".join(_PREIMPORT_BLAS_MODULES) or "numpy"
                raise MergeConfigError(
                    f"{mods} was imported before single-thread BLAS pinning with unset/non-1 env {bad_pre!r} "
                    f"and active BLAS threadpool could not be proven == 1 via threadpoolctl (backend={backend}); "
                    "set all 6 BLAS thread env vars to 1 before importing numpy/scipy "
                    "or use deterministic_single_thread_blas() with threadpoolctl on OpenBLAS/MKL/BLIS"
                )

    torch_mod = sys.modules.get("torch")
    torch_threads: int | None = None
    torch_det: bool | None = None
    if torch_mod is not None:
        torch_threads = int(torch_mod.get_num_threads())
        torch_det = bool(torch_mod.are_deterministic_algorithms_enabled())
        if torch_threads != 1:
            raise MergeConfigError(f"deterministic merge requires torch.get_num_threads()==1, got {torch_threads}")
        if not torch_det:
            raise MergeConfigError("deterministic merge requires torch.use_deterministic_algorithms(True)")

    return {
        "env": env_snapshot,
        "threadpoolctl_active": tpctl_active,
        "runtime_blas_probe": runtime_probe,
        "torch_loaded": torch_mod is not None,
        "torch_num_threads": torch_threads,
        "torch_deterministic_algorithms": torch_det,
    }


def enforce_single_thread_blas(
    *,
    check_preimport: bool = True,
    _threadpoolctl_clamped: bool = False,
) -> dict[str, Any]:
    """Enforce and verify single-thread BLAS environment variables and deterministic Torch settings."""
    for var in SINGLE_THREAD_BLAS_ENV_VARS:
        os.environ[var] = "1"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        torch_mod.set_num_threads(1)
        torch_mod.use_deterministic_algorithms(True)
    return verify_single_thread_blas(
        check_preimport=check_preimport,
        _threadpoolctl_clamped=_threadpoolctl_clamped,
    )


@contextlib.contextmanager
def deterministic_single_thread_blas(*, check_preimport: bool = True) -> Iterator[dict[str, Any]]:
    """Context manager enforcing single-thread BLAS/OpenMP/Torch determinism for bit-reproducible merges."""
    tpctl = _load_threadpoolctl()
    with contextlib.ExitStack() as stack:
        clamped = False
        if tpctl is not None:
            stack.enter_context(tpctl.threadpool_limits(limits=1))
            clamped = True
        status = enforce_single_thread_blas(
            check_preimport=check_preimport,
            _threadpoolctl_clamped=clamped,
        )
        yield status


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


def _as_f64_2d(mat: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2:
            raise MergeConfigError(f"expected 2D matrix, got ndim={mat.ndim}")
        return np.ascontiguousarray(mat, dtype=np.float64)
    if not mat:
        return np.empty((0, 0), dtype=np.float64)
    cols = len(mat[0])
    if any(len(row) != cols for row in mat):
        raise MergeConfigError("ragged 2D matrix")
    return np.array(mat, dtype=np.float64, order="C")


def _tensor_to_f64_array(tensor: TensorData) -> np.ndarray:
    if tensor.dtype not in {"F32", "F64", "F16", "BF16"}:
        raise ArtifactValidationError(f"tensor dtype {tensor.dtype!r} is not float")
    if tensor.numel == 0:
        return np.empty(tensor.shape, dtype=np.float64)
    if tensor.dtype == "BF16":
        u32 = np.frombuffer(tensor.data, dtype="<u2").astype(np.uint32) << np.uint32(16)
        arr = u32.view("<f4").reshape(tensor.shape).astype(np.float64)
    else:
        dt_map = {"F32": "<f4", "F64": "<f8", "F16": "<f2"}
        arr = np.frombuffer(tensor.data, dtype=dt_map[tensor.dtype]).reshape(tensor.shape).astype(np.float64, copy=(tensor.dtype == "F64"))
    if not np.all(np.isfinite(arr)):
        raise ArtifactValidationError("non-finite float decoded from tensor")
    return arr


def _array_to_tensor(arr: np.ndarray, dtype: str = "F32") -> TensorData:
    f64 = np.ascontiguousarray(arr, dtype=np.float64)
    if dtype not in {"F32", "F64", "F16", "BF16"} or not np.all(np.isfinite(f64)):
        raise ArtifactValidationError(f"invalid float tensor shape={f64.shape!r} dtype={dtype!r}")
    if f64.size == 0:
        return TensorData(dtype, tuple(int(d) for d in f64.shape), b"")
    if dtype == "BF16":
        f32 = f64.astype("<f4")
        if not np.all(np.isfinite(f32)):
            raise ArtifactValidationError("non-finite BF16 value")
        bits = f32.view("<u4")
        u16 = ((bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ArtifactValidationError("non-finite BF16 value after rounding")
        return TensorData("BF16", tuple(int(d) for d in f64.shape), u16.tobytes())
    dt_map = {"F32": "<f4", "F64": "<f8", "F16": "<f2"}
    out = f64.astype(dt_map[dtype])
    if not np.all(np.isfinite(out)):
        raise ArtifactValidationError(f"non-finite {dtype} value after cast")
    return TensorData(dtype, tuple(int(d) for d in f64.shape), out.tobytes())


def _kbn_step_np(total: np.ndarray, comp: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = total + x
    ge = np.abs(total) >= np.abs(x)
    comp += np.where(ge, (total - t) + x, (x - t) + total)
    return t, comp


def _generate_hmt_omega_np(d_in: int, l_cols: int, merge_seed_hex: str, layer_name: str) -> np.ndarray:
    if not _HEX64_RE.match(merge_seed_hex) or d_in < 1 or l_cols < 1:
        raise MergeConfigError(f"invalid HMT Omega parameters: d_in={d_in}, l_cols={l_cols}")
    pairs = (l_cols + 1) // 2
    stream = blake3.blake3(b"common-knowledge-svd-v1\x00" + merge_seed_hex.encode() + b"\x00" + layer_name.encode()).digest(length=d_in * pairs * 16)
    words = np.frombuffer(stream, dtype="<u8").reshape((d_in, pairs, 2))
    u1 = ((words[:, :, 0] >> np.uint64(12)).astype(np.float64) + 0.5) * _INV_2_52
    u2 = ((words[:, :, 1] >> np.uint64(12)).astype(np.float64) + 0.5) * _INV_2_52
    r = np.sqrt(-2.0 * np.log(u1))
    ang = (2.0 * math.pi) * u2
    omega = np.empty((d_in, l_cols), dtype=np.float64)
    omega[:, 0::2] = r * np.cos(ang)
    if l_cols > 1:
        omega[:, 1::2] = (r * np.sin(ang))[:, : l_cols // 2]
    return omega


def generate_hmt_omega(d_in: int, l_cols: int, merge_seed_hex: str, layer_name: str) -> list[list[float]]:
    return _generate_hmt_omega_np(d_in, l_cols, merge_seed_hex, layer_name).tolist()


def _dare_mask_and_rescale_np(delta: np.ndarray, drop_rate: float, merge_seed_hex: str, adapter_sha256: str, layer_name: str) -> np.ndarray:
    if not (math.isfinite(drop_rate) and 0.0 <= drop_rate < 1.0) or not _HEX64_RE.match(merge_seed_hex) or not _HEX64_RE.match(adapter_sha256):
        raise MergeConfigError(f"invalid DARE parameters: drop_rate={drop_rate!r}")
    if delta.size == 0 or drop_rate == 0.0:
        return delta.copy()
    thresh = math.ceil(drop_rate * 4_294_967_296)
    if thresh >= 4_294_967_296:
        return np.zeros_like(delta)
    raw = blake3.blake3(b"common-knowledge-dare-v1\x00" + merge_seed_hex.encode() + b"\x00" + adapter_sha256.encode() + b"\x00" + layer_name.encode()).digest(length=4 * delta.size)
    words = np.frombuffer(raw, dtype="<u4").reshape(delta.shape)
    u_thresh, inv_k = np.uint32(thresh), 1.0 / (1.0 - drop_rate)
    out = np.empty_like(delta)
    for r0 in range(0, delta.shape[0], _ROW_BLOCK):
        r1 = min(delta.shape[0], r0 + _ROW_BLOCK)
        out[r0:r1] = np.where(words[r0:r1] >= u_thresh, delta[r0:r1] * inv_k, 0.0)
    return out


def dare_mask_and_rescale_f64(delta: Sequence[Sequence[float]] | np.ndarray, drop_rate: float, merge_seed_hex: str, adapter_sha256: str, layer_name: str) -> list[list[float]]:
    return _dare_mask_and_rescale_np(_as_f64_2d(delta), drop_rate, merge_seed_hex, adapter_sha256, layer_name).tolist()


def _ties_trim_np(delta: np.ndarray, density: float) -> np.ndarray:
    if not (math.isfinite(density) and 0.0 < density <= 1.0):
        raise MergeConfigError(f"density must be in (0.0, 1.0], got {density!r}")
    if delta.size == 0 or density == 1.0:
        return delta.copy()
    flat = delta.reshape(-1)
    if not np.any(flat != 0.0):
        return np.zeros_like(delta)
    k = max(1, math.floor(density * flat.size))
    if k >= flat.size:
        return delta.copy()
    abs_flat = np.abs(flat)
    cutoff = float(-np.partition(-abs_flat, k - 1)[k - 1])
    gt = abs_flat > cutoff
    rem = k - int(np.count_nonzero(gt))
    out_flat = np.zeros(flat.size, dtype=np.float64)
    out_flat[gt] = flat[gt]
    if rem > 0:
        tie_idx = np.flatnonzero(abs_flat == cutoff)[:rem]
        out_flat[tie_idx] = flat[tie_idx]
    return out_flat.reshape(delta.shape)


def ties_trim_f64(delta: Sequence[Sequence[float]] | np.ndarray, density: float) -> list[list[float]]:
    return _ties_trim_np(_as_f64_2d(delta), density).tolist()


def _kbn_accum_scalar_chunks(total: float, comp: float, arr: np.ndarray) -> tuple[float, float]:
    flat = np.ascontiguousarray(arr, dtype=np.float64).reshape(-1)
    for off in range(0, flat.size, 65_536):
        for x in flat[off : off + 65_536].tolist():
            t = total + x
            comp += ((total - t) + x) if abs(total) >= abs(x) else ((x - t) + total)
            total = t
    return total, comp


def _kbn_sum_1d_f64(arr: np.ndarray) -> float:
    tot, comp = _kbn_accum_scalar_chunks(0.0, 0.0, arr)
    return tot + comp


def _kbn_sum_axis0(mat: np.ndarray) -> np.ndarray:
    rows, cols = mat.shape
    total = np.zeros(cols, dtype=np.float64)
    comp = np.zeros(cols, dtype=np.float64)
    for i in range(rows):
        total, comp = _kbn_step_np(total, comp, mat[i])
    return total + comp


def _kbn_matmul_f64(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    m, k_dim = lhs.shape
    if rhs.shape[0] != k_dim:
        raise MergeConfigError(f"matmul shape mismatch: {k_dim} != {rhs.shape[0]}")
    n = rhs.shape[1]
    out = np.empty((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return out
    blk = max(1, min(m, (512 * 1024) // max(1, n)))
    for r0 in range(0, m, blk):
        r1 = min(m, r0 + blk)
        total = np.zeros((r1 - r0, n), dtype=np.float64)
        comp = np.zeros((r1 - r0, n), dtype=np.float64)
        for k in range(k_dim):
            total, comp = _kbn_step_np(total, comp, lhs[r0:r1, k : k + 1] * rhs[k : k + 1, :])
        out[r0:r1] = total + comp
    return out


def _contract_lora_delta_np(mat_b: np.ndarray, mat_a: np.ndarray, scale: float) -> np.ndarray:
    if mat_a.shape[0] != mat_b.shape[1]:
        raise MergeConfigError(f"LoRA rank mismatch: B has {mat_b.shape[1]}, A has {mat_a.shape[0]}")
    out = _kbn_matmul_f64(mat_b, mat_a)
    if scale != 1.0:
        out *= float(scale)
    return out


def contract_lora_delta_f64(mat_b: Sequence[Sequence[float]] | np.ndarray, mat_a: Sequence[Sequence[float]] | np.ndarray, scale: float) -> list[list[float]]:
    return _contract_lora_delta_np(_as_f64_2d(mat_b), _as_f64_2d(mat_a), scale).tolist()


def _reduce_deltas_np(deltas: Sequence[np.ndarray], weights: Sequence[float], *, method: str, density: float = 1.0, merge_lambda: float = 1.0, pre_trimmed: bool = False) -> np.ndarray:
    if method not in {"linear", "ties"} or not deltas or len(weights) != len(deltas):
        raise MergeConfigError(f"invalid reduction method={method!r} or mismatched weights")
    d_out, d_in = deltas[0].shape
    if any(d.shape != (d_out, d_in) for d in deltas[1:]):
        raise MergeConfigError("delta shape mismatch during reduction")
    out = np.empty((d_out, d_in), dtype=np.float64)
    if d_out == 0 or d_in == 0:
        return out
    wf = [float(w) for w in weights]
    if method == "linear":
        for r0 in range(0, d_out, _ROW_BLOCK):
            r1 = min(d_out, r0 + _ROW_BLOCK)
            total = np.zeros((r1 - r0, d_in), dtype=np.float64)
            comp = np.zeros((r1 - r0, d_in), dtype=np.float64)
            for w, d in zip(wf, deltas):
                total, comp = _kbn_step_np(total, comp, w * d[r0:r1])
            out[r0:r1] = total + comp
        return out
    tr = deltas if pre_trimmed else [_ties_trim_np(d, density) for d in deltas]
    lam = float(merge_lambda)
    for r0 in range(0, d_out, _ROW_BLOCK):
        r1 = min(d_out, r0 + _ROW_BLOCK)
        blk_shp = (r1 - r0, d_in)
        m_tot, m_comp = np.zeros(blk_shp, dtype=np.float64), np.zeros(blk_shp, dtype=np.float64)
        for w, d in zip(wf, tr):
            m_tot, m_comp = _kbn_step_np(m_tot, m_comp, w * d[r0:r1])
        mass = m_tot + m_comp
        sgn = np.where(mass > 0.0, 1.0, np.where(mass < 0.0, -1.0, 0.0))
        n_tot, n_comp = np.zeros(blk_shp, dtype=np.float64), np.zeros(blk_shp, dtype=np.float64)
        d_tot, d_comp = np.zeros(blk_shp, dtype=np.float64), np.zeros(blk_shp, dtype=np.float64)
        for w, d in zip(wf, tr):
            sl = d[r0:r1]
            act = (mass != 0.0) & (sl != 0.0) & (np.where(sl > 0.0, 1.0, -1.0) == sgn)
            n_tot, n_comp = _kbn_step_np(n_tot, n_comp, np.where(act, w * sl, 0.0))
            d_tot, d_comp = _kbn_step_np(d_tot, d_comp, np.where(act, w, 0.0))
        den = d_tot + d_comp
        num = n_tot + n_comp
        out[r0:r1] = np.where(den != 0.0, lam * (num / np.where(den != 0.0, den, 1.0)), 0.0)
    return out


def reduce_deltas_f64(deltas: Sequence[Sequence[Sequence[float]]] | Sequence[np.ndarray], weights: Sequence[float], *, method: str, density: float = 1.0, merge_lambda: float = 1.0) -> list[list[float]]:
    return _reduce_deltas_np([_as_f64_2d(d) for d in deltas], weights, method=method, density=density, merge_lambda=merge_lambda).tolist()


def _transpose(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[mat[r][c] for r in range(len(mat))] for c in range(len(mat[0]))] if mat else []


def kbn_matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    return _kbn_matmul_f64(_as_f64_2d(a), _as_f64_2d(b)).tolist()


def _householder_qr_q_np(mat: np.ndarray) -> np.ndarray:
    m, n = mat.shape
    k_dim = min(m, n)
    if k_dim == 0:
        return np.empty((m, 0), dtype=np.float64)
    r_mat = mat.astype(np.float64, copy=True)
    vs: list[tuple[int, np.ndarray | None, float]] = []
    for k in range(k_dim):
        col = r_mat[k:, k]
        norm = math.sqrt(_kbn_sum_1d_f64(col * col))
        if norm == 0.0:
            vs.append((k, None, 0.0)); continue
        v = col.copy()
        v[0] -= (-norm if r_mat[k, k] >= 0.0 else norm)
        v_sq = _kbn_sum_1d_f64(v * v)
        beta = (2.0 / v_sq) if v_sq != 0.0 else 0.0
        vs.append((k, v, beta))
        if beta:
            sc = beta * _kbn_sum_axis0(v[:, np.newaxis] * r_mat[k:, k:])
            r_mat[k:, k:] -= v[:, np.newaxis] * sc[np.newaxis, :]
    q_mat = np.eye(m, k_dim, dtype=np.float64)
    for k, v, beta in reversed(vs):
        if beta and v is not None:
            sc = beta * _kbn_sum_axis0(v[:, np.newaxis] * q_mat[k:, k:])
            q_mat[k:, k:] -= v[:, np.newaxis] * sc[np.newaxis, :]
    return q_mat


def householder_qr_q(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    arr = _as_f64_2d(mat)
    return [] if arr.size == 0 else _householder_qr_q_np(arr).tolist()


def _exact_svd_lapack_np(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with deterministic_single_thread_blas():
        return np.linalg.svd(np.ascontiguousarray(mat, dtype=np.float64), full_matrices=False)


def exact_svd_lapack_f64(mat: Sequence[Sequence[float]] | np.ndarray) -> tuple[list[list[float]], list[float], list[list[float]]]:
    u_np, s_np, vh_np = _exact_svd_lapack_np(_as_f64_2d(mat))
    return u_np.tolist(), [float(x) for x in s_np.tolist()], vh_np.tolist()


def _hmt_randomized_svd_np(mat: np.ndarray, r_out: int, merge_seed_hex: str, layer_name: str, *, q: int = 2, p: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with deterministic_single_thread_blas():
        omega = _generate_hmt_omega_np(mat.shape[1], r_out + p, merge_seed_hex, layer_name)
        mat_t = np.ascontiguousarray(mat.T)
        q_mat = _householder_qr_q_np(_kbn_matmul_f64(mat, omega))
        for _ in range(q):
            q_mat = _householder_qr_q_np(_kbn_matmul_f64(mat, _householder_qr_q_np(_kbn_matmul_f64(mat_t, q_mat))))
        u_b, s_vals, vh = _exact_svd_lapack_np(_kbn_matmul_f64(np.ascontiguousarray(q_mat.T), mat))
        return _kbn_matmul_f64(q_mat, u_b), s_vals, vh


def hmt_randomized_svd_f64(mat: Sequence[Sequence[float]] | np.ndarray, r_out: int, merge_seed_hex: str, layer_name: str, *, q: int = 2, p: int = 16) -> tuple[list[list[float]], list[float], list[list[float]]]:
    u_np, s_np, vh_np = _hmt_randomized_svd_np(_as_f64_2d(mat), r_out, merge_seed_hex, layer_name, q=q, p=p)
    return u_np.tolist(), [float(x) for x in s_np.tolist()], vh_np.tolist()


def _canonicalize_svd_signs_np(u_mat: np.ndarray, vh_mat: np.ndarray, k: int) -> None:
    for j in range(min(k, vh_mat.shape[0])):
        if u_mat[int(np.argmax(np.abs(u_mat[:, j]))), j] < 0.0:
            u_mat[:, j] = -u_mat[:, j]
            vh_mat[j, :] = -vh_mat[j, :]


def canonicalize_svd_signs(u_mat: list[list[float]], vh_mat: list[list[float]], k: int) -> None:
    m, n = len(u_mat), (len(vh_mat[0]) if vh_mat else 0)
    for j in range(min(k, len(vh_mat))):
        if u_mat[max(range(m), key=lambda r: (abs(u_mat[r][j]), -r))][j] < 0.0:
            for r in range(m):
                u_mat[r][j] = -u_mat[r][j]
            for c in range(n):
                vh_mat[j][c] = -vh_mat[j][c]


def _kbn_frobenius_sq_f64(arr: np.ndarray, *, divisor: float | None = None) -> float:
    tot, comp = 0.0, 0.0
    for r0 in range(0, arr.shape[0], _ROW_BLOCK):
        blk = arr[r0 : min(arr.shape[0], r0 + _ROW_BLOCK)]
        if divisor is not None:
            blk = blk / divisor
        tot, comp = _kbn_accum_scalar_chunks(tot, comp, blk * blk)
    return tot + comp


def refactor_delta_to_lora_f64(delta: Sequence[Sequence[float]] | np.ndarray, *, out_rank: int, min_energy: float, merge_seed_hex: str, layer_name: str, svd_mode: str = "auto") -> tuple[TensorData, TensorData, dict[str, Any]]:
    with deterministic_single_thread_blas():
        return _refactor_delta_to_lora_f64_inner(delta, out_rank=out_rank, min_energy=min_energy, merge_seed_hex=merge_seed_hex, layer_name=layer_name, svd_mode=svd_mode)


def _refactor_delta_to_lora_f64_inner(delta: Sequence[Sequence[float]] | np.ndarray, *, out_rank: int, min_energy: float, merge_seed_hex: str, layer_name: str, svd_mode: str = "auto") -> tuple[TensorData, TensorData, dict[str, Any]]:
    min_energy = parse_min_energy(min_energy)
    if out_rank < 1:
        raise MergeConfigError(f"out_rank must be >= 1, got {out_rank}")
    delta_arr = _as_f64_2d(delta)
    d_out, d_in = delta_arr.shape
    if not np.all(np.isfinite(delta_arr)):
        raise MergeConfigError(f"non-finite value in merged delta for {layer_name!r}")
    max_abs = float(np.max(np.abs(delta_arr))) if delta_arr.size else 0.0
    if max_abs == 0.0:
        return TensorData("F32", (d_out, out_rank), bytes(d_out * out_rank * 4)), TensorData("F32", (out_rank, d_in), bytes(out_rank * d_in * 4)), {"layer_name": layer_name, "shape": [d_out, d_in], "svd_algorithm": "zero_norm_skip", "retained_frobenius_energy_sq": 1.0, "zero_norm": True}
    inv_s = 1.0 / max_abs
    use_mul = math.isfinite(inv_s)
    scaled = (delta_arr * inv_s) if use_mul else (delta_arr / max_abs)
    s_tot = _kbn_frobenius_sq_f64(scaled)
    if not math.isfinite(s_tot) or s_tot <= 0.0:
        raise EnergyFloorError(f"invalid scaled norm on {layer_name!r}")
    if svd_mode == "hmt" or (svd_mode == "auto" and min(d_out, d_in) > 4096):
        u_m, s_sc, vh_m = _hmt_randomized_svd_np(scaled, out_rank, merge_seed_hex, layer_name, q=2, p=16)
        alg = "hmt_randomized_f64_q2_p16"
    elif svd_mode in {"auto", "lapack", "exact"}:
        u_m, s_sc, vh_m = _exact_svd_lapack_np(scaled)
        alg = "lapack_dgesdd_f64"
    else:
        raise MergeConfigError(f"unsupported svd_mode {svd_mode!r}")
    del scaled
    eff_k = min(out_rank, int(s_sc.shape[0]))
    _canonicalize_svd_signs_np(u_m, vh_m, eff_k)
    f64_ratio = kbn_sum((s_sc[:eff_k] * s_sc[:eff_k]).tolist()) / s_tot
    if not math.isfinite(f64_ratio) or f64_ratio < min_energy:
        raise EnergyFloorError(f"layer {layer_name!r} f64 retained={f64_ratio:.6f} < {min_energy:.6f}")
    b_out = np.zeros((d_out, out_rank), dtype=np.float64)
    a_out = np.zeros((out_rank, d_in), dtype=np.float64)
    rs = np.sqrt(np.maximum(0.0, s_sc[:eff_k] * max_abs))
    b_out[:, :eff_k] = u_m[:, :eff_k] * rs[np.newaxis, :]
    a_out[:eff_k, :] = rs[:, np.newaxis] * vh_m[:eff_k, :]
    b_t, a_t = _array_to_tensor(b_out, "F32"), _array_to_tensor(a_out, "F32")
    bf, af = _tensor_to_f64_array(b_t), _tensor_to_f64_array(a_t)
    err_tot, err_comp = 0.0, 0.0
    for r0 in range(0, d_out, _ROW_BLOCK):
        r1 = min(d_out, r0 + _ROW_BLOCK)
        diff = _kbn_matmul_f64(bf[r0:r1], af) - delta_arr[r0:r1]
        diff = (diff * inv_s) if use_mul else (diff / max_abs)
        err_tot, err_comp = _kbn_accum_scalar_chunks(err_tot, err_comp, diff * diff)
    f32_ratio = 1.0 - ((err_tot + err_comp) / s_tot)
    if not math.isfinite(f32_ratio) or f32_ratio < min_energy:
        raise EnergyFloorError(f"layer {layer_name!r} post-F32 retained={f32_ratio:.6f} < {min_energy:.6f}")
    return b_t, a_t, {"layer_name": layer_name, "shape": [d_out, d_in], "svd_algorithm": alg, "retained_frobenius_energy_sq": min(1.0, max(0.0, f32_ratio)), "zero_norm": False}


@dataclass
class AdapterIndex:
    adapter_sha256: str; base_model_sha256: str; weight: float; rank: int; alpha: float; use_rslora: bool
    rank_pattern: dict[str, int]; alpha_pattern: dict[str, float]; kind: str; tensor_file: Path; data_start: int
    layer_descs: dict[str, tuple[dict[str, Any], dict[str, Any]]]
    fd: int = -1; st0: os.stat_result | None = None; file_sha256: str = ""

    def close(self) -> None:
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            with contextlib.suppress(OSError):
                os.close(fd)

    def scale_for_layer(self, layer_name: str) -> float:
        pbase = gguf_to_peft_lora_name(f"{layer_name}.lora_a").rsplit(".lora_A.weight", 1)[0]
        r = int(next((self.rank_pattern[k] for k in (layer_name, pbase, pbase.split(".")[-1]) if k in self.rank_pattern), self.rank))
        a = float(next((self.alpha_pattern[k] for k in (layer_name, pbase, pbase.split(".")[-1]) if k in self.alpha_pattern), self.alpha))
        if r < 1 or not math.isfinite(a) or a <= 0.0:
            raise MergeConfigError(f"invalid per-layer rank={r} or alpha={a} on {layer_name!r}")
        return (a / math.sqrt(r)) if self.use_rslora else (a / float(r))

    def read_layer_np(self, layer_name: str) -> tuple[np.ndarray, np.ndarray]:
        da, db = self.layer_descs[layer_name]
        if self.fd >= 0:
            rfn = read_safetensors_tensor_slice_fd if self.kind == "safetensors" else read_gguf_tensor_slice_fd
            return _tensor_to_f64_array(rfn(self.fd, da, self.data_start)), _tensor_to_f64_array(rfn(self.fd, db, self.data_start))
        fn = read_safetensors_tensor_slice if self.kind == "safetensors" else read_gguf_tensor_slice
        return _tensor_to_f64_array(fn(self.tensor_file, da, self.data_start)), _tensor_to_f64_array(fn(self.tensor_file, db, self.data_start))

    def read_layer(self, layer_name: str) -> tuple[list[list[float]], list[list[float]]]:
        ma, mb = self.read_layer_np(layer_name)
        return ma.tolist(), mb.tolist()


def _index_adapter_header(path: Path, weight: float) -> AdapterIndex:
    if not (math.isfinite(weight) and weight >= 0.0):
        raise MergeConfigError(f"invalid adapter weight={weight!r}")
    fd = -1
    try:
        assert_no_symlink_components(path)
        if path.is_dir():
            if any(ch.is_symlink() or ch.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS for ch in path.iterdir()):
                raise MergeConfigError(f"disallowed symlink or banned file in {path}")
            st_p, cfg_p = path / "adapter_model.safetensors", path / "adapter_config.json"
            fd = _open_regular_nofollow(st_p, check_hardlink=True, max_bytes=MAX_EAGER_READ_BYTES)
            st0 = os.fstat(fd)
            st_raw = pread_exact(fd, 0, st0.st_size, label=st_p.name)
            file_sha = hashlib.sha256(st_raw).hexdigest()
            validate_safetensors_bytes(st_raw)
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
            fd = _open_regular_nofollow(path, check_hardlink=True, max_bytes=MAX_EAGER_READ_BYTES)
            st0 = os.fstat(fd)
            raw = pread_exact(fd, 0, st0.st_size, label=path.name)
            file_sha = hashlib.sha256(raw).hexdigest()
            validate_gguf_bytes(raw, require_v3=True)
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
        ad_sha = canonical_adapter_sha256(kind, tfile, ds, ld, fd=fd)
        verify_pinned_fd(fd, st0, path=tfile, expected_sha256=file_sha, check_hardlink=True, label=f"adapter {tfile.name}")
        out_idx, fd = AdapterIndex(ad_sha, bsha, weight, rank, alpha, rsl, r_pat, a_pat, kind, tfile, ds, ld, fd, st0, file_sha), -1
        return out_idx
    except (ArtifactValidationError, LoraGateError) as exc:
        raise MergeConfigError(str(exc)) from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _compute_layer_delta_np(indexed: Sequence[AdapterIndex], sorted_w: Sequence[float], lname: str, d_out: int, d_in: int, *, method: str, density: float, drop_rate: float, merge_lambda: float, merge_seed_hex: str) -> np.ndarray:
    if method == "linear":
        total = np.zeros((d_out, d_in), dtype=np.float64)
        comp = np.zeros((d_out, d_in), dtype=np.float64)
        for ad, w in zip(indexed, sorted_w):
            if lname not in ad.layer_descs:
                continue
            ma, mb = ad.read_layer_np(lname)
            if mb.shape[0] != d_out or ma.shape[1] != d_in:
                raise MergeConfigError(f"shape mismatch on {lname!r}")
            di = _contract_lora_delta_np(mb, ma, ad.scale_for_layer(lname))
            wf = float(w)
            for r0 in range(0, d_out, _ROW_BLOCK):
                r1 = min(d_out, r0 + _ROW_BLOCK)
                total[r0:r1], comp[r0:r1] = _kbn_step_np(total[r0:r1], comp[r0:r1], wf * di[r0:r1])
            del di
        return total + comp
    deltas = []
    for ad in indexed:
        if lname not in ad.layer_descs:
            di = np.zeros((d_out, d_in), dtype=np.float64)
        else:
            ma, mb = ad.read_layer_np(lname)
            if mb.shape[0] != d_out or ma.shape[1] != d_in:
                raise MergeConfigError(f"shape mismatch on {lname!r}")
            di = _contract_lora_delta_np(mb, ma, ad.scale_for_layer(lname))
        if method == "dare_ties":
            di = _dare_mask_and_rescale_np(di, drop_rate, merge_seed_hex, ad.adapter_sha256, lname)
        deltas.append(_ties_trim_np(di, density))
    return _reduce_deltas_np(deltas, sorted_w, method="ties", density=density, merge_lambda=merge_lambda, pre_trimmed=True)


def _read_bounded_json_object(path: Path, *, max_bytes: int, label: str) -> dict[str, Any]:
    raw = read_regular_nofollow(path, max_bytes=max_bytes, reject_if_exceeds=True, check_hardlink=True)
    try:
        parsed = loads_strict_ijson(raw)
    except Exception as exc:
        raise ArtifactValidationError(f"invalid JSON in {label} ({path}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise ArtifactValidationError(f"{label} ({path}) must be a JSON object")
    return parsed


def _extract_embedding_vocab_rows(hdr: Mapping[str, Any]) -> int | None:
    tensors = hdr.get("tensors")
    if not isinstance(tensors, list):
        return None
    for d in tensors:
        if not isinstance(d, Mapping) or "name" not in d:
            continue
        if hf_to_gguf_base_weight_name(str(d["name"])) == "token_embd.weight":
            shp = d.get("shape")
            if not isinstance(shp, list) or len(shp) != 2 or not isinstance(shp[0], int) or isinstance(shp[0], bool) or shp[0] <= 0:
                raise ArtifactValidationError(f"invalid token_embd.weight shape {shp!r}")
            return int(shp[0])
    return None


_MAX_GGUF_VOCAB_SIZE = 1_048_576
_MAX_UINT32 = 0xFFFF_FFFF


def _parse_token_id(raw: Any, *, label: str, vocab_bound: int | None) -> int | None:
    if raw is None:
        return None
    if type(raw) is int:
        items = [raw]
    elif isinstance(raw, list) and raw and all(type(x) is int for x in raw):
        items = raw
    else:
        raise ArtifactValidationError(f"invalid {label}: expected non-negative int or non-empty int list, got {raw!r}")
    for x in items:
        if x < 0 or x > _MAX_UINT32:
            raise ArtifactValidationError(f"{label} token id {x} outside UINT32 range [0, {_MAX_UINT32}]")
        if vocab_bound is not None and x >= vocab_bound:
            raise ArtifactValidationError(f"{label} token id {x} out of range for vocab_size {vocab_bound}")
    return items[0]


def _safetensors_base_gguf_kv(base_path: Path, hdr: dict[str, Any]) -> tuple[str, dict[str, tuple[int, Any]]]:
    src: dict[str, Any] = {}
    if isinstance((md := hdr.get("metadata")), dict) and isinstance(md.get("architecture_summary"), str) and isinstance((s := loads_strict_ijson(md["architecture_summary"])), dict):
        src.update(s)
    cfg_p = base_path.parent / "config.json"
    if os.path.lexists(cfg_p):
        src.update(_read_bounded_json_object(cfg_p, max_bytes=MAX_CONFIG_JSON_BYTES, label="config.json"))
    arch_raw: str | None = None
    for ak in ("model_type", "arch", "general.architecture"):
        if (av := src.get(ak)) is not None:
            if not isinstance(av, str) or not av.strip() or "\x00" in av or len(av) > 128:
                raise ArtifactValidationError(f"invalid config {ak}: {av!r}")
            arch_raw = arch_raw or av.strip().lower()
    arch, kv = (arch_raw or "qwen3"), {}
    uint32_groups = (
        ("block_count", ("num_hidden_layers", "num_layers")), ("embedding_length", ("hidden_size",)),
        ("attention.head_count", ("num_attention_heads", "num_q_heads")), ("attention.head_count_kv", ("num_key_value_heads", "num_kv_heads")),
        ("attention.key_length", ("head_dim",)), ("attention.value_length", ("head_dim",)),
        ("feed_forward_length", ("intermediate_size",)), ("context_length", ("max_position_embeddings",)),
        ("vocab_size", ("vocab_size",)), ("rope.dimension_count", ("head_dim",)),
    )
    for g_suf, keys in uint32_groups:
        chosen_u32: int | None = None
        for k in keys:
            if (v := src.get(k)) is not None:
                if type(v) is not int or not (1 <= v <= _MAX_UINT32):
                    raise ArtifactValidationError(f"invalid config {k}: expected int in [1, {_MAX_UINT32}], got {v!r}")
                if chosen_u32 is None:
                    chosen_u32 = v
        if chosen_u32 is not None:
            kv[f"{arch}.{g_suf}"] = (GGUF_TYPE_UINT32, chosen_u32)
    for g_suf, k in (("rope.freq_base", "rope_theta"), ("attention.layer_norm_rms_epsilon", "rms_norm_eps")):
        if (v := src.get(k)) is not None:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(fv := float(v)) and fv > 0.0):
                raise ArtifactValidationError(f"invalid config {k}: expected finite positive float, got {v!r}")
            try:
                f32 = struct.unpack("<f", struct.pack("<f", fv))[0]
            except OverflowError as exc:
                raise ArtifactValidationError(f"config {k} {v!r} overflows IEEE-754 float32") from exc
            if not (math.isfinite(f32) and f32 > 0.0):
                raise ArtifactValidationError(f"config {k} {v!r} is not finite positive IEEE-754 float32")
            kv[f"{arch}.{g_suf}"] = (GGUF_TYPE_FLOAT32, f32)

    emb_rows = _extract_embedding_vocab_rows(hdr)
    cfg_vocab = int(src["vocab_size"]) if src.get("vocab_size") is not None else None
    if cfg_vocab is not None and emb_rows is not None and cfg_vocab != emb_rows:
        raise ArtifactValidationError(f"config vocab_size {cfg_vocab} does not match embedding row count {emb_rows}")
    declared_vocab = cfg_vocab if cfg_vocab is not None else emb_rows
    if declared_vocab is not None and declared_vocab > _MAX_GGUF_VOCAB_SIZE:
        raise ArtifactValidationError(f"tokenizer vocab_size {declared_vocab} exceeds GGUF array cap {_MAX_GGUF_VOCAB_SIZE}")

    # Always read and validate tokenizer_config.json when present, even if tokenizer.json is absent.
    tok_cfg: dict[str, Any] = {}
    tcfg_p = base_path.parent / "tokenizer_config.json"
    if os.path.lexists(tcfg_p):
        tok_cfg = _read_bounded_json_object(tcfg_p, max_bytes=MAX_TOKENIZER_CONFIG_JSON_BYTES, label="tokenizer_config.json")
    add_bos_val = tok_cfg.get("add_bos_token")
    if add_bos_val is not None and not isinstance(add_bos_val, bool):
        raise ArtifactValidationError(f"tokenizer_config.json add_bos_token must be a strict boolean, got {add_bos_val!r}")
    chat_tpl = tok_cfg.get("chat_template")
    if chat_tpl is not None:
        if not isinstance(chat_tpl, str):
            raise ArtifactValidationError("tokenizer_config.json chat_template must be a string")
        if "\x00" in chat_tpl:
            raise ArtifactValidationError("tokenizer_config.json chat_template contains NUL byte")
        if len(chat_tpl.encode("utf-8")) > MAX_CHAT_TEMPLATE_BYTES:
            raise ArtifactValidationError(f"tokenizer_config.json chat_template exceeds {MAX_CHAT_TEMPLATE_BYTES} UTF-8 bytes")

    tok_p = base_path.parent / "tokenizer.json"
    has_tok = os.path.lexists(tok_p)
    n_vocab_loaded: int | None = None
    if has_tok:
        tobj = _read_bounded_json_object(tok_p, max_bytes=MAX_TOKENIZER_JSON_BYTES, label="tokenizer.json")
        tmod = tobj.get("model")
        if not isinstance(tmod, dict):
            raise ArtifactValidationError("tokenizer.json missing required JSON object 'model'")
        raw_vocab = tmod.get("vocab")
        if not isinstance(raw_vocab, dict) or not raw_vocab or len(raw_vocab) > _MAX_GGUF_VOCAB_SIZE:
            raise ArtifactValidationError(f"tokenizer.json model.vocab must be a non-empty JSON object (<= {_MAX_GGUF_VOCAB_SIZE} entries)")
        kv["tokenizer.ggml.model"] = (GGUF_TYPE_STRING, "gpt2")
        if arch in {"qwen2", "qwen3"}:
            kv["tokenizer.ggml.pre"] = (GGUF_TYPE_STRING, "qwen2")
        vocab_by_id: dict[int, str] = {}
        for tok, tid in raw_vocab.items():
            if not isinstance(tok, str) or type(tid) is not int or tid < 0:
                raise ArtifactValidationError(f"malformed tokenizer.model.vocab entry ({tok!r}: {tid!r})")
            if tid in vocab_by_id:
                raise ArtifactValidationError(f"duplicate token id {tid} in tokenizer.model.vocab")
            vocab_by_id[tid] = tok

        added_items: list[tuple[int, str, bool]] = []
        seen_added_ids: set[int] = set()
        if (added_raw := tobj.get("added_tokens")) is not None:
            if not isinstance(added_raw, list):
                raise ArtifactValidationError("tokenizer.json added_tokens must be a JSON array")
            for idx, entry in enumerate(added_raw):
                if not isinstance(entry, dict):
                    raise ArtifactValidationError(f"added_tokens[{idx}] must be a JSON object")
                tid, content, special = entry.get("id"), entry.get("content"), entry.get("special", False)
                if type(tid) is not int or tid < 0:
                    raise ArtifactValidationError(f"added_tokens[{idx}].id must be a non-negative int, got {tid!r}")
                if not isinstance(content, str) or not content:
                    raise ArtifactValidationError(f"added_tokens[{idx}].content must be a non-empty string")
                if not isinstance(special, bool):
                    raise ArtifactValidationError(f"added_tokens[{idx}].special must be a strict boolean, got {special!r}")
                if tid in seen_added_ids:
                    raise ArtifactValidationError(f"duplicate added_tokens id {tid}")
                if tid in vocab_by_id and vocab_by_id[tid] != content:
                    raise ArtifactValidationError(f"added_tokens id {tid} content {content!r} conflicts with vocab token {vocab_by_id[tid]!r}")
                seen_added_ids.add(tid); added_items.append((tid, content, special))

        max_id = max([*vocab_by_id.keys(), *(i for i, _, _ in added_items)])
        if max_id >= _MAX_GGUF_VOCAB_SIZE:
            raise ArtifactValidationError(f"tokenizer vocab_size {max_id + 1} exceeds GGUF array cap {_MAX_GGUF_VOCAB_SIZE}")
        if declared_vocab is not None and max_id >= declared_vocab:
            raise ArtifactValidationError(f"tokenizer token id {max_id} out of range for vocab_size {declared_vocab}")
        n_vocab = declared_vocab if declared_vocab is not None else max_id + 1
        n_vocab_loaded = n_vocab
        toks, ttypes = [f"[PAD{i}]" for i in range(n_vocab)], [5] * n_vocab
        for i, t in vocab_by_id.items():
            toks[i], ttypes[i] = t, 1
        for i, t, is_special in added_items:
            # GGUF token types: 3 = CONTROL (special), 4 = USER_DEFINED (non-special added tokens).
            toks[i], ttypes[i] = t, (3 if is_special else 4)
        kv["tokenizer.ggml.tokens"] = (GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, toks))
        kv["tokenizer.ggml.token_type"] = (GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ttypes))
        kv[f"{arch}.vocab_size"] = (GGUF_TYPE_UINT32, n_vocab)

        if (raw_merges := tmod.get("merges")) is not None:
            if not isinstance(raw_merges, list) or len(raw_merges) > _MAX_GGUF_VOCAB_SIZE:
                raise ArtifactValidationError(f"tokenizer.json model.merges must be a JSON array (<= {_MAX_GGUF_VOCAB_SIZE} entries)")
            clean_merges: list[str] = []
            for idx, m in enumerate(raw_merges):
                if isinstance(m, str) and m and "\x00" not in m:
                    clean_merges.append(m)
                elif isinstance(m, list) and len(m) == 2 and all(isinstance(p, str) and p and "\x00" not in p for p in m):
                    clean_merges.append(f"{m[0]} {m[1]}")
                else:
                    raise ArtifactValidationError(f"malformed tokenizer.json model.merges[{idx}]: {m!r}")
            kv["tokenizer.ggml.merges"] = (GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, clean_merges))

        if add_bos_val is not None:
            kv["tokenizer.ggml.add_bos_token"] = (GGUF_TYPE_BOOL, add_bos_val)
        elif arch in {"qwen2", "qwen3"}:
            kv["tokenizer.ggml.add_bos_token"] = (GGUF_TYPE_BOOL, False)
        if chat_tpl:
            kv["tokenizer.chat_template"] = (GGUF_TYPE_STRING, chat_tpl)

    vocab_bound = n_vocab_loaded if n_vocab_loaded is not None else declared_vocab
    for g_key, c_key in (("tokenizer.ggml.bos_token_id", "bos_token_id"), ("tokenizer.ggml.eos_token_id", "eos_token_id"), ("tokenizer.ggml.padding_token_id", "pad_token_id")):
        cfg_val = _parse_token_id(src.get(c_key), label=f"config.{c_key}", vocab_bound=vocab_bound)
        tcfg_val = _parse_token_id(tok_cfg.get(c_key), label=f"tokenizer_config.{c_key}", vocab_bound=vocab_bound)
        chosen = cfg_val if cfg_val is not None else tcfg_val
        if has_tok and chosen is not None:
            kv[g_key] = (GGUF_TYPE_UINT32, chosen)
    return arch, kv


def validate_quantize_type(quantize_type: str) -> str:
    if not isinstance(quantize_type, str) or quantize_type not in ALLOWED_QUANTIZE_TYPES:
        raise MergeConfigError(
            f"unsupported --quantize-type {quantize_type!r}; allowed: {', '.join(sorted(ALLOWED_QUANTIZE_TYPES))}"
        )
    return quantize_type


def _verify_executable_regular_file(candidate: Path) -> str:
    try:
        st = os.lstat(candidate)
    except OSError as exc:
        raise MergeConfigError(f"llama-quantize binary not accessible: {candidate}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode) or not os.access(candidate, os.X_OK):
        raise MergeConfigError(f"llama-quantize binary must be an executable regular file: {candidate}")
    if (st.st_mode & stat.S_IWOTH) != 0:
        raise MergeConfigError(f"refusing world-writable llama-quantize binary: {candidate}")
    try:
        pst = os.lstat(candidate.parent)
        if (pst.st_mode & stat.S_IWOTH) != 0 and (pst.st_mode & stat.S_ISVTX) == 0:
            raise MergeConfigError(f"refusing llama-quantize binary in world-writable directory: {candidate.parent}")
    except OSError as exc:
        raise MergeConfigError(f"llama-quantize parent directory not accessible: {candidate.parent}: {exc}") from exc
    return str(candidate)


_TRUSTED_RESOLVED_BIN_PREFIXES: tuple[str, ...] = ("/opt/homebrew/", "/usr/local/", "/usr/bin/", "/usr/lib/", "/bin/")


def _search_trusted_quantize_dirs(name: str) -> str:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise MergeConfigError(f"invalid bare quantizer command name: {name!r}")
    for d in _TRUSTED_QUANTIZE_BIN_DIRS:
        cand = Path(d) / name
        if os.path.lexists(cand):
            try:
                resolved = cand.resolve(strict=True)
            except OSError as exc:
                raise MergeConfigError(f"cannot resolve {cand}: {exc}") from exc
            if not any(str(resolved).startswith(pref) for pref in _TRUSTED_RESOLVED_BIN_PREFIXES):
                raise MergeConfigError(f"resolved quantizer binary escapes trusted system prefixes: {resolved}")
            return _verify_executable_regular_file(resolved)
    raise MergeConfigError(
        f"{name!r} binary not found in trusted system directories ({', '.join(_TRUSTED_QUANTIZE_BIN_DIRS)}); pass --llama-quantize-bin"
    )


def _resolve_llama_quantize_bin(llama_quantize_bin: Path | str | None) -> str:
    if llama_quantize_bin is None:
        return _search_trusted_quantize_dirs("llama-quantize")
    if not isinstance(llama_quantize_bin, (str, Path)):
        raise MergeConfigError("--llama-quantize-bin must be a path or command name")
    raw = os.fspath(llama_quantize_bin)
    if not raw or not raw.strip() or raw.startswith("-") or "\x00" in raw or "\n" in raw or "\r" in raw:
        raise MergeConfigError(f"invalid --llama-quantize-bin value: {raw!r}")
    has_sep = (os.sep in raw) or (bool(os.altsep) and os.altsep in raw) or raw.startswith(".")
    if has_sep:
        p = Path(raw)
        assert_no_symlink_components(p, check_leaf_hardlink=False)
        try:
            resolved = p.resolve(strict=True)
        except OSError as exc:
            raise MergeConfigError(f"llama-quantize binary not accessible: {p}: {exc}") from exc
        assert_no_symlink_components(resolved, check_leaf_hardlink=False)
        return _verify_executable_regular_file(resolved)
    return _search_trusted_quantize_dirs(raw)


def _assert_no_existing_targets(dir_fd: int, names: Sequence[str], out_dir: Path) -> None:
    for leaf in names:
        try:
            os.lstat(leaf, dir_fd=dir_fd)
        except FileNotFoundError:
            continue
        raise ArtifactValidationError(f"refusing to overwrite existing output target {leaf!r} in {out_dir}")


def _sanitized_quantize_env(home_dir: Path, tmp_dir: Path) -> dict[str, str]:
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "HOME": str(home_dir), "TMPDIR": str(tmp_dir), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "DO_NOT_TRACK": "1"}
    for k in SINGLE_THREAD_BLAS_ENV_VARS:
        env[k] = "1"
    return env


def _canonical_gguf_dims(dims: Sequence[int]) -> tuple[int, ...]:
    out = [int(x) for x in dims]
    while len(out) > 1 and out[-1] == 1:
        out.pop()
    return tuple(out)


def _llama_weight_order_key(name: str) -> tuple[int, int, str]:
    m = _BLK_WEIGHT_RE.match(name)
    if m:
        return (1, int(m.group(1)), m.group(2))
    return (0, -1, name)


def _validate_quantized_equivalence_and_types(u_hdr: Mapping[str, Any], q_hdr: Mapping[str, Any], *, quantize_type: str, q_file_type: int) -> None:
    if q_hdr["metadata"].get("general.type") != "model":
        raise ArtifactValidationError(f"quantized GGUF general.type must be 'model', got {q_hdr['metadata'].get('general.type')!r}")
    evaluate_spdx_no_denied_leaves(str(q_hdr["metadata"].get("general.license", "")), category="first_party")
    q_kv_types, u_kv_types = q_hdr["kv_types"], u_hdr["kv_types"]
    q_kv_sha, u_kv_sha, q_kv_raw, u_kv_raw = q_hdr.get("kv_sha256"), u_hdr.get("kv_sha256"), q_hdr.get("kv_raw"), u_hdr.get("kv_raw")
    if q_kv_types.get("general.file_type") != GGUF_TYPE_UINT32:
        raise ArtifactValidationError("quantized GGUF general.file_type must have GGUF type UINT32")
    if "general.quantization_version" in q_kv_types:
        qv = q_hdr["metadata"].get("general.quantization_version")
        if q_kv_types["general.quantization_version"] != GGUF_TYPE_UINT32 or not isinstance(qv, int) or isinstance(qv, bool) or not (1 <= qv <= 1024):
            raise ArtifactValidationError(f"invalid quantized GGUF general.quantization_version: {qv!r}")
    mutable_keys = {"general.file_type", "general.quantization_version"}
    u_inv, q_inv = set(u_kv_types) - mutable_keys, set(q_kv_types) - mutable_keys
    if q_inv != u_inv:
        raise ArtifactValidationError(f"quantized GGUF metadata key set diverged from input (missing={sorted(u_inv - q_inv)}, extra={sorted(q_inv - u_inv)})")
    for k in sorted(u_inv):
        u_dig = u_kv_sha[k] if u_kv_sha is not None else hashlib.sha256(u_kv_raw[k]).digest()
        q_dig = q_kv_sha[k] if q_kv_sha is not None else hashlib.sha256(q_kv_raw[k]).digest()
        if q_kv_types[k] != u_kv_types[k] or q_dig != u_dig:
            raise ArtifactValidationError(f"quantized GGUF mutated invariant metadata key {k!r}")
    u_tensors, q_tensors = u_hdr["tensors"], q_hdr["tensors"]
    if len(q_tensors) != len(u_tensors):
        raise ArtifactValidationError(f"quantized GGUF tensor count {len(q_tensors)} != unquantized {len(u_tensors)}")
    u_names, q_names = [str(t["name"]) for t in u_tensors], [str(t["name"]) for t in q_tensors]
    if set(q_names) != set(u_names):
        raise ArtifactValidationError("quantized GGUF tensor names diverged from unquantized input")
    if q_names != u_names and q_names != sorted(u_names, key=_llama_weight_order_key):
        raise ArtifactValidationError("quantized GGUF tensor ordering diverged from input/llama-quantize canonical order")
    u_by_name, primary_ggml = {str(t["name"]): t for t in u_tensors}, GGUF_FILE_TYPE_PRIMARY_GGML[q_file_type]
    allowed_quant_2d, is_pure = GGUF_FILE_TYPE_ALLOWED_TENSORS[q_file_type] - _GGUF_UNQUANT_GGML_TYPES, (quantize_type in PURE_QUANTIZE_TYPES)
    for qt in q_tensors:
        name = str(qt["name"])
        u_dims, q_dims = [int(x) for x in u_by_name[name]["dims"]], [int(x) for x in qt["dims"]]
        prefix_len = min(len(u_dims), len(q_dims))
        if _canonical_gguf_dims(q_dims) != _canonical_gguf_dims(u_dims) or math.prod(q_dims) != math.prod(u_dims) or q_dims[:prefix_len] != u_dims[:prefix_len]:
            raise ArtifactValidationError(f"quantized GGUF tensor {name!r} dims {q_dims} diverged from input dims {u_dims}")
        gt = int(qt["ggml_type"])
        if len(u_dims) >= 2:
            if is_pure and gt != primary_ggml:
                raise ArtifactValidationError(f"pure --quantize-type {quantize_type} requires ggml_type={primary_ggml} on 2D+ weight {name!r}, got {gt}")
            if not is_pure and gt not in allowed_quant_2d:
                raise ArtifactValidationError(f"--quantize-type {quantize_type} requires quantized ggml_type in {sorted(allowed_quant_2d)} on 2D+ weight {name!r}, got {gt}")
        elif gt not in (frozenset({0, 1, 30}) | {primary_ggml}):
            raise ArtifactValidationError(f"unexpected ggml_type={gt} on 1D tensor {name!r} for --quantize-type {quantize_type}")


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = len(view)
    written = 0
    while written < total:
        step = min(8 * 1024 * 1024, total - written)
        n = os.write(fd, view[written : written + step])
        if n <= 0:
            raise OSError("short write while publishing quantized GGUF")
        written += n


def _checked_remove_tree_nofollow(
    root: Path,
    *,
    parent_dir_fd: int | None = None,
    leaf_name: str | None = None,
    expected_id: tuple[int, int] | None = None,
) -> None:
    if parent_dir_fd is not None:
        if not leaf_name or "/" in leaf_name or "\\" in leaf_name or leaf_name in {".", ".."}:
            raise ArtifactValidationError(f"invalid cleanup leaf name: {leaf_name!r}")
        pfd, own_pfd, name = parent_dir_fd, False, leaf_name
    else:
        abs_root = Path(os.path.abspath(root))
        if abs_root == abs_root.parent:
            raise ArtifactValidationError(f"refusing to remove root directory {abs_root}")
        pfd, own_pfd, name = _open_dir_chain_nofollow(abs_root.parent), True, abs_root.name

    try:
        st_root = os.lstat(name, dir_fd=pfd)
        if expected_id is not None and (st_root.st_dev, st_root.st_ino) != expected_id:
            raise ArtifactValidationError(f"staging directory identity changed before cleanup: {root}")
        if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
            os.unlink(name, dir_fd=pfd)
            return
        root_fd = os.open(name, _DIR_NOFOLLOW_FLAGS, dir_fd=pfd)
        try:
            rfst = os.fstat(root_fd)
            if not stat.S_ISDIR(rfst.st_mode) or (rfst.st_dev, rfst.st_ino) != (st_root.st_dev, st_root.st_ino):
                raise ArtifactValidationError(f"staging directory identity changed on open: {root}")
            root_it = iter(os.listdir(root_fd))
        except BaseException:
            os.close(root_fd)
            raise
        stack: list[tuple[int, tuple[int, int], int, str, Iterator[str]]] = [
            (root_fd, (rfst.st_dev, rfst.st_ino), pfd, name, root_it)
        ]
        try:
            while stack:
                cur_fd, cur_id, par_fd, cur_name, it = stack[-1]
                entry = next(it, None)
                if entry is None:
                    stack.pop()
                    os.close(cur_fd)
                    st_chk = os.lstat(cur_name, dir_fd=par_fd)
                    if not stat.S_ISDIR(st_chk.st_mode) or (st_chk.st_dev, st_chk.st_ino) != cur_id:
                        raise ArtifactValidationError(f"directory identity changed before rmdir: {cur_name!r}")
                    os.rmdir(cur_name, dir_fd=par_fd)
                    continue
                st = os.lstat(entry, dir_fd=cur_fd)
                if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                    sub_fd = os.open(entry, _DIR_NOFOLLOW_FLAGS, dir_fd=cur_fd)
                    try:
                        sfst = os.fstat(sub_fd)
                        if not stat.S_ISDIR(sfst.st_mode) or (sfst.st_dev, sfst.st_ino) != (st.st_dev, st.st_ino):
                            raise ArtifactValidationError(f"subdirectory identity changed during cleanup: {entry!r}")
                        sub_it = iter(os.listdir(sub_fd))
                    except BaseException:
                        os.close(sub_fd)
                        raise
                    stack.append((sub_fd, (sfst.st_dev, sfst.st_ino), cur_fd, entry, sub_it))
                else:
                    os.unlink(entry, dir_fd=cur_fd)
        finally:
            while stack:
                rem_fd = stack.pop()[0]
                with contextlib.suppress(OSError):
                    os.close(rem_fd)
    finally:
        if own_pfd:
            with contextlib.suppress(OSError):
                os.close(pfd)


def _kill_and_reap_process_group(proc: subprocess.Popen[Any], pgid: int) -> str | None:
    deadline = time.monotonic() + 2.0
    while True:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            break
        except PermissionError:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            break
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=0.05)
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    try:
        proc.wait(timeout=5.0)
        return None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"failed to reap llama-quantize process group {pgid} (pid={proc.pid}): {exc}"


def _quantize_merged_gguf(unquant_path: Path, final_gguf_path: Path, work_dir: Path, *, work_fd: int, out_dir_fd: int, u_hdr: Mapping[str, Any], unquant_size: int, quantize_type: str, quantize_bin: str, timeout_sec: float, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    work_dir_abs, unquant_abs, leaf_name = work_dir.resolve(strict=True), unquant_path.resolve(strict=True), final_gguf_path.name
    if not leaf_name or "/" in leaf_name or "\\" in leaf_name or leaf_name in {".", ".."}:
        raise ArtifactValidationError(f"invalid publication leaf name {leaf_name!r}")
    _assert_no_existing_targets(out_dir_fd, (leaf_name,), final_gguf_path.parent)
    quant_tmp, run_dir = work_dir_abs / "quantized.gguf", work_dir_abs / "run"
    os.mkdir("run", 0o700, dir_fd=work_fd)
    run_fd = os.open("run", _DIR_NOFOLLOW_FLAGS, dir_fd=work_fd)
    try:
        if not stat.S_ISDIR(os.fstat(run_fd).st_mode):
            raise ArtifactValidationError("quantizer run directory is not a directory")
        os.mkdir("home", 0o700, dir_fd=run_fd); os.mkdir("tmp", 0o700, dir_fd=run_fd)
    finally:
        os.close(run_fd)
    for arg_path in (quantize_bin, str(unquant_abs), str(quant_tmp)):
        if not arg_path.startswith("/") or arg_path.startswith("-"):
            raise MergeConfigError(f"non-canonical quantizer path rejected: {arg_path!r}")

    cmd = [quantize_bin, *(["--pure"] if quantize_type in PURE_QUANTIZE_TYPES else []), str(unquant_abs), str(quant_tmp), quantize_type]
    try:
        proc = subprocess.Popen(cmd, shell=False, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=_sanitized_quantize_env(run_dir / "home", run_dir / "tmp"), cwd=str(run_dir), start_new_session=True, close_fds=True)
    except OSError as exc:
        raise MergeConfigError(f"failed to execute llama-quantize: {exc}") from exc

    pgid, timed_out, rc, primary_proc_err, reap_err = proc.pid, False, None, None, None
    try:
        try:
            rc = proc.wait(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            timed_out = True
    except BaseException as exc:
        primary_proc_err = exc
        raise
    finally:
        reap_err = _kill_and_reap_process_group(proc, pgid)
        if reap_err is not None and primary_proc_err is not None:
            primary_proc_err.add_note(reap_err)
    if timed_out:
        err = MergeConfigError(f"llama-quantize timed out after {timeout_sec}s")
        if reap_err is not None:
            err.add_note(reap_err)
        raise err
    if rc != 0:
        err = MergeConfigError(f"llama-quantize exited with code {rc}")
        if reap_err is not None:
            err.add_note(reap_err)
        raise err
    if reap_err is not None:
        raise ArtifactValidationError(reap_err)

    max_quant_bytes = min(unquant_size + MAX_QUANTIZED_GGUF_OVERHEAD_BYTES, MAX_QUANTIZED_GGUF_HARD_CAP)
    expected_fts = ALLOWED_QUANTIZE_TYPES[quantize_type]
    tmp_name = f".{leaf_name}.{secrets.token_hex(12)}.tmp"
    src_fd = tmp_fd = -1
    created_tmp = False
    try:
        # 1) Open child output via anchored work_fd (no symlink/FIFO/hardlink).
        src_fd, src_st0 = _open_regular_at_dir_fd(work_fd, "quantized.gguf", max_bytes=max_quant_bytes, check_hardlink=True)
        if src_st0.st_size <= 0:
            raise ArtifactValidationError("quantized GGUF output is empty")
        # 2) Zero-copy fast preflight on src_fd before writing destination blocks.
        pre = parse_gguf_header_fd(src_fd, total_size=src_st0.st_size, require_v3=True)
        if pre["file_type"] not in expected_fts:
            raise ArtifactValidationError(f"quantized GGUF general.file_type={pre['file_type']} does not match requested --quantize-type {quantize_type} (expected {sorted(expected_fts)})")
        _validate_quantized_equivalence_and_types(u_hdr, pre["header"], quantize_type=quantize_type, q_file_type=int(pre["file_type"]))
        # 3) Stream-copy src_fd -> parent-owned 0o600 tmp_fd under out_dir_fd.
        tmp_fd = os.open(tmp_name, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=out_dir_fd)
        created_tmp = True
        os.lseek(src_fd, 0, os.SEEK_SET)
        c_sha, c_b3, copied = hashlib.sha256(), blake3.blake3(), 0
        while copied < src_st0.st_size:
            ch = os.read(src_fd, min(1_048_576, src_st0.st_size - copied))
            if not ch:
                raise ArtifactValidationError("concurrent truncation while copying quantized.gguf")
            _write_all_fd(tmp_fd, ch); c_sha.update(ch); c_b3.update(ch); copied += len(ch)
        src_st1 = os.fstat(src_fd)
        if os.read(src_fd, 1) != b"" or fd_stat_key(src_st1) != fd_stat_key(src_st0):
            raise ArtifactValidationError("concurrent modification detected on quantized.gguf during copy")
        os.close(src_fd); src_fd = -1
        copy_sha256, copy_blake3 = c_sha.hexdigest(), c_b3.hexdigest()
        # 4) Authoritative single-pass streaming validation & hashing on parent-owned tmp_fd.
        tmp_st0 = os.fstat(tmp_fd)
        if not stat.S_ISREG(tmp_st0.st_mode) or tmp_st0.st_nlink != 1 or tmp_st0.st_size != copied:
            raise ArtifactValidationError("staging temp file identity invalid before validation")
        val = validate_gguf_fd(tmp_fd, total_size=copied, require_v3=True, hash_digests=True, collect_header=True)
        if val["sha256"] != copy_sha256 or val["blake3"] != copy_blake3:
            raise ArtifactValidationError("quantized GGUF digest diverged between stream-copy and validation pass")
        if val["file_type"] not in expected_fts:
            raise ArtifactValidationError(f"quantized GGUF general.file_type={val['file_type']} does not match requested --quantize-type {quantize_type} (expected {sorted(expected_fts)})")
        _validate_quantized_equivalence_and_types(u_hdr, val["header"], quantize_type=quantize_type, q_file_type=int(val["file_type"]))
        if fd_stat_key(os.fstat(tmp_fd)) != fd_stat_key(tmp_st0):
            raise ArtifactValidationError("concurrent modification detected on staging temp file during validation")
        os.fsync(tmp_fd); pub_st = os.fstat(tmp_fd); os.close(tmp_fd); tmp_fd = -1
        if pre_publish_check is not None:
            pre_publish_check()
        # 5) Exclusive non-clobbering link publish via out_dir_fd + identity-checked rollback.
        created_tmp = False
        publish_exclusive_at_dir_fd(out_dir_fd, tmp_name, leaf_name, pub_st, published=published)
        return {"byte_length": copied, "sha256": val["sha256"], "blake3": val["blake3"]}
    except BaseException as exc:
        for fd_c in (tmp_fd, src_fd):
            if fd_c >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd_c)
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=out_dir_fd)
            except OSError as rb_exc:
                exc.add_note(f"rollback unlink of {tmp_name!r} failed: {rb_exc}")
        raise


def _stream_merged_model(indexed: Sequence[AdapterIndex], sorted_w: Sequence[float], all_layers: Sequence[str], out_dir: Path, *, base_sha: str, method: str, density: float, drop_rate: float, merge_lambda: float, merge_seed_hex: str, base_gguf_path: Path | None, base_safetensors_path: Path | None, allow_dequant_merge: bool, quantize_type: str | None = None, llama_quantize_bin: Path | str | None = None, quantize_timeout_sec: float = DEFAULT_QUANTIZE_TIMEOUT_SEC, published: list[tuple[str, int, int]] | None = None) -> tuple[int, dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    if base_safetensors_path is not None and base_gguf_path is not None and stream_file_digests(base_gguf_path, check_hardlink=True)["sha256"] != base_sha:
        raise MergeConfigError("conflicting dual --base-safetensors and --base-gguf paths")
    base_path = base_safetensors_path if base_safetensors_path is not None else base_gguf_path
    if base_path is None:
        raise MergeConfigError("output_kind='merged-model' requires --base-safetensors or --base-gguf")
    resolved_qbin: str | None = None
    if quantize_type is not None:
        quantize_type = validate_quantize_type(quantize_type)
        resolved_qbin = _resolve_llama_quantize_bin(llama_quantize_bin)
    is_st = base_safetensors_path is not None
    base_fd = _open_regular_nofollow(base_path, check_hardlink=True)
    try:
        base_st0 = os.fstat(base_fd)
        st_size = base_st0.st_size
        if stream_fd_digests(base_fd)["sha256"] != base_sha:
            raise MergeConfigError("base weights SHA-256 mismatch against pinned base_model_sha256")
        if fd_stat_key(os.fstat(base_fd)) != fd_stat_key(base_st0):
            raise ArtifactValidationError("concurrent modification detected on pinned base model fd")
        prefix = pread_exact(base_fd, 0, min(st_size, 67_108_864), label="base model prefix")
        reject_banned_magic_and_polyglots(prefix)
        if st_size > 67_108_864 and b"PK\x05\x06" in pread_exact(base_fd, st_size - min(st_size, 65_557), min(st_size, 65_557), label="base model tail"):
            raise ArtifactValidationError("ZIP EOCD polyglot trailer detected in base model")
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

        def _verify_all_inputs() -> None:
            verify_pinned_fd(base_fd, base_st0, path=base_path, expected_sha256=base_sha, check_hardlink=True, label="base model")
            for ad in indexed:
                if ad.fd >= 0 and ad.st0 is not None:
                    verify_pinned_fd(ad.fd, ad.st0, path=ad.tensor_file, expected_sha256=ad.file_sha256, check_hardlink=True, label=f"adapter {ad.tensor_file.name}")

        def _merged_bytes(d: dict[str, Any], cname: str, target_dt: str) -> bytes:
            if is_st:
                td = read_safetensors_tensor_slice_fd(base_fd, d, ds)
            elif int(d["ggml_type"]) == 2:
                shp = tuple(reversed([int(x) for x in d["dims"]]))
                td = TensorData("F32", shp, dequant_q4_0_bytes(pread_exact(base_fd, ds + int(d["offset"]), int(d["n_bytes"]), label=cname), math.prod(shp)))
            else:
                td = read_gguf_tensor_slice_fd(base_fd, d, ds)
            if cname not in adapted_set:
                return td.data if td.dtype == target_dt else _array_to_tensor(_tensor_to_f64_array(td), target_dt).data
            d_out, d_in = layer_dims[cname]; bm = _tensor_to_f64_array(td)
            dm = _compute_layer_delta_np(indexed, sorted_w, cname, d_out, d_in, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex)
            return _array_to_tensor(bm + dm, target_dt).data

        gg_specs, gg_items = [], []
        for d in sorted(base_descs, key=lambda x: hf_to_gguf_base_weight_name(str(x["name"])) if is_st else str(x["name"])):
            cn = hf_to_gguf_base_weight_name(str(d["name"])) if is_st else str(d["name"])
            shp = [int(x) for x in d["shape"]] if is_st else list(reversed([int(x) for x in d["dims"]]))
            force_f32_1d = is_st and len(shp) == 1 and str(d["dtype"]) in {"F16", "BF16"}
            dt, gt, nb = ("F32", 0, math.prod(shp) * 4) if (dequant_all or force_f32_1d or (is_st and d["dtype"] not in _ST_TO_GGML)) else ((str(d["dtype"]), _ST_TO_GGML[str(d["dtype"])], int(d["n_bytes"])) if is_st else (_GGML_TO_ST[int(d["ggml_type"])], int(d["ggml_type"]), int(d["n_bytes"])))
            gg_specs.append((cn, list(reversed(shp)), gt, nb)); gg_items.append((cn, d, dt))
        kv_out = {**base_kv, "general.architecture": (GGUF_TYPE_STRING, gg_arch), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, gg_ft), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32), "ck.base_model_sha256": (GGUF_TYPE_STRING, base_sha), "ck.merge_method": (GGUF_TYPE_STRING, method)}
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir_abs = out_dir.resolve(strict=True)
        gg_out = out_dir_abs / "model.gguf"
        assert_no_symlink_components(gg_out, check_leaf_hardlink=True)
        planned = ("model.gguf", "merge_manifest.json") + (("merged_model.safetensors",) if is_st else ())
        out_dir_fd = _open_dir_chain_nofollow(out_dir_abs)
        quant_meta: dict[str, Any] | None = None
        pub_log = published if published is not None else []
        try:
            _assert_no_existing_targets(out_dir_fd, planned, out_dir_abs)
            gg_stream = ((cn, [_merged_bytes(d, cn, dt)] if (cn in adapted_set or dequant_all or (is_st and dt != str(d["dtype"]))) else stream_fd_raw_slice(base_fd, ds + (int(d["begin"]) if is_st else int(d["offset"])), int(d["n_bytes"]))) for cn, d, dt in gg_items)
            if quantize_type is None:
                outputs = {"model.gguf": stream_write_gguf_v3(gg_out, kv_out, gg_specs, gg_stream, alignment=32, no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_all_inputs, published=pub_log)}
                gfd, gst = _open_regular_at_dir_fd(out_dir_fd, "model.gguf", check_hardlink=True)
                try:
                    gg_h = parse_gguf_header_fd(gfd, total_size=gst.st_size, require_v3=True)["header"]
                finally:
                    os.close(gfd)
                allowed_gt = GGUF_FILE_TYPE_ALLOWED_TENSORS.get(gg_h["metadata"].get("general.file_type"))
                if allowed_gt is None or any(int(t["ggml_type"]) not in allowed_gt for t in gg_h["tensors"]):
                    raise ArtifactValidationError("merged model.gguf tensor types violate general.file_type")
                evaluate_spdx_no_denied_leaves(str(gg_h["metadata"].get("general.license", "")), category="first_party")
            else:
                assert resolved_qbin is not None
                work_name = f".ck_quantize_{secrets.token_hex(12)}"
                work_dir = out_dir_abs / work_name
                work_fd, work_id, primary_err = -1, None, None
                try:
                    os.mkdir(work_name, 0o700, dir_fd=out_dir_fd)
                    work_fd = os.open(work_name, _DIR_NOFOLLOW_FLAGS, dir_fd=out_dir_fd)
                    wst = os.fstat(work_fd)
                    if not stat.S_ISDIR(wst.st_mode):
                        raise ArtifactValidationError("quantization staging directory is not a directory")
                    work_id = (wst.st_dev, wst.st_ino)
                    unquant_tmp = work_dir / "unquantized.gguf"
                    unquant_dig = stream_write_gguf_v3(unquant_tmp, kv_out, gg_specs, gg_stream, alignment=32, no_clobber=True, dir_fd=work_fd, pre_publish_check=_verify_all_inputs)
                    uq_fd, uq_st = _open_regular_at_dir_fd(work_fd, "unquantized.gguf", check_hardlink=True)
                    try:
                        uq_sz = uq_st.st_size
                        uq_h = parse_gguf_header_fd(uq_fd, total_size=uq_sz, require_v3=True)["header"]
                    finally:
                        os.close(uq_fd)
                    allowed_gt = GGUF_FILE_TYPE_ALLOWED_TENSORS.get(uq_h["metadata"].get("general.file_type"))
                    if allowed_gt is None or any(int(t["ggml_type"]) not in allowed_gt for t in uq_h["tensors"]):
                        raise ArtifactValidationError("merged unquantized GGUF tensor types violate general.file_type")
                    evaluate_spdx_no_denied_leaves(str(uq_h["metadata"].get("general.license", "")), category="first_party")
                    final_dig = _quantize_merged_gguf(
                        unquant_tmp, gg_out, work_dir,
                        work_fd=work_fd, out_dir_fd=out_dir_fd,
                        u_hdr=uq_h, unquant_size=uq_sz,
                        quantize_type=quantize_type, quantize_bin=resolved_qbin,
                        timeout_sec=quantize_timeout_sec, pre_publish_check=_verify_all_inputs,
                        published=pub_log,
                    )
                    outputs = {"model.gguf": final_dig}
                    quant_meta = {"quantize_type": quantize_type, "unquantized_gguf_sha256": unquant_dig["sha256"], "gguf_sha256": final_dig["sha256"], "gguf_blake3": final_dig["blake3"]}
                except BaseException as exc:
                    primary_err = exc
                    raise
                finally:
                    if work_fd >= 0:
                        with contextlib.suppress(OSError):
                            os.close(work_fd)
                    try:
                        if work_id is not None:
                            try:
                                os.lstat(work_name, dir_fd=out_dir_fd); work_exists = True
                            except FileNotFoundError:
                                work_exists = False
                            if work_exists:
                                _checked_remove_tree_nofollow(work_dir, parent_dir_fd=out_dir_fd, leaf_name=work_name, expected_id=work_id)
                    except (OSError, ArtifactValidationError) as cleanup_exc:
                        if primary_err is None:
                            raise MergeConfigError(f"failed to clean quantization staging directory {work_dir}: {cleanup_exc}") from cleanup_exc
                        primary_err.add_note(f"staging cleanup also failed for {work_dir}: {cleanup_exc}")
            if is_st:
                sts, mm_out = sorted(base_descs, key=lambda x: str(x["name"])), out_dir_abs / "merged_model.safetensors"
                outputs["merged_model.safetensors"] = stream_write_safetensors(mm_out, [(str(d["name"]), str(d["dtype"]), [int(x) for x in d["shape"]], int(d["n_bytes"])) for d in sts], ((str(d["name"]), str(d["dtype"]), [_merged_bytes(d, hf_to_gguf_base_weight_name(str(d["name"])), str(d["dtype"]))] if hf_to_gguf_base_weight_name(str(d["name"])) in adapted_set else stream_fd_raw_slice(base_fd, ds + int(d["begin"]), int(d["n_bytes"]))) for d in sts), metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha, "merge_method": method}, no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_all_inputs, published=pub_log)
                mfd, mst = _open_regular_at_dir_fd(out_dir_fd, "merged_model.safetensors", check_hardlink=True)
                try:
                    parse_safetensors_header_prefix(pread_exact(mfd, 0, min(mst.st_size, 104_857_608), label="merged_model.safetensors"), total_size=mst.st_size)
                finally:
                    os.close(mfd)
            _verify_all_inputs()
        except BaseException as exc:
            if pub_log: rollback_published_at_dir_fd(out_dir_fd, pub_log, exc); pub_log.clear()
            with contextlib.suppress(OSError): os.close(out_dir_fd)
            raise
        return out_dir_fd, outputs, [{"layer_name": ln, "shape": [layer_dims[ln][0], layer_dims[ln][1]], "svd_algorithm": "none_full_rank", "retained_frobenius_energy_sq": 1.0, "zero_norm": False} for ln in all_layers], quant_meta
    finally:
        with contextlib.suppress(OSError):
            os.close(base_fd)


def merge_adapters(adapter_paths: Sequence[Path], out_dir: Path, *, weights: Sequence[float] | None = None, method: str = "dare_ties", out_rank: int | None = None, density: float = 0.5, drop_rate: float = 0.1, merge_lambda: float = 1.0, merge_seed_hex: str = "0" * 64, min_energy: float = MIN_ENERGY_FLOOR, svd_mode: str = "auto", output_kind: str = "adapter", base_gguf_path: Path | None = None, base_safetensors_path: Path | None = None, allow_dequant_merge: bool = False, quantize_type: str | None = None, llama_quantize_bin: Path | str | None = None, quantize_timeout_sec: float = DEFAULT_QUANTIZE_TIMEOUT_SEC) -> dict[str, Any]:
    with deterministic_single_thread_blas():
        return _merge_adapters_inner(
            adapter_paths, out_dir, weights=weights, method=method, out_rank=out_rank,
            density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex,
            min_energy=min_energy, svd_mode=svd_mode, output_kind=output_kind,
            base_gguf_path=base_gguf_path, base_safetensors_path=base_safetensors_path,
            allow_dequant_merge=allow_dequant_merge,
            quantize_type=quantize_type, llama_quantize_bin=llama_quantize_bin,
            quantize_timeout_sec=quantize_timeout_sec,
        )


def _merge_adapters_inner(adapter_paths: Sequence[Path], out_dir: Path, *, weights: Sequence[float] | None = None, method: str = "dare_ties", out_rank: int | None = None, density: float = 0.5, drop_rate: float = 0.1, merge_lambda: float = 1.0, merge_seed_hex: str = "0" * 64, min_energy: float = MIN_ENERGY_FLOOR, svd_mode: str = "auto", output_kind: str = "adapter", base_gguf_path: Path | None = None, base_safetensors_path: Path | None = None, allow_dequant_merge: bool = False, quantize_type: str | None = None, llama_quantize_bin: Path | str | None = None, quantize_timeout_sec: float = DEFAULT_QUANTIZE_TIMEOUT_SEC) -> dict[str, Any]:
    min_energy = parse_min_energy(min_energy)
    if method not in {"linear", "ties", "dare_ties"} or output_kind not in {"adapter", "merged-model"} or not adapter_paths or not (math.isfinite(drop_rate) and 0.0 <= drop_rate < 1.0) or not (math.isfinite(density) and 0.0 < density <= 1.0) or not (math.isfinite(merge_lambda) and merge_lambda > 0.0) or not _HEX64_RE.match(merge_seed_hex):
        raise MergeConfigError("invalid merge options, numeric domain, or merge_seed_hex")
    if isinstance(quantize_timeout_sec, bool) or not isinstance(quantize_timeout_sec, (int, float)) or not math.isfinite(float(quantize_timeout_sec)) or float(quantize_timeout_sec) <= 0.0:
        raise MergeConfigError("quantize_timeout_sec must be a finite positive number")
    if quantize_type is not None:
        if output_kind != "merged-model":
            raise MergeConfigError("--quantize-type is only supported with --output-kind merged-model")
        quantize_type = validate_quantize_type(quantize_type)
    elif llama_quantize_bin is not None:
        raise MergeConfigError("--llama-quantize-bin requires --quantize-type")
    assert_no_symlink_components(out_dir)
    if out_dir.exists():
        chk_fd = _open_dir_chain_nofollow(out_dir.resolve(strict=True))
        try:
            planned_out = (("model.gguf", "merge_manifest.json") + (("merged_model.safetensors",) if base_safetensors_path is not None else ())) if output_kind == "merged-model" else ("adapter_model.safetensors", "adapter_config.json", "model.gguf", "merge_manifest.json")
            _assert_no_existing_targets(chk_fd, planned_out, out_dir)
        finally:
            os.close(chk_fd)
    eff_w = [1.0 / len(adapter_paths)] * len(adapter_paths) if weights is None else [float(w) for w in weights]
    if len(eff_w) != len(adapter_paths) or kbn_sum(eff_w) <= 0.0:
        raise MergeConfigError("weights count mismatch or non-positive total weight")
    indexed: list[AdapterIndex] = []
    try:
        for p, w in zip(adapter_paths, eff_w):
            indexed.append(_index_adapter_header(p, w))
        base_sha = indexed[0].base_model_sha256
        if any(a.base_model_sha256 != base_sha for a in indexed[1:]) or len({a.adapter_sha256 for a in indexed}) != len(indexed):
            raise MergeConfigError("base_model_sha256 mismatch or duplicate adapter_sha256")
        indexed.sort(key=lambda a: a.adapter_sha256)
        sorted_w, target_rank, all_layers = [a.weight for a in indexed], (out_rank if out_rank is not None else max(a.rank for a in indexed)), sorted({l for a in indexed for l in a.layer_descs})
        if target_rank < 1 or not all_layers:
            raise MergeConfigError("invalid out_rank or empty adapter layers")

        def _verify_adapters() -> None:
            for ad in indexed:
                if ad.fd >= 0 and ad.st0 is not None:
                    verify_pinned_fd(ad.fd, ad.st0, path=ad.tensor_file, expected_sha256=ad.file_sha256, check_hardlink=True, label=f"adapter {ad.tensor_file.name}")

        out_dir_fd, published, quant_meta = -1, [], None
        try:
            if output_kind == "merged-model":
                out_dir_fd, outputs, lreps, quant_meta = _stream_merged_model(indexed, sorted_w, all_layers, out_dir, base_sha=base_sha, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex, base_gguf_path=base_gguf_path, base_safetensors_path=base_safetensors_path, allow_dequant_merge=allow_dequant_merge, quantize_type=quantize_type, llama_quantize_bin=llama_quantize_bin, quantize_timeout_sec=quantize_timeout_sec, published=published)
                summary_alg, global_energy = "none_full_rank", 1.0
            else:
                out_st, lreps, le_list, ret_list, used_algs, projs = {}, [], [], [], set(), set()
                for lname in all_layers:
                    fa = next(a for a in indexed if lname in a.layer_descs); da0, db0 = fa.layer_descs[lname]
                    d_out, d_in = (int(db0["shape"][0]), int(da0["shape"][1])) if fa.kind == "safetensors" else (int(db0["dims"][1]), int(da0["dims"][0]))
                    merged = _compute_layer_delta_np(indexed, sorted_w, lname, d_out, d_in, method=method, density=density, drop_rate=drop_rate, merge_lambda=merge_lambda, merge_seed_hex=merge_seed_hex)
                    m_abs = float(np.max(np.abs(merged))) if merged.size else 0.0
                    le = (m_abs * m_abs) * _kbn_frobenius_sq_f64(merged, divisor=m_abs) if m_abs > 0.0 else 0.0
                    b_t, a_t, rep = refactor_delta_to_lora_f64(merged, out_rank=target_rank, min_energy=min_energy, merge_seed_hex=merge_seed_hex, layer_name=lname, svd_mode=svd_mode); del merged
                    lreps.append(rep); le_list.append(le); ret_list.append(le * float(rep["retained_frobenius_energy_sq"]))
                    if rep["svd_algorithm"] != "zero_norm_skip":
                        used_algs.add(str(rep["svd_algorithm"]))
                    pa, pb = gguf_to_peft_lora_name(f"{lname}.lora_a"), gguf_to_peft_lora_name(f"{lname}.lora_b")
                    out_st[pa], out_st[pb] = a_t, b_t; projs.add(pa.split(".")[-3])
                _verify_adapters()
                assert_no_symlink_components(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                out_dir_abs = out_dir.resolve(strict=True)
                out_dir_fd = _open_dir_chain_nofollow(out_dir_abs)
                _assert_no_existing_targets(out_dir_fd, ("adapter_model.safetensors", "adapter_config.json", "model.gguf", "merge_manifest.json"), out_dir_abs)
                st_b = write_safetensors(out_st, metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha, "merge_method": method})
                cfg_b = (json.dumps({"peft_type": "LORA", "r": target_rank, "lora_alpha": float(target_rank), "use_rslora": False, "target_modules": sorted(projs), "bias": "none", "base_model_sha256": base_sha}, indent=2, sort_keys=True) + "\n").encode("utf-8")
                atomic_write_bytes(out_dir_abs / "adapter_model.safetensors", st_b, no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_adapters, published=published)
                atomic_write_bytes(out_dir_abs / "adapter_config.json", cfg_b, no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_adapters, published=published)
                gg_res = export_lora_to_gguf(out_dir_abs, out_dir_abs / "model.gguf", base_gguf_path=base_gguf_path, base_model_sha256=base_sha, no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_adapters, published=published)
                outputs = {"adapter_model.safetensors": file_digests(st_b), "adapter_config.json": file_digests(cfg_b), "model.gguf": {"byte_length": gg_res["byte_length"], "sha256": gg_res["sha256"], "blake3": gg_res["blake3"]}}
                summary_alg = "hmt_randomized_f64_q2_p16" if "hmt_randomized_f64_q2_p16" in used_algs else "lapack_dgesdd_f64"
                g_den = kbn_sum(le_list); global_energy = 1.0 if g_den == 0.0 else min(1.0, kbn_sum(ret_list) / g_den)
            receipt: dict[str, Any] = {"schema": "common-knowledge.merge.v1", "method": method, "output_kind": output_kind, "base_model_sha256": base_sha, "sorted_adapters": [{"adapter_sha256": a.adapter_sha256, "weight": a.weight, "scaling_mode": "rslora" if a.use_rslora else "standard", "rank": a.rank, "alpha": a.alpha} for a in indexed], "density": float(density), "drop_rate": float(drop_rate), "lambda": float(merge_lambda), "merge_seed_hex": merge_seed_hex, "out_rank": int(target_rank), "min_energy_threshold": float(min_energy), "svd_algorithm": summary_alg, "global_retained_frobenius_energy_sq": global_energy, "layers": lreps, "outputs": outputs}
            if quant_meta is not None:
                receipt.update(quant_meta)
            validate_merge_manifest(receipt)
            atomic_write_bytes(out_dir / "merge_manifest.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"), no_clobber=True, dir_fd=out_dir_fd, pre_publish_check=_verify_adapters, published=published)
            return receipt
        except BaseException as exc:
            if out_dir_fd >= 0 and published: rollback_published_at_dir_fd(out_dir_fd, published, exc)
            raise
        finally:
            if out_dir_fd >= 0:
                with contextlib.suppress(OSError): os.close(out_dir_fd)
    finally:
        for a in indexed:
            a.close()
