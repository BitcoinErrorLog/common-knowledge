# SPDX-License-Identifier: Apache-2.0
"""Fail-closed measured per-backend hardware fit calculator (`ck fit`)."""

from __future__ import annotations

import http.client, ipaddress, math, os, platform, re, shutil, socket, ssl, subprocess, time, urllib.parse
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Mapping

import jsonschema

from ck_core.jcs import loads_strict_ijson
from ck_core.validators import ArtifactValidationError
from ck_runtime.tensor_io import IncompleteHeaderError, parse_gguf_header, parse_safetensors_header_prefix, read_regular_nofollow

EXIT_FIT, EXIT_UNMEASURED, EXIT_NO_FIT = 0, 22, 23
GIB, MIB = 1024.0 ** 3, 1024.0 ** 2
RESERVE_GPU_BYTES, RESERVE_HOST_BYTES, CONTEXT_OVERHEAD_BYTES = 1024 ** 3, 2 * (1024 ** 3), int(0.65 * (1024 ** 3))
DEFAULT_MAX_GGUF_HEADER_MIB, HARD_MAX_GGUF_HEADER_MIB, MAX_HTTPS_REDIRECTS = 4, 16, 3
VALID_QWEN3_CONTEXTS, VALID_MODES = (2048, 4096, 8192), ("infer-gguf", "train-lora-gguf", "train-lora-torch", "train-pretrain")
_CONTENT_RANGE_RE, _STRONG_ETAG_RE = re.compile(r"\Abytes (\d+)-(\d+)/(\d+)\Z"), re.compile(r'\A"[\x21\x23-\x7e\x80-\xff]+"\Z')
_GGUF_FT_MAP = {0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0"}


class FitProbeError(ArtifactValidationError):
    """Raised when remote or local model header metadata is spoofed, contradictory, or malformed."""


class UnmeasuredModelError(ValueError):
    """Raised when model architecture or quantization metadata is absent or unrecognized (UNMEASURED / exit 22)."""


@dataclass(frozen=True)
class ModelArchitecture:
    arch: str; num_layers: int; hidden_size: int; num_q_heads: int; num_kv_heads: int; head_dim: int
    intermediate_size: int; vocab_size: int; max_position_embeddings: int; tied_embeddings: bool
    base_bytes_pure_q4_0: int; replicated_bytes_pure_q4_0: int
    q_out = property(lambda self: self.num_q_heads * self.head_dim)
    kv_out = property(lambda self: self.num_kv_heads * self.head_dim)
    n_embd = property(lambda self: self.vocab_size * self.hidden_size)
    n_linear = property(lambda self: self.num_layers * (2 * self.hidden_size * self.q_out + 2 * self.hidden_size * self.kv_out + 3 * self.hidden_size * self.intermediate_size))
    n_norms = property(lambda self: self.num_layers * (2 * self.hidden_size + 2 * self.head_dim) + self.hidden_size)
    n_total = property(lambda self: (self.n_embd if self.tied_embeddings else 2 * self.n_embd) + self.n_linear + self.n_norms)

    def lora_trainable_params(self, rank: int, target_set: str = "all7") -> int:
        if rank < 1 or target_set not in {"attn4", "all7"}:
            raise ValueError(f"invalid rank={rank} or target_set={target_set!r}")
        attn = (2 * (self.hidden_size + self.q_out) + 2 * (self.hidden_size + self.kv_out)) * rank
        return self.num_layers * (attn if target_set == "attn4" else attn + 3 * (self.hidden_size + self.intermediate_size) * rank)


QWEN3_4B_ARCH = ModelArchitecture("qwen3", 36, 2560, 32, 8, 128, 9728, 151_936, 40_960, True, 2_263_312_384, 218_798_080)
CK_150M_ARCH = ModelArchitecture("ck-150m", 18, 768, 12, 4, 64, 2304, 32_768, 2048, True, 83_950_592, 14_158_848)


@dataclass(frozen=True)
class CalibrationEntry:
    backend: str; arch: str; quant: str; grad_ckpt: bool; mode: str; multiplier: float; ctx_frag_gib: float; measured_source: str


def calibration_key(backend: str, arch: str, quant: str, grad_ckpt: bool, mode: str) -> str:
    return f"{backend.lower()}|{arch.lower()}|{quant.upper()}|grad_ckpt={str(bool(grad_ckpt)).lower()}|{mode}"


_OPEN_BACKENDS = ("cpu", "metal", "vulkan", "rocm-rdna3")
DEFAULT_CALIBRATION_TABLE: dict[str, CalibrationEntry] = {
    calibration_key(b, a, q, gc, m): CalibrationEntry(b, a, q, gc, m, mult, frag, "ck-ring2-open-v1")
    for b, a, q, gc, m, mult, frag in (
        *[(b, "qwen3", "Q4_0", False, "infer-gguf", 1.00, 0.0) for b in _OPEN_BACKENDS],
        *[(b, "qwen3", "Q4_0", False, "train-lora-gguf", 1.05 if b == "cpu" else 1.08, 0.0) for b in _OPEN_BACKENDS],
        *[(b, "qwen3", "NF4", True, "train-lora-torch", 1.15, 0.78) for b in ("cpu", "vulkan", "rocm-rdna3")],
        *[(b, "qwen3", "BF16", True, "train-lora-torch", 1.07, 0.90) for b in _OPEN_BACKENDS],
        *[(b, "ck-150m", "BF16", True, "train-pretrain", 1.05, 0.25) for b in _OPEN_BACKENDS],
    )
}

FIT_RECEIPT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "additionalProperties": False,
    "required": ["schema", "verdict", "execution_allowed", "dry_run_only", "exit_code", "mode", "backend", "arch", "quant", "grad_ckpt", "flash_attn", "context_length", "num_gpus", "analytical_pre_reserve_gib", "analytical_vram_gib", "calibrated_vram_gib", "available_vram_gib", "available_ram_gib", "safety_reserve_mib", "headroom_gib", "disk_preflight", "calibration_key", "calibration_source", "hardware_probe", "reasons"],
    "properties": {
        "schema": {"const": "common-knowledge.fit.v1"}, "verdict": {"enum": ["FIT", "NO_FIT", "UNMEASURED"]},
        "execution_allowed": {"type": "boolean"}, "dry_run_only": {"type": "boolean"}, "exit_code": {"type": "integer", "enum": [0, 22, 23]},
        "mode": {"enum": list(VALID_MODES)}, "backend": {"type": "string", "minLength": 1}, "arch": {"type": "string", "minLength": 1},
        "quant": {"type": "string", "minLength": 1}, "grad_ckpt": {"type": "boolean"}, "flash_attn": {"type": "boolean"},
        "context_length": {"type": "integer", "minimum": 1}, "num_gpus": {"type": "integer", "minimum": 1},
        "analytical_pre_reserve_gib": {"type": ["number", "null"], "minimum": 0}, "analytical_vram_gib": {"type": ["number", "null"], "minimum": 0},
        "calibrated_vram_gib": {"type": ["number", "null"], "minimum": 0}, "available_vram_gib": {"type": ["number", "null"], "minimum": 0},
        "available_ram_gib": {"type": ["number", "null"], "minimum": 0}, "safety_reserve_mib": {"type": "integer", "minimum": 1024},
        "headroom_gib": {"type": ["number", "null"]},
        "disk_preflight": {"type": "object", "additionalProperties": False, "required": ["required_gib", "available_gib", "passed"], "properties": {"required_gib": {"type": ["number", "null"], "minimum": 0}, "available_gib": {"type": ["number", "null"], "minimum": 0}, "passed": {"type": "boolean"}}},
        "calibration_key": {"type": "string", "minLength": 1}, "calibration_source": {"type": ["string", "null"]},
        "hardware_probe": {"type": "object"}, "static_pretrain_gpu_bytes": {"type": ["integer", "null"]},
        "uplink_sync_seconds": {"type": ["number", "null"]}, "reasons": {"type": "array", "items": {"type": "string"}},
    },
}
_FIT_VALIDATOR = jsonschema.Draft202012Validator(FIT_RECEIPT_SCHEMA)


def load_calibration_table(path: Path | None = None) -> dict[str, CalibrationEntry]:
    if path is None:
        return dict(DEFAULT_CALIBRATION_TABLE)
    raw = loads_strict_ijson(read_regular_nofollow(path))
    if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
        raise ValueError("calibration file must be a JSON object with an 'entries' list")
    out: dict[str, CalibrationEntry] = {}
    for e in raw["entries"]:
        if not isinstance(e, dict) or not isinstance(e.get("grad_ckpt"), bool):
            raise ValueError("calibration entry requires strict boolean 'grad_ckpt'")
        mult, frag = float(e["multiplier"]), float(e.get("ctx_frag_gib", 0.0))
        if not (math.isfinite(mult) and mult >= 1.0 and math.isfinite(frag) and frag >= 0.0):
            raise ValueError(f"invalid calibration factors: {mult}, {frag}")
        ce = CalibrationEntry(str(e["backend"]).lower(), str(e["arch"]).lower(), str(e["quant"]).upper(), e["grad_ckpt"], str(e["mode"]), mult, frag, str(e.get("measured_source", path.name)))
        ck = calibration_key(ce.backend, ce.arch, ce.quant, ce.grad_ckpt, ce.mode)
        if ck in out:
            raise ValueError(f"duplicate calibration entry key: {ck!r}")
        out[ck] = ce
    return out


def discover_accel_plugins() -> list[dict[str, Any]]:
    plugins: list[dict[str, Any]] = []
    try:
        eps = importlib_metadata.entry_points(group="common_knowledge.accel.v1")
    except Exception:
        return plugins
    for ep in eps:
        dist = ep.dist.name if ep.dist is not None else "unknown"
        if not dist.lower().startswith("common-knowledge-accel-"):
            continue
        try:
            fn = ep.load(); info = fn() if callable(fn) else {}
            if isinstance(info, dict):
                plugins.append({"name": str(ep.name), "distribution": dist, "info": info})
        except Exception as exc:
            plugins.append({"name": str(ep.name), "distribution": dist, "error": str(exc)})
    return plugins


def _detect_host_ram_bytes() -> int | None:
    if (mi := Path("/proc/meminfo")).is_file():
        for ln in mi.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("MemTotal:") and len(p := ln.split()) >= 2 and p[1].isdigit():
                return int(p[1]) * 1024
    try:
        pg, ps = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return int(pg * ps) if pg > 0 and ps > 0 else None
    except (ValueError, OSError, AttributeError):
        return None


def _detect_drm_vram_bytes() -> int | None:
    vals = []
    if (drm := Path("/sys/class/drm")).is_dir():
        for p in sorted(drm.glob("card*/device/mem_info_vram_total")):
            try:
                vals.append(int(p.read_text(encoding="utf-8").strip()))
            except (OSError, ValueError):
                pass
    return max(vals) if vals and max(vals) > 0 else None


def _detect_metal_recommended_working_set_bytes() -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        import ctypes
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        metal.MTLCreateSystemDefaultDevice.argtypes = []
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        dev = metal.MTLCreateSystemDefaultDevice()
        if dev:
            try:
                sel_rec = objc.sel_registerName(b"recommendedMaxWorkingSetSize")
                if sel_rec:
                    msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
                    val = int(msg_u64(dev, sel_rec))
                    if val > 0:
                        return val
            finally:
                sel_rel = None
                try:
                    sel_rel = objc.sel_registerName(b"release")
                except Exception:
                    sel_rel = None
                if sel_rel:
                    rel_fn = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
                    rel_fn(dev, sel_rel)
                else:
                    direct_rel = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(("objc_release", objc))
                    direct_rel(dev)
    except Exception:
        pass
    try:
        import torch  # type: ignore[import-not-found]
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            val = int(torch.mps.recommended_max_memory())
            if val > 0:
                return val
    except Exception:
        pass
    return None


def _detect_metal_unified_limit_bytes(ram_bytes: int | None, *, simulated: bool = False) -> int | None:
    if simulated:
        return int(ram_bytes * (2.0 / 3.0)) if ram_bytes is not None else None
    if platform.system() != "Darwin" or not (sysctl := shutil.which("sysctl")):
        return None
    try:
        proc = subprocess.run([sysctl, "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, check=False, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    s = proc.stdout.strip()
    if proc.returncode != 0 or not s.isdigit():
        return None
    limit_mb = int(s)
    if limit_mb > 0:
        return limit_mb * int(MIB)
    return _detect_metal_recommended_working_set_bytes()


def probe_hardware(*, backend_override: str | None = None, vram_gib_override: float | None = None, ram_gib_override: float | None = None, ram_bytes_override: int | None = None, free_disk_gib_override: float | None = None, unified_memory: bool | None = None, workdir: Path | None = None, probe_plugins: bool = True) -> dict[str, Any]:
    if any(ov is not None and (not math.isfinite(ov) or ov < 0.0) for ov in (vram_gib_override, ram_gib_override, free_disk_gib_override)) or (ram_bytes_override is not None and (isinstance(ram_bytes_override, bool) or ram_bytes_override < 0)):
        raise ValueError("vram_gib, ram_gib, free_disk_gib, and ram_bytes must be finite and >= 0")
    ram_sim = ram_bytes_override is not None or ram_gib_override is not None
    ram_b = int(ram_bytes_override) if ram_bytes_override is not None else (int(ram_gib_override * GIB) if ram_gib_override is not None else _detect_host_ram_bytes())
    try:
        disk_b: int | None = int(free_disk_gib_override * GIB) if free_disk_gib_override is not None else int(shutil.disk_usage(workdir or Path.cwd()).free)
    except OSError:
        disk_b = None
    plugins = discover_accel_plugins() if probe_plugins else []
    backend = backend_override.lower() if backend_override else ("metal" if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"} else ("vulkan" if _detect_drm_vram_bytes() is not None else "cpu"))
    is_uni = unified_memory if unified_memory is not None else (backend in {"metal", "cpu"})
    if vram_gib_override is not None:
        vram_b: int | None = int(vram_gib_override * GIB); is_uni = bool(unified_memory) if unified_memory is not None else False
    elif backend == "metal":
        vram_b = _detect_metal_unified_limit_bytes(ram_b, simulated=ram_sim)
    elif backend == "cpu":
        vram_b = None if ram_b is None else (int(ram_b * (2.0 / 3.0)) if is_uni else max(0, ram_b - RESERVE_HOST_BYTES))
    else:
        vram_b = _detect_drm_vram_bytes() or next((int(p["info"]["vram_bytes"]) for p in plugins if isinstance(p.get("info"), dict) and isinstance(p["info"].get("vram_bytes"), int) and p["info"]["vram_bytes"] > 0), None)
    return {"os": platform.system(), "machine": platform.machine(), "backend": backend, "unified_memory": is_uni, "ram_gib": None if ram_b is None else round(ram_b / GIB, 4), "vram_gib": None if vram_b is None else round(vram_b / GIB, 4), "free_disk_gib": None if disk_b is None else round(disk_b / GIB, 4), "probe_complete": (ram_b is not None and vram_b is not None and disk_b is not None), "accel_plugins": plugins}


def _is_private_or_reserved_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (not addr.is_global) or (isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.IPv4Network("100.64.0.0/10"))


def _fetch_https_range_pinned(url: str, start: int, end: int, *, allow_private_mirror: bool = False, timeout_s: float = 15.0, expected_etag: str | None = None, expected_total: int | None = None) -> tuple[bytes, str, int]:
    if start < 0 or end < start:
        raise ArtifactValidationError(f"invalid byte range {start}-{end}")
    deadline, cur_url = time.monotonic() + timeout_s, url
    try:
        for hop in range(MAX_HTTPS_REDIRECTS + 1):
            rem = deadline - time.monotonic()
            if rem <= 0 or len(cur_url) > 2048:
                raise ArtifactValidationError("HTTPS Range deadline exceeded or URL > 2,048 chars")
            p = urllib.parse.urlparse(cur_url)
            if p.scheme != "https" or not p.hostname or p.username or p.password:
                raise ArtifactValidationError("only credential-free https:// URLs are permitted")
            port = p.port or 443
            infos = socket.getaddrinfo(p.hostname, port, type=socket.SOCK_STREAM)
            if not infos or (not allow_private_mirror and any(_is_private_or_reserved_ip(str(i[4][0])) for i in infos)):
                raise ArtifactValidationError(f"DNS/SSRF rejected {p.hostname!r}")
            pinned_ip, ctx = str(infos[0][4][0]), ssl.create_default_context()
            raw_sock = socket.create_connection((pinned_ip, port), timeout=rem)
            try:
                tls_sock = ctx.wrap_socket(raw_sock, server_hostname=p.hostname)
            except Exception:
                raw_sock.close(); raise
            conn = http.client.HTTPSConnection(pinned_ip, port=port, timeout=rem, context=ctx); conn.sock = tls_sock
            try:
                hdrs = {"Host": p.netloc, "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity", "Connection": "close", "User-Agent": "ck-fit/0.1", **({"If-Match": expected_etag, "If-Range": expected_etag} if expected_etag is not None else {})}
                conn.request("GET", f"{p.path or '/'}{'?' + p.query if p.query else ''}", headers=hdrs)
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    if hop >= MAX_HTTPS_REDIRECTS or not loc:
                        raise ArtifactValidationError("redirect limit exceeded or missing Location")
                    cur_url = urllib.parse.urljoin(cur_url, loc); continue
                if resp.status != 206 or (resp.getheader("Content-Encoding") or "").strip().lower() not in {"", "identity"} or (resp.getheader("Transfer-Encoding") or "").strip():
                    raise ArtifactValidationError(f"invalid HTTP 206/encoding/Transfer-Encoding framing (status={resp.status})")
                if not (m := _CONTENT_RANGE_RE.match((resp.getheader("Content-Range") or "").strip())):
                    raise ArtifactValidationError("missing or malformed Content-Range")
                rs, re_, tot = int(m.group(1)), int(m.group(2)), int(m.group(3))
                exp_len = re_ - rs + 1
                if tot <= 0 or rs != start or re_ < rs or re_ != min(end, tot - 1) or (expected_total is not None and tot != expected_total):
                    raise ArtifactValidationError(f"Content-Range mismatch: bytes {rs}-{re_}/{tot}")
                cl_vals = resp.headers.get_all("Content-Length") if hasattr(resp, "headers") and hasattr(resp.headers, "get_all") else ([resp.getheader("Content-Length")] if resp.getheader("Content-Length") is not None else [])
                etag = (resp.getheader("ETag") or "").strip()
                if not cl_vals or any(not str(c).strip().isdigit() or int(str(c).strip()) != exp_len for c in cl_vals) or not _STRONG_ETAG_RE.match(etag) or (expected_etag is not None and etag != expected_etag):
                    raise ArtifactValidationError(f"invalid Content-Length {cl_vals!r} or ETag {etag!r}")
                read_fn, chunks, got = getattr(resp, "read1", resp.read), [], 0
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ArtifactValidationError("HTTPS Range slow-drip wall-clock deadline exceeded")
                    if hasattr(tls_sock, "settimeout"):
                        tls_sock.settimeout(rem)
                    ch = read_fn(min(65_536, (exp_len + 1) - got))
                    if time.monotonic() > deadline:
                        raise ArtifactValidationError("HTTPS Range slow-drip wall-clock deadline exceeded")
                    if not ch:
                        break
                    chunks.append(ch); got += len(ch)
                    if got > exp_len:
                        raise ArtifactValidationError(f"response body exceeded Content-Length {exp_len}")
                if got != exp_len:
                    raise ArtifactValidationError(f"response body length {got} != expected {exp_len}")
                return b"".join(chunks), etag, tot
            finally:
                conn.close()
    except (OSError, http.client.HTTPException) as exc:
        raise ArtifactValidationError(f"HTTPS Range transport error: {exc}") from exc
    raise ArtifactValidationError("HTTPS redirect loop exceeded")


def _req_pos_int(d: Mapping[str, Any], key: str) -> int:
    v = d.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise UnmeasuredModelError(f"missing or invalid required integer field {key!r}")
    return v


def _arch_from_summary(s: Mapping[str, Any]) -> tuple[ModelArchitecture, int, str]:
    arch_n, quant = s.get("arch", s.get("general.architecture")), s.get("quant")
    if not isinstance(arch_n, str) or not arch_n.strip() or not isinstance(quant, str) or not quant.strip():
        raise UnmeasuredModelError("architecture_summary missing required 'arch' or 'quant'")
    al, qu, bb = arch_n.strip().lower(), quant.strip().upper(), _req_pos_int(s, "base_bytes")
    if al == "ck-150m":
        return CK_150M_ARCH, bb, qu
    tied, rep = s.get("tied_embeddings", True), s.get("replicated_bytes", min(bb, QWEN3_4B_ARCH.replicated_bytes_pure_q4_0))
    if not isinstance(tied, bool) or not isinstance(rep, int) or isinstance(rep, bool) or not (0 < rep <= bb):
        raise FitProbeError(f"invalid tied_embeddings={tied!r} or replicated_bytes={rep!r}")
    return ModelArchitecture(al, _req_pos_int(s, "num_layers"), _req_pos_int(s, "hidden_size"), _req_pos_int(s, "num_q_heads"), _req_pos_int(s, "num_kv_heads"), _req_pos_int(s, "head_dim"), _req_pos_int(s, "intermediate_size"), _req_pos_int(s, "vocab_size"), _req_pos_int(s, "max_position_embeddings"), tied, bb, rep), bb, qu


def _arch_from_gguf_header(gg: Mapping[str, Any]) -> tuple[ModelArchitecture, int, str]:
    kv = gg["metadata"]
    an, ft, bb = kv.get("general.architecture"), kv.get("general.file_type"), int(gg["total_tensor_bytes"])
    if not isinstance(an, str) or not an.strip() or not isinstance(ft, int) or isinstance(ft, bool) or ft not in _GGUF_FT_MAP or bb <= 0:
        raise UnmeasuredModelError("GGUF missing valid general.architecture, general.file_type, or tensor bytes")
    al, toks = an.strip().lower(), kv.get("tokenizer.ggml.tokens")
    vocab = kv.get(f"{al}.vocab_size")
    if vocab is None:
        vocab = int(toks["_skipped_array_len"]) if isinstance(toks, dict) and isinstance(toks.get("_skipped_array_len"), int) else (len(toks) if isinstance(toks, list) else None)
    h, nq, nkv = _req_pos_int(kv, f"{al}.embedding_length"), _req_pos_int(kv, f"{al}.attention.head_count"), _req_pos_int(kv, f"{al}.attention.head_count_kv")
    hd = kv.get(f"{al}.attention.key_length")
    hd = int(hd) if isinstance(hd, int) and not isinstance(hd, bool) and hd > 0 else (h // nq)
    if not isinstance(vocab, int) or isinstance(vocab, bool) or vocab < 1:
        raise UnmeasuredModelError(f"GGUF missing vocab_size for {al!r}")
    return ModelArchitecture(al, _req_pos_int(kv, f"{al}.block_count"), h, nq, nkv, hd, _req_pos_int(kv, f"{al}.feed_forward_length"), vocab, _req_pos_int(kv, f"{al}.context_length"), True, bb, min(bb, QWEN3_4B_ARCH.replicated_bytes_pure_q4_0)), bb, _GGUF_FT_MAP[ft]


def _arch_from_st_hdr(st_hdr: Mapping[str, Any]) -> tuple[ModelArchitecture, int, str]:
    actual_bytes = int(st_hdr["total_tensor_bytes"])
    if actual_bytes <= 0:
        raise FitProbeError("safetensors declares zero total tensor bytes")
    md = st_hdr.get("metadata") or {}
    if not isinstance(md, Mapping) or "architecture_summary" not in md:
        raise UnmeasuredModelError("safetensors header lacks explicit 'architecture_summary' metadata")
    summary = loads_strict_ijson(str(md["architecture_summary"]))
    if not isinstance(summary, dict):
        raise FitProbeError("invalid safetensors architecture_summary JSON")
    if "base_bytes" in summary and (not isinstance(summary["base_bytes"], int) or isinstance(summary["base_bytes"], bool) or summary["base_bytes"] != actual_bytes):
        raise FitProbeError(f"spoofed architecture_summary.base_bytes={summary['base_bytes']!r} != {actual_bytes}")
    return _arch_from_summary({**summary, "base_bytes": actual_bytes})


def inspect_model_header(model_ref: str, *, max_gguf_header_mib: int = DEFAULT_MAX_GGUF_HEADER_MIB, allow_private_mirror: bool = False) -> tuple[ModelArchitecture, int, str]:
    if not (1 <= max_gguf_header_mib <= HARD_MAX_GGUF_HEADER_MIB):
        raise ValueError(f"max_gguf_header_mib must be in [1, {HARD_MAX_GGUF_HEADER_MIB}]")
    key = model_ref.strip().lower()
    if key in {"qwen3-4b", "qwen3-4b-q4_0", "qwen/qwen3-4b"}:
        return QWEN3_4B_ARCH, QWEN3_4B_ARCH.base_bytes_pure_q4_0, "Q4_0"
    if key in {"ck-150m", "150m", "experiment-1-150m"}:
        return CK_150M_ARCH, CK_150M_ARCH.n_total * 2, "BF16"
    if model_ref.startswith(("https://", "http://")):
        cap, win, buf, etag, tot = max_gguf_header_mib * int(MIB), 256 * 1024, b"", None, None
        while True:
            end = min(win, cap) - 1 if tot is None else min(win, cap, tot) - 1
            if len(buf) <= end:
                ch, etag, tot = _fetch_https_range_pinned(model_ref, len(buf), end, allow_private_mirror=allow_private_mirror, expected_etag=etag, expected_total=tot)
                buf += ch
            try:
                return _arch_from_st_hdr(parse_safetensors_header_prefix(buf, total_size=tot)) if model_ref.lower().endswith(".safetensors") else _arch_from_gguf_header(parse_gguf_header(buf, skip_large_arrays=True, total_size=tot))
            except IncompleteHeaderError:
                if win >= cap or (tot is not None and len(buf) >= tot):
                    raise ArtifactValidationError(f"remote header exceeded {max_gguf_header_mib} MiB cap or EOF")
                win = min(win * 2, cap)
    p = Path(model_ref)
    if p.suffix.lower() == ".json":
        data = loads_strict_ijson(read_regular_nofollow(p))
        return _arch_from_summary(data.get("architecture_summary", data) if isinstance(data, dict) else {})
    cap = 16 * int(MIB) if p.suffix.lower() == ".safetensors" else max_gguf_header_mib * int(MIB)
    prefix, sz = read_regular_nofollow(p, max_bytes=cap), p.stat().st_size
    return _arch_from_st_hdr(parse_safetensors_header_prefix(prefix, total_size=sz)) if p.suffix.lower() == ".safetensors" else _arch_from_gguf_header(parse_gguf_header(prefix, skip_large_arrays=True, total_size=sz))


def compute_analytical_memory(arch: ModelArchitecture, *, mode: str, context_length: int, base_bytes: int | None = None, quant: str = "Q4_0", lora_rank: int = 16, lora_targets: str = "all7", with_lora: bool = False, slots: int = 1, microbatch: int = 1, num_gpus: int = 1, flash_attn: bool = True, optimizer: str = "paged_adamw_8bit", chunked_ce_tokens: int = 512, grad_ckpt: bool = True) -> tuple[float, float, int | None]:
    if mode not in VALID_MODES or min(context_length, slots, microbatch, num_gpus) < 1:
        raise ValueError(f"invalid fit parameters: mode={mode!r}, ctx={context_length}")
    L, H, N_Q, N_KV, D, I, V = arch.num_layers, arch.hidden_size, arch.num_q_heads, arch.num_kv_heads, arch.head_dim, arch.intermediate_size, arch.vocab_size
    Q_out, KV_out, n_lora, b_base = arch.q_out, arch.kv_out, arch.lora_trainable_params(lora_rank, lora_targets), (arch.base_bytes_pure_q4_0 if base_bytes is None else base_bytes)
    if mode == "infer-gguf":
        c_ub = min(context_length, 512)
        pre = (b_base + ((4 * n_lora) if with_lora else 0) + 2 * L * N_KV * D * context_length * slots * 2 + (2 * c_ub * (H + Q_out + 2 * I) + c_ub * V) * 4) * 1.05
        return pre / GIB, (pre + CONTEXT_OVERHEAD_BYTES + RESERVE_GPU_BYTES) / GIB, None
    if mode == "train-lora-gguf":
        rep_b = min(b_base, arch.replicated_bytes_pure_q4_0)
        b_sh = max(0, b_base - rep_b) + 2 * L * N_KV * D * context_length * 4 + 16 * n_lora + L * context_length * (8 * H + 4 * Q_out + 4 * KV_out + 7 * I) * 4 + 2 * max(I, Q_out) * context_length * 4 + (0 if flash_attn else 2 * L * N_Q * context_length * context_length * 4)
        pre = (rep_b + 2 * context_length * V * 4) + (b_sh / float(num_gpus))
        return pre / GIB, (pre + CONTEXT_OVERHEAD_BYTES + RESERVE_GPU_BYTES) / GIB, None
    one_layer = microbatch * context_length * (5 * H + 2 * Q_out + 2 * KV_out + 4 * I) * 4
    b_act = (L * microbatch * context_length * H * 2 + one_layer) if grad_ckpt else (L * one_layer)
    if mode == "train-lora-torch":
        q_up = quant.upper()
        if q_up not in {"NF4", "BF16"}:
            raise ValueError(f"unsupported train-lora-torch quant {quant!r}")
        b_model, f_frag = (0.515625 * arch.n_linear + 2 * arch.n_embd + 4 * arch.n_norms, 1.12) if q_up == "NF4" else (2.0 * arch.n_total, 1.15)
        pre = (b_model + 8 * n_lora + ((2.0039 if optimizer == "paged_adamw_8bit" else 8.0) * n_lora) + b_act + 2 * microbatch * chunked_ce_tokens * V * 4) * f_frag
        return pre / GIB, (pre + CONTEXT_OVERHEAD_BYTES + RESERVE_GPU_BYTES) / GIB, None
    static_gpu = 16 * arch.n_total
    pre = (static_gpu + b_act + 2 * microbatch * chunked_ce_tokens * V * 4) * 1.10
    return pre / GIB, (pre + CONTEXT_OVERHEAD_BYTES + RESERVE_GPU_BYTES) / GIB, static_gpu


def evaluate_fit(model_ref: str = "qwen3-4b-q4_0", *, mode: str = "infer-gguf", context_length: int = 4096, backend: str | None = None, quant: str | None = None, grad_ckpt: bool | None = None, flash_attn: bool = True, lora_rank: int = 16, lora_targets: str = "all7", with_lora: bool = False, slots: int = 1, microbatch: int = 1, num_gpus: int = 1, optimizer: str = "paged_adamw_8bit", vram_gib: float | None = None, ram_gib: float | None = None, ram_bytes: int | None = None, free_disk_gib: float | None = None, unified_memory: bool | None = None, calibration_path: Path | None = None, allow_uncalibrated_dry_run: bool = False, uplink_mbps: float | None = None, sparse_ratio: float = 1.0, max_gguf_header_mib: int = DEFAULT_MAX_GGUF_HEADER_MIB, allow_private_mirror: bool = False, probe_plugins: bool = True) -> dict[str, Any]:
    hw = probe_hardware(backend_override=backend, vram_gib_override=vram_gib, ram_gib_override=ram_gib, ram_bytes_override=ram_bytes, free_disk_gib_override=free_disk_gib, unified_memory=unified_memory, probe_plugins=probe_plugins)
    eff_b, eff_gc = str(hw["backend"]), (grad_ckpt if grad_ckpt is not None else (mode in {"train-lora-torch", "train-pretrain"}))
    eff_fa = False if (mode == "train-lora-gguf" and eff_b == "metal") else bool(flash_attn)
    rec: dict[str, Any] = {"schema": "common-knowledge.fit.v1", "verdict": "UNMEASURED", "execution_allowed": False, "dry_run_only": bool(allow_uncalibrated_dry_run), "exit_code": EXIT_FIT if allow_uncalibrated_dry_run else EXIT_UNMEASURED, "mode": mode, "backend": eff_b, "arch": "unknown", "quant": (quant or "UNKNOWN").upper(), "grad_ckpt": eff_gc, "flash_attn": eff_fa, "context_length": int(context_length), "num_gpus": int(num_gpus), "analytical_pre_reserve_gib": None, "analytical_vram_gib": None, "calibrated_vram_gib": None, "available_vram_gib": hw["vram_gib"], "available_ram_gib": hw["ram_gib"], "safety_reserve_mib": 1024, "headroom_gib": None, "disk_preflight": {"required_gib": None, "available_gib": hw["free_disk_gib"], "passed": False}, "calibration_key": calibration_key(eff_b, "unknown", quant or "UNKNOWN", eff_gc, mode), "calibration_source": None, "hardware_probe": hw, "static_pretrain_gpu_bytes": None, "uplink_sync_seconds": None, "reasons": []}
    try:
        arch, base_bytes, det_q = inspect_model_header(model_ref, max_gguf_header_mib=max_gguf_header_mib, allow_private_mirror=allow_private_mirror)
    except UnmeasuredModelError as exc:
        rec["reasons"] = [f"unmeasured model identity: {exc}"]; _FIT_VALIDATOR.validate(rec); return rec
    if arch.arch == "qwen3" and context_length not in VALID_QWEN3_CONTEXTS:
        raise ValueError(f"Qwen3 context_length must be one of {VALID_QWEN3_CONTEXTS}, got {context_length}")
    eff_q = (quant or ("NF4" if mode == "train-lora-torch" else det_q)).upper()
    pre_g, anal_g, static_g = compute_analytical_memory(arch, mode=mode, context_length=context_length, base_bytes=base_bytes, quant=eff_q, lora_rank=lora_rank, lora_targets=lora_targets, with_lora=with_lora, slots=slots, microbatch=microbatch, num_gpus=num_gpus, flash_attn=eff_fa, optimizer=optimizer, grad_ckpt=eff_gc)
    req_d, avail_d, avail_v = round((2.5 * base_bytes) / GIB, 4), hw["free_disk_gib"], hw["vram_gib"]
    disk_ok, ckey = (avail_d is not None and avail_d >= req_d), calibration_key(eff_b, arch.arch, eff_q, eff_gc, mode)
    cal = load_calibration_table(calibration_path).get(ckey)
    reasons = ["Gate 4: Metal backend lacks FLASH_ATTN_EXT_BACK; forcing flash_attn=false budget"] if (mode == "train-lora-gguf" and eff_b == "metal") else []
    rec.update({"arch": arch.arch, "quant": eff_q, "analytical_pre_reserve_gib": round(pre_g, 4), "analytical_vram_gib": round(anal_g, 4), "disk_preflight": {"required_gib": req_d, "available_gib": avail_d, "passed": disk_ok}, "calibration_key": ckey, "calibration_source": cal.measured_source if cal else None, "static_pretrain_gpu_bytes": static_g})
    if cal is None or avail_v is None or avail_d is None or hw["ram_gib"] is None:
        reasons.append(f"uncalibrated profile {ckey!r} or incomplete hardware probe (fail-closed)")
    else:
        cal_v = round(anal_g * cal.multiplier + cal.ctx_frag_gib * (context_length / 2048.0), 4)
        head = round(avail_v - cal_v, 4)
        if not disk_ok:
            reasons.append(f"insufficient disk space: need >= {req_d:.2f} GiB, have {avail_d:.2f} GiB")
        if head < 0.0:
            reasons.append(f"calibrated peak {cal_v:.2f} GiB exceeds available {avail_v:.2f} GiB VRAM")
        ok = head >= 0.0 and disk_ok
        rec.update({"verdict": "FIT" if ok else "NO_FIT", "execution_allowed": ok, "dry_run_only": False, "exit_code": EXIT_FIT if ok else EXIT_NO_FIT, "calibrated_vram_gib": cal_v, "headroom_gib": head})
    if uplink_mbps is not None:
        if uplink_mbps <= 0.0 or not math.isfinite(uplink_mbps):
            raise ValueError("uplink_mbps must be finite and > 0")
        rec["uplink_sync_seconds"] = round((arch.n_total * 2 * sparse_ratio * 8.0 * 1.15) / (uplink_mbps * 1e6), 3)
    rec["reasons"] = reasons; _FIT_VALIDATOR.validate(rec); return rec
