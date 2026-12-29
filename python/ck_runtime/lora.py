# SPDX-License-Identifier: Apache-2.0
"""Dual-engine Qwen3 4B LoRA trainer, BPE Gate 3, bijection checkpoints, and GGUF exporter."""

from __future__ import annotations

import hashlib, ipaddress, json, math, os, random, re, secrets, shutil, struct, subprocess, tempfile, unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3, jsonschema

from ck_core.constants import BANNED_ARTIFACT_EXTENSIONS
from ck_core.jcs import loads_strict_ijson
from ck_core.validators import ArtifactValidationError, PURE_TRAINING_GGML_TYPES, validate_gguf_bytes, validate_safetensors_bytes
from ck_runtime.chat_template import (
    ChatTemplateIntegrityError,
    PINNED_QWEN3_CHAT_TEMPLATE,
    QWEN3_CK_V1_TEMPLATE_PATH,
    QWEN3_CK_V1_TEMPLATE_SHA256,
    load_qwen3_ck_v1_template,
    render_qwen3_ck_v1_messages,
)
from ck_runtime.fit import VALID_QWEN3_CONTEXTS, discover_accel_plugins, evaluate_fit
from ck_runtime.tensor_io import (GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32, TensorData, assert_no_symlink_components, atomic_write_bytes, canonical_adapter_sha256, canonical_layer_base_from_lora_name, file_digests, fsync_dir, gguf_to_peft_lora_name, parse_gguf_header, parse_safetensors_header_prefix, peft_to_gguf_lora_name, read_gguf_tensors, read_regular_nofollow, read_safetensors, tensor_from_floats, tensor_from_ints, tensor_to_f64_list, write_gguf_v3, write_safetensors)

EXIT_PURE_Q4_FAILURE, EXIT_ENGINE_MISSING = 21, 127
ALL7_GGUF_MODULES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
ALL7_HF_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PAGED_ADAMW_8BIT_DTYPES = {"state1": "U8", "state2": "U8", "absmax1": "F32", "absmax2": "F32", "qmap1": "F32", "qmap2": "F32", "step": "I64"}
QWEN3_CHAT_TEMPLATE_SHA256 = QWEN3_CK_V1_TEMPLATE_SHA256
_THINK_RE, _ASSISTANT_SPAN_RE = re.compile(r"<think>[\s\S]*?</think>\s*"), re.compile(r"<\|im_start\|>assistant\n([\s\S]*?)<\|im_end\|>")
_HEX64_RE, _SAFE_CHILD_RE = re.compile(r"\A[0-9a-f]{64}\Z"), re.compile(r"\A[A-Za-z0-9._-]+\Z")
_RNG_ALLOWED_KEYS, _CONTRACTIONS = frozenset({"python_rng", "numpy_rng", "torch_cpu_rng", "device_rng", "dataloader_rng"}), frozenset({"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"})

LOCAL_CHECKPOINT_META_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object", "additionalProperties": False,
    "required": ["schema", "engine", "engine_git_sha", "optimizer_kind", "grad_accum_steps", "base_model_sha256", "dataset_merkle_blake3", "seed", "global_step", "epoch", "sample_cursor", "tokens_seen", "context_length", "lora_rank", "lora_alpha", "use_rslora", "target_modules", "lr_scheduler", "optimizer_loss_scale", "last_train_loss", "last_val_loss", "files"],
    "properties": {
        "schema": {"const": "common-knowledge.local-checkpoint-meta.v1"}, "engine": {"enum": ["gguf-native", "torch-qlora"]}, "engine_git_sha": {"type": "string", "minLength": 7},
        "optimizer_kind": {"enum": ["ggml_adamw_fp32", "paged_adamw_8bit", "adamw_fp32"]}, "grad_accum_steps": {"type": "integer", "minimum": 1}, "base_model_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "dataset_merkle_blake3": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}, "seed": {"type": "integer", "minimum": 0}, "global_step": {"type": "integer", "minimum": 0},
        "epoch": {"type": "integer", "minimum": 0}, "sample_cursor": {"type": "integer", "minimum": 0}, "tokens_seen": {"type": "integer", "minimum": 0},
        "context_length": {"type": "integer", "minimum": 1}, "lora_rank": {"type": "integer", "minimum": 1}, "lora_alpha": {"type": "number", "exclusiveMinimum": 0},
        "use_rslora": {"type": "boolean"}, "target_modules": {"type": "array", "items": {"type": "string"}, "minItems": 1}, "lr_scheduler": {"type": "object"},
        "optimizer_loss_scale": {"type": "number", "exclusiveMinimum": 0}, "last_train_loss": {"type": "number"}, "last_val_loss": {"type": ["number", "null"]}, "param_groups": {"type": "array"},
        "files": {"type": "object", "minProperties": 5, "maxProperties": 5, "additionalProperties": {"type": "object", "additionalProperties": False, "required": ["byte_length", "sha256", "blake3"], "properties": {"byte_length": {"type": "integer", "minimum": 1}, "sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}, "blake3": {"type": "string", "pattern": r"^[0-9a-f]{64}$"}}}},
    },
}
_META_VALIDATOR = jsonschema.Draft202012Validator(LOCAL_CHECKPOINT_META_SCHEMA)


class LoraGateError(ValueError):
    def __init__(self, gate: str, message: str, exit_code: int = 2) -> None:
        super().__init__(f"[{gate}] {message}"); self.gate, self.exit_code = gate, exit_code


class LoraTrainingError(LoraGateError):
    """Fail-closed exception raised when training/resume execution or produced artifacts fail verification."""


def _read_nf(path: Path, gate: str, exit_code: int = 2) -> bytes:
    try:
        return read_regular_nofollow(path, check_hardlink=True)
    except ArtifactValidationError as exc:
        raise LoraGateError(gate, str(exc), exit_code=exit_code) from exc


def _reject_bad_children(directory: Path, gate: str) -> None:
    try:
        assert_no_symlink_components(directory)
    except ArtifactValidationError as exc:
        raise LoraGateError(gate, str(exc)) from exc
    if any(ch.is_symlink() or ch.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS for ch in directory.iterdir()):
        raise LoraGateError(gate, f"disallowed symlink or banned artifact file in {directory}")


def _validate_lora_pairs(tensors: Mapping[str, TensorData], *, expected_rank: int | None = None, gate: str = "lora") -> dict[str, tuple[int, int]]:
    if not tensors:
        raise LoraGateError(gate, "LoRA adapter contains zero tensors")
    cshapes, paired = {}, {}
    for name, td in sorted(tensors.items()):
        if len(td.shape) != 2 or td.shape[0] <= 0 or td.shape[1] <= 0:
            raise LoraGateError(gate, f"LoRA tensor {name!r} must be non-empty 2D")
        try:
            bw, side = canonical_layer_base_from_lora_name(name)
        except ArtifactValidationError as exc:
            raise LoraGateError(gate, str(exc)) from exc
        gn = f"{bw}.lora_{side}"
        if gn in cshapes:
            raise LoraGateError(gate, f"duplicate canonical mapped GGUF name collision: {gn!r}")
        cshapes[gn] = paired.setdefault(bw, {})[side] = (int(td.shape[0]), int(td.shape[1]))
    for bw, s in sorted(paired.items()):
        if set(s) != {"a", "b"} or s["a"][0] != s["b"][1] or (expected_rank is not None and s["a"][0] != expected_rank):
            raise LoraGateError(gate, f"unpaired or rank-mismatched LoRA tensors on {bw!r}")
    return cshapes


def verify_pure_training_gguf(data_or_path: bytes | Path) -> dict[str, Any]:
    raw = _read_nf(data_or_path, "gate1", EXIT_PURE_Q4_FAILURE) if isinstance(data_or_path, Path) else data_or_path
    try:
        for d in parse_gguf_header(raw, require_v3=True, skip_large_arrays=True, total_size=len(raw))["tensors"]:
            if int(d["ggml_type"]) not in PURE_TRAINING_GGML_TYPES or (int(d["ggml_type"]) == 2 and int(d["dims"][0]) % 32 != 0):
                raise LoraGateError("gate1", f"tensor {d['name']!r} non-pure ggml_type={d['ggml_type']}; re-quantize with --pure", exit_code=EXIT_PURE_Q4_FAILURE)
        return validate_gguf_bytes(raw, require_v3=True, pure_training_profile=True)
    except ArtifactValidationError as exc:
        raise LoraGateError("gate1", str(exc), exit_code=EXIT_PURE_Q4_FAILURE) from exc


def validate_gguf_microbatch_invariant(n_ctx: int, n_batch: int, n_ubatch: int, *, max_position_embeddings: int = 40_960) -> None:
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in (n_ctx, n_batch, n_ubatch)) or not (n_ctx == n_batch == n_ubatch) or max_position_embeddings % n_ctx != 0:
        raise LoraGateError("gate2", f"gguf-native requires exact n_ctx == n_batch == n_ubatch dividing {max_position_embeddings}")


def verify_step1_gradient_canary(lora_tensors: Mapping[str, TensorData]) -> dict[str, float]:
    resolved = {}
    for name, td in lora_tensors.items():
        try:
            base, side = canonical_layer_base_from_lora_name(name)
        except ArtifactValidationError:
            continue
        if side == "b" and base in {"blk.0.attn_k.weight", "blk.0.attn_v.weight"}:
            resolved[base] = td
    norms: dict[str, float] = {}
    for req in ("blk.0.attn_k.weight", "blk.0.attn_v.weight"):
        if req not in resolved:
            raise LoraGateError("gate2-canary", f"missing required step-1 canary tensor {req}.lora_b")
        l2 = math.sqrt(sum(v * v for v in tensor_to_f64_list(resolved[req])))
        if not math.isfinite(l2) or l2 <= 0.0:
            raise LoraGateError("gate2-canary", f"zero or non-finite step-1 L2 norm ({l2!r}) on {req}.lora_b")
        norms[f"{req}.lora_b"] = l2
    return norms


_B2U_BS = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
_B2U_EXT = [b for b in range(256) if b not in _B2U_BS]
_B2U_MAP = dict(zip(_B2U_BS + _B2U_EXT, [chr(c) for c in _B2U_BS] + [chr(256 + i) for i in range(len(_B2U_EXT))]))
_B2U = tuple(_B2U_MAP[b] for b in range(256))


def _pretok_qwen3(text: str) -> list[str]:
    # Official Qwen3 regex: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    is_l, is_n = (lambda c: unicodedata.category(c)[0] == "L"), (lambda c: unicodedata.category(c)[0] == "N")
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "'" and ((i + 3 <= n and text[i : i + 3].lower() in _CONTRACTIONS) or (i + 2 <= n and text[i : i + 2].lower() in _CONTRACTIONS)):
            j = i + (3 if (i + 3 <= n and text[i : i + 3].lower() in _CONTRACTIONS) else 2)
        elif is_l(c) or (c not in "\r\n" and not is_n(c) and i + 1 < n and is_l(text[i + 1])):
            j = i + 1
            while j < n and is_l(text[j]):
                j += 1
        elif is_n(c):
            j = i + 1
        elif (not c.isspace()) or (c == " " and i + 1 < n and not text[i + 1].isspace() and not is_l(text[i + 1]) and not is_n(text[i + 1])):
            j = i + (1 if c == " " else 0)
            while j < n and not text[j].isspace() and not is_l(text[j]) and not is_n(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
        else:
            j = i
            while j < n and text[j].isspace():
                j += 1
            sub = text[i:j]
            j = (i + max(sub.rfind("\n"), sub.rfind("\r")) + 1) if ("\n" in sub or "\r" in sub) else (j - 1 if (j < n and j - i > 1) else j)
        out.append(text[i:j]); i = j
    return out


def _load_pinned_bpe_tokenizer(path: Path, expected_sha256: str) -> tuple[dict[str, int], dict[tuple[str, str], int], dict[str, int], re.Pattern[str] | None, str]:
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        raise LoraGateError("gate3", "expected_tokenizer_sha256 must be 64 lowercase hex chars")
    raw = _read_nf(path, "gate3")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise LoraGateError("gate3", f"tokenizer SHA-256 mismatch: {actual} != {expected_sha256}")
    obj = loads_strict_ijson(raw)
    model = obj.get("model") if isinstance(obj, dict) else None
    if not isinstance(model, dict) or not isinstance(model.get("vocab"), dict) or not isinstance(model.get("merges"), list):
        raise LoraGateError("gate3", "tokenizer.json must contain model.vocab dict and model.merges list")
    vocab = {str(k): int(v) for k, v in model["vocab"].items()}
    if not all(_B2U[b] in vocab for b in range(256)):
        raise LoraGateError("gate3", "tokenizer.json vocab missing required 256 byte-level BPE symbols")
    ranks: dict[tuple[str, str], int] = {}
    for idx, e in enumerate(model["merges"]):
        if isinstance(e, str) and len(ps := e.split(" ")) == 2 and all(ps):
            ranks[(ps[0], ps[1])] = idx
        elif isinstance(e, list) and len(e) == 2 and all(isinstance(x, str) and x for x in e):
            ranks[(e[0], e[1])] = idx
        else:
            raise LoraGateError("gate3", f"invalid BPE merge entry at {idx}")
    added: dict[str, int] = {}
    for at in (obj.get("added_tokens") or []):
        if isinstance(at, dict):
            c, tid = at.get("content"), at.get("id")
            if not isinstance(c, str) or not c or not isinstance(tid, int) or isinstance(tid, bool):
                raise LoraGateError("gate3", "invalid or empty added_tokens entry in tokenizer.json")
            added[c] = tid
    return vocab, ranks, added, (re.compile("(" + "|".join(re.escape(k) for k in sorted(added, key=len, reverse=True)) + ")") if added else None), actual


def _encode_bpe(text: str, tok: tuple[dict[str, int], dict[tuple[str, str], int], dict[str, int], re.Pattern[str] | None, str], cache: dict[str, list[int]]) -> list[int]:
    vocab, ranks, added, split_re, _ = tok
    ids: list[int] = []
    for seg in (split_re.split(text) if split_re else [text]):
        if not seg:
            continue
        if seg in added:
            ids.append(added[seg]); continue
        for piece in _pretok_qwen3(seg):
            if piece in cache:
                ids.extend(cache[piece]); continue
            syms = [_B2U[b] for b in piece.encode("utf-8")]
            while len(syms) > 1:
                best = min(((r, (syms[k], syms[k + 1])) for k in range(len(syms) - 1) if (r := ranks.get((syms[k], syms[k + 1]))) is not None), default=None)
                if best is None:
                    break
                pair, nxt, k = best[1], [], 0
                while k < len(syms):
                    if k + 1 < len(syms) and (syms[k], syms[k + 1]) == pair:
                        nxt.append(syms[k] + syms[k + 1]); k += 2
                    else:
                        nxt.append(syms[k]); k += 1
                syms = nxt
            try:
                cache[piece] = [vocab[s] for s in syms]
            except KeyError as exc:
                raise LoraGateError("gate3", f"BPE symbol missing from vocab: {exc}") from exc
            ids.extend(cache[piece])
    return ids


def prepare_sft_dataset(jsonl_path: Path, *, n_ctx: int, overflow_policy: str = "fail", thinking_mode: str = "preserve", seed: int = 202601, val_fraction: float = 0.05, out_dir: Path | None = None, tokenizer_path: Path | None = None, expected_tokenizer_sha256: str | None = None, chat_template_sha256: str = QWEN3_CK_V1_TEMPLATE_SHA256) -> dict[str, Any]:
    try:
        load_qwen3_ck_v1_template(QWEN3_CK_V1_TEMPLATE_PATH, expected_sha256=chat_template_sha256)
    except ChatTemplateIntegrityError as exc:
        raise LoraGateError("gate3", str(exc)) from exc
    if overflow_policy not in {"fail", "pack"} or thinking_mode not in {"preserve", "strip", "require"} or tokenizer_path is None or expected_tokenizer_sha256 is None:
        raise LoraGateError("gate3", "Gate 3 requires pinned tokenizer_path, expected_tokenizer_sha256, template, and valid policies")
    tok, cache = _load_pinned_bpe_tokenizer(tokenizer_path, expected_tokenizer_sha256), {}
    lines = [ln for ln in _read_nf(jsonl_path, "gate3").decode("utf-8", errors="strict").splitlines() if ln.strip()]
    if not lines:
        raise LoraGateError("gate3", f"SFT dataset {jsonl_path} is empty")
    formatted, lengths = [], []
    for idx, line in enumerate(lines):
        row = loads_strict_ijson(line)
        if not isinstance(row, dict):
            raise LoraGateError("gate3", f"SFT line {idx + 1} must be JSON object")
        if isinstance(row.get("text"), str):
            txt = str(row["text"])
        elif isinstance(row.get("messages"), list) and all(
            isinstance(m, Mapping) and isinstance(m.get("role"), str) and ("content" in m or bool(m.get("tool_calls")))
            for m in row["messages"]
        ):
            try:
                txt = render_qwen3_ck_v1_messages(
                    row["messages"],
                    add_generation_prompt=False,
                    template_path=QWEN3_CK_V1_TEMPLATE_PATH,
                    expected_sha256=chat_template_sha256,
                )
            except ChatTemplateIntegrityError as exc:
                raise LoraGateError("gate3", str(exc)) from exc
        else:
            raise LoraGateError("gate3", "SFT row must contain 'text' or valid 'messages'")
        spans = _ASSISTANT_SPAN_RE.findall(txt)
        if not spans or not any(s.strip() for s in spans) or (thinking_mode == "require" and not any("<think>" in s and "</think>" in s for s in spans)):
            raise LoraGateError("gate3", "SFT row missing non-empty assistant span or required <think> block")
        txt = _THINK_RE.sub("", txt) if thinking_mode == "strip" else txt
        formatted.append(txt); lengths.append(len(_encode_bpe(txt, tok, cache)))
    if (over := [i for i, tl in enumerate(lengths) if tl > n_ctx]):
        raise LoraGateError("gate3", f"{len(over)} SFT row(s) exceed n_ctx={n_ctx}")
    pack_bounds: list[int] = []
    if overflow_policy == "pack":
        packed, cur = [], []
        def _flush() -> None:
            ch = "\n".join(cur)
            if len(_encode_bpe(ch, tok, cache)) > n_ctx or not _ASSISTANT_SPAN_RE.search(ch):
                raise LoraGateError("gate3", "packed chunk failed post-pack validation")
            packed.append(ch); pack_bounds.append(len(packed))
        for txt in formatted:
            if cur and len(_encode_bpe("\n".join(cur + [txt]), tok, cache)) > n_ctx:
                _flush(); cur = [txt]
            else:
                cur.append(txt)
        if cur:
            _flush()
        formatted = packed
    sl, n = sorted(lengths), len(lengths)
    qi = lambda p: sl[min(n - 1, max(0, int(math.ceil(p * n)) - 1))]
    order = sorted(range(len(formatted)), key=lambda i: blake3.blake3(f"ck-sft-split-v1:{seed}:{i}".encode()).digest())
    nv = 0 if len(order) < 2 else max(1, int(round(len(order) * val_fraction)))
    val_rows, train_rows = [formatted[i] for i in order[:nv]], [formatted[i] for i in order[nv:]]
    tp = vp = None
    if out_dir is not None:
        assert_no_symlink_components(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        tp, vp = out_dir / "train.jsonl", out_dir / "val.jsonl"
        atomic_write_bytes(tp, "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in train_rows).encode("utf-8"))
        atomic_write_bytes(vp, "".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in val_rows).encode("utf-8"))
    return {"histogram": {"row_count": n, "p50": qi(0.50), "p95": qi(0.95), "p99": qi(0.99), "max": sl[-1], "over_limit_count": 0}, "train_count": len(train_rows), "val_count": len(val_rows), "pack_boundaries": pack_bounds, "train_path": str(tp) if tp else None, "val_path": str(vp) if vp else None, "chat_template_sha256": chat_template_sha256, "tokenizer_sha256": tok[4], "dataset_blake3": blake3.blake3("".join(formatted).encode("utf-8")).hexdigest()}


def resolve_flash_attn_policy(backend: str, engine: str) -> bool:
    return not (engine == "gguf-native" and backend.lower() == "metal")


def validate_rpc_endpoints(rpc_endpoints: Sequence[str], *, allow_loopback_rpc_tunnel: bool = False) -> list[str]:
    if not rpc_endpoints:
        return []
    if not allow_loopback_rpc_tunnel:
        raise LoraGateError("gate6", "ggml-rpc is disabled by default; pass --allow-loopback-rpc-tunnel")
    out: list[str] = []
    for ep in rpc_endpoints:
        s = ep.strip()
        host, port_s = (s[1:].split("]:", 1) if s.startswith("[") and "]:" in s else (s.rsplit(":", 1) if ":" in s else ("", "")))
        if not port_s.isdigit() or not (1 <= int(port_s) <= 65535):
            raise LoraGateError("gate6", f"invalid RPC endpoint {ep!r}")
        try:
            addr = ipaddress.ip_address(host)
        except ValueError as exc:
            raise LoraGateError("gate6", f"RPC host must be literal loopback IP: {host!r}") from exc
        if not addr.is_loopback:
            raise LoraGateError("gate6", f"non-loopback RPC host {host!r} rejected")
        out.append(s)
    return out


@dataclass
class AccumulationBoundaryController:
    grad_accum_steps: int; micro_step: int = 0; global_step: int = 0; stop_after_step: bool = False
    at_boundary = property(lambda self: self.micro_step == 0)

    def __post_init__(self) -> None:
        if self.grad_accum_steps < 1:
            raise LoraGateError("gate5", "grad_accum_steps must be >= 1")

    def request_graceful_stop(self) -> None:
        self.stop_after_step = True

    def on_micro_step_complete(self) -> bool:
        self.micro_step += 1
        if self.micro_step >= self.grad_accum_steps:
            self.micro_step = 0; self.global_step += 1; return True
        return False


def _group_lora_descs(ts: Sequence[dict[str, Any]]) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    g: dict[str, dict[str, dict[str, Any]]] = {}
    for d in ts:
        bl, s = canonical_layer_base_from_lora_name(str(d["name"])); g.setdefault(bl, {})[s] = d
    return {k: (v["a"], v["b"]) for k, v in g.items()}


def parse_strict_adapter_config(cfg: Any, *, allow_patterns: bool = False, gate: str = "lora") -> tuple[int, float, bool, dict[str, int], dict[str, float]]:
    if not isinstance(cfg, dict):
        raise LoraGateError(gate, "adapter_config.json must be a JSON object")
    dora, rsl, r_v, a_v = cfg.get("use_dora", False), cfg.get("use_rslora", False), cfg.get("r"), cfg.get("lora_alpha")
    if not isinstance(dora, bool) or dora or not isinstance(rsl, bool) or str(cfg.get("init_lora_weights", "")).lower() in {"pissa", "olora"}:
        raise LoraGateError(gate, "unsupported or non-boolean use_dora/use_rslora/init_lora_weights in adapter_config.json")
    if not isinstance(r_v, int) or isinstance(r_v, bool) or r_v < 1 or isinstance(a_v, bool) or not isinstance(a_v, (int, float)) or not math.isfinite(float(a_v)) or float(a_v) <= 0.0:
        raise LoraGateError(gate, f"invalid strict r={r_v!r} or lora_alpha={a_v!r} in adapter_config.json")
    rp_raw, ap_raw = cfg.get("rank_pattern"), cfg.get("alpha_pattern")
    if (not allow_patterns and (rp_raw or ap_raw)) or (rp_raw is not None and not isinstance(rp_raw, dict)) or (ap_raw is not None and not isinstance(ap_raw, dict)):
        raise LoraGateError(gate, "invalid or unsupported rank_pattern/alpha_pattern")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (rp_raw or {}).values()) or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0 for v in (ap_raw or {}).values()):
        raise LoraGateError(gate, "non-strict rank_pattern or alpha_pattern values")
    return r_v, float(a_v), rsl, {str(k): v for k, v in (rp_raw or {}).items()}, {str(k): float(v) for k, v in (ap_raw or {}).items()}


def capture_rng_state_tensors(seed: int | None = None) -> dict[str, TensorData]:
    import numpy as np
    _, words, _ = (random.Random(seed) if seed is not None else random).getstate()
    st = np.random.default_rng(seed).bit_generator.state["state"]
    src = str(seed).encode() if seed is not None else secrets.token_bytes(32)
    _u8 = lambda tag: TensorData("U8", (32,), blake3.blake3(b"ck-rng-v1:" + tag + src).digest(length=31) + b"\x01")
    return {"python_rng": tensor_from_ints([int(w) for w in words], (625,), "U32"), "numpy_rng": TensorData("U8", (32,), int(st["state"]).to_bytes(16, "little") + int(st["inc"]).to_bytes(16, "little")), "torch_cpu_rng": _u8(b"torch_cpu:"), "device_rng": _u8(b"device:"), "dataloader_rng": _u8(b"dataloader:")}


def _validate_rng_state_tensors(rng_tensors: Mapping[str, TensorData]) -> None:
    keys = set(rng_tensors)
    if keys != _RNG_ALLOWED_KEYS:
        raise LoraGateError("gate5", f"rng_state must contain all 5 RNG tensors {sorted(_RNG_ALLOWED_KEYS)}, got {sorted(keys)}")
    py_t, np_t = rng_tensors["python_rng"], rng_tensors["numpy_rng"]
    if py_t.dtype != "U32" or py_t.shape != (625,) or np_t.dtype != "U8" or np_t.shape != (32,) or not any(np_t.data):
        raise LoraGateError("gate5", "python_rng must be U32[625] and numpy_rng non-zero U8[32]")
    words = struct.unpack("<625I", py_t.data)
    if words[-1] > 624 or not any(words[:-1]) or any(rng_tensors[k].dtype != "U8" or len(rng_tensors[k].shape) != 1 or rng_tensors[k].numel < 16 or not any(rng_tensors[k].data) for k in ("torch_cpu_rng", "device_rng", "dataloader_rng")):
        raise LoraGateError("gate5", "invalid MT19937 or torch/device/dataloader RNG state tensor")


def _check_moment(td: TensorData, shp: tuple[int, ...], dtypes: set[str], nonneg: bool, step: int, label: str) -> None:
    if td.dtype not in dtypes or td.shape != shp or td.numel == 0:
        raise LoraGateError("gate5", f"{label} shape/dtype mismatch")
    vals = tensor_to_f64_list(td)
    if nonneg and (any(v < 0.0 for v in vals) or (step > 0 and not any(v > 0.0 for v in vals))):
        raise LoraGateError("gate5", f"{label} negative or all-zero variance at step {step}")


def _check_step_tensor(td: TensorData, expected_step: int, key: str) -> None:
    if td.shape not in {(), (1,)} or td.dtype != "I64":
        raise LoraGateError("gate5", f"invalid step tensor {key!r}: strict I64 required")
    v = int(struct.unpack("<q", td.data)[0])
    if v < 0 or v != expected_step:
        raise LoraGateError("gate5", f"optimizer step {v!r} != global_step {expected_step} for {key!r}")


def _validate_optimizer_state_tensors(opt_kind: str, opt_tensors: Mapping[str, TensorData], adapter_shapes: Mapping[str, tuple[int, int]], *, global_step: int) -> None:
    if not opt_tensors or opt_kind not in {"adamw_fp32", "ggml_adamw_fp32", "paged_adamw_8bit"}:
        raise LoraGateError("gate5", f"empty or unsupported optimizer_kind={opt_kind!r}")
    by_p: dict[str, dict[str, TensorData]] = {}
    for name, td in opt_tensors.items():
        if "." not in name:
            raise LoraGateError("gate5", f"malformed optimizer tensor key {name!r}")
        raw_p, suf = name.rsplit(".", 1)
        try:
            bw, side = canonical_layer_base_from_lora_name(raw_p)
        except ArtifactValidationError as exc:
            raise LoraGateError("gate5", f"optimizer key {name!r} not a canonical LoRA parameter") from exc
        cp = f"{bw}.lora_{side}"
        if suf in by_p.setdefault(cp, {}):
            raise LoraGateError("gate5", f"duplicate optimizer alias {cp}.{suf}")
        by_p[cp][suf] = td
    if set(by_p) != set(adapter_shapes):
        raise LoraGateError("gate5", f"optimizer parameter bijection failed: {sorted(by_p)} != {sorted(adapter_shapes)}")
    for cp, sm in sorted(by_p.items()):
        shp, n = adapter_shapes[cp], math.prod(adapter_shapes[cp])
        if opt_kind == "adamw_fp32":
            if set(sm) != {"exp_avg", "exp_avg_sq", "step"}:
                raise LoraGateError("gate5", f"adamw_fp32 for {cp} incomplete")
            _check_moment(sm["exp_avg"], shp, {"F32"}, False, global_step, f"{cp}.exp_avg")
            _check_moment(sm["exp_avg_sq"], shp, {"F32"}, True, global_step, f"{cp}.exp_avg_sq")
            _check_step_tensor(sm["step"], global_step, f"{cp}.step")
        elif opt_kind == "ggml_adamw_fp32":
            if set(sm) != {"grad_m", "grad_v"}:
                raise LoraGateError("gate5", f"ggml_adamw_fp32 for {cp} incomplete")
            _check_moment(sm["grad_m"], shp, {"F32"}, False, global_step, f"{cp}.grad_m")
            _check_moment(sm["grad_v"], shp, {"F32"}, True, global_step, f"{cp}.grad_v")
        else:
            nb = max(1, (n + 255) // 256)
            if set(sm) != set(PAGED_ADAMW_8BIT_DTYPES) or any(sm[k].dtype != dt for k, dt in PAGED_ADAMW_8BIT_DTYPES.items()) or any(sm[k].shape != shp for k in ("state1", "state2")) or any(sm[k].shape != (256,) for k in ("qmap1", "qmap2")):
                raise LoraGateError("gate5", f"paged_adamw_8bit for {cp} invalid")
            for sk in ("absmax1", "absmax2"):
                _check_moment(sm[sk], (nb,), {"F32"}, True, global_step, f"{cp}.{sk}")
            for sk in ("qmap1", "qmap2"):
                tensor_to_f64_list(sm[sk])
            _check_step_tensor(sm["step"], global_step, f"{cp}.step")


def export_lora_to_gguf(input_adapter: Path, out_gguf_path: Path, *, base_gguf_path: Path | None = None, architecture: str = "qwen3", base_model_sha256: str | None = None, no_clobber: bool = False, dir_fd: int | None = None, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    try:
        assert_no_symlink_components(input_adapter)
    except ArtifactValidationError as exc:
        raise LoraGateError("export-gguf", str(exc)) from exc
    if input_adapter.is_dir():
        _reject_bad_children(input_adapter, "export-gguf")
        st_path, cfg_path = input_adapter / "adapter_model.safetensors", input_adapter / "adapter_config.json"
    elif input_adapter.suffix.lower() == ".safetensors":
        st_path, cfg_path = input_adapter, input_adapter.parent / "adapter_config.json"
    else:
        raise LoraGateError("export-gguf", f"expected dir or .safetensors, got {input_adapter.name!r}")
    rank, alpha, rsl, _, _ = parse_strict_adapter_config(loads_strict_ijson(_read_nf(cfg_path, "export-gguf")), allow_patterns=False, gate="export-gguf")
    base_shapes = {}
    if base_gguf_path is not None:
        hdr = parse_gguf_header(_read_nf(base_gguf_path, "export-gguf"), skip_large_arrays=True)
        if (ba := str(hdr["metadata"].get("general.architecture", "")).lower()) and ba != architecture.lower():
            raise LoraGateError("export-gguf", f"base architecture {ba!r} != {architecture!r}")
        base_shapes = {str(d["name"]): [int(x) for x in d["dims"]] for d in hdr["tensors"]}
    _, st_tensors = read_safetensors(_read_nf(st_path, "export-gguf"))
    _validate_lora_pairs(st_tensors, expected_rank=rank, gate="export-gguf")
    gguf_t = {}
    for pname, td in sorted(st_tensors.items()):
        gn, (rows, cols) = peft_to_gguf_lora_name(pname), td.shape
        td = tensor_from_floats(tensor_to_f64_list(td), td.shape, "F32") if td.dtype != "F32" else td
        gd, (bw, side) = [cols, rows], gn.rsplit(".lora_", 1)
        if bw in base_shapes and ((side == "a" and gd[0] != base_shapes[bw][0]) or (side == "b" and gd[1] != base_shapes[bw][1])):
            raise LoraGateError("export-gguf", f"{gn} dimensions mismatch base")
        gguf_t[gn] = (td, gd)
    eff_a = float(alpha * math.sqrt(rank)) if rsl else float(alpha)
    kv: dict[str, tuple[int, Any]] = {"general.architecture": (GGUF_TYPE_STRING, architecture.lower()), "general.type": (GGUF_TYPE_STRING, "adapter"), "general.file_type": (GGUF_TYPE_UINT32, 0), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32), "adapter.type": (GGUF_TYPE_STRING, "lora"), "adapter.lora.alpha": (GGUF_TYPE_FLOAT32, eff_a), "ck.lora.rank": (GGUF_TYPE_UINT32, rank), "ck.lora.raw_alpha": (GGUF_TYPE_FLOAT32, float(alpha)), "ck.lora.use_rslora": (GGUF_TYPE_BOOL, rsl)}
    if base_model_sha256:
        if not _HEX64_RE.match(base_model_sha256):
            raise LoraGateError("export-gguf", f"invalid base_model_sha256 {base_model_sha256!r}")
        kv["ck.base_model_sha256"] = (GGUF_TYPE_STRING, base_model_sha256)
    raw = write_gguf_v3(kv, gguf_t, alignment=32)
    val = validate_gguf_bytes(raw, require_v3=True)
    atomic_write_bytes(out_gguf_path, raw, no_clobber=no_clobber, dir_fd=dir_fd, pre_publish_check=pre_publish_check, published=published)
    return {"output_path": str(out_gguf_path), "tensor_count": val["tensor_count"], "effective_alpha": eff_a, "use_rslora": rsl, **file_digests(raw)}


def export_gguf_to_safetensors(gguf_path: Path, out_dir: Path) -> dict[str, Any]:
    meta, g_t = read_gguf_tensors(_read_nf(gguf_path, "export-safetensors"), require_v3=True)
    st_t = {gguf_to_peft_lora_name(gn): td for gn, (td, _) in sorted(g_t.items())}
    _validate_lora_pairs(st_t, gate="export-safetensors")
    inf_r = next((int(td.shape[0]) for gn, (td, _) in g_t.items() if gn.endswith(".lora_a")), 16)
    rank, rsl, eff_a = int(meta.get("ck.lora.rank", inf_r)), bool(meta.get("ck.lora.use_rslora", False)), float(meta.get("adapter.lora.alpha", float(inf_r)))
    cfg: dict[str, Any] = {"peft_type": "LORA", "r": rank, "lora_alpha": float(meta.get("ck.lora.raw_alpha", eff_a / math.sqrt(rank) if rsl else eff_a)), "use_rslora": rsl, "target_modules": sorted({k.split(".")[-3] for k in st_t}), "bias": "none", **({"base_model_sha256": str(meta["ck.base_model_sha256"])} if "ck.base_model_sha256" in meta else {})}
    assert_no_symlink_components(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    st_b, cfg_b = write_safetensors(st_t, metadata={"format": "pt", "license": "Apache-2.0"}), (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(out_dir / "adapter_model.safetensors", st_b); atomic_write_bytes(out_dir / "adapter_config.json", cfg_b)
    return {"output_dir": str(out_dir), "tensor_count": len(st_t), "adapter_model.safetensors": file_digests(st_b), "adapter_config.json": file_digests(cfg_b)}


def _required_checkpoint_files(engine: str) -> tuple[str, ...]:
    return ("adapter_model.safetensors", "adapter_config.json", "model.gguf", "optimizer.gguf" if engine == "gguf-native" else "optimizer.safetensors", "rng_state.safetensors")


def save_boundary_checkpoint(checkpoints_root: Path, *, global_step: int, micro_step_in_accum: int, engine: str, adapter_tensors: Mapping[str, TensorData], adapter_config: Mapping[str, Any], optimizer_kind: str, optimizer_tensors: Mapping[str, TensorData], rng_tensors: Mapping[str, TensorData], metadata: Mapping[str, Any], overwrite: bool = False) -> Path:
    if micro_step_in_accum != 0 or engine not in {"gguf-native", "torch-qlora"} or (engine == "gguf-native") != (optimizer_kind == "ggml_adamw_fp32"):
        raise LoraGateError("gate5", "invalid mid-accum, engine, or optimizer_kind")
    assert_no_symlink_components(checkpoints_root)
    ad_shapes = _validate_lora_pairs(adapter_tensors, expected_rank=int(metadata["lora_rank"]), gate="gate5")
    _validate_optimizer_state_tensors(optimizer_kind, optimizer_tensors, ad_shapes, global_step=int(global_step))
    _validate_rng_state_tensors(rng_tensors)
    checkpoints_root.mkdir(parents=True, exist_ok=True)
    final_dir = checkpoints_root / f"step_{global_step:08d}"
    if final_dir.exists() and not overwrite:
        raise LoraGateError("gate5", f"checkpoint destination {final_dir} already exists")
    tmp_dir, bak_dir = Path(tempfile.mkdtemp(dir=str(checkpoints_root), prefix=f".tmp_step_{global_step:08d}_")), checkpoints_root / f".bak_step_{global_step:08d}_{secrets.token_hex(6)}"
    try:
        atomic_write_bytes(tmp_dir / "adapter_model.safetensors", write_safetensors(adapter_tensors, metadata={"format": "pt", "license": "Apache-2.0"}))
        atomic_write_bytes(tmp_dir / "adapter_config.json", (json.dumps({**dict(adapter_config), "base_model_sha256": str(metadata["base_model_sha256"])}, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        export_lora_to_gguf(tmp_dir, tmp_dir / "model.gguf", base_model_sha256=str(metadata["base_model_sha256"]))
        if engine == "gguf-native":
            okv = {"general.architecture": (GGUF_TYPE_STRING, "qwen3"), "general.type": (GGUF_TYPE_STRING, "optimizer"), "general.file_type": (GGUF_TYPE_UINT32, 0), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "optimizer.iteration": (GGUF_TYPE_UINT32, int(global_step)), "optimizer.loss_scale": (GGUF_TYPE_FLOAT32, float(metadata["optimizer_loss_scale"]))}
            atomic_write_bytes(tmp_dir / "optimizer.gguf", write_gguf_v3(okv, {k: (td, list(reversed(td.shape))) for k, td in optimizer_tensors.items()}, alignment=32))
        else:
            atomic_write_bytes(tmp_dir / "optimizer.safetensors", write_safetensors(optimizer_tensors, metadata={"optimizer_kind": optimizer_kind}))
        atomic_write_bytes(tmp_dir / "rng_state.safetensors", write_safetensors(rng_tensors, metadata={"kind": "rng_state"}))
        full_meta = {**metadata, "schema": "common-knowledge.local-checkpoint-meta.v1", "engine": engine, "optimizer_kind": optimizer_kind, "global_step": int(global_step), "files": {fn: file_digests((tmp_dir / fn).read_bytes()) for fn in _required_checkpoint_files(engine)}}
        _META_VALIDATOR.validate(full_meta)
        atomic_write_bytes(tmp_dir / "local_checkpoint_meta.json", (json.dumps(full_meta, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        fsync_dir(tmp_dir)
        moved = final_dir.exists()
        if moved:
            os.replace(final_dir, bak_dir)
        try:
            os.replace(tmp_dir, final_dir); fsync_dir(checkpoints_root)
        except Exception:
            if moved and bak_dir.exists() and not final_dir.exists():
                os.replace(bak_dir, final_dir)
            raise
        if moved and bak_dir.exists():
            shutil.rmtree(bak_dir)
        return final_dir
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise


def load_boundary_checkpoint(checkpoint_dir: Path) -> dict[str, Any]:
    if not checkpoint_dir.is_dir():
        raise LoraGateError("gate5-resume", f"invalid checkpoint directory: {checkpoint_dir}")
    _reject_bad_children(checkpoint_dir, "gate5-resume")
    meta = loads_strict_ijson(_read_nf(checkpoint_dir / "local_checkpoint_meta.json", "gate5-resume"))
    _META_VALIDATOR.validate(meta)
    req, decl = set(_required_checkpoint_files(str(meta["engine"]))), set(meta["files"])
    if any(not _SAFE_CHILD_RE.match(k) or k in {".", ".."} for k in decl) or decl != req:
        raise LoraGateError("gate5-resume", f"checkpoint files set {sorted(decl)} != required {sorted(req)}")
    for fn, exp in meta["files"].items():
        raw = _read_nf(checkpoint_dir / fn, "gate5-resume")
        if file_digests(raw) != exp:
            raise LoraGateError("gate5-resume", f"integrity mismatch for {fn!r}")
        validate_safetensors_bytes(raw) if fn.endswith(".safetensors") else (validate_gguf_bytes(raw, require_v3=True) if fn.endswith(".gguf") else None)
    cfg = loads_strict_ijson(_read_nf(checkpoint_dir / "adapter_config.json", "gate5-resume"))
    cr, ca, crsl, _, _ = parse_strict_adapter_config(cfg, allow_patterns=True, gate="gate5-resume")
    if cr != int(meta["lora_rank"]) or not math.isclose(ca, float(meta["lora_alpha"])) or crsl != bool(meta["use_rslora"]) or cfg.get("base_model_sha256") != meta["base_model_sha256"]:
        raise LoraGateError("gate5-resume", "adapter_config.json disagrees with local_checkpoint_meta.json")
    st_p, gg_p = checkpoint_dir / "adapter_model.safetensors", checkpoint_dir / "model.gguf"
    st_raw, gg_raw = _read_nf(st_p, "gate5-resume"), _read_nf(gg_p, "gate5-resume")
    _, adapter_t = read_safetensors(st_raw)
    ad_shapes = _validate_lora_pairs(adapter_t, expected_rank=int(meta["lora_rank"]), gate="gate5-resume")
    _validate_lora_pairs({k: td for k, (td, _) in read_gguf_tensors(gg_raw, require_v3=True)[1].items()}, expected_rank=int(meta["lora_rank"]), gate="gate5-resume")
    sh, gh = parse_safetensors_header_prefix(st_raw, total_size=len(st_raw)), parse_gguf_header(gg_raw, require_v3=True, total_size=len(gg_raw))
    if canonical_adapter_sha256("safetensors", st_p, int(sh["data_start_offset"]), _group_lora_descs(sh["tensors"])) != canonical_adapter_sha256("gguf", gg_p, int(gh["data_start_offset"]), _group_lora_descs(gh["tensors"])):
        raise LoraGateError("gate5-resume", "model.gguf and adapter_model.safetensors canonical SHA-256 disagree")
    _, rng_t = read_safetensors(_read_nf(checkpoint_dir / "rng_state.safetensors", "gate5-resume"))
    _validate_rng_state_tensors(rng_t)
    if meta["engine"] == "gguf-native":
        om, g_opt = read_gguf_tensors(_read_nf(checkpoint_dir / "optimizer.gguf", "gate5-resume"), require_v3=True)
        if int(om.get("optimizer.iteration", -1)) != int(meta["global_step"]) or not math.isclose(float(om.get("optimizer.loss_scale", -1.0)), float(meta["optimizer_loss_scale"]), rel_tol=1e-5):
            raise LoraGateError("gate5-resume", "optimizer.gguf iteration/loss_scale disagrees with metadata")
        opt_t = {k: td for k, (td, _) in g_opt.items()}
    else:
        _, opt_t = read_safetensors(_read_nf(checkpoint_dir / "optimizer.safetensors", "gate5-resume"))
    _validate_optimizer_state_tensors(str(meta["optimizer_kind"]), opt_t, ad_shapes, global_step=int(meta["global_step"]))
    return {"metadata": meta, "adapter_tensors": adapter_t, "optimizer_tensors": opt_t, "rng_tensors": rng_t}


def plan_lora_training(*, engine: str, base_model: str, n_ctx: int, n_batch: int | None = None, n_ubatch: int | None = None, rank: int = 16, alpha: float = 32.0, backend: str = "cpu", quant: str | None = None, activation_checkpointing: bool = True, chunked_ce_size: int = 512, vram_gib: float | None = None, free_disk_gib: float | None = None, data_path: Path | None = None, out_dir: Path | None = None, overflow_policy: str = "fail", thinking_mode: str = "preserve", seed: int = 202601, rpc_endpoints: Sequence[str] = (), allow_loopback_rpc_tunnel: bool = False, calibration_path: Path | None = None, finetune_bin: str = "llama-finetune-lora", runner_cmd: Sequence[str] = (), tokenizer_path: Path | None = None, expected_tokenizer_sha256: str | None = None) -> dict[str, Any]:
    if engine not in {"gguf-native", "torch-qlora"} or n_ctx not in VALID_QWEN3_CONTEXTS or rank < 1 or not math.isfinite(alpha) or alpha <= 0.0:
        raise LoraGateError("gate2", f"invalid engine={engine!r}, n_ctx={n_ctx}, rank={rank}, or alpha={alpha}")
    rpc_ok = validate_rpc_endpoints(rpc_endpoints, allow_loopback_rpc_tunnel=allow_loopback_rpc_tunnel)
    sft = prepare_sft_dataset(data_path, n_ctx=n_ctx, overflow_policy=overflow_policy, thinking_mode=thinking_mode, seed=seed, out_dir=(out_dir / "dataset" if out_dir else None), tokenizer_path=tokenizer_path, expected_tokenizer_sha256=expected_tokenizer_sha256) if data_path else None
    train_arg = (sft["train_path"] if (sft and sft.get("train_path")) else (str(data_path) if data_path else None))
    if engine == "gguf-native":
        eb, eub = (n_ctx if n_batch is None else n_batch), (n_ctx if n_ubatch is None else n_ubatch)
        validate_gguf_microbatch_invariant(n_ctx, eb, eub)
        if Path(base_model).exists():
            verify_pure_training_gguf(Path(base_model))
        fa = resolve_flash_attn_policy(backend, engine)
        fit_r = evaluate_fit(base_model, mode="train-lora-gguf", context_length=n_ctx, backend=backend, quant=(quant or "Q4_0"), grad_ckpt=False, flash_attn=fa, lora_rank=rank, vram_gib=vram_gib, free_disk_gib=free_disk_gib, calibration_path=calibration_path)
        if not fit_r["execution_allowed"]:
            raise LoraGateError("fit-preflight", f"ck fit refused gguf-native ({fit_r['verdict']})", exit_code=int(fit_r["exit_code"]))
        argv = [finetune_bin, "-m", base_model, "-c", str(n_ctx), "-b", str(eb), "-ub", str(eub), "--lora-rank", str(rank), "--lora-alpha", str(alpha), "--lora-modules", ",".join(ALL7_GGUF_MODULES), "--assistant-loss-only", "--lora-seed", str(seed), *(["--train-flash-attn"] if fa else ["-fa", "off"]), *(["-f", train_arg] if train_arg else []), *(["--checkpoint-out", str(out_dir / "model.gguf")] if out_dir else []), *(["--rpc", ",".join(rpc_ok)] if rpc_ok else [])]
        return {"schema": "common-knowledge.lora-plan.v1", "engine": "gguf-native", "n_ctx": n_ctx, "n_batch": eb, "n_ubatch": eub, "flash_attn": fa, "rpc_endpoints": rpc_ok, "argv": argv, "fit_receipt": fit_r, "sft_summary": sft}
    eq = (quant or "NF4").upper()
    if not activation_checkpointing or eq not in {"NF4", "BF16"} or chunked_ce_size < 1:
        raise LoraGateError("torch-qlora", "torch-qlora requires activation_checkpointing=True, quant in NF4|BF16, chunked_ce_size >= 1")
    opt_k = "paged_adamw_8bit" if eq == "NF4" else "adamw_fp32"
    fit_r = evaluate_fit(base_model, mode="train-lora-torch", context_length=n_ctx, backend=backend, quant=eq, grad_ckpt=True, flash_attn=True, lora_rank=rank, optimizer=opt_k, vram_gib=vram_gib, free_disk_gib=free_disk_gib, calibration_path=calibration_path)
    if not fit_r["execution_allowed"]:
        raise LoraGateError("fit-preflight", f"ck fit refused torch-qlora ({fit_r['verdict']})", exit_code=int(fit_r["exit_code"]))
    argv = [*runner_cmd, *(["--train-data", train_arg] if runner_cmd and train_arg else []), *(["--out-dir", str(out_dir)] if runner_cmd and out_dir else [])]
    return {"schema": "common-knowledge.lora-plan.v1", "engine": "torch-qlora", "base_model": base_model, "quant": eq, "n_ctx": n_ctx, "lora_rank": rank, "lora_alpha": alpha, "target_modules": list(ALL7_HF_MODULES), "activation_checkpointing": True, "chunked_ce_size": chunked_ce_size, "optimizer": opt_k, "argv": argv, "zero_pickle_exporter": "ck lora export-gguf", "ring3_accel_plugins": discover_accel_plugins(), "fit_receipt": fit_r, "sft_summary": sft}


def _exec_trainer_and_verify(argv: list[str], out_dir: Path | None, *, disallow_same_as: Path | None = None) -> tuple[Path, dict[str, float], str]:
    if out_dir is None:
        raise LoraTrainingError("train-output", "--out-dir is required for execution", exit_code=2)
    try:
        assert_no_symlink_components(out_dir)
    except ArtifactValidationError as exc:
        raise LoraTrainingError("train-output", str(exc), exit_code=2) from exc
    if disallow_same_as is not None and out_dir.resolve() == disallow_same_as.resolve():
        raise LoraTrainingError("train-output", "resume --out-dir must differ from checkpoint_dir", exit_code=2)
    out_dir.mkdir(parents=True, exist_ok=True)
    if any((out_dir / fn).exists() or (out_dir / fn).is_symlink() for fn in ("adapter_model.safetensors", "model.gguf")):
        raise LoraTrainingError("train-output", f"refusing pre-existing stale output artifact in {out_dir}", exit_code=2)
    if not argv:
        raise LoraTrainingError("engine", "no executable runner configured", exit_code=EXIT_ENGINE_MISSING)
    found = str(Path(argv[0])) if (Path(argv[0]).is_file() and os.access(argv[0], os.X_OK)) else shutil.which(argv[0])
    if not found:
        raise LoraTrainingError("engine", f"training engine executable not found: {argv[0]!r}", exit_code=EXIT_ENGINE_MISSING)
    argv[0] = found
    env = {**{k: v for k, v in os.environ.items() if k not in {"http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"}}, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "DO_NOT_TRACK": "1"}
    proc = subprocess.run(argv, shell=False, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise LoraTrainingError("engine", f"trainer exited {proc.returncode}: {proc.stderr.strip()[:300]}", exit_code=proc.returncode)
    try:
        _reject_bad_children(out_dir, "train-output")
        sp, gp = out_dir / "adapter_model.safetensors", out_dir / "model.gguf"
        if not sp.is_file() and not gp.is_file():
            raise LoraTrainingError("train-output", f"trainer exited 0 without producing adapter_model.safetensors or model.gguf in {out_dir}")
        def _check_out(tmap: Mapping[str, TensorData]) -> dict[str, float]:
            _validate_lora_pairs(tmap, gate="train-output")
            tot_sq = sum(v * v for td in tmap.values() for v in tensor_to_f64_list(td))
            if not math.isfinite(tot_sq) or tot_sq <= 0.0:
                raise LoraTrainingError("train-output", "trained LoRA adapter has zero or non-finite total L2 norm")
            return verify_step1_gradient_canary(tmap)
        canary: dict[str, float] = {}
        raw_st = raw_gg = None
        if sp.is_file():
            raw_st = _read_nf(sp, "train-output"); validate_safetensors_bytes(raw_st)
            canary = _check_out(read_safetensors(raw_st)[1])
        if gp.is_file():
            raw_gg = _read_nf(gp, "train-output"); validate_gguf_bytes(raw_gg, require_v3=True)
            c_gg = _check_out({k: td for k, (td, _) in read_gguf_tensors(raw_gg, require_v3=True)[1].items()})
            canary = canary or c_gg
        if raw_st is not None and raw_gg is not None:
            sh = parse_safetensors_header_prefix(raw_st, total_size=len(raw_st))
            gh = parse_gguf_header(raw_gg, require_v3=True, total_size=len(raw_gg))
            if canonical_adapter_sha256("safetensors", sp, int(sh["data_start_offset"]), _group_lora_descs(sh["tensors"])) != canonical_adapter_sha256("gguf", gp, int(gh["data_start_offset"]), _group_lora_descs(gh["tensors"])):
                raise LoraTrainingError("train-output", "adapter_model.safetensors and model.gguf canonical SHA-256 disagree")
    except LoraTrainingError:
        raise
    except (LoraGateError, ArtifactValidationError, ValueError) as exc:
        raise LoraTrainingError(getattr(exc, "gate", "train-output"), str(exc), exit_code=getattr(exc, "exit_code", 2)) from exc
    return out_dir, canary, proc.stdout[:2000]


def run_lora_training(plan: Mapping[str, Any], *, out_dir: Path | None = None) -> dict[str, Any]:
    argv = list(plan.get("argv") or [])
    if out_dir is not None and argv:
        if plan["engine"] == "gguf-native" and "--checkpoint-out" not in argv:
            argv.extend(["--checkpoint-out", str(out_dir / "model.gguf")])
        elif plan["engine"] == "torch-qlora" and "--out-dir" not in argv:
            argv.extend(["--out-dir", str(out_dir)])
    od, canary, stdout = _exec_trainer_and_verify(argv, out_dir)
    return {"status": "COMPLETED", "engine": plan["engine"], "out_dir": str(od), "returncode": 0, "canary_norms": canary, "stdout": stdout}


def run_lora_resume(checkpoint_dir: Path, *, out_dir: Path | None = None, finetune_bin: str = "llama-finetune-lora", runner_cmd: Sequence[str] = ()) -> dict[str, Any]:
    meta = load_boundary_checkpoint(checkpoint_dir)["metadata"]
    if runner_cmd:
        argv = [str(x) for x in runner_cmd] + ["--resume-from", str(checkpoint_dir), *(["--out-dir", str(out_dir)] if out_dir else [])]
    elif meta["engine"] == "gguf-native":
        c = str(meta["context_length"])
        argv = [finetune_bin, "--checkpoint-in", str(checkpoint_dir / "model.gguf"), "--optimizer-in", str(checkpoint_dir / "optimizer.gguf"), *(["--checkpoint-out", str(out_dir / "model.gguf")] if out_dir else []), "-c", c, "-b", c, "-ub", c]
    else:
        raise LoraTrainingError("engine", "torch-qlora resume requires --runner-cmd executable", exit_code=EXIT_ENGINE_MISSING)
    od, canary, _ = _exec_trainer_and_verify(argv, out_dir, disallow_same_as=checkpoint_dir)
    return {"status": "RESUMED", "checkpoint_dir": str(checkpoint_dir), "out_dir": str(od), "global_step": meta["global_step"], "engine": meta["engine"], "returncode": 0, "canary_norms": canary}
