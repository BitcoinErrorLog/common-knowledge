# SPDX-License-Identifier: Apache-2.0
"""Ring 1 Apache-2.0 DiLoCo + SparseLoCo runner, per-slot PyTorch DiLoCo, ModelArchSpec forward/grad, Feistel stream, churn, and hygiene."""

from __future__ import annotations

import copy, math, os, statistics, struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3

from ck_core.jcs import canonicalize_jcs
from ck_core.validators import validate_tok16_bytes
from ck_diloco.checkpoint import load_and_verify_checkpoint, save_four_slot_checkpoint
from ck_diloco.codec import BLOCK_SIDE, BLOCK_SIZE, CANONICAL_150M_ARCH, DEFAULT_MAX_MATERIALIZE_PARAMS, VALID_SPARSELOCO_KS, ModelArchSpec, SparseLoCoCodec, bf16_u16_to_f32, decode_safetensors_dict, decode_tensor_2d_blob, encode_safetensors_dict, encode_tensor_2d_blob, f32_to_bf16_u16, pack_f32_bytes, unpack_f32_bytes
from ck_diloco.records import read_file_bounded_nofollow
from ck_diloco.transport import OuterTransport

EF_WARMUP_STEPS, TOTAL_MICROBATCHES_PER_STEP, SEQUENCES_PER_MICROBATCH, CANONICAL_SEQUENCE_LENGTH = 500, 64, 4, 2_048
TOKENS_PER_MICROBATCH = SEQUENCES_PER_MICROBATCH * CANONICAL_SEQUENCE_LENGTH
GLOBAL_BATCH_TOKENS, Z_LOSS_COEFF, MIN_CANONICAL_RAM_BYTES = TOTAL_MICROBATCHES_PER_STEP * TOKENS_PER_MICROBATCH, 1e-5, 8 * (1024 ** 3)
_LAYER_KEYS = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")


def is_sparseloco_active(global_step: int, ef_warmup_steps: int = EF_WARMUP_STEPS) -> bool:
    if global_step < 0: raise ValueError(f"global_step must be >= 0, got {global_step}")
    return global_step > ef_warmup_steps


def compute_inner_lr(step: int, *, warmup_steps: int = 300, total_steps: int = 6_000, peak_lr: float = 6e-4, min_lr: float = 6e-5) -> float:
    return peak_lr * (max(1, step) / max(1, warmup_steps)) if step <= warmup_steps else (min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))))


def allocate_microbatches(active_slots: Sequence[int], total_microbatches: int = TOTAL_MICROBATCHES_PER_STEP) -> dict[int, int]:
    slots = sorted(set(int(s) for s in active_slots))
    if not slots or len(slots) != len(active_slots) or any(s < 0 for s in slots) or total_microbatches < len(slots):
        raise ValueError(f"invalid active_slots={active_slots!r} for total_microbatches={total_microbatches}")
    base, rem = divmod(total_microbatches, len(slots))
    return {slot: base + (1 if idx < rem else 0) for idx, slot in enumerate(slots)}


def feistel_permute_bijective(idx: int, total: int, seed: int, *, rounds: int = 4) -> int:
    if total <= 0 or idx < 0 or idx >= total: raise ValueError(f"invalid Feistel index {idx} for total={total}")
    if total == 1: return 0
    half = ((total - 1).bit_length() + 1) // 2; mask, seed_u64, x = (1 << half) - 1, seed & 0xFFFFFFFFFFFFFFFF, idx
    while True:
        left, right = (x >> half) & mask, x & mask
        for r in range(rounds):
            left, right = right, left ^ (int.from_bytes(blake3.blake3(b"ck-feistel-round-v1\x00" + struct.pack("<QBQ", seed_u64, r, right)).digest()[:8], "little") & mask)
        if (x := (left << half) | right) < total: return x


@dataclass(frozen=True)
class ChurnSchedule:
    inner_steps_h: int; killed_slot: int; kill_step: int; rejoin_step: int
    total_slots: int = 4; total_microbatches: int = TOTAL_MICROBATCHES_PER_STEP; tokens_per_microbatch: int = TOKENS_PER_MICROBATCH
    @classmethod
    def for_h(cls, inner_steps_h: int) -> ChurnSchedule:
        if inner_steps_h in (125, 500): return cls(125, 3, 1_935, 2_250) if inner_steps_h == 125 else cls(500, 3, 1_560, 2_500)
        raise ValueError(f"canonical churn timeline defined for H in (125, 500), got {inner_steps_h}")
    def active_slots_for_step(self, global_step: int) -> tuple[int, ...]:
        all_s = tuple(range(self.total_slots)); return tuple(s for s in all_s if s != self.killed_slot) if self.kill_step < global_step <= self.rejoin_step else all_s
    def step_allocation(self, global_step: int) -> dict[int, int]: return allocate_microbatches(self.active_slots_for_step(global_step), self.total_microbatches)
    def step_tokens(self, global_step: int) -> int: return sum(self.step_allocation(global_step).values()) * self.tokens_per_microbatch


@dataclass(frozen=True)
class HygieneRoundResult:
    accepted_slots: tuple[int, ...]; rejected_slots: dict[int, str]; clipped_slots: tuple[int, ...]
    loss_scores: dict[int, float]; aggregated_delta: dict[str, list[float]] | None; rolled_back: bool
    base_probe_loss: float; combined_probe_loss: float | None; g_ema_after: float | None; wot_flags: tuple[int, ...]


def _delta_l2_norm(delta: Mapping[str, Sequence[float]]) -> float:
    acc = 0.0
    for vals in delta.values():
        for v in vals:
            if not math.isfinite(v): raise ValueError("non-finite value in peer delta")
            acc += v * v
    return math.sqrt(acc)


def _apply_delta(theta: Mapping[str, tuple[Sequence[int], Sequence[float]]], delta: Mapping[str, Sequence[float]], scale: float) -> dict[str, tuple[list[int], list[float]]]:
    if set(delta.keys()) != set(theta.keys()) or any(len(delta[k]) != len(theta[k][1]) for k in theta):
        raise ValueError("delta tensor keys or shapes do not match theta")
    return {k: (list(sh), [float(w) - scale * float(d) for w, d in zip(vals, delta[k])]) for k, (sh, vals) in theta.items()}


class NumericalFaultHygieneGate:
    def __init__(self, *, alpha_ema: float = 0.9, g_ema: float | None = None) -> None:
        self.alpha_ema, self.g_ema = alpha_ema, g_ema

    def screen_round(self, *, round_idx: int, theta_prev: Mapping[str, tuple[Sequence[int], Sequence[float]]], peer_deltas: Mapping[int, Mapping[str, Sequence[float]]] | None, peer_tokens: Mapping[int, int], eval_loss_fn: Callable[[Mapping[str, tuple[Sequence[int], Sequence[float]]], Any], float], probe_batch: Any, probe_pool: str = "pool2", outer_lr: float = 0.7, peer_wire_bytes: Mapping[int, bytes] | None = None, wire_codec: SparseLoCoCodec | None = None, wire_mode: str = "sparse", expected_k: int | None = None, assigned_mini_probes: Mapping[int, Any] | None = None) -> HygieneRoundResult:
        if probe_pool != "pool2": raise ValueError(f"LossScore screening probe MUST draw strictly from 'pool2', got {probe_pool!r}")
        if wire_mode not in {"sparse", "dense", "dense_bf16"}: raise ValueError(f"unsupported wire_mode {wire_mode!r}; expected 'sparse', 'dense', or 'dense_bf16'")
        rejected, norms, clean, use_wire = {}, {}, {}, (peer_wire_bytes is not None and wire_codec is not None)
        for slot in (sorted(peer_wire_bytes.keys()) if use_wire else sorted((peer_deltas or {}).keys())):
            if use_wire:
                assert peer_wire_bytes is not None and wire_codec is not None
                try: delta: Mapping[str, Sequence[float]] = wire_codec.decode_wire_dense(peer_wire_bytes[slot], expected_k=expected_k) if wire_mode == "sparse" else wire_codec.decode_dense_bf16_wire(peer_wire_bytes[slot])
                except Exception: rejected[slot] = "wire_codec_invalid"; continue
            else: assert peer_deltas is not None; delta = peer_deltas[slot]
            if set(delta.keys()) != set(theta_prev.keys()): rejected[slot] = "tensor_key_mismatch"; continue
            if any(len(delta[k]) != len(theta_prev[k][1]) for k in theta_prev): rejected[slot] = "tensor_shape_mismatch"; continue
            try: norm = _delta_l2_norm(delta)
            except ValueError: rejected[slot] = "non_finite"; continue
            if norm < (1e-8 if self.g_ema is None else (1e-6 * self.g_ema)): rejected[slot] = "stalled_noop"; continue
            norms[slot], clean[slot] = norm, {k: [float(v) for v in delta[k]] for k in theta_prev}
        if not norms: return HygieneRoundResult((), rejected, (), {}, None, True, eval_loss_fn(theta_prev, probe_batch), None, self.g_ema, ())
        g_med = float(statistics.median(norms.values()))
        hard_cap, soft_cap = (5.0 * g_med if self.g_ema is None else min(5.0 * g_med, 4.0 * self.g_ema)), (2.0 * g_med if self.g_ema is None else min(2.0 * g_med, 2.5 * self.g_ema))
        clipped, norm_ok = [], {}
        for slot in sorted(clean.keys()):
            gp = norms[slot]
            if gp > hard_cap: rejected[slot] = "norm_hard_reject"
            elif gp > soft_cap: f = soft_cap / gp; norm_ok[slot] = {k: [v * f for v in vals] for k, vals in clean[slot].items()}; clipped.append(slot)
            else: norm_ok[slot] = clean[slot]
        base_loss, beta_t, loss_scores, accepted = eval_loss_fn(theta_prev, probe_batch), 0.5 * outer_lr, {}, {}
        for slot in sorted(norm_ok.keys()):
            cand_loss = eval_loss_fn(_apply_delta(theta_prev, norm_ok[slot], beta_t), probe_batch); loss_scores[slot] = score = base_loss - cand_loss
            if not math.isfinite(cand_loss) or score < -0.02: rejected[slot] = "loss_score_quarantine"
            else: accepted[slot] = norm_ok[slot]
        if not accepted: return HygieneRoundResult((), rejected, tuple(clipped), loss_scores, None, True, base_loss, None, self.g_ema, ())
        total_tok, agg = sum(max(1, int(peer_tokens.get(s, 1))) for s in accepted), {k: [0.0] * len(theta_prev[k][1]) for k in theta_prev}
        for slot in sorted(accepted.keys()):
            w_r = max(1, int(peer_tokens.get(slot, 1))) / total_tok
            for k, dvals in accepted[slot].items():
                dst = agg[k]
                for i, v in enumerate(dvals): dst[i] += w_r * v
        combined_loss = eval_loss_fn(_apply_delta(theta_prev, agg, outer_lr), probe_batch)
        if not math.isfinite(combined_loss) or (combined_loss - base_loss) > 0.02:
            return HygieneRoundResult((), rejected, tuple(clipped), loss_scores, None, True, base_loss, combined_loss, self.g_ema, ())
        self.g_ema = g_med if self.g_ema is None else (self.alpha_ema * self.g_ema + (1.0 - self.alpha_ema) * float(statistics.median(norms[s] for s in accepted)))
        wot_flags = [s for s in sorted(accepted.keys()) if assigned_mini_probes and (round_idx % 4 == 0) and s in assigned_mini_probes and ((eval_loss_fn(theta_prev, assigned_mini_probes[s]) - eval_loss_fn(_apply_delta(theta_prev, accepted[s], beta_t), assigned_mini_probes[s])) - loss_scores[s]) <= 0.0]
        return HygieneRoundResult(tuple(sorted(accepted.keys())), rejected, tuple(clipped), loss_scores, agg, False, base_loss, combined_loss, self.g_ema, tuple(wot_flags))


class DeterministicTokenStream:
    def __init__(self, shard_paths: Sequence[Path], *, vocab_size: int, seq_len: int, permutation_seed: int, dataset_manifest_blake3: str, pool_name: str = "pool1", microbatches_per_step: int = TOTAL_MICROBATCHES_PER_STEP, seqs_per_microbatch: int = SEQUENCES_PER_MICROBATCH) -> None:
        self.shard_paths = tuple(Path(sp).resolve() for sp in shard_paths)
        self.pool_name, self.vocab_size, self.seq_len, self.permutation_seed, self.dataset_manifest_blake3, self.microbatches_per_step, self.seqs_per_microbatch = pool_name, vocab_size, seq_len, permutation_seed, dataset_manifest_blake3, microbatches_per_step, seqs_per_microbatch
        self.tokens_per_microbatch, self.global_batch_tokens, self.tokens, self.shard_lengths = seqs_per_microbatch * seq_len, microbatches_per_step * seqs_per_microbatch * seq_len, [], []
        for sp in self.shard_paths:
            raw = read_file_bounded_nofollow(sp, max_bytes=134_217_728); validate_tok16_bytes(raw, vocab_size=vocab_size)
            toks = [t for (t,) in struct.iter_unpack("<H", raw)]; self.shard_lengths.append(len(toks)); self.tokens.extend(toks)
        if len(self.tokens) < seq_len + 1: raise ValueError(f"insufficient tokens ({len(self.tokens)}) for seq_len={seq_len}")
        self.num_windows = max(1, (len(self.tokens) - 1) // seq_len)

    def get_sequence(self, global_seq_idx: int) -> list[int]:
        epoch, offset = divmod(global_seq_idx, self.num_windows); start = feistel_permute_bijective(offset, self.num_windows, self.permutation_seed + epoch) * self.seq_len
        return self.tokens[start : start + self.seq_len]

    def step_slot_batches(self, global_step: int, slot_alloc: Mapping[int, int]) -> dict[int, list[list[int]]]:
        if global_step < 0: raise ValueError("global_step must be >= 0")
        cursor, out = global_step * self.microbatches_per_step * self.seqs_per_microbatch, {}
        for slot in sorted(slot_alloc.keys()):
            n_seqs = int(slot_alloc[slot]) * self.seqs_per_microbatch; out[slot] = [self.get_sequence(cursor + i) for i in range(n_seqs)]; cursor += n_seqs
        return out

    def probe_batch(self, round_idx: int, *, n_seqs: int = 4) -> list[list[int]]: return [self.get_sequence(round_idx * n_seqs + i) for i in range(n_seqs)]

    def build_cursor(self, *, global_step: int, slot_alloc: Mapping[int, int], rng_state: Mapping[str, Any], parent_round_hash: str | None = None) -> dict[str, Any]:
        total_consumed = global_step * self.global_batch_tokens; rem, shard_idx = total_consumed % max(1, len(self.tokens)), 0
        for i, slen in enumerate(self.shard_lengths):
            if rem < slen: shard_idx = i; break
            rem -= slen
        slot_cursors, running_off = [], total_consumed
        for slot in sorted(slot_alloc.keys()):
            mbs, srng = int(slot_alloc[slot]), rng_state.get("slots", {}).get(str(slot), {"seed": slot, "counter": global_step})
            slot_cursors.append({"slot_index": slot, "shard_index": shard_idx, "token_offset": running_off, "microbatches_assigned": mbs, "rng_state_blake3": blake3.blake3(canonicalize_jcs(srng)).hexdigest()}); running_off += mbs * self.tokens_per_microbatch
        cursor: dict[str, Any] = {"schema_version": "1.0.0", "dataset_manifest_blake3": self.dataset_manifest_blake3, "permutation_seed": self.permutation_seed, "global_step": global_step, "global_tokens_consumed": total_consumed, "global_batch_tokens": self.global_batch_tokens, "shard_index": shard_idx, "byte_offset": rem * 2, "worker_slot_cursors": slot_cursors}
        if parent_round_hash is not None: cursor["parent_round_hash"] = parent_round_hash
        return cursor


def _xof_init_vec(init_seed: int, tag: str, n: int, scale: float) -> list[float]:
    return [((u / 4294967295.0) * 2.0 - 1.0) * scale for (u,) in struct.iter_unpack("<I", blake3.blake3(f"ck-init-v1\x00{init_seed}\x00{tag}".encode()).digest(length=n * 4))]


def _rms_norm(x: Sequence[float], g: Sequence[float], eps: float = 1e-6) -> tuple[list[float], list[float], float]:
    n = len(x); inv = 1.0 / math.sqrt((sum(xi * xi for xi in x) / n) + eps); xn = [xi * inv for xi in x]
    return [xn[i] * g[i] for i in range(n)], xn, inv


def _rms_norm_bwd(d_out: Sequence[float], x: Sequence[float], xn: Sequence[float], g: Sequence[float], inv: float, d_g: list[float]) -> list[float]:
    n = len(x)
    for i in range(n): d_g[i] += d_out[i] * xn[i]
    d_xn = [d_out[i] * g[i] for i in range(n)]; c = (inv ** 3) * sum(d_xn[i] * x[i] for i in range(n)) / n
    return [d_xn[i] * inv - x[i] * c for i in range(n)]


def _ce_zloss(u: Sequence[float], e_vals: Sequence[float], vocab_size: int, d_model: int, tgt: int, inv_pos: float, d_e: list[float] | None) -> tuple[float, list[float]]:
    logits = [sum(e_vals[v * d_model + j] * u[j] for j in range(d_model)) for v in range(vocab_size)]
    max_l = max(logits); exps = [math.exp(lv - max_l) for lv in logits]; sum_e = sum(exps); lse = max_l + math.log(sum_e)
    loss = (lse - logits[tgt]) + Z_LOSS_COEFF * (lse * lse)
    if d_e is None: return loss, []
    z_scale, d_u = 1.0 + 2.0 * Z_LOSS_COEFF * lse, [0.0] * d_model
    for v in range(vocab_size):
        dl, v_off = ((exps[v] / sum_e) * z_scale - (1.0 if v == tgt else 0.0)) * inv_pos, v * d_model
        for j in range(d_model): d_u[j] += dl * e_vals[v_off + j]; d_e[v_off + j] += dl * u[j]
    return loss, d_u


def _matvec(w: Sequence[float], x: Sequence[float], rows: int, cols: int) -> list[float]:
    return [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]


def _matvec_bwd(w: Sequence[float], x: Sequence[float], d_y: Sequence[float], rows: int, cols: int, d_w: list[float]) -> list[float]:
    d_x = [0.0] * cols
    for r in range(rows):
        dy_r, off = d_y[r], r * cols
        for c in range(cols): d_w[off + c] += dy_r * x[c]; d_x[c] += dy_r * w[off + c]
    return d_x


def _apply_rope(vec: Sequence[float], pos: int, n_heads: int, head_dim: int, rope_base: float, *, inverse: bool = False) -> list[float]:
    out, sgn = list(vec), (-1.0 if inverse else 1.0)
    for h in range(n_heads):
        base = h * head_dim
        for j in range(0, head_dim, 2):
            ang = pos * (rope_base ** (-j / head_dim)); cs, sn, x0, x1 = math.cos(ang), sgn * math.sin(ang), vec[base + j], vec[base + j + 1]
            out[base + j], out[base + j + 1] = x0 * cs - x1 * sn, x0 * sn + x1 * cs
    return out


def init_micro_model_weights(vocab_size: int, d_model: int, *, init_seed: int = 0) -> dict[str, tuple[list[int], list[float]]]:
    return {"model.embed_tokens.weight": ([vocab_size, d_model], _xof_init_vec(init_seed, "embed", vocab_size * d_model, 0.35)), "model.layers.0.mlp.proj.weight": ([d_model, d_model], _xof_init_vec(init_seed, "proj", d_model * d_model, 0.15)), "model.norm.weight": ([d_model], [1.0] * d_model)}


def micro_forward_and_grad(weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], sequences: Sequence[Sequence[int]], *, compute_grads: bool = True) -> tuple[float, dict[str, list[float]]]:
    (vocab_size, d_model), e_vals = weights["model.embed_tokens.weight"]
    w_shape, w_vals = weights["model.layers.0.mlp.proj.weight"]; _, g_vals = weights["model.norm.weight"]
    vocab_size, d_model, total_pos = int(vocab_size), int(d_model), sum(max(0, len(s) - 1) for s in sequences)
    if int(w_shape[0]) != d_model or int(w_shape[1]) != d_model or total_pos == 0: raise ValueError("invalid projection matrix shape or empty sequences")
    d_e, d_w, d_g = ([0.0] * (vocab_size * d_model), [0.0] * (d_model * d_model), [0.0] * d_model) if compute_grads else ([], [], [])
    inv_pos, total_loss = 1.0 / total_pos, 0.0
    for seq in sequences:
        for pos in range(len(seq) - 1):
            tok, tgt = int(seq[pos]) % vocab_size, int(seq[pos + 1]) % vocab_size; t_off, p_off = tok * d_model, ((int(seq[pos - 1]) % vocab_size) * d_model if pos > 0 else -1)
            h0 = [e_vals[t_off + j] + (0.5 * e_vals[p_off + j] if p_off >= 0 else 0.0) for j in range(d_model)]
            a = [math.tanh(v) for v in _matvec(w_vals, h0, d_model, d_model)]; r = [h0[i] + a[i] for i in range(d_model)]
            u, rn, inv_rms = _rms_norm(r, g_vals); lp, d_u = _ce_zloss(u, e_vals, vocab_size, d_model, tgt, inv_pos, d_e if compute_grads else None); total_loss += lp
            if not compute_grads: continue
            d_r = _rms_norm_bwd(d_u, r, rn, g_vals, inv_rms, d_g); d_h0_p = _matvec_bwd(w_vals, h0, [d_r[i] * (1.0 - a[i] * a[i]) for i in range(d_model)], d_model, d_model, d_w)
            for j in range(d_model):
                dh = d_r[j] + d_h0_p[j]; d_e[t_off + j] += dh
                if p_off >= 0: d_e[p_off + j] += 0.5 * dh
    return total_loss * inv_pos, {"model.embed_tokens.weight": d_e, "model.layers.0.mlp.proj.weight": d_w, "model.norm.weight": d_g}


def init_arch_weights(arch: ModelArchSpec, *, init_seed: int = 0) -> dict[str, tuple[list[int], list[float]]]:
    specs = arch.tensor_specs()
    if sum(s.numel for s in specs) > DEFAULT_MAX_MATERIALIZE_PARAMS:
        raise ValueError(f"arch {arch.name!r} exceeds pure-Python materialization ceiling ({DEFAULT_MAX_MATERIALIZE_PARAMS}); use torch backend")
    res_scale = 1.0 / math.sqrt(2.0 * max(1, arch.n_layers))
    return {sp.name: (list(sp.shape), [1.0] * sp.numel if sp.ndim == 1 else _xof_init_vec(init_seed, sp.name, sp.numel, (0.25 if sp.name == "model.embed_tokens.weight" else (0.12 / math.sqrt(max(1, sp.shape[1])))) * (res_scale if sp.name.endswith((".o_proj.weight", ".down_proj.weight")) else 1.0))) for sp in specs}


def arch_forward_and_grad(arch: ModelArchSpec, weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], sequences: Sequence[Sequence[int]], *, compute_grads: bool = True) -> tuple[float, dict[str, list[float]]]:
    d, v_sz, nq, nkv, hd, ffn, eps = arch.d_model, arch.vocab_size, arch.n_q_heads, arch.n_kv_heads, arch.head_dim, arch.ffn_dim, arch.rms_norm_eps
    kv_dim, groups, scale, grads = nkv * hd, max(1, nq // nkv), 1.0 / math.sqrt(hd), ({sp.name: [0.0] * sp.numel for sp in arch.tensor_specs()} if compute_grads else {})
    e_vals, lm_key = weights["model.embed_tokens.weight"][1], ("model.embed_tokens.weight" if arch.tied_embeddings else "lm_head.weight")
    lm_vals, total_pos = weights[lm_key][1], sum(max(0, len(s) - 1) for s in sequences)
    if total_pos == 0: raise ValueError("empty sequences passed to arch_forward_and_grad")
    inv_pos, total_loss = 1.0 / total_pos, 0.0
    for seq in sequences:
        if (seq_len := len(seq) - 1) <= 0: continue
        toks = [int(seq[t]) % v_sz for t in range(seq_len)]; h, caches = [list(e_vals[tok * d : (tok + 1) * d]) for tok in toks], []
        for li in range(arch.n_layers):
            p = f"model.layers.{li}"; in_ln, po_ln, wq, wk, wv, wo, qn_g, kn_g, wg, wu, wd = (weights[f"{p}.{k}"][1] for k in _LAYER_KEYS)
            x_in, hn_c, q_raw, k_raw, v_all, q_rot, k_rot, qn_c, kn_c = h, [], [], [], [], [], [], [], []
            for t in range(seq_len):
                hn, hn_n, hn_i = _rms_norm(x_in[t], in_ln, eps); hn_c.append((hn, hn_n, hn_i))
                qr, kr, vr = _matvec(wq, hn, d, d), _matvec(wk, hn, kv_dim, d), _matvec(wv, hn, kv_dim, d)
                q_raw.append(qr); k_raw.append(kr); v_all.append(vr); q_out, q_hc, k_out, k_hc = [], [], [], []
                for hh in range(nq): qo, qxn, qi = _rms_norm(qr[hh * hd : (hh + 1) * hd], qn_g, eps); q_out.extend(qo); q_hc.append((qxn, qi))
                for kh in range(nkv): ko, kxn, ki = _rms_norm(kr[kh * hd : (kh + 1) * hd], kn_g, eps); k_out.extend(ko); k_hc.append((kxn, ki))
                qn_c.append(q_hc); kn_c.append(k_hc); q_rot.append(_apply_rope(q_out, t, nq, hd, arch.rope_base)); k_rot.append(_apply_rope(k_out, t, nkv, hd, arch.rope_base))
            ctx_all, probs_all, h1, mn_c, ga_all, up_all, sig_all, sw_all, h_next = [], [], [], [], [], [], [], [], []
            for t in range(seq_len):
                ctx_t, p_t = [0.0] * d, []
                for hh in range(nq):
                    kh, qh = hh // groups, q_rot[t][hh * hd : (hh + 1) * hd]
                    sc = [sum(qh[m] * k_rot[j][kh * hd + m] for m in range(hd)) * scale for j in range(t + 1)]
                    mx = max(sc); ex = [math.exp(s - mx) for s in sc]; se = sum(ex); pr = [e / se for e in ex]; p_t.append(pr)
                    for j, pj in enumerate(pr):
                        for m in range(hd): ctx_t[hh * hd + m] += pj * v_all[j][kh * hd + m]
                ctx_all.append(ctx_t); probs_all.append(p_t); ao = _matvec(wo, ctx_t, d, d); h1_t = [x_in[t][i] + ao[i] for i in range(d)]; h1.append(h1_t)
                mn, mn_n, mn_i = _rms_norm(h1_t, po_ln, eps); mn_c.append((mn, mn_n, mn_i)); ga, up = _matvec(wg, mn, ffn, d), _matvec(wu, mn, ffn, d)
                sg = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, g_v)))) for g_v in ga]; sw = [ga[i] * sg[i] * up[i] for i in range(ffn)]; mo = _matvec(wd, sw, d, ffn)
                ga_all.append(ga); up_all.append(up); sig_all.append(sg); sw_all.append(sw); h_next.append([h1_t[i] + mo[i] for i in range(d)])
            if compute_grads: caches.append((p, x_in, hn_c, q_raw, k_raw, v_all, q_rot, k_rot, qn_c, kn_c, ctx_all, probs_all, h1, mn_c, ga_all, up_all, sig_all, sw_all))
            h = h_next
        fn_g, d_h = weights["model.norm.weight"][1], []
        for t in range(seq_len):
            u, xn, inv = _rms_norm(h[t], fn_g, eps); lp, d_u = _ce_zloss(u, lm_vals, v_sz, d, int(seq[t + 1]) % v_sz, inv_pos, grads[lm_key] if compute_grads else None); total_loss += lp
            if compute_grads: d_h.append(_rms_norm_bwd(d_u, h[t], xn, fn_g, inv, grads["model.norm.weight"]))
        if not compute_grads: continue
        for p, x_in, hn_c, q_raw, k_raw, v_all, q_rot, k_rot, qn_c, kn_c, ctx_all, probs_all, h1, mn_c, ga_all, up_all, sig_all, sw_all in reversed(caches):
            in_ln, po_ln, wq, wk, wv, wo, qn_g, kn_g, wg, wu, wd = (weights[f"{p}.{k}"][1] for k in _LAYER_KEYS); d_h1, d_ctx = [], []
            for t in range(seq_len):
                d_sw = _matvec_bwd(wd, sw_all[t], d_h[t], d, ffn, grads[f"{p}.mlp.down_proj.weight"]); ga_t, up_t, sg_t, (mn, mn_n, mn_i) = ga_all[t], up_all[t], sig_all[t], mn_c[t]
                d_mng = _matvec_bwd(wg, mn, [d_sw[i] * up_t[i] * sg_t[i] * (1.0 + ga_t[i] * (1.0 - sg_t[i])) for i in range(ffn)], ffn, d, grads[f"{p}.mlp.gate_proj.weight"])
                d_mnu = _matvec_bwd(wu, mn, [d_sw[i] * ga_t[i] * sg_t[i] for i in range(ffn)], ffn, d, grads[f"{p}.mlp.up_proj.weight"])
                d_rpo = _rms_norm_bwd([d_mng[i] + d_mnu[i] for i in range(d)], h1[t], mn_n, po_ln, mn_i, grads[f"{p}.post_attention_layernorm.weight"])
                d_h1_t = [d_h[t][i] + d_rpo[i] for i in range(d)]; d_h1.append(d_h1_t); d_ctx.append(_matvec_bwd(wo, ctx_all[t], d_h1_t, d, d, grads[f"{p}.self_attn.o_proj.weight"]))
            d_qr_rot, d_kr_rot, d_va = [[0.0] * d for _ in range(seq_len)], [[0.0] * kv_dim for _ in range(seq_len)], [[0.0] * kv_dim for _ in range(seq_len)]
            for t in range(seq_len):
                for hh in range(nq):
                    kh, pr, dc = hh // groups, probs_all[t][hh], d_ctx[t][hh * hd : (hh + 1) * hd]
                    dp = [sum(dc[m] * v_all[j][kh * hd + m] for m in range(hd)) for j in range(t + 1)]; s_dot = sum(pr[j] * dp[j] for j in range(t + 1))
                    for j, pj in enumerate(pr):
                        dsc = pj * (dp[j] - s_dot) * scale
                        for m in range(hd): d_va[j][kh * hd + m] += pj * dc[m]; d_qr_rot[t][hh * hd + m] += dsc * k_rot[j][kh * hd + m]; d_kr_rot[j][kh * hd + m] += dsc * q_rot[t][hh * hd + m]
            d_h_prev = []
            for t in range(seq_len):
                dqu, dku, dqr, dkr = _apply_rope(d_qr_rot[t], t, nq, hd, arch.rope_base, inverse=True), _apply_rope(d_kr_rot[t], t, nkv, hd, arch.rope_base, inverse=True), [], []
                for hh in range(nq): dqr.extend(_rms_norm_bwd(dqu[hh * hd : (hh + 1) * hd], q_raw[t][hh * hd : (hh + 1) * hd], qn_c[t][hh][0], qn_g, qn_c[t][hh][1], grads[f"{p}.self_attn.q_norm.weight"]))
                for kh in range(nkv): dkr.extend(_rms_norm_bwd(dku[kh * hd : (kh + 1) * hd], k_raw[t][kh * hd : (kh + 1) * hd], kn_c[t][kh][0], kn_g, kn_c[t][kh][1], grads[f"{p}.self_attn.k_norm.weight"]))
                hn, hn_n, hn_i = hn_c[t]
                dhq, dhk, dhv = _matvec_bwd(wq, hn, dqr, d, d, grads[f"{p}.self_attn.q_proj.weight"]), _matvec_bwd(wk, hn, dkr, kv_dim, d, grads[f"{p}.self_attn.k_proj.weight"]), _matvec_bwd(wv, hn, d_va[t], kv_dim, d, grads[f"{p}.self_attn.v_proj.weight"])
                dxt = _rms_norm_bwd([dhq[i] + dhk[i] + dhv[i] for i in range(d)], x_in[t], hn_n, in_ln, hn_i, grads[f"{p}.input_layernorm.weight"])
                d_h_prev.append([d_h1[t][i] + dxt[i] for i in range(d)])
            d_h = d_h_prev
        de = grads["model.embed_tokens.weight"]
        for t, tok in enumerate(toks):
            off = tok * d
            for i in range(d): de[off + i] += d_h[t][i]
    return total_loss * inv_pos, grads


def _host_ram_bytes() -> int:
    try: return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError): return 0


def _build_torch_canonical_model(arch: ModelArchSpec, init_seed: int = 0) -> Any:
    import torch, torch.nn as nn, torch.nn.functional as F  # type: ignore[import-not-found]
    kv_d, hd, eps = arch.n_kv_heads * arch.head_dim, arch.head_dim, arch.rms_norm_eps

    class _RN(nn.Module):
        def __init__(self, dim: int) -> None: super().__init__(); self.weight = nn.Parameter(torch.ones(dim))
        def forward(self, x: Any) -> Any: xf = x.float(); return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * self.weight

    class _Lyr(nn.Module):
        def __init__(self) -> None:
            super().__init__(); self.input_layernorm, self.post_attention_layernorm, self.self_attn, self.mlp = _RN(arch.d_model), _RN(arch.d_model), nn.Module(), nn.Module()
            self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj, self.self_attn.o_proj, self.self_attn.q_norm, self.self_attn.k_norm = nn.Linear(arch.d_model, arch.d_model, bias=False), nn.Linear(arch.d_model, kv_d, bias=False), nn.Linear(arch.d_model, kv_d, bias=False), nn.Linear(arch.d_model, arch.d_model, bias=False), _RN(hd), _RN(hd)
            self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj = nn.Linear(arch.d_model, arch.ffn_dim, bias=False), nn.Linear(arch.d_model, arch.ffn_dim, bias=False), nn.Linear(arch.ffn_dim, arch.d_model, bias=False)
        def forward(self, x: Any) -> Any:
            b, s, _ = x.shape; h = self.input_layernorm(x)
            q, k, v = self.self_attn.q_norm(self.self_attn.q_proj(h).view(b, s, arch.n_q_heads, hd)).transpose(1, 2), self.self_attn.k_norm(self.self_attn.k_proj(h).view(b, s, arch.n_kv_heads, hd)).transpose(1, 2), self.self_attn.v_proj(h).view(b, s, arch.n_kv_heads, hd).transpose(1, 2)
            ang = torch.arange(s, device=x.device, dtype=torch.float32)[:, None] / (arch.rope_base ** (torch.arange(0, hd, 2, device=x.device, dtype=torch.float32)[None, :] / hd)); cs, sn = ang.cos()[None, None], ang.sin()[None, None]
            q, k = torch.stack((q[..., 0::2].float() * cs - q[..., 1::2].float() * sn, q[..., 0::2].float() * sn + q[..., 1::2].float() * cs), dim=-1).flatten(-2).to(x.dtype), torch.stack((k[..., 0::2].float() * cs - k[..., 1::2].float() * sn, k[..., 0::2].float() * sn + k[..., 1::2].float() * cs), dim=-1).flatten(-2).to(x.dtype)
            if arch.n_q_heads != arch.n_kv_heads: rep = arch.n_q_heads // arch.n_kv_heads; k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
            x = x + self.self_attn.o_proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(b, s, arch.d_model)); m = self.post_attention_layernorm(x)
            return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(m)) * self.mlp.up_proj(m))

    class _LM(nn.Module):
        def __init__(self) -> None:
            super().__init__(); self.model = nn.Module(); self.model.embed_tokens, self.model.layers, self.model.norm = nn.Embedding(arch.vocab_size, arch.d_model), nn.ModuleList([_Lyr() for _ in range(arch.n_layers)]), _RN(arch.d_model)
        def forward_loss(self, ids: Any) -> Any:
            h = self.model.embed_tokens(ids[:, :-1])
            for lyr in self.model.layers: h = lyr(h)
            h, tgt, w_e = self.model.norm(h).reshape(-1, arch.d_model).float(), ids[:, 1:].reshape(-1), self.model.embed_tokens.weight.float()
            total, n_tok = h.new_tensor(0.0), tgt.numel()
            for i in range(0, n_tok, 512):
                logits = F.linear(h[i : i + 512], w_e); lse = torch.logsumexp(logits, dim=-1)
                total = total + F.cross_entropy(logits, tgt[i : i + 512], reduction="sum") + Z_LOSS_COEFF * (lse * lse).sum()
            return total / max(1, n_tok)

    torch.manual_seed(init_seed); mod = _LM(); res_std = 0.02 / math.sqrt(2.0 * max(1, arch.n_layers))
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if p.ndim == 2: nn.init.trunc_normal_(p, mean=0.0, std=res_std if name.endswith((".o_proj.weight", ".down_proj.weight")) else 0.02, a=-0.06, b=0.06)
    return mod


def adamw_step_slot(weights: dict[str, tuple[list[int], list[float]]], grads: Mapping[str, Sequence[float]], opt_state: dict[str, tuple[list[int], list[float]]], *, lr: float, beta1: float = 0.9, beta2: float = 0.95, eps: float = 1e-8, weight_decay: float = 0.1, grad_clip: float = 1.0) -> float:
    gnorm = math.sqrt(sum(g * g for gvec in grads.values() for g in gvec)); scale = (grad_clip / gnorm) if gnorm > grad_clip and gnorm > 0.0 else 1.0
    step_now = int(opt_state.get("adamw.step", ([1], [0.0]))[1][0]) + 1; opt_state["adamw.step"] = ([1], [float(step_now)]); bc1, bc2 = 1.0 - (beta1 ** step_now), 1.0 - (beta2 ** step_now)
    for name in sorted(weights.keys()):
        shape, vals = weights[name]; gvec = grads[name]
        m_v, v_v, wd = opt_state.setdefault(f"m.{name}", (list(shape), [0.0] * len(vals)))[1], opt_state.setdefault(f"v.{name}", (list(shape), [0.0] * len(vals)))[1], (lr * weight_decay if (len(shape) == 2 and "embed_tokens" not in name) else 0.0)
        for i in range(len(vals)):
            g = float(gvec[i]) * scale; m_v[i] = beta1 * m_v[i] + (1.0 - beta1) * g; v_v[i] = beta2 * v_v[i] + (1.0 - beta2) * (g * g)
            vals[i] = (vals[i] - wd * vals[i]) - lr * ((m_v[i] / bc1) / (math.sqrt(v_v[i] / bc2) + eps))
    return gnorm


def _bf16_roundtrip(vals: Sequence[float]) -> list[float]: return [bf16_u16_to_f32(f32_to_bf16_u16(float(v))) for v in vals]


def _compress_2d_delta(vals: Sequence[float], shape: Sequence[int], k: int) -> list[float]:
    if len(shape) == 2 and shape[0] % BLOCK_SIDE == 0 and shape[1] % BLOCK_SIDE == 0:
        return decode_tensor_2d_blob(encode_tensor_2d_blob(vals, (int(shape[0]), int(shape[1])), k), (int(shape[0]), int(shape[1])), k)
    fvals = [float(v) for v in vals]
    if any(not math.isfinite(v) for v in fvals): raise ValueError("non-finite value in 2D delta")
    n, k_eff = len(fvals), max(1, min(len(fvals), round(len(fvals) * (k / BLOCK_SIZE))))
    ranked = sorted(sorted(range(n), key=lambda i: (-abs(fvals[i]), i))[:k_eff]); sel = [fvals[i] for i in ranked]; mu = sum(sel) / k_eff; sigma = math.sqrt(sum((v - mu) ** 2 for v in sel) / k_eff); out = [0.0] * n
    if sigma < 1e-12:
        c = float(struct.unpack("<e", struct.pack("<e", max(-65504.0, min(65504.0, mu))))[0])
        for idx in ranked: out[idx] = c
        return out
    lo, hi = mu - 6.0 * sigma, mu + 6.0 * sigma; width, bins, codes = (hi - lo) / 4.0, [[], [], [], []], []
    for v in sel: cl = min(hi, max(lo, v)); b = min(3, max(0, int((cl - lo) / width))); codes.append(b); bins[b].append(cl)
    lut = [float(struct.unpack("<e", struct.pack("<e", max(-65504.0, min(65504.0, (sum(bins[c]) / len(bins[c])) if bins[c] else (lo + (c + 0.5) * width)))))[0]) for c in range(4)]
    for idx, c in zip(ranked, codes): out[idx] = lut[c]
    return out


@dataclass
class DiLoCoConfig:
    vocab_size: int = 32_768; d_model: int = 768; seq_len: int = CANONICAL_SEQUENCE_LENGTH
    logical_worker_slots: int = 4; inner_steps_h: int = 125; ef_warmup_steps: int = EF_WARMUP_STEPS
    sparseloco_k: int = 128; outer_lr: float = 0.7; outer_momentum: float = 0.9; beta_ef: float = 0.95
    peak_lr: float = 6e-4; min_lr: float = 6e-5; lr_warmup_steps: int = 300; total_steps: int = 6_000
    microbatches_per_step: int = TOTAL_MICROBATCHES_PER_STEP; seqs_per_microbatch: int = SEQUENCES_PER_MICROBATCH
    init_seed: int = 0; permutation_seed: int = 34_521; use_sparseloco: bool = True; arch_spec: ModelArchSpec | None = None
    @classmethod
    def canonical_150m(cls, *, inner_steps_h: int = 125, sparseloco_k: int = 128) -> DiLoCoConfig:
        return cls(vocab_size=CANONICAL_150M_ARCH.vocab_size, d_model=CANONICAL_150M_ARCH.d_model, seq_len=CANONICAL_150M_ARCH.seq_len, inner_steps_h=inner_steps_h, sparseloco_k=sparseloco_k, arch_spec=CANONICAL_150M_ARCH)
    @classmethod
    def for_arch(cls, arch: ModelArchSpec, *, seq_len: int = 8, inner_steps_h: int = 5, ef_warmup_steps: int = 5, sparseloco_k: int = 128, microbatches_per_step: int = 4, seqs_per_microbatch: int = 1, use_sparseloco: bool = True) -> DiLoCoConfig:
        return cls(vocab_size=arch.vocab_size, d_model=arch.d_model, seq_len=seq_len, inner_steps_h=inner_steps_h, ef_warmup_steps=ef_warmup_steps, sparseloco_k=sparseloco_k, lr_warmup_steps=10, total_steps=60, microbatches_per_step=microbatches_per_step, seqs_per_microbatch=seqs_per_microbatch, use_sparseloco=use_sparseloco, arch_spec=arch)
    @classmethod
    def smoke(cls, *, vocab_size: int = 32, d_model: int = 8, seq_len: int = 16, inner_steps_h: int = 5, ef_warmup_steps: int = 5) -> DiLoCoConfig:
        return cls(vocab_size=vocab_size, d_model=d_model, seq_len=seq_len, inner_steps_h=inner_steps_h, ef_warmup_steps=ef_warmup_steps, lr_warmup_steps=10, total_steps=60, microbatches_per_step=8, seqs_per_microbatch=3, arch_spec=None)
    def to_dict(self) -> dict[str, Any]: return asdict(self)
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DiLoCoConfig:
        d = dict(data)
        if isinstance(d.get("arch_spec"), Mapping): d["arch_spec"] = ModelArchSpec(**d["arch_spec"])
        return cls(**d)


class DiLoCoRunner:
    """Deterministic 4-slot DiLoCo / SparseLoCo trainer with true per-slot PyTorch AdamW+outer sync, transport/codec pairing, and rollback-safe OuterEF."""

    def __init__(self, config: DiLoCoConfig, stream: DeterministicTokenStream, *, probe_stream: DeterministicTokenStream, churn_schedule: ChurnSchedule | None = None, transport: OuterTransport | None = None, wire_codec: SparseLoCoCodec | None = None, worker_seeds: Mapping[int, bytes] | None = None, coordinator_seed: bytes | None = None, model_weights: Mapping[str, tuple[Sequence[int], Sequence[float]]] | None = None, outer_opt_state: Mapping[str, tuple[Sequence[int], Sequence[float]]] | None = None, inner_optim_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]] | None = None, slot_weights_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]] | None = None, ef_residuals_slots: Mapping[int, Mapping[str, tuple[Sequence[int], Sequence[float]]]] | None = None, rng_state: dict[str, Any] | None = None, global_step: int = 0, outer_round: int = 0, g_ema: float | None = None, trailing_losses: Sequence[float] = (), round_tokens: Mapping[int, int] | None = None, use_torch_backend: bool = False) -> None:
        if config.sparseloco_k not in VALID_SPARSELOCO_KS: raise ValueError(f"invalid sparseloco_k={config.sparseloco_k}")
        if probe_stream is None or probe_stream is stream or probe_stream.pool_name != "pool2" or set(probe_stream.shard_paths) & set(stream.shard_paths):
            raise ValueError("distinct Pool-2 probe_stream (pool_name='pool2', disjoint shard paths from Pool 1) is required")
        self.config, self.stream, self.probe_stream, self.churn_schedule, self.worker_seeds, self.coordinator_seed, self.global_step, self.outer_round, self._torch_model, self.arch_spec = config, stream, probe_stream, churn_schedule, dict(worker_seeds or {}), coordinator_seed, global_step, outer_round, None, config.arch_spec
        n_s = config.logical_worker_slots
        need_torch = use_torch_backend or (self.arch_spec is not None and sum(s.numel for s in self.arch_spec.tensor_specs()) > DEFAULT_MAX_MATERIALIZE_PARAMS)
        if need_torch:
            if self.arch_spec is None: raise ValueError("use_torch_backend requires config.arch_spec")
            try: import torch  # type: ignore[import-not-found]
            except ImportError as exc: raise RuntimeError(f"canonical {sum(s.numel for s in self.arch_spec.tensor_specs())}-param execution requires torch (not installed)") from exc
            if sum(s.numel for s in self.arch_spec.tensor_specs()) > DEFAULT_MAX_MATERIALIZE_PARAMS and (ram := _host_ram_bytes()) and ram < MIN_CANONICAL_RAM_BYTES:
                raise RuntimeError(f"canonical execution requires >= 8 GiB host RAM (detected {ram} B)")
            self._torch_mod, self._torch_model = torch, _build_torch_canonical_model(self.arch_spec, config.init_seed)
            self._init_torch_slots(model_weights, outer_opt_state, inner_optim_slots, slot_weights_slots, ef_residuals_slots); self.model_weights = {}
        elif self.arch_spec is not None:
            exp_specs = {sp.name: sp.shape for sp in self.arch_spec.tensor_specs()}
            if model_weights is not None:
                if {k: tuple(int(x) for x in sh) for k, (sh, _) in model_weights.items()} != exp_specs: raise ValueError("model_weights keys/shapes do not match config.arch_spec.tensor_specs()")
                self.model_weights = copy.deepcopy(model_weights)
            else: self.model_weights = init_arch_weights(self.arch_spec, init_seed=config.init_seed)
        else:
            self.model_weights = copy.deepcopy(model_weights) if model_weights is not None else init_micro_model_weights(config.vocab_size, config.d_model, init_seed=config.init_seed)

        if transport is not None:
            if (wire_codec := wire_codec or getattr(transport, "codec", None)) is None: raise ValueError("transport requires a paired SparseLoCoCodec wire_codec")
            if coordinator_seed is None or not set(range(n_s)).issubset(self.worker_seeds.keys()): raise ValueError("transport requires coordinator_seed and worker_seeds for all logical worker slots")
            model_specs = {n: tuple(int(d) for d in t.shape) for n, t in self._torch_global.items()} if self._torch_model is not None else {k: tuple(int(x) for x in sh) for k, (sh, _) in self.model_weights.items()}
            if model_specs != {sp.name: sp.shape for sp in wire_codec.arch.tensor_specs()}: raise ValueError("wire_codec.arch.tensor_specs() does not match runner model_weights keys/shapes")
        self.transport, self.wire_codec = transport, wire_codec
        self.outer_opt_state = copy.deepcopy(outer_opt_state) if (outer_opt_state is not None and self._torch_model is None) else {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in self.model_weights.items()}
        self.inner_optim_slots = copy.deepcopy(inner_optim_slots) if (inner_optim_slots is not None and self._torch_model is None) else {s: {"adamw.step": ([1], [0.0])} for s in range(n_s)}
        self.ef_residuals_slots = copy.deepcopy(ef_residuals_slots) if (ef_residuals_slots is not None and self._torch_model is None) else {s: {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in self.model_weights.items() if len(sh) == 2} for s in range(n_s)}
        self.rng_state = copy.deepcopy(rng_state) if rng_state is not None else {"seed_base": config.permutation_seed, "slots": {str(s): {"seed": config.permutation_seed + s, "counter": global_step} for s in range(n_s)}}
        self.hygiene, self.trailing_losses, self.last_hygiene_result = NumericalFaultHygieneGate(g_ema=g_ema), list(trailing_losses)[-20:], None
        self.slot_weights = {s: copy.deepcopy(slot_weights_slots[s]) if (slot_weights_slots and s in slot_weights_slots and self._torch_model is None) else copy.deepcopy(self.model_weights) for s in range(n_s)}
        self._round_tokens = {s: int((round_tokens or {}).get(str(s), (round_tokens or {}).get(s, 0))) for s in range(n_s)}

    def _t_from_vals(self, vals: Sequence[float], shape: Sequence[int]) -> Any:
        return self._torch_mod.tensor(list(vals), dtype=self._torch_mod.float32).reshape(*[int(d) for d in shape])
    def _t_to_map(self, tmap: Mapping[str, Any]) -> dict[str, tuple[list[int], list[float]]]:
        return {n: ([int(d) for d in t.shape], [float(x) for x in t.detach().reshape(-1).tolist()]) for n, t in tmap.items()}

    def _init_torch_slots(self, mw: Any, outer_s: Any, inner_s: Any, slot_w: Any, ef_s: Any) -> None:
        torch, n_s = self._torch_mod, self.config.logical_worker_slots
        named = list(self._torch_model.named_parameters())
        if not named: raise ValueError("torch model must expose at least one trainable parameter")
        if mw is not None and set(mw.keys()) != {n for n, _ in named}:
            raise ValueError("checkpoint model_weights keys do not match torch model parameters")
        self._torch_global: dict[str, Any] = {n: (self._t_from_vals(mw[n][1], mw[n][0]) if mw is not None else p.detach().clone()) for n, p in named}
        self._torch_load_params(self._torch_global)
        self._torch_slot_params: dict[int, dict[str, Any]] = {s: {n: (self._t_from_vals(slot_w[s][n][1], slot_w[s][n][0]) if (slot_w and s in slot_w and n in slot_w[s]) else t.detach().clone()) for n, t in self._torch_global.items()} for s in range(n_s)}
        self._torch_outer_v: dict[str, Any] = {n: (self._t_from_vals(outer_s[n][1], outer_s[n][0]) if (outer_s and n in outer_s) else torch.zeros_like(t)) for n, t in self._torch_global.items()}
        self._torch_slot_opt: dict[int, dict[str, Any]] = {s: {"step": int(ins["adamw.step"][1][0]) if "adamw.step" in (ins := inner_s[s] if (inner_s and s in inner_s) else {}) else 0, "m": {n: (self._t_from_vals(ins[f"m.{n}"][1], ins[f"m.{n}"][0]) if f"m.{n}" in ins else torch.zeros_like(t)) for n, t in self._torch_global.items()}, "v": {n: (self._t_from_vals(ins[f"v.{n}"][1], ins[f"v.{n}"][0]) if f"v.{n}" in ins else torch.zeros_like(t)) for n, t in self._torch_global.items()}} for s in range(n_s)}
        self._torch_ef_slots: dict[int, dict[str, Any]] = {s: {n: (self._t_from_vals(ef_s[s][n][1], ef_s[s][n][0]) if (ef_s and s in ef_s and n in ef_s[s]) else torch.zeros_like(t)) for n, t in self._torch_global.items() if len(t.shape) == 2} for s in range(n_s)}

    def _torch_load_params(self, pmap: Mapping[str, Any]) -> None:
        with self._torch_mod.no_grad():
            for n, p in self._torch_model.named_parameters(): p.copy_(pmap[n])

    def _torch_eval_loss(self, theta_map: Mapping[str, tuple[Sequence[int], Sequence[float]]], seqs: Sequence[Sequence[int]]) -> float:
        torch = self._torch_mod; self._torch_load_params({n: self._t_from_vals(v, sh) for n, (sh, v) in theta_map.items()})
        try:
            with torch.no_grad(): return float(self._torch_model.forward_loss(torch.tensor(seqs, dtype=torch.long)).item())
        finally: self._torch_load_params(self._torch_global)

    def _torch_inner_adamw_step(self, slot: int, seqs: Sequence[Sequence[int]], lr: float) -> float:
        torch, sp, opt = self._torch_mod, self._torch_slot_params[slot], self._torch_slot_opt[slot]; self._torch_load_params(sp)
        for _, p in self._torch_model.named_parameters(): p.grad = None
        loss_t = self._torch_model.forward_loss(torch.tensor(seqs, dtype=torch.long)); loss_t.backward()
        with torch.no_grad():
            grads = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in self._torch_model.named_parameters()}
            gnorm = math.sqrt(sum(float((g * g).sum().item()) for g in grads.values())); scale = (1.0 / gnorm) if gnorm > 1.0 else 1.0
            opt["step"] += 1; step_n = opt["step"]; bc1, bc2 = 1.0 - (0.9 ** step_n), 1.0 - (0.95 ** step_n)
            for n, g_raw in grads.items():
                g = g_raw * scale; m = opt["m"][n] = opt["m"][n] * 0.9 + g * 0.1; v = opt["v"][n] = opt["v"][n] * 0.95 + (g * g) * 0.05
                wd = (lr * 0.1) if (len(sp[n].shape) == 2 and "embed_tokens" not in n) else 0.0
                sp[n] = (sp[n] * (1.0 - wd)) - ((m / bc1) / ((v / bc2).sqrt() + 1e-8)) * lr
        return float(loss_t.item())

    def _forward_and_grad(self, weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], sequences: Sequence[Sequence[int]], *, compute_grads: bool = True) -> tuple[float, dict[str, list[float]]]:
        return arch_forward_and_grad(self.arch_spec, weights, sequences, compute_grads=compute_grads) if self.arch_spec is not None else micro_forward_and_grad(weights, sequences, compute_grads=compute_grads)
    def active_slots(self, step: int) -> tuple[int, ...]: return self.churn_schedule.active_slots_for_step(step) if self.churn_schedule is not None else tuple(range(self.config.logical_worker_slots))
    def step_allocation(self, step: int) -> dict[int, int]: return allocate_microbatches(self.active_slots(step), self.config.microbatches_per_step)

    def evaluate_step_loss(self, step: int) -> float:
        seqs = [seq for _, b in sorted(self.stream.step_slot_batches(step, self.step_allocation(step)).items()) for seq in b]
        if self._torch_model is not None:
            self._torch_load_params(self._torch_global)
            with self._torch_mod.no_grad(): return float(self._torch_model.forward_loss(self._torch_mod.tensor(seqs, dtype=self._torch_mod.long)).item())
        return self._forward_and_grad(self.model_weights, seqs, compute_grads=False)[0]

    def rejoin_slot_from_checkpoint(self, slot_index: int, checkpoint_dir: Path, manifest: Mapping[str, Any], **auth_kwargs: Any) -> None:
        loaded = load_and_verify_checkpoint(checkpoint_dir, manifest, **auth_kwargs)
        sw_src, ins, ef_src = loaded["slot_weights_slots"].get(slot_index, loaded["model_weights"]), loaded["inner_optim_slots"][slot_index], loaded["ef_residuals_slots"][slot_index]
        if self._torch_model is not None:
            torch = self._torch_mod
            self._torch_slot_params[slot_index] = {n: self._t_from_vals(sw_src[n][1], sw_src[n][0]) for n in self._torch_global}
            self._torch_slot_opt[slot_index] = {"step": int(ins["adamw.step"][1][0]) if "adamw.step" in ins else 0, "m": {n: (self._t_from_vals(ins[f"m.{n}"][1], ins[f"m.{n}"][0]) if f"m.{n}" in ins else torch.zeros_like(t)) for n, t in self._torch_global.items()}, "v": {n: (self._t_from_vals(ins[f"v.{n}"][1], ins[f"v.{n}"][0]) if f"v.{n}" in ins else torch.zeros_like(t)) for n, t in self._torch_global.items()}}
            self._torch_ef_slots[slot_index] = {n: (self._t_from_vals(ef_src[n][1], ef_src[n][0]) if n in ef_src else torch.zeros_like(t)) for n, t in self._torch_global.items() if len(t.shape) == 2}
        else:
            self.slot_weights[slot_index], self.inner_optim_slots[slot_index], self.ef_residuals_slots[slot_index] = copy.deepcopy(sw_src), copy.deepcopy(ins), copy.deepcopy(ef_src)
        self._round_tokens[slot_index] = 0

    def run_steps(self, num_steps: int) -> list[dict[str, Any]]:
        trace: list[dict[str, Any]] = []
        for _ in range(num_steps):
            step = self.global_step + 1; lr = compute_inner_lr(step, warmup_steps=self.config.lr_warmup_steps, total_steps=self.config.total_steps, peak_lr=self.config.peak_lr, min_lr=self.config.min_lr)
            alloc, s_losses, s_toks = self.step_allocation(step), [], []; batches = self.stream.step_slot_batches(step, alloc)
            for slot in sorted(alloc.keys()):
                if self._torch_model is not None: loss_s = self._torch_inner_adamw_step(slot, batches[slot], lr)
                else:
                    loss_s, grads_s = self._forward_and_grad(self.slot_weights[slot], batches[slot], compute_grads=True)
                    adamw_step_slot(self.slot_weights[slot], grads_s, self.inner_optim_slots[slot], lr=lr)
                self.rng_state["slots"][str(slot)]["counter"] = step; toks_s = alloc[slot] * self.stream.tokens_per_microbatch
                self._round_tokens[slot] = self._round_tokens.get(slot, 0) + toks_s; s_losses.append(loss_s); s_toks.append(toks_s)
            step_loss = sum(l * w for l, w in zip(s_losses, s_toks)) / max(1, sum(s_toks))
            self.global_step, self.trailing_losses = step, (self.trailing_losses + [step_loss])[-20:]
            outer_synced, sl_used = (step % self.config.inner_steps_h == 0), (self.config.use_sparseloco and is_sparseloco_active(step, self.config.ef_warmup_steps))
            rolled_back = self._perform_outer_sync(step, sorted(alloc.keys())) if outer_synced else False
            trace.append({"global_step": step, "loss": step_loss, "inner_lr": lr, "active_slots": sorted(alloc.keys()), "microbatch_allocation": alloc, "global_tokens_step": sum(alloc.values()) * self.stream.tokens_per_microbatch, "outer_synced": outer_synced, "sparseloco_active": outer_synced and sl_used, "rolled_back": rolled_back})
        return trace

    def _sync_slots_from_global(self, updated_g: Mapping[str, tuple[list[int], list[float]]], step: int) -> None:
        is_t = self._torch_model is not None
        if self.transport is not None and self.coordinator_seed is not None:
            mb = encode_safetensors_dict({k: ("F32", list(sh), pack_f32_bytes(v)) for k, (sh, v) in updated_g.items()}, metadata={"round": str(self.outer_round), "step": str(step)})
            self.transport.broadcast_global_model(self.outer_round, mb, coordinator_seed_32b=self.coordinator_seed)
            for s in range(self.config.logical_worker_slots):
                _, tensors, _ = decode_safetensors_dict(self.transport.fetch_global_model(self.outer_round, requester_seed_32b=self.worker_seeds[s]))
                if is_t: self._torch_slot_params[s] = {k: self._t_from_vals(unpack_f32_bytes(buf), sh) for k, (_, sh, buf) in tensors.items()}
                else: self.slot_weights[s] = {k: (list(sh), unpack_f32_bytes(buf)) for k, (_, sh, buf) in tensors.items()}
                self._round_tokens[s] = 0
            if is_t:
                self._torch_global = {n: t.detach().clone() for n, t in self._torch_slot_params[0].items()}; self._torch_load_params(self._torch_global)
        else:
            for s in range(self.config.logical_worker_slots):
                if is_t: self._torch_slot_params[s] = {n: t.detach().clone() for n, t in self._torch_global.items()}
                else: self.slot_weights[s] = copy.deepcopy(self.model_weights)
                self._round_tokens[s] = 0

    def _perform_outer_sync(self, step: int, active_slots: Sequence[int]) -> bool:
        self.outer_round += 1; use_sl = self.config.use_sparseloco and is_sparseloco_active(step, self.config.ef_warmup_steps)
        beta_ef, peer_deltas, expected_slot_tokens, staged_ef, is_t = (self.config.beta_ef if use_sl else 0.0), {}, {}, {}, (self._torch_model is not None)
        peer_wire: dict[int, bytes] | None = {} if self.transport is not None else None
        g_map = self._t_to_map(self._torch_global) if is_t else self.model_weights
        for slot in active_slots:
            staged_ef[slot], toks = {}, max(1, self._round_tokens.get(slot, 1)); expected_slot_tokens[slot] = toks
            s_map = self._t_to_map(self._torch_slot_params[slot]) if is_t else self.slot_weights[slot]
            e_map = self._t_to_map(self._torch_ef_slots[slot]) if is_t else self.ef_residuals_slots[slot]
            acc_map = {n: ([beta_ef * e + (g - l) for e, g, l in zip(e_map[n][1], g_v, s_map[n][1])] if (len(sh) == 2 and use_sl) else [g - l for g, l in zip(g_v, s_map[n][1])]) for n, (sh, g_v) in g_map.items()}
            if self.wire_codec is not None:
                mode = "sparse" if use_sl else "dense"
                wb = self.wire_codec.encode_wire(acc_map, k=self.config.sparseloco_k) if use_sl else self.wire_codec.encode_dense_bf16_wire(acc_map)
                hat_map = self.wire_codec.decode_wire_dense(wb, expected_k=self.config.sparseloco_k) if use_sl else self.wire_codec.decode_dense_bf16_wire(wb)
                for n, (sh, _) in g_map.items():
                    if len(sh) == 2: staged_ef[slot][n] = (list(sh), [a - h for a, h in zip(acc_map[n], hat_map[n])] if use_sl else [0.0] * len(acc_map[n]))
                peer_deltas[slot] = hat_map
                if self.transport is not None:
                    self.transport.send_delta(self.outer_round, slot, wb, step=step, tokens_processed=toks, signer_seed_32b=self.worker_seeds[slot], wire_mode=mode, expected_k=self.config.sparseloco_k if use_sl else None)
            else:
                hat_map = {}
                for n, (sh, _) in g_map.items():
                    if len(sh) == 2 and use_sl: hat = _compress_2d_delta(acc_map[n], sh, self.config.sparseloco_k); staged_ef[slot][n], hat_map[n] = (list(sh), [a - h for a, h in zip(acc_map[n], hat)]), hat
                    else:
                        if len(sh) == 2: staged_ef[slot][n] = (list(sh), [0.0] * len(acc_map[n]))
                        hat_map[n] = _bf16_roundtrip(acc_map[n])
                peer_deltas[slot] = hat_map

        peer_tokens = dict(expected_slot_tokens)
        if self.transport is not None:
            assert self.wire_codec is not None
            envelopes = self.transport.collect_round_deltas(self.outer_round, active_slots, min_workers=min(3, len(active_slots)), timeout_sec=10.0)
            for s, env in envelopes.items():
                if env.tokens_processed != expected_slot_tokens.get(s) or env.round_idx != self.outer_round or env.step != step:
                    raise ValueError(f"slot {s} signed tokens_processed ({env.tokens_processed}) or round/step != coordinator allocation ({expected_slot_tokens.get(s)})")
            peer_wire, peer_tokens = {s: e.payload for s, e in envelopes.items()}, {s: e.tokens_processed for s, e in envelopes.items()}

        n_probe = min(16, self.probe_stream.num_windows) if (self.arch_spec is not None and self.config.seq_len >= 256) else min(2, self.probe_stream.num_windows)
        eval_fn = (lambda th, b: self._torch_eval_loss(th, b)) if is_t else (lambda th, b: self._forward_and_grad(th, b, compute_grads=False)[0])
        hres = self.hygiene.screen_round(round_idx=self.outer_round, theta_prev=g_map, peer_deltas=None if peer_wire is not None else peer_deltas, peer_tokens=peer_tokens, eval_loss_fn=eval_fn, probe_batch=self.probe_stream.probe_batch(self.outer_round, n_seqs=n_probe), probe_pool="pool2", outer_lr=self.config.outer_lr, peer_wire_bytes=peer_wire, wire_codec=self.wire_codec, wire_mode="sparse" if use_sl else "dense", expected_k=self.config.sparseloco_k if use_sl else None)
        self.last_hygiene_result = hres
        if hres.rolled_back or hres.aggregated_delta is None:
            for s in range(self.config.logical_worker_slots):
                if is_t: self._torch_slot_params[s] = {n: t.detach().clone() for n, t in self._torch_global.items()}
                else: self.slot_weights[s] = copy.deepcopy(self.model_weights)
                self._round_tokens[s] = 0
            return True

        agg, mu, o_v = hres.aggregated_delta, self.config.outer_momentum, (self._t_to_map(self._torch_outer_v) if is_t else self.outer_opt_state)
        updated_g: dict[str, tuple[list[int], list[float]]] = {}
        for n, (sh, vals) in g_map.items():
            if use_sl or self.config.use_sparseloco:
                updated_g[n] = (list(sh), [w - self.config.outer_lr * d for w, d in zip(vals, agg[n])])
            else:
                v_new = [mu * vp + d for vp, d in zip(o_v[n][1], agg[n])]
                if is_t: self._torch_outer_v[n] = self._t_from_vals(v_new, sh)
                else: self.outer_opt_state[n] = (list(sh), v_new)
                updated_g[n] = (list(sh), [w - self.config.outer_lr * (d + mu * vn) for w, d, vn in zip(vals, agg[n], v_new)])
        if is_t:
            for slot in active_slots:
                for n, (sh, ev) in staged_ef[slot].items(): self._torch_ef_slots[slot][n] = self._t_from_vals(ev, sh)
            self._torch_global = {n: self._t_from_vals(v, sh) for n, (sh, v) in updated_g.items()}; self._torch_load_params(self._torch_global)
        else:
            for slot in active_slots: self.ef_residuals_slots[slot].update(staged_ef[slot])
            self.model_weights = updated_g
        self._sync_slots_from_global(updated_g, step)
        return False

    def save_checkpoint(self, *, parent_round_hash: str | None = None, **kwargs: Any) -> tuple[dict[str, Any], Path]:
        next_step = self.global_step + 1; alloc = self.step_allocation(next_step)
        cursor = self.stream.build_cursor(global_step=self.global_step, slot_alloc=alloc, rng_state=self.rng_state, parent_round_hash=parent_round_hash)
        cur_lr = compute_inner_lr(self.global_step, warmup_steps=self.config.lr_warmup_steps, total_steps=self.config.total_steps, peak_lr=self.config.peak_lr, min_lr=self.config.min_lr)
        train_loss = self.trailing_losses[-1] if self.trailing_losses else self.evaluate_step_loss(next_step)
        ts = {"global_step": self.global_step, "outer_round": self.outer_round, "trailing_losses": list(self.trailing_losses), "g_ema": self.hygiene.g_ema, "active_slots": sorted(alloc.keys()), "round_tokens": {str(k): int(v) for k, v in self._round_tokens.items()}, "churn_schedule": asdict(self.churn_schedule) if self.churn_schedule is not None else None}
        if self._torch_model is not None:
            mw, ov = self._t_to_map(self._torch_global), self._t_to_map(self._torch_outer_v)
            sw, ef = {s: self._t_to_map(p) for s, p in self._torch_slot_params.items()}, {s: self._t_to_map(e) for s, e in self._torch_ef_slots.items()}
            inn = {s: {"adamw.step": ([1], [float(o["step"])]), **{f"m.{n}": v for n, v in self._t_to_map(o["m"]).items()}, **{f"v.{n}": v for n, v in self._t_to_map(o["v"]).items()}} for s, o in self._torch_slot_opt.items()}
        else:
            mw, ov, inn, sw, ef = self.model_weights, self.outer_opt_state, self.inner_optim_slots, self.slot_weights, self.ef_residuals_slots
        return save_four_slot_checkpoint(global_step=self.global_step, outer_round=self.outer_round, tokens_consumed=self.global_step * self.stream.global_batch_tokens, dataset_manifest_blake3=self.stream.dataset_manifest_blake3, metrics={"train_loss": train_loss, "outer_lr": self.config.outer_lr, "inner_lr": cur_lr}, data_stream_cursor=cursor, rng_state=self.rng_state, model_weights=mw, outer_opt_state=ov, inner_optim_slots=inn, slot_weights_slots=sw, ef_residuals_slots=ef, trainer_state=ts, config=self.config.to_dict(), **kwargs)
