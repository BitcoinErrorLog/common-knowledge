# SPDX-License-Identifier: Apache-2.0
"""Standalone multi-host authenticated CoordinatorDaemon and WorkerDaemon over TLS/mTLS SafetensorsHTTPTransport."""

from __future__ import annotations

import argparse, contextlib, copy, hashlib, hmac, json, math, sys, threading, time
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3, numpy as np

from ck_core.crypto import b64url_encode_nopad, ed25519_pubkey_from_seed, ed25519_sign, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_diloco.codec import (
    DEFAULT_MAX_MATERIALIZE_PARAMS, ModelArchSpec, SparseLoCoCodec, TensorSpec,
    decode_safetensors_dict, encode_safetensors_dict, pack_f32_bytes, unpack_f32_bytes,
)
from ck_diloco.records import assert_no_symlink_components, atomic_write_file_nofollow, read_file_bounded_nofollow, read_secret_file_nofollow
from ck_diloco.runner import (
    CanaryCommitReveal, ChurnSchedule, DeterministicTokenStream, DiLoCoConfig,
    HygieneRoundResult, NumericalFaultHygieneGate, _apply_nesterov_candidate,
    _build_torch_canonical_model, _resolve_torch_device, adamw_step_slot,
    arch_forward_and_grad, compute_inner_lr, init_arch_weights,
    init_micro_model_weights, is_sparseloco_active, micro_forward_and_grad, screen_round_torch,
)
from ck_diloco.sparseloco import (
    decode_dense_bf16_wire_arrays_fast, decode_wire_arrays_fast,
    encode_dense_bf16_wire_fast, encode_wire_fast,
)
from ck_diloco.transport import SafetensorsHTTPClient, SafetensorsHTTPTransport, TransportError, _status_resp_preimage, _validate_timeout_value


def _codec_for_config(cfg: DiLoCoConfig) -> SparseLoCoCodec:
    if cfg.arch_spec is not None: return SparseLoCoCodec(cfg.arch_spec)
    micro_arch = ModelArchSpec(name=f"micro-v{cfg.vocab_size}-d{cfg.d_model}", vocab_size=cfg.vocab_size, d_model=cfg.d_model, n_layers=1, n_q_heads=1, n_kv_heads=1, head_dim=cfg.d_model, ffn_dim=cfg.d_model, seq_len=cfg.seq_len)
    codec = object.__new__(SparseLoCoCodec)
    specs = (TensorSpec("model.embed_tokens.weight", (cfg.vocab_size, cfg.d_model)), TensorSpec("model.layers.0.mlp.proj.weight", (cfg.d_model, cfg.d_model)), TensorSpec("model.norm.weight", (cfg.d_model,)))
    codec.arch, codec.specs, codec.spec_by_name = micro_arch, specs, {s.name: s for s in specs}
    hdr: dict[str, Any] = {"__metadata__": {"_pad": "", "block_size": "256", "codec": "ck-sparseloco-v1", "index_dtype": "U16_LE", "k": "128", "lut_dtype": "F16"}}
    for sp in specs:
        hdr[f"{sp.name}.sparseloco_blob" if sp.ndim == 2 else sp.name] = {"dtype": "U8" if sp.ndim == 2 else "BF16", "shape": [sp.numel * 4] if sp.ndim == 2 else list(sp.shape), "data_offsets": [10**11, 10**11]}
    raw_len = len(json.dumps(hdr, separators=(",", ":"), ensure_ascii=True).encode("ascii")) + 256
    codec.fixed_header_json_bytes = ((raw_len + 63) // 64) * 64
    return codec


def _encode_model_weights(weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], *, round_idx: int, step: int) -> bytes:
    return encode_safetensors_dict({k: ("F32", [int(d) for d in sh], pack_f32_bytes(vals)) for k, (sh, vals) in weights.items()}, metadata={"round": str(round_idx), "step": str(step)})


def _decode_model_weights(raw: bytes) -> dict[str, tuple[list[int], list[float]]]:
    _, tensors, _ = decode_safetensors_dict(raw)
    return {k: ([int(d) for d in sh], unpack_f32_bytes(buf)) for k, (_, sh, buf) in tensors.items()}


def _forward_and_grad_for_config(cfg: DiLoCoConfig, weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], sequences: Sequence[Sequence[int]], *, compute_grads: bool) -> tuple[float, dict[str, list[float]]]:
    return arch_forward_and_grad(cfg.arch_spec, weights, sequences, compute_grads=compute_grads) if cfg.arch_spec is not None else micro_forward_and_grad(weights, sequences, compute_grads=compute_grads)


def _step_allocation(cfg: DiLoCoConfig, churn_schedule: ChurnSchedule | None, step: int) -> dict[int, int]:
    if churn_schedule is not None: return churn_schedule.step_allocation(step)
    n = cfg.logical_worker_slots; base, rem = divmod(cfg.microbatches_per_step, n)
    return {s: base + (1 if s < rem else 0) for s in range(n)}


def _read_seed_32b_file(path: Path) -> bytes:
    raw, _ = read_secret_file_nofollow(path, max_bytes=256)
    if len(raw) == 32: return raw
    txt = raw.decode("ascii").strip()
    if len(txt) == 64: return bytes.fromhex(txt)
    raise ValueError(f"secret file {path} must contain 32 raw bytes or 64 hex chars")


def _try_import_real_torch() -> Any | None:
    try:
        import torch  # type: ignore[import-not-found]
        return torch if (hasattr(torch, "nn") and hasattr(torch, "cuda")) else None
    except ImportError: return None


def _should_use_torch_backend(cfg: DiLoCoConfig, requested: bool | None) -> bool:
    if cfg.arch_spec is None:
        if requested is True: raise ValueError("PyTorch daemon backend requires config.arch_spec")
        return False
    n_params = sum(s.numel for s in cfg.arch_spec.tensor_specs())
    if requested is False:
        if n_params > DEFAULT_MAX_MATERIALIZE_PARAMS: raise ValueError(f"arch {cfg.arch_spec.name!r} ({n_params} params) exceeds pure-Python ceiling; PyTorch backend is required")
        return False
    if requested is True or n_params > DEFAULT_MAX_MATERIALIZE_PARAMS:
        if _try_import_real_torch() is None: raise ValueError(f"PyTorch runtime is required for arch {cfg.arch_spec.name!r} ({n_params} params)")
        return True
    return _try_import_real_torch() is not None


class _TorchDaemonBackend:
    """Shared PyTorch FP32/BF16-AMP model backend supporting 150M CKLlamaQKNormForCausalLM across daemons."""

    def __init__(self, cfg: DiLoCoConfig) -> None:
        assert cfg.arch_spec is not None
        torch = _try_import_real_torch()
        if torch is None: raise ValueError("real PyTorch runtime unavailable")
        self.torch, self.cfg, self.device = torch, cfg, _resolve_torch_device(torch, cfg.device)
        self.model = _build_torch_canonical_model(cfg.arch_spec, init_seed=cfg.init_seed)
        self.model.use_grad_checkpoint = bool(cfg.grad_checkpoint)
        if self.device != "cpu": self.model.to(self.device)

    def initial_weights(self) -> dict[str, Any]:
        return {n: p.detach().cpu().float().clone() for n, p in self.model.named_parameters()}

    def _amp_ctx(self) -> Any:
        if not (self.cfg.use_bf16_amp and hasattr(self.torch, "autocast")): return contextlib.nullcontext()
        return self.torch.autocast(device_type=("cuda" if self.device.startswith("cuda") else self.device), dtype=self.torch.bfloat16)

    def load_params(self, tmap: Mapping[str, Any]) -> None:
        with self.torch.no_grad():
            for n, p in self.model.named_parameters():
                src = tmap[n]
                if tuple(src.shape) != tuple(p.shape): raise ValueError(f"parameter {n!r} shape mismatch: {tuple(src.shape)} != {tuple(p.shape)}")
                p.copy_(src.to(device=p.device, dtype=p.dtype))

    def encode_weights(self, tmap: Mapping[str, Any], *, round_idx: int, step: int) -> bytes:
        return encode_safetensors_dict({k: ("F32", [int(d) for d in t.shape], np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4").tobytes()) for k, t in tmap.items()}, metadata={"round": str(round_idx), "step": str(step)})

    def decode_weights(self, raw: bytes) -> dict[str, Any]:
        _, tensors, _ = decode_safetensors_dict(raw)
        return {k: self.torch.from_numpy(np.frombuffer(buf, dtype="<f4").reshape(sh).copy()) for k, (_, sh, buf) in tensors.items()}

    def eval_loss(self, tmap: Mapping[str, Any], seqs: Sequence[Sequence[int]], *, restore: Mapping[str, Any]) -> float:
        torch, eff_mb, total_toks = self.torch, self.cfg.effective_microbatch_size, sum(max(0, len(s) - 1) for s in seqs)
        if total_toks == 0: raise ValueError("empty sequences passed to torch eval_loss")
        self.load_params(tmap)
        try:
            acc = 0.0
            with torch.no_grad():
                for i in range(0, len(seqs), eff_mb):
                    chunk = seqs[i : i + eff_mb]; mb_toks = sum(max(0, len(s) - 1) for s in chunk)
                    if mb_toks == 0: continue
                    with self._amp_ctx(): lv = float(self.model.forward_loss(torch.tensor(chunk, dtype=torch.long)).item())
                    acc += lv * (mb_toks / total_toks)
            return acc
        finally:
            self.load_params(restore)

    def inner_adamw_step(self, params: dict[str, Any], opt: dict[str, Any], seqs: Sequence[Sequence[int]], lr: float) -> float:
        torch = self.torch; self.load_params(params)
        for p in self.model.parameters(): p.grad = None
        try:
            total_toks = sum(max(0, len(s) - 1) for s in seqs)
            if total_toks == 0: raise ValueError("empty sequences passed to torch inner_adamw_step")
            eff_mb = self.cfg.effective_microbatch_size
            chunks, total_loss = [seqs[i : i + eff_mb] for i in range(0, len(seqs), eff_mb)], 0.0
            for chunk in chunks:
                mb_toks = sum(max(0, len(s) - 1) for s in chunk)
                if mb_toks == 0: continue
                w = mb_toks / total_toks
                with self._amp_ctx(): loss_t = self.model.forward_loss(torch.tensor(chunk, dtype=torch.long))
                (loss_t if len(chunks) == 1 else (loss_t * w)).backward()
                total_loss += float(loss_t.item()) * w
            with torch.no_grad():
                grads = {n: (p.grad.detach().cpu().float().clone() if p.grad is not None else torch.zeros_like(params[n])) for n, p in self.model.named_parameters()}
                gnorm = math.sqrt(sum(float((g * g).sum().item()) for g in grads.values()))
                scale = (1.0 / gnorm) if gnorm > 1.0 else 1.0
                opt["step"] = int(opt.get("step", 0)) + 1
                sn, m_map, v_map = opt["step"], opt.setdefault("m", {}), opt.setdefault("v", {})
                bc1, bc2 = 1.0 - (0.9 ** sn), 1.0 - (0.95 ** sn)
                for n, g_raw in grads.items():
                    g = g_raw * scale
                    m = m_map[n] = m_map.get(n, torch.zeros_like(params[n])) * 0.9 + g * 0.1
                    v = v_map[n] = v_map.get(n, torch.zeros_like(params[n])) * 0.95 + (g * g) * 0.05
                    wd = (lr * 0.1) if (len(params[n].shape) == 2 and "embed_tokens" not in n) else 0.0
                    params[n] = (params[n] * (1.0 - wd)) - ((m / bc1) / ((v / bc2).sqrt() + 1e-8)) * lr
            return total_loss
        finally:
            for p in self.model.parameters(): p.grad = None


class CoordinatorDaemon:
    """Standalone multi-host DiLoCo coordinator holding only its own Ed25519 seed and worker public keys."""

    def __init__(
        self, *, config: DiLoCoConfig, stream: DeterministicTokenStream, probe_stream: DeterministicTokenStream,
        coordinator_seed_32b: bytes, slot_signers: Mapping[int, str], wire_codec: SparseLoCoCodec | None = None,
        churn_schedule: ChurnSchedule | None = None, host: str = "127.0.0.1", port: int = 0,
        tls_certfile: Path | str | None = None, tls_keyfile: Path | str | None = None,
        tls_client_cafile: Path | str | None = None, allow_insecure_http: bool | None = None,
        shared_secret: bytes | None = None, socket_timeout_sec: float | None = None,
        control_timeout_sec: float | None = None, transfer_timeout_sec: float | None = None,
        max_transfer_timeout_sec: float | None = None, max_buffered_rounds: int = 4,
        canary_secret: bytes | None = None, mini_probe_cadence: int = 4, min_workers: int | None = None,
        experiment_uri: str = "", use_torch_backend: bool | None = None,
    ) -> None:
        if not isinstance(coordinator_seed_32b, (bytes, bytearray)) or len(coordinator_seed_32b) != 32: raise ValueError("coordinator_seed_32b must be exactly 32 bytes")
        if probe_stream is stream or probe_stream.pool_name != "pool2" or set(probe_stream.shard_paths) & set(stream.shard_paths): raise ValueError("distinct Pool-2 probe_stream required on CoordinatorDaemon")
        self.config, self.stream, self.probe_stream, self.churn_schedule, self.experiment_uri = config, stream, probe_stream, churn_schedule, str(experiment_uri or "")
        self._coordinator_seed = bytes(coordinator_seed_32b)
        self.coordinator_pubkey = z32_encode(ed25519_pubkey_from_seed(self._coordinator_seed))
        self.wire_codec = wire_codec if wire_codec is not None else _codec_for_config(config)
        self.min_workers = int(min_workers) if min_workers is not None else min(3, max(1, len(slot_signers)))
        if not (1 <= self.min_workers <= len(slot_signers)): raise ValueError(f"min_workers ({self.min_workers}) must satisfy 1 <= min_workers <= len(slot_signers) ({len(slot_signers)})")
        self.mini_probe_cadence, self.canary, self.hygiene = max(1, int(mini_probe_cadence)), CanaryCommitReveal(canary_secret), NumericalFaultHygieneGate()
        self._torch_backend: _TorchDaemonBackend | None = _TorchDaemonBackend(config) if _should_use_torch_backend(config, use_torch_backend) else None
        if self._torch_backend is not None:
            torch = self._torch_backend.torch
            self._torch_weights: dict[str, Any] = self._torch_backend.initial_weights()
            self._torch_outer_v: dict[str, Any] = {n: torch.zeros_like(t) for n, t in self._torch_weights.items()}
            self.model_weights: dict[str, tuple[list[int], list[float]]] = {}
            self.outer_opt_state: dict[str, tuple[list[int], list[float]]] = {}
        else:
            self._torch_weights, self._torch_outer_v = {}, {}
            self.model_weights = init_arch_weights(config.arch_spec, init_seed=config.init_seed) if config.arch_spec is not None else init_micro_model_weights(config.vocab_size, config.d_model, init_seed=config.init_seed)
            self.outer_opt_state = {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in self.model_weights.items()}
        self.global_step, self.outer_round, self.done, self.quarantined, self.quarantine_reason = 0, 0, False, False, None
        self.last_hygiene_result: HygieneRoundResult | None = None
        self.canary_commitments: dict[int, dict[str, Any]] = {}; self.canary_reveals: dict[int, dict[str, Any]] = {}
        self.wot_flag_history: dict[int, tuple[int, ...]] = {}; self.round_history: list[dict[str, Any]] = []
        self._current_model_blake3, self._state_lock = "", threading.Lock()
        self.transport = SafetensorsHTTPTransport(
            codec=self.wire_codec, slot_signers=slot_signers, coordinator_pubkey=self.coordinator_pubkey,
            host=host, port=port, expected_k=config.sparseloco_k if config.use_sparseloco else None,
            shared_secret=shared_secret, socket_timeout_sec=socket_timeout_sec,
            control_timeout_sec=control_timeout_sec, transfer_timeout_sec=transfer_timeout_sec,
            max_transfer_timeout_sec=max_transfer_timeout_sec, max_buffered_rounds=max_buffered_rounds,
            max_slots_per_round=max(config.logical_worker_slots, len(slot_signers)),
            tls_certfile=tls_certfile, tls_keyfile=tls_keyfile, tls_client_cafile=tls_client_cafile,
            allow_insecure_http=allow_insecure_http, require_put_nonces=True, status_provider=self._signed_status_payload,
        )

    @property
    def uses_torch_backend(self) -> bool: return self._torch_backend is not None
    @property
    def param_count(self) -> int: return sum(int(t.numel()) for t in self._torch_weights.values()) if self._torch_backend is not None else sum(len(v) for _, v in self.model_weights.values())
    @property
    def base_url(self) -> str: return self.transport.base_url
    @property
    def server_cert_sha256(self) -> str | None: return self.transport.server_cert_sha256
    def _n_probe(self) -> int: return min(16, self.probe_stream.num_windows) if (self.config.arch_spec is not None and self.config.seq_len >= 256) else min(2, self.probe_stream.num_windows)
    def _step_allocation(self, step: int) -> dict[int, int]: return _step_allocation(self.config, self.churn_schedule, step)

    def _prepare_round_commitment(self, round_idx: int) -> dict[str, Any]:
        doc = self.canary.commit(round_idx, self.probe_stream.num_windows, self._n_probe(), experiment_uri=self.experiment_uri, pool2_manifest_blake3=self.probe_stream.dataset_manifest_blake3, parent_model_blake3=self._current_model_blake3)
        self.canary_commitments[round_idx] = doc
        return doc

    def _signed_status_payload(self) -> tuple[bytes, str, str, str]:
        with self._state_lock:
            active_r, alloc = self.outer_round + 1, self._step_allocation(self.global_step + 1)
            doc: dict[str, Any] = {
                "active_round": active_r, "committed_round": self.outer_round, "global_step": self.global_step,
                "inner_steps_h": self.config.inner_steps_h, "ef_warmup_steps": self.config.ef_warmup_steps,
                "use_sparseloco": self.config.use_sparseloco, "logical_worker_slots": self.config.logical_worker_slots,
                "active_slots": sorted(alloc.keys()), "experiment_uri": self.experiment_uri,
                "pool2_manifest_blake3": self.probe_stream.dataset_manifest_blake3, "committed_model_blake3": self._current_model_blake3,
                "canary_commitment": self.canary_commitments.get(active_r), "last_canary_reveal": self.canary_reveals.get(self.outer_round),
                "canary_reveals": {str(r): self.canary_reveals[r] for r in sorted(self.canary_reveals)[-4:]},
                "last_wot_flags": list(self.wot_flag_history.get(self.outer_round, ())), "done": self.done, "quarantined": self.quarantined,
            }
        raw = canonicalize_jcs(doc)
        sha_h, b3_h = hashlib.sha256(raw).hexdigest(), blake3.blake3(raw).hexdigest()
        return raw, sha_h, b3_h, b64url_encode_nopad(ed25519_sign(self._coordinator_seed, _status_resp_preimage(sha_h, b3_h)))

    def _encode_current_model(self, round_idx: int, step: int) -> bytes:
        return self._torch_backend.encode_weights(self._torch_weights, round_idx=round_idx, step=step) if self._torch_backend is not None else _encode_model_weights(self.model_weights, round_idx=round_idx, step=step)

    def start(self) -> str:
        if self.transport._server is not None: return self.transport.base_url
        b3 = self.transport.publish_local_model(0, self._encode_current_model(round_idx=0, step=0), coordinator_seed_32b=self._coordinator_seed)
        with self._state_lock:
            self._current_model_blake3 = b3; self._prepare_round_commitment(1)
        return self.transport.start()

    def stop(self) -> None: self.transport.stop()
    def __enter__(self) -> CoordinatorDaemon: self.start(); return self
    def __exit__(self, *_: Any) -> None: self.stop()

    def _round_slot_plan(self, start_step: int, end_step: int) -> tuple[dict[int, int], dict[int, list[list[int]]]]:
        expected_tokens: dict[int, int] = {}; assigned_mini_probes: dict[int, list[list[int]]] = {}
        for st in range(start_step, end_step + 1):
            alloc = self._step_allocation(st); batches = self.stream.step_slot_batches(st, alloc)
            for slot, mbs in alloc.items():
                expected_tokens[slot] = expected_tokens.get(slot, 0) + mbs * self.stream.tokens_per_microbatch
                if slot not in assigned_mini_probes and batches.get(slot): assigned_mini_probes[slot] = list(batches[slot][:4])
        return expected_tokens, assigned_mini_probes

    def _quarantine_round(self, target_round: int, reason: str, rejected_slots: dict[int, str], accepted_slots: Sequence[int] = (), wot_flags: Sequence[int] = ()) -> dict[str, Any]:
        self.transport.abort_round(target_round)
        with self._state_lock: self.quarantined, self.quarantine_reason = True, reason
        rec = {"round_idx": target_round, "global_step": self.global_step, "rolled_back": True, "quarantine_reason": reason, "accepted_slots": list(accepted_slots), "rejected_slots": dict(rejected_slots), "wot_flags": list(wot_flags), "canary_reveal": None}
        self.round_history.append(rec)
        return rec

    def run_round(self, *, timeout_sec: float | None = None) -> dict[str, Any]:
        if self.quarantined: raise RuntimeError(f"coordinator is quarantined: {self.quarantine_reason}")
        eff_timeout = max(60.0, self.transport.transfer_timeout_sec) if timeout_sec is None else _validate_timeout_value("timeout_sec", timeout_sec)
        target_round, start_step, target_step = self.outer_round + 1, self.global_step + 1, self.global_step + self.config.inner_steps_h
        use_sl = self.config.use_sparseloco and is_sparseloco_active(target_step, self.config.ef_warmup_steps)
        expected_mode = "sparse" if use_sl else "dense"
        if target_round not in self.canary_commitments: self._prepare_round_commitment(target_round)
        expected_tokens, assigned_mini_probes = self._round_slot_plan(start_step, target_step)
        expected_slots = sorted(s for s in expected_tokens if s in self.transport.slot_signers)
        if len(expected_slots) < self.min_workers: raise TransportError(f"round {target_round} authorized active slots ({len(expected_slots)}) < min_workers ({self.min_workers})")

        envelopes = self.transport.collect_round_deltas(target_round, expected_slots, min_workers=self.min_workers, timeout_sec=eff_timeout, finalize=False)
        peer_wire, peer_tokens, meta_rejected, seen_signers = {}, {}, {}, set()
        for slot, env in envelopes.items():
            exp_signer = self.transport.slot_signers.get(slot)
            if (env.round_idx != target_round or env.step != target_step or env.tokens_processed != expected_tokens.get(slot) or env.wire_mode != expected_mode or env.signer_pubkey != exp_signer or env.signer_pubkey in seen_signers):
                meta_rejected[slot] = "metadata_or_signer_mismatch"; continue
            seen_signers.add(env.signer_pubkey); peer_wire[slot], peer_tokens[slot] = env.payload, env.tokens_processed

        if len(peer_wire) < self.min_workers:
            return self._quarantine_round(target_round, f"round_{target_round}_post_filter_quorum_failed ({len(peer_wire)} < {self.min_workers})", meta_rejected)

        reveal_doc = self.canary.reveal(target_round, self.probe_stream.num_windows, self._n_probe(), experiment_uri=self.experiment_uri, pool2_manifest_blake3=self.probe_stream.dataset_manifest_blake3, parent_model_blake3=self._current_model_blake3)
        probe_batch = self.probe_stream.probe_batch_from_indices(reveal_doc["indices"])
        updated_torch_g: dict[str, Any] | None = None; updated_torch_v: dict[str, Any] | None = None
        updated_g: dict[str, tuple[list[int], list[float]]] | None = None; updated_ov: dict[str, tuple[list[int], list[float]]] | None = None
        if self._torch_backend is not None:
            eval_t = lambda th, b: self._torch_backend.eval_loss(th, b, restore=self._torch_weights)  # type: ignore[union-attr]
            hres, updated_torch_g, updated_torch_v = screen_round_torch(
                torch_mod=self._torch_backend.torch, hygiene=self.hygiene, round_idx=target_round,
                theta_global=self._torch_weights, outer_v=self._torch_outer_v, peer_tokens=peer_tokens,
                eval_loss_fn=eval_t, probe_batch=probe_batch, outer_lr=self.config.outer_lr,
                outer_momentum=self.config.outer_momentum, use_sparseloco=use_sl, min_accepted_workers=self.min_workers,
                peer_wire=peer_wire, wire_codec=self.wire_codec, expected_k=self.config.sparseloco_k if use_sl else None,
                assigned_mini_probes=assigned_mini_probes, mini_probe_cadence=self.mini_probe_cadence,
            )
            if not hres.rolled_back and hres.g_ema_after is not None: self.hygiene.g_ema = hres.g_ema_after
        else:
            eval_fn = lambda th, b: _forward_and_grad_for_config(self.config, th, b, compute_grads=False)[0]
            hres = self.hygiene.screen_round(
                round_idx=target_round, theta_prev=self.model_weights, peer_deltas=None, peer_tokens=peer_tokens,
                eval_loss_fn=eval_fn, probe_batch=probe_batch, probe_pool="pool2", outer_lr=self.config.outer_lr,
                outer_momentum=(0.0 if use_sl else self.config.outer_momentum), outer_velocity=(None if use_sl else self.outer_opt_state),
                min_accepted_workers=self.min_workers, peer_wire_bytes=peer_wire, wire_codec=self.wire_codec,
                wire_mode=expected_mode, expected_k=self.config.sparseloco_k if use_sl else None,
                assigned_mini_probes=assigned_mini_probes, mini_probe_cadence=self.mini_probe_cadence,
            )
            if not hres.rolled_back and hres.aggregated_delta is not None and len(hres.accepted_slots) >= self.min_workers:
                updated_g, v_next = _apply_nesterov_candidate(self.model_weights, hres.aggregated_delta, outer_lr=self.config.outer_lr, outer_momentum=(0.0 if use_sl else self.config.outer_momentum), outer_velocity=(None if use_sl else self.outer_opt_state))
                updated_ov = v_next if v_next is not None else copy.deepcopy(self.outer_opt_state)

        with self._state_lock: self.last_hygiene_result = hres
        if hres.rolled_back or len(hres.accepted_slots) < self.min_workers:
            reason = f"round_{target_round}_post_hygiene_quorum_failed ({len(hres.accepted_slots)} < {self.min_workers})" if len(hres.accepted_slots) < self.min_workers else f"round_{target_round}_hygiene_rollback"
            return self._quarantine_round(target_round, reason, {**meta_rejected, **hres.rejected_slots}, hres.accepted_slots, hres.wot_flags)

        if self._torch_backend is not None:
            assert updated_torch_g is not None and updated_torch_v is not None
            model_bytes = self._torch_backend.encode_weights(updated_torch_g, round_idx=target_round, step=target_step)
        else:
            assert updated_g is not None and updated_ov is not None
            model_bytes = _encode_model_weights(updated_g, round_idx=target_round, step=target_step)
        model_b3 = self.transport.publish_local_model(target_round, model_bytes, coordinator_seed_32b=self._coordinator_seed)
        self.transport.commit_round(target_round)
        with self._state_lock:
            if self._torch_backend is not None:
                assert updated_torch_g is not None and updated_torch_v is not None
                self._torch_weights, self._torch_outer_v = updated_torch_g, updated_torch_v
                self._torch_backend.load_params(self._torch_weights)
            else:
                assert updated_g is not None and updated_ov is not None
                self.model_weights, self.outer_opt_state = updated_g, updated_ov
            self.global_step, self.outer_round, self._current_model_blake3 = target_step, target_round, model_b3
            self.canary_reveals[target_round], self.wot_flag_history[target_round] = reveal_doc, hres.wot_flags
            self._prepare_round_commitment(target_round + 1)
        rec = {
            "round_idx": target_round, "global_step": target_step, "use_sparseloco": use_sl, "rolled_back": False,
            "accepted_slots": list(hres.accepted_slots), "rejected_slots": {**meta_rejected, **hres.rejected_slots},
            "wot_flags": list(hres.wot_flags), "base_probe_loss": hres.base_probe_loss, "combined_probe_loss": hres.combined_probe_loss,
            "model_blake3": model_b3, "canary_commitment": self.canary_commitments[target_round], "canary_reveal": reveal_doc,
        }
        self.round_history.append(rec)
        return rec

    def run_rounds(self, num_rounds: int, *, timeout_sec: float | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(num_rounds):
            res = self.run_round(timeout_sec=timeout_sec); out.append(res)
            if res["rolled_back"]: break
        with self._state_lock: self.done = True
        return out


class WorkerDaemon:
    """Standalone remote DiLoCo worker holding ONLY its own Ed25519 signing seed and coordinator public key."""

    def __init__(
        self, *, slot_index: int, worker_seed_32b: bytes, coordinator_url: str, coordinator_pubkey: str,
        config: DiLoCoConfig, stream: DeterministicTokenStream, wire_codec: SparseLoCoCodec | None = None,
        churn_schedule: ChurnSchedule | None = None, tls_cafile: Path | str | None = None,
        pinned_cert_sha256: str | None = None, tls_client_certfile: Path | str | None = None,
        tls_client_keyfile: Path | str | None = None, allow_insecure_http: bool = False,
        shared_secret: bytes | None = None, socket_timeout_sec: float | None = None,
        control_timeout_sec: float | None = None, transfer_timeout_sec: float | None = None,
        max_transfer_timeout_sec: float | None = None,
        experiment_uri: str | None = None, pool2_manifest_blake3: str | None = None,
        use_torch_backend: bool | None = None,
    ) -> None:
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not (0 <= slot_index < config.logical_worker_slots): raise ValueError(f"invalid worker slot_index: {slot_index!r}")
        if not isinstance(worker_seed_32b, (bytes, bytearray)) or len(worker_seed_32b) != 32: raise ValueError("worker_seed_32b must be exactly 32 bytes")
        self.slot_index, self.config, self.stream, self.churn_schedule = slot_index, config, stream, churn_schedule
        self.experiment_uri, self.pool2_manifest_blake3 = experiment_uri, pool2_manifest_blake3
        self.wire_codec = wire_codec if wire_codec is not None else _codec_for_config(config)
        self._torch_backend: _TorchDaemonBackend | None = _TorchDaemonBackend(config) if _should_use_torch_backend(config, use_torch_backend) else None
        self.client = SafetensorsHTTPClient(
            base_url=coordinator_url, codec=self.wire_codec, coordinator_pubkey=coordinator_pubkey,
            signer_seed_32b=bytes(worker_seed_32b), slot_index=slot_index, tls_cafile=tls_cafile,
            pinned_cert_sha256=pinned_cert_sha256, tls_client_certfile=tls_client_certfile,
            tls_client_keyfile=tls_client_keyfile, allow_insecure_http=allow_insecure_http,
            shared_secret=shared_secret, socket_timeout_sec=socket_timeout_sec,
            control_timeout_sec=control_timeout_sec, transfer_timeout_sec=transfer_timeout_sec,
            max_transfer_timeout_sec=max_transfer_timeout_sec, expected_k=config.sparseloco_k if config.use_sparseloco else None,
        )
        self.inner_optim: dict[str, tuple[list[int], list[float]]] = {"adamw.step": ([1], [0.0])}
        self._torch_opt: dict[str, Any] = {"step": 0, "m": {}, "v": {}}
        self.ef_residuals: dict[str, tuple[list[int], list[float]]] = {}; self._torch_ef: dict[str, Any] = {}
        self.verified_canary_reveals: dict[int, bool] = {}
        self.loaded_global_round: int | None = None; self.loaded_global_step: int | None = None; self.loaded_global_blake3: str | None = None
        self._loaded_torch_weights: dict[str, Any] | None = None; self._loaded_model_weights: dict[str, tuple[list[int], list[float]]] | None = None
        self.model_fetch_count = self.model_cache_hit_count = self.model_bytes_downloaded = 0

    @property
    def uses_torch_backend(self) -> bool: return self._torch_backend is not None
    @property
    def worker_pubkey(self) -> str: return self.client.signer_pubkey
    def _step_allocation(self, step: int) -> dict[int, int]: return _step_allocation(self.config, self.churn_schedule, step)

    def _wait_for_committed_round(self, target_committed_round: int, *, poll_timeout_sec: float) -> dict[str, Any]:
        deadline, last_err = time.monotonic() + max(0.05, float(poll_timeout_sec)), None
        while (rem := deadline - time.monotonic()) > 0:
            try:
                st = self.client.fetch_status(timeout_sec=min(self.client.control_timeout_sec, max(0.05, rem)))
                if time.monotonic() > deadline: break
                if st.get("quarantined") or int(st.get("committed_round", -1)) >= target_committed_round: return st
            except TransportError as exc: last_err = exc
            if (sleep_rem := deadline - time.monotonic()) <= 0: break
            time.sleep(min(0.03, sleep_rem))
        raise TransportError(f"timed out waiting for coordinator committed_round >= {target_committed_round} (last_err={last_err})")

    def _decode_verified_model_weights(self, raw_model: bytes, *, expected_round: int, expected_step: int) -> dict[str, Any]:
        meta, tensors, _ = decode_safetensors_dict(raw_model)
        if "round" in meta and str(meta["round"]) != str(expected_round): raise TransportError(f"downloaded model metadata round {meta['round']!r} != expected {expected_round}")
        if "step" in meta and str(meta["step"]) != str(expected_step): raise TransportError(f"downloaded model metadata step {meta['step']!r} != expected {expected_step}")
        for k, (dt, _, _) in tensors.items():
            if dt != "F32": raise TransportError(f"expected F32 global model tensor {k!r}, got {dt!r}")
        if self._torch_backend is not None:
            torch = self._torch_backend.torch
            return {k: torch.from_numpy(np.frombuffer(buf, dtype="<f4").reshape(sh).copy()) for k, (_, sh, buf) in tensors.items()}
        return {k: ([int(d) for d in sh], unpack_f32_bytes(buf)) for k, (_, sh, buf) in tensors.items()}

    def sync_to_global(self, target_round: int, *, expected_step: int | None = None, status: Mapping[str, Any] | None = None, poll_timeout_sec: float | None = None) -> tuple[str, dict[str, Any]]:
        if isinstance(target_round, bool) or not isinstance(target_round, int) or target_round < 0: raise ValueError("target_round must be a non-negative integer")
        eff_poll = max(60.0, self.client.transfer_timeout_sec) if poll_timeout_sec is None else _validate_timeout_value("poll_timeout_sec", poll_timeout_sec)
        st = status if status is not None else self._wait_for_committed_round(target_round, poll_timeout_sec=eff_poll)
        exp_step = target_round * self.config.inner_steps_h if expected_step is None else int(expected_step)
        st_round, st_step, st_b3 = st.get("committed_round"), st.get("global_step"), str(st.get("committed_model_blake3") or "").strip().lower()
        st_has_b3 = len(st_b3) == 64 and all(c in "0123456789abcdef" for c in st_b3)
        st_matches_round = not isinstance(st_round, bool) and isinstance(st_round, int) and st_round == target_round
        st_matches_step = not isinstance(st_step, bool) and isinstance(st_step, int) and st_step == exp_step
        loaded = self._loaded_torch_weights if self._torch_backend is not None else self._loaded_model_weights
        same_loaded = loaded is not None and self.loaded_global_round == target_round and self.loaded_global_step == exp_step and self.loaded_global_blake3 is not None
        if st_matches_round and not st_matches_step: raise TransportError(f"coordinator global_step {st_step!r} != expected {exp_step} for round {target_round}")
        if st_matches_round and not st_has_b3: raise TransportError(f"coordinator status missing valid 64-hex committed_model_blake3 for round {target_round}")
        if st_matches_round and same_loaded and hmac.compare_digest(self.loaded_global_blake3, st_b3):
            self.model_cache_hit_count += 1; return self.loaded_global_blake3, loaded
        if not st_matches_round and same_loaded:
            assert self.loaded_global_blake3 is not None
            raw_opt = self.client.fetch_global_model_if_changed(target_round, known_blake3=self.loaded_global_blake3)
            if raw_opt is None:
                self.model_cache_hit_count += 1; return self.loaded_global_blake3, loaded
            raw_model = raw_opt
        else:
            raw_model = self.client.fetch_global_model(target_round)
        actual_b3 = blake3.blake3(raw_model).hexdigest()
        if st_matches_round and not hmac.compare_digest(actual_b3, st_b3): raise TransportError(f"downloaded model round {target_round} BLAKE3 digest mismatch against coordinator status")
        decoded = self._decode_verified_model_weights(raw_model, expected_round=target_round, expected_step=exp_step)
        self.loaded_global_round, self.loaded_global_step, self.loaded_global_blake3 = target_round, exp_step, actual_b3
        if self._torch_backend is not None: self._loaded_torch_weights = decoded
        else: self._loaded_model_weights = decoded
        self.model_fetch_count += 1; self.model_bytes_downloaded += len(raw_model)
        return actual_b3, decoded

    def run_round(self, round_idx: int, *, poll_timeout_sec: float | None = None) -> dict[str, Any]:
        if round_idx < 1: raise ValueError("round_idx must be >= 1")
        eff_poll = max(60.0, self.client.transfer_timeout_sec) if poll_timeout_sec is None else _validate_timeout_value("poll_timeout_sec", poll_timeout_sec)
        pre_status = self._wait_for_committed_round(round_idx - 1, poll_timeout_sec=eff_poll)
        if pre_status.get("quarantined"):
            return {"round_idx": round_idx, "slot_index": self.slot_index, "status": "coordinator_quarantined", "quarantined": True, "canary_reveal_verified": False}
        pre_commit = pre_status.get("canary_commitment")
        exp_pool2_b3 = self.pool2_manifest_blake3 if self.pool2_manifest_blake3 is not None else self.stream.dataset_manifest_blake3
        exp_uri = self.experiment_uri if self.experiment_uri is not None else str(pre_status.get("experiment_uri", ""))
        if not CanaryCommitReveal.validate_commitment(pre_commit, expected_round_idx=round_idx, expected_experiment_uri=exp_uri, expected_pool2_manifest_blake3=exp_pool2_b3):
            raise TransportError(f"round {round_idx} missing or invalid pre-round canary commitment; aborting before inner steps")
        parent_step = (round_idx - 1) * self.config.inner_steps_h
        parent_model_b3, loaded_parent = self.sync_to_global(round_idx - 1, expected_step=parent_step, status=pre_status, poll_timeout_sec=eff_poll)
        if not CanaryCommitReveal.validate_commitment(pre_commit, expected_round_idx=round_idx, expected_experiment_uri=exp_uri, expected_pool2_manifest_blake3=exp_pool2_b3, expected_parent_model_blake3=parent_model_b3):
            raise TransportError(f"round {round_idx} missing or invalid pre-round canary commitment; aborting before inner steps")
        assert isinstance(pre_commit, Mapping)

        start_step, end_step = parent_step + 1, round_idx * self.config.inner_steps_h
        use_sl = self.config.use_sparseloco and is_sparseloco_active(end_step, self.config.ef_warmup_steps)
        beta_ef, wire_mode, toks_round, last_loss = (self.config.beta_ef if use_sl else 0.0), ("sparse" if use_sl else "dense"), 0, 0.0

        if self._torch_backend is not None:
            torch = self._torch_backend.torch
            global_t = loaded_parent; local_t = {k: v.detach().clone() for k, v in global_t.items()}
            if not self._torch_ef: self._torch_ef = {k: torch.zeros_like(v) for k, v in global_t.items() if len(v.shape) == 2}
            for step in range(start_step, end_step + 1):
                alloc = self._step_allocation(step)
                if self.slot_index not in alloc: continue
                lr = compute_inner_lr(step, warmup_steps=self.config.lr_warmup_steps, total_steps=self.config.total_steps, peak_lr=self.config.peak_lr, min_lr=self.config.min_lr)
                last_loss = self._torch_backend.inner_adamw_step(local_t, self._torch_opt, self.stream.step_slot_batches(step, alloc)[self.slot_index], lr)
                toks_round += alloc[self.slot_index] * self.stream.tokens_per_microbatch
            acc_np = {n: ((beta_ef * self._torch_ef[n] + (g_t - local_t[n])) if (len(g_t.shape) == 2 and use_sl) else (g_t - local_t[n])).detach().cpu().numpy().astype(np.float32, copy=False) for n, g_t in global_t.items()}
            wb = encode_wire_fast(self.wire_codec, acc_np, k=self.config.sparseloco_k) if use_sl else encode_dense_bf16_wire_fast(self.wire_codec, acc_np)
            hat_np = decode_wire_arrays_fast(self.wire_codec, wb, expected_k=self.config.sparseloco_k) if use_sl else decode_dense_bf16_wire_arrays_fast(self.wire_codec, wb)
            for n, g_t in global_t.items():
                if len(g_t.shape) == 2: self._torch_ef[n] = torch.from_numpy((acc_np[n] - hat_np[n]).astype(np.float32, copy=True)) if use_sl else torch.zeros_like(g_t)
        else:
            global_weights = loaded_parent; local_weights = copy.deepcopy(global_weights)
            if not self.ef_residuals: self.ef_residuals = {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in global_weights.items() if len(sh) == 2}
            for step in range(start_step, end_step + 1):
                alloc = self._step_allocation(step)
                if self.slot_index not in alloc: continue
                lr = compute_inner_lr(step, warmup_steps=self.config.lr_warmup_steps, total_steps=self.config.total_steps, peak_lr=self.config.peak_lr, min_lr=self.config.min_lr)
                last_loss, grads = _forward_and_grad_for_config(self.config, local_weights, self.stream.step_slot_batches(step, alloc)[self.slot_index], compute_grads=True)
                adamw_step_slot(local_weights, grads, self.inner_optim, lr=lr)
                toks_round += alloc[self.slot_index] * self.stream.tokens_per_microbatch
            acc_map = {n: ([beta_ef * e + (g - l) for e, g, l in zip(self.ef_residuals[n][1], g_v, local_weights[n][1])] if (len(sh) == 2 and use_sl) else [g - l for g, l in zip(g_v, local_weights[n][1])]) for n, (sh, g_v) in global_weights.items()}
            wb = self.wire_codec.encode_wire(acc_map, k=self.config.sparseloco_k) if use_sl else self.wire_codec.encode_dense_bf16_wire(acc_map)
            hat_map = self.wire_codec.decode_wire_dense(wb, expected_k=self.config.sparseloco_k) if use_sl else self.wire_codec.decode_dense_bf16_wire(wb)
            for n, (sh, _) in global_weights.items():
                if len(sh) == 2: self.ef_residuals[n] = (list(sh), [a - h for a, h in zip(acc_map[n], hat_map[n])] if use_sl else [0.0] * len(acc_map[n]))

        receipt = self.client.send_delta(round_idx, self.slot_index, wb, step=end_step, tokens_processed=max(1, toks_round), wire_mode=wire_mode, expected_k=self.config.sparseloco_k if use_sl else None)
        post_status = self._wait_for_committed_round(round_idx, poll_timeout_sec=eff_poll)
        if post_status.get("quarantined"):
            self.verified_canary_reveals[round_idx] = False
            return {"round_idx": round_idx, "slot_index": self.slot_index, "step": end_step, "tokens_processed": toks_round, "last_local_loss": last_loss, "wire_mode": wire_mode, "delta_blake3": receipt.blake3, "model_blake3": None, "canary_reveal_verified": False, "quarantined": True}

        reveals_map = post_status.get("canary_reveals")
        post_reveal = reveals_map.get(str(round_idx)) if isinstance(reveals_map, Mapping) and str(round_idx) in reveals_map else post_status.get("last_canary_reveal")
        reveal_verified = isinstance(post_reveal, Mapping) and CanaryCommitReveal.verify_reveal(pre_commit, post_reveal, expected_round_idx=round_idx, expected_experiment_uri=exp_uri, expected_pool2_manifest_blake3=exp_pool2_b3, expected_parent_model_blake3=parent_model_b3)
        self.verified_canary_reveals[round_idx] = reveal_verified
        if not reveal_verified: raise TransportError(f"round {round_idx} coordinator canary reveal missing or invalid; refusing next outer model")

        next_b3, _ = self.sync_to_global(round_idx, expected_step=end_step, status=post_status, poll_timeout_sec=eff_poll)
        return {"round_idx": round_idx, "slot_index": self.slot_index, "step": end_step, "tokens_processed": toks_round, "last_local_loss": last_loss, "wire_mode": wire_mode, "delta_blake3": receipt.blake3, "model_blake3": next_b3, "canary_reveal_verified": True, "quarantined": False}

    def run_rounds(self, num_rounds: int, *, poll_timeout_sec: float | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for r in range(1, num_rounds + 1):
            res = self.run_round(r, poll_timeout_sec=poll_timeout_sec); results.append(res)
            if res.get("quarantined") or res.get("status") == "coordinator_quarantined": break
        return results


def _load_config_json(path: Path | None) -> DiLoCoConfig:
    if path is None: return DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    doc = loads_strict_ijson(read_file_bounded_nofollow(assert_no_symlink_components(path.parent, path.name), max_bytes=262_144))
    if not isinstance(doc, dict): raise ValueError("config JSON must be an object")
    return DiLoCoConfig.from_dict(doc)


def _add_common_daemon_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config-json", type=Path, default=None); p.add_argument("--shard", type=Path, action="append", required=True)
    p.add_argument("--allow-insecure-http", action="store_true"); p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--dataset-manifest-blake3", default="d" * 64); p.add_argument("--use-torch", action="store_true"); p.add_argument("--out-summary", type=Path, default=None)
    p.add_argument("--control-timeout-sec", type=float, default=None); p.add_argument("--transfer-timeout-sec", type=float, default=None); p.add_argument("--max-transfer-timeout-sec", type=float, default=None)


def add_coordinator_args(c: argparse.ArgumentParser) -> None:
    _add_common_daemon_args(c)
    c.add_argument("--probe-shard", type=Path, action="append", required=True); c.add_argument("--coordinator-seed-file", type=Path, required=True)
    c.add_argument("--slot-signers-json", type=Path, required=True); c.add_argument("--host", default="127.0.0.1"); c.add_argument("--port", type=int, default=0)
    c.add_argument("--tls-cert", type=Path, default=None); c.add_argument("--tls-key", type=Path, default=None); c.add_argument("--tls-client-ca", type=Path, default=None)
    c.add_argument("--min-workers", type=int, default=None); c.add_argument("--mini-probe-cadence", type=int, default=4); c.add_argument("--round-timeout-sec", type=float, default=None)
    c.add_argument("--experiment-uri", default=""); c.add_argument("--canary-secret-file", type=Path, default=None); c.add_argument("--ready-file", type=Path, default=None); c.add_argument("--linger-sec", type=float, default=0.5)


def add_worker_args(w: argparse.ArgumentParser) -> None:
    _add_common_daemon_args(w)
    w.add_argument("--slot-index", type=int, required=True); w.add_argument("--worker-seed-file", type=Path, required=True)
    w.add_argument("--coordinator-url", required=True); w.add_argument("--coordinator-pubkey", required=True)
    w.add_argument("--tls-ca", type=Path, default=None); w.add_argument("--pinned-cert-sha256", default=None)
    w.add_argument("--tls-client-cert", type=Path, default=None); w.add_argument("--tls-client-key", type=Path, default=None)
    w.add_argument("--poll-timeout-sec", type=float, default=None); w.add_argument("--experiment-uri", default=None); w.add_argument("--pool2-manifest-blake3", default=None)


def run_coordinator_ns(ns: argparse.Namespace) -> int:
    try:
        cfg, seed = _load_config_json(ns.config_json), _read_seed_32b_file(ns.coordinator_seed_file)
        signers_raw = loads_strict_ijson(read_file_bounded_nofollow(assert_no_symlink_components(ns.slot_signers_json.parent, ns.slot_signers_json.name), max_bytes=65_536))
        if not isinstance(signers_raw, dict): raise ValueError("slot-signers-json must be a JSON object mapping slot_index -> z32 pubkey")
        slot_signers = {int(k): str(v) for k, v in signers_raw.items()}
        kw = dict(vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ns.dataset_manifest_blake3, microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        st1, st2 = DeterministicTokenStream(ns.shard, pool_name="pool1", **kw), DeterministicTokenStream(ns.probe_shard, pool_name="pool2", **kw)
        c_secret = _read_seed_32b_file(ns.canary_secret_file) if ns.canary_secret_file is not None else None
        with CoordinatorDaemon(config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=seed, slot_signers=slot_signers, host=ns.host, port=ns.port, tls_certfile=ns.tls_cert, tls_keyfile=ns.tls_key, tls_client_cafile=ns.tls_client_ca, allow_insecure_http=True if ns.allow_insecure_http else None, control_timeout_sec=ns.control_timeout_sec, transfer_timeout_sec=ns.transfer_timeout_sec, max_transfer_timeout_sec=ns.max_transfer_timeout_sec, canary_secret=c_secret, mini_probe_cadence=ns.mini_probe_cadence, min_workers=ns.min_workers, experiment_uri=ns.experiment_uri, use_torch_backend=True if ns.use_torch else None) as coord:
            if ns.ready_file is not None: atomic_write_file_nofollow(ns.ready_file, json.dumps({"base_url": coord.base_url, "coordinator_pubkey": coord.coordinator_pubkey, "server_cert_sha256": coord.server_cert_sha256}, sort_keys=True).encode("utf-8"))
            history = coord.run_rounds(ns.rounds, timeout_sec=ns.round_timeout_sec)
            if ns.linger_sec > 0: time.sleep(ns.linger_sec)
            summary = {"role": "coordinator", "base_url": coord.base_url, "coordinator_pubkey": coord.coordinator_pubkey, "global_step": coord.global_step, "outer_round": coord.outer_round, "quarantined": coord.quarantined, "uses_torch_backend": coord.uses_torch_backend, "rounds": history}
        if ns.out_summary is not None: atomic_write_file_nofollow(ns.out_summary, json.dumps(summary, indent=2, sort_keys=True).encode("utf-8"))
        print(json.dumps(summary, sort_keys=True))
        return 0 if not summary["quarantined"] else 1
    except (ValueError, TransportError, RuntimeError) as exc:
        print(f"DILOCO COORDINATOR ERROR: {exc}", file=sys.stderr); return 2


def run_worker_ns(ns: argparse.Namespace) -> int:
    try:
        cfg, seed = _load_config_json(ns.config_json), _read_seed_32b_file(ns.worker_seed_file)
        st1 = DeterministicTokenStream(ns.shard, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ns.dataset_manifest_blake3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        worker = WorkerDaemon(slot_index=ns.slot_index, worker_seed_32b=seed, coordinator_url=ns.coordinator_url, coordinator_pubkey=ns.coordinator_pubkey, config=cfg, stream=st1, tls_cafile=ns.tls_ca, pinned_cert_sha256=ns.pinned_cert_sha256, tls_client_certfile=ns.tls_client_cert, tls_client_keyfile=ns.tls_client_key, allow_insecure_http=bool(ns.allow_insecure_http), control_timeout_sec=ns.control_timeout_sec, transfer_timeout_sec=ns.transfer_timeout_sec, max_transfer_timeout_sec=ns.max_transfer_timeout_sec, experiment_uri=ns.experiment_uri, pool2_manifest_blake3=ns.pool2_manifest_blake3, use_torch_backend=True if ns.use_torch else None)
        results = worker.run_rounds(ns.rounds, poll_timeout_sec=ns.poll_timeout_sec)
        summary = {"role": "worker", "slot_index": ns.slot_index, "worker_pubkey": worker.worker_pubkey, "uses_torch_backend": worker.uses_torch_backend, "model_fetch_count": worker.model_fetch_count, "model_cache_hit_count": worker.model_cache_hit_count, "model_bytes_downloaded": worker.model_bytes_downloaded, "rounds": results}
        if ns.out_summary is not None: atomic_write_file_nofollow(ns.out_summary, json.dumps(summary, indent=2, sort_keys=True).encode("utf-8"))
        print(json.dumps(summary, sort_keys=True))
        ok = len(results) == ns.rounds and all(not r.get("quarantined") and r.get("canary_reveal_verified") is True for r in results)
        return 0 if ok else 1
    except (ValueError, TransportError, RuntimeError) as exc:
        print(f"DILOCO WORKER ERROR: {exc}", file=sys.stderr); return 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ck_diloco.daemon", description="Standalone multi-host DiLoCo coordinator and worker daemons.")
    sub = ap.add_subparsers(dest="role", required=True)
    c = sub.add_parser("coordinator", help="Run standalone DiLoCo coordinator daemon"); add_coordinator_args(c); c.set_defaults(func=run_coordinator_ns)
    w = sub.add_parser("worker", help="Run standalone DiLoCo worker daemon"); add_worker_args(w); w.set_defaults(func=run_worker_ns)
    ns = ap.parse_args(list(argv) if argv is not None else None)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
