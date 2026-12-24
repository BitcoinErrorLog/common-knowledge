# SPDX-License-Identifier: Apache-2.0
"""Standalone multi-host authenticated CoordinatorDaemon and WorkerDaemon over TLS/mTLS SafetensorsHTTPTransport."""

from __future__ import annotations

import argparse, copy, hashlib, json, os, secrets, sys, threading, time
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.crypto import b64url_encode_nopad, ed25519_pubkey_from_seed, ed25519_sign, z32_encode
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_diloco.codec import ModelArchSpec, SparseLoCoCodec, decode_safetensors_dict, encode_safetensors_dict, pack_f32_bytes, unpack_f32_bytes
from ck_diloco.records import assert_no_symlink_components, read_file_bounded_nofollow
from ck_diloco.runner import (
    CanaryCommitReveal, ChurnSchedule, DeterministicTokenStream, DiLoCoConfig,
    HygieneRoundResult, NumericalFaultHygieneGate, adamw_step_slot,
    arch_forward_and_grad, compute_inner_lr, init_arch_weights,
    init_micro_model_weights, is_sparseloco_active, micro_forward_and_grad,
)
from ck_diloco.transport import (
    SafetensorsHTTPClient, SafetensorsHTTPTransport, TransportError,
    _status_resp_preimage,
)


def _codec_for_config(cfg: DiLoCoConfig) -> SparseLoCoCodec:
    if cfg.arch_spec is not None:
        return SparseLoCoCodec(cfg.arch_spec)
    micro_arch = ModelArchSpec(
        name=f"micro-v{cfg.vocab_size}-d{cfg.d_model}",
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_layers=1,
        n_q_heads=1,
        n_kv_heads=1,
        head_dim=cfg.d_model,
        ffn_dim=cfg.d_model,
        seq_len=cfg.seq_len,
    )
    # Build a codec matching the exact 3 micro-model tensors when arch_spec is None.
    codec = object.__new__(SparseLoCoCodec)
    from ck_diloco.codec import TensorSpec
    specs = (
        TensorSpec("model.embed_tokens.weight", (cfg.vocab_size, cfg.d_model)),
        TensorSpec("model.layers.0.mlp.proj.weight", (cfg.d_model, cfg.d_model)),
        TensorSpec("model.norm.weight", (cfg.d_model,)),
    )
    codec.arch = micro_arch
    codec.specs = specs
    codec.spec_by_name = {s.name: s for s in specs}
    hdr_entries: dict[str, Any] = {"__metadata__": {"_pad": "", "block_size": "256", "codec": "ck-sparseloco-v1", "index_dtype": "U16_LE", "k": "128", "lut_dtype": "F16"}}
    for sp in specs:
        key = f"{sp.name}.sparseloco_blob" if sp.ndim == 2 else sp.name
        hdr_entries[key] = {"dtype": "U8" if sp.ndim == 2 else "BF16", "shape": [sp.numel * 4] if sp.ndim == 2 else list(sp.shape), "data_offsets": [10**11, 10**11]}
    raw_len = len(json.dumps(hdr_entries, separators=(",", ":"), ensure_ascii=True).encode("ascii")) + 256
    codec.fixed_header_json_bytes = ((raw_len + 63) // 64) * 64
    return codec


def _encode_model_weights(weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], *, round_idx: int, step: int) -> bytes:
    return encode_safetensors_dict(
        {k: ("F32", [int(d) for d in sh], pack_f32_bytes(vals)) for k, (sh, vals) in weights.items()},
        metadata={"round": str(round_idx), "step": str(step)},
    )


def _decode_model_weights(raw: bytes) -> dict[str, tuple[list[int], list[float]]]:
    _, tensors, _ = decode_safetensors_dict(raw)
    return {k: ([int(d) for d in sh], unpack_f32_bytes(buf)) for k, (_, sh, buf) in tensors.items()}


def _forward_and_grad_for_config(cfg: DiLoCoConfig, weights: Mapping[str, tuple[Sequence[int], Sequence[float]]], sequences: Sequence[Sequence[int]], *, compute_grads: bool) -> tuple[float, dict[str, list[float]]]:
    if cfg.arch_spec is not None:
        return arch_forward_and_grad(cfg.arch_spec, weights, sequences, compute_grads=compute_grads)
    return micro_forward_and_grad(weights, sequences, compute_grads=compute_grads)


def _read_seed_32b_file(path: Path) -> bytes:
    safe = assert_no_symlink_components(path.parent, path.name)
    raw = read_file_bounded_nofollow(safe, max_bytes=256)
    if len(raw) == 32:
        return raw
    txt = raw.decode("ascii").strip()
    if len(txt) == 64:
        return bytes.fromhex(txt)
    raise ValueError(f"seed file {path} must contain 32 raw bytes or 64 hex chars")


class CoordinatorDaemon:
    """Standalone multi-host DiLoCo coordinator holding only its own Ed25519 seed and worker public keys."""

    def __init__(
        self,
        *,
        config: DiLoCoConfig,
        stream: DeterministicTokenStream,
        probe_stream: DeterministicTokenStream,
        coordinator_seed_32b: bytes,
        slot_signers: Mapping[int, str],
        wire_codec: SparseLoCoCodec | None = None,
        churn_schedule: ChurnSchedule | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        tls_certfile: Path | str | None = None,
        tls_keyfile: Path | str | None = None,
        tls_client_cafile: Path | str | None = None,
        allow_insecure_http: bool | None = None,
        shared_secret: bytes | None = None,
        socket_timeout_sec: float = 10.0,
        max_buffered_rounds: int = 4,
        canary_secret: bytes | None = None,
        mini_probe_cadence: int = 4,
        min_workers: int | None = None,
    ) -> None:
        if not isinstance(coordinator_seed_32b, (bytes, bytearray)) or len(coordinator_seed_32b) != 32:
            raise ValueError("coordinator_seed_32b must be exactly 32 bytes")
        if probe_stream is stream or probe_stream.pool_name != "pool2" or set(probe_stream.shard_paths) & set(stream.shard_paths):
            raise ValueError("distinct Pool-2 probe_stream required on CoordinatorDaemon")
        self.config = config
        self.stream = stream
        self.probe_stream = probe_stream
        self.churn_schedule = churn_schedule
        self._coordinator_seed = bytes(coordinator_seed_32b)
        self.coordinator_pubkey = z32_encode(ed25519_pubkey_from_seed(self._coordinator_seed))
        self.wire_codec = wire_codec if wire_codec is not None else _codec_for_config(config)
        self.min_workers = int(min_workers) if min_workers is not None else min(3, max(1, len(slot_signers)))
        self.mini_probe_cadence = max(1, int(mini_probe_cadence))
        self.canary = CanaryCommitReveal(canary_secret)
        self.hygiene = NumericalFaultHygieneGate()
        self.model_weights: dict[str, tuple[list[int], list[float]]] = (
            init_arch_weights(config.arch_spec, init_seed=config.init_seed)
            if config.arch_spec is not None
            else init_micro_model_weights(config.vocab_size, config.d_model, init_seed=config.init_seed)
        )
        self.outer_opt_state: dict[str, tuple[list[int], list[float]]] = {
            k: (list(sh), [0.0] * len(v)) for k, (sh, v) in self.model_weights.items()
        }
        self.global_step: int = 0
        self.outer_round: int = 0
        self.done: bool = False
        self.quarantined: bool = False
        self.quarantine_reason: str | None = None
        self.last_hygiene_result: HygieneRoundResult | None = None
        self.canary_commitments: dict[int, dict[str, Any]] = {}
        self.canary_reveals: dict[int, dict[str, Any]] = {}
        self.wot_flag_history: dict[int, tuple[int, ...]] = {}
        self.round_history: list[dict[str, Any]] = []
        self._state_lock = threading.Lock()
        self._prepare_round_commitment(1)
        self.transport = SafetensorsHTTPTransport(
            codec=self.wire_codec,
            slot_signers=slot_signers,
            coordinator_pubkey=self.coordinator_pubkey,
            host=host,
            port=port,
            expected_k=config.sparseloco_k if config.use_sparseloco else None,
            shared_secret=shared_secret,
            socket_timeout_sec=socket_timeout_sec,
            max_buffered_rounds=max_buffered_rounds,
            max_slots_per_round=max(config.logical_worker_slots, len(slot_signers)),
            tls_certfile=tls_certfile,
            tls_keyfile=tls_keyfile,
            tls_client_cafile=tls_client_cafile,
            allow_insecure_http=allow_insecure_http,
            require_put_nonces=True,
            status_provider=self._signed_status_payload,
        )

    def _n_probe(self) -> int:
        return min(16, self.probe_stream.num_windows) if (self.config.arch_spec is not None and self.config.seq_len >= 256) else min(2, self.probe_stream.num_windows)

    def _prepare_round_commitment(self, round_idx: int) -> dict[str, Any]:
        commit_doc = self.canary.commit(round_idx, self.probe_stream.num_windows, self._n_probe())
        self.canary_commitments[round_idx] = commit_doc
        return commit_doc

    def _step_allocation(self, step: int) -> dict[int, int]:
        if self.churn_schedule is None:
            n = self.config.logical_worker_slots
            base, rem = divmod(self.config.microbatches_per_step, n)
            return {s: base + (1 if s < rem else 0) for s in range(n)}
        return self.churn_schedule.allocate_microbatches(step, self.config.logical_worker_slots, self.config.microbatches_per_step)

    def _signed_status_payload(self) -> tuple[bytes, str, str, str]:
        with self._state_lock:
            active_r = self.outer_round + 1
            next_step = self.global_step + 1
            alloc = self._step_allocation(next_step)
            doc: dict[str, Any] = {
                "active_round": active_r,
                "committed_round": self.outer_round,
                "global_step": self.global_step,
                "inner_steps_h": self.config.inner_steps_h,
                "ef_warmup_steps": self.config.ef_warmup_steps,
                "use_sparseloco": self.config.use_sparseloco,
                "logical_worker_slots": self.config.logical_worker_slots,
                "active_slots": sorted(alloc.keys()),
                "canary_commitment": self.canary_commitments.get(active_r),
                "last_canary_reveal": self.canary_reveals.get(self.outer_round),
                "last_wot_flags": list(self.wot_flag_history.get(self.outer_round, ())),
                "done": self.done,
                "quarantined": self.quarantined,
            }
        raw = canonicalize_jcs(doc)
        sha_h = hashlib.sha256(raw).hexdigest()
        b3_h = blake3.blake3(raw).hexdigest()
        sig = b64url_encode_nopad(ed25519_sign(self._coordinator_seed, _status_resp_preimage(sha_h, b3_h)))
        return raw, sha_h, b3_h, sig

    @property
    def base_url(self) -> str:
        return self.transport.base_url

    @property
    def server_cert_sha256(self) -> str | None:
        return self.transport.server_cert_sha256

    def start(self) -> str:
        url = self.transport.start()
        genesis_bytes = _encode_model_weights(self.model_weights, round_idx=0, step=0)
        self.transport.publish_local_model(0, genesis_bytes, coordinator_seed_32b=self._coordinator_seed)
        return url

    def stop(self) -> None:
        self.transport.stop()

    def __enter__(self) -> CoordinatorDaemon:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    def _round_slot_plan(self, start_step: int, end_step: int) -> tuple[dict[int, int], dict[int, list[list[int]]]]:
        expected_tokens: dict[int, int] = {}
        assigned_mini_probes: dict[int, list[list[int]]] = {}
        for st in range(start_step, end_step + 1):
            alloc = self._step_allocation(st)
            batches = self.stream.step_slot_batches(st, alloc)
            for slot, mbs in alloc.items():
                expected_tokens[slot] = expected_tokens.get(slot, 0) + mbs * self.stream.tokens_per_microbatch
                if slot not in assigned_mini_probes and batches.get(slot):
                    assigned_mini_probes[slot] = list(batches[slot][:2])
        return expected_tokens, assigned_mini_probes

    def run_round(self, *, timeout_sec: float = 30.0) -> dict[str, Any]:
        if self.quarantined:
            raise RuntimeError(f"coordinator is quarantined: {self.quarantine_reason}")
        target_round = self.outer_round + 1
        start_step = self.global_step + 1
        target_step = self.global_step + self.config.inner_steps_h
        use_sl = self.config.use_sparseloco and is_sparseloco_active(target_step, self.config.ef_warmup_steps)
        expected_mode = "sparse" if use_sl else "dense"
        if target_round not in self.canary_commitments:
            self._prepare_round_commitment(target_round)
        expected_tokens, assigned_mini_probes = self._round_slot_plan(start_step, target_step)
        expected_slots = sorted(s for s in expected_tokens if s in self.transport.slot_signers)
        envelopes = self.transport.collect_round_deltas(
            target_round,
            expected_slots,
            min_workers=min(self.min_workers, len(expected_slots)),
            timeout_sec=timeout_sec,
            finalize=False,
        )
        peer_wire: dict[int, bytes] = {}
        peer_tokens: dict[int, int] = {}
        meta_rejected: dict[int, str] = {}
        for slot, env in envelopes.items():
            if env.round_idx != target_round or env.step != target_step or env.tokens_processed != expected_tokens.get(slot) or env.wire_mode != expected_mode:
                meta_rejected[slot] = "metadata_mismatch"
                continue
            peer_wire[slot] = env.payload
            peer_tokens[slot] = env.tokens_processed
        if not peer_wire:
            self.transport.abort_round(target_round)
            raise TransportError(f"no valid worker deltas after metadata filtering for round {target_round}: {meta_rejected}")

        reveal_doc = self.canary.reveal(target_round, self.probe_stream.num_windows, self._n_probe())
        probe_batch = self.probe_stream.probe_batch_from_indices(reveal_doc["indices"])
        eval_fn = lambda th, b: _forward_and_grad_for_config(self.config, th, b, compute_grads=False)[0]
        hres = self.hygiene.screen_round(
            round_idx=target_round,
            theta_prev=self.model_weights,
            peer_deltas=None,
            peer_tokens=peer_tokens,
            eval_loss_fn=eval_fn,
            probe_batch=probe_batch,
            probe_pool="pool2",
            outer_lr=self.config.outer_lr,
            peer_wire_bytes=peer_wire,
            wire_codec=self.wire_codec,
            wire_mode=expected_mode,
            expected_k=self.config.sparseloco_k if use_sl else None,
            assigned_mini_probes=assigned_mini_probes,
            mini_probe_cadence=self.mini_probe_cadence,
        )
        with self._state_lock:
            self.canary_reveals[target_round] = reveal_doc
            self.last_hygiene_result = hres
        if hres.rolled_back or hres.aggregated_delta is None:
            self.transport.abort_round(target_round)
            with self._state_lock:
                self.quarantined = True
                self.quarantine_reason = f"round_{target_round}_hygiene_rollback"
            rec = {"round_idx": target_round, "global_step": self.global_step, "rolled_back": True, "accepted_slots": list(hres.accepted_slots), "rejected_slots": {**meta_rejected, **hres.rejected_slots}, "wot_flags": list(hres.wot_flags), "canary_reveal": reveal_doc}
            self.round_history.append(rec)
            return rec

        agg = hres.aggregated_delta
        mu = self.config.outer_momentum
        updated_g: dict[str, tuple[list[int], list[float]]] = {}
        updated_ov: dict[str, tuple[list[int], list[float]]] = copy.deepcopy(self.outer_opt_state)
        for n, (sh, vals) in self.model_weights.items():
            if use_sl:
                updated_g[n] = (list(sh), [w - self.config.outer_lr * d for w, d in zip(vals, agg[n])])
            else:
                v_new = [mu * vp + d for vp, d in zip(updated_ov[n][1], agg[n])]
                updated_ov[n] = (list(sh), v_new)
                updated_g[n] = (list(sh), [w - self.config.outer_lr * (d + mu * vn) for w, d, vn in zip(vals, agg[n], v_new)])

        model_bytes = _encode_model_weights(updated_g, round_idx=target_round, step=target_step)
        model_b3 = self.transport.publish_local_model(target_round, model_bytes, coordinator_seed_32b=self._coordinator_seed)
        self.transport.commit_round(target_round)
        with self._state_lock:
            self.model_weights = updated_g
            self.outer_opt_state = updated_ov
            self.global_step = target_step
            self.outer_round = target_round
            self.wot_flag_history[target_round] = hres.wot_flags
            self._prepare_round_commitment(target_round + 1)
        rec = {
            "round_idx": target_round,
            "global_step": target_step,
            "use_sparseloco": use_sl,
            "rolled_back": False,
            "accepted_slots": list(hres.accepted_slots),
            "rejected_slots": {**meta_rejected, **hres.rejected_slots},
            "wot_flags": list(hres.wot_flags),
            "base_probe_loss": hres.base_probe_loss,
            "combined_probe_loss": hres.combined_probe_loss,
            "model_blake3": model_b3,
            "canary_commitment": self.canary_commitments[target_round],
            "canary_reveal": reveal_doc,
        }
        self.round_history.append(rec)
        return rec

    def run_rounds(self, num_rounds: int, *, timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _ in range(num_rounds):
            res = self.run_round(timeout_sec=timeout_sec)
            out.append(res)
            if res["rolled_back"]:
                break
        with self._state_lock:
            self.done = True
        return out


class WorkerDaemon:
    """Standalone remote DiLoCo worker holding ONLY its own Ed25519 signing seed and coordinator public key."""

    def __init__(
        self,
        *,
        slot_index: int,
        worker_seed_32b: bytes,
        coordinator_url: str,
        coordinator_pubkey: str,
        config: DiLoCoConfig,
        stream: DeterministicTokenStream,
        wire_codec: SparseLoCoCodec | None = None,
        churn_schedule: ChurnSchedule | None = None,
        tls_cafile: Path | str | None = None,
        pinned_cert_sha256: str | None = None,
        tls_client_certfile: Path | str | None = None,
        tls_client_keyfile: Path | str | None = None,
        allow_insecure_http: bool = False,
        shared_secret: bytes | None = None,
        socket_timeout_sec: float = 10.0,
    ) -> None:
        if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not (0 <= slot_index < config.logical_worker_slots):
            raise ValueError(f"invalid worker slot_index: {slot_index!r}")
        if not isinstance(worker_seed_32b, (bytes, bytearray)) or len(worker_seed_32b) != 32:
            raise ValueError("worker_seed_32b must be exactly 32 bytes")
        self.slot_index = slot_index
        self.config = config
        self.stream = stream
        self.churn_schedule = churn_schedule
        self.wire_codec = wire_codec if wire_codec is not None else _codec_for_config(config)
        self.client = SafetensorsHTTPClient(
            base_url=coordinator_url,
            codec=self.wire_codec,
            coordinator_pubkey=coordinator_pubkey,
            signer_seed_32b=bytes(worker_seed_32b),
            slot_index=slot_index,
            tls_cafile=tls_cafile,
            pinned_cert_sha256=pinned_cert_sha256,
            tls_client_certfile=tls_client_certfile,
            tls_client_keyfile=tls_client_keyfile,
            allow_insecure_http=allow_insecure_http,
            shared_secret=shared_secret,
            socket_timeout_sec=socket_timeout_sec,
            expected_k=config.sparseloco_k if config.use_sparseloco else None,
        )
        self.inner_optim: dict[str, tuple[list[int], list[float]]] = {"adamw.step": ([1], [0.0])}
        self.ef_residuals: dict[str, tuple[list[int], list[float]]] = {}
        self.verified_canary_reveals: dict[int, bool] = {}

    @property
    def worker_pubkey(self) -> str:
        return self.client.signer_pubkey

    def _step_allocation(self, step: int) -> dict[int, int]:
        if self.churn_schedule is None:
            n = self.config.logical_worker_slots
            base, rem = divmod(self.config.microbatches_per_step, n)
            return {s: base + (1 if s < rem else 0) for s in range(n)}
        return self.churn_schedule.allocate_microbatches(step, self.config.logical_worker_slots, self.config.microbatches_per_step)

    def _wait_for_committed_round(self, target_committed_round: int, *, poll_timeout_sec: float) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.2, poll_timeout_sec)
        last_err: Exception | None = None
        while time.monotonic() < deadline:
            try:
                st = self.client.fetch_status()
                if st.get("quarantined"):
                    return st
                if int(st.get("committed_round", -1)) >= target_committed_round:
                    return st
            except TransportError as exc:
                last_err = exc
            time.sleep(0.03)
        raise TransportError(f"timed out waiting for coordinator committed_round >= {target_committed_round} (last_err={last_err})")

    def run_round(self, round_idx: int, *, poll_timeout_sec: float = 30.0) -> dict[str, Any]:
        if round_idx < 1:
            raise ValueError("round_idx must be >= 1")
        pre_status = self._wait_for_committed_round(round_idx - 1, poll_timeout_sec=poll_timeout_sec)
        if pre_status.get("quarantined"):
            return {"round_idx": round_idx, "slot_index": self.slot_index, "status": "coordinator_quarantined"}
        pre_commit = pre_status.get("canary_commitment")
        raw_model = self.client.fetch_global_model(round_idx - 1)
        global_weights = _decode_model_weights(raw_model)
        local_weights = copy.deepcopy(global_weights)
        if not self.ef_residuals:
            self.ef_residuals = {k: (list(sh), [0.0] * len(v)) for k, (sh, v) in global_weights.items() if len(sh) == 2}

        start_step = (round_idx - 1) * self.config.inner_steps_h + 1
        end_step = round_idx * self.config.inner_steps_h
        toks_round = 0
        last_loss = 0.0
        for step in range(start_step, end_step + 1):
            alloc = self._step_allocation(step)
            if self.slot_index not in alloc:
                continue
            lr = compute_inner_lr(step, warmup_steps=self.config.lr_warmup_steps, total_steps=self.config.total_steps, peak_lr=self.config.peak_lr, min_lr=self.config.min_lr)
            batches = self.stream.step_slot_batches(step, alloc)
            last_loss, grads = _forward_and_grad_for_config(self.config, local_weights, batches[self.slot_index], compute_grads=True)
            adamw_step_slot(local_weights, grads, self.inner_optim, lr=lr)
            toks_round += alloc[self.slot_index] * self.stream.tokens_per_microbatch

        use_sl = self.config.use_sparseloco and is_sparseloco_active(end_step, self.config.ef_warmup_steps)
        beta_ef = self.config.beta_ef if use_sl else 0.0
        acc_map: dict[str, list[float]] = {}
        for n, (sh, g_v) in global_weights.items():
            l_v = local_weights[n][1]
            if len(sh) == 2 and use_sl:
                e_v = self.ef_residuals[n][1]
                acc_map[n] = [beta_ef * e + (g - l) for e, g, l in zip(e_v, g_v, l_v)]
            else:
                acc_map[n] = [g - l for g, l in zip(g_v, l_v)]

        wire_mode = "sparse" if use_sl else "dense"
        if use_sl:
            wb = self.wire_codec.encode_wire(acc_map, k=self.config.sparseloco_k)
            hat_map = self.wire_codec.decode_wire_dense(wb, expected_k=self.config.sparseloco_k)
        else:
            wb = self.wire_codec.encode_dense_bf16_wire(acc_map)
            hat_map = self.wire_codec.decode_dense_bf16_wire(wb)
        for n, (sh, _) in global_weights.items():
            if len(sh) == 2:
                self.ef_residuals[n] = (list(sh), [a - h for a, h in zip(acc_map[n], hat_map[n])] if use_sl else [0.0] * len(acc_map[n]))

        receipt = self.client.send_delta(
            round_idx,
            self.slot_index,
            wb,
            step=end_step,
            tokens_processed=max(1, toks_round),
            wire_mode=wire_mode,
            expected_k=self.config.sparseloco_k if use_sl else None,
        )
        post_status = self._wait_for_committed_round(round_idx, poll_timeout_sec=poll_timeout_sec)
        reveal_verified = False
        post_reveal = post_status.get("last_canary_reveal")
        if isinstance(pre_commit, Mapping) and isinstance(post_reveal, Mapping) and int(post_reveal.get("round_idx", -1)) == round_idx:
            reveal_verified = CanaryCommitReveal.verify_reveal(pre_commit, post_reveal)
            self.verified_canary_reveals[round_idx] = reveal_verified
        model_b3: str | None = None
        if not post_status.get("quarantined"):
            next_raw = self.client.fetch_global_model(round_idx)
            model_b3 = blake3.blake3(next_raw).hexdigest()
        return {
            "round_idx": round_idx,
            "slot_index": self.slot_index,
            "step": end_step,
            "tokens_processed": toks_round,
            "last_local_loss": last_loss,
            "wire_mode": wire_mode,
            "delta_blake3": receipt.blake3,
            "model_blake3": model_b3,
            "canary_reveal_verified": reveal_verified,
            "quarantined": bool(post_status.get("quarantined")),
        }

    def run_rounds(self, num_rounds: int, *, poll_timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for r in range(1, num_rounds + 1):
            res = self.run_round(r, poll_timeout_sec=poll_timeout_sec)
            results.append(res)
            if res.get("quarantined") or res.get("status") == "coordinator_quarantined":
                break
        return results


def _load_config_json(path: Path | None) -> DiLoCoConfig:
    if path is None:
        return DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    safe = assert_no_symlink_components(path.parent, path.name)
    doc = loads_strict_ijson(read_file_bounded_nofollow(safe, max_bytes=262_144))
    if not isinstance(doc, dict):
        raise ValueError("config JSON must be an object")
    return DiLoCoConfig.from_dict(doc)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ck_diloco.daemon", description="Standalone multi-host DiLoCo coordinator and worker daemons.")
    sub = ap.add_subparsers(dest="role", required=True)

    c = sub.add_parser("coordinator", help="Run standalone DiLoCo coordinator daemon")
    c.add_argument("--config-json", type=Path, default=None)
    c.add_argument("--shard", type=Path, action="append", required=True)
    c.add_argument("--probe-shard", type=Path, action="append", required=True)
    c.add_argument("--coordinator-seed-file", type=Path, required=True)
    c.add_argument("--slot-signers-json", type=Path, required=True)
    c.add_argument("--host", default="127.0.0.1")
    c.add_argument("--port", type=int, default=0)
    c.add_argument("--tls-cert", type=Path, default=None)
    c.add_argument("--tls-key", type=Path, default=None)
    c.add_argument("--tls-client-ca", type=Path, default=None)
    c.add_argument("--allow-insecure-http", action="store_true")
    c.add_argument("--rounds", type=int, default=2)
    c.add_argument("--min-workers", type=int, default=None)
    c.add_argument("--mini-probe-cadence", type=int, default=4)
    c.add_argument("--round-timeout-sec", type=float, default=30.0)
    c.add_argument("--dataset-manifest-blake3", default="d" * 64)
    c.add_argument("--canary-secret-hex", default=None)
    c.add_argument("--ready-file", type=Path, default=None)
    c.add_argument("--out-summary", type=Path, default=None)
    c.add_argument("--linger-sec", type=float, default=0.5)

    w = sub.add_parser("worker", help="Run standalone DiLoCo worker daemon")
    w.add_argument("--config-json", type=Path, default=None)
    w.add_argument("--shard", type=Path, action="append", required=True)
    w.add_argument("--slot-index", type=int, required=True)
    w.add_argument("--worker-seed-file", type=Path, required=True)
    w.add_argument("--coordinator-url", required=True)
    w.add_argument("--coordinator-pubkey", required=True)
    w.add_argument("--tls-ca", type=Path, default=None)
    w.add_argument("--pinned-cert-sha256", default=None)
    w.add_argument("--tls-client-cert", type=Path, default=None)
    w.add_argument("--tls-client-key", type=Path, default=None)
    w.add_argument("--allow-insecure-http", action="store_true")
    w.add_argument("--rounds", type=int, default=2)
    w.add_argument("--poll-timeout-sec", type=float, default=30.0)
    w.add_argument("--dataset-manifest-blake3", default="d" * 64)
    w.add_argument("--out-summary", type=Path, default=None)

    ns = ap.parse_args(list(argv) if argv is not None else None)
    cfg = _load_config_json(ns.config_json)

    if ns.role == "coordinator":
        seed = _read_seed_32b_file(ns.coordinator_seed_file)
        signers_raw = loads_strict_ijson(read_file_bounded_nofollow(assert_no_symlink_components(ns.slot_signers_json.parent, ns.slot_signers_json.name), max_bytes=65_536))
        if not isinstance(signers_raw, dict):
            raise ValueError("slot-signers-json must be a JSON object mapping slot_index -> z32 pubkey")
        slot_signers = {int(k): str(v) for k, v in signers_raw.items()}
        st1 = DeterministicTokenStream(ns.shard, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ns.dataset_manifest_blake3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        st2 = DeterministicTokenStream(ns.probe_shard, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ns.dataset_manifest_blake3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        c_secret = bytes.fromhex(ns.canary_secret_hex) if ns.canary_secret_hex else None
        with CoordinatorDaemon(
            config=cfg, stream=st1, probe_stream=st2, coordinator_seed_32b=seed, slot_signers=slot_signers,
            host=ns.host, port=ns.port, tls_certfile=ns.tls_cert, tls_keyfile=ns.tls_key, tls_client_cafile=ns.tls_client_ca,
            allow_insecure_http=True if ns.allow_insecure_http else None,
            canary_secret=c_secret, mini_probe_cadence=ns.mini_probe_cadence, min_workers=ns.min_workers,
        ) as coord:
            if ns.ready_file is not None:
                ready_doc = {"base_url": coord.base_url, "coordinator_pubkey": coord.coordinator_pubkey, "server_cert_sha256": coord.server_cert_sha256}
                tmp_r = ns.ready_file.with_suffix(".tmp")
                tmp_r.write_text(json.dumps(ready_doc, sort_keys=True), encoding="utf-8")
                os.replace(tmp_r, ns.ready_file)
            history = coord.run_rounds(ns.rounds, timeout_sec=ns.round_timeout_sec)
            if ns.linger_sec > 0:
                time.sleep(ns.linger_sec)
            summary = {"role": "coordinator", "base_url": coord.base_url, "coordinator_pubkey": coord.coordinator_pubkey, "global_step": coord.global_step, "outer_round": coord.outer_round, "quarantined": coord.quarantined, "rounds": history}
        if ns.out_summary is not None:
            ns.out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(summary, sort_keys=True))
        return 0 if not summary["quarantined"] else 1

    seed = _read_seed_32b_file(ns.worker_seed_file)
    st1 = DeterministicTokenStream(ns.shard, vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=ns.dataset_manifest_blake3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    worker = WorkerDaemon(
        slot_index=ns.slot_index, worker_seed_32b=seed, coordinator_url=ns.coordinator_url, coordinator_pubkey=ns.coordinator_pubkey,
        config=cfg, stream=st1, tls_cafile=ns.tls_ca, pinned_cert_sha256=ns.pinned_cert_sha256,
        tls_client_certfile=ns.tls_client_cert, tls_client_keyfile=ns.tls_client_key,
        allow_insecure_http=bool(ns.allow_insecure_http),
    )
    results = worker.run_rounds(ns.rounds, poll_timeout_sec=ns.poll_timeout_sec)
    summary = {"role": "worker", "slot_index": ns.slot_index, "worker_pubkey": worker.worker_pubkey, "rounds": results}
    if ns.out_summary is not None:
        ns.out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if all(not r.get("quarantined") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
