# SPDX-License-Identifier: Apache-2.0
"""CLI subcommand registration for ck_runtime (`ck fit`, `ck lora`, `ck merge`)."""

from __future__ import annotations

import argparse, json, shlex, sys
from pathlib import Path
from typing import Any

from ck_core.validators import ArtifactValidationError
from ck_runtime.fit import DEFAULT_MAX_GGUF_HEADER_MIB, VALID_MODES, evaluate_fit
from ck_runtime.lora import (
    LoraGateError, LoraTrainingError, export_gguf_to_safetensors, export_lora_to_gguf,
    load_boundary_checkpoint, plan_lora_training, run_lora_resume, run_lora_training,
)
from ck_runtime.merge import EnergyFloorError, MIN_ENERGY_FLOOR, MergeConfigError, merge_adapters, parse_min_energy


def _argparse_min_energy(raw: str) -> float:
    try:
        return parse_min_energy(raw)
    except MergeConfigError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _cmd_fit(a: argparse.Namespace) -> int:
    try:
        r = evaluate_fit(a.model, mode=a.mode, context_length=a.ctx, backend=a.backend, quant=a.quant, grad_ckpt=a.grad_ckpt, flash_attn=not a.no_flash_attn, lora_rank=a.lora_rank, with_lora=a.with_lora, slots=a.slots, num_gpus=a.num_gpus, optimizer=a.optimizer, vram_gib=a.vram_gib, ram_gib=a.ram_gib, ram_bytes=a.ram_bytes, free_disk_gib=a.free_disk_gib, unified_memory=a.unified_memory, calibration_path=Path(a.calibration) if a.calibration else None, allow_uncalibrated_dry_run=a.allow_uncalibrated_dry_run, uplink_mbps=a.uplink_mbps, sparse_ratio=a.sparse_ratio, max_gguf_header_mib=a.max_gguf_header_mib, allow_private_mirror=a.allow_private_mirror)
    except (ValueError, ArtifactValidationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 2
    print(json.dumps(r, indent=2, sort_keys=True)); return int(r["exit_code"])


def _cmd_lora_train(a: argparse.Namespace) -> int:
    try:
        od = Path(a.out_dir) if a.out_dir else None
        if not a.plan_only and od is None:
            raise LoraTrainingError("train-output", "--out-dir is required for training execution", exit_code=2)
        plan = plan_lora_training(engine=a.engine, base_model=a.base, n_ctx=a.ctx, n_batch=a.batch, n_ubatch=a.ubatch, rank=a.rank, alpha=a.alpha, backend=a.backend, quant=a.quant, activation_checkpointing=not a.no_activation_checkpointing, vram_gib=a.vram_gib, free_disk_gib=a.free_disk_gib, data_path=Path(a.data) if a.data else None, out_dir=od, overflow_policy=a.overflow_policy, thinking_mode=a.thinking_mode, seed=a.seed, rpc_endpoints=a.rpc, allow_loopback_rpc_tunnel=a.allow_loopback_rpc_tunnel, calibration_path=Path(a.calibration) if a.calibration else None, finetune_bin=a.finetune_bin, runner_cmd=shlex.split(a.runner_cmd) if a.runner_cmd else (), tokenizer_path=Path(a.tokenizer) if a.tokenizer else None, expected_tokenizer_sha256=a.tokenizer_sha256)
        res = plan if a.plan_only else run_lora_training(plan, out_dir=od)
    except (LoraGateError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return getattr(exc, "exit_code", 2)
    print(json.dumps(res, indent=2, sort_keys=True)); return 0


def _cmd_lora_resume(a: argparse.Namespace) -> int:
    try:
        ck, od = Path(a.checkpoint_dir), (Path(a.out_dir) if a.out_dir else None)
        if a.verify_only:
            st = load_boundary_checkpoint(ck)
            out = {"status": "VERIFIED", "checkpoint_dir": str(ck), "global_step": st["metadata"]["global_step"], "engine": st["metadata"]["engine"], "optimizer_kind": st["metadata"]["optimizer_kind"], "adapter_tensors": len(st["adapter_tensors"]), "optimizer_tensors": len(st["optimizer_tensors"])}
        else:
            if od is None:
                raise LoraTrainingError("train-output", "--out-dir is required for resume execution", exit_code=2)
            out = run_lora_resume(ck, out_dir=od, finetune_bin=a.finetune_bin, runner_cmd=shlex.split(a.runner_cmd) if a.runner_cmd else ())
    except (LoraGateError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return getattr(exc, "exit_code", 2)
    print(json.dumps(out, indent=2, sort_keys=True)); return 0


def _cmd_lora_export(a: argparse.Namespace) -> int:
    try:
        res = export_lora_to_gguf(Path(a.input_adapter), Path(a.out), base_gguf_path=Path(a.base) if a.base else None, architecture=a.arch, base_model_sha256=a.base_model_sha256) if a.to == "gguf" else export_gguf_to_safetensors(Path(a.input_adapter), Path(a.out))
    except (LoraGateError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return getattr(exc, "exit_code", 2)
    print(json.dumps(res, indent=2, sort_keys=True)); return 0


def _cmd_merge(a: argparse.Namespace) -> int:
    try:
        adapters = [Path(p.strip()) for p in a.adapters.split(",") if p.strip()]
        weights = [float(x) for x in a.weights.split(",") if x.strip()] if a.weights else None
        r = merge_adapters(adapters, Path(a.out), weights=weights, method=a.method, out_rank=a.out_rank, density=a.density, drop_rate=a.drop_rate, merge_lambda=a.merge_lambda, merge_seed_hex=a.seed_hex, min_energy=a.min_energy, svd_mode=a.svd_mode, output_kind=a.output_kind, base_gguf_path=Path(a.base_gguf) if a.base_gguf else None, base_safetensors_path=Path(a.base_safetensors) if a.base_safetensors else None, allow_dequant_merge=a.allow_dequant_merge)
    except (EnergyFloorError, MergeConfigError, LoraGateError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return getattr(exc, "exit_code", 2)
    print(json.dumps(r, indent=2, sort_keys=True)); return 0


def _add_args(p: argparse.ArgumentParser, specs: tuple[tuple[Any, ...], ...]) -> None:
    for flags, kw in specs:
        p.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **kw)


def register_subparsers(sub: Any) -> None:
    fp = sub.add_parser("fit", help="Fail-closed measured hardware VRAM/RAM/disk preflight calculator")
    _add_args(fp, (("model", {"nargs": "?", "default": "qwen3-4b-q4_0"}), ("--mode", {"choices": VALID_MODES, "default": "infer-gguf"}), ("--ctx", {"type": int, "default": 4096}), ("--backend", {"default": None}), ("--quant", {"default": None}), ("--grad-ckpt", {"action": argparse.BooleanOptionalAction, "default": None}), ("--no-flash-attn", {"action": "store_true"}), ("--lora-rank", {"type": int, "default": 16}), ("--with-lora", {"action": "store_true"}), ("--slots", {"type": int, "default": 1}), ("--num-gpus", {"type": int, "default": 1}), ("--optimizer", {"choices": ("paged_adamw_8bit", "adamw_fp32"), "default": "paged_adamw_8bit"}), ("--vram-gib", {"type": float, "default": None}), ("--ram-gib", {"type": float, "default": None}), ("--ram-bytes", {"type": int, "default": None}), ("--free-disk-gib", {"type": float, "default": None}), ("--unified-memory", {"action": argparse.BooleanOptionalAction, "default": None}), ("--calibration", {"default": None}), ("--allow-uncalibrated-dry-run", {"action": "store_true"}), ("--uplink-mbps", {"type": float, "default": None}), ("--sparse-ratio", {"type": float, "default": 1.0}), ("--max-gguf-header-mib", {"type": int, "default": DEFAULT_MAX_GGUF_HEADER_MIB}), ("--allow-private-mirror", {"action": "store_true"})))
    fp.set_defaults(func=_cmd_fit)
    lsub = sub.add_parser("lora", help="Dual-engine Qwen3 4B LoRA trainer, validator, and GGUF exporter").add_subparsers(dest="lora_command", required=True)
    lt = lsub.add_parser("train", help="Validate 7 runtime gates and execute (or --plan-only) LoRA training")
    _add_args(lt, (("--engine", {"choices": ("gguf-native", "torch-qlora"), "required": True}), ("--base", {"required": True}), ("--data", {"default": None}), ("--out-dir", {"default": None}), ("--ctx", {"type": int, "default": 4096}), ("--batch", {"type": int, "default": None}), ("--ubatch", {"type": int, "default": None}), ("--rank", {"type": int, "default": 16}), ("--alpha", {"type": float, "default": 32.0}), ("--backend", {"default": "cpu"}), ("--quant", {"default": None}), ("--no-activation-checkpointing", {"action": "store_true"}), ("--vram-gib", {"type": float, "default": None}), ("--free-disk-gib", {"type": float, "default": None}), ("--overflow-policy", {"choices": ("fail", "pack"), "default": "fail"}), ("--thinking-mode", {"choices": ("preserve", "strip", "require"), "default": "preserve"}), ("--seed", {"type": int, "default": 202601}), ("--rpc", {"action": "append", "default": []}), ("--allow-loopback-rpc-tunnel", {"action": "store_true"}), ("--calibration", {"default": None}), ("--finetune-bin", {"default": "llama-finetune-lora"}), ("--runner-cmd", {"default": None}), ("--tokenizer", {"default": None}), ("--tokenizer-sha256", {"default": None}), ("--plan-only", {"action": "store_true"})))
    lt.set_defaults(func=_cmd_lora_train)
    lr = lsub.add_parser("resume", help="Verify and resume a zero-pickle boundary checkpoint")
    _add_args(lr, (("checkpoint_dir", {}), ("--out-dir", {"default": None}), ("--finetune-bin", {"default": "llama-finetune-lora"}), ("--runner-cmd", {"default": None}), ("--verify-only", {"action": "store_true"})))
    lr.set_defaults(func=_cmd_lora_resume)
    le = lsub.add_parser("export-gguf", help="Clean-room safetensors <-> GGUF v3 LoRA converter")
    _add_args(le, (("input_adapter", {}), ("--out", {"required": True}), ("--to", {"choices": ("gguf", "safetensors"), "default": "gguf"}), ("--base", {"default": None}), ("--arch", {"default": "qwen3"}), ("--base-model-sha256", {"default": None})))
    le.set_defaults(func=_cmd_lora_export)
    mp = sub.add_parser("merge", help="Streaming single-threaded CPU f64 full-delta B@A TIES-DARE + SVD merger")
    _add_args(mp, (("--adapters", {"required": True}), ("--out", {"required": True}), ("--weights", {"default": None}), ("--method", {"choices": ("linear", "ties", "dare_ties"), "default": "dare_ties"}), ("--out-rank", {"type": int, "default": None}), ("--density", {"type": float, "default": 0.5}), ("--drop-rate", {"type": float, "default": 0.1}), ("--lambda", {"dest": "merge_lambda", "type": float, "default": 1.0}), ("--seed-hex", {"default": "0" * 64}), ("--min-energy", {"type": _argparse_min_energy, "default": MIN_ENERGY_FLOOR}), ("--svd-mode", {"choices": ("auto", "exact", "lapack", "hmt"), "default": "auto"}), ("--output-kind", {"choices": ("adapter", "merged-model"), "default": "adapter"}), ("--base-gguf", {"default": None}), ("--base-safetensors", {"default": None}), ("--allow-dequant-merge", {"action": "store_true"})))
    mp.set_defaults(func=_cmd_merge)
