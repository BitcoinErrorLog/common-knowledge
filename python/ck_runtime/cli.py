# SPDX-License-Identifier: Apache-2.0
"""CLI subcommand registration for ck_runtime (`fit`, `lora`, `merge`, `scrub`, `serve`, `bm25`)."""

from __future__ import annotations

import argparse, json, shlex, sys
from pathlib import Path
from typing import Any

from ck_core.jcs import loads_strict_ijson
from ck_core.validators import ArtifactValidationError
from ck_runtime.bm25 import DEFAULT_B, DEFAULT_K1, DEFAULT_TOP_K, build_bm25_index_from_jsonl, load_bm25_index, query_bm25_index
from ck_runtime.fit import DEFAULT_MAX_GGUF_HEADER_MIB, VALID_MODES, evaluate_fit
from ck_runtime.lora import (
    LoraGateError, LoraTrainingError, export_gguf_to_safetensors, export_lora_to_gguf,
    load_boundary_checkpoint, plan_lora_training, run_lora_resume, run_lora_training,
)
from ck_runtime.merge import EnergyFloorError, MIN_ENERGY_FLOOR, MergeConfigError, merge_adapters, parse_min_energy
from ck_runtime.scrub import ScrubContainmentError, scrub_path
from ck_runtime.serve import DEFAULT_HOST, DEFAULT_PORT, ServeSecurityError, build_serve_plan, launch_serve
from ck_runtime.tensor_io import read_regular_nofollow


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
        r = merge_adapters(adapters, Path(a.out), weights=weights, method=a.method, out_rank=a.out_rank, density=a.density, drop_rate=a.drop_rate, merge_lambda=a.merge_lambda, merge_seed_hex=a.seed_hex, min_energy=a.min_energy, svd_mode=a.svd_mode, output_kind=a.output_kind, base_gguf_path=Path(a.base_gguf) if a.base_gguf else None, base_safetensors_path=Path(a.base_safetensors) if a.base_safetensors else None, allow_dequant_merge=a.allow_dequant_merge, quantize_type=a.quantize_type, llama_quantize_bin=a.llama_quantize_bin)
    except (EnergyFloorError, MergeConfigError, LoraGateError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return getattr(exc, "exit_code", 2)
    print(json.dumps(r, indent=2, sort_keys=True)); return 0


def _cmd_scrub(a: argparse.Namespace) -> int:
    if a.target_opt is not None or a.private_answers or a.private_prompts or a.root_dir is not None or a.include_redacted_text or a.no_require_spdx:
        from ck_eval.cli import _cmd_scrub_target
        a.target = a.target_opt or a.target
        if not a.target:
            print("REJECTED: missing target path", file=sys.stderr); return 2
        a.root_dir = a.root_dir or "."
        return int(_cmd_scrub_target(a))
    if not a.target:
        print("REJECTED: missing target path", file=sys.stderr); return 2
    try:
        prov = None
        if a.provenance_json:
            prov = loads_strict_ijson(read_regular_nofollow(Path(a.provenance_json), check_hardlink=True))
            if not isinstance(prov, dict):
                raise ValueError("--provenance-json must contain a JSON object")
        rep = scrub_path(Path(a.target), preview=(a.preview or not a.apply), apply_rewrites=a.apply, license_category=a.license_category, provenance=prov)
    except (ScrubContainmentError, ArtifactValidationError, ValueError, OSError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rep, indent=2, sort_keys=True))
    return int(rep["exit_code"])


def _cmd_serve(a: argparse.Namespace) -> int:
    try:
        plan = build_serve_plan(model_path=Path(a.model), host=a.host, port=a.port, ctx_size=a.ctx, slots=a.slots, flash_attn=a.flash_attn, reasoning=a.reasoning, reasoning_format=a.reasoning_format, reasoning_budget=a.reasoning_budget, lora_paths=[Path(x) for x in a.lora], lora_scaled=a.lora_scaled, ck_home=Path(a.ck_home) if a.ck_home else None, llama_server_bin=a.llama_server_bin, write_opencode_config=Path(a.write_opencode_config) if a.write_opencode_config else None, validate_artifacts=not a.skip_artifact_validation)
    except (ServeSecurityError, ArtifactValidationError, ValueError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return 2
    if a.dry_run:
        print(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}, indent=2, sort_keys=True))
        return 0
    try:
        return launch_serve(plan)
    except (ServeSecurityError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, ServeSecurityError) else 127


def _cmd_bm25_index(a: argparse.Namespace) -> int:
    try:
        idx = build_bm25_index_from_jsonl(Path(a.input), Path(a.out), k1=a.k1, b=a.b)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"schema": idx["schema"], "doc_count": idx["doc_count"], "avgdl": idx["avgdl"], "index_blake3": idx["index_blake3"], "out": str(a.out)}, indent=2, sort_keys=True))
    return 0


def _cmd_bm25_query(a: argparse.Namespace) -> int:
    try:
        idx = load_bm25_index(Path(a.index))
        hits = query_bm25_index(idx, a.query, top_k=a.top_k, max_tokens=a.max_tokens, max_bpe_tokens=a.max_bpe_tokens)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"query": a.query, "index_blake3": idx["index_blake3"], "hits": hits}, indent=2, sort_keys=True))
    return 0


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
    _add_args(mp, (("--adapters", {"required": True}), ("--out", {"required": True}), ("--weights", {"default": None}), ("--method", {"choices": ("linear", "ties", "dare_ties"), "default": "dare_ties"}), ("--out-rank", {"type": int, "default": None}), ("--density", {"type": float, "default": 0.5}), ("--drop-rate", {"type": float, "default": 0.1}), ("--lambda", {"dest": "merge_lambda", "type": float, "default": 1.0}), ("--seed-hex", {"default": "0" * 64}), ("--min-energy", {"type": _argparse_min_energy, "default": MIN_ENERGY_FLOOR}), ("--svd-mode", {"choices": ("auto", "exact", "lapack", "hmt"), "default": "auto"}), ("--output-kind", {"choices": ("adapter", "merged-model"), "default": "adapter"}), ("--base-gguf", {"default": None}), ("--base-safetensors", {"default": None}), ("--allow-dequant-merge", {"action": "store_true"}), ("--quantize-type", {"default": None}), ("--llama-quantize-bin", {"default": None})))
    mp.set_defaults(func=_cmd_merge)

    sp = sub.add_parser("scrub", help="Four-view adversarial secret, PII, Unicode 16.0.0, permissive SPDX, and holdout-leakage scrubber")
    _add_args(sp, (("target", {"nargs": "?", "default": None}), ("--target", {"dest": "target_opt", "default": None}), ("--preview", {"action": "store_true"}), ("--apply", {"action": "store_true"}), ("--license-category", {"choices": ("third_party_code", "dataset_and_base_weights"), "default": None}), ("--provenance-json", {"default": None}), ("--private-answers", {"default": None}), ("--private-prompts", {"default": None}), ("--root-dir", {"default": None}), ("--include-redacted-text", {"action": "store_true"}), ("--no-require-spdx", {"action": "store_true"})))
    sp.set_defaults(func=_cmd_scrub)

    svp = sub.add_parser("serve", help="Strict loopback-only offline llama-server runner and OpenCode local config generator")
    _add_args(svp, (
        ("--model", {"required": True}), ("--host", {"default": DEFAULT_HOST}), ("--port", {"type": int, "default": DEFAULT_PORT}),
        ("--ctx", {"dest": "ctx", "type": int, "default": 4096}), ("--slots", {"type": int, "default": 1}),
        ("--flash-attn", {"choices": ("on", "off"), "default": "on"}), ("--reasoning", {"choices": ("off", "auto", "on"), "default": "off"}),
        ("--reasoning-format", {"default": "deepseek"}), ("--reasoning-budget", {"type": int, "default": None}),
        ("--lora", {"action": "append", "default": []}), ("--lora-scaled", {"action": "append", "default": []}),
        ("--ck-home", {"default": None}), ("--llama-server-bin", {"default": "llama-server"}),
        ("--write-opencode-config", {"default": None}), ("--dry-run", {"action": "store_true"}),
        ("--skip-artifact-validation", {"action": "store_true"}),
    ))
    svp.set_defaults(func=_cmd_serve)

    bsub = sub.add_parser("bm25", help="Deterministic offline BM25 documentation retrieval CLI (k1=1.5, b=0.75)").add_subparsers(dest="bm25_command", required=True)
    bi = bsub.add_parser("index", help="Build a deterministic BM25 JSON index from a JSONL corpus")
    _add_args(bi, (("--input", {"required": True}), ("--out", {"required": True}), ("--k1", {"type": float, "default": DEFAULT_K1}), ("--b", {"type": float, "default": DEFAULT_B})))
    bi.set_defaults(func=_cmd_bm25_index)
    bq = bsub.add_parser("query", help="Query a verified BM25 index with deterministic tie-breaking")
    _add_args(bq, (
        ("--index", {"required": True}),
        ("--query", {"required": True}),
        ("--top-k", {"type": int, "default": DEFAULT_TOP_K, "help": "Maximum documents to return (default: 5)"}),
        ("--max-tokens", {"type": int, "default": None, "help": "Whitespace-word token budget cap across returned hits"}),
        ("--max-bpe-tokens", {"type": int, "default": None, "help": "Conservative BPE token budget cap (ceil(utf8_bytes/3.5)) across returned hits"}),
    ))
    bq.set_defaults(func=_cmd_bm25_query)
