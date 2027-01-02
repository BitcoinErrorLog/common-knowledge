# SPDX-License-Identifier: Apache-2.0
"""CLI subcommands for ck spdx-gate, ck diloco, and ck parity."""

from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
from typing import Any, Sequence

from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_diloco.checkpoint import CheckpointError, load_and_verify_checkpoint
from ck_diloco.codec import CANONICAL_150M_ARCH, CANONICAL_HEADER_BYTES, DENSE_BF16_WIRE_BYTES, SPARSELOCO_WIRE_BYTES
from ck_diloco.daemon import add_coordinator_args, add_worker_args, run_coordinator_ns, run_worker_ns
from ck_diloco.parity import DEFAULT_MIN_TRANSFER_MBPS, PARITY_PROFILES, ParityError, verify_checkpoint_parity
from ck_diloco.records import read_file_bounded_nofollow, read_seed_file_or_env, write_file_nofollow
from ck_diloco.runner import EF_WARMUP_STEPS, GLOBAL_BATCH_TOKENS, TOTAL_MICROBATCHES_PER_STEP, ChurnSchedule, DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner
from ck_diloco.spdx_gate import SpdxGateError, build_permissive_dataset, evaluate_common_pile_document


def _cmd_spdx_gate_check_doc(args: argparse.Namespace) -> int:
    doc: dict[str, Any] = {"source": args.source, "doc_id": args.doc_id, "text": "sample document text", "license": args.license, "source_commit_sha": args.commit_sha, "source_url": args.source_url, "snapshot_identifier": args.snapshot_id, "public_domain_provenance": args.provenance, "copyright_notice": args.copyright_notice}
    doc.update({k: v for k, v in (("license_type", args.license_type), ("repo_name", args.repo_name), ("gov_agency", args.gov_agency), ("provenance_evidence_sha256", args.evidence_sha256)) if v})
    if args.detected_license:
        doc["detected_licenses"] = list(args.detected_license)
    if args.video_id:
        doc.update({"video_id": args.video_id, "per_video_license_verified": args.per_video_verified, "video_license_snapshot_sha256": args.video_snapshot_sha256})
    if args.publication_year is not None:
        doc["publication_year"] = args.publication_year
    if args.evidence_json:
        try:
            doc["provenance_evidence"] = loads_strict_ijson(args.evidence_json)
        except ValueError as exc:
            print(f"SPDX-GATE FAILED: invalid --evidence-json: {exc}", file=sys.stderr); return 2
    dec = evaluate_common_pile_document(doc)
    print(json.dumps({"accepted": dec.accepted, "reason": dec.reason, "pool": dec.pool, "license_spdx": dec.license_spdx, "public_domain_provenance": dec.public_domain_provenance}, indent=2))
    return 0 if dec.accepted else 2


def _cmd_spdx_gate_build(args: argparse.Namespace) -> int:
    try:
        docs = [loads_strict_ijson(ln) for ln in read_file_bounded_nofollow(Path(args.input), max_bytes=args.max_input_bytes).decode("utf-8").splitlines() if ln.strip()]
        res = build_permissive_dataset(docs, output_dir=Path(args.output_dir), project_slug=args.project_slug, seed_32b=read_seed_file_or_env(args.curator_seed_file, env_var="CK_CURATOR_SEED_HEX"), created_at_micros=args.created_at or (time.time_ns() // 1_000), dataset_name=args.name, aggregate_license_spdx=args.aggregate_license, mirror_base_url=args.mirror_base_url, allow_placeholder_locators=bool(args.allow_placeholder_locators), include_selection_report=not args.no_selection_report, allow_custom_source=args.allow_custom_source)
    except (SpdxGateError, ValueError, FileNotFoundError) as exc:
        print(f"SPDX-GATE FAILED: {exc}", file=sys.stderr); return 2
    print(json.dumps({"dataset_id": res["manifest"]["dataset_id"], "dataset_urn": res["manifest"]["dataset_urn"], "manifest_blake3": res["manifest_blake3"], "bundle_infohash_v2": res["bundle_infohash_v2"], "accepted_docs": res["accepted_docs"], "rejected_docs": res["rejected_docs"], "pool_counts": res["pool_counts"], "total_tokens": res["total_tokens"]}, indent=2))
    return 0


def _cmd_diloco_arch_info(_: argparse.Namespace) -> int:
    print(json.dumps({"architecture": CANONICAL_150M_ARCH.name, "summary": CANONICAL_150M_ARCH.summary(), "fixed_header_bytes": CANONICAL_HEADER_BYTES, "wire_bytes_k128": SPARSELOCO_WIRE_BYTES[128], "wire_bytes_k82": SPARSELOCO_WIRE_BYTES[82], "wire_bytes_k41": SPARSELOCO_WIRE_BYTES[41], "dense_bf16_wire_bytes": DENSE_BF16_WIRE_BYTES, "ef_warmup_steps": EF_WARMUP_STEPS, "global_batch_tokens": GLOBAL_BATCH_TOKENS, "microbatches_per_step": TOTAL_MICROBATCHES_PER_STEP}, indent=2))
    return 0


def _cmd_diloco_churn_plan(args: argparse.Namespace) -> int:
    s = ChurnSchedule.for_h(args.inner_steps_h)
    print(json.dumps({"inner_steps_h": s.inner_steps_h, "killed_slot": s.killed_slot, "kill_step": s.kill_step, "rejoin_step": s.rejoin_step, "steady_allocation": s.step_allocation(1), "outage_allocation": s.step_allocation(s.kill_step + 1), "rejoin_allocation": s.step_allocation(s.rejoin_step + 1), "steady_tokens_per_step": s.step_tokens(1), "outage_tokens_per_step": s.step_tokens(s.kill_step + 1), "rejoin_tokens_per_step": s.step_tokens(s.rejoin_step + 1)}, indent=2))
    return 0


def _cmd_diloco_run(args: argparse.Namespace) -> int:
    cfg = DiLoCoConfig.canonical_150m(inner_steps_h=args.inner_steps_h, sparseloco_k=args.sparseloco_k) if args.profile == "canonical" else DiLoCoConfig.smoke(inner_steps_h=args.inner_steps_h, ef_warmup_steps=args.ef_warmup_steps)
    if args.dry_run:
        print(json.dumps({"profile": args.profile, "config": cfg.to_dict(), "architecture": CANONICAL_150M_ARCH.summary()}, indent=2)); return 0
    if not args.shard or not args.probe_shard:
        print("ERROR: both --shard (Pool 1) and distinct --probe-shard (Pool 2) are required", file=sys.stderr); return 2
    try:
        rkw: dict[str, Any] = {}
        if args.checkpoint_in:
            if not args.manifest:
                raise ValueError("--manifest is required when using --checkpoint-in")
            jread = lambda p, mb: loads_strict_ijson(read_file_bounded_nofollow(Path(p), max_bytes=mb))
            m_obj = jread(args.manifest, 4_194_304)
            loaded = load_and_verify_checkpoint(
                Path(args.checkpoint_in), m_obj,
                expected_dataset_manifest_blake3=args.expected_dataset_manifest_blake3,
                project_record=jread(args.project_record, 262_144) if args.project_record else None,
                experiment_record=jread(args.experiment_record, 262_144) if args.experiment_record else None,
                parent_checkpoint_record=jread(args.parent_checkpoint_record, 4_194_304) if args.parent_checkpoint_record else None,
                allow_cross_project_fork_anchor=bool(args.allow_cross_project_fork_anchor),
                parent_project_record=jread(args.parent_project_record, 262_144) if args.parent_project_record else None,
                parent_experiment_record=jread(args.parent_experiment_record, 262_144) if args.parent_experiment_record else None,
                expected_project_uri=args.expected_project_uri,
                expected_project_blake3=args.expected_project_blake3,
                expected_coordinator_pubkey=args.expected_coordinator_pubkey,
                expected_parent_project_uri=args.expected_parent_project_uri,
                expected_parent_checkpoint_blake3=args.expected_parent_checkpoint_blake3,
                expected_parent_coordinator_pubkey=args.expected_parent_coordinator_pubkey,
                materialize_tensors=True,
            )
            if not loaded["model_weights"]:
                raise CheckpointError("checkpoint resume failed: model_weights empty")
            cfg, ts = DiLoCoConfig.from_dict(loaded["config"]), loaded["trainer_state"]
            rkw.update({k: loaded[k] for k in ("model_weights", "outer_opt_state", "inner_optim_slots", "slot_weights_slots", "ef_residuals_slots")})
            rkw.update({"rng_state": loaded["rng_state"], "global_step": int(m_obj["global_step"]), "outer_round": int(m_obj["outer_round"]), "g_ema": ts.get("g_ema"), "trailing_losses": ts.get("trailing_losses", ()), "round_tokens": ts.get("round_tokens"), "churn_schedule": ChurnSchedule(**ts["churn_schedule"]) if isinstance(ts.get("churn_schedule"), dict) else None})
        stream = DeterministicTokenStream([Path(s) for s in args.shard], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=args.dataset_manifest_blake3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        p_stream = DeterministicTokenStream([Path(s) for s in args.probe_shard], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=cfg.permutation_seed, dataset_manifest_blake3=args.dataset_manifest_blake3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
        runner = DiLoCoRunner(cfg, stream, probe_stream=p_stream, **rkw)
        trace = runner.run_steps(args.steps)
    except (CheckpointError, ValueError, RuntimeError) as exc:
        print(f"DILOCO ERROR: {exc}", file=sys.stderr); return 2
    if args.trace_out:
        out_p = Path(args.trace_out); write_file_nofollow(out_p.parent, out_p.name, json.dumps(trace, indent=2).encode("utf-8") + b"\n")
    print(json.dumps({"profile": args.profile, "steps": len(trace), "final_loss": trace[-1]["loss"], "g_ema": runner.hygiene.g_ema}, indent=2))
    return 0


def _cmd_parity_verify(args: argparse.Namespace) -> int:
    try:
        jread = lambda p, mb: loads_strict_ijson(read_file_bounded_nofollow(Path(p), max_bytes=mb))
        seed = read_seed_file_or_env(args.signer_seed_file, env_var="CK_SIGNER_SEED_HEX") if (args.signer_seed_file or args.attestation_out) else None
        res = verify_checkpoint_parity(
            checkpoint_dir=Path(args.checkpoint_dir), checkpoint_manifest=jread(args.manifest, 4_194_304),
            dataset_shard_paths=[Path(s) for s in args.shard], probe_shard_paths=[Path(s) for s in args.probe_shard],
            reference_trace=jread(args.reference_trace, 16_777_216), resumed_steps=args.steps, hardware_parity_profile=args.profile,
            test_profile=args.test_profile, expected_dataset_manifest_blake3=args.expected_dataset_manifest_blake3,
            project_record=jread(args.project_record, 262_144) if args.project_record else None,
            experiment_record=jread(args.experiment_record, 262_144) if args.experiment_record else None,
            parent_checkpoint_record=jread(args.parent_checkpoint_record, 4_194_304) if args.parent_checkpoint_record else None,
            allow_cross_project_fork_anchor=bool(args.allow_cross_project_fork_anchor),
            parent_project_record=jread(args.parent_project_record, 262_144) if args.parent_project_record else None,
            parent_experiment_record=jread(args.parent_experiment_record, 262_144) if args.parent_experiment_record else None,
            expected_project_uri=args.expected_project_uri, expected_project_blake3=args.expected_project_blake3,
            expected_coordinator_pubkey=args.expected_coordinator_pubkey,
            expected_parent_project_uri=args.expected_parent_project_uri,
            expected_parent_checkpoint_blake3=args.expected_parent_checkpoint_blake3,
            expected_parent_coordinator_pubkey=args.expected_parent_coordinator_pubkey,
            bt_peer_addr=args.bt_peer, bt_staging_dir=Path(args.bt_staged_dir) if args.bt_staged_dir else None,
            https_mirror_url=args.https_mirror_url, https_staging_dir=Path(args.https_staged_dir) if args.https_staged_dir else None,
            allow_loopback_http=args.allow_loopback_http_mirror,
            transfer_timeout_sec=args.transfer_timeout_sec,
            min_transfer_mbps=args.min_transfer_mbps,
            locator_verifications=jread(args.locator_report, 1_048_576) if args.locator_report else None, signer_seed_32b=seed,
        )
    except (ParityError, ValueError) as exc:
        print(f"PARITY ERROR: {exc}", file=sys.stderr); return 2
    if args.attestation_out and res.get("attestation") is not None:
        out_p = Path(args.attestation_out); write_file_nofollow(out_p.parent, out_p.name, canonicalize_jcs(res["attestation"]) + b"\n")
    print(json.dumps({k: v for k, v in res.items() if k != "attestation"}, indent=2))
    return 0 if res["passed"] else 1


def _add_flags(p: argparse.ArgumentParser, specs: Sequence[tuple[str, dict[str, Any]]], fn: Any) -> None:
    for flag, kw in specs:
        p.add_argument(flag, **kw)
    p.set_defaults(func=fn)


def register_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    sg = sub.add_parser("spdx-gate", help="Common Pile v0.1 permissive SPDX gate, ck-bpe-32k-cp01, and .tok16 builder").add_subparsers(dest="spdx_gate_cmd", required=True)
    _add_flags(sg.add_parser("check-doc", help="Evaluate one Common Pile document under affirmative permissive SPDX rules"), (
        ("--source", {"required": True}), ("--doc-id", {"default": "doc-0"}), ("--license", {"required": True}),
        ("--provenance", {"default": None}), ("--commit-sha", {"default": "a" * 40}), ("--source-url", {"default": "https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset"}),
        ("--snapshot-id", {"default": "snap-v1"}), ("--copyright-notice", {"default": None}), ("--license-type", {"default": None}),
        ("--repo-name", {"default": None}), ("--detected-license", {"action": "append", "default": []}), ("--video-id", {"default": None}),
        ("--per-video-verified", {"action": "store_true"}), ("--video-snapshot-sha256", {"default": None}), ("--gov-agency", {"default": None}),
        ("--publication-year", {"type": int, "default": None}), ("--evidence-json", {"default": None}), ("--evidence-sha256", {"default": None}),
    ), _cmd_spdx_gate_check_doc)
    _add_flags(sg.add_parser("build", help="Filter JSONL corpus into 3-pool .tok16 shards and signed DatasetManifest"), (
        ("--input", {"required": True}), ("--output-dir", {"required": True}), ("--project-slug", {"required": True}),
        ("--mirror-base-url", {"required": True, "help": "HTTPS BEP 19 mirror base URL for dataset shards (RFC 2606 placeholders rejected by default)"}),
        ("--allow-placeholder-locators", {"action": "store_true", "help": "Allow RFC 2606 placeholder mirror hosts in synthetic unit tests only"}),
        ("--curator-seed-file", {"default": None}), ("--max-input-bytes", {"type": int, "default": 67_108_864}),
        ("--name", {"default": "common-pile-v0.1-permissive"}), ("--aggregate-license", {"default": "ODC-By-1.0"}),
        ("--created-at", {"type": int, "default": None}), ("--no-selection-report", {"action": "store_true"}), ("--allow-custom-source", {"action": "store_true"}),
    ), _cmd_spdx_gate_build)

    dl = sub.add_parser("diloco", help="Apache-2.0 150M DiLoCo / SparseLoCo architecture, churn, and runner").add_subparsers(dest="diloco_cmd", required=True)
    dl.add_parser("arch-info", help="Print canonical 149,059,584-param / 200-tensor / 24 KiB wire table").set_defaults(func=_cmd_diloco_arch_info)
    _add_flags(dl.add_parser("churn-plan", help="Print exact H=125 or H=500 kill/rejoin and 22/21/21 microbatch plan"), (("--inner-steps-h", {"type": int, "choices": (125, 500), "required": True}),), _cmd_diloco_churn_plan)
    _add_flags(dl.add_parser("run", help="Run DiLoCo / SparseLoCo trainer (canonical 149,059,584-param or smoke profile)"), (
        ("--profile", {"choices": ("canonical", "smoke"), "default": "canonical"}), ("--dry-run", {"action": "store_true"}),
        ("--inner-steps-h", {"type": int, "default": 125}), ("--ef-warmup-steps", {"type": int, "default": 5}),
        ("--sparseloco-k", {"type": int, "choices": (128, 82, 41), "default": 128}), ("--steps", {"type": int, "default": 10}),
        ("--shard", {"action": "append", "default": []}), ("--probe-shard", {"action": "append", "default": []}),
        ("--checkpoint-in", {"default": None}), ("--manifest", {"default": None}),
        ("--project-record", {"default": None}), ("--experiment-record", {"default": None}),
        ("--parent-checkpoint-record", {"default": None}), ("--parent-project-record", {"default": None}),
        ("--parent-experiment-record", {"default": None}), ("--allow-cross-project-fork-anchor", {"action": "store_true"}),
        ("--expected-project-uri", {"default": None}), ("--expected-project-blake3", {"default": None}),
        ("--expected-coordinator-pubkey", {"default": None}), ("--expected-dataset-manifest-blake3", {"default": None}),
        ("--expected-parent-project-uri", {"default": None}),
        ("--expected-parent-checkpoint-blake3", {"default": None}), ("--expected-parent-coordinator-pubkey", {"default": None}),
        ("--dataset-manifest-blake3", {"default": "d" * 64}), ("--trace-out", {"default": None}),
    ), _cmd_diloco_run)
    coord_p = dl.add_parser("coordinator", help="Run standalone multi-host authenticated DiLoCo coordinator daemon")
    add_coordinator_args(coord_p)
    coord_p.set_defaults(func=run_coordinator_ns)
    worker_p = dl.add_parser("worker", help="Run standalone remote authenticated DiLoCo worker daemon")
    add_worker_args(worker_p)
    worker_p.set_defaults(func=run_worker_ns)

    pr = sub.add_parser("parity", help="4-slot sequential 1-GPU continuation parity verifier (A-V1..A-V6)").add_subparsers(dest="parity_cmd", required=True)
    pv = pr.add_parser("verify", help="Verify 4-slot checkpoint continuation against external trust anchor and live network locators")
    pv.add_argument("--checkpoint-dir", "--bundle-dir", dest="checkpoint_dir", required=True)
    pv.add_argument("--https-mirror-url", "--https-url", dest="https_mirror_url", default=None)
    _add_flags(pv, (
        ("--manifest", {"required": True}), ("--reference-trace", {"required": True}),
        ("--shard", {"action": "append", "required": True}), ("--probe-shard", {"action": "append", "required": True}),
        ("--project-record", {"default": None}), ("--experiment-record", {"default": None}),
        ("--parent-checkpoint-record", {"default": None}), ("--parent-project-record", {"default": None}),
        ("--parent-experiment-record", {"default": None}), ("--allow-cross-project-fork-anchor", {"action": "store_true"}),
        ("--expected-project-uri", {"default": None}), ("--expected-project-blake3", {"default": None}),
        ("--expected-coordinator-pubkey", {"default": None}), ("--expected-dataset-manifest-blake3", {"default": None}),
        ("--expected-parent-project-uri", {"default": None}),
        ("--expected-parent-checkpoint-blake3", {"default": None}), ("--expected-parent-coordinator-pubkey", {"default": None}),
        ("--bt-peer", {"default": None}), ("--bt-staged-dir", {"default": None}),
        ("--https-staged-dir", {"default": None}), ("--allow-loopback-http-mirror", {"action": "store_true"}), ("--locator-report", {"default": None}),
        ("--transfer-timeout-sec", {"type": float, "default": None, "help": "Explicit per-source transfer timeout cap in seconds (overrides size-aware deadline)"}),
        ("--min-transfer-mbps", {"type": float, "default": DEFAULT_MIN_TRANSFER_MBPS, "help": "Bandwidth floor in Mbps for computing the size-aware per-source transfer deadline (default: 10.0)"}),
        ("--steps", {"type": int, "default": 20}), ("--profile", {"choices": tuple(PARITY_PROFILES.keys()), "default": "same_arch_deterministic"}),
        ("--test-profile", {"choices": ("launch_gate", "smoke"), "default": "launch_gate"}),
        ("--signer-seed-file", {"default": None}), ("--attestation-out", {"default": None}),
    ), _cmd_parity_verify)
