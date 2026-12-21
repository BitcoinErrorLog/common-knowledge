# SPDX-License-Identifier: Apache-2.0
"""CLI subcommands for Wave 1E Part 1: `ck eval-sandbox` and `ck eval`."""

from __future__ import annotations

import argparse, json, os, secrets, sys
from pathlib import Path
from typing import Any

import blake3

from ck_core.jcs import loads_strict_ijson
from ck_eval.benchmark import EvalGateError, SuiteManifestError, evaluate_ol10_gate, validate_benchmark_suite
from ck_eval.mcnemar import MIN_BOOTSTRAP_DRAWS, pool_c_regression_rejection_prob, trinomial_mcnemar_power
from ck_eval.sandbox import (
    CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE, OracleFileDigest, OracleManifest,
    SandboxConfig, SandboxSecurityError, build_sandbox_plan, evaluate_synthetic_batch,
    open_regular_nofollow, snapshot_oracle_digests, verify_oracle_integrity, write_regular_nofollow,
)


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _load_json_safe(path: str) -> Any:
    return loads_strict_ijson(open_regular_nofollow(Path(path)))


def _read_signing_seed(seed_file: str | None) -> str | None:
    src = seed_file or os.environ.get("CK_SIGNING_SEED_FILE")
    if not src: return None
    raw = sys.stdin.read().strip() if src == "-" else open_regular_nofollow(Path(src), max_bytes=256).decode().strip()
    if len(raw) != 64: raise EvalGateError("signing seed must be 64 hex characters")
    bytes.fromhex(raw); return raw


def _cmd_sandbox_plan(args: argparse.Namespace) -> int:
    cfg = SandboxConfig(task_id=args.task_id, task_mode=args.mode, language=args.language, oracle_dir=Path(args.oracle_dir), sdk_lane=args.sdk_lane, network_name=args.network_name, admin_bind=args.admin_bind)
    try:
        plan = build_sandbox_plan(cfg, oracle_manifest_path=Path(args.oracle_manifest), staged_patch_dir=Path(args.staged_patch_dir), eval_command=args.eval_cmd or ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"))
    except SandboxSecurityError as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    _emit_json(plan.to_dict()); return 0


def _cmd_sandbox_oracle(args: argparse.Namespace) -> int:
    od = Path(args.oracle_dir)
    try: manifest = snapshot_oracle_digests(od)
    except SandboxSecurityError as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    if args.expected:
        raw = _load_json_safe(args.expected)
        ok, errs = verify_oracle_integrity(od, OracleManifest({k: OracleFileDigest(**v) for k, v in raw["files"].items()}, str(raw["aggregate_sha256"]), str(raw["aggregate_blake3"])))
        _emit_json({"ok": ok, "errors": errs}); return 0 if ok else 2
    salt = secrets.token_hex(16)
    _emit_json({"file_count": len(manifest.files), "oracle_salt": salt, "salted_aggregate_blake3": blake3.blake3((salt + ":" + manifest.aggregate_blake3).encode()).hexdigest()})
    return 0


def _cmd_sandbox_quarantine(args: argparse.Namespace) -> int:
    try:
        res = evaluate_synthetic_batch(
            submissions=_load_json_safe(args.submissions), receipts_by_id=_load_json_safe(args.receipts),
            trusted_verifier_pubkeys=frozenset(args.trusted_verifier_pubkey),
            quarantine_path=Path(args.quarantine_out), selection_report_path=Path(args.selection_report_out),
            sealed_reference_texts=_load_json_safe(args.sealed_refs),
        )
    except (SandboxSecurityError, ValueError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    _emit_json(res); return 0


def _cmd_eval_validate(args: argparse.Namespace) -> int:
    try: summary = validate_benchmark_suite(_load_json_safe(args.suite), expected_pool_seals=_load_json_safe(args.expected_seals), trusted_seal_pubkeys=frozenset(args.trusted_seal_pubkey))
    except (SuiteManifestError, SandboxSecurityError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    _emit_json({"status": "OK", "suite": summary}); return 0


def _cmd_eval_score(args: argparse.Namespace) -> int:
    try:
        report = evaluate_ol10_gate(
            _load_json_safe(args.suite), _load_json_safe(args.results),
            expected_pool_seals=_load_json_safe(args.expected_seals),
            trusted_seal_pubkeys=frozenset(args.trusted_seal_pubkey),
            trusted_verifier_pubkeys=frozenset(args.trusted_verifier_pubkey),
            review_hours=args.review_hours, bootstrap_draws=args.bootstrap_draws, bootstrap_seed=args.bootstrap_seed,
            release_context=_load_json_safe(args.release_context) if args.release_context else None,
            project_record=_load_json_safe(args.project_record) if args.project_record else None,
            bundle_dir=Path(args.bundle_dir) if args.bundle_dir else None,
            signing_seed_hex=_read_signing_seed(args.signing_seed_file),
            attestation_seed_hex=_read_signing_seed(args.attestation_seed_file),
        )
    except (SuiteManifestError, EvalGateError, SandboxSecurityError, ValueError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    if args.out: write_regular_nofollow(Path(args.out), (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    _emit_json(report); return 0 if report["ol10_gate"]["promoted"] else 3


def _cmd_eval_power_table(args: argparse.Namespace) -> int:
    rows = [trinomial_mcnemar_power(args.n_tasks, args.discordance_q, d, args.min_net_wins).to_dict() for d in (0.0, 0.06, 0.08, 0.10, 0.12) if d <= args.discordance_q + 1e-12]
    _emit_json({"n_tasks": args.n_tasks, "discordance_q": args.discordance_q, "min_net_wins": args.min_net_wins, "rows": rows, "pool_c_rejection_at_neg10pp": pool_c_regression_rejection_prob(discordance_q=args.discordance_q)})
    return 0


def register_subparsers(sub: argparse._SubParsersAction[Any]) -> None:
    sb = sub.add_parser("eval-sandbox", help="Rootless two-container sandbox planner, oracle verifier, and Case C quarantine")
    sb_sub = sb.add_subparsers(dest="sandbox_cmd", required=True)
    sp = sb_sub.add_parser("plan", help="Emit hardened rootless Podman command plan")
    for fl, kw in (("--task-id", {"required": True}), ("--mode", {"choices": ("pure_cpu", "pubky_testnet"), "default": "pubky_testnet"}), ("--language", {"choices": ("typescript", "rust", "python"), "default": "typescript"}), ("--oracle-dir", {"required": True}), ("--oracle-manifest", {"required": True}), ("--staged-patch-dir", {"required": True}), ("--sdk-lane", {"choices": (CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE), "default": CANONICAL_SDK_BASELINE}), ("--network-name", {"default": "ck-eval-net"}), ("--admin-bind", {"default": "127.0.0.1:6288"}), ("--eval-cmd", {"nargs": "*", "default": None})):
        sp.add_argument(fl, **kw)  # type: ignore[arg-type]
    sp.set_defaults(func=_cmd_sandbox_plan)

    so = sb_sub.add_parser("verify-oracle", help="Verify pre/post SHA-256 and BLAKE3 oracle digests")
    so.add_argument("--oracle-dir", required=True); so.add_argument("--expected", default=None); so.set_defaults(func=_cmd_sandbox_oracle)

    sq = sb_sub.add_parser("quarantine", help="Enforce signed receipts, mandatory --sealed-refs, 4-view scrub, and Case C quarantine")
    for fl, kw in (("--submissions", {"required": True}), ("--receipts", {"required": True}), ("--trusted-verifier-pubkey", {"action": "append", "required": True}), ("--sealed-refs", {"required": True}), ("--quarantine-out", {"required": True}), ("--selection-report-out", {"required": True})):
        sq.add_argument(fl, **kw)  # type: ignore[arg-type]
    sq.set_defaults(func=_cmd_sandbox_quarantine)

    ev = sub.add_parser("eval", help="OL10 320-task benchmark validation, exact McNemar gate, and OL12 fallback")
    ev_sub = ev.add_subparsers(dest="eval_cmd", required=True)
    ev_val = ev_sub.add_parser("validate-suite", help="Validate 320-task suite against signed PoolSealEnvelope")
    ev_val.add_argument("--suite", required=True); ev_val.add_argument("--expected-seals", required=True); ev_val.add_argument("--trusted-seal-pubkey", action="append", required=True)
    ev_val.set_defaults(func=_cmd_eval_validate)

    ev_sc = ev_sub.add_parser("score", help="Score 4-arm results under OL10 gate and mandatory OL12 fallback")
    for fl, kw in (("--suite", {"required": True}), ("--results", {"required": True}), ("--expected-seals", {"required": True}), ("--trusted-seal-pubkey", {"action": "append", "required": True}), ("--trusted-verifier-pubkey", {"action": "append", "required": True}), ("--review-hours", {"type": float, "required": True}), ("--bootstrap-draws", {"type": int, "default": MIN_BOOTSTRAP_DRAWS}), ("--bootstrap-seed", {"type": int, "default": 202601}), ("--release-context", {"default": None}), ("--project-record", {"default": None}), ("--bundle-dir", {"default": None}), ("--signing-seed-file", {"default": None}), ("--attestation-seed-file", {"default": None}), ("--out", {"default": None})):
        ev_sc.add_argument(fl, **kw)  # type: ignore[arg-type]
    ev_sc.set_defaults(func=_cmd_eval_score)

    ev_pw = ev_sub.add_parser("power-table", help="Compute exact trinomial OL10 McNemar power and null Type-I table")
    ev_pw.add_argument("--n-tasks", type=int, default=200); ev_pw.add_argument("--discordance-q", type=float, default=0.16); ev_pw.add_argument("--min-net-wins", type=int, default=16)
    ev_pw.set_defaults(func=_cmd_eval_power_table)
