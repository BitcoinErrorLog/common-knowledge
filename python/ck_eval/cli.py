# SPDX-License-Identifier: Apache-2.0
"""CLI subcommands for Wave 1E: `ck eval-sandbox`, `ck eval`, `ck decontaminate`, `ck scrub`, and `ck drill`."""

from __future__ import annotations

import argparse, json, os, secrets, stat, sys
from pathlib import Path
from typing import Any, Mapping

import blake3

from ck_core.jcs import loads_strict_ijson
from ck_eval.benchmark import EvalGateError, SuiteManifestError, evaluate_ol10_gate, validate_benchmark_suite
from ck_eval.decontaminate import (
    DEFAULT_WINNOW_K, DEFAULT_WINNOW_W, DecontaminationIndex,
    check_decontamination, preview_scrub, scan_file_safe, scrub_text,
)
from ck_eval.drill import (
    DrillConfig, DrillContractError, generate_dnsmasq_config, generate_nftables_ruleset,
    generate_step0_script, verify_drill_receipts, verify_host_isolation_attestation,
)
from ck_eval.mcnemar import MIN_BOOTSTRAP_DRAWS, pool_c_regression_rejection_prob, trinomial_mcnemar_power
from ck_eval.sandbox import (
    CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE, OracleFileDigest, OracleManifest,
    SandboxConfig, SandboxSecurityError, build_sandbox_plan, evaluate_synthetic_batch,
    open_regular_nofollow, snapshot_oracle_digests, verify_oracle_integrity, write_regular_nofollow,
)


def _emit_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _load_json_safe(path: str, root_dir: Path | None = None) -> Any:
    return loads_strict_ijson(open_regular_nofollow(Path(path), root_dir=root_dir))


def _read_signing_seed(seed_file: str | None) -> str | None:
    src = seed_file or os.environ.get("CK_SIGNING_SEED_FILE")
    if not src: return None
    raw = sys.stdin.read().strip() if src == "-" else open_regular_nofollow(Path(src), max_bytes=256).decode().strip()
    if len(raw) != 64: raise EvalGateError("signing seed must be 64 hex characters")
    bytes.fromhex(raw); return raw


def _req_bool(mapping: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key not in mapping: return default
    val = mapping[key]
    if not isinstance(val, bool): raise DrillContractError(f"config field {key!r} must be JSON boolean, got {val!r}")
    return val


def _drill_config_from_json(path: str) -> DrillConfig:
    d = _load_json_safe(path)
    if not isinstance(d, Mapping): raise DrillContractError("drill config must be a JSON object")
    return DrillConfig(
        orig_coordinator_ipv4=str(d["orig_coordinator_ipv4"]), orig_homeserver_ipv4s=tuple(d["orig_homeserver_ipv4s"]),
        allowed_mirror_ipv4s=tuple(d["allowed_mirror_ipv4s"]), orig_coordinator_ipv6=d.get("orig_coordinator_ipv6"),
        orig_homeserver_ipv6s=tuple(d.get("orig_homeserver_ipv6s") or ()), allowed_mirror_ipv6s=tuple(d.get("allowed_mirror_ipv6s") or ()),
        orig_coordinator_domain=d.get("orig_coordinator_domain"), allowed_mirror_domains=tuple(d.get("allowed_mirror_domains") or ()),
        blocked_ipv4_extras=tuple(d.get("blocked_ipv4_extras") or ()), blocked_ipv6_extras=tuple(d.get("blocked_ipv6_extras") or ()),
        upstream_resolver_ipv4=str(d.get("upstream_resolver_ipv4", "127.0.0.53")), disable_ipv6=_req_bool(d, "disable_ipv6", default=False),
        probe_v6_subnet=str(d.get("probe_v6_subnet", "fd00:c006::/64")),
    )


def _cmd_sandbox_plan(args: argparse.Namespace) -> int:
    cfg = SandboxConfig(task_id=args.task_id, task_mode=args.mode, language=args.language, oracle_dir=Path(args.oracle_dir), sdk_lane=args.sdk_lane, network_name=args.network_name, admin_bind=args.admin_bind)
    try:
        plan = build_sandbox_plan(
            cfg,
            oracle_manifest_path=Path(args.oracle_manifest),
            staged_patch_dir=Path(args.staged_patch_dir),
            verdict_key_path=Path(args.verdict_key) if args.verdict_key else None,
            candidate_patch_sha256=args.candidate_patch_sha256,
            candidate_image_digest=args.candidate_image_digest,
            inspection_only=args.inspection_only,
            eval_command=args.eval_cmd or ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"),
        )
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
        priv_answers: list[str] = []
        if args.private_answers_file:
            raw_priv = _load_json_safe(args.private_answers_file)
            if not isinstance(raw_priv, list) or not all(isinstance(x, str) for x in raw_priv):
                raise ValueError("--private-answers-file must be a JSON array of strings")
            priv_answers = raw_priv
        res = evaluate_synthetic_batch(
            submissions=_load_json_safe(args.submissions), receipts_by_id=_load_json_safe(args.receipts),
            trusted_verifier_pubkeys=frozenset(args.trusted_verifier_pubkey),
            quarantine_path=Path(args.quarantine_out), selection_report_path=Path(args.selection_report_out),
            sealed_reference_texts=_load_json_safe(args.sealed_refs),
            private_oracle_answers=priv_answers,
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
            expected_pool_seals=_load_json_safe(args.expected_seals), trusted_seal_pubkeys=frozenset(args.trusted_seal_pubkey),
            trusted_verifier_pubkeys=frozenset(args.trusted_verifier_pubkey), review_hours=args.review_hours,
            bootstrap_draws=args.bootstrap_draws, bootstrap_seed=args.bootstrap_seed,
            release_context=_load_json_safe(args.release_context) if args.release_context else None,
            project_record=_load_json_safe(args.project_record) if args.project_record else None,
            bundle_dir=Path(args.bundle_dir) if args.bundle_dir else None,
            signing_seed_hex=_read_signing_seed(args.signing_seed_file), attestation_seed_hex=_read_signing_seed(args.attestation_seed_file),
        )
    except (SuiteManifestError, EvalGateError, SandboxSecurityError, ValueError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    if args.out: write_regular_nofollow(Path(args.out), (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    _emit_json(report); return 0 if report["ol10_gate"]["promoted"] else 3


def _cmd_eval_power_table(args: argparse.Namespace) -> int:
    rows = [trinomial_mcnemar_power(args.n_tasks, args.discordance_q, d, args.min_net_wins).to_dict() for d in (0.0, 0.06, 0.08, 0.10, 0.12) if d <= args.discordance_q + 1e-12]
    _emit_json({"n_tasks": args.n_tasks, "discordance_q": args.discordance_q, "min_net_wins": args.min_net_wins, "rows": rows, "pool_c_rejection_at_neg10pp": pool_c_regression_rejection_prob(discordance_q=args.discordance_q)})
    return 0


def _cmd_decontaminate_check(args: argparse.Namespace) -> int:
    root = Path(args.root_dir).resolve()
    try:
        sealed = _load_json_safe(args.sealed, root_dir=root)
        tasks = sealed.get("pool_b", []) + sealed.get("pool_c", []) if isinstance(sealed, dict) else sealed
        idx = DecontaminationIndex.from_sealed_tasks(tasks, k=args.k, w=args.w)
        cand_text = scan_file_safe(Path(args.candidate), root_dir=root)
    except (ValueError, SandboxSecurityError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    res = check_decontamination(cand_text, idx, language=args.language, require_permissive_spdx=not args.no_require_spdx)
    _emit_json(res); return 0 if res["clean"] else 2


def _cmd_scrub_target(args: argparse.Namespace) -> int:
    root = Path(args.root_dir).resolve()
    try:
        text = scan_file_safe(Path(args.target), root_dir=root)
        priv_ans = _load_json_safe(args.private_answers, root_dir=root) if args.private_answers else []
        priv_prm = _load_json_safe(args.private_prompts, root_dir=root) if args.private_prompts else []
    except (ValueError, SandboxSecurityError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    req_spdx = not args.no_require_spdx
    if args.preview:
        res = preview_scrub(text, private_oracle_answers=priv_ans, private_prompts=priv_prm, require_permissive_spdx=req_spdx, include_redacted_text=args.include_redacted_text)
        _emit_json(res); return 0 if res["clean"] else 2
    findings = [f.to_dict() for f in scrub_text(text, private_oracle_answers=priv_ans, private_prompts=priv_prm, require_permissive_spdx=req_spdx)]
    _emit_json({"clean": not findings, "findings": findings}); return 0 if not findings else 2


def _cmd_drill_emit_step0(args: argparse.Namespace) -> int:
    cfg = DrillConfig(
        orig_coordinator_ipv4=args.coordinator_ipv4, orig_homeserver_ipv4s=tuple(x for x in args.homeserver_ipv4s.split(",") if x),
        allowed_mirror_ipv4s=tuple(x for x in args.allowed_mirror_ipv4s.split(",") if x), orig_coordinator_ipv6=args.coordinator_ipv6,
        orig_homeserver_ipv6s=tuple(x for x in args.homeserver_ipv6s.split(",") if x) if args.homeserver_ipv6s else (),
        allowed_mirror_ipv6s=tuple(x for x in args.allowed_mirror_ipv6s.split(",") if x) if args.allowed_mirror_ipv6s else (),
        orig_coordinator_domain=args.coordinator_domain, allowed_mirror_domains=tuple(x for x in args.allowed_mirror_domains.split(",") if x) if args.allowed_mirror_domains else (),
        disable_ipv6=args.disable_ipv6,
    )
    try: out = generate_dnsmasq_config(cfg) if args.format == "dnsmasq" else (generate_nftables_ruleset(cfg) if args.format == "nftables" else generate_step0_script(cfg))
    except DrillContractError as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    sys.stdout.write(out); return 0


def _cmd_drill_verify_drops(args: argparse.Namespace) -> int:
    try: cfg, att = _drill_config_from_json(args.config), _load_json_safe(args.proof)
    except (ValueError, KeyError, SandboxSecurityError, DrillContractError) as exc: print(f"REJECTED: {exc}", file=sys.stderr); return 2
    ok, errs = verify_host_isolation_attestation(att, config=cfg, trusted_drill_runner_pubkeys=frozenset(args.trusted_drill_runner_pubkey))
    _emit_json({"passed": ok, "errors": errs}); return 0 if ok else 2


def _load_c07_task_receipts_safe(path_str: str) -> Any:
    p = Path(path_str)
    st = os.lstat(p)
    if stat.S_ISLNK(st.st_mode):
        raise SandboxSecurityError(f"symlink disallowed for --c07-task-receipts: {p}")
    if stat.S_ISDIR(st.st_mode):
        files = sorted(c for c in p.iterdir() if c.name.endswith(".json"))
        if not files or len(files) > 256:
            raise SandboxSecurityError(f"--c07-task-receipts directory must contain 1..256 .json files (got {len(files)})")
        return [_load_json_safe(str(c), root_dir=p) for c in files]
    return _load_json_safe(path_str)


def _cmd_drill_verify_receipts(args: argparse.Namespace) -> int:
    try:
        cfg, receipts = _drill_config_from_json(args.config), _load_json_safe(args.receipts)
        c07_tr = _load_c07_task_receipts_safe(args.c07_task_receipts) if args.c07_task_receipts else None
    except (OSError, ValueError, KeyError, SandboxSecurityError, DrillContractError) as exc:
        print(f"REJECTED: {exc}", file=sys.stderr); return 2
    sc = verify_drill_receipts(
        receipts,
        config=cfg,
        trusted_drill_runner_pubkeys=frozenset(args.trusted_drill_runner_pubkey),
        authorized_observer_pubkeys=frozenset(args.authorized_observer_pubkey),
        expected_drill_run_nonce=args.expected_nonce,
        max_age_seconds=args.max_age_seconds,
        allow_historical_replay=args.allow_historical_replay,
        c07_task_receipts=c07_tr,
        trusted_verifier_pubkeys=frozenset(args.trusted_verifier_pubkey) if args.trusted_verifier_pubkey else None,
        expected_c07_task_receipts_blake3=args.expected_c07_task_receipts_blake3,
    )
    _emit_json(sc.to_dict()); return 0 if sc.passed else 2


def _add_scrub_args(p: argparse.ArgumentParser) -> None:
    for fl, kw in (("--target", {"required": True}), ("--private-answers", {"default": None}), ("--private-prompts", {"default": None}), ("--root-dir", {"default": "."}), ("--preview", {"action": "store_true"}), ("--include-redacted-text", {"action": "store_true"}), ("--no-require-spdx", {"action": "store_true"})):
        p.add_argument(fl, **kw)  # type: ignore[arg-type]
    p.set_defaults(func=_cmd_scrub_target)


def register_subparsers(sub: argparse._SubParsersAction[Any]) -> None:
    sb = sub.add_parser("eval-sandbox", help="Rootless two-container sandbox planner, oracle verifier, and Case C quarantine")
    sb_sub = sb.add_subparsers(dest="sandbox_cmd", required=True)
    sp = sb_sub.add_parser("plan", help="Emit hardened rootless Podman command plan")
    for fl, kw in (("--task-id", {"required": True}), ("--mode", {"choices": ("pure_cpu", "pubky_testnet"), "default": "pubky_testnet"}), ("--language", {"choices": ("typescript", "rust", "python"), "default": "typescript"}), ("--oracle-dir", {"required": True}), ("--oracle-manifest", {"required": True}), ("--staged-patch-dir", {"required": True}), ("--sdk-lane", {"choices": (CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE), "default": CANONICAL_SDK_BASELINE}), ("--network-name", {"default": "ck-eval-net"}), ("--admin-bind", {"default": "127.0.0.1:6288"}), ("--verdict-key", {"default": None}), ("--candidate-patch-sha256", {"default": ""}), ("--candidate-image-digest", {"default": ""}), ("--inspection-only", {"action": "store_true"}), ("--eval-cmd", {"nargs": "*", "default": None})):
        sp.add_argument(fl, **kw)  # type: ignore[arg-type]
    sp.set_defaults(func=_cmd_sandbox_plan)

    so = sb_sub.add_parser("verify-oracle", help="Verify pre/post SHA-256 and BLAKE3 oracle digests")
    so.add_argument("--oracle-dir", required=True); so.add_argument("--expected", default=None); so.set_defaults(func=_cmd_sandbox_oracle)

    sq = sb_sub.add_parser("quarantine", help="Enforce signed receipts, mandatory --sealed-refs, 4-view scrub, and Case C quarantine")
    for fl, kw in (("--submissions", {"required": True}), ("--receipts", {"required": True}), ("--trusted-verifier-pubkey", {"action": "append", "required": True}), ("--sealed-refs", {"required": True}), ("--private-answers-file", {"default": None}), ("--quarantine-out", {"required": True}), ("--selection-report-out", {"required": True})):
        sq.add_argument(fl, **kw)  # type: ignore[arg-type]
    sq.set_defaults(func=_cmd_sandbox_quarantine)

    ev = sub.add_parser("eval", help="320-task benchmark validation, exact McNemar release gate, and documentation-bundle fallback")
    ev_sub = ev.add_subparsers(dest="eval_cmd", required=True)
    ev_val = ev_sub.add_parser("validate-suite", help="Validate 320-task suite against signed PoolSealEnvelope")
    ev_val.add_argument("--suite", required=True); ev_val.add_argument("--expected-seals", required=True); ev_val.add_argument("--trusted-seal-pubkey", action="append", required=True)
    ev_val.set_defaults(func=_cmd_eval_validate)

    ev_sc = ev_sub.add_parser("score", help="Score 4-arm results under the paired release gate and mandatory documentation-bundle fallback")
    for fl, kw in (("--suite", {"required": True}), ("--results", {"required": True}), ("--expected-seals", {"required": True}), ("--trusted-seal-pubkey", {"action": "append", "required": True}), ("--trusted-verifier-pubkey", {"action": "append", "required": True}), ("--review-hours", {"type": float, "required": True}), ("--bootstrap-draws", {"type": int, "default": MIN_BOOTSTRAP_DRAWS}), ("--bootstrap-seed", {"type": int, "default": 202601}), ("--release-context", {"default": None}), ("--project-record", {"default": None}), ("--bundle-dir", {"default": None}), ("--signing-seed-file", {"default": None}), ("--attestation-seed-file", {"default": None}), ("--out", {"default": None})):
        ev_sc.add_argument(fl, **kw)  # type: ignore[arg-type]
    ev_sc.set_defaults(func=_cmd_eval_score)

    ev_pw = ev_sub.add_parser("power-table", help="Compute exact trinomial McNemar power and null Type-I table")
    ev_pw.add_argument("--n-tasks", type=int, default=200); ev_pw.add_argument("--discordance-q", type=float, default=0.16); ev_pw.add_argument("--min-net-wins", type=int, default=16)
    ev_pw.set_defaults(func=_cmd_eval_power_table)

    dc = sub.add_parser("decontaminate", help="AST-winnowing decontamination and SCRUB-01..SCRUB-08 leakage scanner")
    dc_sub = dc.add_subparsers(dest="decontam_cmd", required=True)
    dc_chk = dc_sub.add_parser("check", help="Check candidate text against sealed Pool B/C tasks")
    for fl, kw in (("--sealed", {"required": True}), ("--candidate", {"required": True}), ("--root-dir", {"default": "."}), ("--language", {"default": "auto"}), ("-k", {"type": int, "default": DEFAULT_WINNOW_K}), ("-w", {"type": int, "default": DEFAULT_WINNOW_W}), ("--no-require-spdx", {"action": "store_true"})):
        dc_chk.add_argument(fl, **kw)  # type: ignore[arg-type]
    dc_chk.set_defaults(func=_cmd_decontaminate_check)
    _add_scrub_args(dc_sub.add_parser("scrub", help="Run four-view SCRUB-01..SCRUB-08 leakage checks"))
    if "scrub" not in sub.choices:
        _add_scrub_args(sub.add_parser("scrub", help="Run four-view SCRUB-01..SCRUB-08 leakage checks (--preview)"))

    dr = sub.add_parser("drill", help="Track C Credible-Exit disconnect ruleset emitter and C-01..C-07 verifier")
    dr_sub = dr.add_subparsers(dest="drill_cmd", required=True)
    dr_s0 = dr_sub.add_parser("emit-step0", help="Emit hardened Step 0 script, nftables ruleset, or dnsmasq config")
    for fl, kw in (("--coordinator-ipv4", {"required": True}), ("--homeserver-ipv4s", {"required": True}), ("--allowed-mirror-ipv4s", {"required": True}), ("--coordinator-ipv6", {"default": None}), ("--homeserver-ipv6s", {"default": ""}), ("--allowed-mirror-ipv6s", {"default": ""}), ("--coordinator-domain", {"default": None}), ("--allowed-mirror-domains", {"default": ""}), ("--disable-ipv6", {"action": "store_true"}), ("--format", {"choices": ("script", "nftables", "dnsmasq"), "default": "script"})):
        dr_s0.add_argument(fl, **kw)  # type: ignore[arg-type]
    dr_s0.set_defaults(func=_cmd_drill_emit_step0)

    dr_vd = dr_sub.add_parser("verify-drops", help="Verify signed HostIsolationAttestation, nft DROP counters, and DNS sinkhole")
    dr_vd.add_argument("--config", required=True); dr_vd.add_argument("--proof", required=True); dr_vd.add_argument("--trusted-drill-runner-pubkey", action="append", required=True)
    dr_vd.set_defaults(func=_cmd_drill_verify_drops)

    dr_vr = dr_sub.add_parser("verify-receipts", help="Verify Track C C-01..C-07 scorecard with signed attestations and observer approval")
    dr_vr.add_argument("--config", required=True); dr_vr.add_argument("--receipts", required=True)
    dr_vr.add_argument("--trusted-drill-runner-pubkey", action="append", required=True); dr_vr.add_argument("--authorized-observer-pubkey", action="append", required=True)
    dr_vr.add_argument("--expected-nonce", default=None, help="Require bundle drill_run_nonce to match this fresh external run nonce")
    dr_vr.add_argument("--max-age-seconds", type=int, default=None, help="Require C-01 captured_at and bundle signed_at to be within this age window (seconds)")
    dr_vr.add_argument("--allow-historical-replay", action="store_true", help="Explicit opt-in to verify archived historical drill bundles without live nonce/age bounds")
    dr_vr.add_argument("--c07-task-receipts", default=None, help="Path to C-07 signed SandboxExecutionReceipt JSON file or directory of JSON files")
    dr_vr.add_argument("--trusted-verifier-pubkey", action="append", default=[], help="Trusted Ed25519 verifier z32 pubkey for --c07-task-receipts (repeatable)")
    dr_vr.add_argument("--expected-c07-task-receipts-blake3", default=None, help="Expected canonical BLAKE3 digest pinning C-07 task receipts (required for pre-R3 historical archives)")
    dr_vr.set_defaults(func=_cmd_drill_verify_receipts)
