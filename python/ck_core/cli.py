# SPDX-License-Identifier: Apache-2.0
"""Unified Common Knowledge CLI (`ck`) entrypoint with consistent `--json` envelope and exit codes."""
from __future__ import annotations
import argparse, contextlib, io, json, sys
from pathlib import Path
from typing import Any, Sequence
from ck_core import __version__
from ck_core.crypto import CryptoContractError
from ck_core.jcs import canonicalize_jcs
from ck_core.proof_pack import VerifyRuntimeError, VerifyValidationError, build_proof_pack, verify_proof_pack, verify_target
from ck_core.spdx import SpdxError, evaluate_spdx
CLI_OUTPUT_SCHEMA_VERSION, EXIT_OK, EXIT_VALIDATION, EXIT_USAGE, EXIT_RUNTIME, _ERR_CODES = "ck-cli-output-v1", 0, 2, 3, 4, {2: "validation_error", 3: "usage_error", 4: "runtime_error"}
class CliUsageError(ValueError): pass
class _StrictCkArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None: raise CliUsageError(message)
format_cli_json_envelope = lambda *, command, exit_code, result=None, error_code=None, error_message=None: {"schema_version": CLI_OUTPUT_SCHEMA_VERSION, "ok": exit_code == EXIT_OK, "command": command, "exit_code": exit_code, "result": (result if result is not None else {}) if exit_code == EXIT_OK else result, "error": None if exit_code == EXIT_OK else {"code": error_code or _ERR_CODES.get(exit_code, "error"), "message": error_message or "command failed"}}
def _emit_env(**kw: Any) -> int: print(canonicalize_jcs(format_cli_json_envelope(**kw)).decode("utf-8")); return int(kw["exit_code"])
def _emit(args: argparse.Namespace, command: str, rc: int, result: Any = None, error: str | None = None) -> int:
    if getattr(args, "json_output", False): return _emit_env(command=command, exit_code=rc, result=result, error_message=error)
    print(json.dumps(result, indent=2, sort_keys=True)) if rc == EXIT_OK else print(f"{'ERROR' if rc >= EXIT_USAGE else 'REJECTED'}: {error or 'command failed'}", file=sys.stderr); return rc
def _run_native(args: argparse.Namespace, command: str, fn: Any) -> int:
    try: return _emit(args, command, EXIT_OK, result=fn())
    except (VerifyValidationError, CryptoContractError) as exc: return _emit(args, command, EXIT_VALIDATION, error=str(exc))
    except (VerifyRuntimeError, OSError) as exc: return _emit(args, command, EXIT_RUNTIME, error=str(exc))
def _cmd_spdx_check(args: argparse.Namespace) -> int:
    try: chosen = evaluate_spdx(args.expression, category=args.category, public_domain_provenance=args.provenance)
    except SpdxError as exc: print(f"REJECTED: {exc}", file=sys.stderr); return EXIT_VALIDATION
    print(json.dumps({"status": "OK", "category": args.category, "expression": args.expression, "chosen_branch": chosen, **({"public_domain_provenance": args.provenance} if args.provenance is not None else {})}, indent=2)); return EXIT_OK
def _cmd_contract_gen(args: argparse.Namespace) -> int:
    from ck_core.contract_gen import main as cg_main; return EXIT_OK if int(cg_main([x for f, v in (("--spec", args.spec), ("--schemas-dir", args.schemas_dir), ("--vectors-dir", args.vectors_dir)) if v for x in (f, v)] + (["--check"] if args.check else []))) == 0 else EXIT_VALIDATION
def _cmd_purity(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve(); sys.path.insert(0, str(repo_root / "ci")) if str(repo_root / "ci") not in sys.path else None; import check_purity
    return int(check_purity.main(["--repo-root", str(repo_root)] + (["--static-only"] if args.static_only else []) + (["--scan-binaries"] if args.scan_binaries else []) + [x for p in args.scan_binary for x in ("--scan-elf", p)] + [x for f, v in (("--artifact-dir", args.artifact_dir), ("--sbom-out", args.sbom_out), ("--validate-sbom", args.validate_sbom)) if v for x in (f, v)]))
_cmd_verify, _cmd_proof_pack_build, _cmd_proof_pack_verify = (lambda a: _run_native(a, "verify", lambda: verify_target(Path(a.target), expected_pubkey=a.pubkey, expected_storage_path=a.storage_path, trust_bundle_path=Path(a.trust_bundle) if a.trust_bundle else None, now_unix_us=a.now_unix_us))), (lambda a: _run_native(a, "proof pack build", lambda: build_proof_pack([Path(p) for p in a.record], Path(a.out), artifact_root=Path(a.artifact_root) if a.artifact_root else None, trust_bundle_path=Path(a.trust_bundle) if a.trust_bundle else None, now_unix_us=a.now_unix_us))), (lambda a: _run_native(a, "proof pack verify", lambda: verify_proof_pack(Path(a.bundle), artifact_root=Path(a.artifact_root) if a.artifact_root else None, trust_bundle_path=Path(a.trust_bundle) if a.trust_bundle else None, expected_root_pubkey=a.expected_root_pubkey, now_unix_us=a.now_unix_us)))
def build_parser(*, strict_usage_exit: bool = False) -> argparse.ArgumentParser:
    p = (_StrictCkArgumentParser if strict_usage_exit else argparse.ArgumentParser)(prog="ck", description="Common Knowledge unified CLI (Apache-2.0)")
    p.add_argument("--version", action="version", version=f"ck {__version__}"); p.add_argument("--json", dest="json_output", action="store_true"); sub = p.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("spdx-check"); sp.add_argument("expression"); sp.add_argument("--category", choices=("first_party", "third_party_code", "dataset_and_base_weights"), default="third_party_code"); sp.add_argument("--provenance", "--pd-provenance", dest="provenance", default=None); sp.set_defaults(func=_cmd_spdx_check)
    pp = sub.add_parser("purity"); pp.add_argument("--repo-root", default="."); pp.add_argument("--static-only", action="store_true"); pp.add_argument("--scan-binaries", action="store_true"); pp.add_argument("--scan-binary", "--scan-elf", dest="scan_binary", action="append", default=[]); pp.add_argument("--artifact-dir", default=None); pp.add_argument("--sbom-out", "--emit-sbom", dest="sbom_out", default=None); pp.add_argument("--validate-sbom", "--check-sbom", dest="validate_sbom", default=None); pp.set_defaults(func=_cmd_purity)
    cg = sub.add_parser("contract-gen"); [cg.add_argument(fl, default=None) for fl in ("--spec", "--schemas-dir", "--vectors-dir")]; cg.add_argument("--check", action="store_true"); cg.set_defaults(func=_cmd_contract_gen)
    vp = sub.add_parser("verify"); vp.add_argument("target"); [vp.add_argument(fl, default=None) for fl in ("--pubkey", "--storage-path", "--trust-bundle")]; vp.add_argument("--now-unix-us", type=int, default=None); vp.set_defaults(func=_cmd_verify, _native_json=True)
    pk_sub = sub.add_parser("proof").add_subparsers(dest="proof_command", required=True).add_parser("pack").add_subparsers(dest="pack_command", required=True)
    pkb = pk_sub.add_parser("build"); pkb.add_argument("--record", action="append", required=True); pkb.add_argument("--out", required=True); [pkb.add_argument(fl, default=None) for fl in ("--artifact-root", "--trust-bundle")]; pkb.add_argument("--now-unix-us", type=int, default=None); pkb.set_defaults(func=_cmd_proof_pack_build, _native_json=True)
    pkv = pk_sub.add_parser("verify"); pkv.add_argument("bundle"); [pkv.add_argument(fl, default=None) for fl in ("--artifact-root", "--trust-bundle")]; pkv.add_argument("--pubkey", "--expected-root-pubkey", dest="expected_root_pubkey", default=None); pkv.add_argument("--now-unix-us", type=int, default=None); pkv.set_defaults(func=_cmd_proof_pack_verify, _native_json=True)
    try:
        import ck_runtime.cli as _rc; _rc.register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_runtime", "ck_runtime.cli"}: raise
    try:
        import ck_diloco.cli as _dc; _dc.register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_diloco", "ck_diloco.cli"}: raise
    try:
        import ck_eval.cli as _ec; _ec.register_subparsers(sub)
    except ModuleNotFoundError as exc:
        if exc.name not in {"ck_eval", "ck_eval.cli"}: raise
    return p
def _strip_json_flag(argv: Sequence[str]) -> tuple[list[str], bool]:
    out, flag, passthrough = [], False, False
    for tok in argv:
        if passthrough: out.append(tok)
        elif tok in {"--", "--eval-cmd"} or tok.startswith("--eval-cmd="): passthrough = True; out.append(tok)
        elif tok == "--json": flag = True
        else: out.append(tok)
    return out, flag
_TWO_W, _SUB_D = frozenset(("lora", "bm25", "eval-sandbox", "eval", "decontaminate", "drill", "spdx-gate", "diloco", "parity")), ("command", "proof_command", "pack_command", "lora_command", "bm25_command", "sandbox_cmd", "eval_cmd", "decontam_cmd", "drill_cmd", "spdx_gate_cmd", "diloco_cmd", "parity_cmd")
def _cmd_label(tokens: Sequence[str], args: argparse.Namespace | None = None) -> str:
    if args is not None and (ks := [str(v) for d in _SUB_D if isinstance(v := vars(args).get(d), str) and v]): return " ".join(ks)
    parts = [t for t in tokens if not t.startswith("-")]; return "ck" if not parts else " ".join(parts[:3 if parts[0] == "proof" else 2 if parts[0] in _TWO_W else 1])
def main(argv: Sequence[str] | None = None) -> int:
    cleaned, wants_json = _strip_json_flag(list(sys.argv[1:] if argv is None else argv)); label = _cmd_label(cleaned)
    try: args = build_parser(strict_usage_exit=wants_json or (bool(cleaned) and cleaned[0] in {"verify", "proof"})).parse_args(cleaned)
    except CliUsageError as exc:
        if wants_json: return _emit_env(command=label, exit_code=EXIT_USAGE, error_code="usage_error", error_message=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr); return EXIT_USAGE
    except SystemExit as exc:
        if wants_json and (not isinstance(exc.code, int) or exc.code != 0): return _emit_env(command=label, exit_code=EXIT_USAGE, error_code="usage_error", error_message="CLI usage error")
        raise
    args.json_output, label = wants_json, _cmd_label(cleaned, args)
    if not wants_json or getattr(args, "_native_json", False): return int(args.func(args))
    out_buf, err_buf = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf): raw_rc = int(args.func(args)); rc = raw_rc if raw_rc in {EXIT_OK, EXIT_VALIDATION, EXIT_USAGE, EXIT_RUNTIME} else (EXIT_RUNTIME if raw_rc == 127 else EXIT_VALIDATION)
    except OSError as exc: return _emit_env(command=label, exit_code=EXIT_RUNTIME, error_code="runtime_error", error_message=str(exc))
    except Exception as exc: return _emit_env(command=label, exit_code=EXIT_VALIDATION, error_code="validation_error", error_message=str(exc))
    raw_out, raw_err, parsed = out_buf.getvalue().strip(), err_buf.getvalue().strip(), None
    if raw_out:
        try: parsed = json.loads(raw_out)
        except json.JSONDecodeError: parsed = {"output": raw_out}
    return _emit_env(command=label, exit_code=rc, result=parsed if rc == EXIT_OK else None, error_message=raw_err or (None if rc == EXIT_OK else (raw_out or f"command exited with code {rc}")))
if __name__ == "__main__": raise SystemExit(main())
