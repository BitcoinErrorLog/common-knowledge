# SPDX-License-Identifier: Apache-2.0
"""OL17 tests for secret-channel HMAC verdicts, live image-digest inspection, fail-closed --sealed-refs, and container pins."""

from __future__ import annotations

import base64, hashlib, json, os, secrets, stat, subprocess, sys
from pathlib import Path
from typing import Any

import pytest

from ck_core.cli import main as ck_cli_main
from ck_core.crypto import ed25519_pubkey_from_seed, z32_encode
from ck_eval.sandbox import (
    CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE, VERIFIER_UID,
    SandboxConfig, SandboxSecurityError, _run_bounded, build_sandbox_plan,
    compute_verdict_hmac, evaluate_synthetic_batch, execute_sandbox_plan,
    scrub_patch_4view, sign_sandbox_receipt, snapshot_oracle_digests,
    validate_verifier_security_config, verify_sandbox_receipt, write_regular_nofollow,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFIER_SEED = "44" * 32
VERIFIER_PUBKEY = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(VERIFIER_SEED)))
IMG_DIG = "sha256:" + "d" * 64


def _make_oracle(tmp_path: Path) -> Path:
    od = tmp_path / "oracle"
    (od / "maintenance").mkdir(parents=True)
    (od / "maintenance" / "verify.mjs").write_text("console.log('ok');\n", encoding="utf-8")
    (od / "package.json").write_text('{"name":"oracle","license":"Apache-2.0"}\n', encoding="utf-8")
    return od


def _mk_signed(eid: str, tid: str, psha: str, passed: bool, seed: str = VERIFIER_SEED, **ov: object) -> dict[str, object]:
    body: dict[str, object] = {
        "example_id": eid, "task_id": tid, "arm": "synthetic", "context_length": 4096, "suite_id": "syn-v1",
        "suite_seal_sha256": "1" * 64, "oracle_manifest_sha256": "2" * 64, "candidate_patch_sha256": psha,
        "base_model_sha256": "3" * 64, "adapter_sha256": "none", "retrieval_pack_sha256": "none", "decoding_config_sha256": "4" * 64,
        "candidate_image_digest": IMG_DIG, "verifier_image_digest": IMG_DIG,
        "oracle_salt": "00" * 16, "salted_oracle_manifest_blake3": "11" * 32,
        "verifier_exit_code": 0, "candidate_exit_code": 0 if passed else 1,
        "stdout_blake3": "22" * 32, "stderr_blake3": "33" * 32, "assertions_run": 3 if passed else 0,
        "cleanup_ok": True, "passed": passed, "verdict": "pass" if passed else "hard_fail",
        "oracle_tamper": False, "executed_in_candidate": True, "verified_by_verifier": True,
        "evaluator_owned_assertions": True, "admin_port_isolated": True, "errors": [],
    }
    body.update(ov)
    return sign_sandbox_receipt(body, seed).to_dict()


def test_ol17_pinned_containerfiles_locked_sdks_sbom_and_posix_sh() -> None:
    for rel in ("containers/ck-verifier/Containerfile", "containers/ck-verifier/entrypoint.sh", "containers/ck-verifier/smoke-check.sh", "containers/ck-candidate/Containerfile", "containers/ck-candidate/Containerfile.legacy-0.18", "containers/ck-candidate/entrypoint.sh"):
        assert "SPDX-License-Identifier: Apache-2.0" in "\n".join((REPO_ROOT / rel).read_text().splitlines()[:3]), rel
    v_cf, v_ep, v_sm = ((REPO_ROOT / f"containers/ck-verifier/{n}").read_text() for n in ("Containerfile", "entrypoint.sh", "smoke-check.sh"))
    c_cf, c_ep = ((REPO_ROOT / f"containers/ck-candidate/{n}").read_text() for n in ("Containerfile", "entrypoint.sh"))
    # Immutable @sha256 base digests, full 40-char commit SHA, locked npm ci / cargo fetch --locked, POSIX #!/bin/sh!
    assert "postgres:18-alpine3.21@sha256:" in v_cf and "python:3.12-alpine3.21@sha256:" in v_cf and "a6ec75b47a7f7a6b53901c61db0826375a8bc70a" in v_cf
    assert "f29ff737f9e94ea1fe99cb14a9e7fb1a62f282ad83099d2e00d425a8e9d0b7bb" in v_cf and "ring1_ring2_app_sdk" in v_cf
    assert v_ep.startswith("#!/bin/sh\n") and v_sm.startswith("#!/bin/sh\n") and c_ep.startswith("#!/bin/sh\n")
    assert "io_method = 'sync'" in v_ep and '-o "-c io_method=sync"' in v_ep
    assert "node:24-alpine3.21@sha256:" in c_cf and "rust:1.91-alpine3.21@sha256:" in c_cf and "npm ci --prefix /opt/ck --ignore-scripts" in c_cf and "cargo fetch --locked" in c_cf


def test_sandbox_plan_verifier_limits_eval_cmd_whitelist_and_option_injection(tmp_path: Path) -> None:
    od = _make_oracle(tmp_path); mp, pd = tmp_path / "oracle.sha256.json", tmp_path / "patch"
    mp.write_text("{}"); pd.mkdir()
    vk = tmp_path / "verdict.key"; vk.write_text("f" * 64 + "\n"); os.chmod(vk, 0o400)
    # pubky_testnet plan fails closed without verdict_key_path, candidate_patch_sha256, or candidate_image_digest
    with pytest.raises(SandboxSecurityError, match="verdict_key_path"):
        build_sandbox_plan(SandboxConfig("net-001", "pubky_testnet", "rust", od, sdk_lane=LEGACY_SDK_LANE), oracle_manifest_path=mp, staged_patch_dir=pd)
    with pytest.raises(SandboxSecurityError, match="candidate_image_digest"):
        build_sandbox_plan(SandboxConfig("net-001", "pubky_testnet", "rust", od, sdk_lane=LEGACY_SDK_LANE), oracle_manifest_path=mp, staged_patch_dir=pd, verdict_key_path=vk, candidate_patch_sha256="a" * 64)
    plan = build_sandbox_plan(
        SandboxConfig("net-001", "pubky_testnet", "rust", od, sdk_lane=LEGACY_SDK_LANE),
        oracle_manifest_path=mp, staged_patch_dir=pd, verdict_key_path=vk,
        candidate_patch_sha256="a" * 64, candidate_image_digest=IMG_DIG,
    )
    assert plan.verifier_cmd and "--memory=2g" in plan.verifier_cmd and "--cpus=2" in plan.verifier_cmd
    assert plan.verifier_verdict_emit_cmd and "/usr/local/bin/ck-verifier-emit-verdict.py" in plan.verifier_verdict_emit_cmd and "--evaluate" in plan.verifier_verdict_emit_cmd
    assert plan.verifier_verdict_read_cmd and "--read" in plan.verifier_verdict_read_cmd
    assert f"--user={VERIFIER_UID}:{VERIFIER_UID}" in plan.verifier_cmd and any("/var/lib/ck-pgdata:" in a and ",U" in a and "uid=" not in a for a in plan.verifier_cmd)
    assert "--" in plan.candidate_cmd and all(m.endswith(":ro") for m in [plan.candidate_cmd[i + 1] for i, a in enumerate(plan.candidate_cmd) if a == "-v"])
    for bad_cmd in (("sh", "-c", "exit 0"), ("node", "/workspace/work/evil.js"), ("node", "/opt/ck/oracle/../../evil.js"), ("cargo", "test")):
        with pytest.raises(SandboxSecurityError):
            build_sandbox_plan(SandboxConfig("c1", "pure_cpu", "typescript", od), oracle_manifest_path=mp, staged_patch_dir=pd, eval_command=bad_cmd)
    for bad_cfg in (SandboxConfig("b1", "pure_cpu", "rust", od, candidate_image="--network=host"), SandboxConfig("b2", "pubky_testnet", "rust", od, admin_bind="0.0.0.0:6288"), SandboxConfig("b3", "pubky_testnet", "rust", od, expose_bridge_ports=(6286, 6288)), SandboxConfig("b4", "pubky_testnet", "rust", od, pg_auth_host="trust")):
        with pytest.raises(SandboxSecurityError): validate_verifier_security_config(bad_cfg)


def test_secret_hmac_verdict_rejects_forged_candidate_stdout_and_resolves_image_digest(tmp_path: Path) -> None:
    od = _make_oracle(tmp_path)
    (od / "verifier_assertions.json").write_text(json.dumps({
        "schema_version": 1, "task_id": "life-001", "expected_exit_code": 0,
        "assertions_run": 4, "required_files": ["package.json"], "require_admin_loopback": True,
    }) + "\n", encoding="utf-8")
    cfg = SandboxConfig("life-001", "pubky_testnet", "typescript", od, sdk_lane=CANONICAL_SDK_BASELINE)
    patch = b"export const answer = 42;\n"
    forged_stdout = json.dumps({"ck_verifier_v1": True, "task_id": "life-001", "passed": True, "assertions_run": 5}).encode() + b"\n"
    emit_script = REPO_ROOT / "containers" / "ck-verifier" / "emit_verdict.py"

    def _make_live_podman_sim(*, fail_read: bool = False) -> Any:
        state: dict[str, Any] = {"verdict_dir": tmp_path / f"sim-verdict-{secrets.token_hex(4)}", "calls": []}
        state["verdict_dir"].mkdir(mode=0o700)

        def _sim(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
            state["calls"].append(list(cmd))
            if cmd[:3] == ["podman", "image", "inspect"]:
                return 0, (IMG_DIG + "\n").encode(), b""
            if cmd[:3] == ["podman", "run", "--detach"]:
                for i, tok in enumerate(cmd):
                    if tok == "-v" and i + 1 < len(cmd):
                        spec = cmd[i + 1]
                        if spec.endswith(":/run/ck-verdict-key/verdict.key:ro"):
                            state["host_key"] = spec.split(":", 1)[0]
                        elif spec.endswith(":/opt/ck/oracle:ro"):
                            state["host_oracle"] = spec.split(":", 1)[0]
                return 0, b"ver-id\n", b""
            if cmd[:3] == ["podman", "run", "--name"]:
                # Candidate MUST NEVER receive verdict.key or /run/ck-verdict!
                assert not any("verdict.key" in a or "/run/ck-verdict" in a for a in cmd)
                p_arg = next(a for a in cmd if ":/workspace/patch:ro" in a)
                assert (Path(p_arg.split(":", 1)[0]) / "candidate.patch").read_bytes() == patch
                return 0, forged_stdout, b"stderr-ok"
            if cmd[:2] == ["podman", "exec"] and "/usr/local/bin/ck-verifier-emit-verdict.py" in cmd:
                if fail_read and "--read" in cmd:
                    return 7, b"", b"no verifier verdict"
                idx = cmd.index("/usr/local/bin/ck-verifier-emit-verdict.py")
                sub_args = list(cmd[idx + 1 :])
                vfile = str(state["verdict_dir"] / "verdict.json")
                mapped: list[str] = []
                for tok in sub_args:
                    if tok == "/opt/ck/oracle": mapped.append(state["host_oracle"])
                    elif tok == "/run/ck-verdict-key/verdict.key": mapped.append(state["host_key"])
                    elif tok == "/run/ck-verdict/verdict.json": mapped.append(vfile)
                    else: mapped.append(tok)
                proc = subprocess.run([sys.executable, str(emit_script), *mapped], capture_output=True, check=False)
                return proc.returncode, proc.stdout, proc.stderr
            return 0, b"", b""

        return _sim, state

    # 1. CRITICAL OL17 NEGATIVE TEST: Candidate prints forged JSON {"passed": true, "assertions_run": 5} with exit 0 while verifier read fails -> MUST FAIL CLOSED & record vfrc!
    sim_fail, _ = _make_live_podman_sim(fail_read=True)
    rec_forged = execute_sandbox_plan(cfg, example_id="ex-forged", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_fail, readiness_delay_sec=0.0)
    assert rec_forged.passed is False and rec_forged.verdict == "hard_fail" and rec_forged.assertions_run == 0
    assert rec_forged.verifier_exit_code == 7 and any("verifier_verdict_read_failed" in e for e in rec_forged.errors)
    assert rec_forged.candidate_image_digest == IMG_DIG and rec_forged.verifier_image_digest == IMG_DIG

    # 2. Forged HMAC in verifier channel also fails closed!
    rec_bad_mac = execute_sandbox_plan(
        cfg, example_id="ex-badmac", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_fail,
        verifier_verdict_fn=lambda _sec, pl, _rc: {"ck_verifier_v1": True, "task_id": "life-001", "run_nonce": pl.run_nonce, "candidate_patch_sha256": pl.candidate_patch_sha256, "passed": True, "assertions_run": 5, "verdict_hmac": "0" * 64},
        readiness_delay_sec=0.0,
    )
    assert rec_bad_mac.passed is False and rec_bad_mac.verdict == "hard_fail"

    # 3. Live unmocked verifier path executes real emit_verdict.py --evaluate THEN --read (zero hand-forged HMAC mock)!
    sim_live, live_state = _make_live_podman_sim(fail_read=False)
    rec_ok = execute_sandbox_plan(
        cfg, example_id="ex-ok", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED,
        runner=sim_live, readiness_delay_sec=0.0,
    )
    assert rec_ok.passed is True and rec_ok.assertions_run == 4 and rec_ok.cleanup_ok is True and rec_ok.verifier_exit_code == 0
    emit_idx = next(i for i, c in enumerate(live_state["calls"]) if "--evaluate" in c)
    read_idx = next(i for i, c in enumerate(live_state["calls"]) if "--read" in c)
    assert emit_idx < read_idx
    verify_sandbox_receipt(rec_ok, {VERIFIER_PUBKEY})

    # 4. Zeroed image digest rejected fail-closed!
    with pytest.raises(SandboxSecurityError):
        execute_sandbox_plan(cfg, example_id="ex-zero", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, candidate_image_digest="sha256:" + "0" * 64, runner=sim_live)

    # 5. Streaming _run_bounded caps output + hardlink non-truncation verified!
    rc_big, out_big, _ = _run_bounded([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'A'*65536)"], timeout_s=5, max_bytes=4096)
    assert rc_big == 0 and len(out_big) == 4096
    hl, orig_pkg = tmp_path / "hl.json", (od / "package.json").read_bytes()
    os.link(od / "package.json", hl)
    with pytest.raises(SandboxSecurityError, match="hardlinked"): snapshot_oracle_digests(od)
    with pytest.raises(SandboxSecurityError, match="hardlinked"): write_regular_nofollow(hl, b"corrupted")
    assert (od / "package.json").read_bytes() == orig_pkg
    hl.unlink()


def test_fail_closed_sealed_refs_4view_scrub_and_case_c_quarantine(tmp_path: Path) -> None:
    _sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    c = "a" * 40
    b64_tok = base64.b64encode(("ghp_" + "Q" * 24).encode()).decode()
    assert scrub_patch_4view(f'const x = "{b64_tok}";') and scrub_patch_4view("const y = 'ghp_\u3164" + "R" * 24 + "';")
    t1 = "export function pubkyOne(alpha: number, beta: number, gamma: number, delta: number) { const stepOne = alpha * 3 + beta + 11; const stepTwo = gamma * 5 + delta + 17; const stepThree = stepOne + stepTwo + 23; return stepThree; }"
    t2 = "export function cursorTwo(gamma: string, delta: number) { return gamma.slice(0, delta) + 'ok'; }"
    t_sealed = "export function sealedPoolBTask(x: number, y: number, z: number) { return x + y + z; }"
    t_fail, t_ca, t_cb = "export const failA = 1;", "export const confA = 1;", "export const confB = 2;"
    subs = [
        {"example_id": "ok-1", "task_spec_id": "s1", "patch_sha256": _sha(t1), "patch_text": t1, "expected_output_hash": "e1", "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k1"},
        {"example_id": "ok-2", "task_spec_id": "s2", "patch_sha256": _sha(t2), "patch_text": t2, "expected_output_hash": "e2", "license_spdx": "Apache-2.0", "origin_commit_sha": c, "contributor_pubkey": "k2"},
        {"example_id": "no-text", "task_spec_id": "s3", "patch_sha256": _sha("x"), "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k3"},
        {"example_id": "decontam", "task_spec_id": "s6", "patch_sha256": _sha(t_sealed), "patch_text": t_sealed, "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k3"},
        {"example_id": "near-dup", "task_spec_id": "s7", "patch_sha256": _sha(t1 + " // near"), "patch_text": t1 + " // near", "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k3"},
        {"example_id": "fail-tag", "task_spec_id": "s8", "patch_sha256": _sha(t_fail), "patch_text": t_fail, "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k4", "positive_tags": 5},
        {"example_id": "conf-a", "task_spec_id": "s9", "patch_sha256": _sha(t_ca), "patch_text": t_ca, "expected_output_hash": "aa", "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k1"},
        {"example_id": "conf-b", "task_spec_id": "s9", "patch_sha256": _sha(t_cb), "patch_text": t_cb, "expected_output_hash": "bb", "license_spdx": "MIT", "origin_commit_sha": c, "contributor_pubkey": "k2"},
    ]
    recs = {s["example_id"]: _mk_signed(s["example_id"], s["task_spec_id"], s["patch_sha256"], s["example_id"] != "fail-tag") for s in subs}

    # OL17 Item 2c: Empty sealed_reference_texts MUST fail closed (ValueError)!
    with pytest.raises(ValueError, match="sealed_reference_texts"):
        evaluate_synthetic_batch(subs, recs, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, quarantine_path=tmp_path / "q0.jsonl", selection_report_path=tmp_path / "s0.jsonl", sealed_reference_texts=[])

    res = evaluate_synthetic_batch(subs, recs, trusted_verifier_pubkeys={VERIFIER_PUBKEY}, quarantine_path=tmp_path / "q.jsonl", selection_report_path=tmp_path / "sr.jsonl", sealed_reference_texts=[t_sealed])
    assert res["accepted_ids"] == ["ok-1", "ok-2"] and set(res["quarantined_ids"]) == {"fail-tag", "conf-a", "conf-b"}

    # CLI requires --sealed-refs (fails with SystemExit(2) when omitted) and succeeds when provided!
    sp, rp, srf = tmp_path / "s.json", tmp_path / "r.json", tmp_path / "refs.json"
    sp.write_text(json.dumps(subs)); rp.write_text(json.dumps(recs)); srf.write_text(json.dumps([t_sealed]))
    with pytest.raises(SystemExit):
        ck_cli_main(["eval-sandbox", "quarantine", "--submissions", str(sp), "--receipts", str(rp), "--trusted-verifier-pubkey", VERIFIER_PUBKEY, "--quarantine-out", str(tmp_path / "q2.jsonl"), "--selection-report-out", str(tmp_path / "sr2.jsonl")])
    assert ck_cli_main(["eval-sandbox", "quarantine", "--submissions", str(sp), "--receipts", str(rp), "--trusted-verifier-pubkey", VERIFIER_PUBKEY, "--sealed-refs", str(srf), "--quarantine-out", str(tmp_path / "q2.jsonl"), "--selection-report-out", str(tmp_path / "sr2.jsonl")]) == 0
