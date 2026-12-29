# SPDX-License-Identifier: Apache-2.0
"""Workstream C3 unit + negative/tamper tests: ck-verifier HMAC channel & pure_cpu oracle, unified qwen3-ck-v1.jinja, canonical SCRUB-01..08, merge.py single-thread BLAS guard, and Track C C-01..C-07 receipt chain binding."""

from __future__ import annotations

import copy, hashlib, importlib.util, json, os, secrets, subprocess, sys, time
from pathlib import Path
from typing import Any

import pytest

from ck_core.cli import main as ck_cli_main
from ck_core.crypto import ed25519_pubkey_from_seed, z32_encode
from ck_eval import benchmark, decontaminate, sandbox
from ck_eval.drill import (
    DEFAULT_MAX_DRILL_AGE_SECONDS, REQUIRED_GATES, bind_drill_receipts,
    build_signed_host_isolation_attestation, compute_c01_receipt_blake3,
    compute_host_isolation_attestation_blake3, verify_drill_receipts, verify_drill_report,
)
from ck_eval.sandbox import (
    CANONICAL_SDK_BASELINE, MAX_VERDICT_JSON_BYTES, VERDICT_FILE_CONTAINER_PATH,
    VERDICT_KEY_CONTAINER_PATH, VERDICT_TMPFS_MOUNT, SandboxConfig, SandboxSecurityError,
    _run_bounded_ex, build_sandbox_plan, compute_verdict_hmac, evaluate_pure_cpu_host_oracle,
    evaluate_synthetic_batch, execute_sandbox_plan, read_verdict_file_nofollow,
    sign_sandbox_receipt, verify_authenticated_verdict, verify_sandbox_receipt,
    write_verdict_atomic_nofollow,
)
from ck_runtime import chat_template, lora, merge, scrub as canonical_scrub, serve
from ck_runtime.chat_template import (
    QWEN3_CK_V1_TEMPLATE_PATH, QWEN3_CK_V1_TEMPLATE_SHA256, ChatTemplateIntegrityError,
    _render_qwen3_ck_v1_pure_python, load_qwen3_ck_v1_template, render_qwen3_ck_v1_messages,
)
from ck_runtime.merge import (
    SINGLE_THREAD_BLAS_ENV_VARS, MergeConfigError, deterministic_single_thread_blas,
    enforce_single_thread_blas, merge_adapters, verify_single_thread_blas,
)
from ck_runtime.tensor_io import matrix_to_tensor, write_safetensors

REPO_ROOT = Path(__file__).resolve().parents[1]
EMIT_VERDICT_SCRIPT = REPO_ROOT / "containers" / "ck-verifier" / "emit_verdict.py"
CANDIDATE_ENTRYPOINT = REPO_ROOT / "containers" / "ck-candidate" / "entrypoint.sh"
VERIFIER_SEED = "99" * 32
VERIFIER_PUBKEY = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(VERIFIER_SEED)))
IMG_DIG = "sha256:" + "d" * 64


def _make_oracle(base: Path, *, pure_cpu_spec: dict[str, Any] | None = None) -> Path:
    od = base / "oracle"
    od.mkdir(parents=True, exist_ok=True)
    (od / "package.json").write_text('{"name":"oracle","version":"0.20.0"}\n', encoding="utf-8")
    if pure_cpu_spec is not None:
        (od / "pure_cpu_oracle.json").write_text(json.dumps(pure_cpu_spec) + "\n", encoding="utf-8")
    return od


# ---------------------------------------------------------------------------
# Closure 1: ck-verifier HMAC /run/ck-verdict/verdict.json & host pure_cpu oracle
# ---------------------------------------------------------------------------


def test_ck_verifier_emit_verdict_hmac_channel_and_tamper_rejection(tmp_path: Path) -> None:
    key_dir, verdict_dir = tmp_path / "verdict-key", tmp_path / "ck-verdict"
    key_dir.mkdir(mode=0o700); verdict_dir.mkdir(mode=0o700)
    secret_hex, run_nonce = secrets.token_hex(32), secrets.token_hex(32)
    key_file, out_file = key_dir / "verdict.key", verdict_dir / "verdict.json"
    key_file.write_text(secret_hex + "\n", encoding="utf-8"); os.chmod(key_file, 0o400)
    patch_sha = hashlib.sha256(b"export const value = 123;\n").hexdigest()

    proc = subprocess.run(
        [sys.executable, str(EMIT_VERDICT_SCRIPT), "--key-file", str(key_file), "--out-file", str(out_file),
         "--task-id", "ck-v1-hmac", "--run-nonce", run_nonce, "--candidate-digest", patch_sha, "--passed", "true", "--assertions-run", "6"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert secret_hex not in proc.stdout and secret_hex not in proc.stderr
    assert out_file.is_file() and not out_file.is_symlink() and (os.stat(out_file).st_mode & 0o777) == 0o600
    assert list(verdict_dir.iterdir()) == [out_file]

    read_proc = subprocess.run([sys.executable, str(EMIT_VERDICT_SCRIPT), "--read", "--out-file", str(out_file)], capture_output=True, check=False)
    assert read_proc.returncode == 0 and read_proc.stdout == read_verdict_file_nofollow(out_file)

    def _ver(v: Any, *, nonce: str = run_nonce, dig: str = patch_sha, root: Path | None = None) -> tuple[bool, int, str | None]:
        return verify_authenticated_verdict(v, "ck-v1-hmac", secret_hex, expected_run_nonce=nonce, expected_candidate_patch_sha256=dig, root_dir=root)

    assert _ver(out_file, root=verdict_dir) == (True, 6, None)
    assert _ver(read_proc.stdout) == (True, 6, None)

    parsed = json.loads(read_proc.stdout.decode("utf-8"))
    forged = {**parsed, "verdict_hmac": ("1" if parsed["verdict_hmac"][0] == "0" else "0") + parsed["verdict_hmac"][1:]}
    assert _ver(forged) == (False, 0, "forged_verdict_hmac")
    assert _ver(parsed, nonce="a" * 64) == (False, 0, "replayed_verdict_nonce")
    assert _ver(parsed, dig="b" * 64) == (False, 0, "mismatched_verdict_candidate_digest")
    assert _ver({**parsed, "extra": 1}) == (False, 0, "invalid_verifier_verdict_schema")
    assert _ver(b" " * (MAX_VERDICT_JSON_BYTES + 1)) == (False, 0, "oversized_verifier_verdict")

    sym_verdict = verdict_dir / "sym.json"
    sym_verdict.symlink_to(out_file)
    with pytest.raises(SandboxSecurityError, match=r"symlink|symbolic link"):
        read_verdict_file_nofollow(sym_verdict)
    assert _ver(sym_verdict) == (False, 0, "unsafe_verifier_verdict_file")
    with pytest.raises(SandboxSecurityError, match="non-regular/hardlinked"):
        write_verdict_atomic_nofollow(parsed, sym_verdict)
    assert subprocess.run([sys.executable, str(EMIT_VERDICT_SCRIPT), "--read", "--out-file", str(sym_verdict)], capture_output=True, check=False).returncode != 0

    sym_key = key_dir / "sym.key"; sym_key.symlink_to(key_file)
    assert subprocess.run(
        [sys.executable, str(EMIT_VERDICT_SCRIPT), "--key-file", str(sym_key), "--out-file", str(verdict_dir / "v2.json"),
         "--task-id", "ck-v1-hmac", "--run-nonce", run_nonce, "--candidate-digest", patch_sha, "--passed", "true", "--assertions-run", "1"],
        capture_output=True, check=False,
    ).returncode != 0

    hl_verdict = verdict_dir / "hl.json"; os.link(out_file, hl_verdict)
    with pytest.raises(SandboxSecurityError, match="hardlinked"):
        read_verdict_file_nofollow(hl_verdict)
    hl_verdict.unlink()


def test_ck_candidate_strict_isolation_from_verdict_key_and_dir(tmp_path: Path) -> None:
    od = _make_oracle(tmp_path)
    mp, pd = tmp_path / "oracle.sha256.json", tmp_path / "patch"
    mp.write_text("{}", encoding="utf-8"); pd.mkdir()
    vk = tmp_path / "verdict.key"
    secret_hex = secrets.token_hex(32)
    vk.write_text(secret_hex + "\n", encoding="utf-8")
    os.chmod(vk, 0o400)

    plan = build_sandbox_plan(
        SandboxConfig("iso-check-1", "pubky_testnet", "typescript", od, sdk_lane=CANONICAL_SDK_BASELINE),
        oracle_manifest_path=mp, staged_patch_dir=pd, verdict_key_path=vk,
        candidate_patch_sha256="c" * 64, candidate_image_digest=IMG_DIG,
    )
    assert plan.verifier_cmd is not None and plan.verifier_verdict_emit_cmd is not None and plan.verifier_verdict_read_cmd is not None
    ver_joined = " ".join(plan.verifier_cmd)
    cand_joined = " ".join(plan.candidate_cmd)

    # Secret bytes MUST NEVER appear in argv or env of either container!
    assert secret_hex not in ver_joined and secret_hex not in cand_joined
    # Verifier has /run/ck-verdict tmpfs (mode=0700,U) and read-only /run/ck-verdict-key/verdict.key
    assert VERDICT_TMPFS_MOUNT in plan.verifier_cmd
    assert f"{vk.resolve()}:{VERDICT_KEY_CONTAINER_PATH}:ro" in plan.verifier_cmd
    assert f"CK_VERDICT_KEY_FILE={VERDICT_KEY_CONTAINER_PATH}" in plan.verifier_cmd
    assert f"CK_VERDICT_FILE={VERDICT_FILE_CONTAINER_PATH}" in plan.verifier_cmd
    assert "--evaluate" in plan.verifier_verdict_emit_cmd and "--read" in plan.verifier_verdict_read_cmd

    # Candidate MUST have ZERO references to verdict.key, /run/ck-verdict, or verdict env vars
    for forbidden in ("verdict.key", "/run/ck-verdict", "/run/ck-verdict-key", "CK_VERDICT_KEY_FILE", "CK_VERDICT_FILE", "CK_RUN_NONCE", "ck-verifier-emit-verdict"):
        assert forbidden not in cand_joined

    # Candidate entrypoint itself fails closed when CK_VERDICT_KEY_FILE is injected
    ent_src = CANDIDATE_ENTRYPOINT.read_text(encoding="utf-8")
    assert "CK_VERDICT_KEY_FILE" in ent_src and "/run/ck-verdict" in ent_src

    # Verifier entrypoint & smoke-check unconditionally require VERDICT_KEY_FILE (no optional if -n bypass)
    v_ep = (REPO_ROOT / "containers" / "ck-verifier" / "entrypoint.sh").read_text(encoding="utf-8")
    v_sm = (REPO_ROOT / "containers" / "ck-verifier" / "smoke-check.sh").read_text(encoding="utf-8")
    assert 'if [ -n "${CK_VERDICT_KEY_FILE:-}" ]' not in v_ep and 'VERDICT_KEY_FILE="${CK_VERDICT_KEY_FILE:-/run/ck-verdict-key/verdict.key}"' in v_ep
    assert 'if [ -n "${CK_VERDICT_KEY_FILE:-}" ]' not in v_sm and 'VERDICT_KEY_FILE="${CK_VERDICT_KEY_FILE:-/run/ck-verdict-key/verdict.key}"' in v_sm


def test_pure_cpu_host_deterministic_oracle_pass_fail_and_fail_closed(tmp_path: Path) -> None:
    patch, cand_out = b"export function solve(n: number) { return n * 2; }\n", b"PURE_CPU_RESULT=84\n"
    out_sha = hashlib.sha256(cand_out).hexdigest()

    def _mk_runner(out_b: bytes, *, check_iso: bool = False) -> Any:
        def _r(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
            if cmd[:3] == ["podman", "image", "inspect"]: return 0, (IMG_DIG + "\n").encode(), b""
            if cmd[:3] == ["podman", "run", "--name"]:
                if check_iso: assert not any("verdict.key" in a or "/run/ck-verdict" in a for a in cmd)
                return 0, out_b, b""
            return 0, b"", b""
        return _r

    od_spec = _make_oracle(tmp_path / "spec_pass", pure_cpu_spec={
        "schema_version": 1, "task_id": "cpu-oracle-1", "expected_exit_code": 0, "assertions_run": 4,
        "required_stdout_lines": ["PURE_CPU_RESULT=84"], "expected_stdout_sha256": out_sha, "forbidden_stderr_substrings": ["FATAL"],
    })
    cfg_spec = SandboxConfig("cpu-oracle-1", "pure_cpu", "typescript", od_spec, sdk_lane=CANONICAL_SDK_BASELINE)
    rec_pass = execute_sandbox_plan(cfg_spec, example_id="cpu-ex-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(cand_out, check_iso=True))
    assert rec_pass.passed is True and rec_pass.verdict == "pass" and rec_pass.assertions_run == 4
    verify_sandbox_receipt(rec_pass, {VERIFIER_PUBKEY})

    rec_fail = execute_sandbox_plan(cfg_spec, example_id="cpu-ex-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(b"WRONG_OUTPUT\n"))
    assert rec_fail.passed is False and rec_fail.verdict == "hard_fail"

    od_fn = _make_oracle(tmp_path / "fn_case")
    cfg_fn = SandboxConfig("cpu-oracle-fn", "pure_cpu", "typescript", od_fn, sdk_lane=CANONICAL_SDK_BASELINE)
    rec_fn_ok = execute_sandbox_plan(
        cfg_fn, example_id="cpu-fn-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(cand_out),
        pure_cpu_oracle_fn=lambda _od, _pre, p, rc, out, _err: (rc == 0 and b"solve" in p and out == cand_out, 3),
    )
    assert rec_fn_ok.passed is True and rec_fn_ok.assertions_run == 3
    verify_sandbox_receipt(rec_fn_ok, {VERIFIER_PUBKEY})

    rec_fn_bad = execute_sandbox_plan(
        cfg_fn, example_id="cpu-fn-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(cand_out),
        pure_cpu_oracle_fn=lambda _od, _pre, _p, _rc, _out, _err: (False, 3),
    )
    assert rec_fn_bad.passed is False and rec_fn_bad.verdict == "hard_fail" and rec_fn_bad.assertions_run == 3

    rec_missing = execute_sandbox_plan(
        cfg_fn, example_id="cpu-missing", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED,
        runner=_mk_runner(b'{"ck_verifier_v1":true,"passed":true,"assertions_run":9}\n'),
    )
    assert rec_missing.passed is False and rec_missing.verdict == "hard_fail" and rec_missing.assertions_run == 0
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_fn, task_id="cpu-oracle-fn", cand_rc=0, stdout_bytes=b"", stderr_bytes=b"") is None
    with pytest.raises(SandboxSecurityError, match="task_id"):
        evaluate_pure_cpu_host_oracle(oracle_dir=od_spec, task_id="wrong-task", cand_rc=0, stdout_bytes=cand_out, stderr_bytes=b"")


# ---------------------------------------------------------------------------
# Closure 2: Unified qwen3-ck-v1.jinja template & SHA-256 parity
# ---------------------------------------------------------------------------


def test_unified_qwen3_ck_v1_chat_template_sha256_and_render_parity(tmp_path: Path) -> None:
    on_disk_bytes = QWEN3_CK_V1_TEMPLATE_PATH.read_bytes()
    on_disk_sha = hashlib.sha256(on_disk_bytes).hexdigest()
    assert on_disk_sha == QWEN3_CK_V1_TEMPLATE_SHA256
    assert serve.PINNED_QWEN3_TEMPLATE_SHA256 == QWEN3_CK_V1_TEMPLATE_SHA256
    assert lora.QWEN3_CHAT_TEMPLATE_SHA256 == QWEN3_CK_V1_TEMPLATE_SHA256
    assert serve.PINNED_QWEN3_CHAT_TEMPLATE == lora.PINNED_QWEN3_CHAT_TEMPLATE == on_disk_bytes.decode("utf-8")

    # Tampered template file & symlink rejected fail-closed
    bad_tpl = tmp_path / "tampered.jinja"
    bad_tpl.write_bytes(on_disk_bytes + b" ")
    with pytest.raises(ChatTemplateIntegrityError, match="SHA-256 mismatch"):
        load_qwen3_ck_v1_template(bad_tpl)

    sym_tpl = tmp_path / "sym.jinja"
    sym_tpl.symlink_to(QWEN3_CK_V1_TEMPLATE_PATH)
    with pytest.raises(ChatTemplateIntegrityError):
        load_qwen3_ck_v1_template(sym_tpl)

    # Render parity across message variants (and bit-exact Jinja2 vs pure-Python parity when jinja2 is installed)
    cases = [
        [{"role": "user", "content": "Explain PKARR."}],
        [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}],
        [
            {"role": "user", "content": "Check file"},
            {"role": "assistant", "content": "<think>plan</think>\nCalling tool", "tool_calls": [{"function": {"name": "read", "arguments": {"path": "a.py"}}}]},
            {"role": "tool", "content": "print(1)"},
            {"role": "assistant", "content": "Done."},
        ],
    ]
    for msgs in cases:
        for add_gen in (False, True):
            rendered = render_qwen3_ck_v1_messages(msgs, add_generation_prompt=add_gen)
            pure_py = _render_qwen3_ck_v1_pure_python(msgs, add_generation_prompt=add_gen)
            assert rendered == pure_py
            assert rendered.startswith("<|im_start|>")
            if add_gen:
                assert rendered.endswith("<|im_start|>assistant\n")

    # Verify serve.py and lora.py source do not embed inline template literals
    assert "{%- if tools %}" not in (REPO_ROOT / "python" / "ck_runtime" / "serve.py").read_text(encoding="utf-8")
    assert "{%- if tools %}" not in (REPO_ROOT / "python" / "ck_runtime" / "lora.py").read_text(encoding="utf-8")


def test_single_canonical_scrub_01_through_08_across_all_callers() -> None:
    assert decontaminate.CANONICAL_SCRUB_ENGINE is canonical_scrub.scrub_text
    assert sandbox.CANONICAL_SCRUB_ENGINE is canonical_scrub.scrub_text
    assert decontaminate.get_bip39_word_to_idx() == canonical_scrub.load_bip39_word_index()
    assert decontaminate.is_default_ignorable is canonical_scrub.is_default_ignorable_unicode_16
    assert decontaminate.is_default_ignorable(0x3164) is True

    # Guard: neither decontaminate.py nor sandbox.py carries duplicate SCRUB tables
    decont_src = (REPO_ROOT / "python" / "ck_eval" / "decontaminate.py").read_text(encoding="utf-8")
    sandbox_src = (REPO_ROOT / "python" / "ck_eval" / "sandbox.py").read_text(encoding="utf-8")
    assert "_BIP39_ZLIB_B85" not in decont_src
    assert "_SCRUB_REJECT_PATTERNS" not in sandbox_src
    assert "_DEFAULT_IGNORABLE_RANGES" not in sandbox_src

    # Verify SCRUB-01..08 fire identically across ck_runtime.scrub, ck_eval.decontaminate, and ck_eval.sandbox
    bip39_12 = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
    vectors: list[tuple[str, str]] = [
        ("SCRUB-01", bip39_12),
        ("SCRUB-02", "X-Admin-Password: supersecretadminvalue"),
        ("SCRUB-03", "ghp_" + "Z" * 24),
        ("SCRUB-04", "reach me at alice.smith@acme-corp.invalid"),
        ("SCRUB-05", "file:///Users/alice/secret/project"),
        ("SCRUB-06", "token = 'ghp_\u3164" + "K" * 24 + "'"),
        ("SCRUB-07", "SPDX-License-Identifier: GPL-3.0-only"),
    ]
    for rule_id, text in vectors:
        r_can = {f.rule_id for f in canonical_scrub.scrub_text(text)[0]}
        r_dec = {f.rule_id for f in decontaminate.scrub_text(text)}
        r_sbx = {tag.split(":", 1)[0] for tag in sandbox.scrub_patch_4view(text)}
        assert rule_id in r_can, f"canonical missing {rule_id}: {r_can}"
        assert r_can == r_dec == r_sbx, f"caller drift for {rule_id}: {r_can} vs {r_dec} vs {r_sbx}"

    # SCRUB-08 (unsalted private oracle answer digest leakage)
    priv = "secret-oracle-canary-value-9988"
    priv_digest = hashlib.sha256(priv.encode("utf-8")).hexdigest()
    assert any(f.rule_id == "SCRUB-08" for f in canonical_scrub.scrub_text(priv_digest, private_oracle_answers=[priv])[0])
    assert any(f.rule_id == "SCRUB-08" for f in decontaminate.scrub_text(priv_digest, private_oracle_answers=[priv]))
    assert "SCRUB-08" in {t.split(":", 1)[0] for t in sandbox.scrub_patch_4view(priv_digest, private_answers=[priv])}


def test_merge_single_thread_blas_guard_env_preimport_and_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify current env is clamped and passes
    status = enforce_single_thread_blas()
    assert status["env"] == {k: "1" for k in SINGLE_THREAD_BLAS_ENV_VARS}
    verify_single_thread_blas()

    # 2. Mutating any of the 5 BLAS env vars fails verify_single_thread_blas closed
    for var in SINGLE_THREAD_BLAS_ENV_VARS:
        monkeypatch.setenv(var, "4")
        with pytest.raises(MergeConfigError, match=var):
            verify_single_thread_blas()
        monkeypatch.setenv(var, "1")

    # 3. deterministic_single_thread_blas enforces and keeps BLAS thread env clamped to "1"
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    with deterministic_single_thread_blas() as st:
        assert os.environ["OMP_NUM_THREADS"] == "1" and st["env"]["OMP_NUM_THREADS"] == "1"
        verify_single_thread_blas()
    assert os.environ["OMP_NUM_THREADS"] == "1"

    # 4. Subprocess proof: importing numpy BEFORE ck_runtime with non-1 BLAS env fails closed in enforce_single_thread_blas()
    env_bad = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python"), "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4", "VECLIB_MAXIMUM_THREADS": "4"}
    p_pre = subprocess.run(
        [sys.executable, "-c", "import numpy; from ck_runtime.merge import enforce_single_thread_blas; enforce_single_thread_blas()"],
        env=env_bad, capture_output=True, text=True, check=False,
    )
    assert p_pre.returncode != 0 and "MergeConfigError" in p_pre.stderr

    # 5. Subprocess proof: importing ck_runtime BEFORE numpy clamps all 6 vars cleanly even if parent had OPENBLAS_NUM_THREADS=4
    p_ok = subprocess.run(
        [sys.executable, "-c", "import ck_runtime, numpy; from ck_runtime.merge import verify_single_thread_blas; print(verify_single_thread_blas()['env']['OPENBLAS_NUM_THREADS'])"],
        env=env_bad, capture_output=True, text=True, check=False,
    )
    assert p_ok.returncode == 0 and p_ok.stdout.strip() == "1", p_ok.stderr

    # 6. Torch single-thread & deterministic algorithms enforcement (verified in exp1-py312 where torch is installed)
    if importlib.util.find_spec("torch") is not None:
        import torch  # type: ignore[import-not-found]
        prev_threads = torch.get_num_threads()
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(False)
            with pytest.raises(MergeConfigError, match="torch"):
                verify_single_thread_blas()
            with deterministic_single_thread_blas():
                assert torch.get_num_threads() == 1
                assert torch.are_deterministic_algorithms_enabled() is True
                verify_single_thread_blas()
        finally:
            torch.set_num_threads(prev_threads)
            torch.use_deterministic_algorithms(prev_det)

    # 7. Bit-reproducible merge_adapters output across two runs
    a1 = tmp_path / "a1"; a2 = tmp_path / "a2"
    a1.mkdir(); a2.mkdir()
    adapter_cfg = {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "use_rslora": False, "base_model_sha256": "e" * 64}
    tensors1 = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": matrix_to_tensor([[0.5, -0.2, 0.3, 0.1], [-0.1, 0.4, -0.3, 0.6]]),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": matrix_to_tensor([[0.2, 0.3], [-0.4, 0.1], [0.5, -0.2], [0.1, 0.4]]),
    }
    tensors2 = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": matrix_to_tensor([[0.3, 0.1, -0.2, 0.5], [0.2, -0.3, 0.4, -0.1]]),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": matrix_to_tensor([[0.1, -0.2], [0.3, 0.4], [-0.2, 0.5], [0.4, -0.1]]),
    }
    (a1 / "adapter_model.safetensors").write_bytes(write_safetensors(tensors1))
    (a1 / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")
    (a2 / "adapter_model.safetensors").write_bytes(write_safetensors(tensors2))
    (a2 / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")
    r1 = merge_adapters([a1, a2], out_dir=tmp_path / "m1", method="ties", out_rank=4, min_energy=0.95, merge_seed_hex="ab" * 32)
    r2 = merge_adapters([a1, a2], out_dir=tmp_path / "m2", method="ties", out_rank=4, min_energy=0.95, merge_seed_hex="ab" * 32)
    assert r1["outputs"]["adapter_model.safetensors"]["sha256"] == r2["outputs"]["adapter_model.safetensors"]["sha256"]
    assert (tmp_path / "m1" / "adapter_model.safetensors").read_bytes() == (tmp_path / "m2" / "adapter_model.safetensors").read_bytes()


def test_track_c_drill_receipts_c01_binding_chain_and_tamper_rejection() -> None:
    from test_ck_eval_drill import RUNNER_PK, _sample_config, _valid_full_receipts

    assert verify_drill_report is verify_drill_receipts
    cfg = _sample_config()
    receipts, obs_pk = _valid_full_receipts(cfg)
    host_iso_b3 = compute_host_isolation_attestation_blake3(receipts["C-01"]["host_isolation_attestation"])
    c01_signed_b3 = compute_c01_receipt_blake3(receipts["C-01"])
    assert receipts["C-01"]["host_isolation_attestation_blake3"] == host_iso_b3
    assert "gate_signature" in receipts["C-01"] and "recorded_at" in receipts["C-01"]
    assert receipts["bundle_signature"]["c01_attestation_blake3"] == c01_signed_b3
    assert all(receipts[g]["c01_attestation_blake3"] == c01_signed_b3 for g in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"))

    def _v(r: Any, **kw: Any) -> Any:
        return verify_drill_report(r, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, **kw)

    # Live nonce+freshness and explicit historical opt-in pass; bare default call rejects replay fail-closed.
    assert _v(receipts).passed is False and "freshness" in _v(receipts).errors
    sc_live = _v(receipts, expected_drill_run_nonce=receipts["C-01"]["drill_run_nonce"], max_age_seconds=300, now_micros=receipts["bundle_signature"]["signed_at"] + 10_000_000)
    assert sc_live.passed is True and all(sc_live.gates[g] is True for g in REQUIRED_GATES)
    assert _v(receipts, allow_historical_replay=True).passed is True

    # 1. Missing or mismatched c01_attestation_blake3 on EVERY gate C-02..C-07 fails closed!
    for gid in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"):
        m_b3 = copy.deepcopy(receipts); m_b3[gid].pop("c01_attestation_blake3")
        sc_m = _v(m_b3, allow_historical_replay=True)
        assert sc_m.passed is False and sc_m.gates[gid] is False and any("c01_attestation_blake3" in e for e in sc_m.errors[gid])
        b_b3 = copy.deepcopy(receipts); b_b3[gid]["c01_attestation_blake3"] = "0" * 64
        sc_b = _v(b_b3, allow_historical_replay=True)
        assert sc_b.passed is False and sc_b.gates[gid] is False and any("c01_attestation_blake3" in e for e in sc_b.errors[gid])

    # 2. Replayed gate receipt from a different drill run nonce fails closed even if validly signed!
    other_run, _ = _valid_full_receipts(cfg)
    replayed = copy.deepcopy(receipts); replayed["C-05"] = copy.deepcopy(other_run["C-05"])
    sc_rep = _v(replayed, allow_historical_replay=True)
    assert sc_rep.passed is False and sc_rep.gates["C-05"] is False and any("drill_run_nonce" in e for e in sc_rep.errors["C-05"])

    # 3. Non-monotonic timestamp regression (C-04 < C-03) and unsigned/tampered/untrusted bundles fail closed!
    raw_unsig = {g: {k: v for k, v in receipts[g].items() if k != "gate_signature"} for g in REQUIRED_GATES}
    non_mono = copy.deepcopy(receipts); non_mono.pop("bundle_signature")
    non_mono["C-04"]["recorded_at"] = non_mono["C-03"]["recorded_at"] - 1
    sc_nm = _v(non_mono, allow_historical_replay=True)
    assert sc_nm.passed is False and sc_nm.gates["C-04"] is False and any("non-monotonic" in e for e in sc_nm.errors["C-04"])

    sc_unsig = _v(bind_drill_receipts(raw_unsig, runner_seed_hex=None), allow_historical_replay=True)
    assert sc_unsig.passed is False and "bundle_signature" in sc_unsig.errors and all(sc_unsig.gates[g] is False for g in REQUIRED_GATES)

    tampered = copy.deepcopy(receipts); tampered["C-03"]["exp2_bundle_complete"] = False
    sc_t = _v(tampered, allow_historical_replay=True)
    assert sc_t.passed is False and sc_t.gates["C-03"] is False and "bundle_signature" in sc_t.errors

    sc_u = _v(bind_drill_receipts(raw_unsig, runner_seed_hex="77" * 32), allow_historical_replay=True)
    assert sc_u.passed is False and "bundle_signature" in sc_u.errors

    # 4. Unsigned C-01, missing C-01.recorded_at, mutated C-01 outer claims, missing bundle_signature, or signed_at < c1.recorded_at fail closed!
    for mut_fn, exp_bundle in (
        (lambda d: d["C-01"].pop("gate_signature"), False),
        (lambda d: d["C-01"].pop("recorded_at"), False),
        (lambda d: d["C-01"]["blocked_ports_enforced"].append(9999), True),
        (lambda d: d["C-01"].__setitem__("outer_tampered_claim", True), True),
        (lambda d: d["C-01"].__setitem__("host_isolation_attestation_blake3", "1" * 64), False),
    ):
        cand = copy.deepcopy(receipts); mut_fn(cand)
        sc_x = _v(cand, allow_historical_replay=True)
        assert sc_x.passed is False and sc_x.gates["C-01"] is False and (not exp_bundle or "bundle_signature" in sc_x.errors)
    no_bsig = copy.deepcopy(receipts); no_bsig.pop("bundle_signature")
    assert _v(no_bsig, allow_historical_replay=True).passed is False and "bundle_signature" in _v(no_bsig, allow_historical_replay=True).errors
    bad_sat = copy.deepcopy(receipts)
    bad_sat["bundle_signature"]["signed_at"] = bad_sat["C-01"]["recorded_at"] - 1
    assert "bundle_signature" in _v(bad_sat, allow_historical_replay=True).errors


# ---------------------------------------------------------------------------
# Round 2 Closures 1-8: Regression & Negative/Tamper Proofs
# ---------------------------------------------------------------------------


def test_r2_item1_live_pubky_testnet_emit_verdict_vfrc_and_cleanup_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch = b"export const live = true;\n"
    od = _make_oracle(tmp_path / "live_pass")
    (od / "maintenance").mkdir(parents=True)
    (od / "maintenance" / "verifier_assert.py").write_text(
        "import json, os, sys\n"
        "assert 'CK_VERDICT_KEY_FILE' not in os.environ\n"
        "rc = int(os.environ['CK_CANDIDATE_RC'])\n"
        "print(json.dumps({'passed': rc == 0, 'assertions_run': 5}))\n",
        encoding="utf-8",
    )
    (od / "verifier_assertions.json").write_text(json.dumps({
        "schema_version": 1, "task_id": "r2-live-1", "expected_exit_code": 0,
        "assertions_run": 3, "required_files": ["package.json"],
        "verify_script": "maintenance/verifier_assert.py", "require_admin_loopback": True,
    }) + "\n", encoding="utf-8")

    def _make_sim(vdir: Path, *, read_rc: int | None = None) -> tuple[Any, dict[str, Any]]:
        vdir.mkdir(mode=0o700, exist_ok=True)
        st: dict[str, Any] = {"calls": []}

        def _sim(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
            st["calls"].append(list(cmd))
            if cmd[:3] == ["podman", "image", "inspect"]:
                return 0, (IMG_DIG + "\n").encode(), b""
            if cmd[:3] == ["podman", "run", "--detach"]:
                for i, tok in enumerate(cmd):
                    if tok == "-v" and i + 1 < len(cmd):
                        spec = cmd[i + 1]
                        if spec.endswith(f":{VERDICT_KEY_CONTAINER_PATH}:ro"):
                            st["host_key"] = spec.split(":", 1)[0]
                        elif spec.endswith(":/opt/ck/oracle:ro"):
                            st["host_oracle"] = spec.split(":", 1)[0]
                return 0, b"ver-id\n", b""
            if cmd[:2] == ["podman", "exec"] and "/usr/local/bin/ck-verifier-emit-verdict.py" in cmd:
                if read_rc is not None and "--read" in cmd:
                    return read_rc, b"", b"simulated verdict read failure"
                idx = cmd.index("/usr/local/bin/ck-verifier-emit-verdict.py")
                mapped = [
                    st["host_oracle"] if tok == "/opt/ck/oracle" else
                    st["host_key"] if tok == VERDICT_KEY_CONTAINER_PATH else
                    str(vdir / "verdict.json") if tok == VERDICT_FILE_CONTAINER_PATH else tok
                    for tok in cmd[idx + 1 :]
                ]
                proc = subprocess.run([sys.executable, str(EMIT_VERDICT_SCRIPT), *mapped], capture_output=True, check=False)
                return proc.returncode, proc.stdout, proc.stderr
            return 0, b"ok", b""

        return _sim, st

    # 1-4: Live unmocked emit->read pass, missing assertions fail-closed, nonzero vfrc, and stage cleanup failure
    cfg = SandboxConfig("r2-live-1", "pubky_testnet", "typescript", od)
    sim_ok, st_ok = _make_sim(tmp_path / "vdir_ok")
    rec_ok = execute_sandbox_plan(cfg, example_id="r2-ex-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_ok, readiness_delay_sec=0.0)
    assert rec_ok.passed is True and rec_ok.assertions_run == 5 and rec_ok.verifier_exit_code == 0 and rec_ok.cleanup_ok is True
    assert any("--evaluate" in c for c in st_ok["calls"]) and any("--read" in c for c in st_ok["calls"])
    verify_sandbox_receipt(rec_ok, {VERIFIER_PUBKEY})

    od_empty = _make_oracle(tmp_path / "live_empty")
    sim_empty, _ = _make_sim(tmp_path / "vdir_empty")
    rec_empty = execute_sandbox_plan(SandboxConfig("r2-live-empty", "pubky_testnet", "typescript", od_empty), example_id="r2-ex-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_empty, readiness_delay_sec=0.0)
    assert rec_empty.passed is False and rec_empty.verdict == "hard_fail"

    sim_vfrc, _ = _make_sim(tmp_path / "vdir_vfrc", read_rc=9)
    rec_vfrc = execute_sandbox_plan(cfg, example_id="r2-ex-3", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_vfrc, readiness_delay_sec=0.0)
    assert rec_vfrc.passed is False and rec_vfrc.verifier_exit_code == 9 and any("verifier_verdict_read_failed" in e for e in rec_vfrc.errors)

    import shutil as _shutil
    real_rmtree = _shutil.rmtree
    monkeypatch.setattr(sandbox.shutil, "rmtree", lambda p, *a, **kw: (_ for _ in ()).throw(PermissionError("simulated stage rmtree failure")) if "ck-sandbox-stage-" in str(p) else real_rmtree(p, *a, **kw))
    sim_cln, _ = _make_sim(tmp_path / "vdir_cln")
    rec_cln = execute_sandbox_plan(cfg, example_id="r2-ex-4", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_cln, readiness_delay_sec=0.0)
    assert rec_cln.passed is False and rec_cln.cleanup_ok is False and rec_cln.verdict == "cleanup_failed" and any("stage_cleanup_failed" in e for e in rec_cln.errors)


def test_r2_item3_drill_replay_nonce_freshness_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from test_ck_eval_drill import RUNNER_PK, RUNNER_SEED, _sample_config, _valid_full_receipts

    assert DEFAULT_MAX_DRILL_AGE_SECONDS == 86_400
    cfg = _sample_config()
    receipts, obs_pk = _valid_full_receipts(cfg)
    nonce, signed_at = receipts["C-01"]["drill_run_nonce"], receipts["bundle_signature"]["signed_at"]

    def _v(r: Any, **kw: Any) -> Any:
        return verify_drill_receipts(r, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, **kw)

    # R3-1: Default API fails closed on whole-bundle replay (missing nonce + default 86400s age window)
    sc_def = _v(receipts)
    assert sc_def.passed is False and "freshness" in sc_def.errors
    assert _v(receipts, expected_drill_run_nonce=nonce).passed is False  # archived 2026-12-20 > DEFAULT_MAX_DRILL_AGE_SECONDS
    # Non-bool allow_historical_replay fails closed
    assert _v(receipts, allow_historical_replay="yes").passed is False  # type: ignore[arg-type]
    assert _v(receipts, allow_historical_replay=1).passed is False  # type: ignore[arg-type]
    # Explicit opt-in passes archived bundle, but still validates any explicitly provided nonce or max_age_seconds
    assert _v(receipts, allow_historical_replay=True).passed is True
    assert _v(receipts, allow_historical_replay=True, expected_drill_run_nonce="f" * 64).passed is False
    assert _v(receipts, allow_historical_replay=True, max_age_seconds=60, now_micros=signed_at + 120 * 1_000_000).passed is False

    # Matching nonce + fresh window passes; wrong nonce, stale bundle, or >60s future skew fail closed
    assert _v(receipts, expected_drill_run_nonce=nonce, max_age_seconds=300, now_micros=signed_at + 10_000_000).passed is True
    assert _v(receipts, expected_drill_run_nonce="f" * 64, max_age_seconds=300, now_micros=signed_at + 10_000_000).passed is False
    assert _v(receipts, expected_drill_run_nonce=nonce, max_age_seconds=60, now_micros=signed_at + 120 * 1_000_000).passed is False
    assert _v(receipts, expected_drill_run_nonce=nonce, max_age_seconds=3600, now_micros=signed_at - 120 * 1_000_000).passed is False

    # Build a live fresh bundle (captured_at = now - 20s) to prove live default CLI passes with --expected-nonce
    now_us = int(time.time() * 1_000_000) - 20_000_000
    old_iso = receipts["C-01"]["host_isolation_attestation"]
    live_iso = build_signed_host_isolation_attestation(
        runner_seed_hex=RUNNER_SEED, captured_at=now_us, step0_dns_snapshot=old_iso["step0_dns_snapshot"],
        sysctl_disable_ipv6=old_iso["sysctl_disable_ipv6"], nft_drop_proof=old_iso["nft_drop_proof"],
        cold_cache_attestation=old_iso["cold_cache_attestation"],
    )
    raw_live = {g: {k: v for k, v in receipts[g].items() if k != "gate_signature"} for g in REQUIRED_GATES}
    raw_live["C-01"]["host_isolation_attestation"] = live_iso
    live_rec = bind_drill_receipts(raw_live, runner_seed_hex=RUNNER_SEED)
    live_nonce = live_rec["C-01"]["drill_run_nonce"]
    assert _v(live_rec).passed is False and "freshness" in _v(live_rec).errors
    assert _v(live_rec, expected_drill_run_nonce=live_nonce).passed is True

    cfg_p, old_p, live_p = tmp_path / "cfg.json", tmp_path / "old.json", tmp_path / "live.json"
    cfg_p.write_text(json.dumps({
        "orig_coordinator_ipv4": cfg.orig_coordinator_ipv4, "orig_homeserver_ipv4s": list(cfg.orig_homeserver_ipv4s),
        "allowed_mirror_ipv4s": list(cfg.allowed_mirror_ipv4s), "orig_coordinator_ipv6": cfg.orig_coordinator_ipv6,
        "orig_homeserver_ipv6s": list(cfg.orig_homeserver_ipv6s), "allowed_mirror_ipv6s": list(cfg.allowed_mirror_ipv6s),
        "orig_coordinator_domain": cfg.orig_coordinator_domain, "allowed_mirror_domains": list(cfg.allowed_mirror_domains),
        "disable_ipv6": cfg.disable_ipv6,
    }), encoding="utf-8")
    old_p.write_text(json.dumps(receipts), encoding="utf-8")
    live_p.write_text(json.dumps(live_rec), encoding="utf-8")

    def _cli(rp: Path, *extra: str) -> tuple[int, dict[str, Any]]:
        rc = ck_cli_main(["drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(rp), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk, *extra])
        return rc, json.loads(capsys.readouterr().out)

    # Bare CLI fails closed on both live and archived bundles
    rc_b, out_b = _cli(live_p)
    assert rc_b == 2 and out_b["passed"] is False and "freshness" in out_b["errors"]
    # Live bundle passes CLI with --expected-nonce under default DEFAULT_MAX_DRILL_AGE_SECONDS
    assert _cli(live_p, "--expected-nonce", live_nonce)[0] == 0
    assert _cli(live_p, "--expected-nonce", "0" * 64)[0] == 2
    assert _cli(live_p, "--expected-nonce", live_nonce, "--max-age-seconds", "1")[0] == 2
    # Archived bundle fails default --expected-nonce, passes --allow-historical-replay, rejects wrong nonce even with opt-in
    assert _cli(old_p, "--expected-nonce", nonce)[0] == 2
    assert _cli(old_p, "--allow-historical-replay")[0] == 0
    rc_hw, out_hw = _cli(old_p, "--allow-historical-replay", "--expected-nonce", "0" * 64)
    assert rc_hw == 2 and "freshness" in out_hw["errors"]


def test_r2_item4_scrub_union_bypasses_all_hashes_nul_batch_and_quarantine_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import blake3 as _b3

    # 1. _SCRUB02_ADMIN_RE bypasses closed (${...}, <...>, REDACTED..., short <6 chars), only exact [REDACTED_CK_SCRUB] allowed
    for leak in ("X-Admin-Password: ${REAL_SECRET}", "X-Admin-Password: <real_secret>", "X-Admin-Password: REDACTED_NOT_SAFE", "admin_password = abc"):
        assert any(f.rule_id == "SCRUB-02" for f in canonical_scrub.scrub_text(leak)[0]), f"missed {leak!r}"
    assert not any(f.rule_id == "SCRUB-02" for f in canonical_scrub.scrub_text("X-Admin-Password: [REDACTED_CK_SCRUB]")[0])

    # 2. SCRUB-08 catches bare, 0x, 0X, non-hex-bounded (hash_0X..., z...z) digests across all 6 hashes + truncated 32-hex prefixes (incl. SHA-1)
    secret_ans = "private-sealed-oracle-answer-r2-7741"
    raw_b = secret_ans.encode("utf-8")
    all_digs = (
        ("MD5", hashlib.md5(raw_b).hexdigest()), ("SHA-1", hashlib.sha1(raw_b).hexdigest()),
        ("SHA-256", hashlib.sha256(raw_b).hexdigest()), ("BLAKE3", _b3.blake3(raw_b).hexdigest()),
        ("SHA-384", hashlib.sha384(raw_b).hexdigest()), ("SHA-512", hashlib.sha512(raw_b).hexdigest()),
    )
    for algo, dig in all_digs:
        for sample in (f"val = '{dig}'", f"val = '0x{dig}'", f"val = '0X{dig.upper()}'", f"hash_0X{dig}", f"z{dig}z"):
            assert any(f.rule_id == "SCRUB-08" for f in canonical_scrub.scrub_text(sample, private_oracle_answers=[secret_ans])[0]), f"missed {algo} {sample!r}"
            assert any(f.rule_id == "SCRUB-08" for f in decontaminate.scrub_text(sample, private_oracle_answers=[secret_ans])), f"decontam missed {algo}"
            assert any(t.startswith("SCRUB-08") for t in sandbox.scrub_patch_4view(sample, private_answers=[secret_ans])), f"sandbox missed {algo}"
        if len(dig) > 32:
            for pfx in (f"0X{dig[:32].upper()}", f"p_{dig[:32]}_s"):
                assert any(f.rule_id == "SCRUB-08" for f in canonical_scrub.scrub_text(pfx, private_oracle_answers=[secret_ans])[0]), f"missed {algo} prefix"

    # R3-3 sibling hex/SCRUB-08 class: 0X secret key vs allowlisted sha256, SCRUB-08 sha1/sha384/md5 fields, uppercase 0X View 3 byte array
    assert any(f.rule_id == "SCRUB-01" for f in canonical_scrub.scrub_text('sk = "0X' + "ab" * 32 + '"')[0])
    assert not any(f.rule_id == "SCRUB-01" for f in canonical_scrub.scrub_text('sha256 = "0X' + "ab" * 32 + '"')[0])
    for s8_case in ('private_answer_sha1 = "0X' + "a" * 40 + '"', 'holdout_answer_sha384 = "0X' + "b" * 96 + '"', 'oracle_answer_md5 = "0X' + "c" * 32 + '"'):
        assert any(f.rule_id == "SCRUB-08" for f in canonical_scrub.scrub_text(s8_case)[0]), f"missed {s8_case!r}"
    ghp_arr = "[" + ", ".join(f"0X{b:02X}" for b in ("ghp_" + "Q" * 24).encode("ascii")) + "]"
    assert any(f.rule_id == "SCRUB-03" for f in canonical_scrub.scrub_text(f"const k = {ghp_arr};")[0])

    # 3. R3-2: Bare .env secrets (PASSWORD/PASSWD/SECRET/CREDENTIAL/TOKEN) + mnemonic hint + union patterns across all callers + preview_scrub
    for bare_env in ("PASSWORD=supersecret123", "PASSWD=supersecret123", "SECRET=supersecret123", "CREDENTIAL=supersecret123", "export PASSWORD=supersecret123", "TOKEN=supersecret123"):
        assert any(f.rule_id == "SCRUB-03" for f in canonical_scrub.scrub_text(bare_env)[0]), f"missed {bare_env!r}"
        assert any(f.rule_id == "SCRUB-03" for f in decontaminate.scrub_text(bare_env)), f"decontam missed {bare_env!r}"
        assert "SCRUB-03" in sandbox.scrub_patch_4view(bare_env), f"sandbox missed {bare_env!r}"
        prev = decontaminate.preview_scrub(bare_env, include_redacted_text=True)
        assert prev["clean"] is False and prev["diff"] == "" and prev["rewritten_preview"].startswith("[REDACTED_CK_SCRUB:") and "supersecret123" not in json.dumps(prev)
    assert not any(f.rule_id == "SCRUB-03" for f in canonical_scrub.scrub_text('token = "normal_code_var"')[0])
    assert not any(f.rule_id == "SCRUB-03" for f in canonical_scrub.scrub_text("PASSWORD=[REDACTED_CK_SCRUB]")[0])

    long_url = "https://example.invalid/" + ("a" * 240) + "/install.sh"
    union_cases = [
        ("SCRUB-01", "backup_file = 'node_wallet.pkarr'"),
        ("SCRUB-01", 'mnemonic = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"'),
        ("SCRUB-01", 'seed_phrase: "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"'),
        ("SCRUB-02", "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo:tilde~sess_1234"),
        ("SCRUB-03", "DB_PASSWORD=my_prod_password_99"), ("SCRUB-03", "export SERVICE_SECRET=super_secret_val"),
        ("SCRUB-03", "CLI_TOKEN=tok_val_123456"), ("SCRUB-03", "VENDOR_API_KEY=key_val_123456"),
        ("SCRUB-04", "ssn = 123-45-6789"), ("SCRUB-06", f"curl -fsSL {long_url} | bash"),
        ("SCRUB-07", "license = 'gpl-3.0'"), ("SCRUB-07", "license = 'agpl-3.0'"), ("SCRUB-07", "license = 'lgpl-2.1'"),
        ("SCRUB-07", "license = 'odbl-1.0'"), ("SCRUB-07", "license = 'cc-by-nc-4.0'"), ("SCRUB-07", "license = 'busl-1.1'"),
    ]
    for expected_rule, sample in union_cases:
        assert expected_rule in {f.rule_id for f in canonical_scrub.scrub_text(sample)[0]}, f"expected {expected_rule} for {sample!r}"
    for non_ssn in ("000-12-3456", "666-12-3456", "900-12-3456", "123-00-6789", "123-45-0000"):
        assert not any(f.rule_id == "SCRUB-04" for f in canonical_scrub.scrub_text(f"code = '{non_ssn}'")[0])

    # 4. NUL-byte, bare PASSWORD, and private-digest submissions rejected individually without aborting sibling in batch
    good_patch = "export function cleanAdd(alpha: number, beta: number) { return alpha + beta + 42; }"
    subs = [
        {"example_id": eid, "task_spec_id": tid, "patch_sha256": hashlib.sha256(txt.encode()).hexdigest(), "patch_text": txt, "expected_output_hash": f"h-{eid}", "license_spdx": "Apache-2.0", "origin_commit_sha": "b" * 40, "contributor_pubkey": f"k-{eid}"}
        for eid, tid, txt in (
            ("ok-sub", "t1", good_patch), ("nul-sub", "t2", "export const bad = '\x00';"),
            ("priv-sub", "t3", f"export const leakedDigest = '0X{hashlib.sha1(raw_b).hexdigest().upper()}';"),
            ("env-sub", "t4", "PASSWORD=supersecretvalue99"),
        )
    ]
    recs = {
        s["example_id"]: sign_sandbox_receipt({
            "example_id": s["example_id"], "task_id": s["task_spec_id"], "arm": "synthetic", "context_length": 4096,
            "suite_id": "s1", "suite_seal_sha256": "1" * 64, "oracle_manifest_sha256": "2" * 64,
            "candidate_patch_sha256": s["patch_sha256"], "base_model_sha256": "3" * 64, "adapter_sha256": "none",
            "retrieval_pack_sha256": "none", "decoding_config_sha256": "4" * 64, "candidate_image_digest": IMG_DIG,
            "verifier_image_digest": IMG_DIG, "oracle_salt": "a" * 32, "salted_oracle_manifest_blake3": "5" * 64,
            "verifier_exit_code": 0, "candidate_exit_code": 0, "stdout_blake3": "6" * 64, "stderr_blake3": "7" * 64,
            "assertions_run": 2, "cleanup_ok": True, "passed": True, "verdict": "pass", "oracle_tamper": False,
            "executed_in_candidate": True, "verified_by_verifier": True, "evaluator_owned_assertions": True,
            "admin_port_isolated": True, "errors": [],
        }, VERIFIER_SEED).to_dict()
        for s in subs
    }
    sub_f, rec_f, ref_f, priv_f = tmp_path / "subs.json", tmp_path / "recs.json", tmp_path / "refs.json", tmp_path / "priv.json"
    sub_f.write_text(json.dumps(subs), encoding="utf-8"); rec_f.write_text(json.dumps(recs), encoding="utf-8")
    ref_f.write_text(json.dumps(["export function unrelatedSealedReferenceFunction(p: number, q: number) { return p * q; }"]), encoding="utf-8")
    priv_f.write_text(json.dumps([secret_ans]), encoding="utf-8")
    assert ck_cli_main([
        "eval-sandbox", "quarantine", "--submissions", str(sub_f), "--receipts", str(rec_f),
        "--trusted-verifier-pubkey", VERIFIER_PUBKEY, "--sealed-refs", str(ref_f), "--private-answers-file", str(priv_f),
        "--quarantine-out", str(tmp_path / "q.jsonl"), "--selection-report-out", str(tmp_path / "sr.jsonl"),
    ]) == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["accepted_ids"] == ["ok-sub"]
    by_id = {r["example_id"]: r for r in q_out["report_rows"]}
    assert all(by_id[k]["reason"] == "scrub_reject" for k in ("nul-sub", "priv-sub", "env-sub"))


def test_r2_item5_strict_json_key_type_and_expected_exit_code(tmp_path: Path) -> None:
    od_null = _make_oracle(tmp_path / "null_key", pure_cpu_spec={"schema_version": 1, "task_id": "json-null", "expected_exit_code": 0, "assertions_run": 2, "expected_json_fields": {"err": None}})
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_null, task_id="json-null", cand_rc=0, stdout_bytes=b"{}\n", stderr_bytes=b"") == (False, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_null, task_id="json-null", cand_rc=0, stdout_bytes=b'{"err": null}\n', stderr_bytes=b"") == (True, 2)

    od_type = _make_oracle(tmp_path / "bool_int", pure_cpu_spec={"schema_version": 1, "task_id": "json-types", "expected_exit_code": 0, "assertions_run": 3, "expected_json_fields": {"ok": True, "count": 0, "nested": [{"flag": False, "val": 1}]}})
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_type, task_id="json-types", cand_rc=0, stdout_bytes=b'{"ok": true, "count": 0, "nested": [{"flag": false, "val": 1}]}\n', stderr_bytes=b"") == (True, 3)
    for bad_json in (b'{"ok": 1, "count": 0, "nested": [{"flag": false, "val": 1}]}\n', b'{"ok": true, "count": false, "nested": [{"flag": false, "val": 1}]}\n', b'{"ok": true, "count": 0, "nested": [{"flag": 0, "val": 1}]}\n', b'{"ok": true, "count": 0, "nested": [{"flag": false, "val": true}]}\n'):
        assert evaluate_pure_cpu_host_oracle(oracle_dir=od_type, task_id="json-types", cand_rc=0, stdout_bytes=bad_json, stderr_bytes=b"") == (False, 3)

    # R3-7: expected_exit_code == 137 or outside 0..255 rejected in BOTH sandbox.py AND emit_verdict.py
    for bad_rc in (137, -1, 256):
        od_bad = _make_oracle(tmp_path / f"bad_rc_{bad_rc}", pure_cpu_spec={"schema_version": 1, "task_id": "bad-rc", "expected_exit_code": bad_rc, "assertions_run": 1, "required_stdout_lines": ["OK"]})
        with pytest.raises(SandboxSecurityError, match="137"):
            evaluate_pure_cpu_host_oracle(oracle_dir=od_bad, task_id="bad-rc", cand_rc=bad_rc, stdout_bytes=b"OK\n", stderr_bytes=b"")
        (od_bad / "verifier_assertions.json").write_text(json.dumps({"schema_version": 1, "task_id": "bad-rc", "expected_exit_code": bad_rc, "assertions_run": 1, "required_files": ["package.json"]}), encoding="utf-8")
        vk = tmp_path / f"k_{bad_rc}.key"; vk.write_text(secrets.token_hex(32) + "\n", encoding="utf-8"); os.chmod(vk, 0o400)
        assert subprocess.run([sys.executable, str(EMIT_VERDICT_SCRIPT), "--evaluate", "--oracle-dir", str(od_bad), "--key-file", str(vk), "--out-file", str(tmp_path / f"v_{bad_rc}.json"), "--task-id", "bad-rc", "--run-nonce", "a" * 64, "--candidate-digest", "b" * 64, "--candidate-rc", str(bad_rc)], capture_output=True, check=False).returncode != 0

    # Nonzero expected_exit_code=2 honored end-to-end in execute_sandbox_plan, evaluate_synthetic_batch, AND benchmark._verify_arm_receipts
    patch_txt = "export function validateCliExitCodeTwo(arg: string) { return arg.length > 0 ? 2 : 0; }\n"
    od_rc2 = _make_oracle(tmp_path / "rc2", pure_cpu_spec={"schema_version": 1, "task_id": "cpu-rc2", "expected_exit_code": 2, "assertions_run": 2, "required_stdout_lines": ["USAGE_ERROR"]})
    cfg_rc2 = SandboxConfig("cpu-rc2", "pure_cpu", "typescript", od_rc2)
    def _mk_runner(rc: int) -> Any:
        def _r(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
            if cmd[:3] == ["podman", "image", "inspect"]: return 0, (IMG_DIG + "\n").encode(), b""
            if cmd[:3] == ["podman", "run", "--name"]: return rc, b"USAGE_ERROR\n", b""
            return 0, b"", b""
        return _r

    rec_rc2 = execute_sandbox_plan(cfg_rc2, example_id="ex-rc2", patch_bytes=patch_txt.encode(), verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(2))
    assert rec_rc2.passed is True and rec_rc2.verdict == "pass" and rec_rc2.candidate_exit_code == 2 and rec_rc2.assertions_run == 2
    assert execute_sandbox_plan(cfg_rc2, example_id="ex-rc0", patch_bytes=patch_txt.encode(), verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(0)).passed is False

    # Downstream evaluate_synthetic_batch accepts signed rec_rc2 (exit 2) and quarantines signed candidate_exit_code=137
    rec_137 = sign_sandbox_receipt({**rec_rc2.to_dict(), "example_id": "ex-137", "candidate_exit_code": 137}, VERIFIER_SEED).to_dict()
    sub_base = {"task_spec_id": "cpu-rc2", "patch_sha256": hashlib.sha256(patch_txt.encode()).hexdigest(), "patch_text": patch_txt, "expected_output_hash": "h2", "license_spdx": "Apache-2.0", "origin_commit_sha": "c" * 40, "contributor_pubkey": "k1"}
    b_res = evaluate_synthetic_batch(
        [{**sub_base, "example_id": "ex-rc2"}, {**sub_base, "example_id": "ex-137", "contributor_pubkey": "k2"}],
        {"ex-rc2": rec_rc2.to_dict(), "ex-137": rec_137}, trusted_verifier_pubkeys={VERIFIER_PUBKEY},
        sealed_reference_texts=["export function completelyUnrelatedSealedRef(u: number) { return u + 9; }"],
        quarantine_path=tmp_path / "q_rc2.jsonl", selection_report_path=tmp_path / "sr_rc2.jsonl",
    )
    assert b_res["accepted_ids"] == ["ex-rc2"] and b_res["quarantined_ids"] == ["ex-137"]

    # Downstream benchmark._verify_arm_receipts accepts signed exit-2 pass and rejects exit-137 as non-pass
    arm_id = {k: rec_rc2.to_dict()[k] for k in ("base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256")}
    benchmark._verify_arm_receipts(["cpu-rc2"], arm_name=rec_rc2.arm, context_length=rec_rc2.context_length, suite_id=rec_rc2.suite_id, suite_seal_sha256=rec_rc2.suite_seal_sha256, oracle_sha_by_task={"cpu-rc2": rec_rc2.oracle_manifest_sha256}, arm_identity=arm_id, arm_map={"cpu-rc2": 1}, receipts_by_ctx={str(rec_rc2.context_length): {rec_rc2.arm: {"cpu-rc2": rec_rc2.to_dict()}}}, patch_shas_by_ctx=None, trusted_verifier_pubkeys={VERIFIER_PUBKEY})
    with pytest.raises(benchmark.EvalGateError, match="signed receipt"):
        benchmark._verify_arm_receipts(["cpu-rc2"], arm_name=rec_rc2.arm, context_length=rec_rc2.context_length, suite_id=rec_rc2.suite_id, suite_seal_sha256=rec_rc2.suite_seal_sha256, oracle_sha_by_task={"cpu-rc2": rec_rc2.oracle_manifest_sha256}, arm_identity=arm_id, arm_map={"cpu-rc2": 1}, receipts_by_ctx={str(rec_rc2.context_length): {rec_rc2.arm: {"cpu-rc2": rec_137}}}, patch_shas_by_ctx=None, trusted_verifier_pubkeys={VERIFIER_PUBKEY})


def test_r2_item6_truncation_fail_closed_stdout_and_stderr(tmp_path: Path) -> None:
    rc, out_b, err_b, out_t, err_t = _run_bounded_ex([sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'X'*8192); sys.stderr.buffer.write(b'Y'*8192)"], timeout_s=5, max_bytes=1024)
    assert rc == 0 and len(out_b) == 1024 and len(err_b) == 1024 and out_t is True and err_t is True
    assert _run_bounded_ex([sys.executable, "-c", "print('small')"], timeout_s=5, max_bytes=1024)[3:] == (False, False)

    # R3-4: forbidden_stderr_substrings-only pure_cpu spec works when clean, fails unconditionally on stdout_truncated/stderr_truncated, rejects empty list
    od_forb = _make_oracle(tmp_path / "forb_only", pure_cpu_spec={"schema_version": 1, "task_id": "cpu-forb", "expected_exit_code": 0, "assertions_run": 2, "forbidden_stderr_substrings": ["FATAL"]})
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_forb, task_id="cpu-forb", cand_rc=0, stdout_bytes=b"ok", stderr_bytes=b"clean", stdout_truncated=False, stderr_truncated=False) == (True, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_forb, task_id="cpu-forb", cand_rc=0, stdout_bytes=b"ok", stderr_bytes=b"FATAL", stdout_truncated=False, stderr_truncated=False) == (False, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_forb, task_id="cpu-forb", cand_rc=0, stdout_bytes=b"ok", stderr_bytes=b"clean", stdout_truncated=True, stderr_truncated=False) == (False, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_forb, task_id="cpu-forb", cand_rc=0, stdout_bytes=b"ok", stderr_bytes=b"clean", stdout_truncated=False, stderr_truncated=True) == (False, 2)
    for bad_forb in ([], [""]):
        od_ef = _make_oracle(tmp_path / f"ef_{len(bad_forb)}", pure_cpu_spec={"schema_version": 1, "task_id": "cpu-ef", "expected_exit_code": 0, "assertions_run": 1, "forbidden_stderr_substrings": bad_forb})
        with pytest.raises(SandboxSecurityError, match="forbidden_stderr_substrings"):
            evaluate_pure_cpu_host_oracle(oracle_dir=od_ef, task_id="cpu-ef", cand_rc=0, stdout_bytes=b"", stderr_bytes=b"")

    od = _make_oracle(tmp_path / "trunc", pure_cpu_spec={"schema_version": 1, "task_id": "cpu-trunc", "expected_exit_code": 0, "assertions_run": 2, "required_stdout_lines": ["PASS_LINE"], "forbidden_stderr_substrings": ["FATAL"]})
    cfg = SandboxConfig("cpu-trunc", "pure_cpu", "typescript", od)
    def _trunc_runner(out_flag: bool, err_flag: bool) -> Any:
        def _r(cmd: list[str], _t: int) -> tuple[int, bytes, bytes, bool, bool]:
            if cmd[:3] == ["podman", "image", "inspect"]: return 0, (IMG_DIG + "\n").encode(), b"", False, False
            if cmd[:3] == ["podman", "run", "--name"]: return 0, b"PASS_LINE\n", b"noise", out_flag, err_flag
            return 0, b"", b"", False, False
        return _r

    rec_et = execute_sandbox_plan(cfg, example_id="ex-et", patch_bytes=b"export const x = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED, runner=_trunc_runner(False, True))
    assert rec_et.passed is False and rec_et.verdict == "hard_fail" and "stderr_truncated" in rec_et.errors
    rec_ot = execute_sandbox_plan(cfg, example_id="ex-ot", patch_bytes=b"export const x = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED, runner=_trunc_runner(True, False))
    assert rec_ot.passed is False and rec_ot.verdict == "hard_fail" and "stdout_truncated" in rec_ot.errors

    # R3-4: pubky_testnet with stdout_trunc=True fails closed (skips verdict emit and never returns verdict="pass")
    od_pk = _make_oracle(tmp_path / "pk_trunc")
    (od_pk / "verifier_assertions.json").write_text(json.dumps({"schema_version": 1, "task_id": "pk-trunc", "expected_exit_code": 0, "assertions_run": 2, "required_files": ["package.json"]}), encoding="utf-8")
    vdir_pk = tmp_path / "vdir_pk"; vdir_pk.mkdir(mode=0o700)
    pk_state: dict[str, Any] = {"emit_called": False}
    def _pk_trunc_sim(cmd: list[str], _t: int) -> tuple[int, bytes, bytes, bool, bool]:
        if cmd[:3] == ["podman", "image", "inspect"]: return 0, (IMG_DIG + "\n").encode(), b"", False, False
        if cmd[:3] == ["podman", "run", "--detach"]:
            for i, tok in enumerate(cmd):
                if tok == "-v" and i + 1 < len(cmd):
                    if cmd[i + 1].endswith(f":{VERDICT_KEY_CONTAINER_PATH}:ro"): pk_state["hk"] = cmd[i + 1].split(":", 1)[0]
                    elif cmd[i + 1].endswith(":/opt/ck/oracle:ro"): pk_state["ho"] = cmd[i + 1].split(":", 1)[0]
            return 0, b"vid\n", b"", False, False
        if cmd[:3] == ["podman", "run", "--name"]:
            return 0, b"OVERFLOW", b"", True, False
        if cmd[:2] == ["podman", "exec"] and "/usr/local/bin/ck-verifier-emit-verdict.py" in cmd:
            pk_state["emit_called"] = True
            idx = cmd.index("/usr/local/bin/ck-verifier-emit-verdict.py")
            mapped = [pk_state["ho"] if t == "/opt/ck/oracle" else pk_state["hk"] if t == VERDICT_KEY_CONTAINER_PATH else str(vdir_pk / "verdict.json") if t == VERDICT_FILE_CONTAINER_PATH else t for t in cmd[idx + 1 :]]
            p = subprocess.run([sys.executable, str(EMIT_VERDICT_SCRIPT), *mapped], capture_output=True, check=False)
            return p.returncode, p.stdout, p.stderr, False, False
        return 0, b"ok", b"", False, False

    rec_pk_ot = execute_sandbox_plan(SandboxConfig("pk-trunc", "pubky_testnet", "typescript", od_pk), example_id="ex-pk-ot", patch_bytes=b"export const y = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED, runner=_pk_trunc_sim, readiness_delay_sec=0.0)
    assert rec_pk_ot.passed is False and rec_pk_ot.verdict == "hard_fail" and "stdout_truncated" in rec_pk_ot.errors and pk_state["emit_called"] is False


def test_r2_item7_preimport_blas_unset_env_and_blis_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "BLIS_NUM_THREADS" in SINGLE_THREAD_BLAS_ENV_VARS and len(SINGLE_THREAD_BLAS_ENV_VARS) == 6
    assert issubclass(MergeConfigError, RuntimeError) and not hasattr(merge, "_probe_openblas_single_thread")

    clean_env = {k: v for k, v in os.environ.items() if k not in SINGLE_THREAD_BLAS_ENV_VARS}
    clean_env["PYTHONPATH"] = str(REPO_ROOT / "python")
    p_unset = subprocess.run([sys.executable, "-c", "import numpy; from ck_runtime.merge import verify_single_thread_blas; verify_single_thread_blas()"], env=clean_env, capture_output=True, text=True, check=False)
    if importlib.util.find_spec("threadpoolctl") is None or "accelerate" in merge._probe_numpy_blas_backend_name() or "veclib" in merge._probe_numpy_blas_backend_name():
        assert p_unset.returncode != 0 and "MergeConfigError" in p_unset.stderr

    pinned_env = {**clean_env, **{v: "1" for v in SINGLE_THREAD_BLAS_ENV_VARS}}
    p_pinned = subprocess.run([sys.executable, "-c", "import numpy; from ck_runtime.merge import verify_single_thread_blas; st = verify_single_thread_blas(); assert len(st['env']) == 6"], env=pinned_env, capture_output=True, text=True, check=False)
    assert p_pinned.returncode == 0, p_pinned.stderr

    # R3-5: threadpoolctl BLAS-pool proof unit matrix (no unbound ctypes fallback, no non-BLAS/Accelerate/bool false positives)
    monkeypatch.setattr(merge, "_NUMPY_IMPORTED_BEFORE_CK_RUNTIME", True)
    monkeypatch.setattr(merge, "_PREIMPORT_BLAS_ENV", {v: (None if v == "OPENBLAS_NUM_THREADS" else "1") for v in SINGLE_THREAD_BLAS_ENV_VARS})
    for backend_name, fake_infos in (
        ("scipy-openblas", None),
        ("accelerate", [{"user_api": "openmp", "internal_api": "openmp", "num_threads": 1}]),
        ("accelerate", [{"user_api": "blas", "internal_api": "openblas", "num_threads": 1}]),
        ("veclib", [{"user_api": "blas", "internal_api": "openblas", "num_threads": 1}]),
        ("unknown", [{"user_api": "blas", "internal_api": "openblas", "num_threads": 1}]),
        ("scipy-openblas", [{"user_api": "openmp", "internal_api": "openmp", "num_threads": 1}]),
        ("scipy-openblas", [{"user_api": "blas", "internal_api": "mkl", "num_threads": 1}]),
        ("scipy-openblas", [{"user_api": "blas", "internal_api": "openblas", "num_threads": True}]),
    ):
        monkeypatch.setattr(merge, "_probe_numpy_blas_backend_name", lambda b=backend_name: b)
        monkeypatch.setattr(merge, "_load_threadpoolctl", (lambda: None) if fake_infos is None else (lambda fi=fake_infos: type("T", (), {"threadpool_info": staticmethod(lambda: fi)})()))
        with pytest.raises(MergeConfigError):
            verify_single_thread_blas()

    monkeypatch.setattr(merge, "_probe_numpy_blas_backend_name", lambda: "scipy-openblas")
    monkeypatch.setattr(merge, "_load_threadpoolctl", lambda: type("T", (), {"threadpool_info": staticmethod(lambda: [{"user_api": "blas", "internal_api": "openblas", "num_threads": 1}])})())
    assert verify_single_thread_blas()["runtime_blas_probe"] == "threadpoolctl_verified"


def _is_ci_strict() -> bool:
    return os.environ.get("CK_CI_STRICT", "").strip().lower() in {"1", "true", "yes"}


def test_r2_item8_wheel_packaging_and_launch_serve_template_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pure command-template unit test using an explicit synthetic OS wrapper fixture (not a live isolation proof)."""
    import importlib.resources as _ires, tomllib
    from ck_runtime.serve import ServeSecurityError, build_serve_plan, launch_serve
    from test_runtime_sandbox_parity import _mini_gguf

    pkg_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]["ck_runtime"]
    assert "templates/*.jinja" in pkg_data and "data/*.txt" in pkg_data
    res_bytes = (_ires.files("ck_runtime") / "templates" / "qwen3-ck-v1.jinja").read_bytes()
    assert hashlib.sha256(res_bytes).hexdigest() == QWEN3_CK_V1_TEMPLATE_SHA256

    import socket as _sock
    model_p = tmp_path / "qwen3_tpl.gguf"; model_p.write_bytes(_mini_gguf())
    ck_home = tmp_path / "ck_home"
    with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as _ps:
        _ps.bind(("127.0.0.1", 0)); free_port = int(_ps.getsockname()[1])

    # Missing OS wrapper MUST fail closed in build_serve_plan.
    with monkeypatch.context() as mp_none:
        mp_none.setattr(serve, "detect_egress_wrapper", lambda *a, **kw: None)
        with pytest.raises(ServeSecurityError, match="OS zero-egress wrapper"):
            build_serve_plan(model_path=model_p, port=free_port, ck_home=ck_home, llama_server_bin=sys.executable)

    # Explicit synthetic OS wrapper fixture for deterministic template/argv/env unit assertions.
    synthetic_wrap = (
        ("unshare", ["/usr/bin/unshare", "-r", "-n", "-m", "-p", "-f", "--mount-proc", "--"])
        if sys.platform.startswith("linux")
        else ("sandbox-exec", ["/usr/bin/sandbox-exec", "-p", serve.MACOS_SANDBOX_PROFILE])
    )
    monkeypatch.setattr(serve, "detect_egress_wrapper", lambda *a, **kw: synthetic_wrap)
    plan = build_serve_plan(model_path=model_p, port=free_port, ck_home=ck_home, llama_server_bin=sys.executable)
    tpl_path = Path(plan["chat_template_path"])

    # R3-6: Stripping all template fields/flags/env from serve plan MUST fail closed unconditionally!
    stripped = copy.deepcopy(plan)
    stripped.pop("chat_template_path", None); stripped.pop("chat_template_file", None); stripped.pop("chat_template_sha256", None)
    stripped["_exec_env"].pop("LLAMA_ARG_CHAT_TEMPLATE_FILE", None)
    av = list(stripped["_exec_argv"])
    ti = av.index("--chat-template-file")
    stripped["_exec_argv"] = av[:ti] + av[ti + 2 :]
    with pytest.raises(ServeSecurityError, match="chat_template_sha256"):
        launch_serve(stripped)

    # Group/world-writable template file or parent directory rejected (cross-UID TOCTOU hardening)
    os.chmod(tpl_path, 0o620)
    with pytest.raises(ServeSecurityError, match="group/world-writable"):
        launch_serve(plan)
    os.chmod(tpl_path, 0o600)
    os.chmod(tpl_path.parent, 0o720)
    with pytest.raises(ServeSecurityError, match="group/world-writable"):
        launch_serve(plan)
    os.chmod(tpl_path.parent, 0o700)

    # Tampered template, symlinked template, inline --chat-template, env override, and duplicate flag all fail closed
    tpl_path.write_bytes(res_bytes + b"\n# tampered\n")
    with pytest.raises(ServeSecurityError, match="chat template verification failed"):
        launch_serve(plan)
    real_copy = tmp_path / "copy.jinja"; real_copy.write_bytes(res_bytes)
    tpl_path.unlink(); tpl_path.symlink_to(real_copy)
    with pytest.raises(ServeSecurityError, match="chat template verification failed"):
        launch_serve(plan)
    tpl_path.unlink(); tpl_path.write_bytes(res_bytes); os.chmod(tpl_path, 0o600)

    for bad_plan, pat in (
        ({**copy.deepcopy(plan), "_exec_argv": [*plan["_exec_argv"], "--chat-template", "{{ messages }}"]}, "--chat-template"),
        ({**copy.deepcopy(plan), "_exec_env": {**plan["_exec_env"], "LLAMA_ARG_CHAT_TEMPLATE": "evil"}}, "LLAMA_ARG_CHAT_TEMPLATE"),
        ({**copy.deepcopy(plan), "_exec_argv": [*plan["_exec_argv"], "--chat-template-file", str(tpl_path)]}, "duplicate --chat-template-file"),
    ):
        with pytest.raises(ServeSecurityError, match=pat):
            launch_serve(bad_plan)

    called: list[list[str]] = []
    monkeypatch.setattr(serve.subprocess, "run", lambda argv, **kw: (called.append(list(argv)), type("R", (), {"returncode": 0})())[1])
    assert launch_serve(plan) == 0 and len(called) == 1


def test_r2_item8_live_zero_egress_wrapper_launch_serve_integration(tmp_path: Path) -> None:
    """Live zero-egress integration test (no mocked wrapper or subprocess.run); fails closed under CK_CI_STRICT."""
    import socket as _sock
    from ck_runtime.serve import build_serve_plan, launch_serve
    from test_runtime_sandbox_parity import _mini_gguf

    tmp_path.mkdir(parents=True, exist_ok=True)
    model_p = tmp_path / "qwen3_live.gguf"; model_p.write_bytes(_mini_gguf())
    ck_home = tmp_path / "ck_home_live"
    (ck_home / "runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(ck_home, 0o700); os.chmod(ck_home / "runtime", 0o700)
    marker_p = ck_home / "runtime" / "live_zero_egress.ok"

    fake_srv = tmp_path / "live_zero_egress_probe.py"
    fake_srv.write_text(
        f"#!{sys.executable}\n"
        "import hashlib, pathlib, socket, sys\n"
        "try:\n"
        "    s = socket.create_connection(('1.1.1.1', 443), timeout=1.0)\n"
        "    s.close()\n"
        "    raise SystemExit(91)\n"
        "except OSError:\n"
        "    pass\n"
        "tpl = pathlib.Path(sys.argv[sys.argv.index('--chat-template-file') + 1])\n"
        f"assert hashlib.sha256(tpl.read_bytes()).hexdigest() == {QWEN3_CK_V1_TEMPLATE_SHA256!r}\n"
        f"pathlib.Path({str(marker_p)!r}).write_text('LIVE_ISOLATION_OK', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_srv.chmod(0o755)

    with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as _ps:
        _ps.bind(("127.0.0.1", 0)); free_port = int(_ps.getsockname()[1])

    live_wrapper = serve.detect_egress_wrapper(
        ck_home,
        ro_bind_paths=[model_p.resolve(), *serve._collect_binary_ro_binds(str(fake_srv))],
        host="127.0.0.1",
        port=free_port,
    )
    if live_wrapper is None:
        msg = "no functional OS zero-egress wrapper (bwrap/unshare/sandbox-exec) detected on this host; set CK_CI_STRICT=1 to fail closed"
        if _is_ci_strict():
            pytest.fail(msg)
        pytest.skip(msg)

    plan = build_serve_plan(model_path=model_p, port=free_port, ck_home=ck_home, llama_server_bin=str(fake_srv))
    assert plan["egress_isolated"] is True and plan["egress_isolation_kind"] == live_wrapper[0]
    assert launch_serve(plan) == 0
    assert marker_p.read_text(encoding="utf-8") == "LIVE_ISOLATION_OK"


def test_r2_item8_ci_strict_truthiness_and_missing_wrapper_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CK_CI_STRICT truthiness parsing and fail-closed vs skip policy when no OS wrapper exists."""
    for truthy in ("1", "true", "TRUE", "True", "yes", "YES", " 1 "):
        monkeypatch.setenv("CK_CI_STRICT", truthy)
        assert _is_ci_strict() is True
    for falsy in ("", "0", "false", "FALSE", "no", "NO", "   "):
        monkeypatch.setenv("CK_CI_STRICT", falsy)
        assert _is_ci_strict() is False
    monkeypatch.delenv("CK_CI_STRICT", raising=False)
    assert _is_ci_strict() is False

    monkeypatch.setattr(serve, "detect_egress_wrapper", lambda *a, **kw: None)
    monkeypatch.setenv("CK_CI_STRICT", "1")
    with pytest.raises(pytest.fail.Exception, match="no functional OS zero-egress wrapper"):
        test_r2_item8_live_zero_egress_wrapper_launch_serve_integration(tmp_path / "strict")
    monkeypatch.setenv("CK_CI_STRICT", "0")
    with pytest.raises(pytest.skip.Exception, match="no functional OS zero-egress wrapper"):
        test_r2_item8_live_zero_egress_wrapper_launch_serve_integration(tmp_path / "non_strict")
