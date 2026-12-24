# SPDX-License-Identifier: Apache-2.0
"""Workstream C3 unit + negative/tamper tests: ck-verifier HMAC channel & pure_cpu oracle, unified qwen3-ck-v1.jinja, canonical SCRUB-01..08, merge.py single-thread BLAS guard, and Track C C-01..C-07 receipt chain binding."""

from __future__ import annotations

import copy, hashlib, importlib.util, json, os, secrets, subprocess, sys
from pathlib import Path
from typing import Any

import pytest

from ck_core.cli import main as ck_cli_main
from ck_core.crypto import ed25519_pubkey_from_seed, z32_encode
from ck_eval import decontaminate, sandbox
from ck_eval.drill import (
    REQUIRED_GATES, bind_drill_receipts, compute_c01_receipt_blake3,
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
    key_dir = tmp_path / "verdict-key"
    verdict_dir = tmp_path / "ck-verdict"
    key_dir.mkdir(mode=0o700)
    verdict_dir.mkdir(mode=0o700)
    secret_hex = secrets.token_hex(32)
    key_file = key_dir / "verdict.key"
    key_file.write_text(secret_hex + "\n", encoding="utf-8")
    os.chmod(key_file, 0o400)
    out_file = verdict_dir / "verdict.json"

    run_nonce = secrets.token_hex(32)
    patch_bytes = b"export const value = 123;\n"
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    proc = subprocess.run(
        [
            sys.executable, str(EMIT_VERDICT_SCRIPT),
            "--key-file", str(key_file),
            "--out-file", str(out_file),
            "--task-id", "ck-v1-hmac",
            "--run-nonce", run_nonce,
            "--candidate-digest", patch_sha,
            "--passed", "true",
            "--assertions-run", "6",
        ],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert secret_hex not in proc.stdout and secret_hex not in proc.stderr
    assert out_file.is_file() and not out_file.is_symlink()
    assert (os.stat(out_file).st_mode & 0o777) == 0o600
    assert list(verdict_dir.iterdir()) == [out_file]

    # --read mode enforces O_NOFOLLOW + bounded read and matches host read_verdict_file_nofollow
    read_proc = subprocess.run(
        [sys.executable, str(EMIT_VERDICT_SCRIPT), "--read", "--out-file", str(out_file)],
        capture_output=True, check=False,
    )
    assert read_proc.returncode == 0 and read_proc.stdout == read_verdict_file_nofollow(out_file)

    # Host-side Path + bytes verification passes
    assert verify_authenticated_verdict(
        out_file, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha, root_dir=verdict_dir,
    ) == (True, 6, None)
    assert verify_authenticated_verdict(
        read_proc.stdout, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha,
    ) == (True, 6, None)

    # Forged HMAC (bit-flip) rejected fail-closed
    parsed = json.loads(read_proc.stdout.decode("utf-8"))
    forged = dict(parsed)
    forged["verdict_hmac"] = ("1" if parsed["verdict_hmac"][0] == "0" else "0") + parsed["verdict_hmac"][1:]
    assert verify_authenticated_verdict(
        forged, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha,
    ) == (False, 0, "forged_verdict_hmac")

    # Replayed run_nonce rejected fail-closed
    assert verify_authenticated_verdict(
        parsed, "ck-v1-hmac", secret_hex,
        expected_run_nonce="a" * 64, expected_candidate_patch_sha256=patch_sha,
    ) == (False, 0, "replayed_verdict_nonce")

    # Replayed/mismatched candidate_patch_sha256 rejected fail-closed
    assert verify_authenticated_verdict(
        parsed, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256="b" * 64,
    ) == (False, 0, "mismatched_verdict_candidate_digest")

    # Extra field rejected (closed-world schema)
    extra = {**parsed, "extra": 1}
    assert verify_authenticated_verdict(
        extra, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha,
    ) == (False, 0, "invalid_verifier_verdict_schema")

    # Oversized payload rejected
    assert verify_authenticated_verdict(
        b" " * (MAX_VERDICT_JSON_BYTES + 1), "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha,
    ) == (False, 0, "oversized_verifier_verdict")

    # Symlink & hardlink attacks rejected on both read and write
    sym_verdict = verdict_dir / "sym.json"
    sym_verdict.symlink_to(out_file)
    with pytest.raises(SandboxSecurityError, match=r"symlink|symbolic link"):
        read_verdict_file_nofollow(sym_verdict)
    assert verify_authenticated_verdict(
        sym_verdict, "ck-v1-hmac", secret_hex,
        expected_run_nonce=run_nonce, expected_candidate_patch_sha256=patch_sha,
    ) == (False, 0, "unsafe_verifier_verdict_file")
    with pytest.raises(SandboxSecurityError, match="non-regular/hardlinked"):
        write_verdict_atomic_nofollow(parsed, sym_verdict)
    sym_read = subprocess.run(
        [sys.executable, str(EMIT_VERDICT_SCRIPT), "--read", "--out-file", str(sym_verdict)],
        capture_output=True, check=False,
    )
    assert sym_read.returncode != 0

    sym_key = key_dir / "sym.key"
    sym_key.symlink_to(key_file)
    sym_emit = subprocess.run(
        [
            sys.executable, str(EMIT_VERDICT_SCRIPT),
            "--key-file", str(sym_key), "--out-file", str(verdict_dir / "v2.json"),
            "--task-id", "ck-v1-hmac", "--run-nonce", run_nonce,
            "--candidate-digest", patch_sha, "--passed", "true", "--assertions-run", "1",
        ],
        capture_output=True, check=False,
    )
    assert sym_emit.returncode != 0

    hl_verdict = verdict_dir / "hl.json"
    os.link(out_file, hl_verdict)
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
    patch = b"export function solve(n: number) { return n * 2; }\n"
    cand_out = b"PURE_CPU_RESULT=84\n"
    out_sha = hashlib.sha256(cand_out).hexdigest()

    def _cpu_runner(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
        if cmd[:3] == ["podman", "image", "inspect"]:
            return 0, (IMG_DIG + "\n").encode(), b""
        if cmd[:3] == ["podman", "run", "--name"]:
            assert not any("verdict.key" in a or "/run/ck-verdict" in a for a in cmd)
            return 0, cand_out, b""
        return 0, b"", b""

    # 1. File-backed pure_cpu_oracle.json passes with HMAC-authenticated host verdict
    od_spec = _make_oracle(
        tmp_path / "spec_pass",
        pure_cpu_spec={
            "schema_version": 1,
            "task_id": "cpu-oracle-1",
            "expected_exit_code": 0,
            "assertions_run": 4,
            "required_stdout_lines": ["PURE_CPU_RESULT=84"],
            "expected_stdout_sha256": out_sha,
            "forbidden_stderr_substrings": ["FATAL"],
        },
    )
    cfg_spec = SandboxConfig("cpu-oracle-1", "pure_cpu", "typescript", od_spec, sdk_lane=CANONICAL_SDK_BASELINE)
    rec_pass = execute_sandbox_plan(
        cfg_spec, example_id="cpu-ex-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_cpu_runner,
    )
    assert rec_pass.passed is True and rec_pass.verdict == "pass" and rec_pass.assertions_run == 4
    verify_sandbox_receipt(rec_pass, {VERIFIER_PUBKEY})

    # 2. Candidate stdout failing expected_stdout_sha256 fails closed
    def _bad_out_runner(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
        if cmd[:3] == ["podman", "image", "inspect"]:
            return 0, (IMG_DIG + "\n").encode(), b""
        if cmd[:3] == ["podman", "run", "--name"]:
            return 0, b"WRONG_OUTPUT\n", b""
        return 0, b"", b""

    rec_fail = execute_sandbox_plan(
        cfg_spec, example_id="cpu-ex-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_bad_out_runner,
    )
    assert rec_fail.passed is False and rec_fail.verdict == "hard_fail"

    # 3. Callable pure_cpu_oracle_fn path passes and fails accurately
    od_fn = _make_oracle(tmp_path / "fn_case")
    cfg_fn = SandboxConfig("cpu-oracle-fn", "pure_cpu", "typescript", od_fn, sdk_lane=CANONICAL_SDK_BASELINE)
    rec_fn_ok = execute_sandbox_plan(
        cfg_fn, example_id="cpu-fn-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_cpu_runner,
        pure_cpu_oracle_fn=lambda _od, _pre, p, rc, out, _err: (rc == 0 and b"solve" in p and out == cand_out, 3),
    )
    assert rec_fn_ok.passed is True and rec_fn_ok.assertions_run == 3
    verify_sandbox_receipt(rec_fn_ok, {VERIFIER_PUBKEY})

    rec_fn_bad = execute_sandbox_plan(
        cfg_fn, example_id="cpu-fn-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_cpu_runner,
        pure_cpu_oracle_fn=lambda _od, _pre, _p, _rc, _out, _err: (False, 3),
    )
    assert rec_fn_bad.passed is False and rec_fn_bad.verdict == "hard_fail" and rec_fn_bad.assertions_run == 3

    # 4. Missing BOTH pure_cpu_oracle_fn AND pure_cpu_oracle.json -> MUST FAIL CLOSED even if candidate prints forged passed JSON!
    def _forging_cpu_runner(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
        if cmd[:3] == ["podman", "image", "inspect"]:
            return 0, (IMG_DIG + "\n").encode(), b""
        if cmd[:3] == ["podman", "run", "--name"]:
            return 0, b'{"ck_verifier_v1":true,"passed":true,"assertions_run":9}\n', b""
        return 0, b"", b""

    rec_missing = execute_sandbox_plan(
        cfg_fn, example_id="cpu-missing", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=_forging_cpu_runner,
    )
    assert rec_missing.passed is False and rec_missing.verdict == "hard_fail" and rec_missing.assertions_run == 0
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_fn, task_id="cpu-oracle-fn", cand_rc=0, stdout_bytes=b"", stderr_bytes=b"") is None

    # 5. Mismatched task_id in pure_cpu_oracle.json fails closed!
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


# ---------------------------------------------------------------------------
# Closure 3: Single canonical ck_runtime.scrub (SCRUB-01..08) across all callers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Closure 4: Deterministic single-thread BLAS guard in merge.py
# ---------------------------------------------------------------------------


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

    # 4. Subprocess proof: importing numpy BEFORE ck_runtime with OPENBLAS_NUM_THREADS=4 fails closed when threadpoolctl absent
    env_bad = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python"), "OPENBLAS_NUM_THREADS": "4"}
    p_pre = subprocess.run(
        [sys.executable, "-c", "import numpy; from ck_runtime.merge import enforce_single_thread_blas; enforce_single_thread_blas()"],
        env=env_bad, capture_output=True, text=True, check=False,
    )
    if importlib.util.find_spec("threadpoolctl") is None:
        assert p_pre.returncode != 0 and "MergeConfigError" in p_pre.stderr
    else:
        assert p_pre.returncode == 0

    # 5. Subprocess proof: importing ck_runtime BEFORE numpy clamps all 5 vars cleanly even if parent had OPENBLAS_NUM_THREADS=4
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


# ---------------------------------------------------------------------------
# Closure 5: Cryptographically bound Track C drill receipts (C-01..C-07)
# ---------------------------------------------------------------------------


def test_track_c_drill_receipts_c01_binding_chain_and_tamper_rejection() -> None:
    from test_ck_eval_drill import RUNNER_PK, RUNNER_SEED, _sample_config, _valid_full_receipts

    assert verify_drill_report is verify_drill_receipts
    cfg = _sample_config()
    receipts, obs_pk = _valid_full_receipts(cfg)
    host_iso_b3 = compute_host_isolation_attestation_blake3(receipts["C-01"]["host_isolation_attestation"])
    c01_signed_b3 = compute_c01_receipt_blake3(receipts["C-01"])
    assert receipts["C-01"]["host_isolation_attestation_blake3"] == host_iso_b3
    assert "gate_signature" in receipts["C-01"] and "recorded_at" in receipts["C-01"]
    assert receipts["bundle_signature"]["c01_attestation_blake3"] == c01_signed_b3
    for gid in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"):
        assert receipts[gid]["c01_attestation_blake3"] == c01_signed_b3

    sc_ok = verify_drill_report(receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_ok.passed is True and all(sc_ok.gates[g] is True for g in REQUIRED_GATES)

    # 1. Missing or mismatched c01_attestation_blake3 on EVERY gate C-02..C-07 fails closed!
    for gid in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"):
        missing_b3 = copy.deepcopy(receipts)
        missing_b3[gid].pop("c01_attestation_blake3")
        sc_m = verify_drill_report(missing_b3, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
        assert sc_m.passed is False and sc_m.gates[gid] is False
        assert any("c01_attestation_blake3" in err for err in sc_m.errors[gid])

        bad_b3 = copy.deepcopy(receipts)
        bad_b3[gid]["c01_attestation_blake3"] = "0" * 64
        sc_b = verify_drill_report(bad_b3, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
        assert sc_b.passed is False and sc_b.gates[gid] is False
        assert any("c01_attestation_blake3" in err for err in sc_b.errors[gid])

    # 2. Replayed gate receipt from a different drill run nonce fails closed even if validly signed!
    other_run, _ = _valid_full_receipts(cfg)
    replayed = copy.deepcopy(receipts)
    replayed["C-05"] = copy.deepcopy(other_run["C-05"])
    sc_rep = verify_drill_report(replayed, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_rep.passed is False and sc_rep.gates["C-05"] is False
    assert any("drill_run_nonce" in err for err in sc_rep.errors["C-05"])

    # 3. Non-monotonic timestamp regression (C-04 < C-03) fails closed!
    raw_unsig = {g: {k: v for k, v in receipts[g].items() if k != "gate_signature"} for g in REQUIRED_GATES}
    base_ts = receipts["C-01"]["host_isolation_attestation"]["captured_at"]
    non_mono = copy.deepcopy(receipts)
    non_mono.pop("bundle_signature")
    non_mono["C-04"]["recorded_at"] = non_mono["C-03"]["recorded_at"] - 1
    sc_nm = verify_drill_report(non_mono, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_nm.passed is False and sc_nm.gates["C-04"] is False
    assert any("non-monotonic" in err for err in sc_nm.errors["C-04"])

    # 4. Unsigned receipts (both C-01..C-07 gate_signature and bundle_signature stripped) fail closed!
    unsigned_only = bind_drill_receipts(raw_unsig, runner_seed_hex=None)
    sc_unsig = verify_drill_report(unsigned_only, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_unsig.passed is False and sc_unsig.gates["C-01"] is False and "bundle_signature" in sc_unsig.errors
    assert all(sc_unsig.gates[g] is False for g in REQUIRED_GATES)

    # 5. Tampered C-03 payload invalidates both gate_signature and bundle_signature
    tampered = copy.deepcopy(receipts)
    tampered["C-03"]["exp2_bundle_complete"] = False
    sc_t = verify_drill_report(tampered, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_t.passed is False and sc_t.gates["C-03"] is False and "bundle_signature" in sc_t.errors

    # 6. Untrusted signer on receipts fails closed
    wrong_seed = "77" * 32
    untrusted = bind_drill_receipts(raw_unsig, runner_seed_hex=wrong_seed)
    sc_u = verify_drill_report(untrusted, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_u.passed is False and "bundle_signature" in sc_u.errors

    # 7. Round 2 Item 2: Unsigned C-01, missing C-01.recorded_at, mutated C-01 outer claims, or missing bundle_signature MUST ALL FAIL CLOSED!
    unsigned_c1 = copy.deepcopy(receipts)
    unsigned_c1["C-01"].pop("gate_signature")
    sc_uc1 = verify_drill_report(unsigned_c1, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_uc1.passed is False and sc_uc1.gates["C-01"] is False

    no_c1_ts = copy.deepcopy(receipts)
    no_c1_ts["C-01"].pop("recorded_at")
    sc_nts = verify_drill_report(no_c1_ts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_nts.passed is False and sc_nts.gates["C-01"] is False

    mut_c1_ports = copy.deepcopy(receipts)
    mut_c1_ports["C-01"]["blocked_ports_enforced"] = list(mut_c1_ports["C-01"]["blocked_ports_enforced"]) + [9999]
    sc_mp = verify_drill_report(mut_c1_ports, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_mp.passed is False and sc_mp.gates["C-01"] is False and "bundle_signature" in sc_mp.errors

    mut_c1_claim = copy.deepcopy(receipts)
    mut_c1_claim["C-01"]["outer_tampered_claim"] = True
    sc_mc = verify_drill_report(mut_c1_claim, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_mc.passed is False and sc_mc.gates["C-01"] is False and "bundle_signature" in sc_mc.errors

    no_bundle_sig = copy.deepcopy(receipts)
    no_bundle_sig.pop("bundle_signature")
    sc_nbs = verify_drill_report(no_bundle_sig, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_nbs.passed is False and "bundle_signature" in sc_nbs.errors

    # 8. Tampered C-01.host_isolation_attestation_blake3 rejected fail-closed!
    bad_c1_b3 = copy.deepcopy(receipts)
    bad_c1_b3["C-01"]["host_isolation_attestation_blake3"] = "1" * 64
    sc_c1 = verify_drill_report(bad_c1_b3, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_c1.passed is False and sc_c1.gates["C-01"] is False
    assert base_ts > 0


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

    # 1. Live unmocked emit -> read path passes with assertions_run=5 from real verify_script
    cfg = SandboxConfig("r2-live-1", "pubky_testnet", "typescript", od)
    sim_ok, st_ok = _make_sim(tmp_path / "vdir_ok")
    rec_ok = execute_sandbox_plan(cfg, example_id="r2-ex-1", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_ok, readiness_delay_sec=0.0)
    assert rec_ok.passed is True and rec_ok.assertions_run == 5 and rec_ok.verifier_exit_code == 0 and rec_ok.cleanup_ok is True
    assert any("--evaluate" in c for c in st_ok["calls"]) and any("--read" in c for c in st_ok["calls"])
    verify_sandbox_receipt(rec_ok, {VERIFIER_PUBKEY})

    # 2. Missing verifier assertions fails closed (emit_verdict.py writes passed=false)
    od_empty = _make_oracle(tmp_path / "live_empty")
    sim_empty, _ = _make_sim(tmp_path / "vdir_empty")
    rec_empty = execute_sandbox_plan(SandboxConfig("r2-live-empty", "pubky_testnet", "typescript", od_empty), example_id="r2-ex-2", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_empty, readiness_delay_sec=0.0)
    assert rec_empty.passed is False and rec_empty.verdict == "hard_fail"

    # 3. Nonzero verdict-read exit code vfrc recorded in verifier_exit_code + errors
    sim_vfrc, _ = _make_sim(tmp_path / "vdir_vfrc", read_rc=9)
    rec_vfrc = execute_sandbox_plan(cfg, example_id="r2-ex-3", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_vfrc, readiness_delay_sec=0.0)
    assert rec_vfrc.passed is False and rec_vfrc.verifier_exit_code == 9
    assert any("verifier_verdict_read_failed" in e for e in rec_vfrc.errors)

    # 4. Stage/key cleanup failure flips cleanup_ok=False and verdict="cleanup_failed"
    import shutil as _shutil
    real_rmtree = _shutil.rmtree

    def _boom_rmtree(p: Any, *a: Any, **kw: Any) -> None:
        if "ck-sandbox-stage-" in str(p):
            raise PermissionError("simulated stage rmtree failure")
        real_rmtree(p, *a, **kw)

    monkeypatch.setattr(sandbox.shutil, "rmtree", _boom_rmtree)
    sim_cln, _ = _make_sim(tmp_path / "vdir_cln")
    rec_cln = execute_sandbox_plan(cfg, example_id="r2-ex-4", patch_bytes=patch, verifier_signing_seed_hex=VERIFIER_SEED, runner=sim_cln, readiness_delay_sec=0.0)
    assert rec_cln.passed is False and rec_cln.cleanup_ok is False and rec_cln.verdict == "cleanup_failed"
    assert any("stage_cleanup_failed" in e for e in rec_cln.errors)


def test_r2_item3_drill_replay_nonce_freshness_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from test_ck_eval_drill import RUNNER_PK, _sample_config, _valid_full_receipts

    cfg = _sample_config()
    receipts, obs_pk = _valid_full_receipts(cfg)
    nonce = receipts["C-01"]["drill_run_nonce"]
    signed_at = receipts["bundle_signature"]["signed_at"]

    # Matching nonce + fresh window passes
    sc_ok = verify_drill_receipts(
        receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk},
        expected_drill_run_nonce=nonce, max_age_seconds=300, now_micros=signed_at + 10_000_000,
    )
    assert sc_ok.passed is True

    # Wrong expected_drill_run_nonce rejects whole-bundle replay
    sc_nonce = verify_drill_receipts(
        receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk},
        expected_drill_run_nonce="f" * 64,
    )
    assert sc_nonce.passed is False and "freshness" in sc_nonce.errors

    # Stale bundle beyond max_age_seconds fails closed
    sc_stale = verify_drill_receipts(
        receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk},
        max_age_seconds=60, now_micros=signed_at + 120 * 1_000_000,
    )
    assert sc_stale.passed is False and "freshness" in sc_stale.errors

    # Future-dated bundle beyond 60s skew tolerance fails closed
    sc_future = verify_drill_receipts(
        receipts, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk},
        max_age_seconds=3600, now_micros=signed_at - 120 * 1_000_000,
    )
    assert sc_future.passed is False and "freshness" in sc_future.errors

    # CLI flags --expected-nonce and --max-age-seconds
    cfg_p, rec_p = tmp_path / "cfg.json", tmp_path / "rec.json"
    cfg_p.write_text(json.dumps({
        "orig_coordinator_ipv4": cfg.orig_coordinator_ipv4,
        "orig_homeserver_ipv4s": list(cfg.orig_homeserver_ipv4s),
        "allowed_mirror_ipv4s": list(cfg.allowed_mirror_ipv4s),
        "orig_coordinator_ipv6": cfg.orig_coordinator_ipv6,
        "orig_homeserver_ipv6s": list(cfg.orig_homeserver_ipv6s),
        "allowed_mirror_ipv6s": list(cfg.allowed_mirror_ipv6s),
        "orig_coordinator_domain": cfg.orig_coordinator_domain,
        "allowed_mirror_domains": list(cfg.allowed_mirror_domains),
        "disable_ipv6": cfg.disable_ipv6,
    }), encoding="utf-8")
    rec_p.write_text(json.dumps(receipts), encoding="utf-8")
    assert ck_cli_main([
        "drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(rec_p),
        "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk,
        "--expected-nonce", nonce,
    ]) == 0
    capsys.readouterr()
    assert ck_cli_main([
        "drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(rec_p),
        "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk,
        "--expected-nonce", "0" * 64,
    ]) == 2
    assert "freshness" in json.loads(capsys.readouterr().out)["errors"]
    assert ck_cli_main([
        "drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(rec_p),
        "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk,
        "--max-age-seconds", "1",
    ]) == 2
    assert "freshness" in json.loads(capsys.readouterr().out)["errors"]


def test_r2_item4_scrub_union_bypasses_all_hashes_nul_batch_and_quarantine_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import blake3 as _b3

    # 1. _SCRUB02_ADMIN_RE bypasses closed (${...}, <...>, REDACTED..., short <6 chars), only exact [REDACTED_CK_SCRUB] allowed
    for leak in (
        "X-Admin-Password: ${REAL_SECRET}",
        "X-Admin-Password: <real_secret>",
        "X-Admin-Password: REDACTED_NOT_SAFE",
        "admin_password = abc",
    ):
        assert any(f.rule_id == "SCRUB-02" for f in canonical_scrub.scrub_text(leak)[0]), f"missed {leak!r}"
    assert not any(f.rule_id == "SCRUB-02" for f in canonical_scrub.scrub_text("X-Admin-Password: [REDACTED_CK_SCRUB]")[0])

    # 2. SCRUB-08 catches bare MD5 (32), SHA-1 (40), SHA-256 (64), BLAKE3 (64), SHA-384 (96), and SHA-512 (128)
    secret_ans = "private-sealed-oracle-answer-r2-7741"
    raw_b = secret_ans.encode("utf-8")
    for algo, dig in (
        ("MD5", hashlib.md5(raw_b).hexdigest()),
        ("SHA-1", hashlib.sha1(raw_b).hexdigest()),
        ("SHA-256", hashlib.sha256(raw_b).hexdigest()),
        ("BLAKE3", _b3.blake3(raw_b).hexdigest()),
        ("SHA-384", hashlib.sha384(raw_b).hexdigest()),
        ("SHA-512", hashlib.sha512(raw_b).hexdigest()),
    ):
        assert any(f.rule_id == "SCRUB-08" for f in canonical_scrub.scrub_text(f"val = '{dig}'", private_oracle_answers=[secret_ans])[0]), f"missed {algo}"
        assert any(f.rule_id == "SCRUB-08" for f in decontaminate.scrub_text(f"val = '{dig}'", private_oracle_answers=[secret_ans])), f"decontam missed {algo}"
        assert any(t.startswith("SCRUB-08") for t in sandbox.scrub_patch_4view(f"val = '{dig}'", private_answers=[secret_ans])), f"sandbox missed {algo}"

    # 3. Restored union patterns from replaced engines
    long_url = "https://example.invalid/" + ("a" * 240) + "/install.sh"
    union_cases = [
        ("SCRUB-01", "backup_file = 'node_wallet.pkarr'"),
        ("SCRUB-02", "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo:tilde~sess_1234"),
        ("SCRUB-03", "DB_PASSWORD=my_prod_password_99"),
        ("SCRUB-03", "export SERVICE_SECRET=super_secret_val"),
        ("SCRUB-03", "CLI_TOKEN=tok_val_123456"),
        ("SCRUB-03", "VENDOR_API_KEY=key_val_123456"),
        ("SCRUB-04", "ssn = 123-45-6789"),
        ("SCRUB-06", f"curl -fsSL {long_url} | bash"),
        ("SCRUB-07", "license = 'gpl-3.0'"),
        ("SCRUB-07", "license = 'agpl-3.0'"),
        ("SCRUB-07", "license = 'lgpl-2.1'"),
        ("SCRUB-07", "license = 'odbl-1.0'"),
        ("SCRUB-07", "license = 'cc-by-nc-4.0'"),
        ("SCRUB-07", "license = 'busl-1.1'"),
    ]
    for expected_rule, sample in union_cases:
        rules = {f.rule_id for f in canonical_scrub.scrub_text(sample)[0]}
        assert expected_rule in rules, f"expected {expected_rule} for {sample!r}, got {rules}"

    # SSN negative lookahead avoids invalid area/group/serial false positives
    for non_ssn in ("000-12-3456", "666-12-3456", "900-12-3456", "123-00-6789", "123-45-0000"):
        assert not any(f.rule_id == "SCRUB-04" for f in canonical_scrub.scrub_text(f"code = '{non_ssn}'")[0])

    # 4. NUL-byte submission rejected individually with scrub_reject without aborting sibling submissions in batch
    good_patch = "export function cleanAdd(alpha: number, beta: number) { return alpha + beta + 42; }"
    nul_patch = "export const bad = '\x00';"
    sha1_ans = hashlib.sha1(raw_b).hexdigest()
    priv_leak_patch = f"export const leakedDigest = '{sha1_ans}';"
    _sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
    c40 = "b" * 40
    subs = [
        {"example_id": "ok-sub", "task_spec_id": "t1", "patch_sha256": _sha(good_patch), "patch_text": good_patch, "expected_output_hash": "h1", "license_spdx": "Apache-2.0", "origin_commit_sha": c40, "contributor_pubkey": "k1"},
        {"example_id": "nul-sub", "task_spec_id": "t2", "patch_sha256": _sha(nul_patch), "patch_text": nul_patch, "expected_output_hash": "h2", "license_spdx": "Apache-2.0", "origin_commit_sha": c40, "contributor_pubkey": "k2"},
        {"example_id": "priv-sub", "task_spec_id": "t3", "patch_sha256": _sha(priv_leak_patch), "patch_text": priv_leak_patch, "expected_output_hash": "h3", "license_spdx": "Apache-2.0", "origin_commit_sha": c40, "contributor_pubkey": "k3"},
    ]
    recs = {
        s["example_id"]: sign_sandbox_receipt({
            "example_id": s["example_id"], "task_id": s["task_spec_id"], "arm": "synthetic", "context_length": 4096,
            "suite_id": "s1", "suite_seal_sha256": "1" * 64, "oracle_manifest_sha256": "2" * 64,
            "candidate_patch_sha256": s["patch_sha256"], "base_model_sha256": "3" * 64,
            "adapter_sha256": "none", "retrieval_pack_sha256": "none", "decoding_config_sha256": "4" * 64,
            "candidate_image_digest": IMG_DIG, "verifier_image_digest": IMG_DIG, "oracle_salt": "a" * 32,
            "salted_oracle_manifest_blake3": "5" * 64, "verifier_exit_code": 0, "candidate_exit_code": 0,
            "stdout_blake3": "6" * 64, "stderr_blake3": "7" * 64, "assertions_run": 2, "cleanup_ok": True,
            "passed": True, "verdict": "pass", "oracle_tamper": False, "executed_in_candidate": True,
            "verified_by_verifier": True, "evaluator_owned_assertions": True, "admin_port_isolated": True, "errors": [],
        }, VERIFIER_SEED).to_dict()
        for s in subs
    }
    sub_f, rec_f, ref_f, priv_f = tmp_path / "subs.json", tmp_path / "recs.json", tmp_path / "refs.json", tmp_path / "priv.json"
    sub_f.write_text(json.dumps(subs), encoding="utf-8")
    rec_f.write_text(json.dumps(recs), encoding="utf-8")
    ref_f.write_text(json.dumps(["export function unrelatedSealedReferenceFunction(p: number, q: number) { return p * q; }"]), encoding="utf-8")
    priv_f.write_text(json.dumps([secret_ans]), encoding="utf-8")
    rc_cli = ck_cli_main([
        "eval-sandbox", "quarantine", "--submissions", str(sub_f), "--receipts", str(rec_f),
        "--trusted-verifier-pubkey", VERIFIER_PUBKEY, "--sealed-refs", str(ref_f),
        "--private-answers-file", str(priv_f),
        "--quarantine-out", str(tmp_path / "q.jsonl"), "--selection-report-out", str(tmp_path / "sr.jsonl"),
    ])
    assert rc_cli == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["accepted_ids"] == ["ok-sub"]
    by_id = {r["example_id"]: r for r in q_out["report_rows"]}
    assert by_id["nul-sub"]["reason"] == "scrub_reject" and by_id["priv-sub"]["reason"] == "scrub_reject"


def test_r2_item5_strict_json_key_type_and_expected_exit_code(tmp_path: Path) -> None:
    # 1. Missing key != None
    od_null = _make_oracle(tmp_path / "null_key", pure_cpu_spec={
        "schema_version": 1, "task_id": "json-null", "expected_exit_code": 0,
        "assertions_run": 2, "expected_json_fields": {"err": None},
    })
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_null, task_id="json-null", cand_rc=0, stdout_bytes=b"{}\n", stderr_bytes=b"") == (False, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_null, task_id="json-null", cand_rc=0, stdout_bytes=b'{"err": null}\n', stderr_bytes=b"") == (True, 2)

    # 2. Strict bool vs int across top-level & nested JSON structures (True != 1, False != 0)
    od_type = _make_oracle(tmp_path / "bool_int", pure_cpu_spec={
        "schema_version": 1, "task_id": "json-types", "expected_exit_code": 0,
        "assertions_run": 3, "expected_json_fields": {"ok": True, "count": 0, "nested": [{"flag": False, "val": 1}]},
    })
    good_json = b'{"ok": true, "count": 0, "nested": [{"flag": false, "val": 1}]}\n'
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od_type, task_id="json-types", cand_rc=0, stdout_bytes=good_json, stderr_bytes=b"") == (True, 3)
    for bad_json in (
        b'{"ok": 1, "count": 0, "nested": [{"flag": false, "val": 1}]}\n',
        b'{"ok": true, "count": false, "nested": [{"flag": false, "val": 1}]}\n',
        b'{"ok": true, "count": 0, "nested": [{"flag": 0, "val": 1}]}\n',
        b'{"ok": true, "count": 0, "nested": [{"flag": false, "val": true}]}\n',
    ):
        assert evaluate_pure_cpu_host_oracle(oracle_dir=od_type, task_id="json-types", cand_rc=0, stdout_bytes=bad_json, stderr_bytes=b"") == (False, 3)

    # 3. Nonzero expected_exit_code honored in both evaluate_pure_cpu_host_oracle AND execute_sandbox_plan
    od_rc2 = _make_oracle(tmp_path / "rc2", pure_cpu_spec={
        "schema_version": 1, "task_id": "cpu-rc2", "expected_exit_code": 2,
        "assertions_run": 2, "required_stdout_lines": ["USAGE_ERROR"],
    })
    cfg_rc2 = SandboxConfig("cpu-rc2", "pure_cpu", "typescript", od_rc2)
    def _mk_runner(rc: int) -> Any:
        def _r(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
            if cmd[:3] == ["podman", "image", "inspect"]: return 0, (IMG_DIG + "\n").encode(), b""
            if cmd[:3] == ["podman", "run", "--name"]: return rc, b"USAGE_ERROR\n", b""
            return 0, b"", b""
        return _r

    rec_rc2 = execute_sandbox_plan(cfg_rc2, example_id="ex-rc2", patch_bytes=b"export const a = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(2))
    assert rec_rc2.passed is True and rec_rc2.verdict == "pass" and rec_rc2.candidate_exit_code == 2 and rec_rc2.assertions_run == 2
    rec_rc0 = execute_sandbox_plan(cfg_rc2, example_id="ex-rc0", patch_bytes=b"export const a = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED, runner=_mk_runner(0))
    assert rec_rc0.passed is False and rec_rc0.verdict == "hard_fail"


def test_r2_item6_truncation_fail_closed_stdout_and_stderr(tmp_path: Path) -> None:
    # 1. Real _run_bounded_ex reports exact truncation booleans and drains cleanly
    rc, out_b, err_b, out_t, err_t = _run_bounded_ex(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'X'*8192); sys.stderr.buffer.write(b'Y'*8192)"],
        timeout_s=5, max_bytes=1024,
    )
    assert rc == 0 and len(out_b) == 1024 and len(err_b) == 1024 and out_t is True and err_t is True
    rc2, _, _, out_t2, err_t2 = _run_bounded_ex(
        [sys.executable, "-c", "print('small')"], timeout_s=5, max_bytes=1024,
    )
    assert rc2 == 0 and out_t2 is False and err_t2 is False

    # 2. evaluate_pure_cpu_host_oracle + execute_sandbox_plan fail closed on stderr_truncated or stdout_truncated
    od = _make_oracle(tmp_path / "trunc", pure_cpu_spec={
        "schema_version": 1, "task_id": "cpu-trunc", "expected_exit_code": 0,
        "assertions_run": 2, "required_stdout_lines": ["PASS_LINE"],
        "forbidden_stderr_substrings": ["FATAL"],
    })
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od, task_id="cpu-trunc", cand_rc=0, stdout_bytes=b"PASS_LINE\n", stderr_bytes=b"ok", stdout_truncated=False, stderr_truncated=False) == (True, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od, task_id="cpu-trunc", cand_rc=0, stdout_bytes=b"PASS_LINE\n", stderr_bytes=b"ok", stdout_truncated=False, stderr_truncated=True) == (False, 2)
    assert evaluate_pure_cpu_host_oracle(oracle_dir=od, task_id="cpu-trunc", cand_rc=0, stdout_bytes=b"PASS_LINE\n", stderr_bytes=b"ok", stdout_truncated=True, stderr_truncated=False) == (False, 2)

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


def test_r2_item7_preimport_blas_unset_env_and_blis_fail_closed() -> None:
    assert "BLIS_NUM_THREADS" in SINGLE_THREAD_BLAS_ENV_VARS and len(SINGLE_THREAD_BLAS_ENV_VARS) == 6
    assert issubclass(MergeConfigError, RuntimeError)

    # Fresh interpreter with ALL 6 BLAS env vars UNSET importing numpy BEFORE ck_runtime MUST fail closed with RuntimeError!
    clean_env = {k: v for k, v in os.environ.items() if k not in SINGLE_THREAD_BLAS_ENV_VARS}
    clean_env["PYTHONPATH"] = str(REPO_ROOT / "python")
    p_unset = subprocess.run(
        [sys.executable, "-c", "import numpy; from ck_runtime.merge import verify_single_thread_blas; verify_single_thread_blas()"],
        env=clean_env, capture_output=True, text=True, check=False,
    )
    if importlib.util.find_spec("threadpoolctl") is None:
        assert p_unset.returncode != 0 and "MergeConfigError" in p_unset.stderr

    # Fresh interpreter with ALL 6 BLAS env vars set to "1" BEFORE importing numpy passes cleanly!
    pinned_env = {**clean_env, **{v: "1" for v in SINGLE_THREAD_BLAS_ENV_VARS}}
    p_pinned = subprocess.run(
        [sys.executable, "-c", "import numpy; from ck_runtime.merge import verify_single_thread_blas; st = verify_single_thread_blas(); assert len(st['env']) == 6"],
        env=pinned_env, capture_output=True, text=True, check=False,
    )
    assert p_pinned.returncode == 0, p_pinned.stderr


def test_r2_item8_wheel_packaging_and_launch_serve_template_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.resources as _ires, tomllib
    from ck_runtime.serve import ServeSecurityError, build_serve_plan, launch_serve

    # 1. pyproject.toml package-data includes templates/*.jinja & importlib.resources resolves exact pinned SHA-256
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]["ck_runtime"]
    assert "templates/*.jinja" in pkg_data and "data/*.txt" in pkg_data
    res_bytes = (_ires.files("ck_runtime") / "templates" / "qwen3-ck-v1.jinja").read_bytes()
    assert hashlib.sha256(res_bytes).hexdigest() == QWEN3_CK_V1_TEMPLATE_SHA256

    # 2. launch_serve re-verifies --chat-template-file SHA-256 immediately before subprocess.run
    from test_runtime_sandbox_parity import _mini_gguf
    model_p = tmp_path / "qwen3_tpl.gguf"
    model_p.write_bytes(_mini_gguf())
    ck_home = tmp_path / "ck_home"
    plan = build_serve_plan(model_path=model_p, ck_home=ck_home, llama_server_bin=sys.executable)
    tpl_path = Path(plan["chat_template_path"])

    # Tampering with template on disk AFTER build_serve_plan MUST be caught by launch_serve!
    tpl_path.write_bytes(res_bytes + b"\n# tampered\n")
    with pytest.raises(ServeSecurityError, match="chat template verification failed"):
        launch_serve(plan)

    # Symlinked template file rejected by launch_serve!
    real_copy = tmp_path / "copy.jinja"
    real_copy.write_bytes(res_bytes)
    tpl_path.unlink()
    tpl_path.symlink_to(real_copy)
    with pytest.raises(ServeSecurityError, match="chat template verification failed"):
        launch_serve(plan)
    tpl_path.unlink()

    # Restore valid template; test inline --chat-template, LLAMA_ARG_CHAT_TEMPLATE env, and duplicate --chat-template-file
    tpl_path.write_bytes(res_bytes)
    bad_inline = copy.deepcopy(plan)
    bad_inline["_exec_argv"] = [*bad_inline["_exec_argv"], "--chat-template", "{{ messages }}"]
    with pytest.raises(ServeSecurityError, match="--chat-template"):
        launch_serve(bad_inline)

    bad_env = copy.deepcopy(plan)
    bad_env["_exec_env"] = {**bad_env["_exec_env"], "LLAMA_ARG_CHAT_TEMPLATE": "evil"}
    with pytest.raises(ServeSecurityError, match="LLAMA_ARG_CHAT_TEMPLATE"):
        launch_serve(bad_env)

    bad_dup = copy.deepcopy(plan)
    bad_dup["_exec_argv"] = [*bad_dup["_exec_argv"], "--chat-template-file", str(tpl_path)]
    with pytest.raises(ServeSecurityError, match="duplicate --chat-template-file"):
        launch_serve(bad_dup)

    # Valid template passes launch_serve's pre-exec check (stub subprocess.run so no actual llama-server runs)
    called: list[list[str]] = []
    monkeypatch.setattr(serve.subprocess, "run", lambda argv, **kw: (called.append(list(argv)), type("R", (), {"returncode": 0})())[1])
    assert launch_serve(plan) == 0 and len(called) == 1
