# SPDX-License-Identifier: Apache-2.0
"""Workstream C3 unit + negative/tamper tests: ck-verifier HMAC channel & pure_cpu oracle, unified qwen3-ck-v1.jinja, canonical SCRUB-01..08, merge.py single-thread BLAS guard, and Track C C-01..C-07 receipt chain binding."""

from __future__ import annotations

import copy, hashlib, importlib.util, json, os, secrets, subprocess, sys
from pathlib import Path
from typing import Any

import pytest

from ck_core.crypto import ed25519_pubkey_from_seed, z32_encode
from ck_eval import decontaminate, sandbox
from ck_eval.drill import (
    REQUIRED_GATES, bind_drill_receipts, compute_host_isolation_attestation_blake3,
    verify_drill_receipts, verify_drill_report,
)
from ck_eval.sandbox import (
    CANONICAL_SDK_BASELINE, MAX_VERDICT_JSON_BYTES, VERDICT_FILE_CONTAINER_PATH,
    VERDICT_KEY_CONTAINER_PATH, VERDICT_TMPFS_MOUNT, SandboxConfig, SandboxSecurityError,
    build_sandbox_plan, compute_verdict_hmac, evaluate_pure_cpu_host_oracle, execute_sandbox_plan,
    read_verdict_file_nofollow, verify_authenticated_verdict, verify_sandbox_receipt,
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
        candidate_patch_sha256="c" * 64,
    )
    assert plan.verifier_cmd is not None and plan.verifier_verdict_read_cmd is not None
    ver_joined = " ".join(plan.verifier_cmd)
    cand_joined = " ".join(plan.candidate_cmd)

    # Secret bytes MUST NEVER appear in argv or env of either container!
    assert secret_hex not in ver_joined and secret_hex not in cand_joined
    # Verifier has /run/ck-verdict tmpfs (mode=0700,U) and read-only /run/ck-verdict-key/verdict.key
    assert VERDICT_TMPFS_MOUNT in plan.verifier_cmd
    assert f"{vk.resolve()}:{VERDICT_KEY_CONTAINER_PATH}:ro" in plan.verifier_cmd
    assert f"CK_VERDICT_KEY_FILE={VERDICT_KEY_CONTAINER_PATH}" in plan.verifier_cmd
    assert f"CK_VERDICT_FILE={VERDICT_FILE_CONTAINER_PATH}" in plan.verifier_cmd

    # Candidate MUST have ZERO references to verdict.key, /run/ck-verdict, or verdict env vars
    for forbidden in ("verdict.key", "/run/ck-verdict", "/run/ck-verdict-key", "CK_VERDICT_KEY_FILE", "CK_VERDICT_FILE"):
        assert forbidden not in cand_joined

    # Candidate entrypoint itself fails closed when CK_VERDICT_KEY_FILE is injected
    ent_src = CANDIDATE_ENTRYPOINT.read_text(encoding="utf-8")
    assert "CK_VERDICT_KEY_FILE" in ent_src and "/run/ck-verdict" in ent_src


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
    c01_b3 = compute_host_isolation_attestation_blake3(receipts["C-01"]["host_isolation_attestation"])
    assert receipts["C-01"]["host_isolation_attestation_blake3"] == c01_b3
    for gid in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"):
        assert receipts[gid]["c01_attestation_blake3"] == c01_b3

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

    # 4. Unsigned receipts (both gate_signature and bundle_signature stripped) fail closed!
    unsigned_only = bind_drill_receipts(raw_unsig, runner_seed_hex=None)
    sc_unsig = verify_drill_report(unsigned_only, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_unsig.passed is False and all(sc_unsig.gates[g] is False for g in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"))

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

    # 7. Bundle-signature-only (without per-gate gate_signature) passes cleanly, AND gate-signature-only (without bundle_signature) passes cleanly!
    bundle_only = copy.deepcopy(receipts)
    for gid in ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07"):
        bundle_only[gid].pop("gate_signature")
    # Re-sign bundle over gate objects without gate_signature
    import blake3 as _b3
    from ck_core.crypto import b64url_encode_nopad, ed25519_sign
    from ck_core.jcs import canonicalize_jcs
    from ck_eval.drill import DRILL_BUNDLE_SIG_DOMAIN
    bs = copy.deepcopy(bundle_only["bundle_signature"])
    bs["gate_digests"] = {g: _b3.blake3(canonicalize_jcs(bundle_only[g])).hexdigest() for g in REQUIRED_GATES}
    unsigned_bs = {k: v for k, v in bs.items() if k != "sig"}
    bs["sig"] = b64url_encode_nopad(ed25519_sign(bytes.fromhex(RUNNER_SEED), DRILL_BUNDLE_SIG_DOMAIN + canonicalize_jcs(unsigned_bs)))
    bundle_only["bundle_signature"] = bs
    assert verify_drill_report(bundle_only, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}).passed is True

    gate_only = copy.deepcopy(receipts)
    gate_only.pop("bundle_signature")
    assert verify_drill_report(gate_only, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}).passed is True

    # 8. Tampered C-01.host_isolation_attestation_blake3 rejected fail-closed!
    bad_c1_b3 = copy.deepcopy(receipts)
    bad_c1_b3["C-01"]["host_isolation_attestation_blake3"] = "1" * 64
    sc_c1 = verify_drill_report(bad_c1_b3, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk})
    assert sc_c1.passed is False and sc_c1.gates["C-01"] is False
    assert base_ts > 0
