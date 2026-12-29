# SPDX-License-Identifier: Apache-2.0
"""Adversarial pure-NumPy tests for fail-closed post-merge GGUF quantization and finite-value validation."""

from __future__ import annotations

import hashlib, itertools, json, os, signal, stat, struct, subprocess, sys, time, tracemalloc
from pathlib import Path
from typing import Any

import blake3, jsonschema, numpy as np, pytest

from ck_core.cli import main as ck_main
from ck_core.validators import (
    ArtifactValidationError, GGML_QUANTIZED_FLOAT_FIELDS, GGUF_FILE_TYPE_ALLOWED_TENSORS,
    _check_finite_floats, _check_quantized_finite_scales, parse_gguf_header_fd, validate_gguf_bytes, validate_gguf_fd,
)
from ck_runtime.merge import (
    ALLOWED_QUANTIZE_TYPES, MAX_CHAT_TEMPLATE_BYTES, MAX_CONFIG_JSON_BYTES, MAX_TOKENIZER_CONFIG_JSON_BYTES,
    PURE_QUANTIZE_TYPES, MergeConfigError, _MERGE_VALIDATOR, _checked_remove_tree_nofollow, _open_dir_chain_nofollow,
    _safetensors_base_gguf_kv, merge_adapters, validate_merge_manifest,
)
from ck_runtime.tensor_io import (
    GGUF_TYPE_INT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32, MAX_EAGER_READ_BYTES, TensorData, _check_finite_floats_fast,
    _open_regular_nofollow, parse_gguf_header, parse_safetensors_header_prefix, read_regular_nofollow,
    read_safetensors_tensor_slice_fd, stream_write_gguf_v3, stream_write_safetensors, write_safetensors,
)

REPO_PYTHON = str((Path(__file__).resolve().parent.parent / "python").resolve())
SEED_HEX = "11" * 32


def _qmerge(ads: list[Path], out: Path, base_st: Path, qbin: Path | str, qtype: str = "Q4_0", **kw: Any) -> dict[str, Any]:
    return merge_adapters(ads, out, method="linear", output_kind="merged-model", base_safetensors_path=base_st, quantize_type=qtype, llama_quantize_bin=qbin, **kw)


def _make_base_safetensors(root: Path, *, include_embed: bool = False, embed_rows: int = 32, include_extra_proj: bool = False, seed: int = 42, fname: str = "base.safetensors") -> tuple[Path, str]:
    rng = np.random.default_rng(seed)
    tensors: dict[str, TensorData] = {
        "model.layers.0.self_attn.q_proj.weight": TensorData("F32", (32, 32), rng.standard_normal((32, 32)).astype("<f4").tobytes()),
        "model.norm.weight": TensorData("F32", (32,), np.ones((32,), dtype="<f4").tobytes()),
    }
    if include_embed:
        tensors["model.embed_tokens.weight"] = TensorData("F32", (embed_rows, 32), rng.standard_normal((embed_rows, 32)).astype("<f4").tobytes())
    if include_extra_proj:
        tensors["model.layers.0.self_attn.k_proj.weight"] = TensorData("F32", (32, 32), rng.standard_normal((32, 32)).astype("<f4").tobytes())
    raw = write_safetensors(tensors)
    p = root / fname; p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def _make_base_q4_gguf(root: Path) -> tuple[Path, str]:
    q4_bytes = (struct.pack("<e", 1.0) + (b"\x88" * 16)) * 32
    norm_bytes = np.ones((256,), dtype="<f4").tobytes()
    p = root / "base_q4.gguf"
    kv = {"general.architecture": (GGUF_TYPE_STRING, "qwen3"), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, 2), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32)}
    stream_write_gguf_v3(p, kv, [("blk.0.attn_q.weight", [256, 4], 2, len(q4_bytes)), ("output_norm.weight", [256], 0, len(norm_bytes))], [("blk.0.attn_q.weight", [q4_bytes]), ("output_norm.weight", [norm_bytes])])
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def _make_adapter(root: Path, name: str, base_sha: str, seed: int, d_out: int = 32, d_in: int = 32) -> Path:
    rng = np.random.default_rng(seed)
    a, b = (rng.standard_normal((4, d_in)) * 0.05).astype("<f4"), (rng.standard_normal((d_out, 4)) * 0.05).astype("<f4")
    ad = root / name; ad.mkdir(parents=True, exist_ok=True)
    raw = write_safetensors({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": TensorData("F32", (4, d_in), a.tobytes()), "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": TensorData("F32", (d_out, 4), b.tobytes())}, metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha})
    (ad / "adapter_model.safetensors").write_bytes(raw)
    (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0, "use_rslora": False, "target_modules": ["q_proj"], "bias": "none", "base_model_sha256": base_sha}, indent=2, sort_keys=True), encoding="utf-8")
    return ad


def _write_fake_quantizer(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {REPO_PYTHON!r})\n{body}\n", encoding="utf-8")
    path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


def _build_valid_quantizer_body(*, log_path: Path | None = None, kv_mutator: str = "", tensor_mutator: str = "", pad_4d_dims: bool = False, use_llama_order: bool = False, flood_stdio: bool = False, record_inode_path: Path | None = None, pre_exit_hook: str = "") -> str:
    return f"""
import hashlib, json, os, re, struct, sys
from pathlib import Path
from ck_runtime.tensor_io import GGUF_TYPE_STRING, GGUF_TYPE_UINT32, RawGgufBytes, parse_gguf_header, stream_write_gguf_v3
args = sys.argv[1:]
pure = bool(args and args[0] == "--pure")
if pure: args = args[1:]
in_path, out_path, qtype = Path(args[0]), Path(args[1]), args[2]
raw_in = in_path.read_bytes()
hdr = parse_gguf_header(raw_in, require_v3=True, skip_large_arrays=False, total_size=len(raw_in))
if {flood_stdio!r}:
    for _ in range(80): sys.stdout.write("X" * 65536); sys.stderr.write("X" * 65536)
    sys.stdout.flush(); sys.stderr.flush()
if {str(log_path) if log_path is not None else None!r}:
    Path({str(log_path) if log_path is not None else ''!r}).write_text(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "pure": pure, "qtype": qtype, "in_sha256": hashlib.sha256(raw_in).hexdigest(), "env": dict(os.environ), "stdin_eof": sys.stdin.read() == ""}}), encoding="utf-8")
ft, ggml_t, blk, bpb = {{"Q4_0": (2, 2, 32, 18), "Q8_0": (7, 8, 32, 34), "Q4_K": (15, 12, 256, 144), "Q4_K_M": (15, 12, 256, 144), "Q6_K": (18, 14, 256, 210)}}[qtype]
kv = {{k: (int(hdr["kv_types"][k]), RawGgufBytes(hdr["kv_raw"][k])) for k in hdr["kv_types"]}}
kv["general.file_type"], kv["general.quantization_version"] = (GGUF_TYPE_UINT32, ft), (GGUF_TYPE_UINT32, 2)
{kv_mutator}
tensors_in = list(hdr["tensors"])
if {use_llama_order!r}:
    tensors_in.sort(key=lambda t: (1, int(m.group(1)), m.group(2)) if (m := re.match(r"^blk\\.(\\d+)\\.(.*)$", t["name"])) else (0, -1, t["name"]))
specs, items = [], []
for t in tensors_in:
    name, dims = t["name"], [int(x) for x in t["dims"]]
    out_dims = dims + [1] * (4 - len(dims)) if {pad_4d_dims!r} and len(dims) < 4 else list(dims)
    numel = 1
    for d in dims: numel *= d
    if len(dims) == 1:
        b = struct.pack(f"<{{numel}}f", *([1.0] * numel)); specs.append((name, out_dims, 0, len(b))); items.append((name, [b]))
    else:
        block = (struct.pack("<e", 0.5) + b"\\x77" * 16) if ggml_t == 2 else ((struct.pack("<e", 0.25) + b"\\x01" * 32) if ggml_t == 8 else b"\\x00" * bpb)
        b = block * (numel // blk); specs.append((name, out_dims, ggml_t, len(b))); items.append((name, [b]))
{tensor_mutator}
stream_write_gguf_v3(out_path, kv, specs, items, alignment=32)
{pre_exit_hook}
if {str(record_inode_path) if record_inode_path is not None else None!r}:
    st = os.stat(out_path); Path({str(record_inode_path) if record_inode_path is not None else ''!r}).write_text(json.dumps({{"ino": st.st_ino, "dev": st.st_dev}}), encoding="utf-8")
"""


def test_allowed_quantize_types_align_with_core_validators() -> None:
    for qtype, fts in ALLOWED_QUANTIZE_TYPES.items():
        assert fts and all(ft in GGUF_FILE_TYPE_ALLOWED_TENSORS for ft in fts)
    assert PURE_QUANTIZE_TYPES <= set(ALLOWED_QUANTIZE_TYPES)
    assert {"Q4_0", "Q8_0", "Q4_K", "Q5_0", "Q5_1", "Q6_K"} <= set(ALLOWED_QUANTIZE_TYPES)


def test_quantize_merge_allowlist_env_toctou_free_publish_and_4d_llama_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path, include_embed=True, embed_rows=32, include_extra_proj=True)
    ad1, ad2 = _make_adapter(tmp_path, "ad1", base_sha, seed=1), _make_adapter(tmp_path, "ad2", base_sha, seed=2)
    log_path, inode_path = tmp_path / "quant_log.json", tmp_path / "quant_tmp_inode.json"
    qbin = _write_fake_quantizer(tmp_path / "fake-llama-quantize", _build_valid_quantizer_body(log_path=log_path, pad_4d_dims=True, use_llama_order=True, flood_stdio=True, record_inode_path=inode_path))
    forbidden_vars = (
        ("AWS_SECRET_ACCESS_KEY", "dummy-aws"), ("CK_AUDIT_DUMMY_TOKEN", "dummy-tok"),
        ("LD_AUDIT", "/no/a.so"), ("LD_PRELOAD", "/no/e.so"), ("DYLD_PRINT_LIBRARIES", "1"),
        ("PYTHONHOME", "/no/ph"), ("PYTHONPATH", "/no/pp"), ("HTTP_PROXY", "http://127.0.0.1:9999"),
        ("ALL_PROXY", "socks5://127.0.0.1:9999"), ("CK_TEST_QUANT_LOG", str(log_path)),
    )
    for k, v in forbidden_vars:
        monkeypatch.setenv(k, v)
    unq_rec = merge_adapters([ad1, ad2], tmp_path / "out_unquant", weights=[0.5, 0.5], method="linear", merge_seed_hex=SEED_HEX, output_kind="merged-model", base_safetensors_path=base_st)
    assert "quantize_type" not in unq_rec
    out_dir = tmp_path / "out_q4"
    rec = _qmerge([ad1, ad2], out_dir, base_st, qbin, weights=[0.5, 0.5], merge_seed_hex=SEED_HEX)
    log = json.loads(log_path.read_text(encoding="utf-8"))
    child_env = log["env"]
    assert log["pure"] is True and log["qtype"] == "Q4_0" and log["stdin_eof"] is True
    assert log["in_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]
    assert not any(k in child_env for k, _ in forbidden_vars)
    assert child_env["PATH"] == "/usr/bin:/bin" and child_env["LANG"] == "C.UTF-8" and child_env["LC_ALL"] == "C.UTF-8"
    assert child_env["HF_HUB_OFFLINE"] == "1" and child_env["OMP_NUM_THREADS"] == "1"
    assert child_env["HOME"].startswith(log["cwd"]) and child_env["TMPDIR"].startswith(log["cwd"])
    assert all(a.startswith("/") and not a.startswith("-") for a in log["argv"] if a not in ("--pure", "Q4_0"))
    final_raw = (out_dir / "model.gguf").read_bytes()
    assert validate_gguf_bytes(final_raw, require_v3=True)["file_type"] == 2
    assert rec["quantize_type"] == "Q4_0" and rec["unquantized_gguf_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]
    assert rec["gguf_sha256"] == hashlib.sha256(final_raw).hexdigest() == rec["outputs"]["model.gguf"]["sha256"]
    assert rec["gguf_blake3"] == blake3.blake3(final_raw).hexdigest() == rec["outputs"]["model.gguf"]["blake3"]
    assert json.loads((out_dir / "merge_manifest.json").read_text(encoding="utf-8")) == rec
    qt_inode, pub_st = json.loads(inode_path.read_text(encoding="utf-8")), os.lstat(out_dir / "model.gguf")
    assert (pub_st.st_dev, pub_st.st_ino) != (qt_inode["dev"], qt_inode["ino"]) and not list(out_dir.glob(".ck_quantize_*"))


def test_quantize_merge_relative_and_hyphen_out_dir_and_trusted_bin_lookup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1, log_path = _make_adapter(tmp_path, "ad1", base_sha, seed=11), tmp_path / "rel_log.json"
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body(log_path=log_path))
    monkeypatch.chdir(tmp_path)
    for rel_name in ("rel_out", "-hyphen-out"):
        rec = _qmerge([ad1], Path(rel_name), base_st, qbin)
        assert rec["quantize_type"] == "Q4_0" and (tmp_path / rel_name / "model.gguf").is_file()
        assert all(a.startswith("/") and not a.startswith("-") for a in json.loads(log_path.read_text(encoding="utf-8"))["argv"] if a not in ("--pure", "Q4_0"))
    evil_dir = tmp_path / "evil_path_dir"; evil_dir.mkdir()
    _write_fake_quantizer(evil_dir / "ck-nonexistent-quantizer", _build_valid_quantizer_body())
    monkeypatch.setenv("PATH", f"{evil_dir}:{os.environ.get('PATH', '')}")
    with pytest.raises(MergeConfigError, match="trusted system directories"):
        _qmerge([ad1], tmp_path / "out_evil_path", base_st, "ck-nonexistent-quantizer")
    ww_bin = _write_fake_quantizer(tmp_path / "ww-q", _build_valid_quantizer_body()); ww_bin.chmod(0o757)
    with pytest.raises(MergeConfigError, match="world-writable"):
        _qmerge([ad1], tmp_path / "out_ww", base_st, ww_bin)


def test_quantize_merge_cli_q8_0_from_base_gguf_and_mixed_q4_k(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_gg, base_sha = _make_base_q4_gguf(tmp_path)
    ad1, log_path = _make_adapter(tmp_path, "ad_gg", base_sha, seed=7, d_out=4, d_in=256), tmp_path / "quant_log_cli.json"
    qbin = _write_fake_quantizer(tmp_path / "fake-llama-quantize", _build_valid_quantizer_body(log_path=log_path))
    out_q8 = tmp_path / "out_cli_q8"
    rc = ck_main(["merge", "--adapters", str(ad1), "--out", str(out_q8), "--method", "linear", "--output-kind", "merged-model", "--base-gguf", str(base_gg), "--allow-dequant-merge", "--quantize-type", "Q8_0", "--llama-quantize-bin", str(qbin)])
    assert rc == 0 and json.loads(capsys.readouterr().out)["quantize_type"] == "Q8_0"
    assert validate_gguf_bytes((out_q8 / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 7
    out_q4k = tmp_path / "out_cli_q4k"
    rec_k = merge_adapters([ad1], out_q4k, method="linear", output_kind="merged-model", base_gguf_path=base_gg, allow_dequant_merge=True, quantize_type="Q4_K", llama_quantize_bin=qbin)
    assert rec_k["quantize_type"] == "Q4_K" and json.loads(log_path.read_text(encoding="utf-8"))["pure"] is False
    assert validate_gguf_bytes((out_q4k / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 15


def _assert_pid_reaped(pid_file: Path) -> None:
    gpid, deadline, alive = int(pid_file.read_text(encoding="utf-8").strip()), time.monotonic() + 2.0, True
    while time.monotonic() < deadline:
        try: os.kill(gpid, 0); time.sleep(0.02)
        except ProcessLookupError: alive = False; break
    if alive: os.kill(gpid, signal.SIGKILL)
    assert not alive, f"grandchild PID {gpid} survived process-group kill"


def test_quantize_merge_nonzero_rc_sanitizes_stderr_reap_timeout_and_kills_grandchildren(tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=3)
    bad_bin = _write_fake_quantizer(tmp_path / "fail-quantize", "import sys\nprint('SECRET_CHILD_STDERR_LEAK', file=sys.stderr)\nsys.exit(17)")
    out_dir = tmp_path / "out_fail_rc"
    with pytest.raises(MergeConfigError, match="exited with code 17") as exc_info:
        _qmerge([ad1], out_dir, base_st, bad_bin)
    assert "SECRET_CHILD_STDERR_LEAK" not in str(exc_info.value) and not (out_dir / "model.gguf").exists() and not list(out_dir.glob(".ck_quantize_*"))
    rc = ck_main(["merge", "--adapters", str(ad1), "--out", str(tmp_path / "out_cli_fail"), "--method", "linear", "--output-kind", "merged-model", "--base-safetensors", str(base_st), "--quantize-type", "Q4_0", "--llama-quantize-bin", str(bad_bin)])
    err_out = capsys.readouterr().err
    assert rc == 2 and "exited with code 17" in err_out and "SECRET_CHILD_STDERR_LEAK" not in err_out

    # Round 4 P2: final reap TimeoutExpired must attach __notes__ without masking primary exit code, or fail closed on rc=0.
    real_wait = subprocess.Popen.wait
    def _timeout_on_reap(self: subprocess.Popen[Any], timeout: float | None = None) -> int:
        if timeout == 5.0: raise subprocess.TimeoutExpired(self.args, 5.0)
        return real_wait(self, timeout=timeout)
    monkeypatch.setattr(subprocess.Popen, "wait", _timeout_on_reap)
    with pytest.raises(MergeConfigError, match="exited with code 17") as re_exc:
        _qmerge([ad1], tmp_path / "out_reap_rc", base_st, bad_bin)
    assert any("failed to reap" in n for n in getattr(re_exc.value, "__notes__", ()))
    ok_bin = _write_fake_quantizer(tmp_path / "ok-reap", _build_valid_quantizer_body())
    with pytest.raises(ArtifactValidationError, match="failed to reap"):
        _qmerge([ad1], tmp_path / "out_reap_ok", base_st, ok_bin)
    monkeypatch.setattr(subprocess.Popen, "wait", real_wait)

    pid_file_to = tmp_path / "grand_timeout.pid"
    fork_timeout_bin = _write_fake_quantizer(tmp_path / "fork-timeout", f"import subprocess, sys, time\nfrom pathlib import Path\ngp = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nPath({str(pid_file_to)!r}).write_text(str(gp.pid), encoding='utf-8')\ntime.sleep(60)\n")
    with pytest.raises(MergeConfigError, match="timed out"):
        _qmerge([ad1], tmp_path / "out_fork_to", base_st, fork_timeout_bin, quantize_timeout_sec=0.4)
    _assert_pid_reaped(pid_file_to)
    pid_file_ok = tmp_path / "grand_exit0.pid"
    fork_ok_bin = _write_fake_quantizer(tmp_path / "fork-ok", f"import subprocess, sys\nfrom pathlib import Path\ngp = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nPath({str(pid_file_ok)!r}).write_text(str(gp.pid), encoding='utf-8')\n" + _build_valid_quantizer_body())
    _qmerge([ad1], tmp_path / "out_fork_ok", base_st, fork_ok_bin)
    _assert_pid_reaped(pid_file_ok)


def test_quantize_merge_rejects_fifo_sparse_bomb_symlink_corrupt_and_wrong_ft(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=4)
    target = tmp_path / "external_target.gguf"; target.write_bytes(b"placeholder")
    cases = (
        ("fifo", "import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.mkfifo(args[1])", "non-regular"),
        ("sparse", "args = [a for a in sys.argv[1:] if a != '--pure']\nwith open(args[1], 'wb') as f: f.truncate(128 * 1024 * 1024)", "exceeds cap"),
        ("corrupt", "from pathlib import Path\nargs = [a for a in sys.argv[1:] if a != '--pure']\nPath(args[1]).write_bytes(b'NOT_A_GGUF_FILE' * 8)", None),
        ("wrong_ft", "import shutil\nargs = [a for a in sys.argv[1:] if a != '--pure']\nshutil.copyfile(args[0], args[1])", "general.file_type=0 does not match"),
        ("symlink", f"import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.symlink({str(target)!r}, args[1])", "symlink rejected"),
    )
    for lbl, body, match in cases:
        t0 = time.monotonic()
        with pytest.raises(ArtifactValidationError, match=match):
            _qmerge([ad1], tmp_path / f"out_{lbl}", base_st, _write_fake_quantizer(tmp_path / f"q-{lbl}", body))
        assert time.monotonic() - t0 < 5.0 and not (tmp_path / f"out_{lbl}" / "model.gguf").exists()


def test_quantize_merge_rejects_kv_tensor_tampering_nan_scales_and_non_pure_2d_weights(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path, include_embed=True, embed_rows=32, include_extra_proj=True)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=9)
    for label, mut, match in (
        ("arch", 'kv["general.architecture"] = (GGUF_TYPE_STRING, "attacker-arch")', "mutated invariant metadata"),
        ("type", 'kv["general.type"] = (GGUF_TYPE_STRING, "adapter")', "general.type must be 'model'"),
        ("lic", 'kv["general.license"] = (GGUF_TYPE_STRING, "GPL-3.0-only")', "general.license"),
        ("drop_prov", 'kv.pop("ck.base_model_sha256", None)', "metadata key set diverged"),
        ("extra_kv", 'kv["attacker.injected"] = (GGUF_TYPE_STRING, "pwn")', "metadata key set diverged"),
        ("mut_prov", 'kv["ck.merge_method"] = (GGUF_TYPE_STRING, "tampered")', "mutated invariant metadata"),
        ("bad_qver", 'kv["general.quantization_version"] = (GGUF_TYPE_STRING, "2")', "general.quantization_version"),
    ):
        with pytest.raises(ArtifactValidationError, match=match):
            _qmerge([ad1], tmp_path / f"out_kv_{label}", base_st, _write_fake_quantizer(tmp_path / f"kv-{label}", _build_valid_quantizer_body(kv_mutator=mut)))
        assert not (tmp_path / f"out_kv_{label}" / "model.gguf").exists()
    for label, tmut, match in (
        ("drop", "specs.pop(); items.pop()", "tensor count"),
        ("reshape", "specs[0] = (specs[0][0], [64, 16], specs[0][2], specs[0][3])", "dims"),
        ("reorder", "specs[0], specs[1] = specs[1], specs[0]; items[0], items[1] = items[1], items[0]", "ordering diverged"),
    ):
        with pytest.raises(ArtifactValidationError, match=match):
            _qmerge([ad1], tmp_path / f"out_t_{label}", base_st, _write_fake_quantizer(tmp_path / f"t-{label}", _build_valid_quantizer_body(tensor_mutator=tmut)))
    nan_q4_mut = "for i, (nm, ch) in enumerate(items):\n    if nm == 'blk.0.attn_q.weight': ba = bytearray(ch[0]); ba[0:2] = struct.pack('<H', 0x7E00); items[i] = (nm, [bytes(ba)])"
    with pytest.raises(ArtifactValidationError, match="non-finite F16 scale"):
        _qmerge([ad1], tmp_path / "out_nan_q4", base_st, _write_fake_quantizer(tmp_path / "nan-q4", _build_valid_quantizer_body(tensor_mutator=nan_q4_mut)))
    f32_emb_mut = "for i, (nm, dm, gt, nb) in enumerate(specs):\n    if nm == 'token_embd.weight': b = struct.pack('<1024f', *([0.1]*1024)); specs[i] = (nm, dm, 0, len(b)); items[i] = (nm, [b])"
    non_pure_bin = _write_fake_quantizer(tmp_path / "non-pure", _build_valid_quantizer_body(tensor_mutator=f32_emb_mut))
    with pytest.raises(ArtifactValidationError, match="pure --quantize-type Q4_0 requires ggml_type=2"):
        _qmerge([ad1], tmp_path / "out_non_pure", base_st, non_pure_bin)
    rng = np.random.default_rng(123)
    raw_k = write_safetensors({"model.layers.0.self_attn.q_proj.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()), "model.embed_tokens.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()), "model.norm.weight": TensorData("F32", (256,), np.ones((256,), dtype="<f4").tobytes())})
    base_k = tmp_path / "base_k.safetensors"; base_k.write_bytes(raw_k)
    ad_k = _make_adapter(tmp_path, "ad_k", hashlib.sha256(raw_k).hexdigest(), seed=13, d_out=4, d_in=256)
    with pytest.raises(ArtifactValidationError, match="requires quantized ggml_type"):
        _qmerge([ad_k], tmp_path / "out_non_quant_k", base_k, non_pure_bin, qtype="Q4_K_M")
    tok_root = tmp_path / "tok_base"; tok_root.mkdir()
    tok_st, tok_sha = _make_base_safetensors(tok_root, include_embed=True, embed_rows=4)
    (tok_root / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 4}), encoding="utf-8")
    (tok_root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": [{"id": 2, "content": "<|im_start|>", "special": True}]}), encoding="utf-8")
    (tok_root / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages[0]['content'] }}"}), encoding="utf-8")
    ad_tok = _make_adapter(tok_root, "ad_tok", tok_sha, seed=17)
    with pytest.raises(ArtifactValidationError, match="mutated invariant metadata key 'tokenizer.chat_template'"):
        _qmerge([ad_tok], tmp_path / "out_mut_tpl", tok_st, _write_fake_quantizer(tmp_path / "mut-tpl", _build_valid_quantizer_body(kv_mutator='kv["tokenizer.chat_template"] = (GGUF_TYPE_STRING, "ATTACKER")')))


def test_quantize_merge_checked_staging_cleanup_deep_tree_and_error_fd_leaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ext = tmp_path / "external_keep.txt"; ext.write_text("keep", encoding="utf-8")
    stage = tmp_path / "stage"; (stage / "sub").mkdir(parents=True); (stage / "sub" / "link").symlink_to(ext)
    _checked_remove_tree_nofollow(stage)
    assert not stage.exists() and ext.read_text(encoding="utf-8") == "keep"
    real_dir = tmp_path / "real_dir"; real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"; sym_dir.symlink_to(real_dir)
    with pytest.raises(ArtifactValidationError, match="symlink or non-directory"):
        _open_dir_chain_nofollow(sym_dir)
    swap_dir = tmp_path / "swap_dir"; swap_dir.mkdir()
    pfd = _open_dir_chain_nofollow(tmp_path)
    try:
        with pytest.raises(ArtifactValidationError, match="identity changed"):
            _checked_remove_tree_nofollow(swap_dir, parent_dir_fd=pfd, leaf_name="swap_dir", expected_id=(0, 0))
    finally:
        os.close(pfd)

    # Round 4 P3: Deep nested chain (depth 45) + wide siblings + injected listdir/open/rmdir error paths all leak 0 FDs.
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    def _mk_deep(root: Path, depth: int = 45) -> Path:
        cur = root
        for i in range(depth):
            cur = cur / f"n{i:02d}"; cur.mkdir(parents=True); (cur / "f.bin").write_bytes(b"x")
            if i < 5:
                sib = cur / f"sib{i}"; sib.mkdir(); (sib / "s.bin").write_bytes(b"y")
        return root
    deep = _mk_deep(tmp_path / "deep_45")
    fds0 = len(os.listdir(fd_dir))
    _checked_remove_tree_nofollow(deep)
    assert not deep.exists() and len(os.listdir(fd_dir)) <= fds0

    for fn_name, real_fn in (("listdir", os.listdir), ("open", os.open), ("rmdir", os.rmdir)):
        err_root = _mk_deep(tmp_path / f"err_{fn_name}", depth=12)
        calls = [0]
        def _inj(*a: Any, _rf: Any = real_fn, _c: list[int] = calls, **kw: Any) -> Any:
            _c[0] += 1
            if _c[0] == 5: raise OSError(f"injected {fn_name} EIO")
            return _rf(*a, **kw)
        pfd_e = _open_dir_chain_nofollow(tmp_path)
        fds_e = len(os.listdir(fd_dir))
        try:
            monkeypatch.setattr(os, fn_name, _inj)
            with pytest.raises(OSError, match=f"injected {fn_name} EIO"):
                _checked_remove_tree_nofollow(err_root, parent_dir_fd=pfd_e, leaf_name=err_root.name)
            monkeypatch.setattr(os, fn_name, real_fn)
            assert len(os.listdir(fd_dir)) <= fds_e
        finally:
            monkeypatch.setattr(os, fn_name, real_fn)
            os.close(pfd_e)
        _checked_remove_tree_nofollow(err_root)

    # Round 5 P3: _open_dir_chain_nofollow closes nxt on os.fstat failure (0 leaked FDs).
    fstat_dir, real_fstat, fs_calls, fds_fs = _mk_deep(tmp_path / "fstat_err", depth=4), os.fstat, [0], len(os.listdir(fd_dir))
    def _inj_fstat(fdi: int) -> os.stat_result:
        fs_calls[0] += 1
        if fs_calls[0] == 3: raise OSError("injected fstat EIO")
        return real_fstat(fdi)
    monkeypatch.setattr(os, "fstat", _inj_fstat)
    try:
        with pytest.raises(OSError, match="injected fstat EIO"): _open_dir_chain_nofollow(fstat_dir / "n00" / "n01")
    finally: monkeypatch.setattr(os, "fstat", real_fstat)
    assert len(os.listdir(fd_dir)) <= fds_fs
    _checked_remove_tree_nofollow(fstat_dir)

    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=19)
    qbin = _write_fake_quantizer(tmp_path / "ok-q", _build_valid_quantizer_body())
    import ck_runtime.merge as merge_mod
    real_rm = merge_mod._checked_remove_tree_nofollow
    def _boom(p: Path, *args: Any, **kwargs: Any) -> None:
        real_rm(p, *args, **kwargs); raise PermissionError("simulated staging cleanup EACCES")
    monkeypatch.setattr(merge_mod, "_checked_remove_tree_nofollow", _boom)
    with pytest.raises(MergeConfigError, match="failed to clean quantization staging directory"):
        _qmerge([ad1], tmp_path / "out_cleanup_err", base_st, qbin)
    assert not (tmp_path / "out_cleanup_err" / "model.gguf").exists()
    fail_bin = _write_fake_quantizer(tmp_path / "fail-q", "import sys; sys.exit(9)")
    fds_dual = len(os.listdir(fd_dir))
    with pytest.raises(MergeConfigError, match="exited with code 9") as exc_info:
        _qmerge([ad1], tmp_path / "out_dual_err", base_st, fail_bin)
    assert any("staging cleanup also failed" in n for n in getattr(exc_info.value, "__notes__", ())) and len(os.listdir(fd_dir)) <= fds_dual


@pytest.mark.parametrize("bad_qtype", ["", "q4_0", "F32", "BF16", "IQ4_XS", "IQ2_XXS", "--pure", "Q4_0;id"])
def test_quantize_merge_disallowed_quantize_type_rejected(tmp_path: Path, bad_qtype: str) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=5)
    with pytest.raises(MergeConfigError, match="unsupported --quantize-type"):
        _qmerge([ad1], tmp_path / "out_bad_q", base_st, _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body()), qtype=bad_qtype)


def test_quantize_merge_config_guards_and_manifest_schema_semantics(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=6)
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body())
    with pytest.raises(MergeConfigError, match="only supported with --output-kind merged-model"):
        merge_adapters([ad1], tmp_path / "out_ad", method="linear", output_kind="adapter", quantize_type="Q4_0", llama_quantize_bin=qbin)
    with pytest.raises(MergeConfigError, match="requires --quantize-type"):
        merge_adapters([ad1], tmp_path / "out_noqt", method="linear", output_kind="merged-model", base_safetensors_path=base_st, llama_quantize_bin=qbin)
    qbin_link = tmp_path / "link-quantize"; qbin_link.symlink_to(qbin)
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        _qmerge([ad1], tmp_path / "out_bin_link", base_st, qbin_link)
    base_manifest: dict[str, Any] = {
        "schema": "common-knowledge.merge.v1", "method": "linear", "output_kind": "merged-model", "base_model_sha256": "a" * 64,
        "sorted_adapters": [{"adapter_sha256": "b" * 64, "weight": 1.0, "scaling_mode": "standard", "rank": 4, "alpha": 8.0}],
        "density": 0.5, "drop_rate": 0.1, "lambda": 1.0, "merge_seed_hex": SEED_HEX, "out_rank": 4, "min_energy_threshold": 0.95,
        "svd_algorithm": "none_full_rank", "global_retained_frobenius_energy_sq": 1.0,
        "layers": [{"layer_name": "blk.0.attn_q.weight", "shape": [32, 32], "svd_algorithm": "none_full_rank", "retained_frobenius_energy_sq": 1.0, "zero_norm": False}],
        "outputs": {"model.gguf": {"byte_length": 128, "sha256": "c" * 64, "blake3": "d" * 64}},
    }
    q_fields = {"quantize_type": "Q4_0", "unquantized_gguf_sha256": "e" * 64, "gguf_sha256": "c" * 64, "gguf_blake3": "d" * 64}
    validate_merge_manifest(base_manifest); validate_merge_manifest({**base_manifest, **q_fields})
    for r in (1, 2, 3):
        for subset in itertools.combinations(q_fields, r):
            with pytest.raises(jsonschema.ValidationError):
                _MERGE_VALIDATOR.validate({**base_manifest, **{k: q_fields[k] for k in subset}})
    with pytest.raises(jsonschema.ValidationError):
        _MERGE_VALIDATOR.validate({**base_manifest, "output_kind": "adapter", **q_fields})
    with pytest.raises(jsonschema.ValidationError):
        _MERGE_VALIDATOR.validate({**base_manifest, "outputs": {"other.bin": {"byte_length": 128, "sha256": "c" * 64, "blake3": "d" * 64}}, **q_fields})
    with pytest.raises(MergeConfigError, match="gguf_sha256 disagrees"):
        validate_merge_manifest({**base_manifest, **q_fields, "gguf_sha256": "f" * 64})
    with pytest.raises(MergeConfigError, match="gguf_blake3 disagrees"):
        validate_merge_manifest({**base_manifest, **q_fields, "gguf_blake3": "f" * 64})


def test_safetensors_base_gguf_kv_strict_added_tokens_vocab_rows_and_caps(tmp_path: Path) -> None:
    base_st, _ = _make_base_safetensors(tmp_path)
    valid_cfg = {"model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": 6}
    valid_tok = {"model": {"vocab": {"a": 0, "b": 1, "<|im_start|>": 2, "<|im_end|>": 3}, "merges": ["a b"]}, "added_tokens": [{"id": 2, "content": "<|im_start|>", "special": True}, {"id": 3, "content": "<|im_end|>", "special": True}, {"id": 4, "content": "<think>", "special": False}, {"id": 5, "content": "</think>", "special": False}]}
    valid_tcfg = {"eos_token": "<|im_end|>", "bos_token": "<|im_start|>", "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}"}
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(valid_tcfg), encoding="utf-8")
    hdr_with_emb = {"tensors": [{"name": "model.embed_tokens.weight", "shape": [6, 32]}]}
    arch, kv = _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    assert arch == "qwen3" and kv["tokenizer.ggml.token_type"][1][1] == [1, 1, 3, 3, 4, 4] and kv["qwen3.vocab_size"][1] == 6 and kv["tokenizer.ggml.pre"][1] == "qwen2" and kv["tokenizer.ggml.add_bos_token"][1] is False and "messages" in kv["tokenizer.chat_template"][1]
    with pytest.raises(ArtifactValidationError, match="embedding row count"):
        _safetensors_base_gguf_kv(base_st, {"tensors": [{"name": "model.embed_tokens.weight", "shape": [4, 32]}]})
    for bad_obj, match in (
        ({"model": {"vocab": {"a": 0}}, "added_tokens": "bad"}, "must be a JSON array"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": ["bad"]}, "must be a JSON object"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": -1, "content": "<n>", "special": True}]}, "non-negative int"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": True, "content": "<b>", "special": True}]}, "non-negative int"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "", "special": True}]}, "non-empty string"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<x>", "special": "false"}]}, "strict boolean"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<x>", "special": 0}]}, "strict boolean"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<a>", "special": True}, {"id": 2, "content": "<b>", "special": True}]}, "duplicate added_tokens id"),
        ({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 1, "content": "<c>", "special": True}]}, "conflicts with vocab token"),
        ({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 6, "content": "<o>", "special": True}]}, "out of range for vocab_size 6"),
        ({"model": {"vocab": {"a": 0, "b": 0}}}, "duplicate token id"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2_000_000, "content": "<z>", "special": True}]}, "exceeds GGUF array cap"),
    ):
        (tmp_path / "tokenizer.json").write_text(json.dumps(bad_obj), encoding="utf-8")
        with pytest.raises(ArtifactValidationError, match=match):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps({k: v for k, v in valid_cfg.items() if k != "vocab_size"}), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="out of range for vocab_size 4"):
        _safetensors_base_gguf_kv(base_st, {"tensors": [{"name": "model.embed_tokens.weight", "shape": [4, 32]}]})
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "A" * (MAX_CHAT_TEMPLATE_BYTES + 1)}), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="chat_template exceeds"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "tokenizer_config.json").write_bytes(b"{" + b" " * (MAX_TOKENIZER_CONFIG_JSON_BYTES + 10) + b"}")
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "tokenizer_config.json").unlink(); os.mkfifo(tmp_path / "tokenizer_config.json")
    with pytest.raises(ArtifactValidationError, match="non-regular"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "tokenizer_config.json").unlink()
    (tmp_path / "config.json").write_bytes(b"{" + b" " * (MAX_CONFIG_JSON_BYTES + 10) + b"}")
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    import ck_runtime.merge as merge_mod
    orig_cap = merge_mod.MAX_TOKENIZER_JSON_BYTES
    try:
        merge_mod.MAX_TOKENIZER_JSON_BYTES = 256
        (tmp_path / "tokenizer.json").write_bytes(b"{" + b" " * 512 + b"}")
        with pytest.raises(ArtifactValidationError, match="exceeds cap"):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    finally:
        merge_mod.MAX_TOKENIZER_JSON_BYTES = orig_cap
    (tmp_path / "config.json").write_text(json.dumps({**valid_cfg, "eos_token_id": [3, 2], "bos_token_id": 2}), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(valid_tcfg), encoding="utf-8")
    _, kv_tok_ids = _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    assert kv_tok_ids["tokenizer.ggml.eos_token_id"][1] == 3 and kv_tok_ids["tokenizer.ggml.bos_token_id"][1] == 2
    for bad_cfg in ({**valid_cfg, "model_type": 123}, {**valid_cfg, "model_type": "   "}, {**valid_cfg, "model_type": "qwen\x00"}, {**valid_cfg, "hidden_size": True}, {**valid_cfg, "hidden_size": -1}, {**valid_cfg, "hidden_size": 1 << 32}, {**valid_cfg, "rope_theta": "1e6"}, {**valid_cfg, "rope_theta": 1e300}, {**valid_cfg, "rms_norm_eps": 1e-300}, {**valid_cfg, "rms_norm_eps": 0.0}, {**valid_cfg, "eos_token_id": [1, "bad"]}, {**valid_cfg, "eos_token_id": []}, {**valid_cfg, "eos_token_id": 6}, {**valid_cfg, "bos_token_id": True}):
        (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ArtifactValidationError): _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    for bad_tok in ({"model": "bad"}, {"model": {"vocab": {}}}, {"model": {"vocab": {"a": 0}, "merges": "bad"}}, {"model": {"vocab": {"a": 0}, "merges": [[1, 2]]}}, {"model": {"vocab": {"a": 0}, "merges": ["a\x00b"]}}, {"model": {"vocab": {"a": 0}, "merges": [""]}}):
        (tmp_path / "tokenizer.json").write_text(json.dumps(bad_tok), encoding="utf-8")
        with pytest.raises(ArtifactValidationError): _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({**valid_cfg, "eos_token_id": None}), encoding="utf-8")
    for bad_tcfg in ({"chat_template": "ok\x00bad"}, {"add_bos_token": "false"}, {"eos_token_id": -1}, {"eos_token_id": 99}):
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(bad_tcfg), encoding="utf-8")
        with pytest.raises(ArtifactValidationError): _safetensors_base_gguf_kv(base_st, hdr_with_emb)


# Independent literal ggml-common.h layouts (NOT derived from GGML_QUANTIZED_FLOAT_FIELDS).
_LITERAL_GGML_LAYOUTS: tuple[tuple[str, int, int | None, int, int, tuple[tuple[int, bool], ...]], ...] = (
    ("Q4_0", 2, 2, 32, 18, ((0, False),)), ("Q4_1", 3, 3, 32, 20, ((0, False), (2, False))),
    ("Q5_0", 6, 8, 32, 22, ((0, False),)), ("Q5_1", 7, 9, 32, 24, ((0, False), (2, False))),
    ("Q8_0", 8, 7, 32, 34, ((0, False),)), ("Q8_1", 9, None, 32, 36, ((0, False), (2, False))),
    ("Q2_K", 10, 10, 256, 84, ((80, False), (82, False))), ("Q3_K", 11, 12, 256, 110, ((108, False),)),
    ("Q4_K", 12, 15, 256, 144, ((0, False), (2, False))), ("Q5_K", 13, 17, 256, 176, ((0, False), (2, False))),
    ("Q6_K", 14, 18, 256, 210, ((208, False),)), ("Q8_K", 15, None, 256, 292, ((0, True),)),
    ("TQ1_0", 34, 36, 256, 54, ((52, False),)), ("TQ2_0", 35, 37, 256, 66, ((64, False),)),
)


def _mk_lit_gguf(ft: int, gt: int, blk_elems: int, body: bytes, path: Path) -> bytes:
    kv = {"general.architecture": (GGUF_TYPE_STRING, "qwen3"), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, ft), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32)}
    stream_write_gguf_v3(path, kv, [("blk.0.attn_q.weight", [blk_elems * 2, 1], gt, len(body))], [("blk.0.attn_q.weight", [body])], alignment=32)
    return path.read_bytes()


def test_quantized_block_finite_scales_all_14_formats_literal_offsets(tmp_path: Path) -> None:
    for name, gt, ft, be, bb, lit_fields in _LITERAL_GGML_LAYOUTS:
        assert GGML_QUANTIZED_FLOAT_FIELDS[name] == (bb, tuple((o, "F32" if f32 else "F16") for o, f32 in lit_fields))
        blk = bytearray([0xFF] * bb)
        for off, is_f32 in lit_fields:
            blk[off : off + (4 if is_f32 else 2)] = struct.pack("<f", 1.0) if is_f32 else struct.pack("<H", 0x3C00)
        two = bytes(blk) * 2
        for fp in (False, True): _check_quantized_finite_scales(name, memoryview(two), _force_pure_python=fp)
        if ft is not None:
            gp = tmp_path / f"{name}_ok.gguf"; raw_ok = _mk_lit_gguf(ft, gt, be, two, gp)
            assert validate_gguf_bytes(raw_ok, require_v3=True)["file_type"] == ft
            with open(gp, "rb") as fh:
                assert validate_gguf_fd(fh.fileno(), total_size=len(raw_ok), require_v3=True, hash_digests=True)["sha256"] == hashlib.sha256(raw_ok).hexdigest()
        for off, is_f32 in lit_fields:
            bads = [struct.pack("<f", v) for v in (float("inf"), float("-inf"), float("nan"))] if is_f32 else [struct.pack("<H", b) for b in (0x7C00, 0xFC00, 0x7E00)]
            for idx, pat in enumerate(bads):
                bad = bytearray(two); bad[bb + off : bb + off + len(pat)] = pat
                for fp in (False, True):
                    with pytest.raises(ArtifactValidationError, match="non-finite"): _check_quantized_finite_scales(name, memoryview(bad), _force_pure_python=fp)
                if ft is not None:
                    bp = tmp_path / f"{name}_bad_{off}_{idx}.gguf"; raw_bad = _mk_lit_gguf(ft, gt, be, bytes(bad), bp)
                    with pytest.raises(ArtifactValidationError, match="non-finite"): validate_gguf_bytes(raw_bad, require_v3=True)
                    with open(bp, "rb") as fh, pytest.raises(ArtifactValidationError, match="non-finite"): validate_gguf_fd(fh.fileno(), total_size=len(raw_bad), require_v3=True)
        with pytest.raises(ArtifactValidationError, match="not divisible"): _check_quantized_finite_scales(name, memoryview(b"\x00" * (bb - 1)))
    with pytest.raises(ArtifactValidationError, match="unsupported quantized"): _check_quantized_finite_scales("IQ4_XS", memoryview(b"\x00" * 32))


def test_streaming_gguf_fd_preflight_sparse_bomb_tdesc_cap_int32_ft_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    q4_blk = struct.pack("<H", 0x3C00) + (b"\x77" * 16)
    n_blks = (8 * 1024 * 1024) // 18
    body, big_p = q4_blk * n_blks, tmp_path / "stream_8m.gguf"
    kv = {"general.architecture": (GGUF_TYPE_STRING, "qwen3"), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, 2), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32)}
    exp_dig = stream_write_gguf_v3(big_p, kv, [("blk.0.attn_q.weight", [32, n_blks], 2, len(body))], [("blk.0.attn_q.weight", [body])], alignment=32)
    sz = big_p.stat().st_size
    tracemalloc.start()
    try:
        with open(big_p, "rb") as fh:
            res = validate_gguf_fd(fh.fileno(), total_size=sz, require_v3=True, hash_digests=True, collect_header=True)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert res["sha256"] == exp_dig["sha256"] and res["blake3"] == exp_dig["blake3"] and peak < 6 * 1024 * 1024
    assert res["header"]["kv_sha256"]["general.architecture"] == hashlib.sha256(struct.pack("<Q", 5) + b"qwen3").digest()
    for mut_name, mut_fn in (("eocd", lambda b: b[:-4] + b"PK\x05\x06"), ("nan", lambda b: b[: sz - 18] + struct.pack("<H", 0x7E00) + b[sz - 16 :])):
        mp = tmp_path / f"bad_{mut_name}.gguf"; mp.write_bytes(mut_fn(big_p.read_bytes()))
        with open(mp, "rb") as fh, pytest.raises(ArtifactValidationError): validate_gguf_fd(fh.fileno(), total_size=mp.stat().st_size, require_v3=True)
    with open(big_p, "rb") as fh, pytest.raises(ArtifactValidationError): validate_gguf_fd(fh.fileno(), total_size=sz - 1, require_v3=True)

    # Round 4 P2: parse_gguf_header rejects INT32 general.file_type (parity with core validators).
    int32_ft_p = tmp_path / "int32_ft.gguf"
    stream_write_gguf_v3(int32_ft_p, {**kv, "general.file_type": (GGUF_TYPE_INT32, 0)}, [("w", [4], 0, 16)], [("w", [struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)])], alignment=32)
    with pytest.raises(ArtifactValidationError, match="general.file_type"):
        parse_gguf_header(int32_ft_p.read_bytes(), require_v3=True)

    # Round 4 P2: Sparse 65 x 1 MiB tensor-descriptor table exceeds 64 MiB combined metadata cap.
    sp_td = tmp_path / "sparse_tdesc_65m.gguf"
    gs = lambda s: struct.pack("<Q", len(s)) + s.encode("utf-8")
    with open(sp_td, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<IQQ", 3, 65, 2) + gs("general.architecture") + struct.pack("<I", 8) + gs("qwen3") + gs("general.file_type") + struct.pack("<II", 4, 2))
        for i in range(65):
            pfx = f"t{i:02d}".encode(); fh.write(struct.pack("<Q", 1_048_576) + pfx); fh.seek(1_048_576 - len(pfx), os.SEEK_CUR)
            fh.write(struct.pack("<IQII", 1, 32, 2, 0)[:-4] + struct.pack("<Q", i * 32))
        end_p = fh.tell(); fh.truncate(((end_p + 31) // 32) * 32 + 65 * 32)
    sp_sz = sp_td.stat().st_size
    with open(sp_td, "rb") as fh, pytest.raises(ArtifactValidationError, match="metadata budget"):
        validate_gguf_fd(fh.fileno(), total_size=sp_sz, require_v3=True)
    with open(sp_td, "rb") as fh, pytest.raises(ArtifactValidationError, match="metadata budget"):
        parse_gguf_header_fd(fh.fileno(), total_size=sp_sz, require_v3=True)

    import ck_runtime.merge as merge_mod
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad_s", base_sha, seed=29)
    bomb_2g = _write_fake_quantizer(tmp_path / "bomb-2g", "args = [a for a in sys.argv[1:] if a != '--pure']\nwith open(args[1], 'wb') as f: f.truncate(2 * 1024 * 1024 * 1024)")
    monkeypatch.setattr(merge_mod, "MAX_QUANTIZED_GGUF_OVERHEAD_BYTES", 3 * 1024 * 1024 * 1024)
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="magic"): _qmerge([ad1], tmp_path / "out_2g", base_st, bomb_2g)
    assert time.monotonic() - t0 < 0.5 and not list((tmp_path / "out_2g").glob("*.tmp")) and not (tmp_path / "out_2g" / "model.gguf").exists()

    ok_q = _write_fake_quantizer(tmp_path / "ok-q-s", _build_valid_quantizer_body())
    real_vfd = merge_mod.validate_gguf_fd
    monkeypatch.setattr(merge_mod, "validate_gguf_fd", lambda *a, **kw: {**real_vfd(*a, **kw), "sha256": "0" * 64})
    with pytest.raises(ArtifactValidationError, match="digest diverged"): _qmerge([ad1], tmp_path / "out_dig", base_st, ok_q)
    assert not (tmp_path / "out_dig" / "model.gguf").exists()
    monkeypatch.setattr(merge_mod, "validate_gguf_fd", real_vfd)

    # Round 4 P1-1: Pre-existing model.gguf preserved untouched on upfront rejection, concurrent race, and post-link failures.
    pre_dir = tmp_path / "out_pre"; pre_dir.mkdir()
    pre_file = pre_dir / "model.gguf"; pre_file.write_bytes(b"ORIGINAL_MODEL_BYTES")
    pre_st0 = os.lstat(pre_file)
    log_never = tmp_path / "never_ran.json"
    q_logged = _write_fake_quantizer(tmp_path / "q-logged", _build_valid_quantizer_body(log_path=log_never))
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target"):
        _qmerge([ad1], pre_dir, base_st, q_logged)
    assert not log_never.exists() and pre_file.read_bytes() == b"ORIGINAL_MODEL_BYTES" and (os.lstat(pre_file).st_dev, os.lstat(pre_file).st_ino) == (pre_st0.st_dev, pre_st0.st_ino)
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target"):
        merge_adapters([ad1], pre_dir, method="linear", output_kind="merged-model", base_safetensors_path=base_st)
    assert pre_file.read_bytes() == b"ORIGINAL_MODEL_BYTES"

    # Concurrent race: target appears during llama-quantize right before os.link -> fails closed, planted file untouched.
    race_dir = tmp_path / "out_race"
    race_q = _write_fake_quantizer(tmp_path / "q-race", _build_valid_quantizer_body(pre_exit_hook=f"Path({str(race_dir / 'model.gguf')!r}).write_bytes(b'CONCURRENT_TARGET')"))
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target"):
        _qmerge([ad1], race_dir, base_st, race_q)
    assert (race_dir / "model.gguf").read_bytes() == b"CONCURRENT_TARGET" and not list(race_dir.glob("*.tmp"))

    # Post-link fsync failure on fresh dir unlinks our new link; post-link inode swap does NOT delete the unrelated inode.
    real_fsync = os.fsync
    def _fail_dir_fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode): raise OSError("simulated post-link dir fsync EIO")
        real_fsync(fd)
    monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
    with pytest.raises(OSError, match="simulated post-link dir fsync"): _qmerge([ad1], tmp_path / "out_rb", base_st, ok_q)
    monkeypatch.setattr(os, "fsync", real_fsync)
    assert not (tmp_path / "out_rb" / "model.gguf").exists()

    import ck_runtime.tensor_io as tio_mod
    real_open_at, swap_dir = tio_mod._open_regular_at_dir_fd, tmp_path / "out_swap_post"
    def _swap_before_verify(dfd: int, nm: str, **kw: Any) -> tuple[int, os.stat_result]:
        if nm == "model.gguf":
            (swap_dir / "other.tmp").write_bytes(b"FOREIGN_INODE"); os.replace(swap_dir / "other.tmp", swap_dir / "model.gguf")
        return real_open_at(dfd, nm, **kw)
    monkeypatch.setattr(tio_mod, "_open_regular_at_dir_fd", _swap_before_verify)
    with pytest.raises(ArtifactValidationError, match="post-link inode verification"): _qmerge([ad1], swap_dir, base_st, ok_q)
    monkeypatch.setattr(tio_mod, "_open_regular_at_dir_fd", real_open_at)
    assert (swap_dir / "model.gguf").read_bytes() == b"FOREIGN_INODE"

    huge_sp = tmp_path / "huge_sparse.bin"
    with open(huge_sp, "wb") as fh: fh.truncate(MAX_EAGER_READ_BYTES + 4096)
    with pytest.raises(ArtifactValidationError, match="eager-read cap"):
        read_regular_nofollow(huge_sp, max_bytes=MAX_EAGER_READ_BYTES + 8192, reject_if_exceeds=True)


def test_pinned_base_and_adapter_fd_rejects_pathname_swap_and_inplace_mutation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 4 P1-2: Base-model and adapter reads stay pinned to initial FD (zero bytes from B) and reject swap or in-place mutation."""
    import ck_runtime.merge as merge_mod
    base_a, sha_a = _make_base_safetensors(tmp_path, seed=42, fname="base_a.safetensors")
    base_b, sha_b = _make_base_safetensors(tmp_path, seed=99, fname="base_b.safetensors")
    assert sha_a != sha_b and base_a.stat().st_size == base_b.stat().st_size
    ad1 = _make_adapter(tmp_path, "ad1", sha_a, seed=21)
    qbin = _write_fake_quantizer(tmp_path / "q-pin", _build_valid_quantizer_body())

    # Direct FD-pinning proof: os.pread on pinned fd_a still yields A's exact bytes after os.replace(B, A).
    p_direct = tmp_path / "direct_a.safetensors"; p_direct.write_bytes(base_a.read_bytes())
    p_direct_b = tmp_path / "direct_b.safetensors"; p_direct_b.write_bytes(base_b.read_bytes())
    raw_a, raw_b = p_direct.read_bytes(), p_direct_b.read_bytes()
    hdr_a = parse_safetensors_header_prefix(raw_a, total_size=len(raw_a))
    fd_a = _open_regular_nofollow(p_direct, check_hardlink=True)
    try:
        os.replace(p_direct_b, p_direct)
        td_a = read_safetensors_tensor_slice_fd(fd_a, hdr_a["tensors"][0], int(hdr_a["data_start_offset"]))
        assert td_a.data == raw_a[int(hdr_a["data_start_offset"]) + int(hdr_a["tensors"][0]["begin"]) : int(hdr_a["data_start_offset"]) + int(hdr_a["tensors"][0]["end"])]
        assert td_a.data != raw_b[int(hdr_a["data_start_offset"]) + int(hdr_a["tensors"][0]["begin"]) : int(hdr_a["data_start_offset"]) + int(hdr_a["tensors"][0]["end"])]
    finally:
        os.close(fd_a)

    # 1) Atomic rename-aside + install B right after initial digest check -> fails closed, zero outputs published.
    real_sfd = merge_mod.stream_fd_digests
    for mode in ("rename_aside", "replace", "inplace"):
        work_base = tmp_path / f"base_{mode}.safetensors"; work_base.write_bytes(raw_a)
        alt_b = tmp_path / f"alt_{mode}.safetensors"; alt_b.write_bytes(raw_b)
        swapped = [False]
        def _swap_after_digest(fd: int, _m: str = mode, _wb: Path = work_base, _ab: Path = alt_b, _sw: list[bool] = swapped) -> dict[str, Any]:
            res = real_sfd(fd)
            if not _sw[0] and res["sha256"] == sha_a:
                _sw[0] = True
                if _m == "rename_aside":
                    os.rename(_wb, tmp_path / f"aside_{_m}.safetensors"); os.rename(_ab, _wb)
                elif _m == "replace":
                    os.replace(_ab, _wb)
                else:
                    with open(_wb, "r+b") as fh: fh.seek(0); fh.write(raw_b); fh.flush()
            return res
        monkeypatch.setattr(merge_mod, "stream_fd_digests", _swap_after_digest)
        out_unq, out_q = tmp_path / f"out_unq_{mode}", tmp_path / f"out_q_{mode}"
        with pytest.raises(ArtifactValidationError):
            merge_adapters([ad1], out_unq, method="linear", output_kind="merged-model", base_safetensors_path=work_base)
        assert not (out_unq / "model.gguf").exists() and not (out_unq / "merged_model.safetensors").exists() and not (out_unq / "merge_manifest.json").exists()
        # Reset for quantized path too.
        work_base.write_bytes(raw_a); alt_b.write_bytes(raw_b); swapped[0] = False
        with pytest.raises(ArtifactValidationError):
            _qmerge([ad1], out_q, work_base, qbin)
        assert not (out_q / "model.gguf").exists() and not (out_q / "merge_manifest.json").exists()
        monkeypatch.setattr(merge_mod, "stream_fd_digests", real_sfd)

    # 2) Adapter safetensors in-place mutation mid-merge -> fails closed, zero outputs published.
    ad_mut = _make_adapter(tmp_path, "ad_mut", sha_a, seed=31)
    ad_alt = _make_adapter(tmp_path, "ad_alt", sha_a, seed=32)
    ad_alt_raw = (ad_alt / "adapter_model.safetensors").read_bytes()
    real_delta, did_mut = merge_mod._compute_layer_delta_np, [False]
    def _mut_adapter_mid(*a: Any, **kw: Any) -> np.ndarray:
        if not did_mut[0]:
            did_mut[0] = True
            with open(ad_mut / "adapter_model.safetensors", "r+b") as fh: fh.seek(0); fh.write(ad_alt_raw); fh.flush()
        return real_delta(*a, **kw)
    monkeypatch.setattr(merge_mod, "_compute_layer_delta_np", _mut_adapter_mid)
    out_ad_mut = tmp_path / "out_ad_mut"
    with pytest.raises(ArtifactValidationError):
        merge_adapters([ad_mut], out_ad_mut, method="linear", output_kind="merged-model", base_safetensors_path=base_a)
    monkeypatch.setattr(merge_mod, "_compute_layer_delta_np", real_delta)
    assert not (out_ad_mut / "model.gguf").exists() and not (out_ad_mut / "merge_manifest.json").exists()


def test_adapter_gguf_race_no_clobber_and_bundle_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 5 P1+P2: adapter export_lora_to_gguf uses exclusive no_clobber link; mid-bundle failures roll back only our inodes."""
    import ck_runtime.merge as merge_mod
    base_st, base_sha = _make_base_safetensors(tmp_path, seed=47)
    ad1, real_export = _make_adapter(tmp_path, "ad_r5", base_sha, seed=51), merge_mod.export_lora_to_gguf
    # 1) P1+P2: Plant model.gguf before export_lora_to_gguf publishes -> EEXIST, planted bytes+inode preserved, prior outputs rolled back.
    race_dir, planted_id = tmp_path / "out_adapter_race", []
    def _plant_gguf(inp: Path, out_p: Path, **kw: Any) -> dict[str, Any]:
        out_p.write_bytes(b"PLANTED_ADAPTER_GGUF"); st = os.lstat(out_p); planted_id.append((st.st_dev, st.st_ino))
        return real_export(inp, out_p, **kw)
    monkeypatch.setattr(merge_mod, "export_lora_to_gguf", _plant_gguf)
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target"):
        merge_adapters([ad1], race_dir, method="linear", output_kind="adapter")
    monkeypatch.setattr(merge_mod, "export_lora_to_gguf", real_export)
    cur_st = os.lstat(race_dir / "model.gguf")
    assert (race_dir / "model.gguf").read_bytes() == b"PLANTED_ADAPTER_GGUF" and (cur_st.st_dev, cur_st.st_ino) == planted_id[0]
    assert not any((race_dir / fn).exists() for fn in ("adapter_model.safetensors", "adapter_config.json", "merge_manifest.json")) and not list(race_dir.glob("*.tmp"))
    # 2) P2: Manifest failure rolls back our inodes while preserving a foreign-swapped inode.
    rb_dir, foreign_id = tmp_path / "out_bundle_rb", []
    def _swap_cfg_and_plant_manifest(inp: Path, out_p: Path, **kw: Any) -> dict[str, Any]:
        res = real_export(inp, out_p, **kw)
        (rb_dir / "f.tmp").write_bytes(b"FOREIGN_CFG"); os.replace(rb_dir / "f.tmp", rb_dir / "adapter_config.json")
        fst = os.lstat(rb_dir / "adapter_config.json"); foreign_id.append((fst.st_dev, fst.st_ino))
        (rb_dir / "merge_manifest.json").write_bytes(b"PRE_MANIFEST"); return res
    monkeypatch.setattr(merge_mod, "export_lora_to_gguf", _swap_cfg_and_plant_manifest)
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target") as exc_rb:
        merge_adapters([ad1], rb_dir, method="linear", output_kind="adapter")
    monkeypatch.setattr(merge_mod, "export_lora_to_gguf", real_export)
    fst_a = os.lstat(rb_dir / "adapter_config.json")
    assert (rb_dir / "adapter_config.json").read_bytes() == b"FOREIGN_CFG" and (fst_a.st_dev, fst_a.st_ino) == foreign_id[0] and (rb_dir / "merge_manifest.json").read_bytes() == b"PRE_MANIFEST"
    assert not (rb_dir / "adapter_model.safetensors").exists() and not (rb_dir / "model.gguf").exists() and any("inode changed" in n for n in getattr(exc_rb.value, "__notes__", ()))
    # 3) P2: Merged-model failure on merged_model.safetensors rolls back earlier model.gguf.
    mm_dir, real_sws = tmp_path / "out_mm_rb", merge_mod.stream_write_safetensors
    monkeypatch.setattr(merge_mod, "stream_write_safetensors", lambda p, *a, **kw: (p.write_bytes(b"PRE_MERGED_ST"), real_sws(p, *a, **kw))[1])
    with pytest.raises(ArtifactValidationError, match="refusing to overwrite existing output target"):
        merge_adapters([ad1], mm_dir, method="linear", output_kind="merged-model", base_safetensors_path=base_st)
    monkeypatch.setattr(merge_mod, "stream_write_safetensors", real_sws)
    assert (mm_dir / "merged_model.safetensors").read_bytes() == b"PRE_MERGED_ST" and not (mm_dir / "model.gguf").exists() and not (mm_dir / "merge_manifest.json").exists()


def test_check_finite_floats_fast_exhaustive_f16_bf16_and_streaming_writers(tmp_path: Path) -> None:
    all_u16 = np.arange(65_536, dtype="<u2")
    for dtype, exp_mask in (("F16", 0x7C00), ("BF16", 0x7F80)):
        f_bytes = all_u16[(all_u16 & exp_mask) != exp_mask].tobytes()
        _check_finite_floats(dtype, memoryview(f_bytes)); _check_finite_floats_fast(dtype, memoryview(f_bytes))
        for bits in all_u16[(all_u16 & exp_mask) == exp_mask].tolist():
            raw = struct.pack("<H", bits)
            with pytest.raises(ArtifactValidationError): _check_finite_floats(dtype, memoryview(raw))
            with pytest.raises(ArtifactValidationError): _check_finite_floats_fast(dtype, memoryview(raw))
        with pytest.raises(ArtifactValidationError, match="not divisible"): _check_finite_floats_fast(dtype, memoryview(b"\x00\x00\x00"))
        _check_finite_floats_fast(dtype, memoryview(b"\xFF" + struct.pack("<HH", 0x0001, 0x8000) + b"\xFF")[1:5])
        with pytest.raises(ArtifactValidationError): _check_finite_floats_fast(dtype, memoryview(b"\x00" + struct.pack("<HH", 0x3C00, exp_mask | 1) + b"\x00")[1:5])
    for dtype, fmt, width in (("F32", "<f", 4), ("F64", "<d", 8)):
        sub = 1e-40 if dtype == "F32" else 1e-315
        ok = b"".join(struct.pack(fmt, v) for v in (0.0, -0.0, sub, -sub))
        _check_finite_floats(dtype, memoryview(ok)); _check_finite_floats_fast(dtype, memoryview(ok))
        _check_finite_floats_fast(dtype, memoryview(b"\xAB" + ok + b"\xCD")[1 : 1 + len(ok)])
        with pytest.raises(ArtifactValidationError, match="not divisible"): _check_finite_floats_fast(dtype, memoryview(b"\x00" * (width - 1)))
        for rb in [struct.pack(fmt, v) for v in (float("nan"), float("-nan"), float("inf"), float("-inf"))] + [struct.pack("<I", 0x7F800001) if dtype == "F32" else struct.pack("<Q", 0x7FF0000000000001)]:
            with pytest.raises(ArtifactValidationError): _check_finite_floats(dtype, memoryview(rb))
            with pytest.raises(ArtifactValidationError): _check_finite_floats_fast(dtype, memoryview(rb))
    big = bytearray(1_048_576 + 16); big[1_048_576 + 4 : 1_048_576 + 8] = struct.pack("<f", float("nan"))
    with pytest.raises(ArtifactValidationError, match="non-finite F32"): _check_finite_floats_fast("F32", memoryview(big))
    bad_st, bad_gg = tmp_path / "bad_stream.safetensors", tmp_path / "bad_stream.gguf"
    with pytest.raises(ArtifactValidationError, match="non-finite F32"):
        stream_write_safetensors(bad_st, [("w", "F32", [2], 8)], [("w", "F32", [struct.pack("<ff", 1.0, float("nan"))])])
    kv = {"general.architecture": (GGUF_TYPE_STRING, "qwen3"), "general.type": (GGUF_TYPE_STRING, "model"), "general.file_type": (GGUF_TYPE_UINT32, 0), "general.license": (GGUF_TYPE_STRING, "Apache-2.0"), "general.alignment": (GGUF_TYPE_UINT32, 32)}
    with pytest.raises(ArtifactValidationError, match="non-finite F32"):
        stream_write_gguf_v3(bad_gg, kv, [("w", [2], 0, 8)], [("w", [struct.pack("<ff", 1.0, float("-inf"))])])
    assert not bad_st.exists() and not bad_gg.exists()


def test_read_regular_nofollow_fifo_and_strict_cap(tmp_path: Path) -> None:
    fifo = tmp_path / "test.fifo"; os.mkfifo(fifo)
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="non-regular"): read_regular_nofollow(fifo, max_bytes=16, reject_if_exceeds=True)
    assert time.monotonic() - t0 < 2.0
    f = tmp_path / "small.bin"; f.write_bytes(b"0123456789")
    assert read_regular_nofollow(f, max_bytes=4) == b"0123" and read_regular_nofollow(f, max_bytes=10, reject_if_exceeds=True) == b"0123456789"
    with pytest.raises(ArtifactValidationError, match="exceeds cap"): read_regular_nofollow(f, max_bytes=9, reject_if_exceeds=True)
