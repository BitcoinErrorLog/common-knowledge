# SPDX-License-Identifier: Apache-2.0
"""Adversarial pure-NumPy tests for fail-closed post-merge GGUF quantization and finite-value validation."""

from __future__ import annotations

import hashlib, itertools, json, os, signal, stat, struct, sys, tempfile, time, tracemalloc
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
    MERGE_MANIFEST_SCHEMA, PURE_QUANTIZE_TYPES, MergeConfigError, _MERGE_VALIDATOR,
    _checked_remove_tree_nofollow, _open_dir_chain_nofollow, _safetensors_base_gguf_kv, merge_adapters, validate_merge_manifest,
)
from ck_runtime.tensor_io import (
    GGUF_TYPE_STRING, GGUF_TYPE_UINT32, MAX_EAGER_READ_BYTES, TensorData, _check_finite_floats_fast,
    read_regular_nofollow, stream_write_gguf_v3, stream_write_safetensors, write_safetensors,
)

REPO_PYTHON = str((Path(__file__).resolve().parent.parent / "python").resolve())
SEED_HEX = "11" * 32


def _qmerge(ads: list[Path], out: Path, base_st: Path, qbin: Path | str, qtype: str = "Q4_0", **kw: Any) -> dict[str, Any]:
    return merge_adapters(ads, out, method="linear", output_kind="merged-model", base_safetensors_path=base_st, quantize_type=qtype, llama_quantize_bin=qbin, **kw)


def _make_base_safetensors(
    root: Path,
    *,
    include_embed: bool = False,
    embed_rows: int = 32,
    include_extra_proj: bool = False,
) -> tuple[Path, str]:
    """Create a synthetic (32, 32) F32 safetensors base model compatible with Q4_0/Q8_0/Q4_K."""
    rng = np.random.default_rng(42)
    tensors: dict[str, TensorData] = {
        "model.layers.0.self_attn.q_proj.weight": TensorData("F32", (32, 32), rng.standard_normal((32, 32)).astype("<f4").tobytes()),
        "model.norm.weight": TensorData("F32", (32,), np.ones((32,), dtype="<f4").tobytes()),
    }
    if include_embed:
        tensors["model.embed_tokens.weight"] = TensorData(
            "F32", (embed_rows, 32), rng.standard_normal((embed_rows, 32)).astype("<f4").tobytes()
        )
    if include_extra_proj:
        tensors["model.layers.0.self_attn.k_proj.weight"] = TensorData(
            "F32", (32, 32), rng.standard_normal((32, 32)).astype("<f4").tobytes()
        )
    raw = write_safetensors(tensors)
    p = root / "base.safetensors"
    p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def _make_base_q4_gguf(root: Path) -> tuple[Path, str]:
    """Create a synthetic pure Q4_0 GGUF v3 base model (4x256, dim0=256 divisible by 32 and 256)."""
    q4_block = struct.pack("<e", 1.0) + (b"\x88" * 16)
    q4_bytes = q4_block * 32
    norm_bytes = np.ones((256,), dtype="<f4").tobytes()
    p = root / "base_q4.gguf"
    kv = {
        "general.architecture": (GGUF_TYPE_STRING, "qwen3"),
        "general.type": (GGUF_TYPE_STRING, "model"),
        "general.file_type": (GGUF_TYPE_UINT32, 2),
        "general.license": (GGUF_TYPE_STRING, "Apache-2.0"),
        "general.alignment": (GGUF_TYPE_UINT32, 32),
    }
    specs = [
        ("blk.0.attn_q.weight", [256, 4], 2, len(q4_bytes)),
        ("output_norm.weight", [256], 0, len(norm_bytes)),
    ]
    stream_write_gguf_v3(p, kv, specs, [("blk.0.attn_q.weight", [q4_bytes]), ("output_norm.weight", [norm_bytes])])
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def _make_adapter(root: Path, name: str, base_sha: str, seed: int, d_out: int = 32, d_in: int = 32) -> Path:
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((4, d_in)) * 0.05).astype("<f4")
    b = (rng.standard_normal((d_out, 4)) * 0.05).astype("<f4")
    ad = root / name
    ad.mkdir(parents=True, exist_ok=True)
    raw = write_safetensors(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": TensorData("F32", (4, d_in), a.tobytes()),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": TensorData("F32", (d_out, 4), b.tobytes()),
        },
        metadata={"format": "pt", "license": "Apache-2.0", "base_model_sha256": base_sha},
    )
    (ad / "adapter_model.safetensors").write_bytes(raw)
    (ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8.0,
                "use_rslora": False,
                "target_modules": ["q_proj"],
                "bias": "none",
                "base_model_sha256": base_sha,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return ad


def _write_fake_quantizer(path: Path, body: str) -> Path:
    script = f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {REPO_PYTHON!r})\n{body}\n"
    path.write_text(script, encoding="utf-8")
    path.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    return path


def _build_valid_quantizer_body(
    *,
    log_path: Path | None = None,
    kv_mutator: str = "",
    tensor_mutator: str = "",
    pad_4d_dims: bool = False,
    use_llama_order: bool = False,
    flood_stdio: bool = False,
    record_inode_path: Path | None = None,
) -> str:
    return f"""
import hashlib, json, os, re, struct, sys
from pathlib import Path
from ck_runtime.tensor_io import (
    GGUF_TYPE_STRING, GGUF_TYPE_UINT32, RawGgufBytes, parse_gguf_header, stream_write_gguf_v3,
)

args = sys.argv[1:]
pure = False
if args and args[0] == "--pure":
    pure = True
    args = args[1:]
in_path, out_path, qtype = Path(args[0]), Path(args[1]), args[2]
raw_in = in_path.read_bytes()
hdr = parse_gguf_header(raw_in, require_v3=True, skip_large_arrays=False, total_size=len(raw_in))

if {flood_stdio!r}:
    chunk = "X" * 65536
    for _ in range(80):
        sys.stdout.write(chunk)
        sys.stderr.write(chunk)
    sys.stdout.flush()
    sys.stderr.flush()

log_file = {str(log_path) if log_path is not None else None!r}
if log_file:
    stdin_eof = sys.stdin.read() == ""
    Path(log_file).write_text(json.dumps({{
        "argv": sys.argv[1:],
        "cwd": os.getcwd(),
        "pure": pure,
        "qtype": qtype,
        "in_sha256": hashlib.sha256(raw_in).hexdigest(),
        "env": dict(os.environ),
        "stdin_eof": stdin_eof,
    }}), encoding="utf-8")

ft_map = {{
    "Q4_0": (2, 2, 32, 18),
    "Q8_0": (7, 8, 32, 34),
    "Q4_K": (15, 12, 256, 144),
    "Q4_K_M": (15, 12, 256, 144),
    "Q6_K": (18, 14, 256, 210),
}}
ft, ggml_t, blk, bpb = ft_map[qtype]

kv = {{
    k: (int(hdr["kv_types"][k]), RawGgufBytes(hdr["kv_raw"][k]))
    for k in hdr["kv_types"]
}}
kv["general.file_type"] = (GGUF_TYPE_UINT32, ft)
kv["general.quantization_version"] = (GGUF_TYPE_UINT32, 2)
{kv_mutator}

tensors_in = list(hdr["tensors"])
if {use_llama_order!r}:
    def _lk(t):
        m = re.match(r"^blk\\.(\\d+)\\.(.*)$", t["name"])
        return (1, int(m.group(1)), m.group(2)) if m else (0, -1, t["name"])
    tensors_in.sort(key=_lk)

specs, items = [], []
for t in tensors_in:
    name = t["name"]
    dims = [int(x) for x in t["dims"]]
    out_dims = dims + [1] * (4 - len(dims)) if {pad_4d_dims!r} and len(dims) < 4 else list(dims)
    numel = 1
    for d in dims:
        numel *= d
    if len(dims) == 1:
        b = struct.pack(f"<{{numel}}f", *([1.0] * numel))
        specs.append((name, out_dims, 0, len(b)))
        items.append((name, [b]))
    else:
        n_blocks = numel // blk
        if ggml_t == 2:
            block = struct.pack("<e", 0.5) + (b"\\x77" * 16)
        elif ggml_t == 8:
            block = struct.pack("<e", 0.25) + (b"\\x01" * 32)
        else:
            block = b"\\x00" * bpb
        b = block * n_blocks
        specs.append((name, out_dims, ggml_t, len(b)))
        items.append((name, [b]))
{tensor_mutator}

stream_write_gguf_v3(out_path, kv, specs, items, alignment=32)
inode_file = {str(record_inode_path) if record_inode_path is not None else None!r}
if inode_file:
    st = os.stat(out_path)
    Path(inode_file).write_text(json.dumps({{"ino": st.st_ino, "dev": st.st_dev}}), encoding="utf-8")
"""


def test_allowed_quantize_types_align_with_core_validators() -> None:
    for qtype, fts in ALLOWED_QUANTIZE_TYPES.items():
        assert fts, f"{qtype} must map to at least one GGUF general.file_type"
        for ft in fts:
            assert ft in GGUF_FILE_TYPE_ALLOWED_TENSORS, f"{qtype} file_type={ft} missing from ck_core validators"
    assert PURE_QUANTIZE_TYPES <= set(ALLOWED_QUANTIZE_TYPES)
    for required in ("Q4_0", "Q8_0", "Q4_K", "Q5_0", "Q5_1", "Q6_K"):
        assert required in ALLOWED_QUANTIZE_TYPES


def test_quantize_merge_allowlist_env_toctou_free_publish_and_4d_llama_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path, include_embed=True, embed_rows=32, include_extra_proj=True)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=1)
    ad2 = _make_adapter(tmp_path, "ad2", base_sha, seed=2)
    log_path = tmp_path / "quant_log.json"
    inode_path = tmp_path / "quant_tmp_inode.json"
    qbin = _write_fake_quantizer(
        tmp_path / "fake-llama-quantize",
        _build_valid_quantizer_body(
            log_path=log_path,
            pad_4d_dims=True,
            use_llama_order=True,
            flood_stdio=True,
            record_inode_path=inode_path,
        ),
    )

    # P1-2: Inject ambient secrets, loader, Python, and proxy vars; NONE may reach child.
    for k, v in (
        ("AWS_SECRET_ACCESS_KEY", "dummy-aws-secret"),
        ("CK_AUDIT_DUMMY_TOKEN", "dummy-bearer-token"),
        ("LD_AUDIT", "/nonexistent/audit.so"),
        ("LD_PRELOAD", "/nonexistent/evil.so"),
        ("DYLD_PRINT_LIBRARIES", "1"),
        ("PYTHONHOME", "/nonexistent/pyhome"),
        ("PYTHONPATH", "/nonexistent/pypath"),
        ("HTTP_PROXY", "http://127.0.0.1:9999"),
        ("ALL_PROXY", "socks5://127.0.0.1:9999"),
        ("CK_TEST_QUANT_LOG", str(log_path)),
    ):
        monkeypatch.setenv(k, v)

    unq_dir = tmp_path / "out_unquant"
    unq_rec = merge_adapters(
        [ad1, ad2], unq_dir, weights=[0.5, 0.5], method="linear",
        merge_seed_hex=SEED_HEX, output_kind="merged-model", base_safetensors_path=base_st,
    )
    assert "quantize_type" not in unq_rec

    out_dir = tmp_path / "out_q4"
    rec = merge_adapters(
        [ad1, ad2], out_dir, weights=[0.5, 0.5], method="linear",
        merge_seed_hex=SEED_HEX, output_kind="merged-model", base_safetensors_path=base_st,
        quantize_type="Q4_0", llama_quantize_bin=qbin,
    )
    log = json.loads(log_path.read_text(encoding="utf-8"))
    child_env = log["env"]
    assert log["pure"] is True
    assert log["qtype"] == "Q4_0"
    assert log["stdin_eof"] is True
    assert log["in_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]
    for forbidden in (
        "AWS_SECRET_ACCESS_KEY", "CK_AUDIT_DUMMY_TOKEN", "LD_AUDIT", "LD_PRELOAD",
        "DYLD_PRINT_LIBRARIES", "PYTHONHOME", "PYTHONPATH", "HTTP_PROXY", "ALL_PROXY", "CK_TEST_QUANT_LOG",
    ):
        assert forbidden not in child_env, f"leaked env var {forbidden}"
    assert child_env["PATH"] == "/usr/bin:/bin"
    assert child_env["LANG"] == "C.UTF-8"
    assert child_env["LC_ALL"] == "C.UTF-8"
    assert child_env["HF_HUB_OFFLINE"] == "1"
    assert child_env["OMP_NUM_THREADS"] == "1"
    assert child_env["HOME"].startswith(log["cwd"])
    assert child_env["TMPDIR"].startswith(log["cwd"])
    # All path args passed to quantizer are canonical absolute paths.
    for arg in log["argv"]:
        if arg not in ("--pure", "Q4_0"):
            assert arg.startswith("/") and not arg.startswith("-")

    final_path = out_dir / "model.gguf"
    final_raw = final_path.read_bytes()
    val = validate_gguf_bytes(final_raw, require_v3=True)
    assert val["file_type"] == 2
    assert rec["quantize_type"] == "Q4_0"
    assert rec["unquantized_gguf_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]
    assert rec["gguf_sha256"] == hashlib.sha256(final_raw).hexdigest()
    assert rec["gguf_blake3"] == blake3.blake3(final_raw).hexdigest()
    assert rec["outputs"]["model.gguf"]["sha256"] == rec["gguf_sha256"]
    assert rec["outputs"]["model.gguf"]["blake3"] == rec["gguf_blake3"]
    assert json.loads((out_dir / "merge_manifest.json").read_text(encoding="utf-8")) == rec
    # P1-6: Published model.gguf must be a brand-new parent-created inode, NEVER the child-written quant_tmp inode.
    qt_inode = json.loads(inode_path.read_text(encoding="utf-8"))
    pub_st = os.lstat(final_path)
    assert (pub_st.st_dev, pub_st.st_ino) != (qt_inode["dev"], qt_inode["ino"])
    assert not list(out_dir.glob(".ck_quantize_*"))


def test_quantize_merge_relative_and_hyphen_out_dir_and_trusted_bin_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=11)
    log_path = tmp_path / "rel_log.json"
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body(log_path=log_path))

    # P2: Both relative `out` and hyphen-leading `-out` must resolve to canonical absolute paths in child argv.
    monkeypatch.chdir(tmp_path)
    for rel_name in ("rel_out", "-hyphen-out"):
        rec = merge_adapters(
            [ad1], Path(rel_name), method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin,
        )
        assert rec["quantize_type"] == "Q4_0"
        log = json.loads(log_path.read_text(encoding="utf-8"))
        for a in log["argv"]:
            if a not in ("--pure", "Q4_0"):
                assert a.startswith("/") and not a.startswith("-")
        assert (tmp_path / rel_name / "model.gguf").is_file()

    # P2: Untrusted directory prepended to ambient PATH must NOT be searched when bare command name is given.
    evil_dir = tmp_path / "evil_path_dir"
    evil_dir.mkdir()
    _write_fake_quantizer(evil_dir / "ck-nonexistent-quantizer", _build_valid_quantizer_body())
    monkeypatch.setenv("PATH", f"{evil_dir}:{os.environ.get('PATH', '')}")
    with pytest.raises(MergeConfigError, match="trusted system directories"):
        _qmerge([ad1], tmp_path / "out_evil_path", base_st, "ck-nonexistent-quantizer")
    ww_bin = _write_fake_quantizer(tmp_path / "ww-q", _build_valid_quantizer_body()); ww_bin.chmod(0o757)
    with pytest.raises(MergeConfigError, match="world-writable"):
        _qmerge([ad1], tmp_path / "out_ww", base_st, ww_bin)


def test_quantize_merge_cli_q8_0_from_base_gguf_and_mixed_q4_k(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_gg, base_sha = _make_base_q4_gguf(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad_gg", base_sha, seed=7, d_out=4, d_in=256)
    log_path = tmp_path / "quant_log_cli.json"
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
        try:
            os.kill(gpid, 0); time.sleep(0.02)
        except ProcessLookupError:
            alive = False; break
    if alive:
        os.kill(gpid, signal.SIGKILL)
    assert not alive, f"grandchild PID {gpid} survived process-group kill"


def test_quantize_merge_nonzero_rc_sanitizes_stderr_and_kills_grandchildren(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=3)
    bad_bin = _write_fake_quantizer(tmp_path / "fail-quantize", "import sys\nprint('SECRET_CHILD_STDERR_LEAK', file=sys.stderr)\nsys.exit(17)")
    out_dir = tmp_path / "out_fail_rc"
    with pytest.raises(MergeConfigError, match="exited with code 17") as exc_info:
        _qmerge([ad1], out_dir, base_st, bad_bin)
    assert "SECRET_CHILD_STDERR_LEAK" not in str(exc_info.value)
    assert not (out_dir / "model.gguf").exists() and not (out_dir / "merge_manifest.json").exists() and not list(out_dir.glob(".ck_quantize_*"))
    rc = ck_main(["merge", "--adapters", str(ad1), "--out", str(tmp_path / "out_cli_fail"), "--method", "linear", "--output-kind", "merged-model", "--base-safetensors", str(base_st), "--quantize-type", "Q4_0", "--llama-quantize-bin", str(bad_bin)])
    err_out = capsys.readouterr().err
    assert rc == 2 and "exited with code 17" in err_out and "SECRET_CHILD_STDERR_LEAK" not in err_out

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

    # P1-5: Rogue quantizer creates a POSIX FIFO at quantized.gguf -> must reject non-blocking (never hang!).
    fifo_bin = _write_fake_quantizer(tmp_path / "fifo-quantize", "import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.mkfifo(args[1])")
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="non-regular"):
        _qmerge([ad1], tmp_path / "out_fifo", base_st, fifo_bin)
    assert time.monotonic() - t0 < 5.0 and not (tmp_path / "out_fifo" / "model.gguf").exists()

    # P1-5: Rogue quantizer creates a huge sparse regular file exceeding unquant_size + 64 MiB -> rejected BEFORE read.
    sparse_bin = _write_fake_quantizer(tmp_path / "sparse-quantize", "import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nwith open(args[1], 'wb') as f:\n    f.truncate(128 * 1024 * 1024)")
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        _qmerge([ad1], tmp_path / "out_sparse", base_st, sparse_bin)
    assert not (tmp_path / "out_sparse" / "model.gguf").exists()

    # Corrupt non-GGUF output.
    corrupt_bin = _write_fake_quantizer(tmp_path / "corrupt-quantize", "from pathlib import Path\nargs = [a for a in sys.argv[1:] if a != '--pure']\nPath(args[1]).write_bytes(b'NOT_A_GGUF_FILE' * 8)")
    with pytest.raises(ArtifactValidationError):
        _qmerge([ad1], tmp_path / "out_corrupt", base_st, corrupt_bin)
    assert not (tmp_path / "out_corrupt" / "model.gguf").exists()

    # Wrong general.file_type.
    copy_f32_bin = _write_fake_quantizer(tmp_path / "copy-f32-quantize", "import shutil\nargs = [a for a in sys.argv[1:] if a != '--pure']\nshutil.copyfile(args[0], args[1])")
    with pytest.raises(ArtifactValidationError, match="general.file_type=0 does not match"):
        _qmerge([ad1], tmp_path / "out_wrong_ft", base_st, copy_f32_bin)

    # Symlink planted at output path.
    target = tmp_path / "external_target.gguf"
    target.write_bytes(b"placeholder")
    symlink_bin = _write_fake_quantizer(tmp_path / "symlink-quantize", f"import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.symlink({str(target)!r}, args[1])")
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        _qmerge([ad1], tmp_path / "out_symlink", base_st, symlink_bin)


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
        qbin = _write_fake_quantizer(tmp_path / f"kv-{label}", _build_valid_quantizer_body(kv_mutator=mut))
        with pytest.raises(ArtifactValidationError, match=match):
            _qmerge([ad1], tmp_path / f"out_kv_{label}", base_st, qbin)
        assert not (tmp_path / f"out_kv_{label}" / "model.gguf").exists()

    for label, tmut, match in (
        ("drop", "specs.pop(); items.pop()", "tensor count"),
        ("reshape", "specs[0] = (specs[0][0], [64, 16], specs[0][2], specs[0][3])", "dims"),
        ("reorder", "specs[0], specs[1] = specs[1], specs[0]; items[0], items[1] = items[1], items[0]", "ordering diverged"),
    ):
        qbin = _write_fake_quantizer(tmp_path / f"t-{label}", _build_valid_quantizer_body(tensor_mutator=tmut))
        with pytest.raises(ArtifactValidationError, match=match):
            _qmerge([ad1], tmp_path / f"out_t_{label}", base_st, qbin)

    nan_q4_mut = "for idx, (nm, chunks) in enumerate(items):\n    if nm == 'blk.0.attn_q.weight':\n        ba = bytearray(chunks[0]); ba[0:2] = struct.pack('<H', 0x7E00); items[idx] = (nm, [bytes(ba)])\n"
    with pytest.raises(ArtifactValidationError, match="non-finite F16 scale"):
        _qmerge([ad1], tmp_path / "out_nan_q4", base_st, _write_fake_quantizer(tmp_path / "nan-q4", _build_valid_quantizer_body(tensor_mutator=nan_q4_mut)))

    f32_emb_mut = "for idx, (nm, dm, gt, nb) in enumerate(specs):\n    if nm == 'token_embd.weight':\n        f32_b = struct.pack('<1024f', *([0.1] * 1024)); specs[idx] = (nm, dm, 0, len(f32_b)); items[idx] = (nm, [f32_b])\n"
    non_pure_bin = _write_fake_quantizer(tmp_path / "non-pure", _build_valid_quantizer_body(tensor_mutator=f32_emb_mut))
    with pytest.raises(ArtifactValidationError, match="pure --quantize-type Q4_0 requires ggml_type=2"):
        _qmerge([ad1], tmp_path / "out_non_pure", base_st, non_pure_bin)

    rng = np.random.default_rng(123)
    raw_k = write_safetensors({
        "model.layers.0.self_attn.q_proj.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()),
        "model.embed_tokens.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()),
        "model.norm.weight": TensorData("F32", (256,), np.ones((256,), dtype="<f4").tobytes()),
    })
    base_k_path = tmp_path / "base_k.safetensors"; base_k_path.write_bytes(raw_k)
    ad_k = _make_adapter(tmp_path, "ad_k", hashlib.sha256(raw_k).hexdigest(), seed=13, d_out=4, d_in=256)
    with pytest.raises(ArtifactValidationError, match="requires quantized ggml_type"):
        _qmerge([ad_k], tmp_path / "out_non_quant_k", base_k_path, non_pure_bin, qtype="Q4_K_M")

    tok_root = tmp_path / "tok_base"; tok_root.mkdir()
    tok_st, tok_sha = _make_base_safetensors(tok_root, include_embed=True, embed_rows=4)
    (tok_root / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 4}), encoding="utf-8")
    (tok_root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": [{"id": 2, "content": "<|im_start|>", "special": True}]}), encoding="utf-8")
    (tok_root / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages[0]['content'] }}"}), encoding="utf-8")
    ad_tok = _make_adapter(tok_root, "ad_tok", tok_sha, seed=17)
    tpl_mut_bin = _write_fake_quantizer(tmp_path / "mut-tpl", _build_valid_quantizer_body(kv_mutator='kv["tokenizer.chat_template"] = (GGUF_TYPE_STRING, "ATTACKER_TEMPLATE")'))
    with pytest.raises(ArtifactValidationError, match="mutated invariant metadata key 'tokenizer.chat_template'"):
        _qmerge([ad_tok], tmp_path / "out_mut_tpl", tok_st, tpl_mut_bin)


def test_quantize_merge_checked_staging_cleanup_no_symlink_follow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ext = tmp_path / "external_keep.txt"; ext.write_text("keep", encoding="utf-8")
    stage = tmp_path / "stage"; (stage / "sub").mkdir(parents=True); (stage / "sub" / "link").symlink_to(ext)
    _checked_remove_tree_nofollow(stage)
    assert not stage.exists() and ext.read_text(encoding="utf-8") == "keep"

    # P1-2: Symlinked ancestor rejected by _open_dir_chain_nofollow; TOCTOU expected_id swap rejected; 50-dir cleanup leaks 0 FDs.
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
    wide = tmp_path / "wide_50"
    for i in range(50):
        d = wide / f"d{i:02d}"; d.mkdir(parents=True); (d / "f.bin").write_bytes(b"x")
    fd_dir = Path("/dev/fd") if Path("/dev/fd").is_dir() else Path("/proc/self/fd")
    fds_before = len(os.listdir(fd_dir))
    _checked_remove_tree_nofollow(wide)
    assert not wide.exists() and len(os.listdir(fd_dir)) <= fds_before

    # Cleanup failure on success raises MergeConfigError; alongside primary error attaches __notes__ without masking primary error (P2-2).
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=19)
    qbin = _write_fake_quantizer(tmp_path / "ok-q", _build_valid_quantizer_body())
    import ck_runtime.merge as merge_mod
    real_rm = merge_mod._checked_remove_tree_nofollow

    def _boom(p: Path, *args: Any, **kwargs: Any) -> None:
        real_rm(p, *args, **kwargs)
        raise PermissionError("simulated staging cleanup EACCES")

    monkeypatch.setattr(merge_mod, "_checked_remove_tree_nofollow", _boom)
    with pytest.raises(MergeConfigError, match="failed to clean quantization staging directory"):
        _qmerge([ad1], tmp_path / "out_cleanup_err", base_st, qbin)
    fail_bin = _write_fake_quantizer(tmp_path / "fail-q", "import sys; sys.exit(9)")
    with pytest.raises(MergeConfigError, match="exited with code 9") as exc_info:
        _qmerge([ad1], tmp_path / "out_dual_err", base_st, fail_bin)
    assert any("staging cleanup also failed" in n for n in getattr(exc_info.value, "__notes__", ()))


@pytest.mark.parametrize("bad_qtype", ["", "q4_0", "F32", "BF16", "IQ4_XS", "IQ2_XXS", "--pure", "Q4_0;id"])
def test_quantize_merge_disallowed_quantize_type_rejected(tmp_path: Path, bad_qtype: str) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=5)
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body())

    with pytest.raises(MergeConfigError, match="unsupported --quantize-type"):
        merge_adapters(
            [ad1], tmp_path / "out_bad_q", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type=bad_qtype, llama_quantize_bin=qbin,
        )


def test_quantize_merge_config_guards_and_manifest_schema_semantics(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=6)
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _build_valid_quantizer_body())

    with pytest.raises(MergeConfigError, match="only supported with --output-kind merged-model"):
        merge_adapters([ad1], tmp_path / "out_ad", method="linear", output_kind="adapter", quantize_type="Q4_0", llama_quantize_bin=qbin)
    with pytest.raises(MergeConfigError, match="requires --quantize-type"):
        merge_adapters([ad1], tmp_path / "out_noqt", method="linear", output_kind="merged-model", base_safetensors_path=base_st, llama_quantize_bin=qbin)

    qbin_link = tmp_path / "link-quantize"
    qbin_link.symlink_to(qbin)
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        merge_adapters(
            [ad1], tmp_path / "out_bin_link", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin_link,
        )

    # P2: Exercise MERGE_MANIFEST_SCHEMA + validate_merge_manifest on every partial subset and contradictory digests.
    base_manifest: dict[str, Any] = {
        "schema": "common-knowledge.merge.v1",
        "method": "linear",
        "output_kind": "merged-model",
        "base_model_sha256": "a" * 64,
        "sorted_adapters": [{"adapter_sha256": "b" * 64, "weight": 1.0, "scaling_mode": "standard", "rank": 4, "alpha": 8.0}],
        "density": 0.5,
        "drop_rate": 0.1,
        "lambda": 1.0,
        "merge_seed_hex": SEED_HEX,
        "out_rank": 4,
        "min_energy_threshold": 0.95,
        "svd_algorithm": "none_full_rank",
        "global_retained_frobenius_energy_sq": 1.0,
        "layers": [{"layer_name": "blk.0.attn_q.weight", "shape": [32, 32], "svd_algorithm": "none_full_rank", "retained_frobenius_energy_sq": 1.0, "zero_norm": False}],
        "outputs": {"model.gguf": {"byte_length": 128, "sha256": "c" * 64, "blake3": "d" * 64}},
    }
    validate_merge_manifest(base_manifest)

    q_fields = {
        "quantize_type": "Q4_0",
        "unquantized_gguf_sha256": "e" * 64,
        "gguf_sha256": "c" * 64,
        "gguf_blake3": "d" * 64,
    }
    validate_merge_manifest({**base_manifest, **q_fields})

    # All 14 non-empty proper subsets of the 4 quantization fields must fail schema validation.
    keys = list(q_fields.keys())
    for r in (1, 2, 3):
        for subset in itertools.combinations(keys, r):
            bad = {**base_manifest, **{k: q_fields[k] for k in subset}}
            with pytest.raises(jsonschema.ValidationError):
                _MERGE_VALIDATOR.validate(bad)

    # Quantization fields on output_kind='adapter' must fail schema validation.
    with pytest.raises(jsonschema.ValidationError):
        _MERGE_VALIDATOR.validate({**base_manifest, "output_kind": "adapter", **q_fields})

    # Missing outputs['model.gguf'] on quantized manifest must fail schema validation.
    with pytest.raises(jsonschema.ValidationError):
        _MERGE_VALIDATOR.validate({
            **base_manifest,
            "outputs": {"other.bin": {"byte_length": 128, "sha256": "c" * 64, "blake3": "d" * 64}},
            **q_fields,
        })

    # Contradictory gguf_sha256 or gguf_blake3 vs outputs['model.gguf'] must fail validate_merge_manifest.
    with pytest.raises(MergeConfigError, match="gguf_sha256 disagrees"):
        validate_merge_manifest({**base_manifest, **q_fields, "gguf_sha256": "f" * 64})
    with pytest.raises(MergeConfigError, match="gguf_blake3 disagrees"):
        validate_merge_manifest({**base_manifest, **q_fields, "gguf_blake3": "f" * 64})


def test_safetensors_base_gguf_kv_strict_added_tokens_vocab_rows_and_caps(tmp_path: Path) -> None:
    """P1-1 & P1-10: strict added_tokens validation, embedding-row consistency, and pre-read file/template caps."""
    base_st, _ = _make_base_safetensors(tmp_path)
    valid_cfg = {
        "model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "vocab_size": 6,
    }
    valid_tok = {
        "model": {"vocab": {"a": 0, "b": 1, "<|im_start|>": 2, "<|im_end|>": 3}, "merges": ["a b"]},
        "added_tokens": [
            {"id": 2, "content": "<|im_start|>", "special": True},
            {"id": 3, "content": "<|im_end|>", "special": True},
            {"id": 4, "content": "<think>", "special": False},
            {"id": 5, "content": "</think>", "special": False},
        ],
    }
    valid_tcfg = {
        "eos_token": "<|im_end|>", "bos_token": "<|im_start|>",
        "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
    }
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(valid_tcfg), encoding="utf-8")

    hdr_with_emb = {"tensors": [{"name": "model.embed_tokens.weight", "shape": [6, 32]}]}
    arch, kv = _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    assert arch == "qwen3"
    assert kv["tokenizer.ggml.token_type"][1][1] == [1, 1, 3, 3, 4, 4]
    assert kv["tokenizer.ggml.tokens"][1][1] == ["a", "b", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    assert kv["qwen3.vocab_size"][1] == 6
    assert kv["tokenizer.ggml.pre"][1] == "qwen2"
    assert kv["tokenizer.ggml.add_bos_token"][1] is False
    assert "messages" in kv["tokenizer.chat_template"][1]

    # P1-1: config vocab_size != token_embd.weight rows -> fail closed.
    with pytest.raises(ArtifactValidationError, match="embedding row count"):
        _safetensors_base_gguf_kv(base_st, {"tensors": [{"name": "model.embed_tokens.weight", "shape": [4, 32]}]})

    # P1-1: malformed added_tokens cases MUST all fail closed (never silently filtered or coerced).
    bad_tokenizers: list[tuple[dict[str, Any], str]] = [
        ({"model": {"vocab": {"a": 0}}, "added_tokens": "not-a-list"}, "must be a JSON array"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": ["bad"]}, "must be a JSON object"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": -1, "content": "<neg>", "special": True}]}, "non-negative int"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": True, "content": "<bool>", "special": True}]}, "non-negative int"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "", "special": True}]}, "non-empty string"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<x>", "special": "false"}]}, "strict boolean"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<x>", "special": 0}]}, "strict boolean"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<first>", "special": True}, {"id": 2, "content": "<second>", "special": True}]}, "duplicate added_tokens id"),
        ({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 1, "content": "<conflict>", "special": True}]}, "conflicts with vocab token"),
        ({"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 6, "content": "<oob>", "special": True}]}, "out of range for vocab_size 6"),
        ({"model": {"vocab": {"a": 0, "b": 0}}}, "duplicate token id"),
        ({"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2_000_000, "content": "<boom>", "special": True}]}, "exceeds GGUF array cap"),
    ]
    for bad_obj, match in bad_tokenizers:
        (tmp_path / "tokenizer.json").write_text(json.dumps(bad_obj), encoding="utf-8")
        with pytest.raises(ArtifactValidationError, match=match):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)

    # Restore valid tokenizer; test out-of-range against embedding rows when config.json omits vocab_size.
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    cfg_no_vocab = {k: v for k, v in valid_cfg.items() if k != "vocab_size"}
    (tmp_path / "config.json").write_text(json.dumps(cfg_no_vocab), encoding="utf-8")
    with pytest.raises(ArtifactValidationError, match="out of range for vocab_size 4"):
        _safetensors_base_gguf_kv(base_st, {"tensors": [{"name": "model.embed_tokens.weight", "shape": [4, 32]}]})

    # P1-10: Oversized chat_template (> 65_536 UTF-8 bytes), oversized tokenizer_config.json, oversized config.json, and FIFO.
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "A" * (MAX_CHAT_TEMPLATE_BYTES + 1)}), encoding="utf-8"
    )
    with pytest.raises(ArtifactValidationError, match="chat_template exceeds"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)

    (tmp_path / "tokenizer_config.json").write_bytes(b"{" + b" " * (MAX_TOKENIZER_CONFIG_JSON_BYTES + 10) + b"}")
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        _safetensors_base_gguf_kv(base_st, hdr_with_emb)

    (tmp_path / "tokenizer_config.json").unlink()
    os.mkfifo(tmp_path / "tokenizer_config.json")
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

    # Round 3 P1-1: fail-closed container, UINT32, float32, merges, token-ID, and standalone tokenizer_config checks.
    (tmp_path / "config.json").write_text(json.dumps({**valid_cfg, "eos_token_id": [3, 2], "bos_token_id": 2}), encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text(json.dumps(valid_tok), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(valid_tcfg), encoding="utf-8")
    _, kv_tok_ids = _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    assert kv_tok_ids["tokenizer.ggml.eos_token_id"][1] == 3 and kv_tok_ids["tokenizer.ggml.bos_token_id"][1] == 2
    for bad_cfg in (
        {**valid_cfg, "model_type": 123}, {**valid_cfg, "model_type": "   "}, {**valid_cfg, "model_type": "qwen\x00"},
        {**valid_cfg, "hidden_size": True}, {**valid_cfg, "hidden_size": -1}, {**valid_cfg, "hidden_size": 1 << 32},
        {**valid_cfg, "rope_theta": "1e6"}, {**valid_cfg, "rope_theta": 1e300}, {**valid_cfg, "rms_norm_eps": 1e-300},
        {**valid_cfg, "rms_norm_eps": 0.0}, {**valid_cfg, "eos_token_id": [1, "bad"]}, {**valid_cfg, "eos_token_id": []},
        {**valid_cfg, "eos_token_id": 6}, {**valid_cfg, "bos_token_id": True},
    ):
        (tmp_path / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ArtifactValidationError):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    for bad_tok in (
        {"model": "bad"}, {"model": {"vocab": {}}}, {"model": {"vocab": {"a": 0}, "merges": "bad"}},
        {"model": {"vocab": {"a": 0}, "merges": [[1, 2]]}}, {"model": {"vocab": {"a": 0}, "merges": ["a\x00b"]}},
        {"model": {"vocab": {"a": 0}, "merges": [""]}},
    ):
        (tmp_path / "tokenizer.json").write_text(json.dumps(bad_tok), encoding="utf-8")
        with pytest.raises(ArtifactValidationError):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    # tokenizer_config.json MUST be validated even when tokenizer.json is absent, and cfg[k]=None cannot mask bad tcfg[k].
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({**valid_cfg, "eos_token_id": None}), encoding="utf-8")
    for bad_tcfg in ({"chat_template": "ok\x00bad"}, {"add_bos_token": "false"}, {"eos_token_id": -1}, {"eos_token_id": 99}):
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(bad_tcfg), encoding="utf-8")
        with pytest.raises(ArtifactValidationError):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)


# Independent literal ggml-common.h layouts (NOT derived from GGML_QUANTIZED_FLOAT_FIELDS):
# (name, ggml_type, optional file_type, blk_elems, blk_bytes, ((byte_offset, is_f32), ...))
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
    """P3-1: Independent literal ggml-common.h offsets (0xFF payload passes; +Inf/-Inf/qNaN fail across bytes + FD + NumPy/pure-Python)."""
    for name, gt, ft, be, bb, lit_fields in _LITERAL_GGML_LAYOUTS:
        assert GGML_QUANTIZED_FLOAT_FIELDS[name] == (bb, tuple((o, "F32" if f32 else "F16") for o, f32 in lit_fields))
        blk = bytearray([0xFF] * bb)
        for off, is_f32 in lit_fields:
            blk[off : off + (4 if is_f32 else 2)] = struct.pack("<f", 1.0) if is_f32 else struct.pack("<H", 0x3C00)
        two = bytes(blk) * 2
        for fp in (False, True):
            _check_quantized_finite_scales(name, memoryview(two), _force_pure_python=fp)
        if ft is not None:
            gp = tmp_path / f"{name}_ok.gguf"
            raw_ok = _mk_lit_gguf(ft, gt, be, two, gp)
            assert validate_gguf_bytes(raw_ok, require_v3=True)["file_type"] == ft
            with open(gp, "rb") as fh:
                assert validate_gguf_fd(fh.fileno(), total_size=len(raw_ok), require_v3=True, hash_digests=True)["sha256"] == hashlib.sha256(raw_ok).hexdigest()
        for off, is_f32 in lit_fields:
            bads = [struct.pack("<f", v) for v in (float("inf"), float("-inf"), float("nan"))] if is_f32 else [struct.pack("<H", b) for b in (0x7C00, 0xFC00, 0x7E00)]
            for idx, pat in enumerate(bads):
                bad = bytearray(two); bad[bb + off : bb + off + len(pat)] = pat
                for fp in (False, True):
                    with pytest.raises(ArtifactValidationError, match="non-finite"):
                        _check_quantized_finite_scales(name, memoryview(bad), _force_pure_python=fp)
                if ft is not None:
                    bp = tmp_path / f"{name}_bad_{off}_{idx}.gguf"
                    raw_bad = _mk_lit_gguf(ft, gt, be, bytes(bad), bp)
                    with pytest.raises(ArtifactValidationError, match="non-finite"):
                        validate_gguf_bytes(raw_bad, require_v3=True)
                    with open(bp, "rb") as fh:
                        with pytest.raises(ArtifactValidationError, match="non-finite"):
                            validate_gguf_fd(fh.fileno(), total_size=len(raw_bad), require_v3=True)
        with pytest.raises(ArtifactValidationError, match="not divisible"):
            _check_quantized_finite_scales(name, memoryview(b"\x00" * (bb - 1)))
    with pytest.raises(ArtifactValidationError, match="unsupported quantized"):
        _check_quantized_finite_scales("IQ4_XS", memoryview(b"\x00" * 32))


def test_streaming_gguf_fd_preflight_sparse_bomb_bounded_ram_and_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-3 & P2-1: zero-copy 2 GiB sparse bomb rejection, bounded-RAM streaming FD validation, digest-mismatch & post-replace rollback."""
    # 1) Multi-chunk (8 MiB) streaming validate_gguf_fd: exact digests, kv_sha256, bounded tracemalloc peak, polyglot/NaN/EOF-growth rejection.
    q4_blk = struct.pack("<H", 0x3C00) + (b"\x77" * 16)
    n_blks = (8 * 1024 * 1024) // 18
    body = q4_blk * n_blks
    big_p = tmp_path / "stream_8m.gguf"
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
    # Trailing ZIP EOCD in tail, mid-file NaN, and concurrent file growth all fail closed in validate_gguf_fd.
    for mut_name, mut_fn in (
        ("eocd", lambda b: b[:-4] + b"PK\x05\x06"),
        ("nan", lambda b: b[: sz - 18] + struct.pack("<H", 0x7E00) + b[sz - 16 :]),
    ):
        mp = tmp_path / f"bad_{mut_name}.gguf"; mp.write_bytes(mut_fn(big_p.read_bytes()))
        with open(mp, "rb") as fh, pytest.raises(ArtifactValidationError):
            validate_gguf_fd(fh.fileno(), total_size=mp.stat().st_size, require_v3=True)
    with open(big_p, "rb") as fh, pytest.raises(ArtifactValidationError):
        validate_gguf_fd(fh.fileno(), total_size=sz - 1, require_v3=True)
    # 2) Zero-copy 2 GiB sparse bomb fails preflight in < 0.5s with 0 bytes written to out_dir.
    import ck_runtime.merge as merge_mod
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad_s", base_sha, seed=29)
    bomb_2g = _write_fake_quantizer(tmp_path / "bomb-2g", "args = [a for a in sys.argv[1:] if a != '--pure']\nwith open(args[1], 'wb') as f:\n    f.truncate(2 * 1024 * 1024 * 1024)")
    monkeypatch.setattr(merge_mod, "MAX_QUANTIZED_GGUF_OVERHEAD_BYTES", 3 * 1024 * 1024 * 1024)
    out_2g = tmp_path / "out_2g"
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="magic"):
        _qmerge([ad1], out_2g, base_st, bomb_2g)
    assert time.monotonic() - t0 < 0.5 and not list(out_2g.glob("*.tmp")) and not (out_2g / "model.gguf").exists()
    # 3) Digest mismatch between stream-copy and validate_gguf_fd fails closed without publishing model.gguf.
    ok_q = _write_fake_quantizer(tmp_path / "ok-q-s", _build_valid_quantizer_body())
    real_vfd = merge_mod.validate_gguf_fd
    def _bad_dig(*a: Any, **kw: Any) -> dict[str, Any]:
        out = real_vfd(*a, **kw); out["sha256"] = "0" * 64; return out
    monkeypatch.setattr(merge_mod, "validate_gguf_fd", _bad_dig)
    with pytest.raises(ArtifactValidationError, match="digest diverged"):
        _qmerge([ad1], tmp_path / "out_dig", base_st, ok_q)
    assert not (tmp_path / "out_dig" / "model.gguf").exists()
    monkeypatch.setattr(merge_mod, "validate_gguf_fd", real_vfd)
    # 4) Post-replace fsync failure rolls back (unlinks) published model.gguf (P2-1).
    real_fsync, fsync_calls = os.fsync, [0]
    def _fail_dir_fsync(fd: int) -> None:
        fsync_calls[0] += 1
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("simulated post-replace dir fsync EIO")
        real_fsync(fd)
    monkeypatch.setattr(os, "fsync", _fail_dir_fsync)
    with pytest.raises(OSError, match="simulated post-replace dir fsync"):
        _qmerge([ad1], tmp_path / "out_rb", base_st, ok_q)
    monkeypatch.setattr(os, "fsync", real_fsync)
    assert not (tmp_path / "out_rb" / "model.gguf").exists()
    # 5) read_regular_nofollow eager cap rejects > MAX_EAGER_READ_BYTES without reading.
    huge_sp = tmp_path / "huge_sparse.bin"
    with open(huge_sp, "wb") as fh:
        fh.truncate(MAX_EAGER_READ_BYTES + 4096)
    with pytest.raises(ArtifactValidationError, match="eager-read cap"):
        read_regular_nofollow(huge_sp, max_bytes=MAX_EAGER_READ_BYTES + 8192, reject_if_exceeds=True)


def test_check_finite_floats_fast_exhaustive_f16_bf16_and_streaming_writers(tmp_path: Path) -> None:
    """P2/P3: Exhaustive 65,536-pattern F16/BF16 parity, F32/F64 adversarial cases, unaligned views, and streaming writers."""
    all_u16 = np.arange(65_536, dtype="<u2")
    for dtype, exp_mask in (("F16", 0x7C00), ("BF16", 0x7F80)):
        finite_patterns = all_u16[(all_u16 & exp_mask) != exp_mask]
        nonfinite_patterns = all_u16[(all_u16 & exp_mask) == exp_mask]
        assert len(finite_patterns) + len(nonfinite_patterns) == 65_536

        # All finite bit patterns (including +0, -0, all subnormals, max finite) accepted by BOTH helpers.
        f_bytes = finite_patterns.tobytes()
        _check_finite_floats(dtype, memoryview(f_bytes))
        _check_finite_floats_fast(dtype, memoryview(f_bytes))

        # Every single non-finite pattern (all NaN payloads, +Inf, -Inf) rejected by BOTH helpers.
        for bits in nonfinite_patterns.tolist():
            raw = struct.pack("<H", bits)
            with pytest.raises(ArtifactValidationError):
                _check_finite_floats(dtype, memoryview(raw))
            with pytest.raises(ArtifactValidationError):
                _check_finite_floats_fast(dtype, memoryview(raw))

        # Odd-length buffer rejected.
        with pytest.raises(ArtifactValidationError, match="not divisible"):
            _check_finite_floats_fast(dtype, memoryview(b"\x00\x00\x00"))

        # Unaligned memoryview slice (offset +1).
        padded = b"\xFF" + struct.pack("<HH", 0x0001, 0x8000) + b"\xFF"  # subnormal + -0.0
        _check_finite_floats_fast(dtype, memoryview(padded)[1:5])
        padded_nan = b"\x00" + struct.pack("<HH", 0x3C00, exp_mask | 1) + b"\x00"
        with pytest.raises(ArtifactValidationError):
            _check_finite_floats_fast(dtype, memoryview(padded_nan)[1:5])

    # F32 / F64: subnormals, -0.0, sNaN, qNaN, negative NaN, +Inf, -Inf, odd lengths, unaligned views, multi-slice (>1 MiB).
    for dtype, fmt, width in (("F32", "<f", 4), ("F64", "<d", 8)):
        subnormal = 1e-40 if dtype == "F32" else 1e-315
        ok = struct.pack(fmt, 0.0) + struct.pack(fmt, -0.0) + struct.pack(fmt, subnormal) + struct.pack(fmt, -subnormal)
        _check_finite_floats(dtype, memoryview(ok))
        _check_finite_floats_fast(dtype, memoryview(ok))
        _check_finite_floats_fast(dtype, memoryview(b"\xAB" + ok + b"\xCD")[1 : 1 + len(ok)])
        with pytest.raises(ArtifactValidationError, match="not divisible"):
            _check_finite_floats_fast(dtype, memoryview(b"\x00" * (width - 1)))

        bad_vals = [float("nan"), float("-nan"), float("inf"), float("-inf")]
        raw_bads = [struct.pack(fmt, v) for v in bad_vals]
        # Explicit sNaN payload.
        raw_bads.append(struct.pack("<I", 0x7F800001) if dtype == "F32" else struct.pack("<Q", 0x7FF0000000000001))
        for rb in raw_bads:
            with pytest.raises(ArtifactValidationError):
                _check_finite_floats(dtype, memoryview(rb))
            with pytest.raises(ArtifactValidationError):
                _check_finite_floats_fast(dtype, memoryview(rb))

    # Multi-slice (> 1 MiB) chunked scan catches a single NaN in slice #2.
    big = bytearray(1_048_576 + 16)
    big[1_048_576 + 4 : 1_048_576 + 8] = struct.pack("<f", float("nan"))
    with pytest.raises(ArtifactValidationError, match="non-finite F32"):
        _check_finite_floats_fast("F32", memoryview(big))

    # Both streaming writers reject non-finite tensors fail-closed without publishing output.
    bad_st = tmp_path / "bad_stream.safetensors"
    with pytest.raises(ArtifactValidationError, match="non-finite F32"):
        stream_write_safetensors(
            bad_st,
            [("w", "F32", [2], 8)],
            [("w", "F32", [struct.pack("<ff", 1.0, float("nan"))])],
        )
    assert not bad_st.exists()

    bad_gg = tmp_path / "bad_stream.gguf"
    kv = {
        "general.architecture": (GGUF_TYPE_STRING, "qwen3"),
        "general.type": (GGUF_TYPE_STRING, "model"),
        "general.file_type": (GGUF_TYPE_UINT32, 0),
        "general.license": (GGUF_TYPE_STRING, "Apache-2.0"),
        "general.alignment": (GGUF_TYPE_UINT32, 32),
    }
    with pytest.raises(ArtifactValidationError, match="non-finite F32"):
        stream_write_gguf_v3(
            bad_gg,
            kv,
            [("w", [2], 0, 8)],
            [("w", [struct.pack("<ff", 1.0, float("-inf"))])],
        )
    assert not bad_gg.exists()


def test_read_regular_nofollow_fifo_and_strict_cap(tmp_path: Path) -> None:
    """Direct regression test for FIFO non-blocking rejection and reject_if_exceeds cap."""
    fifo = tmp_path / "test.fifo"
    os.mkfifo(fifo)
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="non-regular"):
        read_regular_nofollow(fifo, max_bytes=16, reject_if_exceeds=True)
    assert time.monotonic() - t0 < 2.0

    f = tmp_path / "small.bin"
    f.write_bytes(b"0123456789")
    assert read_regular_nofollow(f, max_bytes=4) == b"0123"
    assert read_regular_nofollow(f, max_bytes=10, reject_if_exceeds=True) == b"0123456789"
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        read_regular_nofollow(f, max_bytes=9, reject_if_exceeds=True)