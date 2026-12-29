# SPDX-License-Identifier: Apache-2.0
"""Adversarial pure-NumPy tests for fail-closed post-merge GGUF quantization and finite-value validation."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import signal
import stat
import struct
import sys
import time
from pathlib import Path
from typing import Any

import blake3
import jsonschema
import numpy as np
import pytest

from ck_core.cli import main as ck_main
from ck_core.validators import (
    ArtifactValidationError,
    GGML_QUANTIZED_FLOAT_FIELDS,
    GGUF_FILE_TYPE_ALLOWED_TENSORS,
    _check_finite_floats,
    _check_quantized_finite_scales,
    validate_gguf_bytes,
)
from ck_runtime.merge import (
    ALLOWED_QUANTIZE_TYPES,
    MAX_CHAT_TEMPLATE_BYTES,
    MAX_CONFIG_JSON_BYTES,
    MAX_TOKENIZER_CONFIG_JSON_BYTES,
    MERGE_MANIFEST_SCHEMA,
    PURE_QUANTIZE_TYPES,
    MergeConfigError,
    _MERGE_VALIDATOR,
    _checked_remove_tree_nofollow,
    _safetensors_base_gguf_kv,
    merge_adapters,
    validate_merge_manifest,
)
from ck_runtime.tensor_io import (
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    TensorData,
    _check_finite_floats_fast,
    read_regular_nofollow,
    stream_write_gguf_v3,
    stream_write_safetensors,
    write_safetensors,
)

REPO_PYTHON = str((Path(__file__).resolve().parent.parent / "python").resolve())
SEED_HEX = "11" * 32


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
        merge_adapters(
            [ad1], tmp_path / "out_evil_path", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin="ck-nonexistent-quantizer",
        )

    # World-writable quantizer binary rejected.
    ww_bin = _write_fake_quantizer(tmp_path / "ww-q", _build_valid_quantizer_body())
    ww_bin.chmod(0o757)
    with pytest.raises(MergeConfigError, match="world-writable"):
        merge_adapters(
            [ad1], tmp_path / "out_ww", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=ww_bin,
        )


def test_quantize_merge_cli_q8_0_from_base_gguf_and_mixed_q4_k(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_gg, base_sha = _make_base_q4_gguf(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad_gg", base_sha, seed=7, d_out=4, d_in=256)
    log_path = tmp_path / "quant_log_cli.json"
    qbin = _write_fake_quantizer(tmp_path / "fake-llama-quantize", _build_valid_quantizer_body(log_path=log_path))

    out_q8 = tmp_path / "out_cli_q8"
    rc = ck_main([
        "merge", "--adapters", str(ad1), "--out", str(out_q8), "--method", "linear",
        "--output-kind", "merged-model", "--base-gguf", str(base_gg), "--allow-dequant-merge",
        "--quantize-type", "Q8_0", "--llama-quantize-bin", str(qbin),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["quantize_type"] == "Q8_0"
    assert validate_gguf_bytes((out_q8 / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 7

    # Mixed-K type must NOT pass --pure.
    out_q4k = tmp_path / "out_cli_q4k"
    rec_k = merge_adapters(
        [ad1], out_q4k, method="linear", output_kind="merged-model",
        base_gguf_path=base_gg, allow_dequant_merge=True, quantize_type="Q4_K", llama_quantize_bin=qbin,
    )
    assert rec_k["quantize_type"] == "Q4_K"
    assert json.loads(log_path.read_text(encoding="utf-8"))["pure"] is False
    assert validate_gguf_bytes((out_q4k / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 15


def test_quantize_merge_nonzero_rc_sanitizes_stderr_and_kills_grandchildren(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=3)

    # Child prints sensitive sentinel to stderr and exits 17 -> error message must NOT leak child stderr.
    bad_bin = _write_fake_quantizer(
        tmp_path / "fail-quantize",
        "import sys\nprint('SECRET_CHILD_STDERR_LEAK', file=sys.stderr)\nsys.exit(17)",
    )
    out_dir = tmp_path / "out_fail_rc"
    with pytest.raises(MergeConfigError, match="exited with code 17") as exc_info:
        merge_adapters(
            [ad1], out_dir, method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=bad_bin,
        )
    assert "SECRET_CHILD_STDERR_LEAK" not in str(exc_info.value)
    assert not (out_dir / "model.gguf").exists()
    assert not (out_dir / "merge_manifest.json").exists()
    assert not list(out_dir.glob(".ck_quantize_*"))

    rc = ck_main([
        "merge", "--adapters", str(ad1), "--out", str(tmp_path / "out_cli_fail"),
        "--method", "linear", "--output-kind", "merged-model", "--base-safetensors", str(base_st),
        "--quantize-type", "Q4_0", "--llama-quantize-bin", str(bad_bin),
    ])
    assert rc == 2
    err_out = capsys.readouterr().err
    assert "exited with code 17" in err_out
    assert "SECRET_CHILD_STDERR_LEAK" not in err_out

    # P1-3: Child forks a long-lived grandchild in its process group and times out -> grandchild MUST be killed.
    pid_file_to = tmp_path / "grand_timeout.pid"
    fork_timeout_bin = _write_fake_quantizer(
        tmp_path / "fork-timeout",
        f"""
import subprocess, sys, time
from pathlib import Path
gp = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(pid_file_to)!r}).write_text(str(gp.pid), encoding="utf-8")
time.sleep(60)
""",
    )
    with pytest.raises(MergeConfigError, match="timed out"):
        merge_adapters(
            [ad1], tmp_path / "out_fork_to", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=fork_timeout_bin,
            quantize_timeout_sec=0.4,
        )
    gpid_to = int(pid_file_to.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(gpid_to, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            alive = False
            break
    if alive:
        os.kill(gpid_to, signal.SIGKILL)
    assert not alive, f"grandchild PID {gpid_to} survived timeout process-group kill"

    # P1-3: Child forks a grandchild and exits 0 normally -> grandchild MUST still be killed before publication.
    pid_file_ok = tmp_path / "grand_exit0.pid"
    fork_ok_bin = _write_fake_quantizer(
        tmp_path / "fork-ok",
        f"""
import subprocess, sys
from pathlib import Path
gp = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
Path({str(pid_file_ok)!r}).write_text(str(gp.pid), encoding="utf-8")
""" + _build_valid_quantizer_body(),
    )
    merge_adapters(
        [ad1], tmp_path / "out_fork_ok", method="linear", output_kind="merged-model",
        base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=fork_ok_bin,
    )
    gpid_ok = int(pid_file_ok.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive_ok = True
    while time.monotonic() < deadline:
        try:
            os.kill(gpid_ok, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            alive_ok = False
            break
    if alive_ok:
        os.kill(gpid_ok, signal.SIGKILL)
    assert not alive_ok, f"grandchild PID {gpid_ok} survived normal-exit process-group kill"


def test_quantize_merge_rejects_fifo_sparse_bomb_symlink_corrupt_and_wrong_ft(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=4)

    # P1-5: Rogue quantizer creates a POSIX FIFO at quantized.gguf -> must reject non-blocking (never hang!).
    fifo_bin = _write_fake_quantizer(
        tmp_path / "fifo-quantize",
        "import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.mkfifo(args[1])",
    )
    t0 = time.monotonic()
    with pytest.raises(ArtifactValidationError, match="non-regular"):
        merge_adapters(
            [ad1], tmp_path / "out_fifo", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=fifo_bin,
        )
    assert time.monotonic() - t0 < 5.0
    assert not (tmp_path / "out_fifo" / "model.gguf").exists()

    # P1-5: Rogue quantizer creates a huge sparse regular file exceeding unquant_size + 64 MiB -> rejected BEFORE read.
    sparse_bin = _write_fake_quantizer(
        tmp_path / "sparse-quantize",
        "import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nwith open(args[1], 'wb') as f:\n    f.truncate(128 * 1024 * 1024)",
    )
    with pytest.raises(ArtifactValidationError, match="exceeds cap"):
        merge_adapters(
            [ad1], tmp_path / "out_sparse", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=sparse_bin,
        )
    assert not (tmp_path / "out_sparse" / "model.gguf").exists()

    # Corrupt non-GGUF output.
    corrupt_bin = _write_fake_quantizer(
        tmp_path / "corrupt-quantize",
        "from pathlib import Path\nargs = [a for a in sys.argv[1:] if a != '--pure']\nPath(args[1]).write_bytes(b'NOT_A_GGUF_FILE' * 8)",
    )
    with pytest.raises(ArtifactValidationError):
        merge_adapters(
            [ad1], tmp_path / "out_corrupt", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=corrupt_bin,
        )
    assert not (tmp_path / "out_corrupt" / "model.gguf").exists()

    # Wrong general.file_type.
    copy_f32_bin = _write_fake_quantizer(
        tmp_path / "copy-f32-quantize",
        "import shutil\nargs = [a for a in sys.argv[1:] if a != '--pure']\nshutil.copyfile(args[0], args[1])",
    )
    with pytest.raises(ArtifactValidationError, match="general.file_type=0 does not match"):
        merge_adapters(
            [ad1], tmp_path / "out_wrong_ft", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=copy_f32_bin,
        )

    # Symlink planted at output path.
    target = tmp_path / "external_target.gguf"
    target.write_bytes(b"placeholder")
    symlink_bin = _write_fake_quantizer(
        tmp_path / "symlink-quantize",
        f"import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.symlink({str(target)!r}, args[1])",
    )
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        merge_adapters(
            [ad1], tmp_path / "out_symlink", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=symlink_bin,
        )


def test_quantize_merge_rejects_kv_tensor_tampering_nan_scales_and_non_pure_2d_weights(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path, include_embed=True, embed_rows=32, include_extra_proj=True)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=9)

    # P1-7: Mutated general.architecture, general.type, general.license, dropped/mutated ck.* provenance, extra KV.
    kv_attacks = [
        ("arch", 'kv["general.architecture"] = (GGUF_TYPE_STRING, "attacker-arch")', "mutated invariant metadata"),
        ("type", 'kv["general.type"] = (GGUF_TYPE_STRING, "adapter")', "general.type must be 'model'"),
        ("lic", 'kv["general.license"] = (GGUF_TYPE_STRING, "GPL-3.0-only")', "general.license"),
        ("drop_prov", 'kv.pop("ck.base_model_sha256", None)', "metadata key set diverged"),
        ("extra_kv", 'kv["attacker.injected"] = (GGUF_TYPE_STRING, "pwn")', "metadata key set diverged"),
        ("mut_prov", 'kv["ck.merge_method"] = (GGUF_TYPE_STRING, "tampered")', "mutated invariant metadata"),
        ("bad_qver", 'kv["general.quantization_version"] = (GGUF_TYPE_STRING, "2")', "general.quantization_version"),
    ]
    for label, mut, match in kv_attacks:
        qbin = _write_fake_quantizer(tmp_path / f"kv-{label}", _build_valid_quantizer_body(kv_mutator=mut))
        with pytest.raises(ArtifactValidationError, match=match):
            merge_adapters(
                [ad1], tmp_path / f"out_kv_{label}", method="linear", output_kind="merged-model",
                base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin,
            )
        assert not (tmp_path / f"out_kv_{label}" / "model.gguf").exists()

    # P1-7: Dropped tensor, reshaped tensor, arbitrarily reordered tensors.
    tensor_attacks = [
        ("drop", "specs.pop(); items.pop()", "tensor count"),
        (
            "reshape",
            "specs[0] = (specs[0][0], [64, 16], specs[0][2], specs[0][3])",
            "dims",
        ),
        (
            "reorder",
            "specs[0], specs[1] = specs[1], specs[0]; items[0], items[1] = items[1], items[0]",
            "ordering diverged",
        ),
    ]
    for label, tmut, match in tensor_attacks:
        qbin = _write_fake_quantizer(tmp_path / f"t-{label}", _build_valid_quantizer_body(tensor_mutator=tmut))
        with pytest.raises(ArtifactValidationError, match=match):
            merge_adapters(
                [ad1], tmp_path / f"out_t_{label}", method="linear", output_kind="merged-model",
                base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin,
            )

    # P1-8: Quantizer emits a Q4_0 tensor with a NaN F16 block scale (0x7E00) -> rejected fail-closed!
    nan_q4_mut = (
        "for idx, (nm, chunks) in enumerate(items):\n"
        "    if nm == 'blk.0.attn_q.weight':\n"
        "        ba = bytearray(chunks[0])\n"
        "        ba[0:2] = struct.pack('<H', 0x7E00)\n"
        "        items[idx] = (nm, [bytes(ba)])\n"
    )
    nan_bin = _write_fake_quantizer(tmp_path / "nan-q4", _build_valid_quantizer_body(tensor_mutator=nan_q4_mut))
    with pytest.raises(ArtifactValidationError, match="non-finite F16 scale"):
        merge_adapters(
            [ad1], tmp_path / "out_nan_q4", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=nan_bin,
        )

    # P1-9: Rogue quantizer ignores --pure and leaves 2D token_embd.weight as F32 -> rejected fail-closed!
    f32_emb_mut = (
        "for idx, (nm, dm, gt, nb) in enumerate(specs):\n"
        "    if nm == 'token_embd.weight':\n"
        "        f32_b = struct.pack('<1024f', *([0.1] * 1024))\n"
        "        specs[idx] = (nm, dm, 0, len(f32_b))\n"
        "        items[idx] = (nm, [f32_b])\n"
    )
    non_pure_bin = _write_fake_quantizer(tmp_path / "non-pure", _build_valid_quantizer_body(tensor_mutator=f32_emb_mut))
    with pytest.raises(ArtifactValidationError, match="pure --quantize-type Q4_0 requires ggml_type=2"):
        merge_adapters(
            [ad1], tmp_path / "out_non_pure", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=non_pure_bin,
        )

    # P1-9: K-quant profile (Q4_K_M) must also reject unquantized 2D F32 token_embd.weight.
    rng = np.random.default_rng(123)
    raw_k = write_safetensors({
        "model.layers.0.self_attn.q_proj.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()),
        "model.embed_tokens.weight": TensorData("F32", (4, 256), rng.standard_normal((4, 256)).astype("<f4").tobytes()),
        "model.norm.weight": TensorData("F32", (256,), np.ones((256,), dtype="<f4").tobytes()),
    })
    base_k_path = tmp_path / "base_k.safetensors"
    base_k_path.write_bytes(raw_k)
    ad_k = _make_adapter(tmp_path, "ad_k", hashlib.sha256(raw_k).hexdigest(), seed=13, d_out=4, d_in=256)
    with pytest.raises(ArtifactValidationError, match="requires quantized ggml_type"):
        merge_adapters(
            [ad_k], tmp_path / "out_non_quant_k", method="linear", output_kind="merged-model",
            base_safetensors_path=base_k_path, quantize_type="Q4_K_M", llama_quantize_bin=non_pure_bin,
        )

    # P1-7: Mutated tokenizer.chat_template on a tokenizer-equipped base model is caught byte-for-byte.
    tok_root = tmp_path / "tok_base"
    tok_root.mkdir()
    tok_st, tok_sha = _make_base_safetensors(tok_root, include_embed=True, embed_rows=4)
    (tok_root / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 4}), encoding="utf-8")
    (tok_root / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 1}, "merges": []}, "added_tokens": [{"id": 2, "content": "<|im_start|>", "special": True}]}),
        encoding="utf-8",
    )
    (tok_root / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages[0]['content'] }}"}), encoding="utf-8"
    )
    ad_tok = _make_adapter(tok_root, "ad_tok", tok_sha, seed=17)
    tpl_mut_bin = _write_fake_quantizer(
        tmp_path / "mut-tpl",
        _build_valid_quantizer_body(kv_mutator='kv["tokenizer.chat_template"] = (GGUF_TYPE_STRING, "ATTACKER_TEMPLATE")'),
    )
    with pytest.raises(ArtifactValidationError, match="mutated invariant metadata key 'tokenizer.chat_template'"):
        merge_adapters(
            [ad_tok], tmp_path / "out_mut_tpl", method="linear", output_kind="merged-model",
            base_safetensors_path=tok_st, quantize_type="Q4_0", llama_quantize_bin=tpl_mut_bin,
        )


def test_quantize_merge_checked_staging_cleanup_no_symlink_follow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # _checked_remove_tree_nofollow removes nested files/symlinks without touching external symlink targets.
    ext = tmp_path / "external_keep.txt"
    ext.write_text("keep", encoding="utf-8")
    stage = tmp_path / "stage"
    (stage / "sub").mkdir(parents=True)
    (stage / "sub" / "link").symlink_to(ext)
    _checked_remove_tree_nofollow(stage)
    assert not stage.exists()
    assert ext.read_text(encoding="utf-8") == "keep"

    # Cleanup failure on otherwise successful merge must raise MergeConfigError (never silently ignored).
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=19)
    qbin = _write_fake_quantizer(tmp_path / "ok-q", _build_valid_quantizer_body())
    import ck_runtime.merge as merge_mod
    real_rm = merge_mod._checked_remove_tree_nofollow

    def _boom(p: Path) -> None:
        real_rm(p)
        raise PermissionError("simulated staging cleanup EACCES")

    monkeypatch.setattr(merge_mod, "_checked_remove_tree_nofollow", _boom)
    with pytest.raises(MergeConfigError, match="failed to clean quantization staging directory"):
        merge_adapters(
            [ad1], tmp_path / "out_cleanup_err", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin,
        )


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
        (
            {"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2, "content": "<first>", "special": True}, {"id": 2, "content": "<second>", "special": True}]},
            "duplicate added_tokens id",
        ),
        (
            {"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 1, "content": "<conflict>", "special": True}]},
            "conflicts with vocab token",
        ),
        (
            {"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 6, "content": "<oob>", "special": True}]},
            "out of range for vocab_size 6",
        ),
        (
            {"model": {"vocab": {"a": 0, "b": 0}}},
            "duplicate token id",
        ),
        (
            {"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 2_000_000, "content": "<boom>", "special": True}]},
            "exceeds GGUF array cap",
        ),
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

    # Oversized tokenizer.json rejected before JSON parsing.
    (tmp_path / "config.json").write_text(json.dumps(valid_cfg), encoding="utf-8")
    import ck_runtime.merge as merge_mod
    orig_cap = merge_mod.MAX_TOKENIZER_JSON_BYTES
    try:
        merge_mod.MAX_TOKENIZER_JSON_BYTES = 256
        (tmp_path / "tokenizer.json").write_bytes(b"{" + b" " * 512 + b"}")
        with pytest.raises(ArtifactValidationError, match="exceeds cap"):
            _safetensors_base_gguf_kv(base_st, hdr_with_emb)
    finally:
        merge_mod.MAX_TOKENIZER_JSON_BYTES = orig_cap


def test_quantized_block_finite_scales_all_14_formats_numpy_and_pure_python() -> None:
    """P1-8: Every quantized block format rejects NaN/Inf on every scale/min field in both NumPy and pure-Python modes."""
    for tname, (blk_bytes, fields) in GGML_QUANTIZED_FLOAT_FIELDS.items():
        # Valid block (finite 1.0 in every float scale/min slot).
        valid_blk = bytearray(blk_bytes)
        for off, ftype in fields:
            valid_blk[off : off + (4 if ftype == "F32" else 2)] = (
                struct.pack("<f", 1.0) if ftype == "F32" else struct.pack("<H", 0x3C00)
            )
        valid_buf = bytes(valid_blk) * 3
        _check_quantized_finite_scales(tname, memoryview(valid_buf), _force_pure_python=False)
        _check_quantized_finite_scales(tname, memoryview(valid_buf), _force_pure_python=True)

        # Inject NaN and -Inf into block #2 at every scale/min offset.
        for off, ftype in fields:
            bad_patterns = (
                [struct.pack("<f", float("nan")), struct.pack("<f", float("-inf"))]
                if ftype == "F32"
                else [struct.pack("<H", 0x7E00), struct.pack("<H", 0xFC00)]
            )
            for pat in bad_patterns:
                bad_buf = bytearray(valid_buf)
                bad_buf[blk_bytes + off : blk_bytes + off + len(pat)] = pat
                for force_py in (False, True):
                    with pytest.raises(ArtifactValidationError, match="non-finite"):
                        _check_quantized_finite_scales(tname, memoryview(bad_buf), _force_pure_python=force_py)

        # Unaligned buffer length fails closed.
        with pytest.raises(ArtifactValidationError, match="not divisible"):
            _check_quantized_finite_scales(tname, memoryview(b"\x00" * (blk_bytes - 1)))

    # Unknown quantized type fails closed.
    with pytest.raises(ArtifactValidationError, match="unsupported quantized"):
        _check_quantized_finite_scales("IQ4_XS", memoryview(b"\x00" * 32))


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