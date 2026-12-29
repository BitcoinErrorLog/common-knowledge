# SPDX-License-Identifier: Apache-2.0
"""Tests for opt-in post-merge llama-quantize export in `ck merge --output-kind merged-model`."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import sys
from pathlib import Path
from typing import Any

import blake3
import numpy as np
import pytest

from ck_core.cli import main as ck_main
from ck_core.validators import ArtifactValidationError, GGUF_FILE_TYPE_ALLOWED_TENSORS, validate_gguf_bytes
from ck_runtime.merge import (
    ALLOWED_QUANTIZE_TYPES,
    MERGE_MANIFEST_SCHEMA,
    PURE_QUANTIZE_TYPES,
    MergeConfigError,
    merge_adapters,
)
from ck_runtime.tensor_io import (
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    TensorData,
    stream_write_gguf_v3,
    tensor_from_floats,
    write_safetensors,
)

REPO_PYTHON = str((Path(__file__).resolve().parent.parent / "python").resolve())
SEED_HEX = "11" * 32


def _make_base_safetensors(root: Path) -> tuple[Path, str]:
    """Create a synthetic (32, 32) F32 safetensors base model compatible with Q4_0/Q8_0/Q4_K."""
    rng = np.random.default_rng(42)
    w = rng.standard_normal((32, 32)).astype("<f4")
    norm = np.ones((32,), dtype="<f4")
    raw = write_safetensors(
        {
            "model.layers.0.self_attn.q_proj.weight": TensorData("F32", (32, 32), w.tobytes()),
            "model.norm.weight": TensorData("F32", (32,), norm.tobytes()),
        }
    )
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


_FAKE_VALID_QUANTIZER = r"""
import hashlib, json, os, struct, sys
from pathlib import Path
from ck_runtime.tensor_io import (
    GGUF_TYPE_STRING, GGUF_TYPE_UINT32, parse_gguf_header, stream_write_gguf_v3,
)

args = sys.argv[1:]
pure = False
if args and args[0] == "--pure":
    pure = True
    args = args[1:]
in_path, out_path, qtype = Path(args[0]), Path(args[1]), args[2]
raw_in = in_path.read_bytes()
hdr = parse_gguf_header(raw_in, require_v3=True, total_size=len(raw_in))

# Record invocation metadata for test assertions when CK_TEST_LOG is set.
log_file = os.environ.get("CK_TEST_QUANT_LOG")
if log_file:
    Path(log_file).write_text(json.dumps({
        "argv": sys.argv[1:],
        "pure": pure,
        "qtype": qtype,
        "in_sha256": hashlib.sha256(raw_in).hexdigest(),
        "env_http_proxy": os.environ.get("HTTP_PROXY"),
        "env_ld_preload": os.environ.get("LD_PRELOAD"),
        "env_hf_offline": os.environ.get("HF_HUB_OFFLINE"),
        "env_omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }), encoding="utf-8")

ft_map = {
    "Q4_0": (2, 2, 32, 18),
    "Q8_0": (7, 8, 32, 34),
    "Q4_K": (15, 12, 256, 144),
    "Q4_K_M": (15, 12, 256, 144),
    "Q6_K": (18, 14, 256, 210),
}
ft, ggml_t, blk, bpb = ft_map[qtype]

kv = {
    "general.architecture": (GGUF_TYPE_STRING, str(hdr["metadata"].get("general.architecture", "qwen3"))),
    "general.type": (GGUF_TYPE_STRING, "model"),
    "general.file_type": (GGUF_TYPE_UINT32, ft),
    "general.license": (GGUF_TYPE_STRING, str(hdr["metadata"].get("general.license", "Apache-2.0"))),
    "general.alignment": (GGUF_TYPE_UINT32, 32),
}
specs, items = [], []
for t in hdr["tensors"]:
    name = t["name"]
    dims = [int(x) for x in t["dims"]]
    numel = 1
    for d in dims:
        numel *= d
    if len(dims) == 1:
        b = struct.pack(f"<{numel}f", *([1.0] * numel))
        specs.append((name, dims, 0, len(b)))
        items.append((name, [b]))
    else:
        n_blocks = numel // blk
        if ggml_t == 2:
            block = struct.pack("<e", 0.5) + (b"\x77" * 16)
        elif ggml_t == 8:
            block = struct.pack("<e", 0.25) + (b"\x01" * 32)
        else:
            block = b"\x00" * bpb
        b = block * n_blocks
        specs.append((name, dims, ggml_t, len(b)))
        items.append((name, [b]))

stream_write_gguf_v3(out_path, kv, specs, items, alignment=32)
"""


def test_allowed_quantize_types_align_with_core_validators() -> None:
    for qtype, fts in ALLOWED_QUANTIZE_TYPES.items():
        assert fts, f"{qtype} must map to at least one GGUF general.file_type"
        for ft in fts:
            assert ft in GGUF_FILE_TYPE_ALLOWED_TENSORS, f"{qtype} file_type={ft} missing from ck_core validators"
    assert PURE_QUANTIZE_TYPES <= set(ALLOWED_QUANTIZE_TYPES)
    for required in ("Q4_0", "Q8_0", "Q4_K", "Q5_0", "Q5_1", "Q6_K"):
        assert required in ALLOWED_QUANTIZE_TYPES


def test_quantize_merge_safetensors_q4_0_and_manifest_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=1)
    ad2 = _make_adapter(tmp_path, "ad2", base_sha, seed=2)
    qbin = _write_fake_quantizer(tmp_path / "fake-llama-quantize", _FAKE_VALID_QUANTIZER)
    log_path = tmp_path / "quant_log.json"

    # Inject hostile proxy/preload env vars to confirm sanitization before subprocess launch.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("LD_PRELOAD", "/nonexistent/evil.so")
    monkeypatch.setenv("CK_TEST_QUANT_LOG", str(log_path))

    # First run unquantized baseline so we can verify unquantized_gguf_sha256 matches bit-for-bit.
    unq_dir = tmp_path / "out_unquant"
    unq_rec = merge_adapters(
        [ad1, ad2],
        unq_dir,
        weights=[0.5, 0.5],
        method="linear",
        merge_seed_hex=SEED_HEX,
        output_kind="merged-model",
        base_safetensors_path=base_st,
    )
    assert "quantize_type" not in unq_rec
    assert "unquantized_gguf_sha256" not in unq_rec
    assert "gguf_sha256" not in unq_rec
    assert "gguf_blake3" not in unq_rec

    out_dir = tmp_path / "out_q4"
    rec = merge_adapters(
        [ad1, ad2],
        out_dir,
        weights=[0.5, 0.5],
        method="linear",
        merge_seed_hex=SEED_HEX,
        output_kind="merged-model",
        base_safetensors_path=base_st,
        quantize_type="Q4_0",
        llama_quantize_bin=qbin,
    )
    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["pure"] is True
    assert log["qtype"] == "Q4_0"
    assert log["env_http_proxy"] is None
    assert log["env_ld_preload"] is None
    assert log["env_hf_offline"] == "1"
    assert log["env_omp_threads"] == "1"
    assert log["in_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]

    final_raw = (out_dir / "model.gguf").read_bytes()
    val = validate_gguf_bytes(final_raw, require_v3=True)
    assert val["file_type"] == 2
    assert rec["quantize_type"] == "Q4_0"
    assert rec["unquantized_gguf_sha256"] == unq_rec["outputs"]["model.gguf"]["sha256"]
    assert rec["gguf_sha256"] == hashlib.sha256(final_raw).hexdigest()
    assert rec["gguf_blake3"] == blake3.blake3(final_raw).hexdigest()
    assert rec["outputs"]["model.gguf"]["sha256"] == rec["gguf_sha256"]
    assert rec["outputs"]["model.gguf"]["blake3"] == rec["gguf_blake3"]
    assert rec["gguf_sha256"] != rec["unquantized_gguf_sha256"]
    assert json.loads((out_dir / "merge_manifest.json").read_text(encoding="utf-8")) == rec
    # No leftover temporary quantization directory.
    assert not list(out_dir.glob(".ck_quantize_*"))


def test_quantize_merge_cli_q8_0_from_base_gguf_and_mixed_q4_k(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    base_gg, base_sha = _make_base_q4_gguf(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad_gg", base_sha, seed=7, d_out=4, d_in=256)
    qbin = _write_fake_quantizer(tmp_path / "fake-llama-quantize", _FAKE_VALID_QUANTIZER)
    log_path = tmp_path / "quant_log_cli.json"
    monkeypatch.setenv("CK_TEST_QUANT_LOG", str(log_path))

    out_q8 = tmp_path / "out_cli_q8"
    rc = ck_main([
        "merge",
        "--adapters", str(ad1),
        "--out", str(out_q8),
        "--method", "linear",
        "--output-kind", "merged-model",
        "--base-gguf", str(base_gg),
        "--allow-dequant-merge",
        "--quantize-type", "Q8_0",
        "--llama-quantize-bin", str(qbin),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["quantize_type"] == "Q8_0"
    assert validate_gguf_bytes((out_q8 / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 7

    # Mixed-K type should NOT pass --pure.
    out_q4k = tmp_path / "out_cli_q4k"
    rec_k = merge_adapters(
        [ad1],
        out_q4k,
        method="linear",
        output_kind="merged-model",
        base_gguf_path=base_gg,
        allow_dequant_merge=True,
        quantize_type="Q4_K",
        llama_quantize_bin=qbin,
    )
    assert rec_k["quantize_type"] == "Q4_K"
    assert json.loads(log_path.read_text(encoding="utf-8"))["pure"] is False
    assert validate_gguf_bytes((out_q4k / "model.gguf").read_bytes(), require_v3=True)["file_type"] == 15


def test_quantize_merge_nonzero_rc_fails_closed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=3)
    bad_bin = _write_fake_quantizer(tmp_path / "fail-quantize", "import sys\nprint('quantizer exploded', file=sys.stderr)\nsys.exit(17)")
    out_dir = tmp_path / "out_fail_rc"

    with pytest.raises(MergeConfigError, match="exited with code 17"):
        merge_adapters(
            [ad1],
            out_dir,
            method="linear",
            output_kind="merged-model",
            base_safetensors_path=base_st,
            quantize_type="Q4_0",
            llama_quantize_bin=bad_bin,
        )
    assert not (out_dir / "model.gguf").exists()
    assert not (out_dir / "merge_manifest.json").exists()
    assert not list(out_dir.glob(".ck_quantize_*"))

    # CLI returns exit code 2.
    rc = ck_main([
        "merge", "--adapters", str(ad1), "--out", str(tmp_path / "out_cli_fail"),
        "--method", "linear", "--output-kind", "merged-model", "--base-safetensors", str(base_st),
        "--quantize-type", "Q4_0", "--llama-quantize-bin", str(bad_bin),
    ])
    assert rc == 2
    assert "exited with code 17" in capsys.readouterr().err


def test_quantize_merge_corrupt_and_mismatched_output_rejected(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=4)

    # 1. Non-GGUF garbage bytes written to output.
    corrupt_bin = _write_fake_quantizer(
        tmp_path / "corrupt-quantize",
        "from pathlib import Path\nargs = [a for a in sys.argv[1:] if a != '--pure']\nPath(args[1]).write_bytes(b'NOT_A_GGUF_FILE' * 8)",
    )
    out_corrupt = tmp_path / "out_corrupt"
    with pytest.raises(ArtifactValidationError):
        merge_adapters(
            [ad1], out_corrupt, method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=corrupt_bin,
        )
    assert not (out_corrupt / "model.gguf").exists()
    assert not list(out_corrupt.glob(".ck_quantize_*"))

    # 2. Valid GGUF, but wrong general.file_type (copies F32 input verbatim when Q4_0 was requested).
    copy_f32_bin = _write_fake_quantizer(
        tmp_path / "copy-f32-quantize",
        "import shutil\nargs = [a for a in sys.argv[1:] if a != '--pure']\nshutil.copyfile(args[0], args[1])",
    )
    out_wrong_ft = tmp_path / "out_wrong_ft"
    with pytest.raises(ArtifactValidationError, match="general.file_type=0 does not match"):
        merge_adapters(
            [ad1], out_wrong_ft, method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=copy_f32_bin,
        )
    assert not (out_wrong_ft / "model.gguf").exists()

    # 3. Symlink planted at output path by rogue quantizer is rejected.
    target = tmp_path / "external_target.gguf"
    target.write_bytes(b"placeholder")
    symlink_bin = _write_fake_quantizer(
        tmp_path / "symlink-quantize",
        f"import os\nargs = [a for a in sys.argv[1:] if a != '--pure']\nos.symlink({str(target)!r}, args[1])",
    )
    out_symlink = tmp_path / "out_symlink"
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        merge_adapters(
            [ad1], out_symlink, method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=symlink_bin,
        )
    assert not (out_symlink / "model.gguf").exists()


@pytest.mark.parametrize("bad_qtype", ["", "q4_0", "F32", "BF16", "IQ4_XS", "IQ2_XXS", "--pure", "Q4_0;id"])
def test_quantize_merge_disallowed_quantize_type_rejected(tmp_path: Path, bad_qtype: str) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=5)
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _FAKE_VALID_QUANTIZER)

    with pytest.raises(MergeConfigError, match="unsupported --quantize-type"):
        merge_adapters(
            [ad1], tmp_path / "out_bad_q", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type=bad_qtype, llama_quantize_bin=qbin,
        )


def test_quantize_merge_config_guards_symlinks_and_timeout(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=6)
    qbin = _write_fake_quantizer(tmp_path / "fake-q", _FAKE_VALID_QUANTIZER)

    # Disallowed with output_kind='adapter'.
    with pytest.raises(MergeConfigError, match="only supported with --output-kind merged-model"):
        merge_adapters([ad1], tmp_path / "out_ad", method="linear", output_kind="adapter", quantize_type="Q4_0", llama_quantize_bin=qbin)

    # --llama-quantize-bin without --quantize-type rejected.
    with pytest.raises(MergeConfigError, match="requires --quantize-type"):
        merge_adapters([ad1], tmp_path / "out_noqt", method="linear", output_kind="merged-model", base_safetensors_path=base_st, llama_quantize_bin=qbin)

    # Symlinked --llama-quantize-bin rejected.
    qbin_link = tmp_path / "link-quantize"
    qbin_link.symlink_to(qbin)
    with pytest.raises(ArtifactValidationError, match="symlink rejected"):
        merge_adapters(
            [ad1], tmp_path / "out_bin_link", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=qbin_link,
        )

    # Bounded timeout enforced.
    slow_bin = _write_fake_quantizer(tmp_path / "slow-quantize", "import time\ntime.sleep(5)")
    out_to = tmp_path / "out_timeout"
    with pytest.raises(MergeConfigError, match="timed out"):
        merge_adapters(
            [ad1], out_to, method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=slow_bin,
            quantize_timeout_sec=0.2,
        )
    assert not (out_to / "model.gguf").exists()
    assert not list(out_to.glob(".ck_quantize_*"))

    # Schema rejects partial quantization fields via dependentRequired.
    assert "quantize_type" in MERGE_MANIFEST_SCHEMA["dependentRequired"]


def test_safetensors_base_gguf_kv_added_token_types(tmp_path: Path) -> None:
    """Added tokens must emit CONTROL (3) when special=True and USER_DEFINED (4) when special=False."""
    from ck_runtime.merge import _safetensors_base_gguf_kv

    base_st, _ = _make_base_safetensors(tmp_path)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "vocab_size": 6,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "vocab": {"a": 0, "b": 1, "<|im_start|>": 2, "<|im_end|>": 3},
                    "merges": ["a b"],
                },
                "added_tokens": [
                    {"id": 2, "content": "<|im_start|>", "special": True},
                    {"id": 3, "content": "<|im_end|>", "special": True},
                    {"id": 4, "content": "<think>", "special": False},
                    {"id": 5, "content": "</think>", "special": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({
            "eos_token": "<|im_end|>",
            "bos_token": "<|im_start|>",
            "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
        }),
        encoding="utf-8",
    )

    arch, kv = _safetensors_base_gguf_kv(base_st, {"tensors": []})
    assert arch == "qwen3"
    token_types = kv["tokenizer.ggml.token_type"][1][1]
    assert token_types == [1, 1, 3, 3, 4, 4]
    tokens = kv["tokenizer.ggml.tokens"][1][1]
    assert tokens == ["a", "b", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    assert kv["tokenizer.ggml.pre"][1] == "qwen2"
    assert kv["tokenizer.ggml.add_bos_token"][1] is False
    assert "messages" in kv["tokenizer.chat_template"][1]

    # Oversized added_tokens ID must fail closed before allocating huge vocab arrays.
    (tmp_path / "tokenizer.json").write_text(
        json.dumps({
            "model": {"vocab": {"a": 0}, "merges": []},
            "added_tokens": [{"id": 2_000_000, "content": "<boom>", "special": True}],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactValidationError, match="exceeds GGUF array cap"):
        _safetensors_base_gguf_kv(base_st, {"tensors": []})


def test_quantize_merge_rejects_tampered_license_or_type(tmp_path: Path) -> None:
    base_st, base_sha = _make_base_safetensors(tmp_path)
    ad1 = _make_adapter(tmp_path, "ad1", base_sha, seed=9)

    bad_type_bin = _write_fake_quantizer(
        tmp_path / "bad-type-quantize",
        _FAKE_VALID_QUANTIZER.replace('"general.type": (GGUF_TYPE_STRING, "model")', '"general.type": (GGUF_TYPE_STRING, "adapter")'),
    )
    with pytest.raises(ArtifactValidationError, match="general.type must be 'model'"):
        merge_adapters(
            [ad1], tmp_path / "out_bad_type", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=bad_type_bin,
        )
    assert not (tmp_path / "out_bad_type" / "model.gguf").exists()

    bad_lic_bin = _write_fake_quantizer(
        tmp_path / "bad-lic-quantize",
        _FAKE_VALID_QUANTIZER.replace(
            'str(hdr["metadata"].get("general.license", "Apache-2.0"))',
            '"GPL-3.0-only"',
        ),
    )
    with pytest.raises(ArtifactValidationError, match="general.license"):
        merge_adapters(
            [ad1], tmp_path / "out_bad_lic", method="linear", output_kind="merged-model",
            base_safetensors_path=base_st, quantize_type="Q4_0", llama_quantize_bin=bad_lic_bin,
        )
    assert not (tmp_path / "out_bad_lic" / "model.gguf").exists()
