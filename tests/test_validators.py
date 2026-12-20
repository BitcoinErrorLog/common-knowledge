# SPDX-License-Identifier: Apache-2.0
"""Positive and negative unit tests for safetensors, GGUF, .tok16, and unpacked source-tree validators."""

from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path

import pytest

from ck_core.paths import PathContractError, validate_relative_path
from ck_core.validators import (
    ArtifactValidationError,
    validate_archive_entry_paths,
    validate_gguf_bytes,
    validate_safetensors_bytes,
    validate_tok16_bytes,
    validate_unpacked_source_tree,
)


def _st(header_raw: bytes, payload: bytes) -> bytes:
    return struct.pack("<Q", len(header_raw)) + header_raw + payload


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf(
    kvs: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, int]],
    payload: bytes,
    version: int = 3,
    alignment: int = 32,
    pad_byte: int = 0,
) -> bytes:
    out = bytearray(b"GGUF") + struct.pack("<IQQ", version, len(tensors), len(kvs))
    for k, vt, rv in kvs:
        out += _gguf_str(k) + struct.pack("<I", vt) + rv
    for name, dims, gt, off in tensors:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", gt, off)
    pad = (alignment - (len(out) % alignment)) % alignment
    return bytes(out) + bytes([pad_byte]) * pad + payload


def test_safetensors_valid_and_hardened_negative_cases() -> None:
    hdr = json.dumps({
        "__metadata__": {"format": "pt", "license": "Apache-2.0"},
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "I16", "shape": [2], "data_offsets": [8, 12]},
    }).encode("utf-8")
    payload = struct.pack("<ffhh", 1.0, -2.5, 7, -3)
    assert validate_safetensors_bytes(_st(hdr, payload))["tensor_count"] == 2

    # Header > 100 MiB, duplicate key, gap, overlap, NaN, pickle, ZIP EOCD
    for raw in (
        struct.pack("<Q", 104_857_601) + b"{}",
        _st(b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', struct.pack("<f", 1.0)),
        _st(json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}).encode(), b"\x00" * 8),
        _st(json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}).encode(), b"\x00" * 8),
        _st(json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode(), struct.pack("<f", float("nan"))),
        b"\x80\x04\x95" + b"\x00" * 16,
        _st(hdr, payload) + b"PK\x05\x06" + b"\x00" * 18,
        # P2 regressions: unhashable dtype:[], deep nesting (no RecursionError), 401-digit int (no OverflowError)
        _st(b'{"w":{"dtype":[],"shape":[1],"data_offsets":[0,4]}}', b"\x00" * 4),
        _st(b'{"a":' + b"[" * 1100 + b"]" * 1100 + b"}", b""),
        _st(b'{"w":{"dtype":"F32","shape":[' + b"9" * 401 + b'],"data_offsets":[0,4]}}', b"\x00" * 4),
    ):
        with pytest.raises(ArtifactValidationError):
            validate_safetensors_bytes(raw)


def test_gguf_v3_file_type_compatibility_and_alignment_cases() -> None:
    kvs = [
        ("general.architecture", 8, _gguf_str("qwen3")),
        ("general.file_type", 4, struct.pack("<I", 2)),  # MOSTLY_Q4_0
        ("general.license", 8, _gguf_str("Apache-2.0")),
        ("general.alignment", 4, struct.pack("<I", 32)),
    ]
    tensors = [("blk.0.attn_q.weight", [32, 1], 2, 0), ("output_norm.weight", [2], 0, 32)]
    payload = b"\x00" * 18 + b"\x00" * 14 + struct.pack("<ff", 1.0, 2.0)
    info = validate_gguf_bytes(_gguf(kvs, tensors, payload), require_v3=True, pure_training_profile=True)
    assert (info["version"], info["file_type"], info["tensor_count"]) == (3, 2, 2)
    # Exact alignment-padded EOF (24 trailing zeros bringing 40 -> 64) passes.
    assert validate_gguf_bytes(_gguf(kvs, tensors, payload + b"\x00" * 24))["tensor_count"] == 2

    # P1 #3: Missing general.file_type, hidden Q6_K (14) inside Q4_0 (2), Q4_0 inside ALL_F32 (0), arbitrary trailing zeros (40 -> 41)
    kvs_no_ft = [kv for kv in kvs if kv[0] != "general.file_type"]
    kvs_f32 = [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 0))]
    for bad in (
        _gguf(kvs_no_ft, tensors, payload),
        _gguf(kvs, [("hidden_q6k", [256], 14, 0)], b"\x00" * 210),
        _gguf(kvs_f32, [("bad_q4", [32], 2, 0)], b"\x00" * 18),
        _gguf(kvs, tensors, payload + b"\x00" * 3),  # non-aligned trailing zeros rejected
        _gguf(kvs, tensors, payload, version=2),     # v2 rejected under strict require_v3=True
        _gguf(kvs + [("general.architecture", 8, _gguf_str("x"))], [], b""),
        _gguf([("general.architecture", 8, _gguf_str("q")), ("general.file_type", 4, struct.pack("<I", 0)), ("general.license", 8, _gguf_str("CC-BY-NC-4.0"))], [], b""),
        _gguf(kvs[:-1] + [("general.alignment", 4, struct.pack("<I", 48))], [], b""),
        _gguf(kvs, [("w", [30], 2, 0)], b"\x00" * 18),
        _gguf(kvs, [], b"", pad_byte=0xFF),
        _gguf(kvs, [("n", [1], 0, 0)], struct.pack("<f", float("inf"))),
    ):
        with pytest.raises(ArtifactValidationError):
            validate_gguf_bytes(bad, require_v3=True)
    assert validate_gguf_bytes(_gguf(kvs, tensors, payload, version=2), require_v3=False)["version"] == 2


def test_tok16_valid_and_magic_polyglot_rejection() -> None:
    good = struct.pack("<4H", 0, 42, 1024, 31999)
    assert validate_tok16_bytes(good, vocab_size=32000, expected_token_count=4)["max_token_id"] == 31999
    # P1 #4: ZIP & pickle magic must fail even when byte length is even and tokens < vocab_size.
    for bad in (b"", b"\x01\x00\x02", struct.pack("<H", 32000), b"PK\x03\x04", b"\x80\x04\x95\x00"):
        with pytest.raises(ArtifactValidationError):
            validate_tok16_bytes(bad, vocab_size=65536 if bad[:2] in (b"PK", b"\x80\x04") else 32000)


def test_unpacked_source_tree_symlinks_hardlinks_dotfiles_and_caps(tmp_path: Path) -> None:
    tree = tmp_path / "src_tree"
    (tree / "pkg").mkdir(parents=True)
    f = tree / "pkg" / "train.py"
    f.write_text("# SPDX-License-Identifier: Apache-2.0\nprint('ok')\n", encoding="utf-8")
    f.chmod(0o644)
    assert validate_unpacked_source_tree(tree, allow_executables=False) == ["pkg/train.py"]

    # P1 #6: Symlinked root_dir rejected before resolve(); hardlinked file (st_nlink > 1) rejected; byte cap enforced.
    sym_root = tmp_path / "sym_root"
    sym_root.symlink_to(tree)
    with pytest.raises(ArtifactValidationError, match="symlinked root"):
        validate_unpacked_source_tree(sym_root)

    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    hlink = tree / "pkg" / "hard.py"
    os.link(outside, hlink)
    with pytest.raises(ArtifactValidationError, match="hardlink"):
        validate_unpacked_source_tree(tree)
    hlink.unlink()

    with pytest.raises(ArtifactValidationError, match="per-file cap"):
        validate_unpacked_source_tree(tree, max_file_bytes=10)

    # Leading-dot banned extensions (.pkl, .bin, .so) rejected in both relative path & archive preflight.
    for dotfile in (".pkl", "pkg/.bin", ".so", ".pt", ".pth"):
        with pytest.raises(PathContractError):
            validate_relative_path(dotfile, safe_only=True)
        with pytest.raises(ArtifactValidationError):
            validate_archive_entry_paths([(dotfile, stat.S_IFREG | 0o644)])

    # Executable, symlink, FIFO, traversal, Windows reserved, case-fold collision
    f.chmod(0o755)
    with pytest.raises(ArtifactValidationError, match="executable"):
        validate_unpacked_source_tree(tree, allow_executables=False)
    f.chmod(0o644)
    link = tree / "pkg" / "evil.py"
    link.symlink_to("/etc/passwd")
    with pytest.raises(ArtifactValidationError, match="symlink"):
        validate_unpacked_source_tree(tree)
    link.unlink()
    fifo = tree / "pkg" / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ArtifactValidationError, match="FIFO"):
        validate_unpacked_source_tree(tree)
    fifo.unlink()

    for bad_entries in (
        [("../escape.py", stat.S_IFREG | 0o644)],
        [("a/link", stat.S_IFLNK | 0o777)],
        [("a/fifo", stat.S_IFIFO | 0o644)],
        [("a/run.sh", stat.S_IFREG | 0o755)],
        [("a/CON.py", stat.S_IFREG | 0o644)],
        [("a/File.py", stat.S_IFREG | 0o644), ("a/file.py", stat.S_IFREG | 0o644)],
    ):
        with pytest.raises(ArtifactValidationError):
            validate_archive_entry_paths(bad_entries, allow_executables=False)
