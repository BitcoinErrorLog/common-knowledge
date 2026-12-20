# SPDX-License-Identifier: Apache-2.0
"""Positive and negative unit tests for safetensors, GGUF, .tok16, and unpacked source-tree validators."""

from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path

import pytest

from ck_core.validators import (
    ArtifactValidationError,
    validate_archive_entry_paths,
    validate_gguf_bytes,
    validate_safetensors_bytes,
    validate_tok16_bytes,
    validate_unpacked_source_tree,
)


def _build_safetensors(header_raw: bytes, payload: bytes) -> bytes:
    return struct.pack("<Q", len(header_raw)) + header_raw + payload


def _build_gguf_v3(
    kv_entries: list[tuple[str, int, bytes]],
    tensors: list[tuple[str, list[int], int, int]],
    tensor_payload: bytes,
    version: int = 3,
    alignment: int = 32,
    pad_byte: int = 0,
) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", version, len(tensors), len(kv_entries))
    for k, vtype, raw_val in kv_entries:
        kb = k.encode("utf-8")
        out += struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + raw_val
    for name, dims, ggml_type, offset in tensors:
        nb = name.encode("utf-8")
        out += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", ggml_type, offset)
    pad_len = (alignment - (len(out) % alignment)) % alignment
    out += bytes([pad_byte]) * pad_len
    out += tensor_payload
    return bytes(out)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def test_safetensors_valid_and_negative_cases() -> None:
    hdr = json.dumps(
        {
            "__metadata__": {"format": "pt", "license": "Apache-2.0"},
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "I16", "shape": [2], "data_offsets": [8, 12]},
        }
    ).encode("utf-8")
    payload = struct.pack("<ffhh", 1.0, -2.5, 7, -3)
    res = validate_safetensors_bytes(_build_safetensors(hdr, payload))
    assert res["tensor_count"] == 2

    # Header > 104,857,600 B rejected
    huge = struct.pack("<Q", 104_857_601) + b"{}"
    with pytest.raises(ArtifactValidationError, match="header length"):
        validate_safetensors_bytes(huge)

    # Duplicate key rejected
    dup_hdr = b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    with pytest.raises(ArtifactValidationError, match="duplicate"):
        validate_safetensors_bytes(_build_safetensors(dup_hdr, struct.pack("<f", 1.0)))

    # Non-dense gap rejected
    gap_hdr = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}).encode()
    with pytest.raises(ArtifactValidationError, match="gap"):
        validate_safetensors_bytes(_build_safetensors(gap_hdr, b"\x00" * 8))

    # Overlapping offsets rejected
    ov_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        }
    ).encode()
    with pytest.raises(ArtifactValidationError, match="overlapping"):
        validate_safetensors_bytes(_build_safetensors(ov_hdr, b"\x00" * 8))

    # NaN / Inf float rejected
    nan_hdr = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    with pytest.raises(ArtifactValidationError, match="non-finite"):
        validate_safetensors_bytes(_build_safetensors(nan_hdr, struct.pack("<f", float("nan"))))

    # Banned pickle header & trailing ZIP EOCD polyglot rejected
    with pytest.raises(ArtifactValidationError, match="pickle"):
        validate_safetensors_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00\x00")
    with pytest.raises(ArtifactValidationError, match="ZIP EOCD"):
        validate_safetensors_bytes(_build_safetensors(hdr, payload) + b"PK\x05\x06" + b"\x00" * 18)


def test_gguf_v3_valid_and_negative_cases() -> None:
    kvs = [
        ("general.architecture", 8, _gguf_str("qwen3")),
        ("general.license", 8, _gguf_str("Apache-2.0")),
        ("general.alignment", 4, struct.pack("<I", 32)),
    ]
    # Tensor 0: Q4_0 [32, 1] -> 18 bytes at offset 0; Tensor 1: F32 [2] -> 8 bytes at offset 32.
    tensors = [
        ("blk.0.attn_q.weight", [32, 1], 2, 0),
        ("output_norm.weight", [2], 0, 32),
    ]
    payload = b"\x00" * 18 + b"\x00" * 14 + struct.pack("<ff", 1.0, 2.0)
    good = _build_gguf_v3(kvs, tensors, payload)
    info = validate_gguf_bytes(good, require_v3=True)
    assert info["version"] == 3
    assert info["tensor_count"] == 2
    assert info["alignment"] == 32

    # GGUF v2 rejected under strict v3, accepted when require_v3=False
    v2 = _build_gguf_v3(kvs, tensors, payload, version=2)
    with pytest.raises(ArtifactValidationError, match="version"):
        validate_gguf_bytes(v2, require_v3=True)
    assert validate_gguf_bytes(v2, require_v3=False)["version"] == 2

    # Duplicate metadata key rejected
    dup_kv = _build_gguf_v3(kvs + [("general.architecture", 8, _gguf_str("llama"))], [], b"")
    with pytest.raises(ArtifactValidationError, match="duplicate GGUF metadata key"):
        validate_gguf_bytes(dup_kv)

    # Disallowed SPDX license in GGUF metadata rejected
    bad_lic = _build_gguf_v3(
        [("general.architecture", 8, _gguf_str("qwen3")), ("general.license", 8, _gguf_str("CC-BY-NC-4.0"))],
        [],
        b"",
    )
    with pytest.raises(ArtifactValidationError, match="OL9"):
        validate_gguf_bytes(bad_lic)

    # Non-power-of-two alignment rejected
    bad_align = _build_gguf_v3(
        [("general.architecture", 8, _gguf_str("qwen3")), ("general.alignment", 4, struct.pack("<I", 48))],
        [],
        b"",
    )
    with pytest.raises(ArtifactValidationError, match="alignment"):
        validate_gguf_bytes(bad_align)

    # Q4_0 dim0 not divisible by 32 rejected
    bad_block = _build_gguf_v3(kvs, [("w", [30], 2, 0)], b"\x00" * 18)
    with pytest.raises(ArtifactValidationError, match="divisible"):
        validate_gguf_bytes(bad_block)

    # Non-zero alignment padding rejected
    bad_pad = _build_gguf_v3(kvs, [], b"", pad_byte=0xFF)
    with pytest.raises(ArtifactValidationError, match="non-zero"):
        validate_gguf_bytes(bad_pad)

    # NaN in F32 GGUF tensor rejected
    nan_gguf = _build_gguf_v3(kvs, [("n", [1], 0, 0)], struct.pack("<f", float("inf")))
    with pytest.raises(ArtifactValidationError, match="non-finite"):
        validate_gguf_bytes(nan_gguf)


def test_tok16_valid_and_negative_cases() -> None:
    good = struct.pack("<4H", 0, 42, 1024, 31999)
    res = validate_tok16_bytes(good, vocab_size=32000, expected_token_count=4)
    assert res == {"byte_length": 8, "token_count": 4, "max_token_id": 31999}

    with pytest.raises(ArtifactValidationError, match="empty"):
        validate_tok16_bytes(b"", vocab_size=32000)
    with pytest.raises(ArtifactValidationError, match="even"):
        validate_tok16_bytes(b"\x01\x00\x02", vocab_size=32000)
    with pytest.raises(ArtifactValidationError, match="token_count"):
        validate_tok16_bytes(good, vocab_size=32000, expected_token_count=5)
    with pytest.raises(ArtifactValidationError, match="vocab_size"):
        validate_tok16_bytes(struct.pack("<H", 32000), vocab_size=32000)


def test_unpacked_source_tree_and_archive_entry_safety(tmp_path: Path) -> None:
    tree = tmp_path / "src_tree"
    (tree / "pkg").mkdir(parents=True)
    f = tree / "pkg" / "train.py"
    f.write_text("# SPDX-License-Identifier: Apache-2.0\nprint('ok')\n", encoding="utf-8")
    f.chmod(0o644)
    assert validate_unpacked_source_tree(tree, allow_executables=False) == ["pkg/train.py"]

    # Executable file rejected when allow_executables=False
    f.chmod(0o755)
    with pytest.raises(ArtifactValidationError, match="executable"):
        validate_unpacked_source_tree(tree, allow_executables=False)
    assert validate_unpacked_source_tree(tree, allow_executables=True) == ["pkg/train.py"]
    f.chmod(0o644)

    # Symlink rejected
    link = tree / "pkg" / "evil_link.py"
    link.symlink_to("/etc/passwd")
    with pytest.raises(ArtifactValidationError, match="symlink"):
        validate_unpacked_source_tree(tree)
    link.unlink()

    # FIFO rejected
    fifo = tree / "pkg" / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ArtifactValidationError, match="FIFO"):
        validate_unpacked_source_tree(tree)
    fifo.unlink()

    # Archive extraction preflight checks: .. traversal, symlink mode, FIFO mode, executable, Windows reserved
    assert validate_archive_entry_paths([("a/b.py", stat.S_IFREG | 0o644)]) == ["a/b.py"]
    with pytest.raises(ArtifactValidationError):
        validate_archive_entry_paths([("../escape.py", stat.S_IFREG | 0o644)])
    with pytest.raises(ArtifactValidationError, match="symlink"):
        validate_archive_entry_paths([("a/link", stat.S_IFLNK | 0o777)])
    with pytest.raises(ArtifactValidationError, match="FIFO"):
        validate_archive_entry_paths([("a/fifo", stat.S_IFIFO | 0o644)])
    with pytest.raises(ArtifactValidationError, match="executable"):
        validate_archive_entry_paths([("a/run.sh", stat.S_IFREG | 0o755)], allow_executables=False)
    with pytest.raises(ArtifactValidationError, match="Windows reserved"):
        validate_archive_entry_paths([("a/CON.py", stat.S_IFREG | 0o644)])
    with pytest.raises(ArtifactValidationError, match="case-fold"):
        validate_archive_entry_paths(
            [("a/File.py", stat.S_IFREG | 0o644), ("a/file.py", stat.S_IFREG | 0o644)]
        )
