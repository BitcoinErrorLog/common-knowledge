# SPDX-License-Identifier: Apache-2.0
"""Positive and negative unit tests for safetensors, GGUF, .tok16, and unpacked source-tree validators."""

from __future__ import annotations

import json, os, stat, struct
from pathlib import Path

import pytest

from ck_core.paths import PathContractError, validate_relative_path
from ck_core.validators import (
    ArtifactValidationError, validate_archive_entry_paths, validate_gguf_bytes,
    validate_safetensors_bytes, validate_tok16_bytes, validate_unpacked_source_tree,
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
        *[
            _gguf([("general.architecture", 8, _gguf_str("q")), ("general.file_type", 4, struct.pack("<I", 0)), ("general.license", 8, _gguf_str(bad_lic))], [], b"")
            for bad_lic in (
                "MIT OR GPL-3.0-only",
                "MIT OR MPL-2.0",
                "MIT OR Apache-2.0 WITH LicenseRef-Evil",
                "MIT OR Apache-2.0 WITH GPL-3.0-only",
                "MIT OR DocumentRef-Evil",
                "MIT OR Apache-2.0+",
                "CC0-1.0 OR AGPL-3.0-only",
                "MIT OR ISC",
            )
        ],
        _gguf(kvs[:-1] + [("general.alignment", 4, struct.pack("<I", 48))], [], b""),
        _gguf(kvs, [("w", [30], 2, 0)], b"\x00" * 18),
        _gguf(kvs, [], b"", pad_byte=0xFF),
        _gguf(kvs, [("n", [1], 0, 0)], struct.pack("<f", float("inf"))),
        # P1-8: non-finite F16/F32 scales/mins inside quantized blocks fail closed.
        _gguf(kvs, [("blk.0.attn_q.weight", [32, 1], 2, 0)], struct.pack("<H", 0x7E00) + b"\x00" * 16),  # Q4_0 NaN d
        _gguf(kvs, [("blk.0.attn_q.weight", [32, 1], 2, 0)], struct.pack("<H", 0xFC00) + b"\x00" * 16),  # Q4_0 -Inf d
        _gguf(
            [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 3))],
            [("blk.0.attn_q.weight", [32, 1], 3, 0)],
            struct.pack("<HH", 0x3C00, 0x7E01) + b"\x00" * 16,  # Q4_1 finite d, NaN min
        ),
        _gguf(
            [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 7))],
            [("blk.0.attn_q.weight", [32, 1], 8, 0)],
            struct.pack("<H", 0x7C00) + b"\x00" * 32,  # Q8_0 +Inf d
        ),
        _gguf(
            [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 15))],
            [("blk.0.attn_q.weight", [256, 1], 12, 0)],
            struct.pack("<HH", 0x3C00, 0x7E00) + b"\x00" * 140,  # Q4_K finite d, NaN dmin
        ),
        _gguf(
            [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 18))],
            [("blk.0.attn_q.weight", [256, 1], 14, 0)],
            b"\x00" * 208 + struct.pack("<H", 0x7E00),  # Q6_K NaN trailing d
        ),
        _gguf(
            [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 10))],
            [("blk.0.attn_q.weight", [256, 1], 10, 0)],
            b"\x00" * 80 + struct.pack("<HH", 0x3C00, 0xFC00),  # Q2_K finite d, -Inf dmin
        ),
        # P2-4 parity: BOOL array with byte > 1, empty tensor name, INT32 general.file_type / general.alignment.
        _gguf(kvs + [("flags", 9, struct.pack("<IQ", 7, 3) + b"\x00\x01\x02")], tensors, payload),
        _gguf(kvs, [("", [32, 1], 2, 0)], b"\x00" * 18),
        _gguf([("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 5, struct.pack("<i", 2))], tensors, payload),
        _gguf(kvs[:-1] + [("general.alignment", 5, struct.pack("<i", 32))], tensors, payload),
    ):
        with pytest.raises(ArtifactValidationError):
            validate_gguf_bytes(bad, require_v3=True)
    # Valid BOOL array (only 0/1) passes bytes + FD + parse_gguf_header; byte 0x02 fails all three (incl. skip_large_arrays).
    from ck_core.validators import validate_gguf_fd
    from ck_runtime.tensor_io import parse_gguf_header
    ok_bool_gg = _gguf(kvs + [("flags", 9, struct.pack("<IQ", 7, 300) + b"\x00\x01" * 150)], tensors, payload)
    bad_bool_gg = _gguf(kvs + [("flags", 9, struct.pack("<IQ", 7, 300) + b"\x00" * 299 + b"\x02")], tensors, payload)
    assert validate_gguf_bytes(ok_bool_gg, require_v3=True)["file_type"] == 2
    assert parse_gguf_header(ok_bool_gg, require_v3=True, skip_large_arrays=True)["kv_types"]["flags"] == 9
    for skip in (True, False):
        with pytest.raises(ArtifactValidationError, match="bool"):
            parse_gguf_header(bad_bool_gg, require_v3=True, skip_large_arrays=skip)
    with pytest.raises(ArtifactValidationError, match="empty GGUF tensor name"):
        parse_gguf_header(_gguf(kvs, [("", [32, 1], 2, 0)], b"\x00" * 18), require_v3=True)
    import tempfile
    with tempfile.TemporaryFile() as tf:
        tf.write(bad_bool_gg); tf.flush()
        with pytest.raises(ArtifactValidationError, match="bool"):
            validate_gguf_fd(tf.fileno(), total_size=len(bad_bool_gg), require_v3=True)
    assert validate_gguf_bytes(_gguf(kvs, tensors, payload, version=2), require_v3=False)["version"] == 2

    # C2: Role-aware GGUF validation (all-Q6_K under MOSTLY_Q2_K rejected, Q6_K on attn_q rejected, realistic MOSTLY_Q4_K_M passes).
    kvs_q2k = [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 10))]
    kvs_q4km = [("general.architecture", 8, _gguf_str("qwen3")), ("general.file_type", 4, struct.pack("<I", 15))]
    p224 = b"\x00" * 224  # 210B Q6_K padded to 224 (32B aligned)
    p96 = b"\x00" * 96    # 84B Q2_K padded to 96
    p160 = b"\x00" * 160  # 144B Q4_K padded to 160
    for bad_c2 in (
        _gguf(kvs_q2k, [("output.weight", [256, 1], 14, 0), ("token_embd.weight", [256, 1], 14, 224)], p224 + b"\x00" * 210),
        _gguf(kvs_q2k, [("blk.0.ffn_up.weight", [256, 1], 10, 0), ("blk.0.ffn_gate.weight", [256, 1], 10, 96), ("blk.0.attn_q.weight", [256, 1], 14, 192)], p96 + p96 + b"\x00" * 210),
        _gguf(kvs_q2k, [("blk.0.attn_q.norm.weight", [256, 1], 14, 0), ("completely_unrelated_normalizer.weight", [256, 1], 14, 224), ("core.scale.weight", [256, 1], 14, 448)], p224 + p224 + b"\x00" * 210),
        _gguf(kvs_q2k, [("blk.0.attn_q.weight", [256], 14, 0)], b"\x00" * 210),
        _gguf(kvs, [("output.weight", [2, 2], 0, 0)], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
    ):
        with pytest.raises(ArtifactValidationError):
            validate_gguf_bytes(bad_c2, pure_training_profile=False)
    mixed_ok = _gguf(
        kvs_q4km,
        [("blk.0.attn_q.weight", [256, 1], 12, 0), ("blk.0.attn_k.weight", [256, 1], 12, 160), ("output.weight", [256, 1], 14, 320), ("output_norm.weight", [2], 0, 544)],
        p160 + p160 + p224 + struct.pack("<ff", 1.0, 2.0),
    )
    assert validate_gguf_bytes(mixed_ok)["tensor_count"] == 4


def test_tok16_valid_and_magic_polyglot_rejection() -> None:
    # C3: Valid .tok16 starting with tokens 0x2e62 ('b.'), 0x2e52 ('R.'), 0x2e6f ('o.'), 0x2e93 ('\x93.') MUST PASS!
    good = struct.pack("<4H", 0, 42, 1024, 31999)
    assert validate_tok16_bytes(good, vocab_size=32000, expected_token_count=4)["max_token_id"] == 31999
    for benign_tok in (0x2E62, 0x2E52, 0x2E6F, 0x2E93):
        assert validate_tok16_bytes(struct.pack("<H", benign_tok), vocab_size=32000)["max_token_id"] == benign_tok
    for bad in (
        b"", b"\x01\x00\x02", struct.pack("<H", 32000), b"PK\x03\x04", b"\x80\x04\x95\x00",
        b"cbuiltins\neval\n(S'1+1'\ntR.", b"i__main__\nEvil\n.", b"\x82\x01)R.\x00",
        b"(" * 520 + b"cbuiltins\nlen\n()tR.", b"(" * 65_536 + b"cbuiltins\nlen\n()tR.",
    ):
        with pytest.raises(ArtifactValidationError):
            validate_tok16_bytes(bad, vocab_size=65536 if len(bad) >= 4 else 32000)


def test_unpacked_source_tree_symlinks_hardlinks_dotfiles_and_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = tmp_path / "src_tree"
    (tree / "pkg").mkdir(parents=True)
    f = tree / "pkg" / "train.py"
    f.write_text("# SPDX-License-Identifier: Apache-2.0\nprint('ok')\n", encoding="utf-8")
    f.chmod(0o644)
    assert validate_unpacked_source_tree(tree, allow_executables=False) == ["pkg/train.py"]

    # C4: Simulated TOCTOU parent-directory swap to outside symlink right before os.open MUST raise ArtifactValidationError!
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (ext_dir / "train.py").write_text("SECRET_OUTSIDE\n", encoding="utf-8")
    real_open = os.open
    swapped = {"done": False}

    def _racing_open(path: Any, flags: int, *a: Any, **kw: Any) -> int:
        if path == "pkg" and not swapped["done"]:
            swapped["done"] = True
            os.rename(tree / "pkg", tmp_path / "pkg_bak")
            (tree / "pkg").symlink_to(ext_dir)
        return real_open(path, flags, *a, **kw)

    monkeypatch.setattr(os, "open", _racing_open)
    with pytest.raises(ArtifactValidationError):
        validate_unpacked_source_tree(tree)
    monkeypatch.setattr(os, "open", real_open)
    (tree / "pkg").unlink()
    os.rename(tmp_path / "pkg_bak", tree / "pkg")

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
