# SPDX-License-Identifier: Apache-2.0
"""Regression tests covering all Round 2 and Round 3 (A1-A8) OL9 purity, SBOM, and binary gates."""

from __future__ import annotations

import base64, hashlib, importlib.metadata as importlib_metadata, json, os, re, shutil, struct, subprocess, zipfile
from pathlib import Path

import pytest

import ci.check_purity as check_purity_mod
from ci.binary_scan import parse_macho_dependencies, parse_pe_dependencies, scan_binary_artifact
from ci.check_purity import (
    check_banned_artifact_files, check_lockfiles_and_node, check_ring1_headers,
    check_runtime_loaded_modules, check_source_purity, generate_cyclonedx_sbom,
    load_and_validate_spdx_overrides, run_purity_gate, scan_non_python_source,
    scan_python_ast, validate_cyclonedx_sbom, validate_dataset_record_licenses,
)
from ck_core.cli import main as ck_cli_main
from ck_core.constants import DATASET_AND_BASE_WEIGHTS_SPDX, PUBLIC_DOMAIN_PROVENANCE, THIRD_PARTY_CODE_SPDX
from ck_core.spdx import SpdxError, canonicalize_pep503, evaluate_spdx, evaluate_spdx_no_denied_leaves, resolve_python_dist_spdx

REPO_ROOT = Path(__file__).resolve().parent.parent


def _is_ci_strict() -> bool:
    return os.environ.get("CK_CI_STRICT", "").strip().lower() in {"1", "true", "yes"}


def _require_node_or_skip() -> str:
    if (node_bin := shutil.which("node")) is not None:
        return node_bin
    msg = "'node' binary not found on PATH; install Node 22+ to run Node check-spdx.mjs parity (set CK_CI_STRICT=1 to fail closed)"
    if _is_ci_strict():
        pytest.fail(msg)
    pytest.skip(msg)


def _make_simulated_pep639_dist(root: Path, name: str, version: str, license_expr: str) -> importlib_metadata.PathDistribution:
    pkg_dir = root / name.replace("-", "_")
    pkg_dir.mkdir(parents=True, exist_ok=True)
    init_file = pkg_dir / "__init__.py"
    init_file.write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    dist_info = root / f"{name.replace('-', '_')}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\nLicense-Expression: {license_expr}\n",
        encoding="utf-8",
    )
    (dist_info / "RECORD").write_text(
        f"{name.replace('-', '_')}/__init__.py,,\n{dist_info.name}/METADATA,,\n{dist_info.name}/RECORD,,\n",
        encoding="utf-8",
    )
    return importlib_metadata.PathDistribution(dist_info)


def _synth_macho64(dylib_path: bytes, fat: bool = False) -> bytes:
    pad = dylib_path + b"\x00"
    while (24 + len(pad)) % 8 != 0:
        pad += b"\x00"
    lc = struct.pack("<IIIIII", 0x0000000C, 24 + len(pad), 24, 0, 0, 0) + pad
    thin = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x01000007, 3, 2, 1, len(lc), 0, 0) + lc
    return (struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(">IIIII", 0x01000007, 3, 28, len(thin), 12) + thin) if fat else thin


def _synth_pe64(dll_name: bytes, extra_utf16: bytes = b"") -> bytes:
    buf = bytearray(0x500)
    buf[0:2], buf[0x80:0x84] = b"MZ", b"PE\x00\x00"
    for fmt, off, vals in (("<I", 0x3C, (0x80,)), ("<H", 0x86, (1,)), ("<H", 0x94, (240,)), ("<H", 0x98, (0x20B,)), ("<II", 0x98 + 120, (0x1000, 40)), ("<IIII", 0x98 + 240 + 8, (0x300, 0x1000, 0x300, 0x200)), ("<IIIII", 0x200, (1, 0, 0, 0x1040, 1))):
        struct.pack_into(fmt, buf, off, *vals)
    buf[0x240 : 0x240 + len(dll_name) + 1] = dll_name + b"\x00"
    if extra_utf16:
        buf[0x300 : 0x300 + len(extra_utf16)] = extra_utf16
    return bytes(buf)


def test_a8_selected_branch_spdx_provenance_and_cli_parity() -> None:
    ds, tp, fp = "dataset_and_base_weights", "third_party_code", "first_party"
    assert (len(THIRD_PARTY_CODE_SPDX), len(DATASET_AND_BASE_WEIGHTS_SPDX), len(PUBLIC_DOMAIN_PROVENANCE)) == (16, 12, 4)
    assert {"CC0-1.0", "Unlicense", "MIT-0", "BSD-1-Clause"}.issubset(set(THIRD_PARTY_CODE_SPDX))
    for expr, cat, prov, exp in (
        ("MIT OR CC0-1.0", ds, None, "MIT"), ("CC0-1.0 OR MIT", ds, None, "MIT"),
        ("(CC0-1.0 OR Apache-2.0) AND MIT", ds, None, "(Apache-2.0 AND MIT)"),
        ("GPL-3.0-only OR CC0-1.0", ds, "cc0_dedication", "CC0-1.0"),
        ("Apache-2.0 WITH LLVM-exception", tp, None, "Apache-2.0 WITH LLVM-exception"), ("BSL-1.0", tp, None, "BSL-1.0"),
        ("CC0-1.0", tp, None, "CC0-1.0"), ("Unlicense", tp, None, "Unlicense"),
        ("MIT-0", tp, None, "MIT-0"), ("BSD-1-Clause", tp, None, "BSD-1-Clause"),
        ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", tp, None, "((((BSD-3-Clause AND 0BSD) AND MIT) AND Zlib) AND CC0-1.0)"),
    ):
        assert evaluate_spdx(expr, cat, prov) == exp
    assert evaluate_spdx_no_denied_leaves("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", tp)[1] == frozenset({"BSD-3-Clause", "0BSD", "MIT", "Zlib", "CC0-1.0"})
    assert evaluate_spdx_no_denied_leaves("CC0-1.0 OR MIT-0 OR Apache-2.0", tp)[1] == frozenset({"CC0-1.0", "MIT-0", "Apache-2.0"})
    assert evaluate_spdx_no_denied_leaves("MIT OR Apache-2.0 OR BSD-1-Clause", tp)[1] == frozenset({"MIT", "Apache-2.0", "BSD-1-Clause"})
    assert evaluate_spdx_no_denied_leaves("CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception", tp)[1] == frozenset({"CC0-1.0", "Apache-2.0"})
    for bad_nd, bad_cat in (
        ("MPL-2.0", tp), ("BSD-3-Clause OR MPL-2.0", tp), ("BSD-3-Clause AND MPL-2.0", tp),
        ("MIT OR GPL-3.0-only", tp), ("MIT OR MPL-2.0", tp), ("MIT OR CC-BY-4.0", tp),
        ("MIT OR DocumentRef-Evil", tp), ("MIT OR Apache-2.0+", tp),
        ("MIT OR Apache-2.0 WITH LicenseRef-Evil", tp), ("MIT OR Apache-2.0 WITH GPL-3.0-only", tp),
        ("MIT OR CC0-1.0 WITH LLVM-exception", tp), ("CC0-1.0 OR AGPL-3.0-only", tp),
        ("CC0-1.0 OR Apache-2.0", fp), ("Unlicense OR Apache-2.0", fp),
        ("Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil", fp), ("Apache-2.0 WITH LLVM-exception", fp),
        ("MIT OR GPL-3.0-only", ds), ("MIT OR MPL-2.0", ds),
        ("MIT OR Apache-2.0 WITH LicenseRef-Evil", ds), ("CC0-1.0 OR AGPL-3.0-only", ds),
    ):
        with pytest.raises(SpdxError):
            evaluate_spdx_no_denied_leaves(bad_nd, bad_cat)
    # SBOM validator rejects disallowed OR leaves in both metadata.component (Ring 1) and components[] (Ring 2A).
    for meta_lic, comp_lic in (
        ("CC0-1.0 OR Apache-2.0", "MIT"),
        ("Unlicense OR Apache-2.0", "MIT"),
        ("Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil", "MIT"),
        ("Apache-2.0 WITH LLVM-exception", "MIT"),
        ("Apache-2.0", "MIT OR GPL-3.0-only"),
        ("Apache-2.0", "MIT OR MPL-2.0"),
        ("Apache-2.0", "MIT OR CC-BY-4.0"),
        ("Apache-2.0", "MIT OR DocumentRef-Evil"),
        ("Apache-2.0", "MIT OR Apache-2.0+"),
        ("Apache-2.0", "MIT OR Apache-2.0 WITH LicenseRef-Evil"),
        ("Apache-2.0", "CC0-1.0 OR AGPL-3.0-only"),
    ):
        bad_sbom = {
            "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
            "serialNumber": "urn:uuid:11111111-2222-4333-8444-555555555555",
            "metadata": {"component": {"type": "application", "name": "ck", "version": "0.1.0", "licenses": [{"expression": meta_lic}]}},
            "components": [{"type": "library", "name": "dep", "version": "1.0.0", "purl": "pkg:cargo/dep@1.0.0", "licenses": [{"expression": comp_lic}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}],
        }
        assert validate_cyclonedx_sbom(bad_sbom), f"SBOM must reject meta={meta_lic!r} comp={comp_lic!r}"
    for bad in (
        ("GPL-3.0-only OR CC0-1.0", ds, None), ("CC0-1.0 AND MIT", ds, None), ("CC0-1.0", ds, "pdm_1_0"),
        ("PDM-1.0", ds, "cc0_dedication"), ("Apache-2.0", ds, "cc0_dedication"), ("CC0-1.0", tp, "cc0_dedication"),
        ("CC0-1.0 WITH LLVM-exception", ds, "cc0_dedication"), ("MIT\u00a0OR\u00a0GPL-3.0-only", tp, None),
        ("(" * 33 + "MIT" + ")" * 33, tp, None), ("BUSL-1.1", tp, None), ("MPL-2.0", tp, None),
        ("BSD-3-Clause AND MPL-2.0", tp, None),
    ):
        with pytest.raises(SpdxError):
            evaluate_spdx(*bad)
    assert validate_dataset_record_licenses(["CC0-1.0", "Apache-2.0"], "cc0_dedication") == []
    assert validate_dataset_record_licenses(["Apache-2.0"], "cc0_dedication")
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", tp]) == 0
    assert ck_cli_main(["spdx-check", "Unlicense", "--category", tp]) == 0
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", ds]) == 2
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", ds, "--provenance", "cc0_dedication"]) == 0


def test_a8_rust_ck_core_spdx_cli_parity() -> None:
    ds, tp = "dataset_and_base_weights", "third_party_code"
    tdir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    ck_core_bin = next((c for sub in ("debug", "release") if (c := tdir / sub / "ck-core").is_file()), None)
    if ck_core_bin is not None:
        base_cmd = [str(ck_core_bin)]
    elif _is_ci_strict():
        if shutil.which("cargo") is None:
            pytest.fail("CK_CI_STRICT=1 set but neither built ck-core binary nor 'cargo' is available")
        base_cmd = ["cargo", "run", "-q", "--locked", "--"]
    else:
        pytest.skip(f"Rust binary 'ck-core' not built under {tdir}; run 'cargo build --workspace --locked' (set CK_CI_STRICT=1 to fail closed)")
    assert subprocess.run([*base_cmd, "spdx-check", "CC0-1.0", "--category", tp], cwd=REPO_ROOT, capture_output=True).returncode == 0
    assert subprocess.run([*base_cmd, "spdx-check", "Unlicense", "--category", tp], cwd=REPO_ROOT, capture_output=True).returncode == 0
    assert subprocess.run([*base_cmd, "spdx-check", "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "--category", tp], cwd=REPO_ROOT, capture_output=True).returncode == 0
    assert subprocess.run([*base_cmd, "spdx-check", "MPL-2.0", "--category", tp], cwd=REPO_ROOT, capture_output=True).returncode != 0
    assert subprocess.run([*base_cmd, "spdx-check", "CC0-1.0", "--category", ds], cwd=REPO_ROOT, capture_output=True).returncode != 0
    assert subprocess.run([*base_cmd, "spdx-check", "CC0-1.0", "--category", ds, "--provenance", "cc0_dedication"], cwd=REPO_ROOT, capture_output=True).returncode == 0


def test_numpy_2_6_pep639_cc0_passes_purity_and_checkpoint_sbom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated numpy 2.6 PEP 639 Metadata-Version 2.4 with CC0-1.0 passes purity and checkpoint SBOM; MPL-2.0 fails closed."""
    from ck_diloco import checkpoint as ckpt_mod

    np_expr = "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0"
    sim_numpy = _make_simulated_pep639_dist(tmp_path / "site_ok", "numpy", "2.6.0", np_expr)
    assert resolve_python_dist_spdx(sim_numpy, "numpy") == np_expr

    mini_repo = tmp_path / "mini_repo"
    mini_repo.mkdir()
    (mini_repo / "pyproject.toml").write_text('[project]\nname = "ck-demo"\nversion = "0.1.0"\nlicense = "Apache-2.0"\ndependencies = ["numpy>=2.6.0"]\n', encoding="utf-8")
    real_dist_fn = importlib_metadata.distribution
    monkeypatch.setattr(
        check_purity_mod.importlib_metadata,
        "distribution",
        lambda name: sim_numpy if canonicalize_pep503(name) == "numpy" else real_dist_fn(name),
    )
    comps, errs, _ = check_purity_mod._collect_python_components(mini_repo, {}, static_only=False)
    assert errs == [] and len(comps) == 1
    assert comps[0]["name"] == "numpy" and comps[0]["version"] == "2.6.0"
    assert comps[0]["licenses"] == [{"expression": np_expr}]
    assert validate_cyclonedx_sbom(generate_cyclonedx_sbom(comps)) == []

    monkeypatch.setattr(
        ckpt_mod.importlib_metadata,
        "distribution",
        lambda name: sim_numpy if canonicalize_pep503(name) == "numpy" else real_dist_fn(name),
    )
    sbom_bytes = ckpt_mod._default_cyclonedx_sbom()
    fp_spdx, tp_leaves = ckpt_mod.validate_cyclonedx_sbom_bytes(sbom_bytes)
    assert fp_spdx == "Apache-2.0"
    assert {"BSD-3-Clause", "0BSD", "MIT", "Zlib", "CC0-1.0"}.issubset(set(tp_leaves))

    for bad_idx, bad_expr in enumerate(("MPL-2.0", "BSD-3-Clause OR MPL-2.0")):
        bad_numpy = _make_simulated_pep639_dist(tmp_path / f"site_bad_{bad_idx}", "numpy", "2.6.0", bad_expr)
        with pytest.raises(SpdxError):
            resolve_python_dist_spdx(bad_numpy, "numpy")
        monkeypatch.setattr(
            check_purity_mod.importlib_metadata,
            "distribution",
            lambda name, _d=bad_numpy: _d if canonicalize_pep503(name) == "numpy" else real_dist_fn(name),
        )
        _, bad_errs, _ = check_purity_mod._collect_python_components(mini_repo, {}, static_only=False)
        assert bad_errs, f"purity must reject {bad_expr}"
        monkeypatch.setattr(
            ckpt_mod.importlib_metadata,
            "distribution",
            lambda name, _d=bad_numpy: _d if canonicalize_pep503(name) == "numpy" else real_dist_fn(name),
        )
        with pytest.raises(ckpt_mod.CheckpointError):
            ckpt_mod._default_cyclonedx_sbom()


def test_a1_a2_python_ast_bypasses_blocked() -> None:
    for bad_code in (
        "import torch as t\nt.load('m.pt')\ndef helper():\n    import numpy as t\n",
        "import torch\na, b = torch.load, 1\na('m.pt')\n",
        "import torch\ntorch.__dict__['load']('m.pt')\n",
        "import torch\nvars(torch)['load']('m.pt')\n",
        "import ctypes\nctypes.__dict__['CDLL']('libcuda.so.1')\n",
        "import cffi\ncffi.FFI().dlopen('libmkl_rt.so')\n",
        "__import__('pickle')\n", "import importlib\nimportlib.import_module(mod_name)\n",
        "getattr(mod, 'loads')(b'')\n", "import operator\noperator.attrgetter('read_pickle')(pd)\n",
        "eval('1 + 1')\n", "import marshal\nmarshal.loads(b'')\n", "import yaml\nyaml.load('a: 1')\n",
        "import numpy as np\nnp.load('a.npy', None, True)\n",
        "import ctypes\nctypes.CDLL(name='libnvidia-ml.so.1')\n",
        "import ctypes\nctypes.CDLL('lib' + 'cuda.so.1')\n",
        "import ctypes.util\nctypes.util.find_library('cuda')\n",
        "import torch\ntorch.__dict__.get('load')('m.pt')\n",
        "import torch\nvars(torch).get('load')('m.pt')\n",
        "import ctypes\nctypes.__dict__.get('CDLL')('libcuda.so.1')\n",
        "import torch\ntorch.__dict__.pop('load')('m.pt')\n",
        "import torch\ntorch.__dict__.setdefault('load', None)\n",
    ):
        assert scan_python_ast(bad_code, filename="python/ck_core/bad.py", ban_eval_exec=True), bad_code


def test_a1_lexical_scope_safe_json_pep263_and_polyglots(tmp_path: Path) -> None:
    # Lexical scope: torch as t in f1 does NOT false-positive on safe numpy as t in f2; getattr(json, "load") allowed.
    safe_scoped = (
        "import json\n"
        "f = getattr(json, 'load')\n"
        "def f1():\n    import torch as t\n    return t\n"
        "def f2():\n    import numpy as t\n    return t.load('a.npy', allow_pickle=False)\n"
    )
    assert scan_python_ast(safe_scoped, filename="safe.py") == []

    # PEP 263 Latin-1 .pyw with torch.load is decoded & caught; invalid UTF-8 fails closed.
    latin1_pyw = tmp_path / "evil.pyw"
    latin1_pyw.write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\nimport torch\ntorch.load('x')\n")
    assert any("torch.load" in e for e in check_source_purity(tmp_path, [latin1_pyw]))
    bad_utf8 = tmp_path / "broken.rs"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    assert any("[source-decode]" in e for e in check_source_purity(tmp_path, [bad_utf8]))

    # JSON + appended ZIP polyglot, protocol-0 ASCII pickle, and disguised ELF in .safetensors all caught!
    zbuf = tmp_path / "manifest.json"
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x04")
    zbuf.write_bytes(b'{"ok":1}\n' + zbuf.read_bytes())
    (tmp_path / "proto0.dat").write_bytes(b"cbuiltins\neval\n(S'1+1'\ntR.")
    (tmp_path / "inst0.dat").write_bytes(b"i__main__\nEvil\n.")
    (tmp_path / "benign0.dat").write_bytes(b"S'hello'\np0\n.")
    (tmp_path / "fake.safetensors").write_bytes(b"\x7fELF" + b"\x00" * 64)
    joined = "\n".join(check_banned_artifact_files(tmp_path))
    assert all(k in joined for k in ("archive/data.pkl", "proto0.dat", "inst0.dat", "benign0.dat", "disguised native"))


def test_a2_utf16le_pe_substring_truncated_and_multiline_sources(tmp_path: Path) -> None:
    for src, fn in (
        ('dlopen("lib" "cuda.so.1", 1);', "a.c"), ('LoadLibraryW(L"nvml" L".dll");', "w.c"),
        ('libloading::Library::new(concat!("lib", "nvidia-ml.so.1"));', "a.rs"),
        ('import "@qvac/sdk";', "s.ts"), ('export { x } from "hyperswarm";', "r.ts"),
        ('import{x}from"@qvac/sdk";', "m1.ts"), ('export{x}from"hyperswarm";', "m2.ts"),
        ('import/*c*/"@qvac/sdk";', "m3.ts"),
    ):
        assert scan_non_python_source(src, fn), f"missed {src}"

    # PE UTF-16LE LoadLibraryW string + embedded substring + truncated ELF/PE/Mach-O fail closed
    pe_u16 = tmp_path / "u16.exe"
    pe_u16.write_bytes(_synth_pe64(b"kernel32.dll", extra_utf16="C:\\Windows\\nvml.dll\x00".encode("utf-16-le")))
    assert parse_pe_dependencies(pe_u16.read_bytes()) == ["kernel32.dll"]
    assert any("nvml.dll" in e for e in scan_binary_artifact(pe_u16))

    macho_fat = tmp_path / "fat"
    macho_fat.write_bytes(_synth_macho64(b"@rpath/libmkl_rt.dylib", fat=True))
    assert parse_macho_dependencies(macho_fat.read_bytes()) == ["@rpath/libmkl_rt.dylib"]
    assert scan_binary_artifact(macho_fat)

    for name, raw in (("trunc_elf", b"\x7fELF\x02\x01"), ("trunc_pe", b"MZ\x00\x00"), ("trunc_macho", b"\xcf\xfa\xed\xfe\x00\x00")):
        p = tmp_path / name
        p.write_bytes(raw)
        assert any("[binary-corrupt]" in e for e in scan_binary_artifact(p))


def test_a3_a4_a5_a6_headers_lockfiles_overrides_and_strict_sbom(tmp_path: Path) -> None:
    assert canonicalize_pep503("nvidia.cublas_cu12") == "nvidia-cublas-cu12"
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "nohdr.md").write_text("# Missing SPDX\n")
    (tmp_path / "ext.pyx").write_text("x = 1\n")
    hdr_errs = "\n".join(check_ring1_headers(tmp_path))
    assert "docs/nohdr.md" in hdr_errs and "ext.pyx" in hdr_errs

    # Closed override schema + archive byte verification + strict CycloneDX 1.6 checks
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    archive_bytes = b"verified-tarball-bytes"
    (art_dir / "needs-ov-2.0.0.tgz").write_bytes(archive_bytes)
    sha = hashlib.sha256(archive_bytes).hexdigest()
    sri = "sha256-" + base64.b64encode(bytes.fromhex(sha)).decode("ascii")
    (tmp_path / "package.json").write_text(json.dumps({"name": "demo", "license": "Apache-2.0"}))
    (tmp_path / "package-lock.json").write_text(json.dumps({
        "lockfileVersion": 3,
        "packages": {"": {"name": "demo", "version": "0.1.0"}, "node_modules/needs-ov": {"version": "2.0.0", "license": "BSD", "integrity": sri}},
    }))
    (tmp_path / "ci").mkdir()
    ov_entry = {
        "ecosystem": "npm", "name": "needs-ov", "version": "2.0.0", "spdx": "BSD-3-Clause",
        "sha256": sha, "artifact_filename": "needs-ov-2.0.0.tgz", "copying_commit": "a" * 40, "reason": "verified COPYING",
    }
    (tmp_path / "ci" / "spdx_overrides.json").write_text(json.dumps({"overrides": [ov_entry]}))
    ovs, ov_errs = load_and_validate_spdx_overrides(tmp_path)
    assert ov_errs == []
    # Without artifact_dir override fails closed; with matching archive it passes and emits valid strict SBOM!
    _, fail_no_art = check_lockfiles_and_node(tmp_path, ovs, artifact_dir=None)
    assert fail_no_art
    comps, ok_errs = check_lockfiles_and_node(tmp_path, ovs, artifact_dir=art_dir)
    assert ok_errs == [] and len(comps) == 1

    sbom = generate_cyclonedx_sbom(comps)
    assert validate_cyclonedx_sbom(sbom) == []
    assert validate_cyclonedx_sbom(dict(sbom, serialNumber="not-a-uuid"))
    assert validate_cyclonedx_sbom(dict(sbom, metadata={**sbom["metadata"], "timestamp": "2026-99-99T99:99:99Z"}))
    assert validate_cyclonedx_sbom(dict(sbom, components=[{**comps[0], "purl": "pkg:"}]))
    assert validate_cyclonedx_sbom(dict(sbom, components=[{k: v for k, v in comps[0].items() if k != "hashes"}]))

    # pnpm-lock.yaml: v6 leading-/ banned key + installed-vs-locked version mismatch fails closed; uv.lock version mismatch fails closed
    (tmp_path / "node_modules" / "foo").mkdir(parents=True)
    (tmp_path / "node_modules" / "foo" / "package.json").write_text(json.dumps({"name": "foo", "version": "9.9.9", "license": "MIT"}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        f"lockfileVersion: '6.0'\npackages:\n  /nvidia-cublas-cu12@12.0.0:\n    resolution: {{integrity: {sri}}}\n"
        f"  foo@1.0.0:\n    resolution: {{integrity: {sri}}}\n"
    )
    (tmp_path / "uv.lock").write_text('version = 1\n[[package]]\nname = "blake3"\nversion = "0.0.1"\n')
    _, lk_errs = check_lockfiles_and_node(tmp_path, ovs, artifact_dir=art_dir, static_only=False)
    lk_txt = "\n".join(lk_errs)
    assert "nvidia-cublas-cu12" in lk_txt and "foo==1.0.0" in lk_txt and "blake3==0.0.1" in lk_txt

    # Item 7: PyPI override compares wheel archive bytes against ov["sha256"], not unpacked installed-payload hash; Item 4: optional group extra propagation
    from ci.check_purity import _build_verified_component, _collect_python_components
    whl = art_dir / "blake3-1.0.12.whl"
    whl.write_bytes(b"fake-wheel-bytes")
    wsha = hashlib.sha256(b"fake-wheel-bytes").hexdigest()
    py_ov = {("pypi", "blake3", "1.0.12"): {"ecosystem": "pypi", "name": "blake3", "version": "1.0.12", "spdx": "Apache-2.0", "sha256": wsha, "artifact_filename": whl.name, "copying_commit": "b" * 40, "reason": "ok"}}
    c_py, e_py = _build_verified_component("pypi", "blake3", "1.0.12", "pkg:pypi/blake3@1.0.12", None, {"alg": "SHA-256", "content": "0" * 64}, py_ov, art_dir, lock_hash_is_archive=False)
    assert e_py is None and c_py is not None and c_py["hashes"][0]["content"] == wsha
    # Explicit local-artifact override containing a hard-denied OR leaf (MIT OR GPL-3.0-only) MUST fail closed!
    bad_ov = {("pypi", "blake3", "1.0.12"): {**py_ov[("pypi", "blake3", "1.0.12")], "spdx": "MIT OR GPL-3.0-only"}}
    c_bad, e_bad = _build_verified_component("pypi", "blake3", "1.0.12", "pkg:pypi/blake3@1.0.12", None, {"alg": "SHA-256", "content": "0" * 64}, bad_ov, art_dir, lock_hash_is_archive=False)
    assert c_bad is None and e_bad is not None and "hard-denied" in e_bad
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nlicense = {text = "Apache-2.0"}\n[project.optional-dependencies]\ngpu = ["tqdm; extra == \'gpu\'"]\n')
    _, opt_errs, _ = _collect_python_components(tmp_path, {}, static_only=True)
    assert any("tqdm" in e for e in opt_errs)

    # Dual-license classifiers (MIT OR Apache-2.0) + 130+ case packaging-differential PEP 508/440 parity + reversed malformed SBOM rejection!
    import importlib.metadata as _im_rev, sys, unittest.mock as _um
    from ck_core.spdx import eval_pep508_requirement, resolve_python_dist_spdx
    from ck_diloco.checkpoint import CheckpointError, _default_cyclonedx_sbom
    class _Meta(dict):
        def get_all(self, k): return self.get(k)
    class _D:
        def __init__(self, m): self.metadata = _Meta(m)
    assert resolve_python_dist_spdx(_D({"Name": "dual", "License-Expression": "MIT OR Apache-2.0", "Classifier": ["License :: OSI Approved :: MIT License", "License :: OSI Approved :: Apache Software License"]}), "dual") == "MIT OR Apache-2.0"
    with pytest.raises(SpdxError): resolve_python_dist_spdx(_D({"Name": "dual", "License-Expression": "MIT OR Apache-2.0", "Classifier": ["License :: OSI Approved :: BSD License"]}), "dual")
    with pytest.raises(SpdxError): resolve_python_dist_spdx(_D({"Name": "bad", "License-Expression": "MIT OR GPL-3.0-only"}), "bad")
    no_pkg = {"packaging": None, "packaging.requirements": None, "packaging.markers": None, "packaging.specifiers": None, "packaging.version": None}
    diff_cases = [
        ("demo", set()), ("demo>=1.0,<2.0", set()), ("demo (>=1.0, <2.0)", set()), ("demo==1.2.*", set()), ("demo~=1.2.0", set()), ("demo[]", set()),
        ("demo[Foo_Bar.Baz]>=1.0,<3.0a1", set()), ("demo @ https://example.com/demo-1.0.whl ; python_version >= '3.10'", set()),
        ("demo garbage", set()), ("demo [a] bogus", set()), ("demo >= not_a_version", set()), ("demo ;", set()), ("demo @ not a url", set()),
        ("demo >= 1.2.*", set()), ("demo ~= 3", set()), ("demo ~= 3.12.*", set()), ("demo ; unknown_var == '1'", set()),
        ("demo ; " + "(" * 64 + "python_version >= '3.10'" + ")" * 64, set()), ("demo ; python_version >= '" + "3" * 5000 + "'", set()),
        *((f'demo ; python_version {op} "{v}"', set()) for op in ("==", "!=", "<", "<=", ">", ">=") for v in ("3.12", "3.12.0", "0!3.12.0", "1!3.12", "3.11", "3.13", "3.12a1", "3.12.dev0", "3.12.post1")),
        *((f'demo ; python_full_version {op} "{v}"', set()) for op in ("==", "!=", "<", "<=", ">", ">=") for v in ("3.12.*", "3.13.*", "3.12.0", "3.12.16", "3.12.16.0", "3.12.16rc1", "3.12.16.dev0", "3.12.16.post1")),
        *((f'demo ; python_full_version ~= "{v}"', set()) for v in ("3.12.0", "3.12", "3.13.0", "3", "3.12.*")),
        ('demo ; python_full_version === "3.12.16"', set()), ('demo ; python_full_version === "3.12.16.0"', set()),
        ('demo ; "3.12.0" == python_version', set()), ('demo ; "3.12.0" <= python_version', set()),
        ('certifi ; "not_a_version" == python_version', set()), ('certifi ; python_version == "not_a_version"', set()),
        ('demo ; "3.12.*" == python_full_version', set()), ('demo ; "3.12" in python_full_version', set()),
        ('demo ; python_version < "3.12+local"', set()), ('demo ; python_full_version < "3.12.*"', set()),
        ('demo ; sys_platform == "darwin"', set()), ('demo ; sys_platform ~= "darwin"', set()), ('demo ; "dar" in sys_platform', set()),
        ('demo ; extra == "Foo_Bar.Baz"', {"foo-bar-baz"}), ('demo ; extra == "x" or python_version >= "3.11"', set()),
        ('demo ; os_name == "nt" or (python_version >= "3.12.0" and python_full_version == "3.12.*")', set()),
    ]
    assert len(diff_cases) >= 120
    for dep, ex in diff_cases:
        try: r_p = ("OK", eval_pep508_requirement(dep, ex))
        except ValueError: r_p = ("ERR",)
        with _um.patch.dict(sys.modules, no_pkg):
            try: r_s = ("OK", eval_pep508_requirement(dep, ex))
            except ValueError: r_s = ("ERR",)
        assert r_p == r_s, f"PEP 508 differential mismatch on {dep!r}: packaging={r_p} stdlib={r_s}"
    st_f = tmp_path / "b3_rev.py"; st_f.write_text("# s\n")
    class _BadRevD:
        version = "1.0.0"; files = [Path("b3_rev.py")]; requires = ['certifi; "not_a_version" == python_version']
        metadata = _Meta({"Name": "blake3", "License-Expression": "Apache-2.0"})
        def locate_file(self, _): return st_f
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nlicense = {text = "Apache-2.0"}\ndependencies = [\'certifi; "not_a_version" == python_version\']\n')
    with _um.patch.dict(sys.modules, no_pkg), _um.patch.object(_im_rev, "distribution", side_effect=lambda n: _BadRevD() if n.lower() == "blake3" else _im_rev.Distribution.from_name(n)):
        with pytest.raises(CheckpointError, match="PEP 508"): _default_cyclonedx_sbom()
        with pytest.raises(ValueError): _collect_python_components(tmp_path, {}, static_only=True)


_TEST_SRI = "sha512-" + base64.b64encode(bytes.fromhex("11" * 64)).decode("ascii")
_ADVERSARIAL_PNPM_PROBES = [
    ("quoted-top-level", f"'packages':\n  'nvidia-cublas-cu12@12.0.0':\n    resolution: {{integrity: {_TEST_SRI}}}\n"),
    ("inline-comment", f"packages:\n  'nvidia-cublas-cu12@12.0.0': # note\n    resolution: {{integrity: {_TEST_SRI}}}\n"),
    ("flow-map-entry", f"packages:\n  'evil-gpl@1.0.0': {{resolution: {{integrity: {_TEST_SRI}}}}}\n"),
    ("four-space-pkg", f"packages:\n    'nvidia-cublas-cu12@12.0.0':\n      resolution: {{integrity: {_TEST_SRI}}}\n"),
    ("unmonitored-section", "overrides:\n  evil: file:../evil\n"),
    ("yaml-escape", "importers:\n  apps/site:\n    dependencies:\n      x:\n        version: \"\\x66ile:../evil\"\n"),
    ("ssh-and-github-shorthand", f"packages:\n  '@scope/demo@1.2.3':\n    resolution: {{integrity: {_TEST_SRI}}}\nsnapshots:\n  '@scope/demo@1.2.3':\n    dependencies:\n      a: evilorg/evilrepo#main\n      b: npm:gpl@1.0.0\n"),
    ("snapshot-peer-ssh", f"packages:\n  '@scope/demo@1.2.3':\n    resolution: {{integrity: {_TEST_SRI}}}\nsnapshots:\n  '@scope/demo@1.2.3(evil@ssh://git@evil.example/repo)': {{}}\n"),
    ("snapshot-opt-file", f"packages:\n  '@scope/demo@1.2.3':\n    resolution: {{integrity: {_TEST_SRI}}}\nsnapshots:\n  '@scope/demo@1.2.3':\n    optionalDependencies:\n      evil-opt: file:../evil-opt\n"),
    ("yaml-anchor-and-tab", "packages:\n\t'@scope/demo@1.2.3': &a\n"),
    ("new-11-snap-flow-map", f"packages:\n  '@scope/demo@1.2.3':\n    resolution: {{integrity: {_TEST_SRI}}}\nsnapshots:\n  '@scope/demo@1.2.3':\n    dependencies: {{evil: evilorg/repo, nvidia-cublas-cu12: 12.0.0}}\n"),
    ("new-12-importer-flow-map", "importers:\n  apps/site:\n    dependencies:\n      evil: {specifier: evilorg/repo, version: evilorg/repo}\n"),
    ("new-15-snap-indent-8", f"packages:\n  '@scope/demo@1.2.3':\n    resolution: {{integrity: {_TEST_SRI}}}\nsnapshots:\n  '@scope/demo@1.2.3':\n    dependencies:\n        evil: evilorg/repo\n"),
]


@pytest.mark.parametrize("probe_name,body", _ADVERSARIAL_PNPM_PROBES)
def test_pnpm_adversarial_yaml_probes_fail_closed_in_python_and_node(tmp_path: Path, probe_name: str, body: str) -> None:
    p1 = tmp_path / "node_modules" / ".pnpm" / "@scope+demo@1.2.3" / "node_modules" / "@scope" / "demo"
    p1.mkdir(parents=True)
    (p1 / "package.json").write_text(json.dumps({"name": "@scope/demo", "version": "1.2.3", "license": "MIT"}))
    site_dir = tmp_path / "apps" / "site"
    site_dir.mkdir(parents=True)
    (site_dir / "package.json").write_text(json.dumps({"name": "@common-knowledge/site", "license": "Apache-2.0"}))
    (site_dir / "LICENSE").write_text("Apache License Version 2.0\n")
    (site_dir / "cross-os-optional-spdx.json").write_text(json.dumps({"packages": {}}))
    (tmp_path / "pnpm-lock.yaml").write_text("# SPDX-License-Identifier: Apache-2.0\nlockfileVersion: '9.0'\n" + body, encoding="utf-8")

    _, py_errs = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    assert py_errs, f"Python check_purity bypassed on {probe_name}"
    node_bin = _require_node_or_skip()
    env = {**os.environ, "CK_SPDX_REPO_ROOT": str(tmp_path), "CK_SPDX_SITE_ROOT": str(site_dir)}
    proc = subprocess.run([node_bin, str(REPO_ROOT / "apps/site/scripts/check-spdx.mjs")], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0, f"Node check-spdx.mjs bypassed on {probe_name}"


def test_pnpm_v9_scoped_purl_virtual_store_and_optional_cross_os(tmp_path: Path) -> None:
    sri, bad_sri = _TEST_SRI, "sha512-" + base64.b64encode(bytes.fromhex("22" * 64)).decode("ascii")
    p1 = tmp_path / "node_modules" / ".pnpm" / "@scope+demo@1.2.3_react@19.0.0" / "node_modules" / "@scope" / "demo"
    p1.mkdir(parents=True)
    (p1 / "package.json").write_text(json.dumps({"name": "@scope/demo", "version": "1.2.3", "license": "MIT"}))
    site_dir = tmp_path / "apps" / "site"
    site_dir.mkdir(parents=True)
    (site_dir / "package.json").write_text(json.dumps({"name": "@common-knowledge/site", "license": "Apache-2.0"}))
    (site_dir / "LICENSE").write_text("Apache License Version 2.0\n")
    manifest_file = site_dir / "cross-os-optional-spdx.json"
    manifest_file.write_text(json.dumps({"packages": {"@scope/only-aix@1.0.0": {"spdx": "MIT", "integrity": sri, "family": "scope"}}}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        f"# SPDX-License-Identifier: Apache-2.0\nlockfileVersion: '9.0'\npackages:\n"
        f"  '@scope/demo@1.2.3':\n    resolution: {{integrity: {sri}}}\n"
        f"  '@scope/only-aix@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n    cpu: [ppc64]\n"
        f"snapshots:\n  '@scope/demo@1.2.3(react@19.0.0)': {{}}\n  '@scope/only-aix@1.0.0':\n    optional: true\n",
        encoding="utf-8",
    )
    comps, errs = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    assert errs == [] and sorted(c["purl"] for c in comps) == ["pkg:npm/%40scope/demo@1.2.3", "pkg:npm/%40scope/only-aix@1.0.0"]
    assert validate_cyclonedx_sbom(generate_cyclonedx_sbom(comps)) == []

    # Probe 9 + new_13 + cross-OS failure matrix: banned/non-optional/host-matching/uncovered/bad-hash/GPL fail closed in BOTH Python and Node.
    host_os = "win32" if os.name == "nt" else ("darwin" if os.uname().sysname.lower() == "darwin" else "linux")
    manifest_file.write_text(json.dumps({"packages": {
        "nvidia-cublas-cu12@12.0.0": {"spdx": "MIT", "integrity": sri, "family": "bad"},
        "@scope/non-opt@1.0.0": {"spdx": "MIT", "integrity": sri, "family": "bad"},
        "@scope/same-host@1.0.0": {"spdx": "MIT", "integrity": sri, "family": "same"},
        "@scope/bad-hash@1.0.0": {"spdx": "MIT", "integrity": bad_sri, "family": "scope"},
        "@scope/gpl-aix@1.0.0": {"spdx": "GPL-3.0-only", "integrity": sri, "family": "scope"},
    }}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        f"# SPDX-License-Identifier: Apache-2.0\nlockfileVersion: '9.0'\npackages:\n"
        f"  'nvidia-cublas-cu12@12.0.0':\n    resolution: {{integrity: {sri}}}\n"
        f"  '@scope/non-opt@1.0.0':\n    resolution: {{integrity: {sri}}}\n"
        f"  '@scope/same-host@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [{host_os}]\n"
        f"  '@scope/uncovered@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        f"  '@scope/no-sri@1.0.0':\n    os: [aix]\n"
        f"  '@scope/bad-hash@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        f"  '@scope/gpl-aix@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        f"snapshots:\n  '@scope/same-host@1.0.0':\n    optional: true\n  '@scope/uncovered@1.0.0':\n    optional: true\n"
        f"  '@scope/no-sri@1.0.0':\n    optional: true\n  '@scope/bad-hash@1.0.0':\n    optional: true\n  '@scope/gpl-aix@1.0.0':\n    optional: true\n",
        encoding="utf-8",
    )
    _, opt_fail = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    otxt = "\n".join(opt_fail)
    for needle in ("nvidia-cublas-cu12", "@scope/non-opt", "@scope/same-host", "@scope/uncovered", "@scope/no-sri", "@scope/bad-hash", "@scope/gpl-aix"):
        assert needle in otxt
    node_bin = _require_node_or_skip()
    env = {**os.environ, "CK_SPDX_REPO_ROOT": str(tmp_path), "CK_SPDX_SITE_ROOT": str(site_dir)}
    proc = subprocess.run([node_bin, str(REPO_ROOT / "apps/site/scripts/check-spdx.mjs")], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode != 0 and all(n in proc.stderr for n in ("nvidia-cublas-cu12", "@scope/non-opt", "@scope/same-host", "@scope/uncovered", "@scope/bad-hash", "@scope/gpl-aix"))


def test_ci_workflow_and_repo_full_purity_gate(tmp_path: Path) -> None:
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*(\S+)", ci_txt)
    assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses)
    assert "persist-credentials: false" in ci_txt and "--require-hashes" in ci_txt and "cargo fmt --all -- --check" in ci_txt
    assert 'CK_CI_STRICT: "1"' in ci_txt
    assert check_runtime_loaded_modules() == []

    ok_static, errors_static, _ = run_purity_gate(REPO_ROOT, static_only=True)
    assert ok_static, f"Repository failed static license purity gate: {errors_static}"

    strict = _is_ci_strict()
    has_pnpm = (REPO_ROOT / "node_modules" / ".pnpm").is_dir()
    has_cargo = shutil.which("cargo") is not None
    if not strict and (not has_pnpm or not has_cargo):
        pytest.skip(
            f"Installed workspace artifacts missing (node_modules/.pnpm={has_pnpm}, cargo={has_cargo}); "
            "run 'pnpm install --frozen-lockfile' and ensure cargo is on PATH (set CK_CI_STRICT=1 to fail closed)"
        )

    sbom_path = tmp_path / "repo.cdx.json"
    ok, errors, sbom = run_purity_gate(REPO_ROOT, scan_binaries=True, emit_sbom=sbom_path)
    assert ok, f"Repository failed license purity gate: {errors}"
    ok2, errors2, _ = run_purity_gate(REPO_ROOT, check_sbom=sbom_path)
    assert ok2, f"SBOM validation failed: {errors2}"
    assert sbom["specVersion"] == "1.6" and all(c.get("hashes") for c in sbom["components"])
    assert ck_cli_main(["purity", "--repo-root", str(REPO_ROOT), "--scan-binaries"]) == 0


def test_check_manifest_placeholder_locators_rejects_new_manifests_and_exempts_historical(tmp_path: Path) -> None:
    """Reject RFC 2606 placeholder domains on newly created manifests while keeping historical signed proofs exempted."""
    from check_purity import check_manifest_placeholder_locators

    assert check_manifest_placeholder_locators(REPO_ROOT) == []

    bad_ckpt = tmp_path / "proofs" / "new-run" / "checkpoint_manifest.json"
    bad_ckpt.parent.mkdir(parents=True)
    bad_ckpt.write_text(
        json.dumps({
            "schema_version": "common-knowledge.checkpoint.v1",
            "bundle_locators": [
                {"scheme": "btih-v2", "web_seeds": ["https://mirror.example.org/ck/checkpoints/"]},
                {"scheme": "https", "url": "https://cdn.example.com/ck/checkpoints/run1/"},
            ],
        }),
        encoding="utf-8",
    )
    errs = check_manifest_placeholder_locators(tmp_path)
    assert len(errs) == 2 and all("[placeholder-locator]" in e for e in errs)
    assert any("mirror.example.org" in e for e in errs) and any("cdn.example.com" in e for e in errs)

    good_ckpt = tmp_path / "proofs" / "new-run" / "checkpoint_manifest.json"
    good_ckpt.write_text(
        json.dumps({
            "schema_version": "common-knowledge.checkpoint.v1",
            "bundle_locators": [
                {"scheme": "btih-v2", "web_seeds": ["https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/"]},
                {"scheme": "https", "url": "https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/run1/"},
            ],
        }),
        encoding="utf-8",
    )
    assert check_manifest_placeholder_locators(tmp_path) == []


def test_cyclonedx_shared_validator_adversarial_matrix() -> None:
    """Verify full CycloneDX 1.6 adversarial parity across check_purity and checkpoint SBOM validators."""
    import copy
    from ck_core.spdx import validate_cyclonedx_license_entries
    from ck_diloco.checkpoint import CheckpointError, validate_cyclonedx_sbom_bytes

    base: dict[str, Any] = {
        "bomFormat": "CycloneDX", "specVersion": "1.6", "version": 1,
        "serialNumber": "urn:uuid:11111111-2222-4333-8444-555555555555",
        "metadata": {"component": {"type": "application", "name": "ck", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}},
        "components": [{"type": "library", "name": "dep", "version": "1.0.0", "purl": "pkg:cargo/dep@1.0.0", "licenses": [{"expression": "MIT"}], "hashes": [{"alg": "SHA-256", "content": "a" * 64}]}],
    }

    def _assert_both(doc: dict[str, Any], expect_ok: bool, label: str) -> None:
        raw = json.dumps(doc).encode("utf-8")
        purity_ok = validate_cyclonedx_sbom(doc) == []
        try:
            validate_cyclonedx_sbom_bytes(raw)
            ckpt_ok = True
        except CheckpointError:
            ckpt_ok = False
        assert purity_ok is expect_ok, f"check_purity mismatch for {label}"
        assert ckpt_ok is expect_ok, f"checkpoint mismatch for {label}"

    # Positive matrix (including metadata.licenses Apache-2.0, license.id, MIT-0/BSD-1-Clause, nested metadata.component.components, and published proofs)
    _assert_both(base, True, "base")
    ok_ml = copy.deepcopy(base); ok_ml["metadata"]["licenses"] = [{"expression": "Apache-2.0"}]
    _assert_both(ok_ml, True, "metadata.licenses Apache-2.0")
    ok_id = copy.deepcopy(base); ok_id["components"][0]["licenses"] = [{"license": {"id": "MIT"}}]
    _assert_both(ok_id, True, "component license.id MIT")
    ok_opt_a = copy.deepcopy(base); ok_opt_a["components"][0]["licenses"] = [{"expression": "MIT-0 OR BSD-1-Clause"}]
    _assert_both(ok_opt_a, True, "component MIT-0 OR BSD-1-Clause")
    ok_nested_meta = copy.deepcopy(base); ok_nested_meta["metadata"]["component"]["components"] = [copy.deepcopy(base["components"][0])]
    _assert_both(ok_nested_meta, True, "metadata.component nested MIT")
    ok_purl_qs = copy.deepcopy(base); ok_purl_qs["components"][0]["purl"] = "pkg:pypi/dep@1.0.0?arch=amd64#sub/mod"
    _assert_both(ok_purl_qs, True, "benign purl with qualifiers and subpath")
    ok_scoped_npm = copy.deepcopy(base); ok_scoped_npm["components"][0]["purl"] = "pkg:npm/%40types/node@20.0.0"
    _assert_both(ok_scoped_npm, True, "benign scoped npm purl")
    assert validate_cyclonedx_license_entries([{"license": {"id": "MIT"}}], category="third_party_code") == (["MIT"], {"MIT"})
    for proof_rel in ("proofs/exp1-150m-wan/cyclonedx-sbom.json", "proofs/exp2-qwen3-coding-loop/sbom.cdx.json"):
        raw = (REPO_ROOT / proof_rel).read_bytes()
        assert validate_cyclonedx_sbom(json.loads(raw)) == []
        assert validate_cyclonedx_sbom_bytes(raw)[0] == "Apache-2.0"

    # Negative matrix: top-level metadata.licenses
    for bad_ml in (
        [{"expression": "GPL-3.0-only"}],
        [{"expression": "CC0-1.0 OR Apache-2.0"}],
        [{"expression": "Apache-2.0 WITH LLVM-exception"}],
        [{"license": {"id": "MIT"}}],
        [{"license": {"name": "Proprietary"}}],
        [], None, {}, "Apache-2.0",
    ):
        d = copy.deepcopy(base); d["metadata"]["licenses"] = bad_ml
        _assert_both(d, False, f"metadata.licenses={bad_ml!r}")

    # Negative matrix: dual-key expression+license and license.id+license.name smuggling
    for label, mutator in (
        ("comp dual expr+lic", lambda d: d["components"][0].__setitem__("licenses", [{"expression": "MIT", "license": {"id": "GPL-3.0-only"}}])),
        ("meta.comp dual expr+lic", lambda d: d["metadata"]["component"].__setitem__("licenses", [{"expression": "Apache-2.0", "license": {"id": "GPL-3.0-only"}}])),
        ("meta.lics dual expr+lic", lambda d: d["metadata"].__setitem__("licenses", [{"expression": "Apache-2.0", "license": {"id": "GPL-3.0-only"}}])),
        ("comp dual id+name", lambda d: d["components"][0].__setitem__("licenses", [{"license": {"id": "MIT", "name": "GPL-3.0-only"}}])),
        ("meta.comp dual id+name", lambda d: d["metadata"]["component"].__setitem__("licenses", [{"license": {"id": "Apache-2.0", "name": "Apache"}}])),
        ("missing metadata", lambda d: d.pop("metadata")),
        ("null metadata", lambda d: d.__setitem__("metadata", None)),
        ("missing metadata.component", lambda d: d["metadata"].pop("component")),
        ("null metadata.component", lambda d: d["metadata"].__setitem__("component", None)),
        ("nested comp GPL", lambda d: d["components"][0].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "licenses": [{"expression": "GPL-3.0-only"}]}])),
        ("nested comp nvidia", lambda d: d["components"][0].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "name": "nvidia-cublas"}])),
        ("meta.comp nested GPL", lambda d: d["metadata"]["component"].__setitem__("components", [{**copy.deepcopy(base["components"][0]), "licenses": [{"expression": "GPL-3.0-only"}]}])),
        ("nested components null", lambda d: d["components"][0].__setitem__("components", None)),
        ("top comp nvidia", lambda d: d["components"][0].__setitem__("name", "nvidia-cublas")),
        ("top comp group com.nvidia", lambda d: d["components"][0].__setitem__("group", "com.nvidia")),
        ("top comp group null", lambda d: d["components"][0].__setitem__("group", None)),
        ("top comp purl oci/nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/nvidia/base@1.0")),
        ("top comp purl colon nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:generic/foo:nvidia@1.0")),
        ("top comp purl encoded qvac", lambda d: d["components"][0].__setitem__("purl", "pkg:npm/%40qvac/fabric@1.0.0")),
        ("single-encoded purl nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%6Evidia-cublas@1.0")),
        ("single-encoded purl oci nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/%6e%76%69%64%69%61/base@1.0")),
        ("double-encoded purl nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%256Evidia-cublas@1.0")),
        ("double-encoded purl cuda", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%2563%2575%2564%2561@1.0")),
        ("double-encoded purl oci nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/%256e%2576%2569%2564%2569%2561/base@1.0")),
        ("triple-encoded purl oci nvidia", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/%25256E%252576%252569%252564%252569%252561/base@1.0")),
        ("double-encoded name nvidia", lambda d: d["components"][0].__setitem__("name", "%256Evidia-cublas")),
        ("double-encoded group com.nvidia", lambda d: d["components"][0].__setitem__("group", "%2563%256f%256d%252e%256e%2576%2569%2564%2569%2561")),
        ("encoded delimiter purl", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/foo%2Fnvidia-cublas@1.0")),
        ("double-encoded delimiter purl", lambda d: d["components"][0].__setitem__("purl", "pkg:oci/foo%252Fnvidia-cublas@1.0")),
        ("over-encoded 6x purl mit", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/%25252525256dit@1.0")),
        ("over-encoded 6x name mit", lambda d: d["components"][0].__setitem__("name", "%25252525256dit")),
        ("malformed percent purl truncated", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%2@1.0")),
        ("malformed percent purl non-hex", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%GG@1.0")),
        ("malformed percent purl bad utf8", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%FF@1.0")),
        ("malformed percent name", lambda d: d["components"][0].__setitem__("name", "foo%2")),
        ("malformed percent group", lambda d: d["components"][0].__setitem__("group", "foo%GG")),
        ("encoded NUL in purl", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/foo%00bar@1.0")),
        ("raw NUL in name", lambda d: d["components"][0].__setitem__("name", "dep\x00")),
        ("whitespace-padded nvidia-cublas", lambda d: d["components"][0].__setitem__("name", " nvidia-cublas ")),
        ("whitespace-padded mkl", lambda d: d["components"][0].__setitem__("name", " mkl ")),
        ("whitespace-padded tqdm", lambda d: d["components"][0].__setitem__("name", " tqdm ")),
        ("whitespace-padded certifi", lambda d: d["components"][0].__setitem__("name", " certifi ")),
        ("pep503 underscore nvidia_cublas", lambda d: d["components"][0].__setitem__("name", "nvidia_cublas")),
        ("pep503 dot nvidia.cublas", lambda d: d["components"][0].__setitem__("name", "nvidia.cublas")),
        ("pep503 dot cuda.runtime", lambda d: d["components"][0].__setitem__("name", "cuda.runtime")),
        ("qualifier banned nvidia-cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/helper@1.0?vendor=nvidia-cublas")),
        ("qualifier double-encoded cuda", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/helper@1.0?extra=%2563%2575%2564%2561")),
        ("subpath banned nvidia_cublas", lambda d: d["components"][0].__setitem__("purl", "pkg:pypi/helper@1.0#vendor/nvidia_cublas/lib")),
    ):
        d = copy.deepcopy(base)
        mutator(d)
        _assert_both(d, False, label)

    # Depth > 32 fails closed without recursion blowup
    deep = copy.deepcopy(base["components"][0])
    for idx in range(34):
        deep = {**copy.deepcopy(base["components"][0]), "name": f"lvl-{idx}", "components": [deep]}
    d_deep = copy.deepcopy(base); d_deep["components"] = [deep]
    _assert_both(d_deep, False, "depth > 32")
