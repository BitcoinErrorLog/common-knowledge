# SPDX-License-Identifier: Apache-2.0
"""Regression tests covering all Round 2 and Round 3 (A1-A8) OL9 purity, SBOM, and binary gates."""

from __future__ import annotations

import base64, hashlib, json, os, re, shutil, struct, subprocess, zipfile
from pathlib import Path

import pytest

from ci.binary_scan import parse_macho_dependencies, parse_pe_dependencies, scan_binary_artifact
from ci.check_purity import (
    check_banned_artifact_files, check_lockfiles_and_node, check_ring1_headers,
    check_runtime_loaded_modules, check_source_purity, generate_cyclonedx_sbom,
    load_and_validate_spdx_overrides, run_purity_gate, scan_non_python_source,
    scan_python_ast, validate_cyclonedx_sbom, validate_dataset_record_licenses,
)
from ck_core.cli import main as ck_cli_main
from ck_core.constants import DATASET_AND_BASE_WEIGHTS_SPDX, PUBLIC_DOMAIN_PROVENANCE, THIRD_PARTY_CODE_SPDX
from ck_core.spdx import SpdxError, canonicalize_pep503, evaluate_spdx

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    ds, tp = "dataset_and_base_weights", "third_party_code"
    assert (len(THIRD_PARTY_CODE_SPDX), len(DATASET_AND_BASE_WEIGHTS_SPDX), len(PUBLIC_DOMAIN_PROVENANCE)) == (12, 12, 4)
    for expr, cat, prov, exp in (
        ("MIT OR CC0-1.0", ds, None, "MIT"), ("CC0-1.0 OR MIT", ds, None, "MIT"),
        ("(CC0-1.0 OR Apache-2.0) AND MIT", ds, None, "(Apache-2.0 AND MIT)"),
        ("GPL-3.0-only OR CC0-1.0", ds, "cc0_dedication", "CC0-1.0"),
        ("Apache-2.0 WITH LLVM-exception", tp, None, "Apache-2.0 WITH LLVM-exception"), ("BSL-1.0", tp, None, "BSL-1.0"),
    ):
        assert evaluate_spdx(expr, cat, prov) == exp
    for bad in (
        ("GPL-3.0-only OR CC0-1.0", ds, None), ("CC0-1.0 AND MIT", ds, None), ("CC0-1.0", ds, "pdm_1_0"),
        ("PDM-1.0", ds, "cc0_dedication"), ("Apache-2.0", ds, "cc0_dedication"), ("CC0-1.0", tp, "cc0_dedication"),
        ("CC0-1.0 WITH LLVM-exception", ds, "cc0_dedication"), ("MIT\u00a0OR\u00a0GPL-3.0-only", tp, None),
        ("(" * 33 + "MIT" + ")" * 33, tp, None), ("BUSL-1.1", tp, None), ("MPL-2.0", tp, None),
    ):
        with pytest.raises(SpdxError):
            evaluate_spdx(*bad)
    assert validate_dataset_record_licenses(["CC0-1.0", "Apache-2.0"], "cc0_dedication") == []
    assert validate_dataset_record_licenses(["Apache-2.0"], "cc0_dedication")
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", ds]) == 2
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", ds, "--provenance", "cc0_dedication"]) == 0
    if shutil.which("cargo"):
        assert subprocess.run(["cargo", "run", "-q", "--locked", "--", "spdx-check", "CC0-1.0", "--category", ds], cwd=REPO_ROOT, capture_output=True).returncode != 0
        assert subprocess.run(["cargo", "run", "-q", "--locked", "--", "spdx-check", "CC0-1.0", "--category", ds, "--provenance", "cc0_dedication"], cwd=REPO_ROOT, capture_output=True).returncode == 0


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
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\nlicense = {text = "Apache-2.0"}\n[project.optional-dependencies]\ngpu = ["tqdm; extra == \'gpu\'"]\n')
    _, opt_errs, _ = _collect_python_components(tmp_path, {}, static_only=True)
    assert any("tqdm" in e for e in opt_errs)


def test_pnpm_v9_scoped_purl_virtual_store_and_optional_cross_os(tmp_path: Path) -> None:
    sri = "sha512-" + base64.b64encode(bytes.fromhex("11" * 64)).decode("ascii")
    bad_sri = "sha512-" + base64.b64encode(bytes.fromhex("22" * 64)).decode("ascii")
    # Valid scoped package in .pnpm virtual store + peer-suffixed entry + cross-OS optional entry covered by manifest.
    p1 = tmp_path / "node_modules" / ".pnpm" / "@scope+demo@1.2.3_react@19.0.0" / "node_modules" / "@scope" / "demo"
    p1.mkdir(parents=True)
    (p1 / "package.json").write_text(json.dumps({"name": "@scope/demo", "version": "1.2.3", "license": "MIT"}))
    (tmp_path / "apps" / "site").mkdir(parents=True)
    manifest_file = tmp_path / "apps" / "site" / "cross-os-optional-spdx.json"
    manifest_file.write_text(json.dumps({"packages": {
        "@scope/only-aix@1.0.0": {"spdx": "MIT", "integrity": sri, "family": "scope (https://example.org/scope)"},
    }}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "lockfileVersion: '9.0'\n"
        "packages:\n"
        f"  '@scope/demo@1.2.3':\n    resolution: {{integrity: {sri}}}\n"
        f"  '@scope/only-aix@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n    cpu: [ppc64]\n"
        "snapshots:\n"
        "  '@scope/demo@1.2.3(react@19.0.0)': {}\n"
        "  '@scope/only-aix@1.0.0':\n    optional: true\n",
        encoding="utf-8",
    )
    comps, errs = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    assert errs == [] and len(comps) == 2
    assert sorted(c["purl"] for c in comps) == ["pkg:npm/%40scope/demo@1.2.3", "pkg:npm/%40scope/only-aix@1.0.0"]
    assert validate_cyclonedx_sbom(generate_cyclonedx_sbom(comps)) == []

    # Fail closed when cross-OS optional package lacks manifest coverage, integrity, matching integrity, or Ring 2 SPDX.
    manifest_file.write_text(json.dumps({"packages": {
        "@scope/bad-hash@1.0.0": {"spdx": "MIT", "integrity": bad_sri, "family": "scope"},
        "@scope/gpl-aix@1.0.0": {"spdx": "GPL-3.0-only", "integrity": sri, "family": "scope"},
    }}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "lockfileVersion: '9.0'\n"
        "packages:\n"
        f"  '@scope/uncovered@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        "  '@scope/no-sri@1.0.0':\n    os: [aix]\n"
        f"  '@scope/bad-hash@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        f"  '@scope/gpl-aix@1.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        "snapshots:\n"
        "  '@scope/uncovered@1.0.0':\n    optional: true\n"
        "  '@scope/no-sri@1.0.0':\n    optional: true\n"
        "  '@scope/bad-hash@1.0.0':\n    optional: true\n"
        "  '@scope/gpl-aix@1.0.0':\n    optional: true\n",
        encoding="utf-8",
    )
    _, opt_fail = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    otxt = "\n".join(opt_fail)
    assert "@scope/uncovered@1.0.0" in otxt and "@scope/no-sri@1.0.0" in otxt
    assert "@scope/bad-hash@1.0.0" in otxt and "@scope/gpl-aix@1.0.0" in otxt

    # Fail closed on non-registry file:/git+/tarball entries, missing non-optional pkg, copyleft pkg, and banned optional pkg.
    p2 = tmp_path / "node_modules" / ".pnpm" / "@evil+gpl@0.1.0" / "node_modules" / "@evil" / "gpl"
    p2.mkdir(parents=True)
    (p2 / "package.json").write_text(json.dumps({"name": "@evil/gpl", "version": "0.1.0", "license": "GPL-3.0-only"}))
    manifest_file.write_text(json.dumps({"packages": {}}))
    (tmp_path / "pnpm-lock.yaml").write_text(
        "# SPDX-License-Identifier: Apache-2.0\n"
        "lockfileVersion: '9.0'\n"
        "packages:\n"
        f"  '@evil/gpl@0.1.0':\n    resolution: {{integrity: {sri}}}\n"
        f"  'missing-req@2.0.0':\n    resolution: {{integrity: {sri}}}\n"
        f"  'nvidia-cublas-cu12@12.0.0':\n    resolution: {{integrity: {sri}}}\n    os: [aix]\n"
        "  'local-pkg@file:../local':\n    resolution: {directory: ../local}\n"
        "  'git-pkg@git+https://example.org/repo.git':\n    resolution: {commit: deadbeef}\n"
        "  'tgz-pkg@https://example.org/a.tgz':\n    resolution: {tarball: https://example.org/a.tgz}\n"
        "snapshots:\n"
        "  'nvidia-cublas-cu12@12.0.0':\n    optional: true\n",
        encoding="utf-8",
    )
    _, fail_errs = check_lockfiles_and_node(tmp_path, {}, static_only=False)
    ftxt = "\n".join(fail_errs)
    assert "@evil/gpl==0.1.0" in ftxt and "missing-req==2.0.0" in ftxt and "nvidia-cublas-cu12" in ftxt
    assert "file:../local" in ftxt and "git+https://example.org/repo.git" in ftxt and "a.tgz" in ftxt

    # Fail closed on forbidden non-registry specifiers nested inside snapshots dependency bodies (both Python and Node checkers).
    snap_cases = [
        "file:../evil", "link:../evil", "workspace:*", "portal:../evil", "patch:pkg@1.0.0",
        "git+https://evil.example/repo.git", "git://evil.example/repo.git", "github:evil/repo",
        "gitlab:evil/repo", "bitbucket:evil/repo", "http://evil.example/pkg",
        "https://evil.example/pkg.tgz", "foo.tgz", "foo.tar.gz", "foo.tar",
    ]
    site_dir = tmp_path / "apps" / "site"
    (site_dir / "package.json").write_text(json.dumps({"name": "@common-knowledge/site", "license": "Apache-2.0"}))
    (site_dir / "LICENSE").write_text("Apache License Version 2.0\n")
    (site_dir / "cross-os-optional-spdx.json").write_text(json.dumps({"packages": {}}))
    for spec in snap_cases:
        (tmp_path / "pnpm-lock.yaml").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "lockfileVersion: '9.0'\n"
            "packages:\n"
            f"  '@scope/demo@1.2.3':\n    resolution: {{integrity: {sri}}}\n"
            "snapshots:\n"
            "  '@scope/demo@1.2.3(react@19.0.0)':\n"
            "    dependencies:\n"
            f"      evil-dep: {spec}\n",
            encoding="utf-8",
        )
        _, py_errs = check_lockfiles_and_node(tmp_path, {}, static_only=False)
        assert any("snapshots" in e and spec in e for e in py_errs), f"Python check_purity missed snapshots body specifier {spec!r}: {py_errs}"
    # Verify Node apps/site/scripts/check-spdx.mjs also rejects injected snapshots dependency bodies fail-closed.
    node_bin = shutil.which("node")
    assert node_bin is not None
    node_env = {**os.environ, "CK_SPDX_REPO_ROOT": str(tmp_path), "CK_SPDX_SITE_ROOT": str(site_dir)}
    for spec in ("file:../evil", "link:../evil", "git+https://evil.example/repo.git", "https://evil.example/pkg.tgz", "foo.tgz"):
        (tmp_path / "pnpm-lock.yaml").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n"
            "lockfileVersion: '9.0'\n"
            "packages:\n"
            f"  '@scope/demo@1.2.3':\n    resolution: {{integrity: {sri}}}\n"
            "snapshots:\n"
            "  '@scope/demo@1.2.3(react@19.0.0)':\n"
            "    dependencies:\n"
            f"      evil-dep: {spec}\n",
            encoding="utf-8",
        )
        proc = subprocess.run([node_bin, str(REPO_ROOT / "apps/site/scripts/check-spdx.mjs")], env=node_env, capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "snapshots" in proc.stderr, f"Node check-spdx.mjs missed snapshots body specifier {spec!r}: rc={proc.returncode} stderr={proc.stderr}"


def test_ci_workflow_and_repo_full_purity_gate(tmp_path: Path) -> None:
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*(\S+)", ci_txt)
    assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses)
    assert "persist-credentials: false" in ci_txt and "--require-hashes" in ci_txt and "cargo fmt --all -- --check" in ci_txt
    assert check_runtime_loaded_modules() == []

    sbom_path = tmp_path / "repo.cdx.json"
    ok, errors, sbom = run_purity_gate(REPO_ROOT, scan_binaries=True, emit_sbom=sbom_path)
    assert ok, f"Repository failed OL9 purity gate: {errors}"
    ok2, errors2, _ = run_purity_gate(REPO_ROOT, check_sbom=sbom_path)
    assert ok2, f"SBOM validation failed: {errors2}"
    assert sbom["specVersion"] == "1.6" and all(c.get("hashes") for c in sbom["components"])
    assert ck_cli_main(["purity", "--repo-root", str(REPO_ROOT), "--scan-binaries"]) == 0
