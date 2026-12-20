# SPDX-License-Identifier: Apache-2.0
"""Regression tests covering all 10 OL9 purity, SBOM, zero-pickle, binary, and CI hardening classes."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import pytest

from ci.binary_scan import parse_macho_dependencies, parse_pe_dependencies, scan_binary_artifact
from ci.check_purity import (
    check_banned_artifact_files,
    check_lockfiles_and_node,
    check_ring1_headers,
    check_runtime_loaded_modules,
    generate_cyclonedx_sbom,
    load_and_validate_spdx_overrides,
    run_purity_gate,
    scan_non_python_source,
    scan_python_ast,
    validate_cyclonedx_sbom,
    validate_dataset_record_licenses,
)
from ck_core.cli import main as ck_cli_main
from ck_core.constants import DATASET_AND_BASE_WEIGHTS_SPDX, PUBLIC_DOMAIN_PROVENANCE, THIRD_PARTY_CODE_SPDX
from ck_core.spdx import SpdxError, canonicalize_pep503, evaluate_spdx

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synth_macho64(dylib_path: bytes, fat: bool = False) -> bytes:
    path_padded = dylib_path + b"\x00"
    while (24 + len(path_padded)) % 8 != 0:
        path_padded += b"\x00"
    cmdsize = 24 + len(path_padded)
    lc = struct.pack("<IIIIII", 0x0000000C, cmdsize, 24, 0, 0, 0) + path_padded
    thin = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x01000007, 3, 2, 1, len(lc), 0, 0) + lc
    if not fat:
        return thin
    return struct.pack(">II", 0xCAFEBABE, 1) + struct.pack(">IIIII", 0x01000007, 3, 28, len(thin), 12) + thin


def _synth_pe64(dll_name: bytes) -> bytes:
    # Minimal valid PE32+ with 1 section (.idata at RVA 0x1000, file offset 0x200) containing import descriptor + DLL name.
    pe_off = 0x80
    buf = bytearray(0x400)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<H", buf, pe_off + 6, 1)    # NumberOfSections
    struct.pack_into("<H", buf, pe_off + 20, 240) # SizeOfOptionalHeader
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, 0x20B)   # PE32+
    struct.pack_into("<II", buf, opt_off + 112 + 8, 0x1000, 40) # Import Directory RVA/Size
    sec_off = opt_off + 240
    struct.pack_into("<IIII", buf, sec_off + 8, 0x200, 0x1000, 0x200, 0x200)
    struct.pack_into("<IIIII", buf, 0x200, 1, 0, 0, 0x1040, 1)  # IMAGE_IMPORT_DESCRIPTOR
    buf[0x240 : 0x240 + len(dll_name) + 1] = dll_name + b"\x00"
    return bytes(buf)


def test_class7_spdx_allowlists_provenance_whitespace_and_bounds() -> None:
    assert (len(THIRD_PARTY_CODE_SPDX), len(DATASET_AND_BASE_WEIGHTS_SPDX), len(PUBLIC_DOMAIN_PROVENANCE)) == (12, 12, 4)
    assert evaluate_spdx("CC0-1.0 OR Apache-2.0", "third_party_code") == "Apache-2.0"
    assert evaluate_spdx("Apache-2.0 WITH LLVM-exception", "third_party_code") == "Apache-2.0 WITH LLVM-exception"
    assert evaluate_spdx("BSL-1.0", "third_party_code") == "BSL-1.0"

    # Provenance required whenever ANY AST leaf is in {CC0-1.0, PDM-1.0, Unlicense}.
    for expr in ("CC0-1.0", "CC0-1.0 AND MIT", "PDM-1.0 AND Apache-2.0", "Unlicense AND MIT", "(CC0-1.0 OR Apache-2.0) AND MIT"):
        with pytest.raises(SpdxError):
            evaluate_spdx(expr, "dataset_and_base_weights")
        assert evaluate_spdx(expr, "dataset_and_base_weights", "cc0_dedication")

    # Inconsistent provenance, disallowed WITH pair, NBSP whitespace, depth & byte caps.
    for bad_call in (
        ("Apache-2.0", "dataset_and_base_weights", "cc0_dedication"),
        ("CC0-1.0", "third_party_code", "cc0_dedication"),
        ("CC0-1.0 WITH LLVM-exception", "dataset_and_base_weights", "cc0_dedication"),
        ("MIT WITH LLVM-exception", "third_party_code", None),
        ("MIT\u00a0OR\u00a0GPL-3.0-only", "third_party_code", None),
        ("(" * 33 + "MIT" + ")" * 33, "third_party_code", None),
        ("MIT OR " * 700 + "MIT", "third_party_code", None),
    ):
        with pytest.raises(SpdxError):
            evaluate_spdx(*bad_call)

    for bad in ("MPL-2.0", "MPL-2.0 AND MIT", "GPL-3.0-only", "LGPL-2.1-only", "AGPL-3.0-only", "BUSL-1.1", "CC-BY-NC-4.0", "CC-BY-SA-4.0", "CC-BY-ND-4.0", "ODbL-1.0", "LicenseRef-X", "NOASSERTION", "NONE", "Public-Domain", ""):
        with pytest.raises(SpdxError):
            evaluate_spdx(bad, "third_party_code")
    assert validate_dataset_record_licenses(["CC0-1.0"], "pdm_1_0") == []
    assert validate_dataset_record_licenses(["CC0-1.0"], None)

    # CLI parity across Python `ck` and Rust `ck-core`.
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", "dataset_and_base_weights"]) == 2
    assert ck_cli_main(["spdx-check", "CC0-1.0", "--category", "dataset_and_base_weights", "--provenance", "cc0_dedication"]) == 0
    if shutil.which("cargo"):
        r_fail = subprocess.run(["cargo", "run", "-q", "--locked", "--", "spdx-check", "CC0-1.0", "--category", "dataset_and_base_weights"], cwd=REPO_ROOT, capture_output=True)
        r_ok = subprocess.run(["cargo", "run", "-q", "--locked", "--", "spdx-check", "CC0-1.0", "--category", "dataset_and_base_weights", "--provenance", "cc0_dedication"], cwd=REPO_ROOT, capture_output=True)
        assert r_fail.returncode != 0 and r_ok.returncode == 0


@pytest.mark.parametrize(
    "bad_code",
    [
        # Scope-safe alias overwrite regression + variable/function alias tracking
        "import torch as t\nt.load('m.pt')\ndef helper():\n    import numpy as t\n",
        "import torch\nf = torch.load\nf('m.pt')\n",
        "from torch import load as tl\ntl('m.pt', weights_only=True)\n",
        # Dynamic import, reflection, eval/exec
        "__import__('pickle')\n",
        "import importlib\nimportlib.import_module(mod_name)\n",
        "getattr(mod, 'loads')(b'')\n",
        "import operator\noperator.attrgetter('read_pickle')(pd)\n",
        "eval('1 + 1')\n",
        "exec('x = 1')\n",
        # Expanded deserializers & positional/kwargs bypasses
        "import marshal\nmarshal.loads(b'')\n",
        "import jsonpickle\n",
        "import pandas as pd\npd.read_pickle('a.pkl')\n",
        "import keras\nkeras.models.load_model('m.h5')\n",
        "import mlflow\nmlflow.pyfunc.load_model('m')\n",
        "import yaml\nyaml.unsafe_load('a: 1')\n",
        "import yaml\nyaml.load('a: 1')\n",
        "import yaml\nyaml.load('a: 1', Loader=yaml.SafeLoader, **kw)\n",
        "import numpy as np\nnp.load('a.npy', None, True)\n",
        "import numpy as np\nnp.load('a.npy', **kw)\n",
        "AutoModel.from_pretrained('m', **kw)\n",
        # Covert Python FFI (keyword name, concat, find_library, cffi dlopen)
        "import ctypes\nctypes.CDLL(name='libnvidia-ml.so.1')\n",
        "import ctypes\nctypes.CDLL('lib' + 'cuda.so.1')\n",
        "import ctypes.util\nctypes.util.find_library('cuda')\n",
        "ffi.dlopen('libmkl_rt.so')\n",
    ],
)
def test_class1_and_class2_python_ast_bypasses_blocked(bad_code: str) -> None:
    assert scan_python_ast(bad_code, filename="python/ck_core/bad.py", ban_eval_exec=True)


def test_class1_safe_python_and_magic_zip_pickle_scan(tmp_path: Path) -> None:
    safe = (
        "import yaml, numpy as np\n"
        "yaml.load('a: 1', Loader=yaml.SafeLoader)\n"
        "np.load('safe.npy', allow_pickle=False)\n"
    )
    assert scan_python_ast(safe, filename="safe.py") == []

    # Disguised pickle magic + disguised PyTorch ZIP containing archive/data.pkl
    (tmp_path / "weights.dat").write_bytes(b"\x80\x04\x95\x00\x00\x00")
    zpath = tmp_path / "bundle.dat"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x04")
    errs = check_banned_artifact_files(tmp_path)
    joined = "\n".join(errs)
    assert "zero-pickle-magic" in joined and "archive/data.pkl" in joined


def test_class2_multiline_non_py_and_cross_platform_binaries(tmp_path: Path) -> None:
    assert scan_non_python_source('dlopen(\n  "libcuda.so.1",\n  RTLD_LAZY\n);', "a.c")
    assert scan_non_python_source('libloading::Library::new(\n  "libnvidia-ml.so.1"\n);', "a.rs")
    assert scan_non_python_source('#[link(\n  name = "cublas"\n)] extern "C" {}', "b.rs")
    assert scan_non_python_source('import(\n  "hypercore"\n);', "a.ts")
    assert scan_non_python_source('import x\n  from "@qvac/sdk";', "b.ts")

    # Mach-O thin + fat & PE/COFF synthetic binaries
    macho_thin = tmp_path / "bad_macho"
    macho_thin.write_bytes(_synth_macho64(b"/usr/local/lib/libmkl_rt.dylib", fat=False))
    assert parse_macho_dependencies(macho_thin.read_bytes()) == ["/usr/local/lib/libmkl_rt.dylib"]
    assert scan_binary_artifact(macho_thin)

    macho_fat = tmp_path / "bad_fat"
    macho_fat.write_bytes(_synth_macho64(b"@rpath/libssl.1.1.dylib", fat=True))
    assert scan_binary_artifact(macho_fat)

    pe_bad = tmp_path / "bad.exe"
    pe_bad.write_bytes(_synth_pe64(b"nvml.dll"))
    assert parse_pe_dependencies(pe_bad.read_bytes()) == ["nvml.dll"]
    assert scan_binary_artifact(pe_bad)

    pe_ok = tmp_path / "ok.exe"
    pe_ok.write_bytes(_synth_pe64(b"kernel32.dll"))
    assert scan_binary_artifact(pe_ok) == []

    # Compiled C ELF covert dlopen negative fixture
    if cc := (shutil.which("cc") or shutil.which("gcc")):
        c_src, c_bin = tmp_path / "covert.c", tmp_path / "covert"
        c_src.write_text('#include <dlfcn.h>\nint main(void){return dlopen("libnvidia-ml.so.1",1)!=0;}\n')
        subprocess.run([cc, "-O0", str(c_src), "-ldl", "-o", str(c_bin)], check=True)
        assert any("libnvidia-ml.so.1" in e for e in scan_binary_artifact(c_bin))


def test_class3_and_class9_full_line_spdx_docs_and_symlinks(tmp_path: Path) -> None:
    (tmp_path / "compound.py").write_text("# SPDX-License-Identifier: Apache-2.0 AND (GPL-3.0-only)\nx = 1\n")
    (tmp_path / "multi.rs").write_text("// SPDX-License-Identifier: Apache-2.0\n// SPDX-License-Identifier: MIT\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "bad.md").write_text("<!-- SPDX-License-Identifier: MIT -->\n")
    (tmp_path / "extless").write_text("#!/usr/bin/env python3\nimport pickle\n")
    (tmp_path / "escape.py").symlink_to("/etc/hosts")

    hdr_errs = "\n".join(check_ring1_headers(tmp_path))
    assert "compound.py" in hdr_errs and "multi.rs" in hdr_errs and "docs/bad.md" in hdr_errs and "extless" in hdr_errs and "symlink" in hdr_errs


def test_class4_class5_class6_pep503_lockfiles_overrides_and_recursive_sbom(tmp_path: Path) -> None:
    assert canonicalize_pep503("nvidia.cublas_cu12") == "nvidia-cublas-cu12"
    assert canonicalize_pep503("mkl.service") == "mkl-service"

    # package-lock.json valid + SHA-256 hash-bound override acceptance vs mismatch rejection
    raw_digest = hashlib.sha256(b"demo-pkg").digest()
    sri = "sha256-" + base64.b64encode(raw_digest).decode("ascii")
    (tmp_path / "package.json").write_text(json.dumps({"name": "demo", "license": "Apache-2.0"}))
    (tmp_path / "package-lock.json").write_text(json.dumps({
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "demo", "version": "0.1.0"},
            "node_modules/good-pkg": {"version": "1.0.0", "license": "MIT", "integrity": sri},
            "node_modules/needs-ov": {"version": "2.0.0", "license": "BSD", "integrity": sri},
        },
    }))
    (tmp_path / "ci").mkdir()
    # Dummy sha256 rejected
    (tmp_path / "ci" / "spdx_overrides.json").write_text(json.dumps({
        "overrides": [{"ecosystem": "npm", "name": "needs-ov", "version": "2.0.0", "spdx": "BSD-3-Clause", "sha256": "00"}]
    }))
    _, ov_errs = load_and_validate_spdx_overrides(tmp_path)
    assert ov_errs

    # Exact SHA-256 override passes and emits Node components with hashes
    (tmp_path / "ci" / "spdx_overrides.json").write_text(json.dumps({
        "overrides": [{"ecosystem": "npm", "name": "needs-ov", "version": "2.0.0", "spdx": "BSD-3-Clause", "sha256": raw_digest.hex()}]
    }))
    ovs, ov_errs = load_and_validate_spdx_overrides(tmp_path)
    assert ov_errs == []
    comps, lock_errs = check_lockfiles_and_node(tmp_path, ovs)
    assert lock_errs == [] and len(comps) == 2 and comps[0]["hashes"][0]["alg"] == "SHA-256"

    # Malformed uv.lock fails closed
    (tmp_path / "uv.lock").write_text("not = [valid toml")
    _, bad_uv = check_lockfiles_and_node(tmp_path, ovs)
    assert any("uv.lock" in e for e in bad_uv)

    # Deterministic SBOM (no timestamp unless SOURCE_DATE_EPOCH) & recursive nested violation detection
    sbom = generate_cyclonedx_sbom(comps)
    assert "timestamp" not in sbom["metadata"]
    assert validate_cyclonedx_sbom(sbom) == []
    sbom["metadata"]["component"]["components"] = [
        {"type": "library", "name": "nested-bad", "version": "1.0.0", "licenses": [{"expression": "GPL-3.0-only"}]}
    ]
    assert any("nested-bad" in e for e in validate_cyclonedx_sbom(sbom))

    # Fail-closed: --sbom-out must NOT be written when purity gate fails
    sbom_out = tmp_path / "must-not-exist.cdx.json"
    ok, _, _ = run_purity_gate(tmp_path, static_only=True, emit_sbom=sbom_out)
    assert not ok and not sbom_out.exists()


def test_class8_ci_workflow_pinned_and_repo_passes_full_gate(tmp_path: Path) -> None:
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    uses_lines = re.findall(r"uses:\s*(\S+)", ci_txt)
    assert uses_lines and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses_lines)
    assert "persist-credentials: false" in ci_txt
    assert "--static-only" in ci_txt and "--scan-binaries" in ci_txt
    assert check_runtime_loaded_modules() == []

    sbom_path = tmp_path / "repo.cdx.json"
    ok, errors, sbom = run_purity_gate(REPO_ROOT, scan_binaries=True, emit_sbom=sbom_path, check_sbom=sbom_path)
    assert ok, f"Repository failed OL9 purity gate: {errors}"
    assert sbom_path.exists() and sbom["specVersion"] == "1.6"
    assert ck_cli_main(["purity", "--repo-root", str(REPO_ROOT), "--scan-binaries"]) == 0
