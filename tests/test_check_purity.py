# SPDX-License-Identifier: Apache-2.0
"""Positive and negative unit tests for the OL9 purity, SBOM, zero-pickle, and ELF gate."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ci.check_purity import (
    check_banned_artifact_files,
    check_lockfiles_for_banned_packages,
    check_ring1_headers,
    check_runtime_loaded_modules,
    generate_cyclonedx_sbom,
    run_purity_gate,
    scan_elf_binary,
    scan_non_python_source,
    scan_python_ast,
    validate_cyclonedx_sbom,
    validate_dataset_record_licenses,
)
from ck_core.cli import main as ck_cli_main
from ck_core.constants import (
    DATASET_AND_BASE_WEIGHTS_SPDX,
    PUBLIC_DOMAIN_PROVENANCE,
    THIRD_PARTY_CODE_SPDX,
)
from ck_core.spdx import SpdxError, validate_spdx_expression

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ol9_allowlists_exact_cardinality() -> None:
    assert len(THIRD_PARTY_CODE_SPDX) == 12
    assert len(DATASET_AND_BASE_WEIGHTS_SPDX) == 12
    assert len(PUBLIC_DOMAIN_PROVENANCE) == 4
    assert set(THIRD_PARTY_CODE_SPDX) == {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Zlib",
        "Unicode-3.0",
        "BSL-1.0",
        "PostgreSQL",
        "PSF-2.0",
        "curl",
    }
    assert set(DATASET_AND_BASE_WEIGHTS_SPDX) == {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "PDM-1.0",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "ODC-By-1.0",
        "CDLA-Permissive-2.0",
    }
    assert set(PUBLIC_DOMAIN_PROVENANCE) == {
        "us_gov_work",
        "copyright_expired",
        "cc0_dedication",
        "pdm_1_0",
    }


@pytest.mark.parametrize("lic", THIRD_PARTY_CODE_SPDX)
def test_ring2_code_allowlist_passes(lic: str) -> None:
    assert validate_spdx_expression(lic, category="third_party_code") == lic


def test_spdx_compound_expressions_and_bsl_vs_busl() -> None:
    assert validate_spdx_expression("CC0-1.0 OR Apache-2.0", "third_party_code") == "Apache-2.0"
    assert (
        validate_spdx_expression("Apache-2.0 WITH LLVM-exception", "third_party_code")
        == "Apache-2.0 WITH LLVM-exception"
    )
    assert (
        validate_spdx_expression("(MIT AND BSD-3-Clause) OR GPL-3.0-only", "third_party_code")
        == "(MIT AND BSD-3-Clause)"
    )
    assert validate_spdx_expression("BSL-1.0", "third_party_code") == "BSL-1.0"
    with pytest.raises(SpdxError):
        validate_spdx_expression("BUSL-1.1", "third_party_code")


@pytest.mark.parametrize(
    "bad_expr",
    [
        "MPL-2.0",
        "MPL-2.0 AND MIT",
        "GPL-2.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-3.0-only",
        "AGPL-3.0-only",
        "SSPL-1.0",
        "EPL-2.0",
        "CDDL-1.0",
        "BUSL-1.1",
        "CC-BY-NC-4.0",
        "CC-BY-SA-4.0",
        "CC-BY-ND-4.0",
        "ODbL-1.0",
        "OpenRAIL-M",
        "LicenseRef-Intel-ISSL",
        "UNLICENSED",
        "Proprietary",
        "NOASSERTION",
        "NONE",
        "Public-Domain",
        "",
        "MIT AND",
        "(MIT",
    ],
)
def test_spdx_denylist_rejects_disallowed_licenses(bad_expr: str) -> None:
    with pytest.raises(SpdxError):
        validate_spdx_expression(bad_expr, category="third_party_code")
    with pytest.raises(SpdxError):
        validate_spdx_expression(bad_expr, category="dataset_and_base_weights")


def test_dataset_spdx_and_public_domain_provenance() -> None:
    for lic in DATASET_AND_BASE_WEIGHTS_SPDX:
        pd_code = "cc0_dedication" if lic in {"CC0-1.0", "PDM-1.0", "Unlicense"} else None
        assert validate_dataset_record_licenses([lic], public_domain_provenance=pd_code) == []

    for pd_code in PUBLIC_DOMAIN_PROVENANCE:
        assert validate_dataset_record_licenses(["CC0-1.0"], public_domain_provenance=pd_code) == []

    # Missing or invalid public_domain_provenance for CC0-1.0 must fail.
    assert validate_dataset_record_licenses(["CC0-1.0"], public_domain_provenance=None)
    assert validate_dataset_record_licenses(["PDM-1.0"], public_domain_provenance="unknown")
    assert validate_dataset_record_licenses(["CC-BY-NC-4.0"])
    assert validate_dataset_record_licenses(["CC-BY-SA-4.0"])
    assert validate_dataset_record_licenses(["ODbL-1.0"])


def test_ring1_header_positive_and_negative(tmp_path: Path) -> None:
    good_py = tmp_path / "good.py"
    good_py.write_text("#!/usr/bin/env python3\n# SPDX-License-Identifier: Apache-2.0\nx = 1\n")
    good_rs = tmp_path / "good.rs"
    good_rs.write_text("// SPDX-License-Identifier: Apache-2.0\npub fn ok() {}\n")
    assert check_ring1_headers(tmp_path) == []

    missing = tmp_path / "missing.py"
    missing.write_text("x = 2\n")
    vendored = tmp_path / "vendored.rs"
    vendored.write_text("// SPDX-License-Identifier: MIT\npub fn nope() {}\n")

    errs = check_ring1_headers(tmp_path)
    assert len(errs) == 2
    assert any("missing.py" in e for e in errs)
    assert any("vendored.rs" in e and "MIT" in e for e in errs)


def test_banned_artifact_extensions(tmp_path: Path) -> None:
    for ok_name in ("model.safetensors", "base.gguf", "shard.tok16", "manifest.json", "rows.jsonl"):
        (tmp_path / ok_name).write_bytes(b"ok")
    assert check_banned_artifact_files(tmp_path) == []

    for bad_name in ("bad.pkl", "bad.pt", "bad.bin", "bad.tar", "bad.zip", "bad.whl", "bad.so"):
        (tmp_path / bad_name).write_bytes(b"bad")
    errs = check_banned_artifact_files(tmp_path)
    assert len(errs) == 7


@pytest.mark.parametrize(
    "bad_code",
    [
        "import pickle\npickle.loads(b'')\n",
        "import _pickle as p\n",
        "import cPickle\n",
        "from pickle import load\n",
        "import dill\n",
        "import shelve\n",
        "import cloudpickle\n",
        "import joblib\njoblib.load('x')\n",
        "from joblib import load as jload\njload('x')\n",
        "import numpy as np\nnp.load('a.npy', allow_pickle=True)\n",
        "import numpy\nnumpy.load('a.npy', allow_pickle=flag)\n",
        "import torch\ntorch.load('m.pt')\n",
        "import torch\ntorch.load('m.pt', weights_only=True)\n",
        "from torch import load\nload('m.pt', weights_only=True)\n",
        "load_model('x', trust_remote_code=True)\n",
        "import ctypes\nctypes.CDLL('libnvidia-ml.so.1')\n",
        "import ctypes\nctypes.cdll.LoadLibrary('libmkl_rt.so')\n",
    ],
)
def test_zero_pickle_ast_rejects_violations(bad_code: str) -> None:
    errs = scan_python_ast(bad_code, filename="bad.py")
    assert errs, f"expected violation for:\n{bad_code}"


def test_zero_pickle_ast_accepts_safe_code() -> None:
    safe_code = (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "import json\n"
        "import numpy as np\n"
        "from safetensors.numpy import load_file\n"
        "arr = np.load('safe.npy', allow_pickle=False)\n"
        "tensors = load_file('model.safetensors')\n"
        "note = 'mentioning pickle and torch.load inside a string is safe'\n"
    )
    assert scan_python_ast(safe_code, filename="safe.py") == []


def test_non_python_source_dlopen_and_banned_imports() -> None:
    bad_c = 'void *h = dlopen("libnvidia-ml.so.1", RTLD_LAZY);\n'
    assert scan_non_python_source(bad_c, "bad.c")

    bad_ts = 'import { client } from "@qvac/registry-client";\n'
    assert scan_non_python_source(bad_ts, "bad.ts")

    bad_p2p = 'import Hyperswarm from "hyperswarm";\n'
    assert scan_non_python_source(bad_p2p, "bad_p2p.ts")

    good_rs = '// SPDX-License-Identifier: Apache-2.0\npub fn hash(x: &[u8]) -> usize { x.len() }\n'
    assert scan_non_python_source(good_rs, "good.rs") == []


def test_lockfile_banned_package_detection(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        json.dumps({"name": "demo", "license": "Apache-2.0", "dependencies": {"@qvac/sdk": "1.0.0"}})
    )
    (tmp_path / "requirements.txt").write_text(
        "blake3==1.0.12\ntqdm==4.67.1\ncertifi==2025.1.31\nnvidia-cublas-cu12==12.4.5\nmkl==2025.0\n"
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\n[[package]]\nname = "pynvml"\nversion = "12.0.0"\n'
    )
    (tmp_path / "pnpm-lock.yaml").write_text("packages:\n  hyperswarm@4.7.0:\n    resolution: {}\n")

    errs = check_lockfiles_for_banned_packages(tmp_path)
    joined = "\n".join(errs)
    for expected in ("@qvac/sdk", "tqdm", "certifi", "nvidia-cublas-cu12", "mkl", "pynvml", "hyperswarm"):
        assert expected in joined


def test_cyclonedx_16_sbom_validation_positive_and_negative() -> None:
    valid_sbom = generate_cyclonedx_sbom(
        [
            {
                "type": "library",
                "name": "blake3",
                "version": "1.0.12",
                "purl": "pkg:pypi/blake3@1.0.12",
                "licenses": [{"expression": "CC0-1.0 OR Apache-2.0"}],
            },
            {
                "type": "library",
                "name": "boost-system",
                "version": "1.86.0",
                "purl": "pkg:generic/boost-system@1.86.0",
                "licenses": [{"license": {"id": "BSL-1.0"}}],
            },
        ]
    )
    assert validate_cyclonedx_sbom(valid_sbom) == []

    # Wrong specVersion
    bad_ver = dict(valid_sbom, specVersion="1.5")
    assert validate_cyclonedx_sbom(bad_ver)

    # Disallowed licenses & banned packages inside SBOM
    for bad_comp in (
        {"name": "tqdm", "version": "4.67.0", "licenses": [{"expression": "MPL-2.0 AND MIT"}]},
        {"name": "certifi", "version": "2025.1.31", "licenses": [{"expression": "MPL-2.0"}]},
        {"name": "nvidia-cuda-runtime-cu12", "version": "12.4", "licenses": [{"expression": "Apache-2.0"}]},
        {"name": "copyleft-lib", "version": "1.0.0", "licenses": [{"expression": "GPL-3.0-only"}]},
        {"name": "busl-lib", "version": "1.0.0", "licenses": [{"expression": "BUSL-1.1"}]},
        {"name": "unlicensed-lib", "version": "1.0.0", "licenses": []},
    ):
        bad_sbom = generate_cyclonedx_sbom([bad_comp])
        assert validate_cyclonedx_sbom(bad_sbom), f"expected SBOM rejection for {bad_comp}"


def test_elf_dt_needed_and_covert_dlopen_fixture(tmp_path: Path) -> None:
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("C compiler not available")

    clean_c = tmp_path / "clean.c"
    clean_bin = tmp_path / "clean_bin"
    clean_c.write_text("#include <stdio.h>\nint main(void) { puts(\"ok\"); return 0; }\n")
    subprocess.run([cc, "-O1", str(clean_c), "-o", str(clean_bin)], check=True)
    assert scan_elf_binary(clean_bin) == []

    covert_c = tmp_path / "covert.c"
    covert_bin = tmp_path / "covert_bin"
    covert_c.write_text(
        "#include <dlfcn.h>\n"
        "int main(void) {\n"
        "  void *h = dlopen(\"libnvidia-ml.so.1\", RTLD_LAZY);\n"
        "  return h != 0;\n"
        "}\n"
    )
    subprocess.run([cc, "-O0", str(covert_c), "-ldl", "-o", str(covert_bin)], check=True)
    errs = scan_elf_binary(covert_bin)
    assert errs
    assert any("libnvidia-ml.so.1" in e for e in errs)


def test_runtime_loaded_modules_clean() -> None:
    assert check_runtime_loaded_modules() == []


def test_repo_passes_full_purity_gate_and_cli(tmp_path: Path) -> None:
    sbom_path = tmp_path / "repo-sbom.cdx.json"
    ok, errors, sbom = run_purity_gate(
        repo_root=REPO_ROOT,
        emit_sbom=sbom_path,
        check_sbom=sbom_path,
    )
    assert ok, f"Repository failed OL9 purity gate: {errors}"
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["specVersion"] == "1.6"
    assert sbom_path.exists()

    assert ck_cli_main(["spdx-check", "CC0-1.0 OR Apache-2.0"]) == 0
    assert ck_cli_main(["spdx-check", "MPL-2.0"]) == 2
    assert ck_cli_main(["purity", "--repo-root", str(REPO_ROOT)]) == 0
