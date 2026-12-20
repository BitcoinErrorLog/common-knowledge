#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Executable OL9 three-ring license, CycloneDX 1.6 SBOM, zero-pickle, and ELF purity gate."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
_PYTHON_SRC = _REPO_ROOT_DEFAULT / "python"
if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

from ck_core.constants import (  # noqa: E402
    BANNED_ARTIFACT_EXTENSIONS,
    BANNED_NATIVE_LIBRARY_PREFIXES,
    BANNED_PACKAGE_EXACT,
    BANNED_PACKAGE_PREFIXES,
    FIRST_PARTY_SPDX,
)
from ck_core.spdx import (  # noqa: E402
    LicenseCategory,
    SpdxError,
    validate_public_domain_provenance,
    validate_spdx_expression,
)

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "target",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)

FIRST_PARTY_SOURCE_EXTS: frozenset[str] = frozenset(
    {".rs", ".py", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".sh"}
)

NON_PYTHON_SOURCE_EXTS: frozenset[str] = frozenset(
    {".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".ts", ".tsx", ".js", ".mjs", ".cjs"}
)

BANNED_PICKLE_MODULES: frozenset[str] = frozenset(
    {"pickle", "_pickle", "cPickle", "dill", "shelve", "cloudpickle"}
)

SPDX_HEADER_RE = re.compile(r"SPDX-License-Identifier:\s*([A-Za-z0-9.+-]+(?:\s+(?:AND|OR|WITH)\s+[A-Za-z0-9.+-]+)*)")

CLASSIFIER_TO_SPDX: dict[str, str] = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: PostgreSQL License": "PostgreSQL",
    "License :: OSI Approved :: Boost Software License 1.0 (BSL-1.0)": "BSL-1.0",
}

NON_PY_DLOPEN_RE = re.compile(
    r"\b(dlopen|dlsym|dlmopen|LoadLibraryA|LoadLibraryW|LoadLibrary)\b"
)

NON_PY_BANNED_IMPORT_RE = re.compile(
    r"""(?:from\s+["']|require\(\s*["']|import\s+["'])(@qvac/|hyperswarm|hyperdrive|hyperblobs|corestore|hyperdht)"""
)


def is_banned_package_name(name: str) -> bool:
    norm = name.strip().lower().replace("_", "-")
    if norm in BANNED_PACKAGE_EXACT:
        return True
    return any(norm.startswith(prefix) for prefix in BANNED_PACKAGE_PREFIXES)


def is_banned_native_lib(lib_name: str) -> bool:
    base = Path(lib_name).name.lower()
    return any(base.startswith(prefix) for prefix in BANNED_NATIVE_LIBRARY_PREFIXES)


def _iter_repo_files(repo_root: Path) -> list[Path]:
    result: list[Path] = []
    for root, dirs, files in os.walk(repo_root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info"))
        for fname in sorted(files):
            result.append(Path(root) / fname)
    return result


def check_ring1_headers(repo_root: Path) -> list[str]:
    """Verify Ring 1 Apache-2.0 SPDX headers on every first-party source file."""
    errors: list[str] = []
    for path in _iter_repo_files(repo_root):
        if path.suffix.lower() not in FIRST_PARTY_SOURCE_EXTS:
            continue
        rel = path.relative_to(repo_root).as_posix()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()[:5]
        except (OSError, UnicodeDecodeError) as exc:
            errors.append(f"[ring1-header] {rel}: unreadable UTF-8 source ({exc})")
            continue
        header_text = "\n".join(lines)
        matches = SPDX_HEADER_RE.findall(header_text)
        if not matches:
            errors.append(
                f"[ring1-header] {rel}: missing 'SPDX-License-Identifier: Apache-2.0' in first 5 lines"
            )
            continue
        for spdx_id in matches:
            if spdx_id.strip() not in FIRST_PARTY_SPDX:
                errors.append(
                    f"[ring1-header] {rel}: vendored or non-Apache-2.0 SPDX header {spdx_id!r}"
                )
    return errors


def check_banned_artifact_files(repo_root: Path) -> list[str]:
    """Reject banned binary, pickle, and archive extensions anywhere in the repository."""
    errors: list[str] = []
    for path in _iter_repo_files(repo_root):
        if path.suffix.lower() in BANNED_ARTIFACT_EXTENSIONS:
            rel = path.relative_to(repo_root).as_posix()
            errors.append(
                f"[zero-pickle-file] {rel}: banned artifact extension {path.suffix.lower()!r}"
            )
    return errors


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _call_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _resolve_dotted(name: str, aliases: dict[str, str]) -> str:
    if not name:
        return ""
    parts = name.split(".")
    head = parts[0]
    if head in aliases:
        return ".".join([aliases[head], *parts[1:]])
    return name


def scan_python_ast(source: str, filename: str = "<memory>") -> list[str]:
    """Scan Python AST for banned pickle, torch.load, allow_pickle, trust_remote_code, and vendor CDLL calls."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"[zero-pickle-ast] {filename}: syntax error ({exc})"]

    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                local_name = alias.asname or root_mod
                aliases[local_name] = alias.name
                if root_mod in BANNED_PICKLE_MODULES:
                    errors.append(
                        f"[zero-pickle-ast] {filename}:{node.lineno}: banned import {alias.name!r}"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".")[0]
            if root_mod in BANNED_PICKLE_MODULES:
                errors.append(
                    f"[zero-pickle-ast] {filename}:{node.lineno}: banned import from {mod!r}"
                )
            for alias in node.names:
                if alias.name == "*":
                    continue
                local_name = alias.asname or alias.name
                full_target = f"{mod}.{alias.name}" if mod else alias.name
                aliases[local_name] = full_target
                if alias.name in BANNED_PICKLE_MODULES and not mod:
                    errors.append(
                        f"[zero-pickle-ast] {filename}:{node.lineno}: banned import {alias.name!r}"
                    )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        raw_name = _call_name(node.func)
        resolved = _resolve_dotted(raw_name, aliases)

        if resolved == "torch.load" or resolved.endswith(".torch.load"):
            errors.append(
                f"[zero-pickle-ast] {filename}:{node.lineno}: torch.load is banned in Ring 1 code (use safetensors)"
            )
        elif resolved == "joblib.load":
            errors.append(
                f"[zero-pickle-ast] {filename}:{node.lineno}: joblib.load is banned in Ring 1 code"
            )
        elif resolved in {"numpy.load", "np.load"}:
            for kw in node.keywords:
                if kw.arg == "allow_pickle":
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                        errors.append(
                            f"[zero-pickle-ast] {filename}:{node.lineno}: numpy.load allow_pickle must be False"
                        )
        elif resolved in {
            "ctypes.CDLL",
            "ctypes.cdll.LoadLibrary",
            "ctypes.WinDLL",
            "ctypes.OleDLL",
            "ctypes.PyDLL",
        }:
            for arg in node.args[:1]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if is_banned_native_lib(arg.value):
                        errors.append(
                            f"[ring3-dlopen] {filename}:{node.lineno}: banned native library {arg.value!r} in {resolved}"
                        )

        for kw in node.keywords:
            if kw.arg == "trust_remote_code":
                if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    errors.append(
                        f"[zero-pickle-ast] {filename}:{node.lineno}: trust_remote_code must be False"
                    )

    return errors


def scan_non_python_source(source: str, filename: str) -> list[str]:
    """Scan Rust/C/C++/JS/TS source files for Ring 3 native loader references or banned imports."""
    errors: list[str] = []
    for lineno, line in enumerate(source.splitlines(), 1):
        if NON_PY_DLOPEN_RE.search(line):
            for prefix in BANNED_NATIVE_LIBRARY_PREFIXES:
                if prefix in line.lower():
                    errors.append(
                        f"[ring3-dlopen] {filename}:{lineno}: banned native library reference {prefix!r} with dynamic loader"
                    )
        m = NON_PY_BANNED_IMPORT_RE.search(line)
        if m:
            errors.append(
                f"[ring2-banned-import] {filename}:{lineno}: banned import {m.group(1)!r}"
            )
    return errors


def check_source_purity(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for path in _iter_repo_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        suffix = path.suffix.lower()
        if suffix == ".py":
            text = path.read_text(encoding="utf-8")
            errors.extend(scan_python_ast(text, filename=rel))
        elif suffix in NON_PYTHON_SOURCE_EXTS:
            text = path.read_text(encoding="utf-8")
            errors.extend(scan_non_python_source(text, filename=rel))
    return errors


def _extract_ascii_strings(data: bytes, min_len: int = 5) -> list[str]:
    return [m.group(0).decode("ascii") for m in re.finditer(rb"[\x20-\x7e]{%d,}" % min_len, data)]


def scan_elf_binary(elf_path: Path) -> list[str]:
    """Inspect an ELF binary for banned DT_NEEDED libraries or dlopen/dlsym banned library strings."""
    errors: list[str] = []
    try:
        raw = elf_path.read_bytes()
    except OSError as exc:
        return [f"[elf-scan] {elf_path}: unable to read binary ({exc})"]
    if not raw.startswith(b"\x7fELF"):
        return [f"[elf-scan] {elf_path}: not a valid ELF binary"]

    needed_libs: list[str] = []
    has_dlopen_symbol = False
    readelf = shutil.which("readelf")
    if readelf is not None:
        dyn = subprocess.run(
            [readelf, "-d", str(elf_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in dyn.stdout.splitlines():
            m = re.search(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", line)
            if m:
                needed_libs.append(m.group(1))
        syms = subprocess.run(
            [readelf, "-Ws", str(elf_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        for sym in ("dlopen", "dlsym", "dlmopen"):
            if re.search(rf"\b{sym}(?:@|\b)", syms.stdout):
                has_dlopen_symbol = True

    for lib in needed_libs:
        if is_banned_native_lib(lib):
            errors.append(
                f"[elf-dt-needed] {elf_path}: banned DT_NEEDED shared library {lib!r}"
            )

    strings = _extract_ascii_strings(raw, min_len=5)
    if not has_dlopen_symbol:
        has_dlopen_symbol = any(s in {"dlopen", "dlsym", "dlmopen"} for s in strings)

    found_banned_strings: set[str] = set()
    for token in strings:
        low = token.lower()
        for prefix in BANNED_NATIVE_LIBRARY_PREFIXES:
            if prefix in low and (".so" in low or ".dll" in low or ".dylib" in low or low == prefix):
                found_banned_strings.add(token)

    for bad in sorted(found_banned_strings):
        if bad in needed_libs:
            continue
        loader_note = "with dlopen/dlsym symbol" if has_dlopen_symbol else "in binary string section"
        errors.append(
            f"[elf-dlopen] {elf_path}: banned native library reference {bad!r} ({loader_note})"
        )

    return errors


def check_runtime_loaded_modules() -> list[str]:
    """Audit /proc/self/maps on Linux for zero mapped Ring 3 proprietary GPU/MKL images."""
    maps_path = Path("/proc/self/maps")
    if not maps_path.exists():
        return []
    errors: list[str] = []
    seen: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        mapped = parts[5].strip()
        if not mapped or mapped.startswith("[") or mapped in seen:
            continue
        seen.add(mapped)
        if is_banned_native_lib(mapped):
            errors.append(f"[runtime-maps] banned native library mapped in process: {mapped}")
    return errors


def _load_spdx_overrides(repo_root: Path) -> dict[str, dict[str, Any]]:
    overrides_path = repo_root / "ci" / "spdx_overrides.json"
    if not overrides_path.exists():
        return {}
    data = json.loads(overrides_path.read_text(encoding="utf-8"))
    by_key: dict[str, dict[str, Any]] = {}
    for entry in data.get("overrides", []):
        key = f"{entry['name'].lower()}=={entry['version']}"
        by_key[key] = entry
    return by_key


def _resolve_python_dist_spdx(
    dist: importlib_metadata.Distribution,
    overrides: dict[str, dict[str, Any]],
) -> str | None:
    name = dist.metadata["Name"]
    ver = dist.version
    override_key = f"{name.lower()}=={ver}"
    if override_key in overrides:
        return str(overrides[override_key]["spdx"])

    lic_expr = dist.metadata.get("License-Expression")
    if lic_expr and lic_expr.strip():
        return lic_expr.strip()

    raw_lic = (dist.metadata.get("License") or "").strip()
    if raw_lic and "\n" not in raw_lic and len(raw_lic) <= 96:
        try:
            validate_spdx_expression(raw_lic, category="third_party_code")
            return raw_lic
        except SpdxError:
            pass

    classifiers = [
        c for c in (dist.metadata.get_all("Classifier") or []) if c.startswith("License ::")
    ]
    mapped: list[str] = []
    for cls in classifiers:
        if cls in CLASSIFIER_TO_SPDX:
            spdx_id = CLASSIFIER_TO_SPDX[cls]
            if spdx_id not in mapped:
                mapped.append(spdx_id)
    if mapped:
        return " OR ".join(mapped)
    return raw_lic or None


def _parse_req_name(req_str: str) -> str:
    m = re.match(r"^\s*([A-Za-z0-9_.-]+)", req_str)
    return m.group(1) if m else req_str.strip()


def _collect_python_components(
    repo_root: Path,
    overrides: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    components: list[dict[str, Any]] = []
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.exists():
        return components, errors

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = data.get("project", {})
    proj_lic = project.get("license", {})
    proj_lic_text = proj_lic.get("text") if isinstance(proj_lic, dict) else str(proj_lic)
    if proj_lic_text != "Apache-2.0":
        errors.append(f"[pyproject] project license must be 'Apache-2.0', got {proj_lic_text!r}")

    roots: list[str] = []
    for req in project.get("dependencies", []):
        roots.append(_parse_req_name(req))
    for group_reqs in project.get("optional-dependencies", {}).values():
        for req in group_reqs:
            roots.append(_parse_req_name(req))

    # BFS over installed transitive Python closure for declared dependencies.
    queue = list(roots)
    visited: set[str] = set()
    while queue:
        pkg_raw = queue.pop(0)
        pkg_norm = pkg_raw.lower().replace("_", "-")
        if pkg_norm in visited:
            continue
        visited.add(pkg_norm)

        if is_banned_package_name(pkg_norm):
            errors.append(f"[python-dep] banned Ring 1/2 package declared or pulled: {pkg_raw!r}")
            continue

        try:
            dist = importlib_metadata.distribution(pkg_raw)
        except importlib_metadata.PackageNotFoundError:
            # Skip optional dev packages if absent in minimal environment, fail on required deps.
            if pkg_raw in {_parse_req_name(r) for r in project.get("dependencies", [])}:
                errors.append(f"[python-dep] required dependency {pkg_raw!r} not installed for license audit")
            continue

        spdx_expr = _resolve_python_dist_spdx(dist, overrides)
        if not spdx_expr:
            errors.append(f"[python-dep] {dist.metadata['Name']}=={dist.version}: missing SPDX license")
            continue
        try:
            chosen = validate_spdx_expression(spdx_expr, category="third_party_code")
        except SpdxError as exc:
            errors.append(f"[python-dep] {dist.metadata['Name']}=={dist.version}: {exc}")
            continue

        components.append(
            {
                "type": "library",
                "name": dist.metadata["Name"],
                "version": dist.version,
                "purl": f"pkg:pypi/{dist.metadata['Name'].lower()}@{dist.version}",
                "licenses": [{"expression": spdx_expr}],
                "properties": [
                    {"name": "ck:ol9:ring", "value": "2"},
                    {"name": "ck:ol9:chosen_branch", "value": chosen},
                ],
            }
        )

        for dep in dist.requires or []:
            if "extra ==" in dep or "extra==" in dep:
                continue
            dep_name = _parse_req_name(dep)
            if dep_name and dep_name.lower().replace("_", "-") not in visited:
                queue.append(dep_name)

    return components, errors


def _collect_cargo_components(repo_root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    components: list[dict[str, Any]] = []
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.exists():
        return components, errors

    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        return components, errors

    proc = subprocess.run(
        [cargo_bin, "metadata", "--format-version", "1", "--manifest-path", str(cargo_toml)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        errors.append(f"[cargo-metadata] cargo metadata failed: {proc.stderr.strip()}")
        return components, errors

    meta = json.loads(proc.stdout)
    workspace_members = set(meta.get("workspace_members", []))
    for pkg in meta.get("packages", []):
        pkg_id = pkg["id"]
        name = pkg["name"]
        version = pkg["version"]
        lic = (pkg.get("license") or "").strip()

        if pkg_id in workspace_members:
            if lic != "Apache-2.0":
                errors.append(f"[cargo-ring1] workspace crate {name} license must be 'Apache-2.0', got {lic!r}")
            continue

        if is_banned_package_name(name):
            errors.append(f"[cargo-dep] banned crate in Cargo graph: {name}=={version}")
            continue

        # Normalize Cargo legacy "/" OR separator to standard SPDX " OR ".
        norm_lic = re.sub(r"\s*/\s*", " OR ", lic)
        try:
            chosen = validate_spdx_expression(norm_lic, category="third_party_code")
        except SpdxError as exc:
            errors.append(f"[cargo-dep] {name}=={version}: {exc}")
            continue

        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:cargo/{name}@{version}",
                "licenses": [{"expression": norm_lic}],
                "properties": [
                    {"name": "ck:ol9:ring", "value": "2"},
                    {"name": "ck:ol9:chosen_branch", "value": chosen},
                ],
            }
        )

    return components, errors


def check_lockfiles_for_banned_packages(repo_root: Path) -> list[str]:
    """Scan uv.lock, pnpm-lock.yaml, package.json, package-lock.json, and requirements*.txt."""
    errors: list[str] = []

    pkg_json = repo_root / "package.json"
    if pkg_json.exists():
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
        if data.get("license") != "Apache-2.0":
            errors.append(f"[package.json] root license must be 'Apache-2.0', got {data.get('license')!r}")
        for section in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
            for dep_name in (data.get(section) or {}):
                if is_banned_package_name(dep_name):
                    errors.append(f"[package.json] banned package {dep_name!r} in {section}")

    for req_file in sorted(repo_root.glob("requirements*.txt")):
        for lineno, line in enumerate(req_file.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.split("#", 1)[0].strip()
            if not stripped or stripped.startswith("-"):
                continue
            pkg_name = _parse_req_name(stripped)
            if is_banned_package_name(pkg_name):
                errors.append(
                    f"[{req_file.name}:{lineno}] banned Ring 1/2 package {pkg_name!r}"
                )

    uv_lock = repo_root / "uv.lock"
    if uv_lock.exists():
        uv_data = tomllib.loads(uv_lock.read_text(encoding="utf-8"))
        for pkg in uv_data.get("package", []):
            name = pkg.get("name", "")
            if is_banned_package_name(name):
                errors.append(f"[uv.lock] banned Ring 1/2 package {name!r}")

    pnpm_lock = repo_root / "pnpm-lock.yaml"
    if pnpm_lock.exists():
        text = pnpm_lock.read_text(encoding="utf-8")
        for m in re.finditer(r"^\s+['\"]?(@?[A-Za-z0-9_./-]+)@[0-9]", text, re.MULTILINE):
            dep_name = m.group(1)
            if is_banned_package_name(dep_name):
                errors.append(f"[pnpm-lock.yaml] banned Ring 1/2 package {dep_name!r}")

    return errors


def validate_cyclonedx_sbom(
    sbom: dict[str, Any],
    category: LicenseCategory = "third_party_code",
) -> list[str]:
    """Validate a CycloneDX 1.6 JSON SBOM against OL9 SPDX and banned-package rules."""
    errors: list[str] = []
    if not isinstance(sbom, dict):
        return ["[sbom] root document must be a JSON object"]
    if sbom.get("bomFormat") != "CycloneDX":
        errors.append(f"[sbom] bomFormat must be 'CycloneDX', got {sbom.get('bomFormat')!r}")
    if sbom.get("specVersion") != "1.6":
        errors.append(f"[sbom] specVersion must be '1.6', got {sbom.get('specVersion')!r}")

    metadata = sbom.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("[sbom] missing or invalid 'metadata' object")

    components = sbom.get("components")
    if not isinstance(components, list):
        errors.append("[sbom] 'components' must be a JSON array")
        return errors

    for idx, comp in enumerate(components):
        if not isinstance(comp, dict):
            errors.append(f"[sbom] components[{idx}] must be an object")
            continue
        name = str(comp.get("name") or f"components[{idx}]")
        version = str(comp.get("version") or "unknown")
        if is_banned_package_name(name):
            errors.append(f"[sbom] banned package in SBOM: {name}=={version}")
            continue
        licenses = comp.get("licenses")
        if not isinstance(licenses, list) or not licenses:
            errors.append(f"[sbom] {name}=={version}: missing required 'licenses' array")
            continue
        for lic_entry in licenses:
            if not isinstance(lic_entry, dict):
                errors.append(f"[sbom] {name}=={version}: license entry must be an object")
                continue
            expr: str | None = None
            if "expression" in lic_entry and isinstance(lic_entry["expression"], str):
                expr = lic_entry["expression"]
            elif "license" in lic_entry and isinstance(lic_entry["license"], dict):
                lic_obj = lic_entry["license"]
                if isinstance(lic_obj.get("id"), str):
                    expr = lic_obj["id"]
                else:
                    errors.append(
                        f"[sbom] {name}=={version}: license entry lacks canonical SPDX 'id' or 'expression'"
                    )
                    continue
            if not expr:
                errors.append(f"[sbom] {name}=={version}: empty license entry")
                continue
            try:
                validate_spdx_expression(expr, category=category)
            except SpdxError as exc:
                errors.append(f"[sbom] {name}=={version}: {exc}")

    return errors


def validate_dataset_record_licenses(
    licenses: Sequence[str],
    public_domain_provenance: str | None = None,
) -> list[str]:
    """Validate Ring 2B dataset/base-weight SPDX expressions and public-domain provenance."""
    errors: list[str] = []
    if not licenses:
        return ["[dataset-spdx] dataset must declare at least one SPDX license"]
    needs_pd = False
    for expr in licenses:
        try:
            chosen = validate_spdx_expression(expr, category="dataset_and_base_weights")
            if chosen in {"CC0-1.0", "PDM-1.0", "Unlicense"}:
                needs_pd = True
        except SpdxError as exc:
            errors.append(f"[dataset-spdx] {exc}")
    if needs_pd:
        if public_domain_provenance is None:
            errors.append(
                "[dataset-spdx] public_domain_provenance is required for CC0-1.0, PDM-1.0, or Unlicense"
            )
        else:
            try:
                validate_public_domain_provenance(public_domain_provenance)
            except SpdxError as exc:
                errors.append(f"[dataset-spdx] {exc}")
    return errors


def generate_cyclonedx_sbom(components: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a deterministic CycloneDX 1.6 JSON SBOM for Common Knowledge."""
    sorted_components = sorted(
        components,
        key=lambda c: (str(c.get("purl", "")), str(c.get("name", "")), str(c.get("version", ""))),
    )
    digest_seed = hashlib.sha256(
        json.dumps(sorted_components, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).digest()
    serial = f"urn:uuid:{uuid.UUID(bytes=digest_seed[:16], version=4)}"
    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.6",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "component": {
                "type": "application",
                "name": "common-knowledge",
                "version": "0.1.0",
                "licenses": [{"expression": "Apache-2.0"}],
            },
        },
        "components": sorted_components,
    }


def run_purity_gate(
    repo_root: Path,
    emit_sbom: Path | None = None,
    check_sbom: Path | None = None,
    scan_elfs: Sequence[Path] = (),
) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    overrides = _load_spdx_overrides(repo_root)

    errors.extend(check_ring1_headers(repo_root))
    errors.extend(check_banned_artifact_files(repo_root))
    errors.extend(check_source_purity(repo_root))
    errors.extend(check_lockfiles_for_banned_packages(repo_root))
    errors.extend(check_runtime_loaded_modules())

    py_components, py_errors = _collect_python_components(repo_root, overrides)
    errors.extend(py_errors)

    cargo_components, cargo_errors = _collect_cargo_components(repo_root)
    errors.extend(cargo_errors)

    all_components = py_components + cargo_components
    sbom = generate_cyclonedx_sbom(all_components)
    errors.extend(validate_cyclonedx_sbom(sbom, category="third_party_code"))

    if emit_sbom is not None:
        emit_sbom.parent.mkdir(parents=True, exist_ok=True)
        emit_sbom.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")

    if check_sbom is not None:
        try:
            ext_sbom = json.loads(check_sbom.read_text(encoding="utf-8"))
            errors.extend(validate_cyclonedx_sbom(ext_sbom, category="third_party_code"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"[sbom] failed to read {check_sbom}: {exc}")

    for elf in scan_elfs:
        errors.extend(scan_elf_binary(elf))

    return (len(errors) == 0), errors, sbom


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Common Knowledge OL9 three-ring license, CycloneDX 1.6 SBOM, zero-pickle, and ELF gate",
    )
    parser.add_argument(
        "--repo-root",
        default=str(_REPO_ROOT_DEFAULT),
        help="Repository root to audit",
    )
    parser.add_argument(
        "--emit-sbom",
        default=None,
        help="Write generated CycloneDX 1.6 JSON SBOM to path",
    )
    parser.add_argument(
        "--check-sbom",
        default=None,
        help="Validate an external CycloneDX 1.6 JSON SBOM file",
    )
    parser.add_argument(
        "--scan-elf",
        action="append",
        default=[],
        help="ELF binary path to audit for banned DT_NEEDED and dlopen references (repeatable)",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    emit_sbom = Path(args.emit_sbom).resolve() if args.emit_sbom else None
    check_sbom = Path(args.check_sbom).resolve() if args.check_sbom else None
    scan_elfs = [Path(p).resolve() for p in args.scan_elf]

    ok, errors, sbom = run_purity_gate(
        repo_root=repo_root,
        emit_sbom=emit_sbom,
        check_sbom=check_sbom,
        scan_elfs=scan_elfs,
    )
    if not ok:
        print(f"OL9 PURITY GATE FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"OL9 PURITY GATE PASSED: 0 violations, {len(sbom['components'])} Ring 2 component(s) verified in CycloneDX 1.6 SBOM."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
