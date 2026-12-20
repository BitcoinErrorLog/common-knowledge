#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Executable OL9 three-ring license, CycloneDX 1.6 SBOM, zero-pickle, and binary purity gate."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.metadata as importlib_metadata
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT_DEFAULT / "python", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from binary_scan import is_banned_native_lib, is_native_binary_bytes, scan_binary_artifact  # noqa: E402
from ck_core.constants import (  # noqa: E402
    BANNED_ARTIFACT_EXTENSIONS,
    BANNED_NATIVE_LIBRARY_PREFIXES,
    BANNED_PACKAGE_EXACT,
    BANNED_PACKAGE_PREFIXES,
    FIRST_PARTY_SPDX,
)
from ck_core.spdx import LicenseCategory, SpdxError, canonicalize_pep503, evaluate_spdx  # noqa: E402

UNTRACKED_PRUNE_DIRS = frozenset({".git", "target", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build"})
RING1_SPDX_EXTS = frozenset({".rs", ".py", ".pyi", ".mjs", ".js", ".ts", ".tsx", ".css", ".html", ".sh", ".bash", ".zsh", ".c", ".h", ".cc", ".cpp", ".hpp", ".yml", ".yaml"})
PY_SCAN_EXTS = frozenset({".py", ".pyi", ".pyx", ".pyw", ".pxd"})
SHELL_EXTS = frozenset({".sh", ".bash", ".zsh"})
NON_PY_CODE_EXTS = frozenset({".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".ts", ".tsx", ".js", ".mjs", ".cjs"})
BANNED_IMPORT_MODS = frozenset({"pickle", "_pickle", "cPickle", "dill", "shelve", "cloudpickle", "jsonpickle"})
BANNED_CALL_TARGETS = frozenset(
    {
        "joblib.load", "torch.load", "torch.jit.load", "torch.export.load", "torch.package.PackageImporter",
        "marshal.load", "marshal.loads", "pandas.read_pickle", "keras.models.load_model",
        "tf.keras.models.load_model", "tensorflow.keras.models.load_model", "mlflow.pyfunc.load_model",
        "yaml.unsafe_load", "yaml.full_load",
    }
)
BANNED_REFLECT_ATTRS = frozenset({"load", "loads", "Unpickler", "read_pickle", "unsafe_load", "full_load", "load_model"})
FFI_LOADERS = frozenset(
    {
        "ctypes.CDLL", "ctypes.PyDLL", "ctypes.WinDLL", "ctypes.OleDLL",
        "ctypes.cdll.LoadLibrary", "ctypes.windll.LoadLibrary", "ctypes.oledll.LoadLibrary",
        "ctypes.pydll.LoadLibrary", "ctypes.util.find_library",
    }
)
DYNAMIC_IMPORTERS = frozenset({"__import__", "builtins.__import__", "importlib.import_module"})
CYCLONEDX_TYPES = frozenset({"application", "framework", "library", "container", "platform", "operating-system", "device", "device-driver", "firmware", "file", "machine-learning-model", "data"})
PICKLE_MAGICS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"(dp0", b"ccopy_reg", b"cposix", b"cos\n", b"cnt\n")
CLASSIFIER_TO_SPDX = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: zlib/libpng License": "Zlib",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: PostgreSQL License": "PostgreSQL",
    "License :: OSI Approved :: Boost Software License 1.0 (BSL-1.0)": "BSL-1.0",
}
SPDX_LINE_RE = re.compile(r"^\s*(?:#|//|/\*|\*|<!--)?\s*SPDX-License-Identifier:\s*(.+)$")
SPDX_INLINE_RE = re.compile(r"`SPDX-License-Identifier:\s*([^`]+)`")
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
MULTILINE_DLOPEN_RE = re.compile(r"\b(?:dlopen|dlsym|dlmopen|LoadLibrary[AW]?|LoadLibraryEx[AW]?|libloading::Library::new)\s*\(([^;]{0,300})\)", re.DOTALL)
RUST_LINK_RE = re.compile(r"#\s*\[\s*link\s*\(([^]]{0,300})\)\s*\]", re.DOTALL)
JS_IMPORT_RE = re.compile(r"""(?:import\s+[\s\S]{0,160}?\s+from\s+|import\s*\(\s*|require\s*\(\s*)["']([^"']+)["']""", re.DOTALL)


def is_banned_package_name(name: str) -> bool:
    norm = canonicalize_pep503(name)
    return norm in BANNED_PACKAGE_EXACT or any(norm.startswith(p) for p in BANNED_PACKAGE_PREFIXES)


def _read_bytes_nofollow(path: Path, root: Path) -> bytes:
    cur, root_res = path, root.resolve()
    while True:
        if cur.is_symlink():
            raise OSError(f"symlink disallowed: {cur}")
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    if not path.resolve().is_relative_to(root_res):
        raise OSError(f"path escapes repository root: {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        with os.fdopen(fd, "rb") as fh:
            return fh.read()
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _iter_repo_files(repo_root: Path) -> tuple[list[Path], list[str]]:
    errors: list[str] = []
    seen: dict[str, Path] = {}
    root_res = repo_root.resolve()
    if (repo_root / ".git").exists() and shutil.which("git"):
        proc = subprocess.run(["git", "-C", str(repo_root), "ls-files", "-z"], capture_output=True, check=False)
        if proc.returncode == 0:
            for item in proc.stdout.split(b"\x00"):
                if not item:
                    continue
                rel = item.decode("utf-8", errors="surrogateescape")
                p = repo_root / rel
                if p.is_symlink():
                    errors.append(f"[symlink] tracked symlink disallowed: {rel}")
                elif p.exists() and p.is_file():
                    seen[rel] = p
    for root, dirs, files in os.walk(repo_root, followlinks=False):
        cur = Path(root)
        kept: list[str] = []
        for d in sorted(dirs):
            dp = cur / d
            if dp.is_symlink():
                if d not in UNTRACKED_PRUNE_DIRS:
                    errors.append(f"[symlink] symlink dir disallowed: {dp.relative_to(repo_root).as_posix()}")
            elif d not in UNTRACKED_PRUNE_DIRS and not d.endswith(".egg-info"):
                kept.append(d)
        dirs[:] = kept
        for fname in sorted(files):
            fp = cur / fname
            rel = fp.relative_to(repo_root).as_posix()
            if fp.is_symlink():
                errors.append(f"[symlink] symlink file disallowed: {rel}")
            elif not fp.resolve().is_relative_to(root_res):
                errors.append(f"[symlink] path escapes repo root: {rel}")
            else:
                seen.setdefault(rel, fp)
    return [seen[k] for k in sorted(seen)], errors


def _shebang_kind(raw: bytes) -> str | None:
    if not raw.startswith(b"#!"):
        return None
    first = raw.split(b"\n", 1)[0].decode("utf-8", errors="ignore").lower()
    return "python" if "python" in first else ("shell" if any(s in first for s in ("/sh", "bash", "zsh", "dash")) else None)


def _clean_spdx(raw: str) -> str:
    s = raw.strip()
    for trail in ("*/", "-->"):
        if s.endswith(trail):
            s = s[: -len(trail)].strip()
    return s


def check_ring1_headers(repo_root: Path, files: Sequence[Path] | None = None) -> list[str]:
    """Enforce exact full-line Ring 1 'Apache-2.0' SPDX headers and audit docs/plans/schemas."""
    errors: list[str] = []
    if files is None:
        files, sym_errs = _iter_repo_files(repo_root)
        errors.extend(sym_errs)
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            raw = _read_bytes_nofollow(path, repo_root)
        except OSError as exc:
            errors.append(f"[symlink] {rel}: {exc}")
            continue
        suffix = path.suffix.lower()
        sb = _shebang_kind(raw) if not suffix else None
        if rel.startswith(("docs/", "plans/", "schemas/")):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in SPDX_INLINE_RE.finditer(line):
                    if m.group(1).strip() != "Apache-2.0":
                        errors.append(f"[ring1-doc-spdx] {rel}:{lineno}: non-Apache-2.0 SPDX {m.group(1)!r}")
                st = line.lstrip()
                if st.startswith(("#", "//", "/*", "<!--", "SPDX-License-Identifier:")):
                    m2 = SPDX_LINE_RE.search(st)
                    if m2 and _clean_spdx(m2.group(1)) != "Apache-2.0":
                        errors.append(f"[ring1-doc-spdx] {rel}:{lineno}: non-Apache-2.0 SPDX header")
            continue
        if suffix not in RING1_SPDX_EXTS and sb is None:
            continue
        try:
            lines = raw.decode("utf-8").splitlines()
        except UnicodeDecodeError as exc:
            errors.append(f"[ring1-header] {rel}: invalid UTF-8 ({exc})")
            continue
        top, extra = [], 0
        for idx, line in enumerate(lines):
            if m := SPDX_LINE_RE.search(line):
                if idx < 10:
                    top.append(_clean_spdx(m.group(1)))
                elif not (rel.startswith("tests/") and ('"' in line or "'" in line)):
                    extra += 1
        if not top:
            errors.append(f"[ring1-header] {rel}: missing 'SPDX-License-Identifier: Apache-2.0'")
        elif len(top) > 1 or extra > 0:
            errors.append(f"[ring1-header] {rel}: multiple SPDX-License-Identifier headers found")
        elif top[0] not in FIRST_PARTY_SPDX:
            errors.append(f"[ring1-header] {rel}: exact 'Apache-2.0' required, got {top[0]!r}")
    return errors


def check_banned_artifact_files(repo_root: Path, files: Sequence[Path] | None = None) -> list[str]:
    """Reject banned extensions, pickle magic bytes, and ZIP/PyTorch archives containing .pkl/.pickle."""
    errors: list[str] = []
    if files is None:
        files, sym_errs = _iter_repo_files(repo_root)
        errors.extend(sym_errs)
    for path in files:
        rel, suffix = path.relative_to(repo_root).as_posix(), path.suffix.lower()
        if suffix in BANNED_ARTIFACT_EXTENSIONS:
            errors.append(f"[zero-pickle-file] {rel}: banned artifact extension {suffix!r}")
            continue
        if suffix in RING1_SPDX_EXTS or suffix in {".md", ".json", ".toml", ".txt", ".lock"}:
            continue
        try:
            raw = _read_bytes_nofollow(path, repo_root)
        except OSError as exc:
            errors.append(f"[zero-pickle-file] {rel}: {exc}")
            continue
        if any(raw.startswith(m) for m in PICKLE_MAGICS):
            errors.append(f"[zero-pickle-magic] {rel}: Python pickle magic header detected")
        elif raw.startswith(b"PK\x03\x04") or zipfile.is_zipfile(io.BytesIO(raw)):
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    pkls = [n for n in zf.namelist() if n.lower().endswith((".pkl", ".pickle"))]
                msg = f"ZIP/PyTorch archive contains pickle member(s): {pkls[:3]}" if pkls else "ZIP archive payload disallowed"
                errors.append(f"[zero-pickle-zip] {rel}: {msg}")
            except zipfile.BadZipFile:
                errors.append(f"[zero-pickle-zip] {rel}: malformed ZIP header disallowed")
    return errors


def _call_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = _call_chain(node.value)
        return f"{p}.{node.attr}" if p else node.attr
    return ""


def _resolve(name: str, aliases: dict[str, set[str]]) -> set[str]:
    if not name:
        return set()
    head, *tail = name.split(".")
    return {name} | {".".join([r, *tail]) if tail else r for r in aliases.get(head, {head})}


def _lit_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def scan_python_ast(source: str, filename: str = "<memory>", ban_eval_exec: bool = True) -> list[str]:
    """Scope-safe AST scanner for pickle/deserializers, dynamic imports, reflection, and FFI."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"[zero-pickle-ast] {filename}: syntax error ({exc})"]

    aliases: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                aliases.setdefault(a.asname or root, set()).add(a.name)
                if root in BANNED_IMPORT_MODS or a.name == "torch.package":
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned import {a.name!r}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod.split(".")[0] in BANNED_IMPORT_MODS or mod.startswith("torch.package"):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned import from {mod!r}")
            for a in node.names:
                if a.name == "*":
                    continue
                target = f"{mod}.{a.name}" if mod else a.name
                aliases.setdefault(a.asname or a.name, set()).add(target)
                if (not mod and a.name in BANNED_IMPORT_MODS) or target in BANNED_CALL_TARGETS:
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned import {target!r}")

    for node in ast.walk(tree):
        lhs_list = node.targets if isinstance(node, ast.Assign) else ([node.target] if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) else [])
        val = getattr(node, "value", None)
        if lhs_list and val is not None and (rhs := _call_chain(val)):
            res = _resolve(rhs, aliases)
            for lhs in lhs_list:
                if isinstance(lhs, ast.Name):
                    aliases.setdefault(lhs.id, set()).update(res)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        raw = _call_chain(node.func)
        res = _resolve(raw, aliases)
        has_kw = any(kw.arg is None for kw in node.keywords)
        has_star = any(isinstance(a, ast.Starred) for a in node.args)

        if ban_eval_exec and (res & {"eval", "exec", "builtins.eval", "builtins.exec"}):
            errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: eval/exec banned in Ring 1 Python")
        for hit in sorted(res & BANNED_CALL_TARGETS):
            errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned deserializer {hit!r}")

        if "yaml.load" in res:
            lkw = next((kw.value for kw in node.keywords if kw.arg == "Loader"), None)
            lres = _resolve(_call_chain(lkw), aliases) if lkw is not None else set()
            if has_kw or not (lres & {"yaml.SafeLoader", "yaml.CSafeLoader"}):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: yaml.load requires SafeLoader/CSafeLoader without **kwargs")

        if res & {"numpy.load", "np.load"}:
            if has_kw or has_star:
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: numpy.load with *args/**kwargs disallowed")
            if len(node.args) >= 3 and not (isinstance(node.args[2], ast.Constant) and node.args[2].value is False):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: numpy.load positional allow_pickle must be False")
            for kw in node.keywords:
                if kw.arg == "allow_pickle" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: numpy.load allow_pickle must be False")

        if any(t == "from_pretrained" or t.endswith(".from_pretrained") for t in res) and has_kw:
            errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: from_pretrained with **kwargs disallowed")
        for kw in node.keywords:
            if kw.arg == "trust_remote_code" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: trust_remote_code must be False")

        if res & DYNAMIC_IMPORTERS:
            arg0 = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            lit = _lit_str(arg0)
            if lit is None:
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: dynamic import with non-literal target banned")
            elif lit.split(".")[0] in (BANNED_IMPORT_MODS | {"marshal", "joblib", "torch"}):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: dynamic import of banned module {lit!r}")

        if res & {"getattr", "builtins.getattr", "operator.attrgetter"}:
            anodes = node.args if "attrgetter" in raw else node.args[1:2]
            for anode in anodes:
                lit = _lit_str(anode)
                if lit is None:
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: dynamic non-literal attribute reflection banned")
                elif lit in BANNED_REFLECT_ATTRS:
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: attribute reflection on banned deserializer {lit!r}")

        if (res & FFI_LOADERS) or any(t.endswith(".dlopen") for t in res):
            tnode = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            lit = _lit_str(tnode)
            is_find_lib = "ctypes.util.find_library" in res
            if has_kw or has_star or lit is None:
                errors.append(f"[ring3-dlopen] {filename}:{node.lineno}: dynamic/non-literal FFI library load banned")
            elif is_banned_native_lib(lit) or (is_find_lib and is_banned_native_lib(f"lib{lit}")):
                errors.append(f"[ring3-dlopen] {filename}:{node.lineno}: banned native library {lit!r} in FFI loader")
    return errors


def scan_non_python_source(source: str, filename: str) -> list[str]:
    errors: list[str] = []
    for m in MULTILINE_DLOPEN_RE.finditer(source):
        body = m.group(1).lower()
        errors.extend(f"[ring3-dlopen] {filename}: banned native library {p!r} in loader call" for p in BANNED_NATIVE_LIBRARY_PREFIXES if p in body)
    for m in RUST_LINK_RE.finditer(source):
        body = m.group(1).lower()
        errors.extend(f"[ring3-link] {filename}: banned #[link] native library {p!r}" for p in ("cuda", "cudart", "cublas", "cudnn", "nvidia-ml", "mkl", "nccl", "amdhip64") if p in body)
    for m in JS_IMPORT_RE.finditer(source):
        if is_banned_package_name(m.group(1)):
            errors.append(f"[ring2-banned-import] {filename}: banned JS/TS import {m.group(1)!r}")
    return errors


def check_source_purity(repo_root: Path, files: Sequence[Path]) -> list[str]:
    errors: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        try:
            raw = _read_bytes_nofollow(path, repo_root)
        except OSError:
            continue
        suffix = path.suffix.lower()
        sb = _shebang_kind(raw) if not suffix else None
        if suffix in PY_SCAN_EXTS or sb == "python":
            try:
                errors.extend(scan_python_ast(raw.decode("utf-8"), filename=rel, ban_eval_exec=not rel.startswith("tests/")))
            except UnicodeDecodeError:
                pass
        elif suffix in NON_PY_CODE_EXTS:
            try:
                errors.extend(scan_non_python_source(raw.decode("utf-8"), filename=rel))
            except UnicodeDecodeError:
                pass
        elif suffix in SHELL_EXTS or sb == "shell":
            low = raw.decode("utf-8", errors="ignore").lower()
            errors.extend(f"[ring3-shell] {rel}: banned native library {p!r}" for p in BANNED_NATIVE_LIBRARY_PREFIXES if p in low)
    return errors


def check_runtime_loaded_modules() -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    maps_path = Path("/proc/self/maps")
    if maps_path.exists():
        for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) == 6 and (m := parts[5].strip()) and not m.startswith("[") and m not in seen:
                seen.add(m)
                if is_banned_native_lib(m):
                    errors.append(f"[runtime-maps] banned native library mapped: {m}")
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if isinstance(f, str) and f.lower().endswith((".so", ".dylib", ".pyd")) and f not in seen:
            seen.add(f)
            if is_banned_native_lib(f):
                errors.append(f"[runtime-ext] banned native extension loaded: {f}")
    return errors


def load_and_validate_spdx_overrides(repo_root: Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], list[str]]:
    errors: list[str] = []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    ov_path = repo_root / "ci" / "spdx_overrides.json"
    if not ov_path.exists():
        return by_key, errors
    try:
        data = json.loads(_read_bytes_nofollow(ov_path, repo_root).decode("utf-8"))
        assert isinstance(data, dict) and isinstance(data.get("overrides"), list)
    except Exception as exc:
        return by_key, [f"[spdx-overrides] invalid ci/spdx_overrides.json: {exc}"]
    for idx, entry in enumerate(data["overrides"]):
        if not isinstance(entry, dict):
            errors.append(f"[spdx-overrides] overrides[{idx}] must be an object")
            continue
        eco, name, ver, spdx, sha = (str(entry.get(k, "")) for k in ("ecosystem", "name", "version", "spdx", "sha256"))
        eco = eco.lower()
        if eco not in {"pypi", "cargo", "npm"} or not name or not ver:
            errors.append(f"[spdx-overrides] overrides[{idx}]: missing/invalid ecosystem, name, or version")
        elif is_banned_package_name(name):
            errors.append(f"[spdx-overrides] overrides[{idx}]: cannot override banned package {name!r}")
        elif not HEX64_RE.match(sha):
            errors.append(f"[spdx-overrides] overrides[{idx}] ({name}=={ver}): sha256 must be 64 lowercase hex chars")
        else:
            try:
                evaluate_spdx(spdx, category="third_party_code")
                by_key[(eco, canonicalize_pep503(name), ver)] = entry
            except SpdxError as exc:
                errors.append(f"[spdx-overrides] overrides[{idx}] ({name}=={ver}): {exc}")
    return by_key, errors


def _build_verified_component(
    eco: str, name: str, ver: str, purl: str, raw_spdx: str | None,
    actual_hash: dict[str, str] | None, overrides: dict[tuple[str, str, str], dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    ov = overrides.get((eco, canonicalize_pep503(name), ver))
    if ov is not None:
        if actual_hash is None or actual_hash.get("alg") != "SHA-256" or ov["sha256"] != actual_hash.get("content"):
            return None, f"[spdx-overrides] {eco} {name}=={ver}: sha256 mismatch"
        spdx_expr = str(ov["spdx"])
    else:
        spdx_expr = raw_spdx
    if not spdx_expr:
        return None, f"[{eco}-dep] {name}=={ver}: missing SPDX license"
    try:
        chosen = evaluate_spdx(spdx_expr, category="third_party_code")
    except SpdxError as exc:
        return None, f"[{eco}-dep] {name}=={ver}: {exc}"
    comp: dict[str, Any] = {
        "type": "library", "name": name, "version": ver, "purl": purl,
        "licenses": [{"expression": spdx_expr}],
        "properties": [{"name": "ck:ol9:chosen_branch", "value": chosen}],
    }
    if actual_hash:
        comp["hashes"] = [actual_hash]
    return comp, None


def _python_dist_spdx(dist: importlib_metadata.Distribution) -> str | None:
    if (expr := (dist.metadata.get("License-Expression") or "").strip()):
        return expr
    raw_lic = (dist.metadata.get("License") or "").strip()
    if raw_lic and "\n" not in raw_lic and len(raw_lic) <= 96:
        try:
            evaluate_spdx(raw_lic, category="third_party_code")
            return raw_lic
        except SpdxError:
            pass
    mapped = list(dict.fromkeys(CLASSIFIER_TO_SPDX[c] for c in (dist.metadata.get_all("Classifier") or []) if c in CLASSIFIER_TO_SPDX))
    return " OR ".join(mapped) if mapped else (raw_lic or None)


def _req_name(s: str) -> str:
    return m.group(1) if (m := re.match(r"^\s*([A-Za-z0-9_.-]+)", s)) else s.strip()


def _req_extras(s: str) -> set[str]:
    m = re.match(r"^\s*[A-Za-z0-9_.-]+\s*\[([^\]]+)\]", s)
    return {canonicalize_pep503(x) for x in m.group(1).split(",") if x.strip()} if m else set()


def _collect_python_components(repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]], static_only: bool) -> tuple[list[dict[str, Any]], list[str]]:
    errors, components = [], []
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.exists():
        return components, errors
    try:
        data = tomllib.loads(_read_bytes_nofollow(pyproject, repo_root).decode("utf-8"))
    except Exception as exc:
        return components, [f"[pyproject] parse error: {exc}"]
    project = data.get("project", {})
    lic = project.get("license", {})
    lic_text = lic.get("text") if isinstance(lic, dict) else str(lic)
    if lic_text != "Apache-2.0":
        errors.append(f"[pyproject] project license must be 'Apache-2.0', got {lic_text!r}")

    reqs = list(project.get("dependencies", []))
    for grp in (project.get("optional-dependencies") or {}).values():
        reqs.extend(grp)
    queue = [(_req_name(r), _req_extras(r)) for r in reqs]
    visited: dict[str, set[str]] = {}
    emitted: set[str] = set()
    while queue:
        pkg_raw, extras = queue.pop(0)
        norm = canonicalize_pep503(pkg_raw)
        if is_banned_package_name(norm):
            errors.append(f"[python-dep] banned Ring 1/2 package: {pkg_raw!r}")
            continue
        if (prev := visited.get(norm)) is not None and extras.issubset(prev):
            continue
        visited[norm] = (prev or set()) | extras
        if static_only:
            continue
        try:
            dist = importlib_metadata.distribution(pkg_raw)
        except importlib_metadata.PackageNotFoundError:
            errors.append(f"[python-dep] declared dependency {pkg_raw!r} not installed (fail-closed)")
            continue
        if norm not in emitted:
            emitted.add(norm)
            rec_txt = dist.read_text("RECORD")
            h = {"alg": "SHA-256", "content": hashlib.sha256(rec_txt.encode("utf-8")).hexdigest()} if rec_txt else None
            comp, err = _build_verified_component("pypi", dist.metadata["Name"], dist.version, f"pkg:pypi/{norm}@{dist.version}", _python_dist_spdx(dist), h, overrides)
            if err:
                errors.append(err)
            elif comp:
                components.append(comp)
        for dep in dist.requires or []:
            try:
                from packaging.requirements import Requirement
                req_obj = Requirement(dep)
                if req_obj.marker is not None:
                    env_matches = req_obj.marker.evaluate({"extra": ""}) or any(
                        req_obj.marker.evaluate({"extra": ex}) for ex in extras
                    )
                    if not env_matches:
                        continue
                queue.append((req_obj.name, {canonicalize_pep503(x) for x in req_obj.extras}))
            except Exception:
                em = re.search(r"""extra\s*==\s*["']([^"']+)["']""", dep)
                if em and canonicalize_pep503(em.group(1)) not in extras:
                    continue
                if dn := _req_name(dep):
                    queue.append((dn, _req_extras(dep)))
    return components, errors


def _collect_cargo_components(repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]], static_only: bool) -> tuple[list[dict[str, Any]], list[str]]:
    errors, components = [], []
    cargo_toml = repo_root / "Cargo.toml"
    if not cargo_toml.exists():
        return components, errors
    checksums: dict[tuple[str, str], str] = {}
    if (lock := repo_root / "Cargo.lock").exists():
        try:
            for pkg in tomllib.loads(_read_bytes_nofollow(lock, repo_root).decode("utf-8")).get("package", []):
                if isinstance(pkg.get("name"), str) and isinstance(pkg.get("version"), str):
                    if is_banned_package_name(pkg["name"]):
                        errors.append(f"[cargo-lock] banned crate: {pkg['name']}=={pkg['version']}")
                    if isinstance(pkg.get("checksum"), str):
                        checksums[(canonicalize_pep503(pkg["name"]), pkg["version"])] = pkg["checksum"].lower()
        except Exception as exc:
            errors.append(f"[cargo-lock] parse error: {exc}")
    if static_only:
        return components, errors
    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        return components, ["[cargo-metadata] Cargo.toml present but 'cargo' unavailable (fail-closed)"]
    proc = subprocess.run([cargo_bin, "metadata", "--locked", "--format-version", "1", "--manifest-path", str(cargo_toml)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return components, [f"[cargo-metadata] cargo metadata --locked failed: {proc.stderr.strip()}"]
    meta = json.loads(proc.stdout)
    ws = set(meta.get("workspace_members", []))
    for pkg in meta.get("packages", []):
        name, ver, lic = pkg["name"], pkg["version"], (pkg.get("license") or "").strip()
        if pkg["id"] in ws:
            if lic != "Apache-2.0":
                errors.append(f"[cargo-ring1] workspace crate {name} license must be 'Apache-2.0', got {lic!r}")
            continue
        if is_banned_package_name(name):
            errors.append(f"[cargo-dep] banned crate: {name}=={ver}")
            continue
        csum = checksums.get((canonicalize_pep503(name), ver))
        h = {"alg": "SHA-256", "content": csum} if csum else None
        norm_lic = re.sub(r"\s*/\s*", " OR ", lic) if lic else None
        comp, err = _build_verified_component("cargo", name, ver, f"pkg:cargo/{name}@{ver}", norm_lic, h, overrides)
        if err:
            errors.append(err)
        elif comp:
            components.append(comp)
    return components, errors


def _parse_sri(integrity: str) -> dict[str, str] | None:
    if not isinstance(integrity, str) or "-" not in integrity:
        return None
    alg, b64 = integrity.split("-", 1)
    amap = {"sha256": "SHA-256", "sha384": "SHA-384", "sha512": "SHA-512"}
    if alg not in amap:
        return None
    try:
        return {"alg": amap[alg], "content": base64.b64decode(b64, validate=True).hex()}
    except Exception:
        return None


def check_lockfiles_and_node(repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    errors, node_components = [], []
    overrides = overrides or {}
    if (pj := repo_root / "package.json").exists():
        try:
            data = json.loads(_read_bytes_nofollow(pj, repo_root).decode("utf-8"))
            if data.get("license") != "Apache-2.0":
                errors.append(f"[package.json] root license must be 'Apache-2.0', got {data.get('license')!r}")
            for sec in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
                for dep in (data.get(sec) or {}):
                    if is_banned_package_name(dep):
                        errors.append(f"[package.json] banned package {dep!r} in {sec}")
        except Exception as exc:
            errors.append(f"[package.json] parse error: {exc}")

    if (pl := repo_root / "package-lock.json").exists():
        try:
            ldata = json.loads(_read_bytes_nofollow(pl, repo_root).decode("utf-8"))
            assert isinstance(ldata, dict) and isinstance(ldata.get("packages"), dict)
            for ppath, entry in ldata["packages"].items():
                if not ppath or not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or ppath.split("node_modules/")[-1])
                ver = str(entry.get("version") or "")
                if is_banned_package_name(name):
                    errors.append(f"[package-lock.json] banned package {name!r}")
                    continue
                sri = _parse_sri(str(entry.get("integrity", "")))
                if not sri:
                    errors.append(f"[package-lock.json] {name}@{ver}: missing or invalid integrity digest")
                    continue
                comp, err = _build_verified_component("npm", name, ver, f"pkg:npm/{name}@{ver}", str(entry.get("license") or "") or None, sri, overrides)
                if err:
                    errors.append(err)
                elif comp:
                    node_components.append(comp)
        except Exception as exc:
            errors.append(f"[package-lock.json] parse error: {exc}")

    for req_file in sorted(repo_root.glob("requirements*.txt")):
        try:
            for ln, line in enumerate(_read_bytes_nofollow(req_file, repo_root).decode("utf-8").splitlines(), 1):
                st = line.split("#", 1)[0].strip()
                if st and not st.startswith("-") and is_banned_package_name(pn := _req_name(st)):
                    errors.append(f"[{req_file.name}:{ln}] banned Ring 1/2 package {pn!r}")
        except Exception as exc:
            errors.append(f"[{req_file.name}] read error: {exc}")

    if (uv := repo_root / "uv.lock").exists():
        try:
            for pkg in tomllib.loads(_read_bytes_nofollow(uv, repo_root).decode("utf-8")).get("package", []):
                if is_banned_package_name(n := str(pkg.get("name", ""))):
                    errors.append(f"[uv.lock] banned Ring 1/2 package {n!r}")
        except Exception as exc:
            errors.append(f"[uv.lock] parse error: {exc}")

    if (pm := repo_root / "pnpm-lock.yaml").exists():
        try:
            txt = _read_bytes_nofollow(pm, repo_root).decode("utf-8")
            if "lockfileVersion" not in txt:
                raise ValueError("missing lockfileVersion")
            for m in re.finditer(r"^\s+['\"]?(@?[A-Za-z0-9_./-]+)@[0-9]", txt, re.MULTILINE):
                if is_banned_package_name(m.group(1)):
                    errors.append(f"[pnpm-lock.yaml] banned Ring 1/2 package {m.group(1)!r}")
        except Exception as exc:
            errors.append(f"[pnpm-lock.yaml] parse error: {exc}")
    return node_components, errors


def _validate_sbom_comp(comp: Any, label: str, cat: LicenseCategory, child_cat: LicenseCategory, errors: list[str], depth: int = 0) -> None:
    if depth > 32 or not isinstance(comp, dict):
        errors.append(f"[sbom] {label}: invalid component object or nesting depth")
        return
    if comp.get("type") not in CYCLONEDX_TYPES:
        errors.append(f"[sbom] {label}: invalid CycloneDX 1.6 component type {comp.get('type')!r}")
    name, ver = comp.get("name"), comp.get("version")
    if not isinstance(name, str) or not name.strip():
        errors.append(f"[sbom] {label}: missing non-empty 'name'")
        name = label
    if not isinstance(ver, str) or not ver.strip():
        errors.append(f"[sbom] {name}: missing non-empty 'version'")
    if is_banned_package_name(name):
        errors.append(f"[sbom] banned package in SBOM: {name}=={ver}")
    lics = comp.get("licenses")
    if not isinstance(lics, list) or not lics:
        errors.append(f"[sbom] {name}=={ver}: missing 'licenses'")
    else:
        for entry in lics:
            expr = None
            if isinstance(entry, dict):
                expr = entry.get("expression") if isinstance(entry.get("expression"), str) else (
                    entry["license"].get("id") if isinstance(entry.get("license"), dict) and isinstance(entry["license"].get("id"), str) else None
                )
            if not expr:
                errors.append(f"[sbom] {name}=={ver}: missing canonical SPDX id/expression")
                continue
            try:
                evaluate_spdx(expr, category=cat)
            except SpdxError as exc:
                errors.append(f"[sbom] {name}=={ver}: {exc}")
    if (nested := comp.get("components")) is not None:
        if not isinstance(nested, list):
            errors.append(f"[sbom] {name}: nested 'components' must be an array")
        else:
            for idx, ch in enumerate(nested):
                _validate_sbom_comp(ch, f"{label}.components[{idx}]", child_cat, child_cat, errors, depth + 1)


def validate_cyclonedx_sbom(sbom: dict[str, Any], category: LicenseCategory = "third_party_code", allow_empty_components: bool = False) -> list[str]:
    errors: list[str] = []
    if not isinstance(sbom, dict):
        return ["[sbom] root must be a JSON object"]
    if sbom.get("bomFormat") != "CycloneDX":
        errors.append(f"[sbom] bomFormat must be 'CycloneDX', got {sbom.get('bomFormat')!r}")
    if sbom.get("specVersion") != "1.6":
        errors.append(f"[sbom] specVersion must be '1.6', got {sbom.get('specVersion')!r}")
    if not isinstance(sbom.get("version"), int) or isinstance(sbom.get("version"), bool) or sbom["version"] < 1:
        errors.append(f"[sbom] 'version' must be integer >= 1, got {sbom.get('version')!r}")
    md = sbom.get("metadata")
    if not isinstance(md, dict) or not isinstance(md.get("component"), dict):
        errors.append("[sbom] missing or invalid 'metadata.component'")
    else:
        _validate_sbom_comp(md["component"], "metadata.component", "first_party", category, errors)
    comps = sbom.get("components")
    if not isinstance(comps, list):
        return errors + ["[sbom] 'components' must be an array"]
    if not comps and not allow_empty_components:
        errors.append("[sbom] 'components' must not be empty")
    for idx, comp in enumerate(comps):
        _validate_sbom_comp(comp, f"components[{idx}]", category, category, errors)
    return errors


def validate_dataset_record_licenses(licenses: Sequence[str], public_domain_provenance: str | None = None) -> list[str]:
    if not licenses:
        return ["[dataset-spdx] dataset must declare at least one SPDX license"]
    errors: list[str] = []
    for expr in licenses:
        try:
            evaluate_spdx(expr, category="dataset_and_base_weights", public_domain_provenance=public_domain_provenance)
        except SpdxError as exc:
            errors.append(f"[dataset-spdx] {exc}")
    return errors


def generate_cyclonedx_sbom(components: list[dict[str, Any]]) -> dict[str, Any]:
    scomps = sorted(components, key=lambda c: (str(c.get("purl", "")), str(c.get("name", "")), str(c.get("version", ""))))
    seed = hashlib.sha256(json.dumps(scomps, sort_keys=True, separators=(",", ":")).encode("utf-8")).digest()
    md: dict[str, Any] = {"component": {"type": "application", "name": "common-knowledge", "version": "0.1.0", "licenses": [{"expression": "Apache-2.0"}]}}
    if (sde := os.environ.get("SOURCE_DATE_EPOCH")) and sde.isdigit():
        md["timestamp"] = datetime.fromtimestamp(int(sde), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "$schema": "http://cyclonedx.org/schema/bom-1.6.schema.json",
        "bomFormat": "CycloneDX", "specVersion": "1.6",
        "serialNumber": f"urn:uuid:{uuid.UUID(bytes=seed[:16], version=4)}",
        "version": 1, "metadata": md, "components": scomps,
    }


def _discover_built_binaries(repo_root: Path) -> list[Path]:
    found: list[Path] = []
    for sub in ("target/debug", "target/release", "build", "dist"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for p in sorted(base.iterdir()):
            if p.is_file() and not p.is_symlink() and p.suffix not in {".d", ".rlib", ".rmeta", ".json"}:
                try:
                    if is_native_binary_bytes(p.read_bytes()[:4]):
                        found.append(p)
                except OSError:
                    pass
    return found


def run_purity_gate(
    repo_root: Path, static_only: bool = False, scan_binaries: bool = False,
    emit_sbom: Path | None = None, check_sbom: Path | None = None, scan_elfs: Sequence[Path] = (),
) -> tuple[bool, list[str], dict[str, Any]]:
    files, errors = _iter_repo_files(repo_root)
    overrides, ov_errs = load_and_validate_spdx_overrides(repo_root)
    errors.extend(ov_errs)
    errors.extend(check_ring1_headers(repo_root, files))
    errors.extend(check_banned_artifact_files(repo_root, files))
    errors.extend(check_source_purity(repo_root, files))
    errors.extend(check_runtime_loaded_modules())
    node_c, lock_errs = check_lockfiles_and_node(repo_root, overrides)
    py_c, py_errs = _collect_python_components(repo_root, overrides, static_only=static_only)
    cargo_c, cargo_errs = _collect_cargo_components(repo_root, overrides, static_only=static_only)
    errors.extend(lock_errs + py_errs + cargo_errs)
    sbom = generate_cyclonedx_sbom(py_c + cargo_c + node_c)
    errors.extend(validate_cyclonedx_sbom(sbom, category="third_party_code", allow_empty_components=static_only))

    targets = list(scan_elfs) + (_discover_built_binaries(repo_root) if (scan_binaries and not static_only) else [])
    for bp in targets:
        errors.extend(scan_binary_artifact(bp))
    if emit_sbom is not None and not errors:
        emit_sbom.parent.mkdir(parents=True, exist_ok=True)
        emit_sbom.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    if check_sbom is not None:
        try:
            errors.extend(validate_cyclonedx_sbom(json.loads(check_sbom.read_text(encoding="utf-8")), category="third_party_code"))
        except Exception as exc:
            errors.append(f"[sbom] failed to read {check_sbom}: {exc}")
    return (not errors), errors, sbom


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Common Knowledge OL9 license, SBOM, zero-pickle, and binary gate")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_DEFAULT))
    p.add_argument("--static-only", action="store_true")
    p.add_argument("--scan-binaries", action="store_true")
    p.add_argument("--scan-elf", "--scan-binary", dest="scan_elf", action="append", default=[])
    p.add_argument("--sbom-out", "--emit-sbom", dest="sbom_out", default=None)
    p.add_argument("--validate-sbom", "--check-sbom", dest="validate_sbom", default=None)
    a = p.parse_args(argv)
    ok, errors, sbom = run_purity_gate(
        repo_root=Path(a.repo_root).resolve(), static_only=a.static_only, scan_binaries=a.scan_binaries,
        emit_sbom=Path(a.sbom_out).resolve() if a.sbom_out else None,
        check_sbom=Path(a.validate_sbom).resolve() if a.validate_sbom else None,
        scan_elfs=[Path(x).resolve() for x in a.scan_elf],
    )
    if not ok:
        print(f"OL9 PURITY GATE FAILED ({len(errors)} violation(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"OL9 PURITY GATE PASSED: 0 violations, {len(sbom['components'])} Ring 2 component(s) verified in CycloneDX 1.6 SBOM.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
