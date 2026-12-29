#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Executable OL9 three-ring license, CycloneDX 1.6 SBOM, zero-pickle, and binary purity gate."""

from __future__ import annotations

import argparse, ast, base64, hashlib, io, json, os, pickletools, platform, re, shutil, subprocess, sys, tempfile, tokenize, tomllib, uuid, zipfile
import importlib.metadata as importlib_metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlparse

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT_DEFAULT / "python", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from binary_scan import is_banned_native_lib, is_native_binary_bytes, scan_binary_artifact  # noqa: E402
from ck_core.constants import (  # noqa: E402
    BANNED_ARTIFACT_EXTENSIONS, BANNED_NATIVE_LIBRARY_PREFIXES, BANNED_PACKAGE_EXACT,
    BANNED_PACKAGE_PREFIXES, FIRST_PARTY_SPDX, PUBLIC_DOMAIN_SPDX,
)
from ck_core.spdx import (  # noqa: E402
    CLASSIFIER_TO_SPDX, LicenseCategory, SpdxError, canonicalize_pep503, eval_pep508_requirement,
    evaluate_spdx, evaluate_spdx_no_denied_leaves, evaluate_spdx_with_leaves, resolve_python_dist_spdx,
)

UNTRACKED_PRUNE_DIRS = frozenset({".git", "target", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist", "build"})
RING1_SPDX_EXTS = frozenset({".rs", ".py", ".pyi", ".pyx", ".pxd", ".pyw", ".mjs", ".cjs", ".js", ".ts", ".tsx", ".css", ".html", ".sh", ".bash", ".zsh", ".c", ".h", ".cc", ".cpp", ".hpp", ".yml", ".yaml"})
PURE_TEXT_EXTS = RING1_SPDX_EXTS | {".md", ".lock"}
PY_SCAN_EXTS = frozenset({".py", ".pyi", ".pyx", ".pyw", ".pxd"})
SHELL_EXTS = frozenset({".sh", ".bash", ".zsh"})
NON_PY_CODE_EXTS = frozenset({".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".ts", ".tsx", ".js", ".mjs", ".cjs"})
BANNED_IMPORT_MODS = frozenset({"pickle", "_pickle", "cPickle", "dill", "shelve", "cloudpickle", "jsonpickle"})
BANNED_CALL_TARGETS = frozenset({
    "joblib.load", "torch.load", "torch.jit.load", "torch.export.load", "torch.package.PackageImporter",
    "marshal.load", "marshal.loads", "pandas.read_pickle", "keras.models.load_model",
    "tf.keras.models.load_model", "tensorflow.keras.models.load_model", "mlflow.pyfunc.load_model",
    "yaml.unsafe_load", "yaml.full_load",
})
BANNED_REFLECT_ATTRS = frozenset({"load", "loads", "Unpickler", "read_pickle", "unsafe_load", "full_load", "load_model"})
SENSITIVE_SUBSCRIPT_MODS = frozenset({"torch", "pandas", "numpy", "np", "yaml", "ctypes", "cffi", "keras", "builtins", "importlib", "pickle", "joblib", "marshal"})
SENSITIVE_SUBSCRIPT_KEYS = BANNED_REFLECT_ATTRS | {"CDLL", "PyDLL", "WinDLL", "OleDLL", "dlopen", "__import__", "import_module"}
FFI_LOADERS = frozenset({
    "ctypes.CDLL", "ctypes.PyDLL", "ctypes.WinDLL", "ctypes.OleDLL",
    "ctypes.cdll.LoadLibrary", "ctypes.windll.LoadLibrary", "ctypes.oledll.LoadLibrary",
    "ctypes.pydll.LoadLibrary", "ctypes.util.find_library",
})
DYNAMIC_IMPORTERS = frozenset({"__import__", "builtins.__import__", "importlib.import_module"})
CYCLONEDX_TYPES = frozenset({"application", "framework", "library", "container", "platform", "operating-system", "device", "device-driver", "firmware", "file", "machine-learning-model", "data"})
BINARY_PICKLE_MAGICS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")
DISGUISED_BIN_MAGICS = (b"\x7fELF", b"MZ", b"\x00asm", b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00", b"\x28\xb5\x2f\xfd")
DANGEROUS_PICKLE_OPS = frozenset({"GLOBAL", "STACK_GLOBAL", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX", "REDUCE", "BUILD"})
OVERRIDE_KEYS = frozenset({"ecosystem", "name", "version", "spdx", "sha256", "artifact_filename", "copying_commit", "reason"})
HASH_LEN_BY_ALG = {"SHA-256": 64, "SHA-384": 96, "SHA-512": 128}
SPDX_LINE_RE, SPDX_INLINE_RE = re.compile(r"^\s*(?:#|//|/\*|\*|<!--)?\s*SPDX-License-Identifier:\s*(.+)$"), re.compile(r"`SPDX-License-Identifier:\s*([^`]+)`")
HEX64_RE, HEX40_RE = re.compile(r"\A[0-9a-f]{64}\Z"), re.compile(r"\A[0-9a-f]{40}\Z")
UUID_URN_RE, ISO8601_Z_RE = re.compile(r"\Aurn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z"), re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
PURL_RE = re.compile(r"\Apkg:[a-z][a-z0-9.+-]*/(?:[^/@?#]+/)?[^/@?#]+@[^?#\s]+\Z")
MULTILINE_DLOPEN_RE = re.compile(r"\b(?:dlopen|dlsym|dlmopen|LoadLibrary[AW]?|LoadLibraryEx[AW]?|libloading::Library::new)\s*\(([^;]{0,300})\)", re.DOTALL)
RUST_LINK_RE = re.compile(r"#\s*\[\s*link\s*\(([^]]{0,300})\)\s*\]", re.DOTALL)
JS_IMPORT_RE = re.compile(r"""\b(?:(?:import|export)\s*(?:[^;"'\n]{0,160}?)\bfrom\s*|import\s*|import\s*\(\s*|require\s*\(\s*)["']([^"']+)["']""", re.DOTALL)
RFC2606_PLACEHOLDER_HOSTS = frozenset({"example.org", "example.com", "example.net"})
RFC2606_PLACEHOLDER_SUFFIXES = (".example.org", ".example.com", ".example.net", ".example", ".invalid", ".test")
# Immutable Ed25519-signed historical proof artifacts retained verbatim so offline signature verification stays intact.
HISTORICAL_SIGNED_PLACEHOLDER_EXEMPTIONS = frozenset({
    "proofs/exp1-150m-wan/checkpoint_manifest.json",
    "proofs/exp1-150m-wan/experiment_record.json",
    "proofs/exp1-150m-wan/release_record.json",
    "proofs/track-c-credible-exit/bound_c06_receipt.json",
    "proofs/track-c-credible-exit/track_c_bound_receipts.json",
})
LOCATOR_URL_KEYS = frozenset({"url", "torrent_manifest_uri", "endpoint_uri", "base_url", "mirror_base_url"})
LOCATOR_URL_LIST_KEYS = frozenset({"web_seeds", "https_mirrors"})


def _is_rfc2606_placeholder_url(raw: str) -> str | None:
    if not isinstance(raw, str) or "://" not in raw:
        return None
    host = (urlparse(raw.strip()).hostname or "").lower().rstrip(".")
    if not host:
        return None
    if host in RFC2606_PLACEHOLDER_HOSTS or any(host.endswith(suf) for suf in RFC2606_PLACEHOLDER_SUFFIXES):
        return host
    return None


def _scan_manifest_locator_placeholders(obj: Any, rel: str, path_prefix: str, errors: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            cur = f"{path_prefix}.{k}" if path_prefix else str(k)
            if k in LOCATOR_URL_KEYS and isinstance(v, str):
                bad = _is_rfc2606_placeholder_url(v)
                if bad is not None:
                    errors.append(f"[placeholder-locator] {rel}:{cur}: RFC 2606 placeholder host {bad!r} disallowed in manifest locator {v!r}")
            elif k in LOCATOR_URL_LIST_KEYS and isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, str):
                        bad = _is_rfc2606_placeholder_url(item)
                        if bad is not None:
                            errors.append(f"[placeholder-locator] {rel}:{cur}[{idx}]: RFC 2606 placeholder host {bad!r} disallowed in manifest locator {item!r}")
                    elif isinstance(item, (dict, list)):
                        _scan_manifest_locator_placeholders(item, rel, f"{cur}[{idx}]", errors)
            elif isinstance(v, (dict, list)):
                _scan_manifest_locator_placeholders(v, rel, cur, errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                _scan_manifest_locator_placeholders(item, rel, f"{path_prefix}[{idx}]", errors)


def check_manifest_placeholder_locators(repo_root: Path, files: Sequence[Path] | None = None) -> list[str]:
    """Reject RFC 2606 placeholder locator URLs in newly created Common Knowledge JSON manifests."""
    errors: list[str] = []
    if files is None:
        files, sym_errs = _iter_repo_files(repo_root)
        errors.extend(sym_errs)
    for path in files:
        if path.suffix.lower() != ".json":
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel.startswith(("tests/", "vectors/")) or rel in HISTORICAL_SIGNED_PLACEHOLDER_EXEMPTIONS:
            continue
        try:
            raw = _read_bytes_nofollow(path, repo_root)
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        sv = doc.get("schema_version")
        if isinstance(sv, str) and sv.startswith("common-knowledge."):
            _scan_manifest_locator_placeholders(doc, rel, "", errors)
    return errors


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
        fh = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    with fh:
        return fh.read()


def _iter_repo_files(repo_root: Path) -> tuple[list[Path], list[str]]:
    errors, seen, root_res = [], {}, repo_root.resolve()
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
        cur, kept = Path(root), []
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
    """Enforce exact Ring 1 'Apache-2.0' SPDX headers on all code, config, docs, and plans."""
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
        is_doc_md = (rel.startswith(("docs/", "plans/")) and suffix == ".md") or rel in {"README.md", "THIRD_PARTY_NOTICES.md"}

        if is_doc_md or rel.startswith(("docs/", "plans/", "schemas/")):
            try:
                lines = raw.decode("utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            has_doc_spdx = False
            for idx, line in enumerate(lines):
                for m in SPDX_INLINE_RE.finditer(line):
                    if m.group(1).strip() != "Apache-2.0":
                        errors.append(f"[ring1-doc-spdx] {rel}:{idx + 1}: non-Apache-2.0 SPDX {m.group(1)!r}")
                if m2 := SPDX_LINE_RE.search(line):
                    val = _clean_spdx(m2.group(1))
                    if val != "Apache-2.0":
                        errors.append(f"[ring1-doc-spdx] {rel}:{idx + 1}: non-Apache-2.0 SPDX header {val!r}")
                    elif idx < 60:
                        has_doc_spdx = True
            if is_doc_md and not has_doc_spdx:
                errors.append(f"[ring1-doc-spdx] {rel}: missing 'SPDX-License-Identifier: Apache-2.0' header in first 60 lines")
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


def _has_ascii_pickle_ops(raw: bytes) -> bool:
    if not raw:
        return False
    try:
        ops = []
        for idx, (op, _, _) in enumerate(pickletools.genops(io.BytesIO(raw[:4096]))):
            if idx >= 512:
                return bool(DANGEROUS_PICKLE_OPS & set(ops))
            ops.append(op.name)
            if op.name == "STOP":
                return len(ops) >= 2
    except Exception:
        return False
    return False


def check_banned_artifact_files(repo_root: Path, files: Sequence[Path] | None = None) -> list[str]:
    """Reject banned extensions, pickle/ASCII-pickle magic, ZIP/PyTorch polyglots, and disguised binaries."""
    errors: list[str] = []
    if files is None:
        files, sym_errs = _iter_repo_files(repo_root)
        errors.extend(sym_errs)
    for path in files:
        rel, suffix = path.relative_to(repo_root).as_posix(), path.suffix.lower()
        if suffix in BANNED_ARTIFACT_EXTENSIONS:
            errors.append(f"[zero-pickle-file] {rel}: banned artifact extension {suffix!r}")
            continue
        if suffix in PURE_TEXT_EXTS or rel in {"LICENSE", "NOTICE", ".gitignore"}:
            continue
        try:
            raw = _read_bytes_nofollow(path, repo_root)
        except OSError as exc:
            errors.append(f"[zero-pickle-file] {rel}: {exc}")
            continue
        if any(raw.startswith(m) for m in BINARY_PICKLE_MAGICS):
            errors.append(f"[zero-pickle-magic] {rel}: binary Python pickle header detected")
        elif raw.startswith(b"PK\x03\x04") or b"PK\x05\x06" in raw[max(0, len(raw) - 65_557) :] or zipfile.is_zipfile(io.BytesIO(raw)):
            try:
                with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                    pkls = [n for n in zf.namelist() if n.lower().endswith((".pkl", ".pickle"))]
                msg = f"ZIP/PyTorch archive contains pickle member(s): {pkls[:3]}" if pkls else "ZIP archive/polyglot disallowed"
                errors.append(f"[zero-pickle-zip] {rel}: {msg}")
            except zipfile.BadZipFile:
                errors.append(f"[zero-pickle-zip] {rel}: ZIP/EOCD polyglot marker disallowed")
        elif suffix not in {".json", ".jsonl", ".toml", ".txt"}:
            if any(raw.startswith(m) for m in DISGUISED_BIN_MAGICS):
                errors.append(f"[zero-pickle-magic] {rel}: disguised native executable/archive header")
            elif _has_ascii_pickle_ops(raw):
                errors.append(f"[zero-pickle-magic] {rel}: ASCII protocol-0/1 pickle payload detected")
    return errors


def _call_chain(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = _call_chain(node.value)
        return f"{p}.{node.attr}" if p else node.attr
    if isinstance(node, ast.Call):
        return _call_chain(node.func)
    return ""


def _resolve(name: str, aliases: dict[str, set[str]]) -> set[str]:
    if not name:
        return set()
    head, *tail = name.split(".")
    return {name} | {".".join([r, *tail]) if tail else r for r in aliases.get(head, {head})}


def _lit_str(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _bind_assign(lhs: ast.AST, rhs: ast.AST, aliases: dict[str, set[str]]) -> None:
    if isinstance(lhs, ast.Name):
        if chain := _call_chain(rhs):
            aliases.setdefault(lhs.id, set()).update(_resolve(chain, aliases))
    elif isinstance(lhs, (ast.Tuple, ast.List)) and isinstance(rhs, (ast.Tuple, ast.List)) and len(lhs.elts) == len(rhs.elts):
        for l_el, r_el in zip(lhs.elts, rhs.elts):
            _bind_assign(l_el, r_el, aliases)


def _is_sensitive_mapping(expr: ast.AST, env: dict[str, set[str]]) -> bool:
    val_res = _resolve(_call_chain(expr), env)
    if any(t.endswith(".__dict__") and t.split(".")[0] in SENSITIVE_SUBSCRIPT_MODS for t in val_res):
        return True
    if isinstance(expr, ast.Call) and (_resolve(_call_chain(expr.func), env) & {"vars", "builtins.vars"}) and expr.args:
        return any(t.split(".")[0] in SENSITIVE_SUBSCRIPT_MODS for t in _resolve(_call_chain(expr.args[0]), env))
    return False


def scan_python_ast(source: str, filename: str = "<memory>", ban_eval_exec: bool = True) -> list[str]:
    """Lexical-scope AST scanner for pickle/deserializers, subscript reflection, dynamic imports, and FFI."""
    errors: list[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return [f"[zero-pickle-ast] {filename}: syntax error ({exc})"]

    def _visit(node: ast.AST, env: dict[str, set[str]]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            child_env = {k: set(v) for k, v in env.items()}
            for child in ast.iter_child_nodes(node):
                _visit(child, child_env)
            return

        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                env.setdefault(a.asname or root, set()).add(a.name)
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
                env.setdefault(a.asname or a.name, set()).add(target)
                if (not mod and a.name in BANNED_IMPORT_MODS) or target in BANNED_CALL_TARGETS:
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned import {target!r}")
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _bind_assign(t, node.value, env)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            _bind_assign(node.target, node.value, env)

        if isinstance(node, ast.Subscript) and _is_sensitive_mapping(node.value, env):
            key_lit = _lit_str(node.slice)
            if key_lit is None or key_lit in SENSITIVE_SUBSCRIPT_KEYS:
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: reflective dict/vars subscript on sensitive module")

        if isinstance(node, ast.Call):
            raw = _call_chain(node.func)
            res = _resolve(raw, env)
            has_kw = any(kw.arg is None for kw in node.keywords)
            has_star = any(isinstance(a, ast.Starred) for a in node.args)

            if isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "pop", "setdefault"} and _is_sensitive_mapping(node.func.value, env):
                knode = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "key"), None)
                klit = _lit_str(knode)
                if has_star or has_kw or klit is None or klit in SENSITIVE_SUBSCRIPT_KEYS:
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: reflective dict/vars.{node.func.attr} on sensitive module")

            if ban_eval_exec and (res & {"eval", "exec", "builtins.eval", "builtins.exec"}):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: eval/exec banned in Ring 1 Python")
            for hit in sorted(res & BANNED_CALL_TARGETS):
                errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned deserializer {hit!r}")

            if "yaml.load" in res:
                lkw = next((kw.value for kw in node.keywords if kw.arg == "Loader"), None)
                lres = _resolve(_call_chain(lkw), env) if lkw is not None else set()
                if has_kw or not (lres & {"yaml.SafeLoader", "yaml.CSafeLoader"}):
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: yaml.load requires SafeLoader/CSafeLoader")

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
                if lit is None or lit.split(".")[0] in (BANNED_IMPORT_MODS | {"marshal", "joblib", "torch"}):
                    errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: banned or dynamic import {lit!r}")

            if res & {"getattr", "builtins.getattr", "operator.attrgetter"}:
                anodes = node.args if "attrgetter" in raw else node.args[1:2]
                tgt_res = _resolve(_call_chain(node.args[0]), env) if ("attrgetter" not in raw and node.args) else set()
                safe_json_getattr = tgt_res == {"json"}
                for anode in anodes:
                    lit = _lit_str(anode)
                    if lit is None:
                        errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: dynamic non-literal attribute reflection banned")
                    elif lit in BANNED_REFLECT_ATTRS and not safe_json_getattr:
                        errors.append(f"[zero-pickle-ast] {filename}:{node.lineno}: attribute reflection on banned deserializer {lit!r}")

            if (res & FFI_LOADERS) or any(t == "dlopen" or t.endswith(".dlopen") for t in res):
                tnode = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
                lit = _lit_str(tnode)
                is_find = "ctypes.util.find_library" in res
                if has_kw or has_star or lit is None:
                    errors.append(f"[ring3-dlopen] {filename}:{node.lineno}: dynamic/non-literal FFI library load banned")
                elif is_banned_native_lib(lit) or (is_find and is_banned_native_lib(f"lib{lit}")):
                    errors.append(f"[ring3-dlopen] {filename}:{node.lineno}: banned native library {lit!r} in FFI loader")

        for child in ast.iter_child_nodes(node):
            _visit(child, env)

    _visit(tree, {})
    return errors


def _collapse_native_strings(body: str) -> str:
    # Collapse C/Win32 adjacent literals (`"lib" "cuda.so.1"`, `L"nvml" L".dll"`) and Rust `concat!("a", "b")`.
    s = re.sub(r'"\s*(?:L|u8|u|U)?"', "", body)
    s = re.sub(r'concat!\s*\(([^)]{0,200})\)', lambda m: "".join(re.findall(r'"([^"]*)"', m.group(1))), s)
    return s.lower()


def scan_non_python_source(source: str, filename: str) -> list[str]:
    errors: list[str] = []
    for m in MULTILINE_DLOPEN_RE.finditer(source):
        body = _collapse_native_strings(m.group(1))
        errors.extend(f"[ring3-dlopen] {filename}: banned native library {p!r} in loader call" for p in BANNED_NATIVE_LIBRARY_PREFIXES if p in body)
    for m in RUST_LINK_RE.finditer(source):
        body = _collapse_native_strings(m.group(1))
        errors.extend(f"[ring3-link] {filename}: banned #[link] native library {p!r}" for p in ("cuda", "cudart", "cublas", "cudnn", "nvidia-ml", "mkl", "nccl", "amdhip64") if p in body)
    js_src = re.sub(r"/\*[\s\S]*?\*/", " ", source)
    for m in JS_IMPORT_RE.finditer(js_src):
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
                enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
                text = raw.decode(enc)
            except (SyntaxError, LookupError, UnicodeDecodeError) as exc:
                errors.append(f"[source-decode] {rel}: failed to decode Python source ({exc})")
                continue
            errors.extend(scan_python_ast(text, filename=rel, ban_eval_exec=not rel.startswith("tests/")))
        elif suffix in NON_PY_CODE_EXTS:
            try:
                errors.extend(scan_non_python_source(raw.decode("utf-8"), filename=rel))
            except UnicodeDecodeError as exc:
                errors.append(f"[source-decode] {rel}: invalid UTF-8 source ({exc})")
        elif suffix in SHELL_EXTS or sb == "shell":
            low = raw.decode("utf-8", errors="ignore").lower()
            errors.extend(f"[ring3-shell] {rel}: banned native library {p!r}" for p in BANNED_NATIVE_LIBRARY_PREFIXES if p in low)
    return errors


def check_runtime_loaded_modules() -> list[str]:
    errors, seen = [], set()
    if (maps_path := Path("/proc/self/maps")).exists():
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


def _strict_json_loads(text: str) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=_no_dups)


def load_and_validate_spdx_overrides(repo_root: Path) -> tuple[dict[tuple[str, str, str], dict[str, Any]], list[str]]:
    errors, by_key = [], {}
    ov_path = repo_root / "ci" / "spdx_overrides.json"
    if not ov_path.exists():
        return by_key, errors
    try:
        data = _strict_json_loads(_read_bytes_nofollow(ov_path, repo_root).decode("utf-8"))
        assert isinstance(data, dict) and isinstance(data.get("overrides"), list)
    except Exception as exc:
        return by_key, [f"[spdx-overrides] invalid ci/spdx_overrides.json: {exc}"]
    for idx, entry in enumerate(data["overrides"]):
        if not isinstance(entry, dict) or set(entry.keys()) != OVERRIDE_KEYS:
            errors.append(f"[spdx-overrides] overrides[{idx}] must have exact keys {sorted(OVERRIDE_KEYS)}")
            continue
        eco, name, ver, spdx, sha, fname, commit = (str(entry[k]) for k in ("ecosystem", "name", "version", "spdx", "sha256", "artifact_filename", "copying_commit"))
        eco = eco.lower()
        key = (eco, canonicalize_pep503(name), ver)
        if eco not in {"pypi", "cargo", "npm"} or not name or not ver or not fname:
            errors.append(f"[spdx-overrides] overrides[{idx}]: invalid ecosystem/name/version/artifact_filename")
        elif is_banned_package_name(name):
            errors.append(f"[spdx-overrides] overrides[{idx}]: cannot override banned package {name!r}")
        elif not HEX64_RE.match(sha) or not HEX40_RE.match(commit):
            errors.append(f"[spdx-overrides] overrides[{idx}] ({name}=={ver}): invalid sha256 or copying_commit")
        elif key in by_key:
            errors.append(f"[spdx-overrides] overrides[{idx}]: duplicate override key {key}")
        else:
            try:
                evaluate_spdx_no_denied_leaves(spdx, category="third_party_code")
                by_key[key] = entry
            except SpdxError as exc:
                errors.append(f"[spdx-overrides] overrides[{idx}] ({name}=={ver}): {exc}")
    return by_key, errors


def _verify_override_archive(ov: dict[str, Any], artifact_dir: Path | None) -> str | None:
    if artifact_dir is None:
        return f"[spdx-overrides] {ov['ecosystem']} {ov['name']}=={ov['version']}: --artifact-dir required to verify archive bytes"
    apath = artifact_dir / str(ov["artifact_filename"])
    if not apath.is_file() or apath.is_symlink():
        return f"[spdx-overrides] {ov['name']}=={ov['version']}: artifact archive not found at {apath}"
    actual = hashlib.sha256(apath.read_bytes()).hexdigest()
    if actual != ov["sha256"]:
        return f"[spdx-overrides] {ov['name']}=={ov['version']}: archive sha256 mismatch"
    return None


def _build_verified_component(
    eco: str, name: str, ver: str, purl: str, raw_spdx: str | None,
    actual_hash: dict[str, str] | None, overrides: dict[tuple[str, str, str], dict[str, Any]],
    artifact_dir: Path | None = None, lock_hash_is_archive: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    ov = overrides.get((eco, canonicalize_pep503(name), ver))
    if ov is not None:
        if err := _verify_override_archive(ov, artifact_dir):
            return None, err
        if lock_hash_is_archive and actual_hash and actual_hash.get("alg") == "SHA-256" and actual_hash.get("content") != ov["sha256"]:
            return None, f"[spdx-overrides] {name}=={ver}: lockfile sha256 disagrees with override archive"
        spdx_expr = str(ov["spdx"])
        actual_hash = {"alg": "SHA-256", "content": str(ov["sha256"])}
    else:
        spdx_expr = raw_spdx
    if not spdx_expr:
        return None, f"[{eco}-dep] {name}=={ver}: missing SPDX license"
    if not actual_hash:
        return None, f"[{eco}-dep] {name}=={ver}: missing cryptographic digest for SBOM"
    try:
        chosen, _ = evaluate_spdx_no_denied_leaves(spdx_expr, category="third_party_code")
    except SpdxError as exc:
        return None, f"[{eco}-dep] {name}=={ver}: {exc}"
    return {
        "type": "library", "name": name, "version": ver, "purl": purl,
        "licenses": [{"expression": spdx_expr}], "hashes": [actual_hash],
        "properties": [{"name": "ck:ol9:chosen_branch", "value": chosen}],
    }, None


def _dist_payload_sha256(dist: importlib_metadata.Distribution) -> str | None:
    """Hash actual installed file payload bytes (sorted relative paths, excluding RECORD)."""
    files = list(dist.files or [])
    if not files:
        return None
    h = hashlib.sha256()
    hashed = 0
    for f in sorted(files, key=lambda p: p.as_posix()):
        if f.name == "RECORD":
            continue
        loc = Path(str(dist.locate_file(f)))
        if loc.is_file() and not loc.is_symlink():
            h.update(f.as_posix().encode("utf-8") + b"\x00")
            h.update(loc.read_bytes())
            hashed += 1
    return h.hexdigest() if hashed else None


def _python_dist_spdx(dist: importlib_metadata.Distribution) -> str | None:
    try:
        return resolve_python_dist_spdx(dist, str(dist.metadata.get("Name") or "<unknown>"))
    except SpdxError:
        return None


def _req_name(s: str) -> str:
    return m.group(1) if (m := re.match(r"^\s*([A-Za-z0-9_.-]+)", s)) else s.strip()


def _req_extras(s: str) -> set[str]:
    m = re.match(r"^\s*[A-Za-z0-9_.-]+\s*\[([^\]]+)\]", s)
    return {canonicalize_pep503(x) for x in m.group(1).split(",") if x.strip()} if m else set()


def _eval_dep_marker(dep: str, extras: set[str]) -> tuple[bool, str, set[str]]:
    return eval_pep508_requirement(dep, extras)


def _collect_python_components(
    repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]],
    static_only: bool, artifact_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[Path]]:
    errors, components, ext_bins = [], [], []
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.exists():
        return components, errors, ext_bins
    try:
        data = tomllib.loads(_read_bytes_nofollow(pyproject, repo_root).decode("utf-8"))
    except Exception as exc:
        return components, [f"[pyproject] parse error: {exc}"], ext_bins
    project = data.get("project", {})
    lic = project.get("license", {})
    if (lic.get("text") if isinstance(lic, dict) else str(lic)) != "Apache-2.0":
        errors.append("[pyproject] project license must be 'Apache-2.0'")

    root_name = canonicalize_pep503(str(project.get("name") or ""))
    queue: list[tuple[str, set[str], set[str]]] = []
    for r in project.get("dependencies", []):
        ok, dn, dex = _eval_dep_marker(r, _req_extras(r))
        if ok and dn:
            queue.append((dn, dex, set()))
    for grp_name, grp in (project.get("optional-dependencies") or {}).items():
        gnorm = canonicalize_pep503(grp_name)
        for r in grp:
            ok, dn, dex = _eval_dep_marker(r, {gnorm} | _req_extras(r))
            if ok and dn:
                queue.append((dn, (dex | {gnorm}) if canonicalize_pep503(dn) == root_name else dex, {gnorm}))

    visited, emitted = {}, set()
    while queue:
        pkg_raw, extras, grp_extras = queue.pop(0)
        norm = canonicalize_pep503(pkg_raw)
        if is_banned_package_name(norm):
            errors.append(f"[python-dep] banned Ring 1/2 package: {pkg_raw!r}")
            continue
        comb = extras | grp_extras
        if (prev := visited.get(norm)) is not None and comb.issubset(prev):
            continue
        visited[norm] = (prev or set()) | comb
        if static_only:
            continue
        try:
            dist = importlib_metadata.distribution(pkg_raw)
        except importlib_metadata.PackageNotFoundError:
            errors.append(f"[python-dep] declared dependency {pkg_raw!r} not installed (fail-closed)")
            continue
        if norm not in emitted:
            emitted.add(norm)
            p_sha = _dist_payload_sha256(dist)
            comp, err = _build_verified_component("pypi", dist.metadata["Name"], dist.version, f"pkg:pypi/{norm}@{dist.version}", _python_dist_spdx(dist), {"alg": "SHA-256", "content": p_sha} if p_sha else None, overrides, artifact_dir, lock_hash_is_archive=False)
            errors.append(err) if err else (components.append(comp) if comp else None)
            ext_bins.extend(loc for df in (dist.files or []) if df.suffix.lower() in {".so", ".dylib", ".pyd"} and (loc := Path(str(dist.locate_file(df)))).is_file() and not loc.is_symlink())
        for dep in dist.requires or []:
            ok, dn, dex = _eval_dep_marker(dep, extras)
            if ok and dn:
                queue.append((dn, dex, grp_extras))
            elif grp_extras and (g := _eval_dep_marker(dep, grp_extras))[0] and g[1]:
                if is_banned_package_name(g[1]):
                    errors.append(f"[python-dep] banned Ring 1/2 package: {g[1]!r}")
                else:
                    try:
                        gd = importlib_metadata.distribution(g[1])
                        resolve_python_dist_spdx(gd, g[1])
                    except importlib_metadata.PackageNotFoundError:
                        pass
                    except SpdxError as exc:
                        errors.append(f"[pypi-dep] {g[1]}=={gd.version}: {exc}")
    return components, errors, ext_bins


def _collect_cargo_components(
    repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]],
    static_only: bool, artifact_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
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
                errors.append(f"[cargo-ring1] workspace crate {name} license must be 'Apache-2.0'")
            continue
        if is_banned_package_name(name):
            errors.append(f"[cargo-dep] banned crate: {name}=={ver}")
            continue
        csum = checksums.get((canonicalize_pep503(name), ver))
        h = {"alg": "SHA-256", "content": csum} if csum else None
        norm_lic = re.sub(r"\s*/\s*", " OR ", lic) if lic else None
        comp, err = _build_verified_component("cargo", name, ver, f"pkg:cargo/{name}@{ver}", norm_lic, h, overrides, artifact_dir)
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


def _npm_purl(name: str, version: str) -> str:
    encoded = f"%40{name[1:]}" if name.startswith("@") else name
    return f"pkg:npm/{encoded}@{version}"


def _host_pnpm_platform() -> tuple[str, str, str]:
    host_os = "win32" if sys.platform.startswith("win") else ("darwin" if sys.platform == "darwin" else "linux")
    mach = platform.machine().lower()
    host_cpu = "x64" if mach in {"x86_64", "amd64"} else ("arm64" if mach in {"aarch64", "arm64"} else ("ia32" if mach in {"i386", "i686", "x86"} else mach))
    libc_name = platform.libc_ver()[0].lower() if host_os == "linux" else ""
    host_libc = "glibc" if libc_name == "glibc" else ("musl" if "musl" in libc_name else "")
    return host_os, host_cpu, host_libc


def _pnpm_platform_mismatch(os_vals: list[str], cpu_vals: list[str], libc_vals: list[str]) -> bool:
    if not (os_vals or cpu_vals or libc_vals):
        return False
    host_os, host_cpu, host_libc = _host_pnpm_platform()
    if os_vals and host_os not in os_vals:
        return True
    if cpu_vals and host_cpu not in cpu_vals:
        return True
    if libc_vals and host_libc and host_libc not in libc_vals:
        return True
    return False


def _find_pnpm_pkg_json(repo_root: Path, name: str, version: str) -> Path | None:
    root_res = repo_root.resolve()
    candidates: list[Path] = [repo_root / "node_modules" / name / "package.json"]
    pnpm_store = repo_root / "node_modules" / ".pnpm"
    if pnpm_store.is_dir() and not pnpm_store.is_symlink():
        prefix = f"{name.replace('/', '+')}@{version}"
        exact = pnpm_store / prefix / "node_modules" / name / "package.json"
        candidates.append(exact)
        for entry in sorted(pnpm_store.iterdir()):
            if entry.name.startswith(f"{prefix}_") and not entry.is_symlink():
                candidates.append(entry / "node_modules" / name / "package.json")
    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            try:
                if cand.resolve().is_relative_to(root_res):
                    return cand
            except OSError:
                continue
    return None


_NON_REG_PNPM_RE = re.compile(
    r"(?:\bfile:|\blink:|\bworkspace:|\bportal:|\bpatch:|\bgit\+|\bgit:|\bgithub:|\bgitlab:|\bbitbucket:"
    r"|\bssh:|\bftp:|\bnpm:(?!\s)|\bjsr:(?!\s)|\bcatalog:(?!\s)|\bexec:(?!\s)|\bhttps?:|\.(?:tgz|tar\.gz|tar\.xz|tar\.bz2|tar|zip)\b"
    r"|\btarball\s*:|\bdirectory\s*:|\bcommit\s*:)",
    re.IGNORECASE,
)
_PNPM_TOP_SECTIONS = frozenset({"lockfileVersion", "settings", "importers", "packages", "snapshots"})
_PNPM_PKG_SUBKEYS = frozenset({"resolution", "engines", "cpu", "os", "libc", "hasBin", "peerDependencies", "peerDependenciesMeta", "optional", "dev", "deprecated"})
_PNPM_SNAP_SUBKEYS = frozenset({"optional", "dependencies", "optionalDependencies", "transitivePeerDependencies"})
_SEMVER_HEAD_RE = re.compile(r"^([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)")
_NPM_NAME_RE = re.compile(r"^@?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?$")
_YAML_ALIAS_RE = re.compile(r"(?<!')\*[A-Za-z0-9_-]")
_CROSS_OS_ENTRY_KEYS = frozenset({"spdx", "integrity", "family"})


def _unquote_yaml_scalar(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
        return s[1:-1]
    return s


def _is_valid_semver_with_peers(val: str, depth: int = 0) -> bool:
    if depth > 8 or not val or _NON_REG_PNPM_RE.search(val):
        return False
    m = _SEMVER_HEAD_RE.match(val)
    if not m:
        return False
    pos = m.end()
    while pos < len(val):
        if val[pos] != "(":
            return False
        lvl, end = 0, -1
        for idx in range(pos, len(val)):
            if val[idx] == "(":
                lvl += 1
            elif val[idx] == ")":
                lvl -= 1
                if lvl == 0:
                    end = idx
                    break
        if end < 0:
            return False
        inner = val[pos + 1 : end]
        at_idx = inner.find("@", 1) if inner.startswith("@") else inner.find("@")
        if at_idx <= 0:
            return False
        pname, pver = inner[:at_idx], inner[at_idx + 1 :]
        if not _NPM_NAME_RE.match(pname) or not _is_valid_semver_with_peers(pver, depth + 1):
            return False
        pos = end + 1
    return True


def _parse_pnpm_entry_key(raw: str, allow_peers: bool) -> tuple[str, str] | None:
    s = raw[1:] if raw.startswith("/") else raw
    sep = s.find("@", 1) if s.startswith("@") else s.find("@")
    if sep <= 0:
        return None
    name, rest = s[:sep], s[sep + 1 :]
    if not _NPM_NAME_RE.match(name):
        return None
    if allow_peers:
        if not _is_valid_semver_with_peers(rest):
            return None
        return name, rest.split("(", 1)[0]
    m = _SEMVER_HEAD_RE.match(rest)
    return (name, rest) if (m and m.end() == len(rest)) else None


def _load_cross_os_optional_spdx(repo_root: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    errors: list[str] = []
    entries: dict[str, dict[str, str]] = {}
    mpath = repo_root / "apps" / "site" / "cross-os-optional-spdx.json"
    if not mpath.exists():
        return entries, errors
    try:
        data = _strict_json_loads(_read_bytes_nofollow(mpath, repo_root).decode("utf-8"))
        assert isinstance(data, dict) and isinstance(data.get("packages"), dict)
    except Exception as exc:
        return entries, [f"[cross-os-spdx] invalid apps/site/cross-os-optional-spdx.json: {exc}"]
    for key, val in data["packages"].items():
        if not isinstance(key, str) or "@" not in key or not isinstance(val, dict) or set(val.keys()) != _CROSS_OS_ENTRY_KEYS:
            errors.append(f"[cross-os-spdx] malformed entry {key!r}")
            continue
        spdx, integ, fam = str(val["spdx"]), str(val["integrity"]), str(val["family"])
        sri = _parse_sri(integ)
        if not sri or sri["alg"] not in {"SHA-256", "SHA-512"} or not fam.strip():
            errors.append(f"[cross-os-spdx] {key}: invalid integrity or family")
            continue
        try:
            evaluate_spdx_no_denied_leaves(spdx, category="third_party_code")
        except SpdxError as exc:
            errors.append(f"[cross-os-spdx] {key}: {exc}")
            continue
        entries[key] = {"spdx": spdx, "integrity": integ, "family": fam}
    return entries, errors


def _parse_yaml_list_field(line: str, field: str) -> list[str] | None:
    m = re.match(rf"^\s+{field}:\s*\[([^\]]*)\]", line)
    if not m:
        return None
    return [tok.strip().strip("'\"") for tok in m.group(1).split(",") if tok.strip().strip("'\"")]


def check_lockfiles_and_node(
    repo_root: Path, overrides: dict[tuple[str, str, str], dict[str, Any]] | None = None,
    artifact_dir: Path | None = None, static_only: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    errors, extra_components, overrides = [], [], (overrides or {})
    if (pj := repo_root / "package.json").exists():
        try:
            data = _strict_json_loads(_read_bytes_nofollow(pj, repo_root).decode("utf-8"))
            if data.get("license") != "Apache-2.0":
                errors.append("[package.json] root license must be 'Apache-2.0'")
            for sec in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
                for dep in (data.get(sec) or {}):
                    if is_banned_package_name(dep):
                        errors.append(f"[package.json] banned package {dep!r} in {sec}")
        except Exception as exc:
            errors.append(f"[package.json] parse error: {exc}")

    if (pl := repo_root / "package-lock.json").exists():
        try:
            ldata = _strict_json_loads(_read_bytes_nofollow(pl, repo_root).decode("utf-8"))
            assert isinstance(ldata, dict) and isinstance(ldata.get("packages"), dict)
            for ppath, entry in ldata["packages"].items():
                if not ppath or not isinstance(entry, dict):
                    continue
                name, ver = str(entry.get("name") or ppath.split("node_modules/")[-1]), str(entry.get("version") or "")
                if is_banned_package_name(name):
                    errors.append(f"[package-lock.json] banned package {name!r}")
                    continue
                sri = _parse_sri(str(entry.get("integrity", "")))
                comp, err = _build_verified_component("npm", name, ver, _npm_purl(name, ver), str(entry.get("license") or "") or None, sri, overrides, artifact_dir)
                if err:
                    errors.append(err)
                elif comp:
                    extra_components.append(comp)
        except Exception as exc:
            errors.append(f"[package-lock.json] parse error: {exc}")

    for req_file in sorted(list(repo_root.glob("requirements*.txt")) + list((repo_root / "ci").glob("requirements*.lock"))):
        try:
            for ln, line in enumerate(_read_bytes_nofollow(req_file, repo_root).decode("utf-8").splitlines(), 1):
                st = line.split("#", 1)[0].strip()
                if st and not st.startswith("-") and is_banned_package_name(pn := _req_name(st)):
                    errors.append(f"[{req_file.name}:{ln}] banned Ring 1/2 package {pn!r}")
        except Exception as exc:
            errors.append(f"[{req_file.name}] read error: {exc}")

    if (uv := repo_root / "uv.lock").exists():
        try:
            uv_data = tomllib.loads(_read_bytes_nofollow(uv, repo_root).decode("utf-8"))
            for pkg in uv_data.get("package", []):
                name, ver = str(pkg.get("name", "")), str(pkg.get("version", ""))
                if is_banned_package_name(name):
                    errors.append(f"[uv.lock] banned Ring 1/2 package {name!r}")
                    continue
                if isinstance(pkg.get("source"), dict) and "editable" in pkg["source"]:
                    continue
                if static_only:
                    continue
                raw_lic, h, is_arch_h = pkg.get("license"), None, True
                for w in pkg.get("wheels", []):
                    if isinstance(w, dict) and str(w.get("hash", "")).startswith("sha256:"):
                        h = {"alg": "SHA-256", "content": str(w["hash"]).split(":", 1)[1]}
                        break
                if not raw_lic:
                    try:
                        d = importlib_metadata.distribution(name)
                        if canonicalize_pep503(str(d.metadata.get("Name") or "")) == canonicalize_pep503(name) and str(d.version) == ver:
                            raw_lic = _python_dist_spdx(d)
                            if h is None and (p := _dist_payload_sha256(d)):
                                h, is_arch_h = {"alg": "SHA-256", "content": p}, False
                    except importlib_metadata.PackageNotFoundError:
                        pass
                comp, err = _build_verified_component("pypi", name, ver, f"pkg:pypi/{canonicalize_pep503(name)}@{ver}", raw_lic, h, overrides, artifact_dir, lock_hash_is_archive=is_arch_h)
                if err:
                    errors.append(f"[uv.lock] {err}")
                elif comp:
                    extra_components.append(comp)
        except Exception as exc:
            errors.append(f"[uv.lock] parse error: {exc}")

    if (pm := repo_root / "pnpm-lock.yaml").exists():
        try:
            txt = _read_bytes_nofollow(pm, repo_root).decode("utf-8")
            if "lockfileVersion" not in txt:
                raise ValueError("missing lockfileVersion")
            cross_os_map, cross_os_errs = _load_cross_os_optional_spdx(repo_root)
            errors.extend(cross_os_errs)
            hdr_re = re.compile(r"^(.+?):\s*(?:\{\}\s*)?$")
            top_re = re.compile(r"^([A-Za-z][A-Za-z0-9_-]*):(?:\s*(.*))?$")
            res_flow_re = re.compile(r"^resolution:\s*\{\s*integrity:\s*['\"]?(sha(?:256|512)-[A-Za-z0-9+/=]+)['\"]?\s*\}\s*$")
            eng_flow_re = re.compile(r"^engines:\s*\{[A-Za-z0-9_.,:\s'\"><=|^~+-]+\}\s*$")
            plat_flow_re = re.compile(r"^(?:os|cpu|libc):\s*\[[A-Za-z0-9_.,\s'-]+\]\s*$")
            section, snap_sub, imp_open, imp_grp, imp_dep = "", "", False, "", ""
            pnpm_pkgs: dict[tuple[str, str], dict[str, Any]] = {}
            optional_snaps: set[tuple[str, str]] = set()
            cur_pkg: tuple[str, str] | None = None

            for lineno, line in enumerate(txt.splitlines(), 1):
                if not line.strip() or line.lstrip(" ").startswith("#"):
                    continue
                if "\t" in line or "\\" in line or "#" in line or "&" in line or "!" in line or _YAML_ALIAS_RE.search(line):
                    errors.append(f"[pnpm-lock.yaml:{lineno}] disallowed YAML syntax (tab/escape/inline-comment/anchor/tag)")
                    cur_pkg = None
                    continue
                stripped = line.lstrip(" ")
                indent = len(line) - len(stripped)
                if stripped in {"---", "..."} or indent % 2 != 0 or indent > 8:
                    errors.append(f"[pnpm-lock.yaml:{lineno}] disallowed YAML doc marker or non-canonical indent {indent}")
                    cur_pkg = None
                    continue
                if indent == 0:
                    cur_pkg, snap_sub, imp_open, imp_grp, imp_dep = None, "", False, "", ""
                    tm = top_re.match(stripped)
                    if not tm or tm.group(1) not in _PNPM_TOP_SECTIONS:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] disallowed or quoted top-level key: {stripped!r}")
                        section = "__invalid__"
                        continue
                    section = tm.group(1)
                    if section != "lockfileVersion" and (tm.group(2) or "").strip():
                        errors.append(f"[pnpm-lock.yaml:{lineno}] inline flow value disallowed on section {section!r}")
                    continue
                if section == "__invalid__":
                    continue
                if any(ch in stripped for ch in "{}[]"):
                    ok_flow = (
                        (indent == 2 and section in {"importers", "snapshots"} and re.match(r"^[^:{}[\]]+:\s*\{\}\s*$", stripped))
                        or (indent == 4 and section == "packages" and (res_flow_re.match(stripped) or eng_flow_re.match(stripped) or plat_flow_re.match(stripped)))
                    )
                    if not ok_flow:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] disallowed YAML flow collection in {section}: {stripped!r}")
                        cur_pkg = None if indent == 2 else cur_pkg
                        continue
                if _NON_REG_PNPM_RE.search(stripped):
                    errors.append(f"[pnpm-lock.yaml:{lineno}] non-registry specifier disallowed in {section}: {stripped!r}")
                if section == "settings":
                    if indent != 2:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] invalid settings entry: {stripped!r}")
                elif section == "importers":
                    if indent == 2:
                        imp_grp, imp_dep = "", ""
                        if re.match(r"^[^:{}[\]]+:\s*\{\}\s*$", stripped):
                            imp_open = False
                        elif re.match(r"^[^:{}[\]]+:\s*$", stripped):
                            imp_open = True
                        else:
                            imp_open = False
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid importer header: {stripped!r}")
                    elif indent == 4:
                        imp_dep = ""
                        if imp_open and stripped in {"dependencies:", "devDependencies:", "optionalDependencies:"}:
                            imp_grp = stripped[:-1]
                        else:
                            imp_grp = ""
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid importer dep group: {stripped!r}")
                    elif indent == 6:
                        if imp_grp and re.match(r"^[^:{}[\]]+:\s*$", stripped):
                            imp_dep = _unquote_yaml_scalar(stripped[:-1])
                            if is_banned_package_name(imp_dep):
                                errors.append(f"[pnpm-lock.yaml:{lineno}] banned importer dependency {imp_dep!r}")
                        else:
                            imp_dep = ""
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid importer dependency header: {stripped!r}")
                    elif indent == 8 and imp_dep:
                        if vm := re.match(r"^version:\s*(.+)$", stripped):
                            if not _is_valid_semver_with_peers(_unquote_yaml_scalar(vm.group(1))):
                                errors.append(f"[pnpm-lock.yaml:{lineno}] non-registry importer version: {stripped!r}")
                        elif sm := re.match(r"^specifier:\s*(.+)$", stripped):
                            sval = _unquote_yaml_scalar(sm.group(1))
                            if "/" in sval or ":" in sval:
                                errors.append(f"[pnpm-lock.yaml:{lineno}] non-registry importer specifier: {stripped!r}")
                        else:
                            errors.append(f"[pnpm-lock.yaml:{lineno}] unexpected importer dep field: {stripped!r}")
                    else:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] orphan importer line: {stripped!r}")
                elif section == "packages":
                    if indent == 2:
                        cur_pkg = None
                        hm = hdr_re.match(stripped)
                        parsed = _parse_pnpm_entry_key(_unquote_yaml_scalar(hm.group(1)), allow_peers=False) if hm else None
                        if not parsed:
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid or flow-mapped package header: {stripped!r}")
                        else:
                            cur_pkg = parsed
                            pnpm_pkgs.setdefault(cur_pkg, {"sri": None, "raw_integrity": "", "os": [], "cpu": [], "libc": [], "optional": False})
                    elif cur_pkg is None:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] orphan indented line in packages: {stripped!r}")
                    elif indent == 4:
                        subk = stripped.split(":", 1)[0].strip()
                        if subk not in _PNPM_PKG_SUBKEYS:
                            errors.append(f"[pnpm-lock.yaml:{lineno}] unexpected packages subkey {subk!r}")
                        elif subk == "resolution":
                            if rm := res_flow_re.match(stripped):
                                pnpm_pkgs[cur_pkg]["raw_integrity"] = rm.group(1)
                                pnpm_pkgs[cur_pkg]["sri"] = _parse_sri(rm.group(1))
                            elif stripped != "resolution:":
                                errors.append(f"[pnpm-lock.yaml:{lineno}] invalid resolution format for {cur_pkg[0]}@{cur_pkg[1]}")
                        elif (vals := _parse_yaml_list_field(line, "os")) is not None:
                            pnpm_pkgs[cur_pkg]["os"] = vals
                        elif (vals := _parse_yaml_list_field(line, "cpu")) is not None:
                            pnpm_pkgs[cur_pkg]["cpu"] = vals
                        elif (vals := _parse_yaml_list_field(line, "libc")) is not None:
                            pnpm_pkgs[cur_pkg]["libc"] = vals
                        elif re.match(r"^optional:\s*true\b", stripped):
                            pnpm_pkgs[cur_pkg]["optional"] = True
                    elif im := re.match(r"^integrity:\s*['\"]?(sha(?:256|512)-[A-Za-z0-9+/=]+)['\"]?\s*$", stripped):
                        pnpm_pkgs[cur_pkg]["raw_integrity"] = im.group(1)
                        pnpm_pkgs[cur_pkg]["sri"] = _parse_sri(im.group(1))
                elif section == "snapshots":
                    if indent == 2:
                        cur_pkg, snap_sub = None, ""
                        hm = hdr_re.match(stripped)
                        parsed = _parse_pnpm_entry_key(_unquote_yaml_scalar(hm.group(1)), allow_peers=True) if hm else None
                        if not parsed:
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid snapshot header: {stripped!r}")
                        else:
                            cur_pkg = parsed
                    elif cur_pkg is None or indent > 6:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] invalid indent {indent} in snapshots: {stripped!r}")
                    elif indent == 4:
                        if stripped in {"dependencies:", "optionalDependencies:", "transitivePeerDependencies:"}:
                            snap_sub = stripped[:-1]
                        elif re.match(r"^optional:\s*(?:true|false)\s*$", stripped):
                            snap_sub = "optional"
                            if stripped.endswith("true"):
                                optional_snaps.add(cur_pkg)
                        else:
                            snap_sub = ""
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid snapshots subheader: {stripped!r}")
                    elif indent == 6 and snap_sub in {"dependencies", "optionalDependencies"}:
                        if dm := re.match(r"^(.+?):\s*(.+)$", stripped):
                            dname, dver = _unquote_yaml_scalar(dm.group(1)), _unquote_yaml_scalar(dm.group(2))
                            if is_banned_package_name(dname):
                                errors.append(f"[pnpm-lock.yaml:{lineno}] banned package {dname!r} in snapshots")
                            if not _is_valid_semver_with_peers(dver):
                                errors.append(f"[pnpm-lock.yaml:{lineno}] non-registry snapshots dep version for {dname!r}: {dver!r}")
                        else:
                            errors.append(f"[pnpm-lock.yaml:{lineno}] malformed snapshots dependency entry: {stripped!r}")
                    elif indent == 6 and snap_sub == "transitivePeerDependencies":
                        if not re.match(r"^-\s+[@A-Za-z0-9_./'-]+\s*$", stripped):
                            errors.append(f"[pnpm-lock.yaml:{lineno}] invalid transitivePeerDependencies item: {stripped!r}")
                    else:
                        errors.append(f"[pnpm-lock.yaml:{lineno}] unexpected line under snapshots.{snap_sub or 'none'}: {stripped!r}")

            for (n, v), meta in pnpm_pkgs.items():
                if is_banned_package_name(n):
                    errors.append(f"[pnpm-lock.yaml] banned Ring 1/2 package {n!r}")
                    continue
                sri = meta["sri"]
                if not sri or sri.get("alg") not in {"SHA-256", "SHA-512"}:
                    errors.append(f"[pnpm-lock.yaml] {n}@{v}: missing or weak resolution.integrity (SHA-256/SHA-512 required)")
                    continue
                if static_only:
                    continue
                nm_pj = _find_pnpm_pkg_json(repo_root, n, v)
                is_opt = bool(meta["optional"]) or (n, v) in optional_snaps
                raw_lic = None
                if nm_pj is not None:
                    nm_d = json.loads(nm_pj.read_text(encoding="utf-8"))
                    if canonicalize_pep503(str(nm_d.get("name") or "")) == canonicalize_pep503(n) and str(nm_d.get("version") or "") == v:
                        raw_lic = str(nm_d.get("license") or "") or None
                elif is_opt and _pnpm_platform_mismatch(meta["os"], meta["cpu"], meta["libc"]):
                    manifest_key = f"{n}@{v}"
                    cov = cross_os_map.get(manifest_key)
                    if cov is None:
                        errors.append(f"[pnpm-lock.yaml] {manifest_key}: uninstalled cross-OS optional package missing from apps/site/cross-os-optional-spdx.json")
                        continue
                    if cov["integrity"] != meta["raw_integrity"]:
                        errors.append(f"[pnpm-lock.yaml] {manifest_key}: cross-OS optional integrity mismatch against apps/site/cross-os-optional-spdx.json")
                        continue
                    raw_lic = cov["spdx"]
                comp, err = _build_verified_component("npm", n, v, _npm_purl(n, v), raw_lic, sri, overrides, artifact_dir)
                if err:
                    errors.append(f"[pnpm-lock.yaml] {err}")
                elif comp:
                    extra_components.append(comp)
        except Exception as exc:
            errors.append(f"[pnpm-lock.yaml] parse error: {exc}")
    return extra_components, errors


def _validate_sbom_comp(comp: Any, label: str, cat: LicenseCategory, child_cat: LicenseCategory, errors: list[str], require_purl_hash: bool, depth: int = 0) -> None:
    if depth > 32 or not isinstance(comp, dict):
        errors.append(f"[sbom] {label}: invalid component object or depth")
        return
    if comp.get("type") not in CYCLONEDX_TYPES:
        errors.append(f"[sbom] {label}: invalid CycloneDX 1.6 type {comp.get('type')!r}")
    name, ver = comp.get("name"), comp.get("version")
    if not isinstance(name, str) or not name.strip():
        errors.append(f"[sbom] {label}: missing non-empty 'name'")
        name = label
    if not isinstance(ver, str) or not ver.strip():
        errors.append(f"[sbom] {name}: missing non-empty 'version'")
    if is_banned_package_name(name):
        errors.append(f"[sbom] banned package in SBOM: {name}=={ver}")
    if require_purl_hash:
        purl = comp.get("purl")
        if not isinstance(purl, str) or not PURL_RE.match(purl):
            errors.append(f"[sbom] {name}=={ver}: missing or invalid 'purl'")
        hashes = comp.get("hashes")
        if not isinstance(hashes, list) or not hashes:
            errors.append(f"[sbom] {name}=={ver}: missing required 'hashes'")
        else:
            for h in hashes:
                alg, content = (h.get("alg"), h.get("content")) if isinstance(h, dict) else (None, None)
                exp_len = HASH_LEN_BY_ALG.get(str(alg))
                if not exp_len or not isinstance(content, str) or len(content) != exp_len or not re.match(r"\A[0-9a-f]+\Z", content):
                    errors.append(f"[sbom] {name}=={ver}: malformed hash entry {h!r}")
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
                evaluate_spdx_no_denied_leaves(expr, category=cat)
            except SpdxError as exc:
                errors.append(f"[sbom] {name}=={ver}: {exc}")
    nested = comp.get("components")
    if nested is not None and not isinstance(nested, list):
        errors.append(f"[sbom] {name}: nested 'components' must be an array")
    for idx, ch in enumerate(nested) if isinstance(nested, list) else ():
        _validate_sbom_comp(ch, f"{label}.components[{idx}]", child_cat, child_cat, errors, True, depth + 1)


def validate_cyclonedx_sbom(sbom: dict[str, Any], category: LicenseCategory = "third_party_code", allow_empty_components: bool = False) -> list[str]:
    errors: list[str] = []
    if not isinstance(sbom, dict):
        return ["[sbom] root must be a JSON object"]
    if sbom.get("bomFormat") != "CycloneDX" or sbom.get("specVersion") != "1.6":
        errors.append("[sbom] bomFormat must be 'CycloneDX' and specVersion '1.6'")
    if not isinstance(sbom.get("version"), int) or isinstance(sbom.get("version"), bool) or sbom["version"] < 1:
        errors.append("[sbom] 'version' must be integer >= 1")
    if not isinstance(sbom.get("serialNumber"), str) or not UUID_URN_RE.match(sbom["serialNumber"]):
        errors.append("[sbom] 'serialNumber' must match urn:uuid:<uuid>")
    md = sbom.get("metadata")
    if not isinstance(md, dict) or not isinstance(md.get("component"), dict):
        errors.append("[sbom] missing or invalid 'metadata.component'")
    else:
        if "timestamp" in md:
            try:
                assert isinstance(md["timestamp"], str) and ISO8601_Z_RE.match(md["timestamp"])
                datetime.strptime(md["timestamp"], "%Y-%m-%dT%H:%M:%SZ")
            except (AssertionError, ValueError):
                errors.append("[sbom] metadata.timestamp must be valid ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ)")
        _validate_sbom_comp(md["component"], "metadata.component", "first_party", category, errors, False)
    comps = sbom.get("components")
    if not isinstance(comps, list):
        return errors + ["[sbom] 'components' must be an array"]
    if not comps and not allow_empty_components:
        errors.append("[sbom] 'components' must not be empty")
    for idx, comp in enumerate(comps):
        _validate_sbom_comp(comp, f"components[{idx}]", category, category, errors, True)
    return errors


def validate_dataset_record_licenses(licenses: Sequence[str], public_domain_provenance: str | None = None) -> list[str]:
    if not licenses:
        return ["[dataset-spdx] dataset must declare at least one SPDX license"]
    errors, pd_used = [], False
    for expr in licenses:
        try:
            evaluate_spdx_no_denied_leaves(expr, category="dataset_and_base_weights", public_domain_provenance=None)
        except SpdxError:
            try:
                _, leaves = evaluate_spdx_no_denied_leaves(expr, category="dataset_and_base_weights", public_domain_provenance=public_domain_provenance)
                if leaves & PUBLIC_DOMAIN_SPDX:
                    pd_used = True
            except SpdxError as exc:
                errors.append(f"[dataset-spdx] {exc}")
    if public_domain_provenance is not None and not pd_used and not errors:
        errors.append("[dataset-spdx] public_domain_provenance supplied when no dataset license chose a PD branch")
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
    skip_dirs = {"incremental", ".fingerprint", "examples"}
    skip_exts = {".d", ".rlib", ".rmeta", ".json", ".o", ".a", ".pdb", ".txt", ".py", ".rs", ".toml"}
    for sub in ("target/debug", "target/release", "build", "dist"):
        base = repo_root / sub
        if not base.is_dir():
            continue
        for root, dirs, files in os.walk(base, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not (Path(root) / d).is_symlink())
            for fname in sorted(files):
                p = Path(root) / fname
                if p.is_symlink() or p.suffix.lower() in skip_exts:
                    continue
                try:
                    if is_native_binary_bytes(p.read_bytes()[:4]):
                        found.append(p)
                except OSError:
                    pass
    return found


def run_purity_gate(
    repo_root: Path, static_only: bool = False, scan_binaries: bool = False,
    emit_sbom: Path | None = None, check_sbom: Path | None = None,
    scan_elfs: Sequence[Path] = (), artifact_dir: Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    files, errors = _iter_repo_files(repo_root)
    overrides, ov_errs = load_and_validate_spdx_overrides(repo_root)
    lock_c, lock_errs = check_lockfiles_and_node(repo_root, overrides, artifact_dir=artifact_dir, static_only=static_only)
    py_c, py_errs, py_exts = _collect_python_components(repo_root, overrides, static_only=static_only, artifact_dir=artifact_dir)
    cargo_c, cargo_errs = _collect_cargo_components(repo_root, overrides, static_only=static_only, artifact_dir=artifact_dir)
    errors.extend(ov_errs + check_ring1_headers(repo_root, files) + check_banned_artifact_files(repo_root, files) + check_source_purity(repo_root, files) + check_manifest_placeholder_locators(repo_root, files) + check_runtime_loaded_modules() + lock_errs + py_errs + cargo_errs)
    sbom = generate_cyclonedx_sbom(list({c["purl"]: c for c in (py_c + cargo_c + lock_c)}.values()))
    errors.extend(validate_cyclonedx_sbom(sbom, category="third_party_code", allow_empty_components=static_only))

    targets = list(scan_elfs) + ((_discover_built_binaries(repo_root) + py_exts) if (scan_binaries and not static_only) else [])
    for bp in dict.fromkeys(targets):
        errors.extend(scan_binary_artifact(bp))

    if check_sbom is not None and (emit_sbom is None or check_sbom.resolve() != emit_sbom.resolve()):
        try:
            errors.extend(validate_cyclonedx_sbom(_strict_json_loads(check_sbom.read_text(encoding="utf-8")), category="third_party_code"))
        except Exception as exc:
            errors.append(f"[sbom] failed to read {check_sbom}: {exc}")

    # Atomic post-validation SBOM emission ONLY when zero errors exist.
    if emit_sbom is not None and not errors:
        emit_sbom.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(emit_sbom.parent), prefix=".sbom-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(sbom, indent=2) + "\n")
            os.replace(tmp_name, emit_sbom)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    return (not errors), errors, sbom


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Common Knowledge OL9 license, SBOM, zero-pickle, and binary gate")
    p.add_argument("--repo-root", default=str(_REPO_ROOT_DEFAULT))
    p.add_argument("--static-only", action="store_true")
    p.add_argument("--scan-binaries", action="store_true")
    p.add_argument("--scan-elf", "--scan-binary", dest="scan_elf", action="append", default=[])
    p.add_argument("--artifact-dir", default=None, help="Directory holding downloaded archives for hash-bound overrides")
    p.add_argument("--sbom-out", "--emit-sbom", dest="sbom_out", default=None)
    p.add_argument("--validate-sbom", "--check-sbom", dest="validate_sbom", default=None)
    a = p.parse_args(argv)
    ok, errors, sbom = run_purity_gate(
        repo_root=Path(a.repo_root).resolve(), static_only=a.static_only, scan_binaries=a.scan_binaries,
        emit_sbom=Path(a.sbom_out).resolve() if a.sbom_out else None,
        check_sbom=Path(a.validate_sbom).resolve() if a.validate_sbom else None,
        scan_elfs=[Path(x).resolve() for x in a.scan_elf],
        artifact_dir=Path(a.artifact_dir).resolve() if a.artifact_dir else None,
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
