#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic store-to-repo exporter, sanitizer, and link/formatting verifier for Phase 0 specs."""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import sys
from pathlib import Path
from typing import Sequence

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORTED_DOCS: tuple[str, ...] = (
    "docs/decisions.md", "docs/project-context.md", "docs/spec/common-knowledge-v1.md",
    "docs/spec/pubky-pkarr-architecture-grounding.md", "docs/spec/common-knowledge-runtime-p2p.md",
    "docs/spec/phase-0-harnesses.md", "docs/spec/ck-nexus-proposal-review.md",
    "plans/common-knowledge-phase-0.plan.md",
)
EXPORTED_SET: frozenset[str] = frozenset(EXPORTED_DOCS)

_STORE_SEG = "/" + "cursor" + "/" + "stores" + "/"
STORE_PREFIX_RE = re.compile(re.escape(_STORE_SEG) + r"[A-Za-z0-9_-]+/")
MD_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)\s]+)\)")
AGENT_FM_RE = re.compile(r"\A---\ncursor:\n\s+subagentId:\s*\"[^\"]+\"\n---\n+", re.MULTILINE)
NOTE_RE = re.compile(r"^(?P<prefix>(?:-\s+)?\*\*(?:Export|Portability) Note(?:\s*\([^)]*\))?:\*\*).*$", re.MULTILINE)
ARROW_RE = re.compile(r"->|=>|\u2192|\u2190|\u2794|\u21d2")
MODEL_TAG_RE = re.compile(r"\s*\[models?:[^\]]+\]")
HANDLE_RE = re.compile(r"\bJo" + r"hn(?:\s+Carv" + r"alho)?\b")
BALANCE_RE = re.compile(r"(?:\s*\(`\$[0-9,.]+`\)|,\s*`\$[0-9,.]+`)")


def _assert_contained(path: Path, root: Path, check_target: bool = True) -> None:
    if root.is_symlink():
        raise ValueError(f"root directory must not be a symlink: {root}")
    cur, root_res = (path if check_target else path.parent), root.resolve()
    while True:
        if cur.is_symlink():
            raise ValueError(f"symlink disallowed in path: {cur}")
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    if not path.parent.resolve().is_relative_to(root_res) or (check_target and path.exists() and not path.resolve().is_relative_to(root_res)):
        raise ValueError(f"path escapes root {root}: {path}")


def _read_nofollow(path: Path, root: Path) -> str:
    _assert_contained(path, root, check_target=True)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as fh:
            return fh.read()
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _write_nofollow(path: Path, root: Path, content: str) -> None:
    _assert_contained(path, root, check_target=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_contained(path, root, check_target=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def transform_document(rel_path: str, raw_text: str, store_root: Path) -> str:
    """Deterministically rewrite store links, strip internal metadata, and sanitize public handles."""
    text = raw_text.replace("\r\n", "\n")
    if rel_path != "plans/common-knowledge-phase-0.plan.md":
        text = AGENT_FM_RE.sub("", text, count=1)
    store_prefix = store_root.as_posix().rstrip("/") + "/"
    src_dir = posixpath.dirname(rel_path) or "."

    def _rewrite(m: re.Match[str]) -> str:
        bang, label, url = m.group(1), m.group(2), m.group(3)
        if not url.startswith(store_prefix) and not STORE_PREFIX_RE.match(url):
            return m.group(0)
        rem = url[len(store_prefix) :] if url.startswith(store_prefix) else STORE_PREFIX_RE.sub("", url, count=1)
        target, frag = (rem.split("#", 1)[0], f"#{rem.split('#', 1)[1]}") if "#" in rem else (rem, "")
        target = posixpath.normpath(target)
        if target in EXPORTED_SET:
            return f"{bang}[{label}]({posixpath.relpath(target, start=src_dir)}{frag})"
        st = label.strip()
        return st if (st.startswith("`") and st.endswith("`")) else f"`{st}`"

    text = MD_LINK_RE.sub(_rewrite, text)
    text = NOTE_RE.sub(
        lambda m: (
            f"{m.group('prefix')} Exported from the Common Knowledge Phase 0 design archive "
            "with all internal cross-links rewritten to verified repository-relative paths."
        ) if _STORE_SEG in m.group(0) else m.group(0),
        text,
    )
    text = BALANCE_RE.sub("", MODEL_TAG_RE.sub("", HANDLE_RE.sub("@BitcoinErrorLog", text)))
    text = "\n".join(line.rstrip(" \t") for line in text.splitlines()).rstrip("\n") + "\n"
    return text


def export_all(store_root: Path, repo_root: Path) -> list[Path]:
    written: list[Path] = []
    for rel in EXPORTED_DOCS:
        src = store_root / rel
        if not src.exists() and not src.is_symlink():
            raise FileNotFoundError(f"missing store source: {src}")
        dst = repo_root / rel
        _write_nofollow(dst, repo_root, transform_document(rel, _read_nofollow(src, store_root), store_root))
        written.append(dst)
    return written


def _mask_code(md: str) -> str:
    out, in_fence, fence = [], False, ""
    for line in md.splitlines():
        st = line.lstrip()
        if not in_fence and (st.startswith("```") or st.startswith("~~~")):
            in_fence, fence = True, st[:3]
            out.append("")
        elif in_fence:
            if st.startswith(fence):
                in_fence, fence = False, ""
            out.append("")
        else:
            out.append(re.sub(r"`[^`]+`(?!\]\()", lambda m: " " * len(m.group(0)), line))
    return "\n".join(out)


def verify_exported_repo(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for rel in EXPORTED_DOCS:
        path = repo_root / rel
        if not path.exists() and not path.is_symlink():
            errors.append(f"[missing] {rel}")
            continue
        try:
            text = _read_nofollow(path, repo_root)
        except (OSError, ValueError) as exc:
            errors.append(f"[symlink] {rel}: {exc}")
            continue
        if _STORE_SEG in text:
            errors.append(f"[store-leak] {rel}")
        if "\u2014" in text:
            errors.append(f"[em-dash] {rel}")
        if "\u2013" in text:
            errors.append(f"[en-dash] {rel}")
        if ARROW_RE.search(text):
            errors.append(f"[arrow-chain] {rel}")
        for m in MD_LINK_RE.finditer(_mask_code(text)):
            url = m.group(3)
            if url.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if _STORE_SEG in url:
                errors.append(f"[store-link] {rel}: {url!r}")
                continue
            if tpart := url.split("#", 1)[0]:
                res = (path.parent / tpart).resolve()
                if not res.is_relative_to(repo_root.resolve()):
                    errors.append(f"[link-escape] {rel}: {url!r}")
                elif not res.exists():
                    errors.append(f"[broken-link] {rel}: {url!r}")
    return errors


def verify_store_sync(store_root: Path, repo_root: Path) -> list[str]:
    errors: list[str] = []
    for rel in EXPORTED_DOCS:
        src, dst = store_root / rel, repo_root / rel
        try:
            exp = transform_document(rel, _read_nofollow(src, store_root), store_root)
            act = _read_nofollow(dst, repo_root)
            if act != exp:
                errors.append(f"[sync] {rel} out of date")
        except Exception as exc:
            errors.append(f"[sync] {rel}: {exc}")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export and verify Common Knowledge Phase 0 specs")
    p.add_argument("--store-root", "--store", dest="store_root", default=os.environ.get("CK_STORE_ROOT"))
    p.add_argument("--repo-root", default=str(DEFAULT_REPO_ROOT))
    p.add_argument("--check-repo", action="store_true")
    p.add_argument("--check-sync", action="store_true")
    a = p.parse_args(argv)
    repo_root = Path(a.repo_root).resolve()

    if a.check_repo:
        errs = verify_exported_repo(repo_root)
    elif not a.store_root:
        print("ERROR: --store-root or CK_STORE_ROOT is required", file=sys.stderr)
        return 2
    elif a.check_sync:
        errs = verify_store_sync(Path(a.store_root).resolve(), repo_root) + verify_exported_repo(repo_root)
    else:
        export_all(Path(a.store_root).resolve(), repo_root)
        errs = verify_exported_repo(repo_root)

    if errs:
        for e in errs:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"SPEC CHECK PASSED: {len(EXPORTED_DOCS)} exported documents clean.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
