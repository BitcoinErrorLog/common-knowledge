#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic store-to-repo exporter and link/formatting verifier for Phase 0 specs."""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import sys
from pathlib import Path
from typing import Sequence

DEFAULT_STORE_ROOT = Path("/cursor/stores/bc-01a2937e-ca76-76fd-9af0-e97ed1908a99")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent

EXPORTED_DOCS: tuple[str, ...] = (
    "docs/decisions.md",
    "docs/project-context.md",
    "docs/spec/common-knowledge-v1.md",
    "docs/spec/pubky-pkarr-architecture-grounding.md",
    "docs/spec/common-knowledge-runtime-p2p.md",
    "docs/spec/phase-0-harnesses.md",
    "docs/spec/ck-nexus-proposal-review.md",
    "plans/common-knowledge-phase-0.plan.md",
)

EXPORTED_SET: frozenset[str] = frozenset(EXPORTED_DOCS)

STORE_PREFIX_RE = re.compile(r"/cursor/stores/[A-Za-z0-9_-]+/")
MD_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)\s]+)\)")
AGENT_FRONTMATTER_RE = re.compile(
    r"\A---\ncursor:\n\s+subagentId:\s*\"[^\"]+\"\n---\n+",
    re.MULTILINE,
)
PORTABILITY_NOTE_RE = re.compile(
    r"^(?P<prefix>(?:-\s+)?\*\*(?:Export|Portability) Note(?:\s*\([^)]*\))?:\*\*).*$",
    re.MULTILINE,
)
ARROW_CHAIN_RE = re.compile(r"->|=>|\u2192|\u2190|\u2794|\u21d2")


def _compute_relative_posix(source_rel: str, target_rel: str) -> str:
    src_dir = posixpath.dirname(source_rel) or "."
    return posixpath.relpath(target_rel, start=src_dir)


def transform_document(rel_path: str, raw_text: str, store_root: Path) -> str:
    """Deterministically rewrite store links and strip internal subagent frontmatter."""
    text = raw_text.replace("\r\n", "\n")

    # Strip internal Cursor subagent attribution frontmatter, keeping plan YAML frontmatter intact.
    if rel_path != "plans/common-knowledge-phase-0.plan.md":
        text = AGENT_FRONTMATTER_RE.sub("", text, count=1)

    store_prefix = store_root.as_posix().rstrip("/") + "/"

    def _rewrite_link(match: re.Match[str]) -> str:
        bang, label, url = match.group(1), match.group(2), match.group(3)
        if not url.startswith(store_prefix) and not STORE_PREFIX_RE.match(url):
            return match.group(0)

        if url.startswith(store_prefix):
            remainder = url[len(store_prefix) :]
        else:
            remainder = STORE_PREFIX_RE.sub("", url, count=1)

        if "#" in remainder:
            target_rel, frag = remainder.split("#", 1)
            frag_suffix = f"#{frag}"
        else:
            target_rel, frag_suffix = remainder, ""

        target_rel = posixpath.normpath(target_rel)
        if target_rel in EXPORTED_SET:
            rel_link = _compute_relative_posix(rel_path, target_rel)
            return f"{bang}[{label}]({rel_link}{frag_suffix})"

        # Non-exported store-internal reference (e.g., review logs or binary uploads):
        # unwrap to clean inline code/text so exported docs have zero broken links or store paths.
        stripped_label = label.strip()
        if stripped_label.startswith("`") and stripped_label.endswith("`"):
            return stripped_label
        return f"`{stripped_label}`"

    text = MD_LINK_RE.sub(_rewrite_link, text)

    # Clean up store-specific Portability / Export Note prose lines so zero /cursor/stores/ paths remain.
    def _rewrite_portability_note(match: re.Match[str]) -> str:
        line = match.group(0)
        if "/cursor/stores/" not in line:
            return line
        return (
            f"{match.group('prefix')} Exported from the Common Knowledge Phase 0 design archive "
            "with all internal cross-links rewritten to verified repository-relative paths."
        )

    text = PORTABILITY_NOTE_RE.sub(_rewrite_portability_note, text)
    if not text.endswith("\n"):
        text += "\n"
    return text


def export_all(store_root: Path, repo_root: Path) -> list[Path]:
    written: list[Path] = []
    for rel in EXPORTED_DOCS:
        src = store_root / rel
        if not src.exists():
            raise FileNotFoundError(f"authoritative store source missing: {src}")
        raw = src.read_text(encoding="utf-8")
        transformed = transform_document(rel, raw, store_root=store_root)
        dst = repo_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(transformed, encoding="utf-8")
        written.append(dst)
    return written


def _strip_code_spans_and_fences(markdown_text: str) -> str:
    """Mask fenced code blocks and inline code spans before scanning Markdown links."""
    out_lines: list[str] = []
    in_fence = False
    fence_marker = ""
    for line in markdown_text.splitlines():
        stripped = line.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            out_lines.append("")
            continue
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            out_lines.append("")
            continue
        # Preserve link labels wrapped in backticks (`[...](...)`) while masking standalone inline code.
        # Only mask inline code spans that are NOT immediately followed by `](`.
        masked = re.sub(r"`[^`]+`(?!\]\()", lambda m: " " * len(m.group(0)), line)
        out_lines.append(masked)
    return "\n".join(out_lines)


def verify_exported_repo(repo_root: Path) -> list[str]:
    """Verify exported specs in repo have zero broken links, store paths, em/en dashes, or arrow chains."""
    errors: list[str] = []
    for rel in EXPORTED_DOCS:
        path = repo_root / rel
        if not path.exists():
            errors.append(f"[missing] {rel} does not exist in repository")
            continue
        text = path.read_text(encoding="utf-8")

        if "/cursor/stores/" in text:
            errors.append(f"[store-leak] {rel} still contains '/cursor/stores/' reference")
        if "\u2014" in text:
            errors.append(f"[em-dash] {rel} contains Unicode em dash (U+2014)")
        if "\u2013" in text:
            errors.append(f"[en-dash] {rel} contains Unicode en dash (U+2013)")
        arrow_matches = ARROW_CHAIN_RE.findall(text)
        if arrow_matches:
            errors.append(f"[arrow-chain] {rel} contains arrow chain(s): {arrow_matches[:5]}")

        scan_text = _strip_code_spans_and_fences(text)
        for m in MD_LINK_RE.finditer(scan_text):
            url = m.group(3)
            if url.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if "/cursor/stores/" in url:
                errors.append(f"[store-link] {rel}: leftover store link {url!r}")
                continue
            target_part = url.split("#", 1)[0]
            if not target_part:
                continue
            resolved = (path.parent / target_part).resolve()
            try:
                resolved.relative_to(repo_root.resolve())
            except ValueError:
                errors.append(f"[link-escape] {rel}: relative link escapes repo root: {url!r}")
                continue
            if not resolved.exists():
                errors.append(f"[broken-link] {rel}: target does not exist: {url!r}")

    return errors


def verify_store_sync(store_root: Path, repo_root: Path) -> list[str]:
    errors: list[str] = []
    for rel in EXPORTED_DOCS:
        src = store_root / rel
        dst = repo_root / rel
        if not src.exists():
            errors.append(f"[sync] missing store source {src}")
            continue
        if not dst.exists():
            errors.append(f"[sync] missing exported file {rel}")
            continue
        expected = transform_document(rel, src.read_text(encoding="utf-8"), store_root=store_root)
        actual = dst.read_text(encoding="utf-8")
        if actual != expected:
            errors.append(f"[sync] {rel} is out of date with {src}")
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export and verify Common Knowledge Phase 0 specs from Project Store",
    )
    parser.add_argument(
        "--store",
        default=str(DEFAULT_STORE_ROOT),
        help="Path to the authoritative Project Store root",
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Path to the target git repository root",
    )
    parser.add_argument(
        "--check-repo",
        action="store_true",
        help="Verify already-exported repo docs without requiring the store to be mounted",
    )
    parser.add_argument(
        "--check-sync",
        action="store_true",
        help="Verify repo docs match the deterministic export of --store byte-for-byte",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    store_root = Path(args.store).resolve()

    if args.check_repo:
        errors = verify_exported_repo(repo_root)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"SPEC VERIFY PASSED: {len(EXPORTED_DOCS)} exported documents clean.")
        return 0

    if args.check_sync:
        errors = verify_store_sync(store_root, repo_root) + verify_exported_repo(repo_root)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(f"SPEC SYNC PASSED: {len(EXPORTED_DOCS)} exported documents match store verbatim.")
        return 0

    written = export_all(store_root=store_root, repo_root=repo_root)
    errors = verify_exported_repo(repo_root)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"EXPORTED {len(written)} documents cleanly with 0 verification errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
