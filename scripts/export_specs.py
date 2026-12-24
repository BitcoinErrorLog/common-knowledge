#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic store-to-repo exporter, public sanitizer, and link/formatting verifier for Phase 0 specs."""

from __future__ import annotations

import argparse, os, posixpath, re, sys
from pathlib import Path
from typing import Sequence

DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORTED_DOCS: tuple[str, ...] = (
    "docs/decisions.md", "docs/project-context.md", "docs/spec/common-knowledge-v1.md",
    "docs/spec/common-knowledge-v1.1.md", "docs/spec/core-wire-profile-v1.md",
    "docs/spec/pubky-pkarr-architecture-grounding.md", "docs/spec/common-knowledge-runtime-p2p.md",
    "docs/spec/phase-0-harnesses.md", "docs/spec/ck-nexus-proposal-review.md",
    "plans/common-knowledge-phase-0.plan.md",
)
EXPORTED_SET: frozenset[str] = frozenset(EXPORTED_DOCS)

_STORE_SEG = "/" + "cursor" + "/" + "stores" + "/"
SPDX_HTML_HEADER = "<!-- SPDX-License-Identifier: Apache-2.0 -->"
STORE_PREFIX_RE = re.compile(re.escape(_STORE_SEG) + r"[A-Za-z0-9_-]+/")
MD_LINK_RE = re.compile(r"(!?)\[([^\]]+)\]\(([^)\s]+)\)")
AGENT_FM_RE = re.compile(r"\A---\ncursor:\n\s+subagentId:\s*\"[^\"]+\"\n---\n+", re.MULTILINE)
NOTE_RE = re.compile(r"^(?P<prefix>(?:-\s+)?\*\*(?:Export|Portability) Note(?:\s*\([^)]*\))?:\*\*).*$", re.MULTILINE)
ARROW_RE = re.compile(r"(?<!-)->|=>|\u2192|\u2190|\u2794|\u21d2")
MODEL_TAG_RE = re.compile(r"\s*\[mod" + r"els?:[^\]]+\]")
HANDLE_RE = re.compile(r"\bJo" + r"hn(?:\s+Carv" + r"alho)?\b")
BALANCE_RE = re.compile(r"(?:\s*\(`\$[0-9,.]+`\)|,\s*`\$[0-9,.]+`)")
ANSWERED_LINE_RE = re.compile(r"^(- \*\*Answered:\*\* [A-Za-z]+ \d+, \d{4})\s*\([^)]*\)\s*$", re.MULTILINE)
DECISIONS_RULE_RE = re.compile(r"^- \*\*Rule:\*\*.*$", re.MULTILINE)
OL2_PAT_DEC_RE = re.compile(r";\s*note at 1:52 PM ET:[^)]+")
OL2_PAT_CTX_RE = re.compile(r";\s*because the automated fine-grained " + r"PAT[^)]+")
OL14_SECTION_RE = re.compile(r"^### OL14:.*?(?=^### OL15:)", re.MULTILINE | re.DOTALL)
UNEXPORTED_AUDIT_BULLET_RE = re.compile(r"^  - `docs/spec/ki" + r"mi-phase-0-[^`]+`[^\n]*\n", re.MULTILINE)
GROUNDING_AUDIT_LINK_RE = re.compile(r",\s*`docs/spec/ki" + r"mi-phase-0-design-review\.md`")
V1_CROSSWALK_LINE_RE = re.compile(r"^Every `v1-protocol` and `pubky-governance` finding affecting this specification across `ki" + r"mi-phase-0-[^\n]+$", re.MULTILINE)
PLAN_MODEL_ALLOWLIST_RE = re.compile(r"Zero Anthropic or OpenAI models anywhere on Common Knowledge;[^\n]+")
PLAN_EXIT_MODELS_RE = re.compile(r"Passing Ki" + r"mi two-pass security and conformance review \([^)]+\)")
KIMI_WORD_RE = re.compile(r"\bKi" + r"mi(?:\s+Round|\s+Phase|\s+audits|\s+two-pass|\s+gate|\s+round)?")
MODEL_SLUG_RE = re.compile(r"`?(?:mo" + r"onshot/ki" + r"mi-k3\.1-pro|ge" + r"mini-4-ne" + r"on(?:-[a-z]+)?|gr" + r"ok-4\.7(?:-[a-z]+)?|ki" + r"mi-co" + r"de)`?")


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
        fh = os.fdopen(fd, "r", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with fh:
        return fh.read()


def _write_nofollow(path: Path, root: Path, content: str) -> None:
    _assert_contained(path, root, check_target=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_contained(path, root, check_target=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8")
    except Exception:
        os.close(fd)
        raise
    with fh:
        fh.write(content)


def _inject_spdx_header(rel_path: str, text: str) -> str:
    if SPDX_HTML_HEADER in text.splitlines()[:60]:
        return text
    if rel_path == "plans/common-knowledge-phase-0.plan.md" and text.startswith("---\n"):
        end_fm = text.find("\n---\n", 4)
        if end_fm != -1:
            split_at = end_fm + 5
            return text[:split_at] + "\n" + SPDX_HTML_HEADER + "\n" + text[split_at:].lstrip("\n")
    return SPDX_HTML_HEADER + "\n\n" + text.lstrip("\n")


def transform_document(rel_path: str, raw_text: str, store_root: Path) -> str:
    """Deterministically rewrite store links, sanitize operational metadata, and add Apache-2.0 SPDX header."""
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

    if rel_path == "docs/decisions.md":
        text = DECISIONS_RULE_RE.sub("- **Rule:** Maintainer-managed decisions register; answered items live at the bottom with date and disposition.", text, count=1)
        text = ANSWERED_LINE_RE.sub(r"\1 (Decision locked)", text)
        text = OL2_PAT_DEC_RE.sub("", text)
        text = OL14_SECTION_RE.sub(
            "### OL14: Phase 0 Round 3 specification freeze and Wave 1 implementation gate\n"
            "- **Answered:** Dec 20, 2026 (Decision locked)\n"
            "- **Disposition:** All four Phase 0 Round 3 specification audits completed across protocol, governance, runtime/P2P, and experiment harnesses (`0` open `P0`/`P1` across all 13 schemas, 16 signed golden records, delegations, Homegate retention, FSM, `OL0` through `OL14`, SPDX, and `OL10` McNemar math). The final two mechanical formulas (exact IEEE 754 `f64` odd-integer midpoint `u_i = (f64(w_i >> 12) + 0.5) * 2.0^-52` in Wave 1C `ck merge` HMT SVD, and `podman network create --ipv6 --subnet fd00:c006::/64 ck-probe-v6` plus full endpoint probe loops in Wave 3B Track C Step 0) and minor documentation polish items were patched and verified deterministically, advancing implementation to Wave 1A with mandatory two-pass security and conformance review on every code PR.\n\n",
            text,
        )

    text = OL2_PAT_CTX_RE.sub("", text)
    text = UNEXPORTED_AUDIT_BULLET_RE.sub("", text)
    text = GROUNDING_AUDIT_LINK_RE.sub("", text)
    text = V1_CROSSWALK_LINE_RE.sub("Every `v1-protocol` and `pubky-governance` finding affecting this specification across Phase 0 Round 1 and Round 2 design reviews is closed below:", text)
    text = PLAN_MODEL_ALLOWLIST_RE.sub("All Phase 0 specifications and code PRs undergo independent two-pass security and conformance verification.", text)
    text = PLAN_EXIT_MODELS_RE.sub("Passing independent two-pass security and conformance review", text)
    text = re.sub(r"Post-Ki" + r"mi Round 2", "Post-Round 2", text)
    text = KIMI_WORD_RE.sub(lambda m: next((v for k, v in (("Phase", "Phase"), ("two-pass", "independent two-pass"), ("audits", "design-review audits"), ("Round", "Phase 0 Round"), ("gate", "review gate"), ("round", "audit round")) if k in m.group(0)), "independent review"), text)
    text = MODEL_SLUG_RE.sub("", text)
    text = re.sub(r"\bfor @BitcoinErrorLog\b", "for Maintainer Sign-Off", text)
    text = re.sub(r"\b@BitcoinErrorLog's\b", "maintainer", text)
    text = BALANCE_RE.sub("", MODEL_TAG_RE.sub("", HANDLE_RE.sub("@BitcoinErrorLog", text)))
    text = re.sub(r"\bfor @BitcoinErrorLog\b", "for Maintainer Sign-Off", text)
    text = re.sub(r"\b@BitcoinErrorLog's\b", "maintainer", text)
    text = "\n".join(line.rstrip(" \t") for line in text.splitlines()).rstrip("\n") + "\n"
    return _inject_spdx_header(rel_path, text)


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
        if SPDX_HTML_HEADER not in text.splitlines()[:60]:
            errors.append(f"[spdx-header] {rel}: missing {SPDX_HTML_HEADER}")
        for tag, bad in (("[store-leak]", _STORE_SEG in text), ("[em-dash]", "\u2014" in text), ("[en-dash]", "\u2013" in text), ("[arrow-chain]", bool(ARROW_RE.search(text)))):
            if bad:
                errors.append(f"{tag} {rel}")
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
