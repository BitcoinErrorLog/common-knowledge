# SPDX-License-Identifier: Apache-2.0
"""Tests verifying exported Phase 0 specs, SPDX headers, symlink containment, and public hygiene (A3, A7)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from ci.check_purity import _iter_repo_files
from scripts.export_specs import (
    EXPORTED_DOCS,
    SPDX_HTML_HEADER,
    export_all,
    transform_document,
    verify_exported_repo,
    verify_store_sync,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_exported_specs_exist_with_spdx_headers_ol15_and_reconciled_constants() -> None:
    for rel in EXPORTED_DOCS:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert SPDX_HTML_HEADER in txt.splitlines()[:60], f"missing SPDX header in {rel}"
    decisions = (REPO_ROOT / "docs/decisions.md").read_text(encoding="utf-8")
    plan = (REPO_ROOT / "plans/common-knowledge-phase-0.plan.md").read_text(encoding="utf-8")
    v1 = (REPO_ROOT / "docs/spec/common-knowledge-v1.md").read_text(encoding="utf-8")
    harnesses = (REPO_ROOT / "docs/spec/phase-0-harnesses.md").read_text(encoding="utf-8")
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")

    assert "### OL15:" in decisions and "apps/site/" in plan
    assert "2 <= N <= 104_857_600" in v1 and "298,119,168 B" in v1 and "596,238,336 B" in v1
    assert "bound_project_uri" not in v1
    assert "298,119,168 B" in harnesses and "596,238,336 B" in harnesses
    assert SPDX_HTML_HEADER in notices and "Copyright" in notices and "<year>" not in notices

    # Internal review notes must never be shipped in the public repository.
    removed_spec = REPO_ROOT / "docs/spec/ck-nexus-proposal-review.md"
    assert not removed_spec.exists() and not removed_spec.is_symlink()
    assert "docs/spec/ck-nexus-proposal-review.md" not in EXPORTED_DOCS

    spec_index = REPO_ROOT / "docs/spec/README.md"
    assert spec_index.is_file() and not spec_index.is_symlink()
    index_txt = spec_index.read_text(encoding="utf-8")
    assert SPDX_HTML_HEADER in index_txt.splitlines()[:10]
    for public_spec in (
        "common-knowledge-v1.md",
        "common-knowledge-v1.1.md",
        "common-knowledge-runtime-p2p.md",
        "core-wire-profile-v1.md",
        "phase-0-harnesses.md",
        "pubky-pkarr-architecture-grounding.md",
    ):
        assert f"({public_spec})" in index_txt
        assert (REPO_ROOT / "docs/spec" / public_spec).is_file()


def test_exported_specs_pass_links_formatting_and_optional_store_sync() -> None:
    assert verify_exported_repo(REPO_ROOT) == []
    if env_store := os.environ.get("CK_STORE_ROOT"):
        store_path = Path(env_store)
        if store_path.exists():
            assert verify_store_sync(store_path, REPO_ROOT) == []


def test_a7_repo_wide_privacy_and_operational_metadata_hygiene() -> None:
    """Assert ZERO files in the repository leak store paths, UUIDs, model slugs, PAT/balance notes, or real names."""
    store_pat = "/" + "cursor" + "/" + "stores" + "/"
    bc_re = re.compile("bc" + r"-[0-9a-f]{8}-")
    model_tag_re = re.compile(r"\[mod" + r"els?:")
    names = ("Jo" + "hn", "Carv" + "alho", "Vl" + "ad", "Nu" + "h", "Ald" + "ert", "Sa" + "mi", "Je" + "b", "Pub" + "chi")
    names_re = re.compile(r"\b(?:" + "|".join(names) + r")\b")
    ops_re = re.compile(
        r"@BitcoinErrorLog:\s*\"|mo" + r"onshot/|ki" + r"mi-k3\.1|ge" + r"mini-4-ne" + r"on|gr" + r"ok-4\.7"
        + r"|ki" + r"mi-co" + r"de|Mo" + r"onshot API balance|fine-grained " + r"PAT"
    )

    files, sym_errs = _iter_repo_files(REPO_ROOT)
    assert sym_errs == []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            txt = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        assert store_pat not in txt, f"store path leak in {rel}"
        assert not bc_re.search(txt), f"agent ID leak in {rel}"
        assert not model_tag_re.search(txt), f"model tag leak in {rel}"
        assert not names_re.search(txt), f"personal name leak in {rel}: {names_re.findall(txt)[:3]}"
        assert not ops_re.search(txt), f"internal operational/model metadata leak in {rel}: {ops_re.findall(txt)[:3]}"


def test_transform_sanitizes_quotes_headers_links_and_metadata() -> None:
    store_root = Path("/tmp/mock-archive-root")
    prefix = store_root.as_posix()
    raw = (
        "---\ncursor:\n  subagentId: \"test-sub\"\n---\n\n"
        "# Decisions\n\n"
        f"- **Answered:** Dec 20, 2026 ({'Jo' + 'hn'}: \"ok\")\n"
        f"See [`docs/decisions.md`]({prefix}/docs/decisions.md#ol9) and [`preferences.md`]({prefix}/preferences.md).\n"
    )
    out = transform_document("docs/decisions.md", raw, store_root=store_root)
    assert out.startswith(SPDX_HTML_HEADER)
    assert "- **Answered:** Dec 20, 2026 (Decision locked)" in out
    assert "[`docs/decisions.md`](decisions.md#ol9)" in out and "`preferences.md`" in out


def test_exporter_rejects_symlinks_and_regressions(tmp_path: Path) -> None:
    src, dst = tmp_path / "store", tmp_path / "repo"
    for rel in EXPORTED_DOCS:
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# Clean\n", encoding="utf-8")
    export_all(src, dst)
    assert verify_exported_repo(dst) == []

    (dst / "docs/decisions.md").unlink()
    (dst / "docs/decisions.md").symlink_to("/etc/hosts")
    assert any("[symlink]" in e for e in verify_exported_repo(dst))
    with pytest.raises((OSError, ValueError)):
        export_all(src, dst)
    (dst / "docs/decisions.md").unlink()

    (dst / "docs/decisions.md").write_text("# Bad\n[x](missing.md) \u2014 \u2013 a -> b\n", encoding="utf-8")
    joined = "\n".join(verify_exported_repo(dst))
    assert "[spdx-header]" in joined and "[broken-link]" in joined and "[em-dash]" in joined and "[en-dash]" in joined and "[arrow-chain]" in joined
