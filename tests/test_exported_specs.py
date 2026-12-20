# SPDX-License-Identifier: Apache-2.0
"""Tests verifying exported Phase 0 specs, relative link integrity, and formatting invariants."""

from __future__ import annotations

from pathlib import Path

from scripts.export_specs import (
    DEFAULT_STORE_ROOT,
    EXPORTED_DOCS,
    transform_document,
    verify_exported_repo,
    verify_store_sync,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_exported_specs_exist_and_capture_ol15() -> None:
    for rel in EXPORTED_DOCS:
        assert (REPO_ROOT / rel).is_file(), f"missing exported spec: {rel}"

    decisions = (REPO_ROOT / "docs/decisions.md").read_text(encoding="utf-8")
    plan = (REPO_ROOT / "plans/common-knowledge-phase-0.plan.md").read_text(encoding="utf-8")
    assert "### OL15:" in decisions
    assert "apps/site/" in plan


def test_exported_specs_pass_link_and_formatting_invariants() -> None:
    errors = verify_exported_repo(REPO_ROOT)
    assert errors == [], f"exported spec verification failed: {errors}"


def test_exported_specs_match_mounted_store_when_present() -> None:
    if not DEFAULT_STORE_ROOT.exists():
        return
    assert verify_store_sync(DEFAULT_STORE_ROOT, REPO_ROOT) == []


def test_transform_rewrites_exported_links_and_unwraps_store_only_links() -> None:
    store = Path("/cursor/stores/bc-01a2937e-ca76-76fd-9af0-e97ed1908a99")
    raw = (
        "---\n"
        "cursor:\n"
        '  subagentId: "bc-test-id"\n'
        "---\n\n"
        "# Sample\n\n"
        "See [`docs/decisions.md`](/cursor/stores/bc-01a2937e-ca76-76fd-9af0-e97ed1908a99/docs/decisions.md#ol9)\n"
        "and [`preferences.md`](/cursor/stores/bc-01a2937e-ca76-76fd-9af0-e97ed1908a99/preferences.md).\n"
    )
    out = transform_document("docs/spec/common-knowledge-runtime-p2p.md", raw, store_root=store)
    assert "subagentId" not in out
    assert "[`docs/decisions.md`](../decisions.md#ol9)" in out
    assert "`preferences.md`" in out
    assert "/cursor/stores/" not in out


def test_verify_exported_repo_catches_regressions(tmp_path: Path) -> None:
    for rel in EXPORTED_DOCS:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("# Clean\n", encoding="utf-8")

    assert verify_exported_repo(tmp_path) == []

    # Inject broken relative link, leftover store path, em dash, en dash, and arrow chain.
    bad = tmp_path / "docs/decisions.md"
    bad.write_text(
        "# Broken\n"
        "Broken [link](does-not-exist.md)\n"
        "Store /cursor/stores/abc/docs/decisions.md\n"
        "Dash \u2014 and \u2013 and a -> b\n",
        encoding="utf-8",
    )
    errs = verify_exported_repo(tmp_path)
    joined = "\n".join(errs)
    assert "[broken-link]" in joined
    assert "[store-leak]" in joined
    assert "[em-dash]" in joined
    assert "[en-dash]" in joined
    assert "[arrow-chain]" in joined
