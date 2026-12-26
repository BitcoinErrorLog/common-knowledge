# SPDX-License-Identifier: Apache-2.0
"""Verify that every CLI command and flag documented in docs/VERIFY.md stays synchronized with ck_core.cli."""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path

from ck_core.cli import build_parser, main as ck_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent
VERIFY_MD = REPO_ROOT / "docs" / "VERIFY.md"
README_MD = REPO_ROOT / "README.md"

_BASH_BLOCK_RE = re.compile(r"```bash\s*\n(.*?)```", re.DOTALL)
_PLACEHOLDER_SUBS = {
    "<BT_SEEDER_HOST:51413>": "seed.common-knowledge.pubky.org:51413",
    "<HTTPS_MIRROR_BASE_URL>": "https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/",
    "<COORDINATOR_HTTPS_URL>": "https://coord.common-knowledge.pubky.org:8443",
    "<COORDINATOR_Z32_PUBKEY>": "siqi6jbkco7k3i5njfjgmpt5m3461crex8ya5h9wcryb93zhruay",
    "<COORDINATOR_TLS_CERT_SHA256>": "a" * 64,
    "<DATASET_MANIFEST_BLAKE3>": "b" * 64,
}


def _extract_shell_commands(md_text: str) -> list[str]:
    commands: list[str] = []
    for block in _BASH_BLOCK_RE.findall(md_text):
        buf = ""
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.endswith("\\"):
                buf += line[:-1].rstrip() + " "
            else:
                buf += line
                commands.append(buf.strip())
                buf = ""
        if buf.strip():
            commands.append(buf.strip())
    return commands


def _extract_ck_cli_argv(cmd: str) -> list[str] | None:
    for placeholder, sample in _PLACEHOLDER_SUBS.items():
        cmd = cmd.replace(placeholder, sample)
    tokens = shlex.split(cmd)
    for idx in range(len(tokens) - 2):
        if tokens[idx] == "-m" and tokens[idx + 1] == "ck_core.cli":
            return tokens[idx + 2 :]
    return None


def test_docs_verify_md_cli_commands_parse_without_drift() -> None:
    """Every python3 -m ck_core.cli invocation in docs/VERIFY.md must parse cleanly against ck_core.cli.build_parser()."""
    text = VERIFY_MD.read_text(encoding="utf-8")
    assert "Tier 1" in text and "Tier 2" in text
    assert "mirror.example.org" in text and "not" in text.lower()
    assert "--bt-peer" in text and "--https-mirror-url" in text and "--min-transfer-mbps" in text and "--transfer-timeout-sec" in text

    commands = _extract_shell_commands(text)
    cli_invocations = [argv for cmd in commands if (argv := _extract_ck_cli_argv(cmd)) is not None]
    assert len(cli_invocations) >= 7, f"Expected >= 7 ck_core.cli commands in docs/VERIFY.md, got {len(cli_invocations)}"

    parser = build_parser()
    subcommands_seen: set[tuple[str, ...]] = set()
    for argv in cli_invocations:
        ns = parser.parse_args(argv)
        assert hasattr(ns, "func"), f"Parsed command lacks handler: {argv}"
        cmd_key = tuple(tok for tok in argv[:2] if not tok.startswith("-"))
        subcommands_seen.add(cmd_key)

    assert ("verify",) in subcommands_seen or any(k[0] == "verify" for k in subcommands_seen)
    assert ("drill", "verify-receipts") in subcommands_seen
    assert ("spdx-check",) in subcommands_seen or any(k[0] == "spdx-check" for k in subcommands_seen)
    assert ("diloco", "arch-info") in subcommands_seen
    assert ("fit",) in subcommands_seen or any(k[0] == "fit" for k in subcommands_seen)
    assert ("parity", "verify") in subcommands_seen
    assert ("diloco", "worker") in subcommands_seen

    # Verify parity verify command in docs/VERIFY.md includes both required network locator flags and bandwidth/timeout config.
    parity_cmds = [argv for argv in cli_invocations if argv[:2] == ["parity", "verify"]]
    assert len(parity_cmds) == 1
    p_argv = parity_cmds[0]
    for required_flag in ("--checkpoint-dir", "--manifest", "--reference-trace", "--shard", "--probe-shard", "--bt-peer", "--https-mirror-url", "--min-transfer-mbps"):
        assert required_flag in p_argv, f"docs/VERIFY.md parity verify command missing {required_flag}"


def test_docs_verify_md_tier1_offline_commands_execute_cleanly(monkeypatch) -> None:
    """Execute Tier 1 offline CLI commands documented in docs/VERIFY.md against the live repository."""
    monkeypatch.chdir(REPO_ROOT)
    text = VERIFY_MD.read_text(encoding="utf-8")
    commands = _extract_shell_commands(text)

    executed = 0
    for cmd in commands:
        argv = _extract_ck_cli_argv(cmd)
        if argv is None:
            continue
        if argv[:2] in (["parity", "verify"], ["diloco", "worker"]):
            # Tier 2 requires external GPU / network shards; --help verifies live CLI entrypoint wiring.
            help_res = subprocess.run(
                [sys.executable, "-B", "-m", "ck_core.cli", *argv[:2], "--help"],
                cwd=str(REPO_ROOT),
                env={"PYTHONPATH": str(REPO_ROOT / "python")},
                capture_output=True,
                text=True,
                check=False,
            )
            assert help_res.returncode == 0, help_res.stderr
            continue
        rc = ck_cli_main(argv)
        assert rc == 0, f"Tier 1 docs/VERIFY.md command failed with rc={rc}: {argv}"
        executed += 1

    assert executed >= 5, f"Expected >= 5 executed Tier 1 CLI commands, ran {executed}"


def test_readme_quickstart_cli_commands_parse_without_drift() -> None:
    """Every python3 -m ck_core.cli invocation in README.md must also parse against ck_core.cli.build_parser()."""
    text = README_MD.read_text(encoding="utf-8")
    commands = _extract_shell_commands(text)
    cli_invocations = [argv for cmd in commands if (argv := _extract_ck_cli_argv(cmd)) is not None]
    assert len(cli_invocations) >= 3
    parser = build_parser()
    for argv in cli_invocations:
        ns = parser.parse_args(argv)
        assert hasattr(ns, "func"), f"README command lacks handler: {argv}"
