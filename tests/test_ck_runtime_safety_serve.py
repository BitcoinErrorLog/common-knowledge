# SPDX-License-Identifier: Apache-2.0
"""Adversarial and conformance Round 3 tests for ck scrub, ck serve, and ck bm25."""

from __future__ import annotations

import base64, hashlib, http.server, json, math, os, stat, struct, subprocess, sys, threading, time
from pathlib import Path

import pytest

from ck_core.cli import build_parser, main as ck_main
from ck_runtime import scrub as scrub_mod, serve as serve_mod
from ck_runtime.bm25 import (
    DEFAULT_B, DEFAULT_K1, build_bm25_index, build_bm25_index_from_jsonl, load_bm25_index, query_bm25_index, tokenize_bm25,
)
from ck_runtime.scrub import (
    TESTNET_ZERO_SEED_PUBKEY, UCD_16_0_0_DERIVED_CORE_PROPS_SHA256, ScrubContainmentError,
    is_default_ignorable_unicode_16, load_bip39_word_index, load_unicode_16_default_ignorable_ranges,
    scrub_path, scrub_text, verify_unicode_16_table_integrity,
)
from ck_runtime.serve import (
    LoopbackUnixBridge, MAX_SUN_PATH_BYTES, PINNED_QWEN3_TEMPLATE_SHA256, ServeSecurityError, build_offline_env,
    build_opencode_env, build_serve_plan, detect_egress_wrapper, ensure_pinned_chat_template, is_strict_loopback_host,
    launch_serve, verify_local_chat_endpoint,
)


def _mini_gguf() -> bytes:
    _s = lambda x: struct.pack("<Q", len(x.encode("utf-8"))) + x.encode("utf-8")
    kvs = [("general.architecture", 8, _s("qwen3")), ("general.file_type", 4, struct.pack("<I", 0)), ("general.license", 8, _s("Apache-2.0")), ("general.alignment", 4, struct.pack("<I", 32))]
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, 1, len(kvs))
    for k, vt, rv in kvs:
        out += _s(k) + struct.pack("<I", vt) + rv
    out += _s("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 2, 2, 0, 0)
    return bytes(out) + b"\x00" * ((32 - (len(out) % 32)) % 32) + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)


# ---------------------------------------------------------------------------
# 1. ck scrub tests (Items 1, 2, 4, 5, 6a/6b/6c)
# ---------------------------------------------------------------------------

def test_scrub_ucd_16_and_bip39_pinned_data_integrity_and_smuggling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ranges, starts, digest = load_unicode_16_default_ignorable_ranges()
    assert digest == UCD_16_0_0_DERIVED_CORE_PROPS_SHA256 == verify_unicode_16_table_integrity()
    assert len(ranges) == 17 and len(starts) == 17 and sum(hi - lo + 1 for lo, hi in ranges) == 4174
    # External UCD file verification + fail-closed tamper/missing on pinned packaged UCD & BIP-39 files
    dcp = tmp_path / "DerivedCoreProperties-16.0.0.txt"
    dcp.write_text("\n".join(f"{lo:04X}..{hi:04X} ; Default_Ignorable_Code_Point" for lo, hi in ranges) + "\n", encoding="utf-8")
    assert verify_unicode_16_table_integrity(dcp) == UCD_16_0_0_DERIVED_CORE_PROPS_SHA256
    bad_dcp = tmp_path / "bad_dcp.txt"
    bad_dcp.write_text("00AD..00AD ; Default_Ignorable_Code_Point\n", encoding="utf-8")
    with pytest.raises(ScrubContainmentError, match="disagree"):
        verify_unicode_16_table_integrity(bad_dcp)
    monkeypatch.setenv("CK_UCD_DERIVED_CORE_PROPS", str(bad_dcp))
    with pytest.raises(ScrubContainmentError, match="SHA-256 mismatch"):
        load_unicode_16_default_ignorable_ranges()
    monkeypatch.setenv("CK_UCD_DERIVED_CORE_PROPS", str(tmp_path / "missing.txt"))
    with pytest.raises(ScrubContainmentError, match="unreadable"):
        load_unicode_16_default_ignorable_ranges()
    monkeypatch.delenv("CK_UCD_DERIVED_CORE_PROPS", raising=False)

    wmap = load_bip39_word_index()
    assert len(wmap) == 2048 and wmap["abandon"] == 0 and wmap["zoo"] == 2047
    bad_bip = tmp_path / "bad_bip39.txt"; bad_bip.write_text("abandon zoo\n", encoding="utf-8")
    with pytest.raises(ScrubContainmentError, match="SHA-256 mismatch"):
        load_bip39_word_index(bad_bip)

    for cp in (0x00AD, 0x034F, 0x061C, 0x115F, 0x17B4, 0x180B, 0x180E, 0x180F, 0x200B, 0x202E, 0x2065, 0x3164, 0xFE00, 0xFEFF, 0xFFA0, 0xFFF0, 0xFFF8, 0x1BCA0, 0x1D173, 0xE0000, 0xE0041, 0xE0100, 0xE0FFF):
        assert is_default_ignorable_unicode_16(cp)
    for cp in (0x0041, 0x0020, 0xFFF9, 0xFFFA, 0xFFFB, 0x13430, 0x1343F):
        assert not is_default_ignorable_unicode_16(cp)
    for smuggle in ("\u3164", "\uffa0", "\ufff0", "\U0001bca0", "\U0001d173", "\ufeff", "\U000e0041", "\u202e"):
        rules = {f.rule_id for f in scrub_text(f"tok = 'ghp_{smuggle}A1b2C3d4E5f6G7h8I9j0K1L2'\n")[0]}
        assert {"SCRUB-06", "SCRUB-03"}.issubset(rules)


def test_scrub_items_1_2_4_6_spdx_categories_deadline_redaction_and_lexer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    secret = "ghp_A1b2C3d4E5f6G7h8I9j0K1L2"

    # Item 6(b) + O(n) single-pass nested bracket folding (4,000 nested '[' must complete fast and still catch SCRUB-03!)
    for src in (
        "k = f\"ghp_{'A1b2' + 'C3d4E5f6G7h8I9j0K1L2'}\"\n",
        'tok = "ghp_" "A1b2C3d4E5f6G7h8I9j0K1L2"\n',
        'const t = `ghp_${"A1b2" + "C3d4E5f6G7h8I9j0K1L2"}`;\n',
        'const t2 = `ghp_${"A1"}${"b2C3d4E5f6G7h8I9j0K1L2"}`;\n',
        'const u = "https://example.com/" + "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1L2";\n',
        'const a = ["ghp_", "A1b2C3d4E5f6G7h8I9j0K1L2"].join("");\n',
        'broken syntax {{{[\ntok = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1L2"\n',
        'let t = concat!(\n  "ghp_",\n  r#"A1b2C3d4E5f6G7h8I9j0K1L2"#\n);\n',
    ):
        assert any(f.rule_id == "SCRUB-03" for f in scrub_text(src)[0]), f"missed View 3: {src}"
    t0_br = time.monotonic()
    nested_br = ("[" * 4000) + '["ghp_", "A1b2C3d4E5f6G7h8I9j0K1L2"].join("")' + ("]" * 4000)
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text(nested_br)[0]) and (time.monotonic() - t0_br) < 0.45
    # Verify inner array-fold loop respects deadline check on large array literals
    arr_big = "[" + ",".join('"a"' for _ in range(700)) + "]"
    chk_stages: list[str] = []
    orig_chk = scrub_mod._check_deadline
    def _rec_chk(dl: float, st: str) -> None:
        chk_stages.append(st); orig_chk(dl, st)
    monkeypatch.setattr(scrub_mod, "_check_deadline", _rec_chk)
    scrub_text(arr_big)
    monkeypatch.undo()
    assert "View 3 array fold" in chk_stages

    # View 4: single %XX escape, newline-split Base64, 0x hex, 64-hex under digest field name still decoded, depth-4 fail-closed
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text("tok = 'ghp%5FA1b2C3d4E5f6G7h8I9j0K1L2'\n")[0])
    b64_raw = base64.b64encode(secret.encode()).decode()
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text(f'x = "{b64_raw[:12]}\n{b64_raw[12:]}"')[0])
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text(f'x = 0x{secret.encode().hex()}')[0])
    sec32_hex = (secret + "XXXX").encode().hex()
    assert len(sec32_hex) == 64 and any(f.rule_id == "SCRUB-03" for f in scrub_text(f"artifact_sha256: {sec32_hex}\n")[0])
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text(f'{{"sha256": "{sec32_hex}"}}')[0])
    d4 = secret.encode()
    for _ in range(4):
        d4 = base64.b64encode(d4)
    assert any(f.rule_id == "SCRUB-06" and f.action == "reject" for f in scrub_text(f'x = "{d4.decode()}"')[0])

    # Item 6(a) + spaced constructors: Ed25519PrivateKey . from_private_bytes, bytes . fromhex, Buffer . from, camelCase, BIP-39
    upper64 = "ABCDEF0123456789" * 4
    valid_bip39_12 = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
    invalid_bip39_prose = "abandon ability able about above absent absorb abstract absurd abuse access accident"
    for leak in (
        f'key = "{upper64}"', f'wallet = "{upper64}"', f'{{"my_key": "{("a" * 64)}"}}',
        f'{{"user_seed": "{upper64}"}}', f'sk = "0x{("c" * 64)}"',
        f'const myPrivateKey = "{upper64}";', f'const userSecretKey = "{upper64}";',
        f'let walletSeed = "{upper64}";', f'let signingKey = "{upper64}";', f'MY_PRIVATE_KEY = "{upper64}"',
        'Ed25519PrivateKey . from_private_bytes(raw_key_32_bytes)',
        f'bytes . fromhex("{("a" * 64)}")', f'Buffer . from("{("b" * 64)}", "hex")',
        'SigningKey.from_bytes(b"0123456789abcdef0123456789abcdef")',
        valid_bip39_12,
    ):
        assert any(f.rule_id == "SCRUB-01" for f in scrub_text(leak)[0]), f"missed SCRUB-01: {leak}"
    assert not any(f.rule_id == "SCRUB-01" for f in scrub_text(invalid_bip39_prose)[0])
    assert not any(f.rule_id == "SCRUB-01" for f in scrub_text(f'disk_hash = "{upper64}"')[0])
    for bad_rel in ("recovery.key", "keys/sample_recovery.key", "id.pkarr", "tls.pem", "node.key"):
        assert any(f.rule_id == "SCRUB-01" and f.action == "reject" for f in scrub_text("harmless\n", rel_file=bad_rel)[0])

    # Clean non-printable binary digests pass
    clean_doc = json.dumps({"bundle_merkle_blake3": upper64, "artifact_sha256": "b" * 64, "homeserver": TESTNET_ZERO_SEED_PUBKEY, "contact": "dev@example.com", "license": "Apache-2.0"})
    assert scrub_text(clean_doc, rel_file="meta.json")[0] == []

    # Item 1: SCRUB-07 source-extension lock (cannot override .py/.java to dataset!), unknown ext fail-closed, & real provenance digest verification
    real_commit = "0123456789abcdef0123456789abcdef01234567"
    py_body = "def f(): return 1\n"
    py_sha256 = hashlib.sha256(py_body.encode("utf-8")).hexdigest()
    assert any(f.rule_id == "SCRUB-07" and f.action == "reject" for f in scrub_text("# SPDX-License-Identifier: CC-BY-4.0\nprint(1)\n", rel_file="mod.py", license_category="dataset_and_base_weights")[0])
    assert any(f.rule_id == "SCRUB-07" and f.action == "reject" for f in scrub_text("// SPDX-License-Identifier: CC-BY-4.0\nclass A {}\n", rel_file="A.java", license_category="dataset_and_base_weights")[0])
    assert any(f.rule_id == "SCRUB-07" and f.action == "reject" for f in scrub_text(py_body, rel_file="headerless.py", license_category="dataset_and_base_weights")[0])
    assert any(f.rule_id == "SCRUB-07" and f.action == "reject" for f in scrub_text("class A {}\n", rel_file="A.java")[0])
    assert any(f.rule_id == "SCRUB-07" and f.action == "reject" for f in scrub_text("println 1\n", rel_file="unknown.groovy")[0])
    # Dummy commit SHA ("a"*40) or mismatched/missing digest MUST fail closed!
    for bad_prov in (
        {"origin_commit_sha": "a" * 40, "license_spdx": "MIT", "file_sha256": py_sha256},
        {"origin_commit_sha": real_commit, "license_spdx": "MIT"},
        {"origin_commit_sha": real_commit, "license_spdx": "MIT", "file_sha256": "0" * 64},
        {"origin_commit_sha": real_commit, "license_spdx": "CC-BY-4.0", "file_sha256": py_sha256},
    ):
        assert any(f.rule_id == "SCRUB-07" for f in scrub_text(py_body, rel_file="headerless.py", provenance=bad_prov)[0])
    assert scrub_text("# SPDX-License-Identifier: Apache-2.0\ndef f(): return 1\n", rel_file="ok.py")[0] == []
    assert scrub_text(py_body, rel_file="headerless.py", provenance={"origin_commit_sha": real_commit, "license_spdx": "MIT", "file_sha256": py_sha256})[0] == []
    assert scrub_text('{"license_spdx": "CC-BY-4.0"}\n', rel_file="dataset.json")[0] == []
    assert any(f.rule_id == "SCRUB-07" for f in scrub_text('{"license_spdx": "CC-BY-NC-4.0"}\n', rel_file="dataset.json")[0])
    src_p, prov_p = tmp_path / "ext.py", tmp_path / "prov.json"
    src_txt = "x = 1\n"
    src_p.write_text(src_txt, encoding="utf-8")
    prov_p.write_text(json.dumps({"origin_commit_sha": real_commit, "license_spdx": "Apache-2.0", "file_sha256": hashlib.sha256(src_txt.encode()).hexdigest()}), encoding="utf-8")
    assert ck_main(["scrub", str(src_p), "--preview", "--license-category", "dataset_and_base_weights"]) == 1
    _ = capsys.readouterr()
    assert ck_main(["scrub", str(src_p), "--preview", "--provenance-json", str(prov_p)]) == 0
    _ = capsys.readouterr()

    # SCRUB-02, SCRUB-03, SCRUB-05 (encoded), SCRUB-08 (no suppression)
    assert any(f.rule_id == "SCRUB-02" for f in scrub_text(f"{TESTNET_ZERO_SEED_PUBKEY}:sessioncookie12345")[0])
    assert any(f.rule_id == "SCRUB-02" for f in scrub_text("code = AB12-CD34-EF56\n")[0])
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text("k = 'sk-proj-AbCdEf0123456789GhIjKlMn'\n")[0])
    enc_path = base64.b64encode(b"/Users/operator/secret/repo").decode()
    assert any(f.rule_id == "SCRUB-05" and f.action == "reject" for f in scrub_text(f'p = "{enc_path}"')[0])
    for s8 in ('{"salted": false, "answer_sha256": "' + ("1" * 64) + '"}', '{"unsalted": true, "expected_output_blake3": "' + ("2" * 64) + '"}'):
        assert any(f.rule_id == "SCRUB-08" and f.action == "reject" for f in scrub_text(s8)[0])

    # Item 3: Sub-line 500 ms BIP-39 deadline + rewrite suppression on limit failure + ast.parse MemoryError guard
    long_bip_line = "# /Users/alice/work " + ("abandon ability able about " * 35000) + "\n"
    t0_bip = time.monotonic()
    fs_bip, rw_bip = scrub_text(long_bip_line, max_cpu_ms=80.0)
    assert (time.monotonic() - t0_bip) < 0.45 and any(f.rule_id == "SCRUB-06" and f.view == "resource_limit" for f in fs_bip) and rw_bip == long_bip_line
    deep_ast = "x = " + " + ".join('"a"' for _ in range(80)) + "\n"
    assert any(f.rule_id == "SCRUB-06" and f.view == "resource_limit" for f in scrub_text(deep_ast)[0])
    monkeypatch.setattr(scrub_mod.ast, "parse", lambda *a, **kw: (_ for _ in ()).throw(MemoryError("ast OOM")))
    fs_oom, rw_oom = scrub_text("x = '/Users/alice/a'\n")
    assert any(f.rule_id == "SCRUB-06" and f.view == "resource_limit" for f in fs_oom) and rw_oom == "x = '/Users/alice/a'\n"
    monkeypatch.undo()
    for stage_input, trip_at in (
        ("x = " + " + ".join('"abc"' for _ in range(12)) + "\n", 18),
        (f'a = "{b64_raw}"\nb = "{b64_raw}"\nc = "{b64_raw}"\n', 14),
        ("hello /Users/alice/a\n" * 5, 4),
    ):
        calls = [0]
        def _tick(limit: int = trip_at) -> float:
            calls[0] += 1
            return 1000.0 if calls[0] < limit else 2000.0
        monkeypatch.setattr(scrub_mod.time, "monotonic", _tick)
        fs, rw_l = scrub_text(stage_input)
        assert any(f.rule_id == "SCRUB-06" and f.action == "reject" and f.view == "resource_limit" for f in fs) and rw_l == stage_input
    monkeypatch.undo()

    # Item 4: Secret-safe preview excerpts AND detail redaction (even an invalid SPDX line carrying a secret NEVER leaks!)
    nsec_tok = "nsec1" + ("q" * 58)
    hex64_tok = "deadbeef" * 8
    sess_tok = f"{TESTNET_ZERO_SEED_PUBKEY}:secretcookie987654"
    spdx_secret = "ghp_Z9y8X7w6V5u4T3s2R1q0P9o8"
    leak_file = tmp_path / "mixed_secrets.txt"
    leak_file.write_text(
        f"# SPDX-License-Identifier: {spdx_secret}\n"
        f"/Users/bob/work {secret} {nsec_tok}\n"
        f"myPrivateKey = '{hex64_tok}' {sess_tok}\n"
        f"{valid_bip39_12}\n",
        encoding="utf-8",
    )
    assert ck_main(["scrub", str(leak_file), "--preview"]) == 1
    out_raw = capsys.readouterr().out
    rep_sec = json.loads(out_raw)
    assert rep_sec["diffs"]["mixed_secrets.txt"] == ["<diff suppressed: file contains rejected secrets>"]
    for forbidden in (secret, spdx_secret, nsec_tok, hex64_tok, "secretcookie987654", valid_bip39_12):
        assert forbidden not in out_raw, f"secret leaked into preview stdout: {forbidden}"


def test_scrub_preview_apply_dir_fd_containment_and_macos_root_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    d = tmp_path / "pkg"
    d.mkdir()
    f = d / "notes.txt"
    orig = "Path /Users/devbox/work and IP 192.168.1.42 and email ops@corp.test\n"
    f.write_text(orig, encoding="utf-8")
    mtime_before = f.stat().st_mtime_ns

    assert ck_main(["scrub", str(d), "--preview"]) == 1
    assert f.read_text(encoding="utf-8") == orig and f.stat().st_mtime_ns == mtime_before
    rep = json.loads(capsys.readouterr().out)
    assert rep["preview"] is True and rep["applied"] is False and "notes.txt" in rep["diffs"]

    res = scrub_path(d, preview=False, apply_rewrites=True)
    assert res["applied"] is True and res["clean"] is True and res["post_apply_findings"] == []

    # Item 6(c): dir_fd macOS depth-1 /var -> private/var exempted ONLY on darwin; child symlink fails closed
    real_open, real_close, real_readlink = os.open, os.close, os.readlink
    def _fake_open(p: object, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if p == "/":
            return 100
        if p == "var" and dir_fd == 100:
            raise OSError("ELOOP on /var")
        if p == "private" and dir_fd == 100:
            return 101
        if p == "var" and dir_fd == 101:
            return 102
        if p == "folders" and dir_fd == 102:
            return 103
        if p == "evil_link":
            raise OSError("ELOOP on child symlink")
        return 104
    monkeypatch.setattr(scrub_mod.sys, "platform", "darwin")
    monkeypatch.setattr(scrub_mod.os, "open", _fake_open)
    monkeypatch.setattr(scrub_mod.os, "close", lambda fd: None)
    monkeypatch.setattr(scrub_mod.os, "readlink", lambda p, *, dir_fd=None: "private/var" if (p == "var" and dir_fd == 100) else "elsewhere")
    assert scrub_mod._open_dir_chain_nofollow(Path("/var/folders/x")) == 104
    with pytest.raises(ScrubContainmentError, match="symlink"):
        scrub_mod._open_dir_chain_nofollow(Path("/var/evil_link/x"))
    monkeypatch.undo()
    assert os.open is real_open and os.close is real_close and os.readlink is real_readlink

    # Unreadable directory, symlink, hardlink, FIFO fail closed via dir_fd
    locked = d / "locked"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        if os.geteuid() != 0:
            with pytest.raises(ScrubContainmentError, match="unreadable directory"):
                scrub_path(d, preview=True)
    finally:
        locked.chmod(0o755)
    outside = tmp_path / "out.txt"
    outside.write_text("clean\n", encoding="utf-8")
    for setup in (lambda: (d / "sym").symlink_to(outside), lambda: os.link(outside, d / "hlink"), lambda: os.mkfifo(d / "pipe")):
        setup()
        with pytest.raises(ScrubContainmentError):
            scrub_path(d, preview=True)
        for nm in ("sym", "hlink", "pipe"):
            if (d / nm).exists() or (d / nm).is_symlink():
                (d / nm).unlink()


# ---------------------------------------------------------------------------
# 2. ck serve tests (Item 3 mandatory zero-egress, OpenCode env, strict loopback, live netns bridge)
# ---------------------------------------------------------------------------

def test_serve_mandatory_zero_egress_opencode_env_and_live_netns_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model_p = tmp_path / "qwen3.gguf"
    model_p.write_bytes(_mini_gguf())
    ck_home, oc_out = tmp_path / "ck_home", tmp_path / "opencode.json"

    # Strict loopback ONLY (including rejecting whitespace-padded hosts!)
    assert is_strict_loopback_host("127.0.0.1") and is_strict_loopback_host("::1")
    for bad_host in ("0.0.0.0", "localhost", "127.0.0.2", "192.168.1.10", "::", " 127.0.0.1", "127.0.0.1\n", "::1 "):
        assert not is_strict_loopback_host(bad_host)
        with pytest.raises(ServeSecurityError):
            build_serve_plan(model_path=model_p, host=bad_host, ck_home=ck_home)

    # Item 3: --allow-host-netns & --allow-lan removed from CLI (exit 2); missing wrapper fails closed in build_serve_plan & launch_serve
    for bad_flag in ("--allow-lan", "--allow-host-netns"):
        with pytest.raises(SystemExit) as e_f:
            ck_main(["serve", "--model", str(model_p), bad_flag, "--dry-run"])
        assert e_f.value.code == 2
    monkeypatch.setattr(serve_mod, "detect_egress_wrapper", lambda *a, **kw: None)
    with pytest.raises(ServeSecurityError, match="zero-egress wrapper"):
        build_serve_plan(model_path=model_p, ck_home=ck_home)
    monkeypatch.undo()
    with pytest.raises(ServeSecurityError, match="zero-egress wrapper"):
        launch_serve({"egress_isolated": False, "egress_isolation_kind": None, "host": "127.0.0.1", "_llama_bin": sys.executable, "_exec_argv": [sys.executable], "_exec_env": {}})
    with pytest.raises(ServeSecurityError, match="zero-egress wrapper"):
        launch_serve({"egress_isolated": True, "egress_isolation_kind": "bwrap", "host": "127.0.0.1", "_llama_bin": sys.executable, "_exec_argv": [sys.executable], "_exec_env": {}})

    # Hardcoded template SHA-256 mismatch & symlinked model fail closed
    with pytest.raises(ServeSecurityError, match="SHA-256"):
        ensure_pinned_chat_template(ck_home, expected_sha256="0" * 64)
    sym_model = tmp_path / "sym.gguf"
    sym_model.symlink_to(model_p)
    with pytest.raises(ServeSecurityError, match="symlink"):
        build_serve_plan(model_path=sym_model, ck_home=ck_home)

    # Item 6: Hardened minimal bwrap (NO --ro-bind / /!), isolated unshare (--mount-proc + tmpfs), broad macOS (deny network-outbound)
    for bad_plan in (
        {"egress_isolated": True, "egress_isolation_kind": "bwrap", "host": "127.0.0.1", "_llama_bin": sys.executable, "_exec_argv": ["/usr/bin/bwrap", "--ro-bind", "/", "/", sys.executable], "_exec_env": {}},
        {"egress_isolated": True, "egress_isolation_kind": "unshare", "host": "127.0.0.1", "_llama_bin": sys.executable, "_exec_argv": ["/usr/bin/unshare", "-rn", "--", sys.executable], "_exec_env": {}},
        {"egress_isolated": True, "egress_isolation_kind": "sandbox-exec", "host": "127.0.0.1", "_llama_bin": sys.executable, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network-outbound (remote ip))", sys.executable], "_exec_env": {}},
    ):
        with pytest.raises(ServeSecurityError, match="unhardened"):
            launch_serve(bad_plan)
    probed_cmds: list[list[str]] = []
    class _Proc:
        def __init__(self, rc: int) -> None:
            self.returncode = rc
    def _fake_probe(cmd: list[str], *a: object, **kw: object) -> _Proc:
        probed_cmds.append(list(cmd))
        return _Proc(1 if "--proc" in cmd else 0)
    monkeypatch.setattr(serve_mod.sys, "platform", "linux")
    monkeypatch.setattr(serve_mod.shutil, "which", lambda n: f"/usr/bin/{n}" if n in {"bwrap", "unshare"} else None)
    monkeypatch.setattr(serve_mod.subprocess, "run", _fake_probe)
    fb_kind, fb_argv = detect_egress_wrapper(ck_home, ro_bind_paths=[model_p]) or ("", [])
    assert fb_kind == "unshare" and "--mount-proc" in fb_argv and "tmpfs /run" in " ".join(fb_argv)
    monkeypatch.setattr(serve_mod.subprocess, "run", lambda *a, **kw: _Proc(0))
    extra_sock_dir = tmp_path / "sd"
    opt_prefix = tmp_path / "opt_llama"
    (opt_prefix / "bin").mkdir(parents=True); (opt_prefix / "lib").mkdir(parents=True)
    opt_bin = opt_prefix / "bin" / "llama-server"
    opt_bin.write_text(f"#!{sys.executable}\nimport sys; sys.exit(0)\n", encoding="utf-8"); opt_bin.chmod(0o755)
    bw_kind, bw_argv = detect_egress_wrapper(ck_home, extra_bind_dirs=[extra_sock_dir], ro_bind_paths=[model_p, model_p]) or ("", [])
    assert bw_kind == "bwrap" and "--tmpfs" in bw_argv and bw_argv.count(str(model_p.resolve())) == 2 and str(ck_home) in bw_argv and str(extra_sock_dir) in bw_argv
    assert not any(bw_argv[i : i + 3] == ["--ro-bind", "/", "/"] for i in range(len(bw_argv)))
    opt_plan = build_serve_plan(model_path=model_p, ck_home=ck_home, llama_server_bin=str(opt_bin))
    assert str(opt_bin.resolve()) in opt_plan["argv"] and str((opt_prefix / "lib").resolve()) in opt_plan["argv"]
    assert not any(opt_plan["argv"][i : i + 3] in (["--ro-bind", "/", "/"], ["--ro-bind", "/tmp", "/tmp"], ["--ro-bind", "/etc", "/etc"]) for i in range(len(opt_plan["argv"])))
    # Bare command name resolved via PATH (shutil.which) also binds non-/usr binary + lib/
    monkeypatch.setattr(serve_mod.shutil, "which", lambda n: str(opt_bin) if n == "llama-server" else (f"/usr/bin/{n}" if n in {"bwrap", "unshare"} else None))
    path_plan = build_serve_plan(model_path=model_p, ck_home=ck_home, llama_server_bin="llama-server")
    assert str(opt_bin.resolve()) in path_plan["argv"] and str((opt_prefix / "lib").resolve()) in path_plan["argv"]
    monkeypatch.setattr(serve_mod.sys, "platform", "darwin")
    monkeypatch.setattr(serve_mod.shutil, "which", lambda n: "/usr/bin/sandbox-exec" if n == "sandbox-exec" else None)
    mac_kind, mac_argv = detect_egress_wrapper(ck_home, host="127.0.0.1", port=9001) or ("", [])
    assert mac_kind == "sandbox-exec" and "(deny network-outbound)" in mac_argv[2] and "(allow network-outbound" not in mac_argv[2]
    monkeypatch.undo()

    # Plan checks + OpenCode CK_LOCAL_API_KEY env wiring (mock wrapper only if host lacks userns)
    host_wrapper = detect_egress_wrapper(ck_home, ro_bind_paths=[model_p])
    if host_wrapper is None:
        monkeypatch.setattr(serve_mod, "detect_egress_wrapper", lambda *a, **kw: ("unshare", ["/usr/bin/unshare", "-r", "-n", "-m", "-p", "-f", "--mount-proc", "--"]))
    plan = build_serve_plan(model_path=model_p, ctx_size=8192, ck_home=ck_home, write_opencode_config=oc_out, reasoning="auto")
    tok = Path(plan["token_path"]).read_text(encoding="utf-8").strip()
    oc_env = build_opencode_env(ck_home, {"http_proxy": "http://1.2.3.4:8080"})
    assert oc_env["CK_LOCAL_API_KEY"] == tok and "http_proxy" not in oc_env and plan["opencode_api_key_env"] == "CK_LOCAL_API_KEY"
    assert tok not in " ".join(plan["_exec_argv"]) and plan["_exec_env"]["LLAMA_API_KEY"] == tok and plan["egress_isolated"] is True
    assert stat.S_IMODE((ck_home / "runtime").stat().st_mode) == 0o700 and stat.S_IMODE(Path(plan["token_path"]).stat().st_mode) == 0o600
    assert plan["chat_template_sha256"] == PINNED_QWEN3_TEMPLATE_SHA256
    assert json.loads(oc_out.read_text(encoding="utf-8"))["provider"]["ck-local"]["options"] == {"baseURL": "http://127.0.0.1:8787/v1", "apiKey": "{env:CK_LOCAL_API_KEY}"}
    assert ck_main(["serve", "--model", str(model_p), "--ctx", "4096", "--ck-home", str(ck_home), "--dry-run"]) == 0
    assert '"common-knowledge.serve-plan.v1"' in capsys.readouterr().out
    monkeypatch.undo()

    # Live netns AF_UNIX bridge E2E authenticated with build_opencode_env(ck_home)["CK_LOCAL_API_KEY"]
    if sys.platform.startswith("linux") and host_wrapper is not None and host_wrapper[0] in {"bwrap", "unshare"}:
        sock_path = ck_home / "runtime" / "live_test.sock"
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        srv_script = tmp_path / "unix_http_server.py"
        srv_script.write_text(
            "import http.server, json, os, socket, socketserver, sys\n"
            "sock_path, tok = sys.argv[1], sys.argv[2]\n"
            "try:\n    socket.create_connection(('1.1.1.1', 443), timeout=1); raise SystemExit(99)\n"
            "except OSError:\n    pass\n"
            "if os.path.exists(sock_path): os.unlink(sock_path)\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')\n"
            "    def do_POST(self):\n"
            "        _ = self.rfile.read(int(self.headers.get('Content-Length', '0')))\n"
            "        if self.headers.get('Authorization') != f'Bearer {tok}':\n            self.send_response(401); self.end_headers(); return\n"
            "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
            "        self.wfile.write(json.dumps({'choices': [{'message': {'content': 'netns-pong'}}]}).encode())\n"
            "    def log_message(self, *a): pass\n"
            "class UHTTP(socketserver.UnixStreamServer):\n    allow_reuse_address = True\n"
            "UHTTP(sock_path, H).serve_forever()\n",
            encoding="utf-8",
        )
        live_ro = [model_p, Path(sys.executable), Path(sys.executable).resolve(), Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), srv_script]
        live_wrapper = detect_egress_wrapper(ck_home, ro_bind_paths=live_ro)
        assert live_wrapper is not None
        child = subprocess.Popen([*live_wrapper[1], sys.executable, str(srv_script), str(sock_path), tok])
        bridge = LoopbackUnixBridge("127.0.0.1", 0, sock_path)
        bridge.start()
        try:
            for _ in range(50):
                if sock_path.exists():
                    break
                time.sleep(0.05)
            assert sock_path.exists(), "netns AF_UNIX server failed to bind"
            probe = verify_local_chat_endpoint(f"http://127.0.0.1:{bridge.port}", oc_env["CK_LOCAL_API_KEY"])
            assert probe["health_status"] == 200 and probe["chat_response"]["choices"][0]["message"]["content"] == "netns-pong"
            with pytest.raises(ServeSecurityError, match="HTTP 401"):
                verify_local_chat_endpoint(f"http://127.0.0.1:{bridge.port}", "wrong-token")
            import socket as _sock
            active_cli = _sock.create_connection(("127.0.0.1", bridge.port), timeout=2.0)
            active_cli.settimeout(2.0); time.sleep(0.1); bridge.close()
            try:
                closed_ok = active_cli.recv(64) == b""
            except (TimeoutError, OSError) as exc:
                closed_ok = not isinstance(exc, TimeoutError)
            finally:
                active_cli.close()
            assert closed_ok is True
        finally:
            bridge.close(); child.kill(); child.wait(timeout=5)

        long_home = tmp_path / ("long_segment_" * 12) / "ck_home"
        fake_srv, mode_out = tmp_path / "fake_llama_srv.py", long_home / "runtime" / "sock_mode.txt"
        fake_srv.write_text(f"#!{sys.executable}\nimport os, socket, stat, sys\nsp = sys.argv[sys.argv.index('--host') + 1]\ns = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\ns.bind(sp); s.listen(1)\nopen({str(mode_out)!r}, 'w').write(oct(stat.S_IMODE(os.lstat(sp).st_mode)))\ns.close()\n", encoding="utf-8")
        fake_srv.chmod(0o755)
        with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as _ps:
            _ps.bind(("127.0.0.1", 0)); free_port = int(_ps.getsockname()[1])
        long_plan = build_serve_plan(model_path=model_p, port=free_port, ck_home=long_home, llama_server_bin=str(fake_srv))
        sock_p, temp_sd = Path(str(long_plan["unix_socket_path"])), Path(str(long_plan["_temp_sock_dir"]))
        assert len(os.fsencode(sock_p)) <= MAX_SUN_PATH_BYTES and stat.S_IMODE(temp_sd.stat().st_mode) == 0o700
        sock_p.symlink_to(model_p)
        with pytest.raises(ServeSecurityError, match="symlinked unix socket"):
            launch_serve(long_plan)
        sock_p.unlink()
        assert launch_serve(long_plan) == 0 and mode_out.read_text(encoding="utf-8").strip() == "0o600"
        assert not sock_p.exists() and not temp_sd.exists()
    else:
        class _H(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.headers.get("Authorization") != f"Bearer {tok}":
                    self.send_response(401); self.end_headers(); return
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode())
            def log_message(self, *a: object) -> None: pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            probe = verify_local_chat_endpoint(f"http://127.0.0.1:{srv.server_address[1]}", oc_env["CK_LOCAL_API_KEY"])
            assert probe["health_status"] == 200 and probe["chat_response"]["choices"][0]["message"]["content"] == "pong"
        finally:
            srv.shutdown(); srv.server_close()

    env = build_offline_env({"http_proxy": "http://1.2.3.4:8080", "PATH": "/usr/bin"})
    assert "http_proxy" not in env and env["HF_HUB_OFFLINE"] == "1"


# ---------------------------------------------------------------------------
# 3. ck bm25 tests (independent numerical oracle, tie-break, safe I/O, unified ck parser)
# ---------------------------------------------------------------------------

def test_bm25_numerical_oracle_tiebreak_safe_io_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (DEFAULT_K1, DEFAULT_B) == (1.5, 0.75)
    assert {"ephemeraltestnet", "ephemeral", "testnet", "bundle_merkle_blake3", "blake3"}.issubset(set(tokenize_bm25("EphemeralTestnet bundle_merkle_blake3")))
    oracle_corpus = [
        {"doc_id": "d1", "title": "", "source": "s", "text": "alpha beta alpha"},
        {"doc_id": "d2", "title": "", "source": "s", "text": "alpha gamma"},
        {"doc_id": "d3", "title": "", "source": "s", "text": "delta epsilon zeta"},
    ]
    oidx = build_bm25_index(oracle_corpus, k1=1.5, b=0.75)
    avgdl, idf_a = 8.0 / 3.0, math.log(1.0 + (3.0 - 2.0 + 0.5) / 2.5)
    exp_d1 = idf_a * 5.0 / (2.0 + 1.5 * (0.25 + 0.75 * (3.0 / avgdl)))
    exp_d2 = idf_a * 2.5 / (1.0 + 1.5 * (0.25 + 0.75 * (2.0 / avgdl)))
    ohits = query_bm25_index(oidx, "alpha", top_k=3)
    assert [h["doc_id"] for h in ohits] == ["d1", "d2"] and abs(ohits[0]["score"] - exp_d1) < 1e-11 and abs(ohits[1]["score"] - exp_d2) < 1e-11

    corpus = [{"doc_id": cid, "title": "Pubky", "source": "s", "text": "pubky homeserver storage path"} for cid in ("doc-c", "doc-a", "doc-b")]
    jsonl_p, idx_p = tmp_path / "c.jsonl", tmp_path / "bm25.json"
    jsonl_p.write_text("\n".join(json.dumps(r) for r in corpus) + "\n", encoding="utf-8")
    assert ck_main(["bm25", "index", "--input", str(jsonl_p), "--out", str(idx_p)]) == 0
    _ = capsys.readouterr()
    assert ck_main(["bm25", "query", "--index", str(idx_p), "--query", "pubky homeserver", "--top-k", "3", "--max-tokens", "8"]) == 0
    assert [h["doc_id"] for h in json.loads(capsys.readouterr().out)["hits"]] == ["doc-a", "doc-b"]
    sym_idx = tmp_path / "sym_bm25.json"; sym_idx.symlink_to(idx_p)
    with pytest.raises(ValueError, match="symlink"):
        load_bm25_index(sym_idx)
    with pytest.raises(ValueError, match="symlink"):
        build_bm25_index_from_jsonl(sym_idx, tmp_path / "o.json")
    tampered = json.loads(idx_p.read_text(encoding="utf-8")); tampered["k1"] = 2.0
    idx_p.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="index_blake3"):
        load_bm25_index(idx_p)
    assert {"fit", "lora", "merge", "scrub", "serve", "bm25"}.issubset(set(build_parser()._subparsers._group_actions[0].choices))  # type: ignore[union-attr]
