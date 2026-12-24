# SPDX-License-Identifier: Apache-2.0
"""Adversarial tests for OL17 decontamination: unified budget, 18-token floor, full BIP-39, UCD 16.0.0 pin, and redacted preview."""

from __future__ import annotations

import base64, hashlib, json, os, time
from pathlib import Path

import blake3, pytest

from ck_core.cli import main as ck_cli_main
from ck_eval.decontaminate import (
    MIN_SUBSEQ_FLOOR, TESTNET_KNOWN_PUBKEY, UNICODE_16_TABLES_BLAKE3,
    Budget, DecontaminationIndex, check_decontamination, compute_unicode16_tables_blake3,
    expand_composed_views, get_bip39_word_to_idx, normalize_code_tokens, preview_scrub,
    scan_file_safe, scrub_text, winnow_fingerprints,
)


def _valid_bip39_from_entropy(ent_hex: str) -> str:
    """Derive a genuine checksum-valid official BIP-39 English mnemonic from 128-bit entropy."""
    wlist = [w for w, _ in sorted(get_bip39_word_to_idx().items(), key=lambda kv: kv[1])]
    ent = bytes.fromhex(ent_hex)
    cs = hashlib.sha256(ent).digest()[0] >> 4
    bits = (int.from_bytes(ent, "big") << 4) | cs
    return " ".join(wlist[(bits >> (11 * (11 - i))) & 0x7FF] for i in range(12))


def _sealed_tasks() -> list[dict[str, object]]:
    long_py_ref = "\n".join([f"cfg_{i} = ({i} + 1) * 2" for i in range(22)] + [
        "def compute_aligned_bucket(step_val, stride):",
        "    if step_val < 0 or stride <= 0:",
        "        raise ValueError('bad')",
        "    aligned = (step_val // stride) * stride",
        "    return f's{aligned:012d}'",
    ])
    return [
        {
            "task_id": "pb-py-long", "pool": "pool_b", "language": "python",
            "prompt": "Compute Pubky aligned step bucket from long 27-line reference.",
            "reference_solution": long_py_ref, "expected_output": "PUBKY_ORACLE_ANSWER_987654321",
        },
        {
            "task_id": "pb-py-arith", "pool": "pool_b", "language": "python",
            "prompt": "Evaluate polynomial accumulator formula.",
            "reference_solution": "total = (alpha + beta) * (gamma - delta) + (eps * zeta) - eta + theta\n",
            "expected_output": "ARITH_ORACLE_123456",
        },
        {
            "task_id": "pb-py-short", "pool": "pool_b", "language": "python",
            "prompt": "Short sub-18-token helper.",
            "reference_solution": "def tiny_add(a, b):\n    return a + b\n",
            "expected_output": "SHORT_ORACLE_999",
        },
        {
            "task_id": "pb-rs-01", "pool": "pool_b", "language": "rust",
            "prompt": "Validate Pubky cursor with derive attribute.",
            "reference_solution": "#[derive(Debug)]\npub fn check_cursor(p: i64, l: usize) -> Result<usize, &'static str> {\n    if p < 0 || l == 0 || l > 1000 { return Err(\"bad\"); }\n    Ok(l)\n}\n",
            "expected_output": "RUST_EXPECTED_HEX_OUTPUT_777",
        },
        {
            "task_id": "pb-ts-01", "pool": "pool_b", "language": "typescript",
            "prompt": "Class with JS private field.",
            "reference_solution": "export class B {\n  #p = '/pub';\n  go(s: string, i: string) { if (!s || !i) throw new Error('x'); return `${this.#p}/${s}/${i}`; }\n}\n",
            "expected_output": "TS_SHORT_ANS",
        },
    ]


class _CountdownBudget(Budget):
    """Deterministic test budget expiring after exactly `limit_calls` check_time() calls."""

    def __init__(self, limit_calls: int) -> None:
        super().__init__(deadline=time.monotonic() + 60.0)
        self.limit_calls = limit_calls
        self.calls = 0

    def check_time(self) -> bool:
        self.calls += 1
        if self.exceeded or self.calls > self.limit_calls:
            self.exceeded = True
            return False
        return True


def test_18_token_floor_arithmetic_window_trivial_repeat_and_auto_lang() -> None:
    assert MIN_SUBSEQ_FLOOR == 18
    idx = DecontaminationIndex.from_sealed_tasks(_sealed_tasks(), k=5, w=4)

    # 5-line function copied from a 27-line sealed ref into a 60-line doc MUST be caught under auto.
    pad = "\n".join(f"pad_{i} = {i} + 1" for i in range(60))
    copied = (
        "# SPDX-License-" + "Identifier: Apache-2.0\n" + pad + "\n"
        "def renamed_bucket(x, s):\n    if x < 0 or s <= 0:\n        raise ValueError('no')\n    a = (x // s) * s\n    return f'q{a:012d}'\n"
    )
    res = check_decontamination(copied, idx, language="auto")
    assert res["contaminated"] is True and any(h["reason"] == "short_snippet_ast_match" and h["task_id"] == "pb-py-long" for h in res["hits"])

    # OL17-7b: Genuine >=18-token arithmetic formula holdout snippet MUST be caught!
    arith_toks = normalize_code_tokens("total = (alpha + beta) * (gamma - delta) + (eps * zeta) - eta + theta\n", "python")
    assert len(arith_toks) >= 18
    arith_cand = "# SPDX-License-" + "Identifier: Apache-2.0\n" + pad + "\nout = (x1 + x2) * (x3 - x4) + (x5 * x6) - x7 + x8\n"
    r_arith = check_decontamination(arith_cand, idx, language="python")
    assert r_arith["contaminated"] is True and any(h["task_id"] == "pb-py-arith" for h in r_arith["hits"])

    # OL17-7b: <18-token reference requires exact full-reference match; trivial `x = 0` x 18 does NOT false-positive.
    short_ok = "# SPDX-License-" + "Identifier: Apache-2.0\n" + pad + "\ndef my_sum(u, v):\n    return u + v\n"
    assert any(h["task_id"] == "pb-py-short" for h in check_decontamination(short_ok, idx, language="python")["hits"])
    repeat_idx = DecontaminationIndex.from_sealed_tasks([{"task_id": "pb-rep", "pool": "pool_b", "language": "python", "prompt": "p", "reference_solution": "x = 0\n" * 20, "expected_output": "REP_999"}])
    rep_cand = "# SPDX-License-" + "Identifier: Apache-2.0\n" + ("y = 1\n" * 20) + "\ndef uniq():\n    return 42\n"
    assert not any(h["reason"] == "short_snippet_ast_match" for h in check_decontamination(rep_cand, repeat_idx, language="python")["hits"])

    # `#` preserved in Rust #[derive] & JS #private; clean unrelated code stays clean.
    assert "#" in normalize_code_tokens("#[derive(Debug)]\npub struct A { x: i32 }", "rust")
    assert "#" in normalize_code_tokens("class C { #secret = 1; }", "typescript")
    clean = "# SPDX-License-" + "Identifier: Apache-2.0\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    assert check_decontamination(clean, idx, language="auto")["clean"] is True


def test_unified_budget_post_expansion_winnowing_scrub_and_pre_parse_limits() -> None:
    idx = DecontaminationIndex.from_sealed_tasks(_sealed_tasks(), k=5, w=4)

    # OL17-7a: Pre-parse line ceiling fails closed before ast.parse!
    huge_lines = "# SPDX-License-" + "Identifier: Apache-2.0\n" + ("a = 1\n" * 25_001)
    r_lines = check_decontamination(huge_lines, idx, language="python")
    assert r_lines["contaminated"] is True and any(h["reason"] == "budget_exceeded" for h in r_lines["hits"])

    # OL17-7a: Tight budget expiring inside winnow_fingerprints marks budget.exceeded fail-closed!
    b_win = _CountdownBudget(limit_calls=1)
    winnow_fingerprints([f"T{i}" for i in range(60)], k=5, w=4, budget=b_win)
    assert b_win.exceeded is True

    # OL17-7a: Post-expansion tight deadline (view expansion succeeds, expires inside winnowing/matching) fails closed!
    sample = "# SPDX-License-" + "Identifier: Apache-2.0\n" + "\n".join(f"v_{i} = {i} + 1" for i in range(25)) + "\n"
    probe_b = _CountdownBudget(limit_calls=10_000)
    precomp = expand_composed_views(sample, budget=probe_b)
    assert precomp[2] is False and not probe_b.exceeded
    b_post = _CountdownBudget(limit_calls=probe_b.calls)
    r_to = check_decontamination(sample, idx, language="python", run_scrub=False, _budget=b_post)
    assert b_post.exceeded is True and r_to["contaminated"] is True and any(h["reason"] == "budget_exceeded" for h in r_to["hits"])

    # OL17-7a: Post-expansion tight deadline inside SCRUB-01..08 scanning (with precomputed non-exceeded views) fails closed!
    b_scrub = _CountdownBudget(limit_calls=0)
    f_to = scrub_text(sample, _precomputed_views=precomp, _budget=b_scrub)
    assert b_scrub.exceeded is True and any(f.rule_id == "SCRUB-06" and "during SCRUB scan" in f.message for f in f_to)


def test_full_2048_bip39_checksum_uppercase_ucd16_pin_and_composed_views() -> None:
    assert compute_unicode16_tables_blake3() == UNICODE_16_TABLES_BLAKE3
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text("\U0001ccd6KIAIOSFODNN7EXAMPLE"))

    w2i = get_bip39_word_to_idx()
    assert len(w2i) == 2048 and "galaxy" in w2i and "zoo" in w2i
    gz_mnem = _valid_bip39_from_entropy("7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f7f")
    assert any(f.rule_id == "SCRUB-01" for f in scrub_text(gz_mnem))
    assert any(f.rule_id == "SCRUB-01" for f in scrub_text(gz_mnem.upper()))
    parts = gz_mnem.split()
    bad_cs = " ".join(parts[:-1] + ["abandon" if parts[-1] != "abandon" else "ability"])
    assert not any(f.rule_id == "SCRUB-01" for f in scrub_text(bad_cs))

    assert any(f.rule_id == "SCRUB-06" and "budget" in f.message for f in scrub_text('x = (((("A" * 16) * 16) * 16) * 16)\n'))
    assert any(f.rule_id == "SCRUB-06" and "budget" in f.message for f in scrub_text("hello world\n" * 20, max_cpu_ms=-1))

    b64_ign = base64.b64encode(("ghp_\u3164" + "C" * 24).encode()).decode()
    assert {"SCRUB-03", "SCRUB-06"}.issubset({f.rule_id for f in scrub_text(f't = "{b64_ign}"')})
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text('t = "ghp_" "F" "GGGGGGGGGGGGGGGGGGGGGGGG"\n'))
    assert any(f.rule_id == "SCRUB-03" for f in scrub_text('const T: &str = concat!("ghp_", "JJJJJJJJJJJJJJJJJJJJJJJJ");'))


def test_scrub_cli_redacted_preview_omits_raw_diff_and_root_dir_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f_sess = scrub_text(f"{TESTNET_KNOWN_PUBKEY}:sess_cookie_9999")
    assert any(f.rule_id == "SCRUB-02" for f in f_sess) and all(f.to_dict()["snippet"] == "[REDACTED]" for f in f_sess)

    # OL17-7d: preview_scrub MUST omit raw unredacted diff & rewritten_preview by default,
    # AND MUST NEVER echo raw rejected secrets even when include_redacted_text=True!
    secret_tok = "ghp_SecretLeakToken999999999999999999"
    secret_doc = "# SPDX-License-" + f"Identifier: Apache-2.0\nhost = 'box.local'\ntok = '{secret_tok}'\n"
    prev_def = preview_scrub(secret_doc, require_permissive_spdx=True)
    assert prev_def["clean"] is False and prev_def["diff_line_count"] == 0
    assert "diff" not in prev_def and "rewritten_preview" not in prev_def
    assert secret_tok not in json.dumps(prev_def) and "box.local" not in json.dumps(prev_def)

    prev_inc = preview_scrub(secret_doc, require_permissive_spdx=True, include_redacted_text=True)
    assert prev_inc["diff"] == "" and prev_inc.get("diff_suppressed_for_safety") is True
    assert secret_tok not in json.dumps(prev_inc)

    # Benign rewrite-only doc (no rejected/secret findings) emits unified diff when include_redacted_text=True.
    benign_rw_doc = "# SPDX-License-" + "Identifier: Apache-2.0\nhost = 'box.local'\n"
    prev_rw_def = preview_scrub(benign_rw_doc, require_permissive_spdx=True)
    assert prev_rw_def["clean"] is False and prev_rw_def["diff_line_count"] > 0 and "diff" not in prev_rw_def
    prev_rw_inc = preview_scrub(benign_rw_doc, require_permissive_spdx=True, include_redacted_text=True)
    assert "box.local" in prev_rw_inc["diff"] and "localhost" in prev_rw_inc["rewritten_preview"]

    # CLI `ck scrub --preview` also omits raw diff by default and catches private prompts + escapes!
    root = tmp_path / "workspace"
    root.mkdir()
    prompt_txt = "Compute Pubky aligned step bucket from long 27-line reference."
    prm_b3 = blake3.blake3(prompt_txt.encode()).hexdigest()
    prm_file = root / "prompts.json"
    prm_file.write_text(json.dumps([prompt_txt]), encoding="utf-8")
    leak_file = root / "leak.py"
    leak_file.write_text("# SPDX-License-" + f"Identifier: Apache-2.0\nh = '0x{prm_b3[:32]}'\ntok = '{secret_tok}'\n", encoding="utf-8")
    assert ck_cli_main(["scrub", "--target", str(leak_file), "--private-prompts", str(prm_file), "--root-dir", str(root), "--preview"]) == 2
    raw_cli = capsys.readouterr().out
    out = json.loads(raw_cli)
    assert "diff" not in out and "rewritten_preview" not in out and secret_tok not in raw_cli
    assert any(f["rule_id"] == "SCRUB-08" for f in out["findings"])

    assert ck_cli_main(["scrub", "--target", str(leak_file), "--root-dir", str(root), "--preview", "--include-redacted-text"]) == 2
    out_inc = json.loads(capsys.readouterr().out)
    assert "diff" in out_inc and "rewritten_preview" in out_inc

    outside = tmp_path / "outside.py"
    outside.write_text("# SPDX-License-" + "Identifier: Apache-2.0\nx = 1\n", encoding="utf-8")
    assert ck_cli_main(["scrub", "--target", str(outside), "--root-dir", str(root), "--preview"]) == 2
    fifo_p = root / "p.fifo"
    os.mkfifo(fifo_p)
    with pytest.raises(ValueError, match="non-regular"):
        scan_file_safe(fifo_p, root_dir=root)
