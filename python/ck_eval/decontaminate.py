# SPDX-License-Identifier: Apache-2.0
"""AST-winnowing decontamination and unified-budget four-view SCRUB-01..SCRUB-08 leakage scanner."""

from __future__ import annotations

import ast, base64, difflib, hashlib, io, keyword, re, time, tokenize, urllib.parse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.jcs import canonicalize_jcs
from ck_eval.sandbox import SandboxSecurityError, open_regular_nofollow
from ck_runtime import scrub as _canonical_scrub
from ck_runtime.scrub import (
    BIP39_ENGLISH_WORDLIST_SHA256,
    TESTNET_ZERO_SEED_PUBKEY as TESTNET_KNOWN_PUBKEY,
    UCD_16_0_0_DERIVED_CORE_PROPS_SHA256,
    UNICODE_16_NFKC_DELTA,
    apply_unicode_16_nfkc,
    is_default_ignorable_unicode_16 as is_default_ignorable,
    load_bip39_word_index as get_bip39_word_to_idx,
    load_unicode_16_default_ignorable_ranges,
)

CANONICAL_SCRUB_ENGINE = _canonical_scrub.scrub_text

DEFAULT_WINNOW_K, DEFAULT_WINNOW_W = 5, 4
DEFAULT_AST_JACCARD_THRESHOLD, DEFAULT_SHINGLE_K, DEFAULT_SHINGLE_JACCARD_THRESHOLD = 0.20, 5, 0.15
DEFAULT_SHORT_SNIPPET_MIN_TOKENS, MIN_SUBSEQ_FLOOR, MIN_STRUCTURAL_DIVERSITY = 18, 18, 3
MAX_DECODE_DEPTH, MAX_EXPANDED_BYTES, MAX_AST_INPUT_BYTES, MAX_AST_INPUT_LINES = 3, 2 * 1024 * 1024, 1_048_576, 25_000
MAX_AST_NODES, MAX_AST_DEPTH, MAX_FOLDED_STR_LEN, MAX_CPU_MS = 50_000, 128, 8_192, 500

UCD_16_VERSION = "16.0.0"
UCD_16_DERIVED_CORE_PROPERTIES_SHA256 = UCD_16_0_0_DERIVED_CORE_PROPS_SHA256
UNICODE_16_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = load_unicode_16_default_ignorable_ranges()[0]
UNICODE_16_TABLES_BLAKE3 = "5a1042a32729baec898c41e00f43c5671d0ba09384410846f0b8e0b6ecfc6fb9"
BIP39_ENGLISH_SHA256 = BIP39_ENGLISH_WORDLIST_SHA256

_RUST_KW: frozenset[str] = frozenset({
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
    "use", "where", "while", "Ok", "Err", "Some", "None", "Result", "Option", "Vec", "String", "str",
    "u8", "u16", "u32", "u64", "usize", "i32", "i64", "bool",
})
_TS_KW: frozenset[str] = frozenset({
    "as", "async", "await", "break", "case", "catch", "class", "const", "continue", "default",
    "delete", "do", "else", "enum", "export", "extends", "false", "finally", "for", "from",
    "function", "if", "implements", "import", "in", "instanceof", "interface", "let", "new",
    "null", "number", "object", "of", "private", "protected", "public", "readonly", "return",
    "static", "string", "super", "switch", "this", "throw", "true", "try", "type", "typeof",
    "undefined", "unknown", "var", "void", "while", "yield", "boolean", "Promise", "Record",
})
_PUNCT_TOKENS: frozenset[str] = frozenset({"(", ")", "{", "}", "[", "]", ",", ";", ".", ":"})
_TRIVIAL_TOKENS: frozenset[str] = _PUNCT_TOKENS | {"ID", "NUM", "STR", "="}

_PY_FALLBACK_RE = re.compile(
    r"""(?P<comment>\#[^\n]*)|(?P<string>\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
    r"""|(?P<number>0[xXbBoO][0-9A-Fa-f_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)|(?P<ident>[A-Za-z_][A-Za-z0-9_]*)"""
    r"""|(?P<op>==|!=|<=|>=|->|:=|\*\*|//|<<|>>|\+=|-=|\*=|/=|[{}()\[\].,;:+\-*/%&|^~!<>?=@])""",
)
_CSTYLE_TOK_RE = re.compile(
    r"""(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|(?P<string>b?r\#*"[\s\S]*?"\#*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)"""
    r"""|(?P<number>0[xXbBoO][0-9A-Fa-f_]+|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?)|(?P<ident>[A-Za-z_$][A-Za-z0-9_$]*)"""
    r"""|(?P<op>===|!==|==|!=|<=|>=|=>|->|::|\.\.\.|\.\.=|\.\.|&&|\|\||<<|>>|\+=|-=|\*=|/=|[{}()\[\].,;:+\-*/%&|^~!<>?=@#])""",
)
_B64_CHUNK_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])(?:[A-Za-z0-9+/_-]{4}[\r\n]*){3,}[A-Za-z0-9+/_=-]{0,4}(?![A-Za-z0-9+/_=-])")
_HEX_CHUNK_RE = re.compile(r"(?<![0-9a-fA-F])(?:0[xX])?([0-9a-fA-F]{16,})(?![0-9a-fA-F])")
_HEX_BYTE_ARRAY_RE = re.compile(r"(?:0[xX][0-9a-fA-F]{2}\s*,\s*){5,}0[xX][0-9a-fA-F]{2}")
_PCT_ENCODED_RE = re.compile(r"(?:[A-Za-z0-9._~-]*%[0-9a-fA-F]{2}[A-Za-z0-9._~%-]*)+")
_JS_STR_CONCAT_RE = re.compile(r"""(["'])((?:\\.|[^\\])*?)\1\s*\+\s*(["'])((?:\\.|[^\\])*?)\3""")
_JS_TEMPLATE_RE, _JS_TEMPLATE_INTERP_RE = re.compile(r"""`((?:\\.|[^`\\])*)`"""), re.compile(r"""\$\{\s*(["'])((?:\\.|[^\\])*?)\1\s*\}""")
_RUST_CONCAT_RE, _FROM_CHARCODE_RE = re.compile(r"""concat!\s*\(([^)]{1,1024})\)"""), re.compile(r"""String\.fromCharCode\s*\(([0-9,\s]{1,512})\)""")
_REDACT_RULES: frozenset[str] = frozenset({"SCRUB-01", "SCRUB-02", "SCRUB-03", "SCRUB-04", "SCRUB-05", "SCRUB-08"})
_SECRET_RULES: frozenset[str] = frozenset({"SCRUB-01", "SCRUB-02", "SCRUB-03", "SCRUB-08"})


@dataclass
class Budget:
    """Single unified wall-clock deadline and expanded-byte ceiling across all 4 scrub/decontam views."""
    deadline: float
    max_bytes: int = MAX_EXPANDED_BYTES
    used_bytes: int = 0
    exceeded: bool = False

    def check_time(self) -> bool:
        if self.exceeded or time.monotonic() > self.deadline:
            self.exceeded = True
            return False
        return True

    def consume(self, n_bytes: int) -> bool:
        if not self.check_time() or self.used_bytes + n_bytes > self.max_bytes:
            self.exceeded = True
            return False
        self.used_bytes += n_bytes
        return True


@dataclass(frozen=True)
class ScrubFinding:
    rule_id: str
    view: str
    severity: str
    message: str
    snippet: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"rule_id": self.rule_id, "view": self.view, "severity": self.severity, "message": self.message, "snippet": "[REDACTED]" if self.rule_id in _REDACT_RULES else self.snippet[:64]}


def compute_unicode16_tables_blake3() -> str:
    ranges, _, digest = load_unicode_16_default_ignorable_ranges()
    doc = {
        "ucd_version": UCD_16_VERSION,
        "derived_core_properties_sha256": digest,
        "default_ignorable_ranges": [[lo, hi] for lo, hi in ranges],
        "nfkc_delta": {f"U+{cp:04X}": ch for cp, ch in sorted(UNICODE_16_NFKC_DELTA.items())},
    }
    return blake3.blake3(canonicalize_jcs(doc)).hexdigest()


def strip_default_ignorables(text: str, budget: Budget | None = None) -> tuple[str, list[int]]:
    """Strip canonical ck_runtime.scrub UCD 16.0.0 Default_Ignorable_Code_Point chars and apply Unicode 16.0.0 NFKC."""
    if budget is not None and not budget.check_time():
        return "", []
    kept, stripped = [], []
    for i, ch in enumerate(text):
        if budget is not None and (i & 4095) == 0 and not budget.check_time():
            return "", stripped
        cp = ord(ch)
        if is_default_ignorable(cp):
            stripped.append(cp)
        else:
            kept.append(ch)
    out = apply_unicode_16_nfkc("".join(kept))
    if budget is not None and not budget.consume(len(out.encode("utf-8"))):
        return "", stripped
    return out, stripped


def _try_decode_b64(token: str) -> str | None:
    compact = re.sub(r"[\r\n]+", "", token)
    if len(compact) < 12 or len(compact) % 4 == 1 or re.fullmatch(r"[0-9a-fA-F]+", compact):
        return None
    padded = compact + "=" * ((4 - len(compact) % 4) % 4)
    cands: list[bytes] = []
    if re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", padded):
        try: cands.append(base64.b64decode(padded, validate=True))
        except Exception: pass
    if re.fullmatch(r"[A-Za-z0-9_-]+={0,2}", padded):
        try: cands.append(base64.urlsafe_b64decode(padded))
        except Exception: pass
    for raw in cands:
        if len(raw) < 6:
            continue
        try: dec = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError: continue
        if sum(1 for c in dec if c.isprintable() or c in "\r\n\t") / len(dec) >= 0.85:
            return dec
    return None


def _try_decode_hex(hex_str: str) -> str | None:
    if len(hex_str) % 2 != 0 or len(hex_str) < 16:
        return None
    try: dec = bytes.fromhex(hex_str).decode("utf-8", errors="strict")
    except (ValueError, UnicodeDecodeError): return None
    return dec if len(dec) >= 6 and sum(1 for c in dec if c.isprintable() or c in "\r\n\t") / len(dec) >= 0.85 else None


def _eval_py_const_str(node: ast.AST, depth: int = 0) -> tuple[str | None, bool]:
    if depth > MAX_AST_DEPTH:
        return None, True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (None, True) if len(node.value) > MAX_FOLDED_STR_LEN else (node.value, False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lv, lb = _eval_py_const_str(node.left, depth + 1)
        rv, rb = _eval_py_const_str(node.right, depth + 1)
        if lb or rb: return None, True
        if lv is not None and rv is not None:
            return (None, True) if len(lv) + len(rv) > MAX_FOLDED_STR_LEN else (lv + rv, False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        ls, lb = _eval_py_const_str(node.left, depth + 1)
        rs, rb = _eval_py_const_str(node.right, depth + 1)
        if lb or rb: return None, True
        if ls is not None and isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and not isinstance(node.right.value, bool):
            n = node.right.value
            return (None, True) if n < 0 or len(ls) * n > MAX_FOLDED_STR_LEN else (ls * n, False)
        if rs is not None and isinstance(node.left, ast.Constant) and isinstance(node.left.value, int) and not isinstance(node.left.value, bool):
            n = node.left.value
            return (None, True) if n < 0 or len(rs) * n > MAX_FOLDED_STR_LEN else (rs * n, False)
    if isinstance(node, ast.JoinedStr):
        parts, total = [], 0
        for v in node.values:
            val, b = _eval_py_const_str(v.value if isinstance(v, ast.FormattedValue) else v, depth + 1)
            if b: return None, True
            if val is None: return None, False
            total += len(val)
            if total > MAX_FOLDED_STR_LEN: return None, True
            parts.append(val)
        return "".join(parts), False
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            sep, sb = _eval_py_const_str(node.func.value, depth + 1)
            if sb: return None, True
            if sep is not None:
                elems, total = [], 0
                for e in node.args[0].elts:
                    ev, eb = _eval_py_const_str(e, depth + 1)
                    if eb: return None, True
                    if ev is None: return None, False
                    total += len(ev) + len(sep)
                    if total > MAX_FOLDED_STR_LEN: return None, True
                    elems.append(ev)
                return sep.join(elems), False
        if node.func.attr == "decode" and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) and node.func.value.func.id == "bytes" and len(node.func.value.args) == 1:
            arr = node.func.value.args[0]
            if isinstance(arr, (ast.List, ast.Tuple)) and len(arr.elts) <= MAX_FOLDED_STR_LEN and all(isinstance(e, ast.Constant) and isinstance(e.value, int) and 0 <= e.value <= 255 for e in arr.elts):
                try: return bytes(int(e.value) for e in arr.elts).decode("utf-8"), False
                except UnicodeDecodeError: return None, False
    return None, False


def fold_ast_string_constants(text: str, budget: Budget | None = None) -> tuple[str, bool]:
    """Unified-budget AST/JS/Rust string constant folder preserving surrounding key/assignment context."""
    if budget is not None and not budget.check_time():
        return "", True
    cur = _JS_TEMPLATE_RE.sub(lambda m: '"' + _JS_TEMPLATE_INTERP_RE.sub(lambda im: im.group(2), m.group(1)) + '"' if "${" in m.group(1) else m.group(0), text)
    if budget is not None and not budget.check_time():
        return "", True
    cur = _RUST_CONCAT_RE.sub(lambda m: '"' + "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1))) + '"' if '"' in m.group(1) else m.group(0), cur)
    for _ in range(16):
        if budget is not None and not budget.check_time():
            return "", True
        nxt = _JS_STR_CONCAT_RE.sub(lambda m: '"' + m.group(2) + m.group(4) + '"', cur)
        if nxt == cur:
            break
        cur = nxt

    def _fold_cc(m: re.Match[str]) -> str:
        try:
            nums = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
            if nums and len(nums) <= 512 and all(0 <= n <= 0x10FFFF for n in nums):
                return '"' + "".join(chr(n) for n in nums) + '"'
        except ValueError:
            pass
        return m.group(0)

    cur = _FROM_CHARCODE_RE.sub(_fold_cc, cur)
    if budget is not None and not budget.check_time():
        return "", True

    py_lines: list[str] = []
    budget_hit = False
    if len(cur.encode("utf-8")) > MAX_AST_INPUT_BYTES or cur.count("\n") > MAX_AST_INPUT_LINES or (budget is not None and not budget.check_time()):
        if budget is not None: budget.exceeded = True
        return "", True
    try:
        tree = ast.parse(cur)
        for nodes, node in enumerate(ast.walk(tree), 1):
            if nodes > MAX_AST_NODES or (budget is not None and (nodes & 255) == 0 and not budget.check_time()):
                budget_hit = True
                break
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                val, b = _eval_py_const_str(node.value)
                if b: budget_hit = True; break
                if val is not None and len(val) >= 4:
                    tgt = ast.unparse(node.targets[0]) if isinstance(node, ast.Assign) and node.targets else (ast.unparse(node.target) if isinstance(node, ast.AnnAssign) else "")
                    py_lines.append(f'{tgt} = "{val}"')
            elif isinstance(node, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call)):
                val, b = _eval_py_const_str(node)
                if b: budget_hit = True; break
                if val is not None and len(val) >= 4:
                    py_lines.append(val)
    except RecursionError:
        budget_hit = True
    except SyntaxError:
        pass

    out = cur + ("\n" + "\n".join(dict.fromkeys(py_lines)) if py_lines else "")
    if budget is not None and not budget.consume(len(out.encode("utf-8"))):
        return "", True
    if budget_hit and budget is not None:
        budget.exceeded = True
    return out, budget_hit


def _decode_inline_once(text: str, budget: Budget | None = None) -> list[tuple[str, str]]:
    views: list[tuple[str, str]] = []
    if budget is not None and not budget.check_time():
        return views
    if "%" in text and _PCT_ENCODED_RE.search(text):
        u = urllib.parse.unquote(text)
        if u != text: views.append(("url", u))
    if budget is not None and not budget.check_time():
        return views
    if _HEX_BYTE_ARRAY_RE.search(text):
        def _sub_ba(m: re.Match[str]) -> str:
            try:
                dec = bytes(int(h, 16) for h in re.findall(r"0[xX]([0-9a-fA-F]{2})", m.group(0))).decode("utf-8", errors="strict")
                return '"' + dec + '"' if all(c.isprintable() or c in "\r\n\t" for c in dec) else m.group(0)
            except UnicodeDecodeError:
                return m.group(0)
        ba = _HEX_BYTE_ARRAY_RE.sub(_sub_ba, text)
        if ba != text: views.append(("hexbytes", ba))
    if budget is not None and not budget.check_time():
        return views
    hx_changed = False
    def _sub_hx(m: re.Match[str]) -> str:
        nonlocal hx_changed
        if budget is not None and not budget.check_time(): return m.group(0)
        if (d := _try_decode_hex(m.group(1))) is not None:
            hx_changed = True; return d
        return m.group(0)
    hx = _HEX_CHUNK_RE.sub(_sub_hx, text)
    if hx_changed: views.append(("hex", hx))
    b64_changed = False
    def _sub_b64(m: re.Match[str]) -> str:
        nonlocal b64_changed
        if budget is not None and not budget.check_time(): return m.group(0)
        if (d := _try_decode_b64(m.group(0))) is not None:
            b64_changed = True; return d
        return m.group(0)
    b64 = _B64_CHUNK_RE.sub(_sub_b64, text)
    if b64_changed: views.append(("base64", b64))
    return views


def expand_composed_views(
    text: str, *, budget: Budget | None = None, max_depth: int = MAX_DECODE_DEPTH,
    max_expanded_bytes: int = MAX_EXPANDED_BYTES, max_cpu_ms: int = MAX_CPU_MS,
) -> tuple[list[tuple[str, str]], list[int], bool]:
    """Compose all 4 views iteratively under one unified wall-clock and expanded-byte Budget."""
    b = budget if budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=max_expanded_bytes)
    all_stripped: list[int] = []
    if not b.consume(len(text.encode("utf-8"))):
        return [("view1_raw", text[:4096]), ("view2_nfkc", "")], [], True

    v2, cps0 = strip_default_ignorables(text, budget=b)
    all_stripped.extend(cps0)
    views: list[tuple[str, str]] = [("view1_raw", text), ("view2_nfkc", v2)]
    seen: set[str] = {text, v2}
    if b.exceeded:
        return views, all_stripped, True

    v4, _ = fold_ast_string_constants(v2, budget=b)
    if v4 and v4 not in seen:
        seen.add(v4)
        views.append(("view4_ast_folded", v4))
    if b.exceeded:
        return views, all_stripped, True

    queue: deque[tuple[str, int]] = deque([(v2, 0), *(([(v4, 0)]) if v4 and v4 != v2 else [])])
    while queue and b.check_time():
        cur, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for kind, dec_raw in _decode_inline_once(cur, budget=b):
            if not b.check_time():
                return views, all_stripped, True
            dec_nfkc, cps = strip_default_ignorables(dec_raw, budget=b)
            all_stripped.extend(cps)
            if b.exceeded:
                return views, all_stripped, True
            dec_folded, _ = fold_ast_string_constants(dec_nfkc, budget=b)
            if b.exceeded:
                return views, all_stripped, True
            for suffix, cand in ((f"view3_{kind}_d{depth + 1}", dec_nfkc), (f"view3_{kind}_ast_d{depth + 1}", dec_folded)):
                if cand and cand not in seen:
                    seen.add(cand)
                    views.append((suffix, cand))
                    queue.append((cand, depth + 1))
    return views, all_stripped, b.exceeded


def normalize_code_tokens(source: str, language: str = "python", budget: Budget | None = None) -> list[str]:
    if budget is not None and not budget.check_time():
        return []
    lang = language.lower().strip()
    if lang in {"python", "py"}:
        tokens: list[str] = []
        try:
            for idx, tok in enumerate(tokenize.generate_tokens(io.StringIO(source).readline)):
                if budget is not None and (idx & 255) == 0 and not budget.check_time():
                    return tokens
                tt, ts = tok.type, tok.string
                if tt in {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}:
                    continue
                if tt == tokenize.NAME: tokens.append(ts if keyword.iskeyword(ts) else "ID")
                elif tt == tokenize.NUMBER: tokens.append("NUM")
                elif tt in {tokenize.STRING, getattr(tokenize, "FSTRING_START", -1), getattr(tokenize, "FSTRING_MIDDLE", -1), getattr(tokenize, "FSTRING_END", -1)}: tokens.append("STR")
                elif tt == tokenize.OP: tokens.append(ts)
            if tokens:
                return tokens
        except (tokenize.TokenError, IndentationError):
            pass
        rx, kw = _PY_FALLBACK_RE, set(keyword.kwlist)
    elif lang in {"rust", "rs"}:
        rx, kw = _CSTYLE_TOK_RE, _RUST_KW
    else:
        rx, kw = _CSTYLE_TOK_RE, _TS_KW
    out: list[str] = []
    for idx, m in enumerate(rx.finditer(source)):
        if budget is not None and (idx & 255) == 0 and not budget.check_time():
            return out
        g = m.lastgroup
        if g == "comment": continue
        if g == "string": out.append("STR")
        elif g == "number": out.append("NUM")
        elif g == "ident": out.append(m.group(0) if m.group(0) in kw else "ID")
        elif g == "op": out.append(m.group(0))
    return out


def rolling_kgram_hashes(tokens: Sequence[str], k: int = DEFAULT_WINNOW_K, budget: Budget | None = None) -> list[int]:
    if k < 1: raise ValueError(f"k must be >= 1, got {k}")
    if len(tokens) < k or (budget is not None and not budget.check_time()): return []
    base, mask = 1315423911, (1 << 64) - 1
    vals = []
    for idx, t in enumerate(tokens):
        if budget is not None and (idx & 255) == 0 and not budget.check_time(): return []
        vals.append(int.from_bytes(blake3.blake3(t.encode("utf-8")).digest()[:8], "little") | 1)
    bpow, h = pow(base, k - 1, 1 << 64), 0
    for i in range(k):
        h = (h * base + vals[i]) & mask
    out = [h]
    for i in range(k, len(tokens)):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return out
        h = ((h - vals[i - k] * bpow) * base + vals[i]) & mask
        out.append(h)
    return out


def winnow_fingerprints(tokens: Sequence[str], k: int = DEFAULT_WINNOW_K, w: int = DEFAULT_WINNOW_W, budget: Budget | None = None) -> set[int]:
    if w < 1: raise ValueError(f"window w must be >= 1, got {w}")
    hashes = rolling_kgram_hashes(tokens, k=k, budget=budget)
    if not hashes or (budget is not None and not budget.check_time()): return set()
    if len(hashes) <= w: return {min(hashes)}
    selected: set[int] = set()
    for s in range(0, len(hashes) - w + 1):
        if budget is not None and (s & 255) == 0 and not budget.check_time(): return selected
        selected.add(min(hashes[s : s + w]))
    return selected


def text_word_shingles(text: str, k: int = DEFAULT_SHINGLE_K) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(words)} if words and len(words) < k else ({" ".join(words[i : i + k]) for i in range(len(words) - k + 1)} if words else set())


def _jaccard(a: set[Any], b: set[Any]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def _is_structurally_diverse(window: Sequence[str]) -> bool:
    """Reject trivial single-pattern repetition (e.g. `x = 0;` x 18) while keeping arithmetic/control snippets."""
    non_punct = {t for t in window if t not in _PUNCT_TOKENS}
    non_trivial = {t for t in window if t not in _TRIVIAL_TOKENS}
    if len(non_punct) < MIN_STRUCTURAL_DIVERSITY or not non_trivial:
        return False
    n = len(window)
    for p in range(1, min(5, n)):
        if all(window[i] == window[i % p] for i in range(n)):
            return False
    return True


def _has_diverse_subsequence(haystack: Sequence[str], needle: Sequence[str], min_len: int, budget: Budget | None = None) -> bool:
    if len(needle) < min_len or len(haystack) < min_len or (budget is not None and not budget.check_time()):
        return False
    grams: set[tuple[str, ...]] = set()
    for i in range(len(needle) - min_len + 1):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return False
        w = tuple(needle[i : i + min_len])
        if _is_structurally_diverse(w): grams.add(w)
    if not grams:
        return False
    for i in range(len(haystack) - min_len + 1):
        if budget is not None and (i & 255) == 0 and not budget.check_time(): return False
        if tuple(haystack[i : i + min_len]) in grams: return True
    return False


@dataclass
class _IndexedTask:
    task_id: str
    pool: str
    language: str
    ast_tokens: tuple[str, ...]
    ast_fingerprints: set[int]
    ref_blocks: tuple[tuple[str, ...], ...]
    text_shingles: set[str]


@dataclass
class DecontaminationIndex:
    k: int = DEFAULT_WINNOW_K
    w: int = DEFAULT_WINNOW_W
    shingle_k: int = DEFAULT_SHINGLE_K
    tasks: list[_IndexedTask] = field(default_factory=list)
    all_oracle_answers: dict[str, str] = field(default_factory=dict)
    all_private_texts: list[str] = field(default_factory=list)

    @classmethod
    def from_sealed_tasks(cls, sealed_tasks: Sequence[Mapping[str, Any]], *, k: int = DEFAULT_WINNOW_K, w: int = DEFAULT_WINNOW_W, shingle_k: int = DEFAULT_SHINGLE_K) -> "DecontaminationIndex":
        idx, seen_priv = cls(k=k, w=w, shingle_k=shingle_k), set()
        for task in sealed_tasks:
            tid, pool = str(task["task_id"]), str(task.get("pool", "pool_b"))
            lg = str(task.get("language", "python")).lower()
            lang = lg if lg in {"python", "rust", "typescript"} else ("typescript" if lg in {"ts", "js", "javascript"} else "python")
            prompt, fixture, ref = str(task.get("prompt", "")), str(task.get("fixture", "")), str(task.get("reference_solution", ""))
            combined = "\n".join(p for p in (prompt, fixture, ref) if p)
            ast_toks = tuple(normalize_code_tokens(combined, language=lang))
            ref_blocks = tuple(tuple(normalize_code_tokens(b, language=lang)) for b in (ref, fixture) if b.strip())
            raw_ans = list(task.get("oracle_answers") or []) + ([task["expected_output"]] if isinstance(task.get("expected_output"), str) and task["expected_output"] else [])
            for ans in raw_ans:
                if isinstance(ans, str) and ans.strip():
                    if len(ans.strip()) >= 8: idx.all_oracle_answers[ans.strip()] = tid
                    if ans not in seen_priv: seen_priv.add(ans); idx.all_private_texts.append(ans)
            if prompt.strip() and prompt not in seen_priv:
                seen_priv.add(prompt); idx.all_private_texts.append(prompt)
            idx.tasks.append(_IndexedTask(tid, pool, lang, ast_toks, winnow_fingerprints(ast_toks, k=k, w=w), ref_blocks, text_word_shingles(combined, k=shingle_k)))
        return idx


def scrub_text(
    text: str, *, private_oracle_answers: Sequence[str] = (), private_prompts: Sequence[str] = (),
    require_permissive_spdx: bool = False, spdx_category: str = "third_party_code",
    max_cpu_ms: int = MAX_CPU_MS, _precomputed_views: tuple[list[tuple[str, str]], list[int], bool] | None = None,
    _budget: Budget | None = None,
) -> list[ScrubFinding]:
    """Delegate unified-budget four-view SCRUB-01..SCRUB-08 checks to the canonical ck_runtime.scrub engine."""
    budget = _budget if _budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=MAX_EXPANDED_BYTES)
    lic_cat = spdx_category if spdx_category in {"third_party_code", "dataset_and_base_weights"} else None
    canonical_findings, _ = CANONICAL_SCRUB_ENGINE(
        text,
        max_cpu_ms=float(max_cpu_ms),
        license_category=lic_cat,
        private_oracle_answers=private_oracle_answers,
        private_prompts=private_prompts,
        require_permissive_spdx=require_permissive_spdx,
        _budget=budget,
    )
    findings = [
        ScrubFinding(
            rule_id=f.rule_id,
            view=f.view,
            severity=f.action,
            message=f.detail,
            snippet=f.excerpt or "",
        )
        for f in canonical_findings
    ]
    if (_precomputed_views is not None and _precomputed_views[2]) or budget.exceeded:
        if not any(f.rule_id == "SCRUB-06" and "budget" in f.message for f in findings):
            findings.append(ScrubFinding("SCRUB-06", "budget", "reject", "decode/AST/CPU budget exceeded during SCRUB scan (fail-closed)"))
    return findings


def preview_scrub(
    text: str, *, private_oracle_answers: Sequence[str] = (), private_prompts: Sequence[str] = (),
    require_permissive_spdx: bool = False, include_redacted_text: bool = False,
) -> dict[str, Any]:
    """Non-mutating scrub preview delegating to ck_runtime.scrub and omitting raw diff unless include_redacted_text=True."""
    canonical_findings, rewritten = CANONICAL_SCRUB_ENGINE(
        text,
        private_oracle_answers=private_oracle_answers,
        private_prompts=private_prompts,
        require_permissive_spdx=require_permissive_spdx,
    )
    findings = [
        ScrubFinding(
            rule_id=f.rule_id,
            view=f.view,
            severity=f.action,
            message=f.detail,
            snippet=f.excerpt or "",
        )
        for f in canonical_findings
    ]
    has_rejected = any(
        f.severity == "reject" or f.rule_id in _SECRET_RULES or f.view == "resource_limit"
        for f in findings
    )
    if has_rejected:
        diff_lines: list[str] = []
    else:
        diff_lines = list(difflib.unified_diff(text.splitlines(keepends=True), rewritten.splitlines(keepends=True), fromfile="before", tofile="after"))
    out: dict[str, Any] = {"clean": not findings, "findings": [f.to_dict() for f in findings], "diff_line_count": len(diff_lines)}
    if include_redacted_text:
        if has_rejected:
            out["diff"] = ""
            out["rewritten_preview"] = "[REDACTED_CK_SCRUB: rejected or secret findings suppressed]"
            out["diff_suppressed_for_safety"] = True
        else:
            out["diff"] = "".join(diff_lines)
            out["rewritten_preview"] = rewritten
    return out


def scan_file_safe(path: Path, root_dir: Path | None = None, max_bytes: int = 16_777_216) -> str:
    try: raw = open_regular_nofollow(path, root_dir=root_dir, max_bytes=max_bytes)
    except SandboxSecurityError as exc: raise ValueError(str(exc)) from exc
    return raw.decode("utf-8", errors="strict")


def check_decontamination(
    candidate_text: str, index: DecontaminationIndex, *, language: str = "auto",
    ast_jaccard_threshold: float = DEFAULT_AST_JACCARD_THRESHOLD, shingle_jaccard_threshold: float = DEFAULT_SHINGLE_JACCARD_THRESHOLD,
    short_snippet_min_tokens: int = DEFAULT_SHORT_SNIPPET_MIN_TOKENS, run_scrub: bool = True,
    require_permissive_spdx: bool = True, max_cpu_ms: int = MAX_CPU_MS, _budget: Budget | None = None,
) -> dict[str, Any]:
    """Unified-budget AST-winnowing, shingles, >=18-token short-snippet (or exact full ref <18), oracle, and scrub check."""
    budget = _budget if _budget is not None else Budget(deadline=time.monotonic() + max_cpu_ms / 1000.0, max_bytes=MAX_EXPANDED_BYTES)
    precomputed = expand_composed_views(candidate_text, budget=budget)
    all_views, _, budget_hit = precomputed
    v2_text = all_views[1][1]
    cand_shingles = text_word_shingles(v2_text, k=index.shingle_k)

    ln = language.lower().strip()
    langs = ("python", "rust", "typescript") if ln == "auto" else (("python",) if ln in {"python", "py"} else (("rust",) if ln in {"rust", "rs"} else ("typescript",)))
    cand_by_lang = {lg: normalize_code_tokens(v2_text, language=lg, budget=budget) for lg in langs}
    fps_by_lang = {lg: winnow_fingerprints(toks, k=index.k, w=index.w, budget=budget) for lg, toks in cand_by_lang.items()}
    effective_min = max(MIN_SUBSEQ_FLOOR, short_snippet_min_tokens)

    hits: list[dict[str, Any]] = []
    for task in index.tasks:
        if not budget.check_time():
            break
        cand_toks = cand_by_lang.get(task.language) or next(iter(cand_by_lang.values()))
        cand_fps = fps_by_lang.get(task.language) or next(iter(fps_by_lang.values()))
        if (ast_sim := _jaccard(cand_fps, task.ast_fingerprints)) >= ast_jaccard_threshold:
            hits.append({"reason": "ast_winnow_overlap", "task_id": task.task_id, "pool": task.pool, "jaccard": round(ast_sim, 6)})
        if (sh_sim := _jaccard(cand_shingles, task.text_shingles)) >= shingle_jaccard_threshold:
            hits.append({"reason": "shingle_overlap", "task_id": task.task_id, "pool": task.pool, "jaccard": round(sh_sim, 6)})
        # Enforce spec >=18-token floor (and exact full-reference match when ref_toks < 18).
        for ref_toks in task.ref_blocks:
            if not budget.check_time(): break
            if len(ref_toks) >= MIN_SUBSEQ_FLOOR:
                req_len = min(effective_min, len(ref_toks))
                if _has_diverse_subsequence(cand_toks, ref_toks, req_len, budget=budget):
                    hits.append({"reason": "short_snippet_ast_match", "task_id": task.task_id, "pool": task.pool, "matched_tokens": req_len})
                    break
            elif len(ref_toks) >= 4 and _has_diverse_subsequence(cand_toks, ref_toks, len(ref_toks), budget=budget):
                hits.append({"reason": "short_snippet_ast_match", "task_id": task.task_id, "pool": task.pool, "matched_tokens": len(ref_toks)})
                break

    seen_oracle: set[tuple[str, str]] = set()
    for vname, vtext in all_views:
        if not budget.check_time(): break
        for ans, tid in index.all_oracle_answers.items():
            if ans in vtext and (tid, vname) not in seen_oracle:
                seen_oracle.add((tid, vname))
                hits.append({"reason": "encoded_oracle_leak" if vname not in {"view1_raw", "view2_nfkc"} else "oracle_answer_leak", "task_id": tid, "view": vname})

    scrub_findings = [
        f.to_dict() for f in scrub_text(
            candidate_text, private_oracle_answers=list(index.all_oracle_answers.keys()),
            private_prompts=index.all_private_texts, require_permissive_spdx=require_permissive_spdx,
            _precomputed_views=precomputed, _budget=budget,
        )
    ] if run_scrub else []
    if budget_hit or budget.exceeded:
        hits.append({"reason": "budget_exceeded", "task_id": "global", "pool": "guard"})
    clean = (not hits) and (not scrub_findings)
    return {
        "clean": clean, "contaminated": not clean, "hits": hits, "scrub_findings": scrub_findings,
        "token_count": len(next(iter(cand_by_lang.values()))), "fingerprint_count": len(next(iter(fps_by_lang.values()))),
    }
