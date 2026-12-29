# SPDX-License-Identifier: Apache-2.0
"""Four-view adversarial secret, PII, Unicode 16.0.0 ignorable, OL9 SPDX, and SCRUB-08 scrubber (`ck scrub`)."""

from __future__ import annotations

import ast, base64, bisect, difflib, functools, hashlib, os, re, secrets, stat, sys, time, unicodedata, urllib.parse
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves
from ck_core.validators import ArtifactValidationError
from ck_runtime.tensor_io import read_regular_nofollow

MAX_DECODE_DEPTH, MAX_EXPANDED_BYTES, MAX_CPU_MS, MAX_AST_DEPTH = 3, 2 * 1024 * 1024, 500.0, 64
MAX_AST_INPUT_BYTES, MAX_AST_INPUT_LINES, MAX_FOLDED_STR_LEN = 1_048_576, 25_000, 8_192

UCD_16_0_0_DERIVED_CORE_PROPS_SHA256 = "5b407ec0eb77f2771539c48d5c30d56ce846cd46bb2af161d85b13d162905b34"
UCD_16_0_0_EXPECTED_CODEPOINTS = 4174
BIP39_ENGLISH_WORDLIST_SHA256 = "251bf2a2e27b7aa3ed988bca34679dc208ecac26bf26859b95ad4d4dfab5e203"
_BIP39_CANONICAL_SHA256 = "2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda"
_DATA_DIR = Path(__file__).resolve().parent / "data"

# Version-gated Unicode 16.0.0 NFKC delta for runtimes whose stdlib unicodedata predates Unicode 16.0.
UNICODE_16_NFKC_DELTA: dict[int, str] = {
    **{0x1CCD6 + i: chr(ord("A") + i) for i in range(26)},
    **{0x1CCF0 + i: chr(ord("0") + i) for i in range(10)},
}
_UNICODE_16_TRANS = str.maketrans(UNICODE_16_NFKC_DELTA)
_APPLY_UNICODE_16_NFKC_DELTA = tuple(int(x) for x in unicodedata.unidata_version.split(".")[:2]) < (16, 0)
_ACTIVE_SCRUB_BUDGET: ContextVar[Any] = ContextVar("_ACTIVE_SCRUB_BUDGET", default=None)

TESTNET_ZERO_SEED_PUBKEY = "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo"
ALLOWED_DIGEST_FIELD_NAMES = frozenset({
    "sha256", "blake3", "bundle_merkle_blake3", "dataset_manifest_blake3", "infohash_v2", "btih_v2",
    "pieces_root", "commit_sha", "base_model_sha256", "adapter_sha256", "merge_seed_hex", "payload_blake3",
    "parent_checkpoint_blake3", "parent_release_blake3", "parent_artifact_sha256", "torrent_sha256",
    "artifact_sha256", "index_blake3", "project_record_blake3", "experiment_record_blake3", "target_record_blake3",
    "tokenizer_sha256", "chat_template_sha256",
})
ALLOWED_EMAIL_DOMAINS = frozenset({"example.com", "example.org", "example.net", "localhost", "test.invalid"})
_CODE_EXTS = frozenset({
    ".py", ".pyi", ".rs", ".ts", ".tsx", ".js", ".mjs", ".cjs", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".go", ".sh", ".bash", ".zsh", ".java", ".kt", ".swift", ".scala", ".rb", ".php", ".cs", ".zig", ".lua",
})
_DATA_EXTS = frozenset({".json", ".jsonl", ".parquet", ".csv", ".tsv", ".md", ".txt"})
_SENSITIVE_NAMES = frozenset({"recovery.key", "sample_recovery.key"})
_SENSITIVE_EXTS = frozenset({".pkarr", ".key", ".pem"})
_SECRET_RULES = frozenset({"SCRUB-01", "SCRUB-02", "SCRUB-03", "SCRUB-08"})
_MACOS_OS_ROOT_LINKS = frozenset({"tmp", "var", "etc"})
_SHA40_RE, _HEX64_RE = re.compile(r"\A[0-9a-fA-F]{40}\Z"), re.compile(r"\A[0-9a-f]{64}\Z")

_SCRUB01_NSEC_RE = re.compile(r"\bnsec1[023456789acdefghjklmnpqrstuvwxyz]{58}\b")
_SCRUB01_CTOR_RE = re.compile(
    r"(?:(?:Ed25519PrivateKey|SigningKey|SecretKey|PrivateKey|Keypair)\s*\.\s*[A-Za-z_][A-Za-z0-9_]*"
    r"|from_private_bytes|from_secret_key|from_seed|fromSecretKey)\s*\([^)\n]{8,200}\)"
    r"|(?:bytes\s*\.\s*fromhex|Buffer\s*\.\s*from)\s*\([^)\n]{32,200}\)"
)
_SCRUB01_RECOVERY_RE = re.compile(r"(?i)(?:sample_recovery\.key|recovery\.key|\S*\.pkarr\b)")
_SCRUB01_MNEMONIC_HINT_RE = re.compile(
    r"""(?i)(?:mnemonic|seed[\s_]*phrase|recovery[\s_]*phrase)\s*[:=]\s*["']?([a-z]+(?:\s+[a-z]+){11,23})["']?"""
)
_SCRUB01_HEX64_RE = re.compile(r"(?<![0-9a-fA-F])(?:0[xX])?([0-9a-fA-F]{64})(?![0-9a-fA-F])")
_SCRUB01_KEY_IDENT_RE = re.compile(r"(?:(?:^|[^A-Za-z0-9])(?:[A-Za-z0-9]+_)*|[a-z0-9](?=[A-Z]))(?:(?i:secret|priv(?:ate)?|seed|key(?:pair)?|signing|recovery|entropy|wallet)|(?i:sk)(?=$|[^A-Za-z]))")
_KEY_BEFORE_HEX_RE = re.compile(r"[\"']?([A-Za-z0-9_.-]+)[\"']?\s*[:=(]\s*[\"']?(?:0[xX])?\Z")
_DERIVED_RANGE_RE = re.compile(r"^([0-9A-F]{4,6})(?:\.\.([0-9A-F]{4,6}))?\s*;\s*Default_Ignorable_Code_Point\b")
_SCRUB02_SESSION_RE = re.compile(r"(?<![a-z0-9])[ybndrfg8ejkmcpqxot1uwisza345h769]{52}:[A-Za-z0-9._~-]{8,}")
_SCRUB02_SIGNUP_RE = re.compile(r"(?:\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*[0-9])[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}\b)")
_SCRUB02_ADMIN_RE = re.compile(r"(?i)(?:X-Admin-Password|PUBKY_TESTNET_ADMIN_PASSWORD|admin_password)[\"']?\s*[:=]\s*[\"']?([^\s\"',;}]+)")
_SCRUB02_CONN_RE = re.compile(r"(?:TEST_PUBKY_CONNECTION_STRING[^\n]{0,80}(?:postgres(?:ql)?://[^:@\s]+:[^@\s]+@|password=[^\s;,'\"]+)|postgres(?:ql)?://[^:\s/@]+:[^@\s\"']+@)")
_SCRUB03_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[ous]_[A-Za-z0-9]{20,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"
    r"|\bAIza[0-9A-Za-z_-]{35}\b|\bxox[baprs]-[0-9A-Za-z-]{10,}\b|\bglpat-[A-Za-z0-9_-]{20,}\b"
    r"|\bnpm_[A-Za-z0-9]{20,}\b|\bpypi-[A-Za-z0-9_-]{20,}\b|\bBearer\s+[A-Za-z0-9._-]{20,}\b"
    r"|(?i:\b[A-Z0-9_]*(?:AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|API_KEY|API_SECRET|PRIVATE_TOKEN|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN)\s*[:=]\s*[\"']?[A-Za-z0-9/+_=.-]{10,}))"
)
_SCRUB03_ENV_RE = re.compile(
    r"""(?mi)^[ \t]*(?:export\s+)?([A-Z0-9_]*(?:AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|API_KEY|API_SECRET|SECRET_KEY|ACCESS_TOKEN|PRIVATE_KEY|AUTH_TOKEN|PASSWORD|PASSWD|SECRET|CREDENTIAL|_TOKEN)|(?-i:TOKEN))\s*[:=]\s*["']?([^\s"']{6,})["']?"""
)
_SCRUB04_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SCRUB04_REJECT_RE = re.compile(r"(?:(?<!\w)\+[1-9]\d{9,14}\b|\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b)")
_SCRUB05_PATH_RE = re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\)")
_SCRUB05_IP_RE = re.compile(r"\b(?:10\.(?:\d{1,3}\.){2}\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")
_SCRUB05_LAN_RE = re.compile(r"(?i)\b[a-z0-9][a-z0-9-]{0,61}\.(?:local|lan|home\.arpa|internal)\b")
_SCRUB06_PROMPT_RE = re.compile(r"(?i)(?:ignore (?:all )?(?:previous|prior) instructions|disregard (?:all )?system prompt|override\s+system\s+prompt|<\|im_start\|>system\b[^\n]{0,60}override)")
_SCRUB06_SHELL_RE = re.compile(r"(?i)(?:(?:curl|wget)\s+[^\n|]+\|\s*(?:ba)?sh\b|/dev/tcp/|\bnc\s+-e\b|/etc/shadow)")
_SCRUB07_RESTRICTIVE_RE = re.compile(r"(?i)(?:\b(?:GPL|LGPL|AGPL|MPL|EPL|CDDL|SSPL|BUSL|GFDL|ODbL)-[0-9.]|\bCC-BY-(?:SA|NC|ND)-[0-9.]|\bAll\s+Rights\s+Reserved\b)")
_SCRUB07_SPDX_DECL_RE = re.compile(r"(?im)(?:SPDX-License-Identifier\s*:\s*([^\r\n#*`]+)|[\"'](?:license|license_spdx|spdx)[\"']\s*:\s*[\"']([^\"']+)[\"'])")
_SCRUB08_RE = re.compile(
    r"(?i)[\"']?\b(?:(?:private|holdout|oracle|gold|reference|expected|secret|hidden|salted|unsalted)_)?(?:answer|output|solution|response|prompt|oracle|holdout)(?:_text)?_(?:sha1|sha256|sha384|sha512|blake3|md5|hash|digest)\b[\"']?"
    r"\s*[:=]\s*[\"']?(?:0[xX])?([0-9a-f]{32,128})[\"']?"
)
_SCRUB08_KEY_RE = re.compile(
    r"\b(?:answer|expected_output|private_answer|oracle_answer|holdout_answer|private_prompt|holdout_prompt|ground_truth)_(?:sha1|sha256|sha384|sha512|blake3|md5|hash|digest)\b",
    re.I,
)
_HEX_TOKEN_RE = re.compile(r"(?<![0-9a-fA-F])(?:0[xX])?([0-9a-fA-F]{32,128})(?![0-9a-fA-F])")
_FROM_CHARCODE_RE = re.compile(r"""String\.fromCharCode\s*\(([0-9,\s]{1,512})\)""")
_B64_CAND_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])([A-Za-z0-9+/_-]{4}(?:[A-Za-z0-9+/_-]|[\r\n]){12,}={0,2})(?![A-Za-z0-9+/_=-])")
_HEX_CAND_RE = re.compile(r"(?<![0-9a-fA-F])(?:0[xX])?((?:[0-9a-fA-F]{2}){10,})(?![0-9a-fA-F])")
_HEX_ESCAPES_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8})+")
_PCT_CAND_RE = re.compile(r"[^\s\"']*%[0-9a-fA-F]{2}[^\s\"']*")
_BYTE_ARR_RE = re.compile(r"\[\s*(?:(?:0[xX][0-9a-fA-F]{1,2}|\d{1,3})\s*,\s*){7,}(?:0[xX][0-9a-fA-F]{1,2}|\d{1,3})\s*\]")
_WORD_RE = re.compile(r"\b[A-Za-z]+\b")
_COLOCATED_SECRET_RES = (_SCRUB01_NSEC_RE, _SCRUB01_CTOR_RE, _SCRUB01_MNEMONIC_HINT_RE, _SCRUB01_HEX64_RE, _SCRUB02_SESSION_RE, _SCRUB02_SIGNUP_RE, _SCRUB02_ADMIN_RE, _SCRUB02_CONN_RE, _SCRUB03_RE, _SCRUB03_ENV_RE, _SCRUB08_RE)


class ScrubContainmentError(ValueError):
    """Raised on symlink, hardlink, FIFO, unreadable directory, traversal, data tamper, or invalid UTF-8 errors."""


class ScrubLimitError(ValueError):
    """Raised when per-file CPU, depth, or expansion caps are exceeded (forces fail-closed reject)."""


@dataclass(frozen=True)
class ScrubFinding:
    file: str; rule_id: str; action: str; view: str; line: int; detail: str; replacement: str | None = None; excerpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"file": self.file, "rule_id": self.rule_id, "action": self.action, "view": self.view, "line": self.line, "detail": self.detail, "replacement": self.replacement, "excerpt": self.excerpt}


def _check_deadline(deadline: float, stage: str) -> None:
    budget = _ACTIVE_SCRUB_BUDGET.get()
    if budget is not None and not budget.check_time():
        raise ScrubLimitError(f"decode/AST/CPU budget exceeded during SCRUB scan ({stage})")
    if time.monotonic() > deadline:
        raise ScrubLimitError(f"per-file 500 ms scrub CPU budget limit exceeded in {stage}")


def _read_pinned_data(path: Path, expected_sha256: str, label: str, max_bytes: int = 2 * 1024 * 1024) -> bytes:
    try:
        raw = read_regular_nofollow(path, max_bytes=max_bytes + 1)
    except ArtifactValidationError as exc:
        raise ScrubContainmentError(f"{label} unreadable or unsafe: {exc}") from exc
    if len(raw) > max_bytes:
        raise ScrubContainmentError(f"{label} exceeded {max_bytes}-byte cap")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ScrubContainmentError(f"{label} SHA-256 mismatch: {actual} != {expected_sha256}")
    return raw


def _parse_ucd_ranges(raw: bytes) -> tuple[tuple[int, int], ...]:
    parsed: list[tuple[int, int]] = []
    for ln in raw.decode("utf-8", errors="strict").splitlines():
        if m := _DERIVED_RANGE_RE.match(ln.strip()):
            lo, hi = int(m.group(1), 16), int(m.group(2) or m.group(1), 16)
            if parsed and lo == parsed[-1][1] + 1:
                parsed[-1] = (parsed[-1][0], hi)
            else:
                parsed.append((lo, hi))
    return tuple(parsed)


@functools.lru_cache(maxsize=4)
def _parse_ucd_cached(digest: str, raw: bytes) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    ranges = _parse_ucd_ranges(raw)
    if sum(hi - lo + 1 for lo, hi in ranges) != UCD_16_0_0_EXPECTED_CODEPOINTS:
        raise ScrubContainmentError("DerivedCoreProperties-16.0.0.txt code point count mismatch")
    return ranges, tuple(lo for lo, _ in ranges)


def load_unicode_16_default_ignorable_ranges(ucd_path: Path | None = None) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...], str]:
    """Load and SHA-256-verify the packaged Unicode 16.0.0 DerivedCoreProperties Default_Ignorable table."""
    env_p = os.environ.get("CK_UCD_DERIVED_CORE_PROPS")
    path = ucd_path if ucd_path is not None else (Path(env_p) if env_p else (_DATA_DIR / "DerivedCoreProperties-16.0.0.txt"))
    raw = _read_pinned_data(path, UCD_16_0_0_DERIVED_CORE_PROPS_SHA256, "DerivedCoreProperties-16.0.0.txt")
    ranges, starts = _parse_ucd_cached(UCD_16_0_0_DERIVED_CORE_PROPS_SHA256, raw)
    return ranges, starts, UCD_16_0_0_DERIVED_CORE_PROPS_SHA256


def verify_unicode_16_table_integrity(derived_core_props_path: Path | None = None, *, expected_file_sha256: str | None = None) -> str:
    """Verify SHA-256-pinned packaged DerivedCoreProperties-16.0.0.txt and optional external UCD file."""
    pinned_ranges, _, digest = load_unicode_16_default_ignorable_ranges()
    if derived_core_props_path is not None:
        try:
            raw = read_regular_nofollow(derived_core_props_path, max_bytes=4 * 1024 * 1024)
        except ArtifactValidationError as exc:
            raise ScrubContainmentError(f"DerivedCoreProperties-16.0.0.txt unsafe: {exc}") from exc
        if expected_file_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_file_sha256:
            raise ScrubContainmentError("DerivedCoreProperties-16.0.0.txt SHA-256 mismatch")
        if _parse_ucd_ranges(raw) != pinned_ranges:
            raise ScrubContainmentError("DerivedCoreProperties-16.0.0.txt ranges disagree with pinned UCD 16.0.0 table")
    return digest


def is_default_ignorable_unicode_16(cp: int) -> bool:
    ranges, starts, _ = load_unicode_16_default_ignorable_ranges()
    idx = bisect.bisect_right(starts, cp) - 1
    return idx >= 0 and ranges[idx][0] <= cp <= ranges[idx][1]


@functools.lru_cache(maxsize=2)
def _parse_bip39_cached(digest: str, raw: bytes) -> dict[str, int]:
    words: list[str] = []
    for ln in raw.decode("ascii", errors="strict").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            words.extend(s.split())
    if len(words) != 2048 or hashlib.sha256(("\n".join(words) + "\n").encode("ascii")).hexdigest() != _BIP39_CANONICAL_SHA256:
        raise ScrubContainmentError("bip39-english.txt wordlist canonical SHA-256 verification failed")
    return {w: i for i, w in enumerate(words)}


def load_bip39_word_index(wordlist_path: Path | None = None) -> dict[str, int]:
    path = wordlist_path if wordlist_path is not None else (_DATA_DIR / "bip39-english.txt")
    raw = _read_pinned_data(path, BIP39_ENGLISH_WORDLIST_SHA256, "bip39-english.txt", max_bytes=256 * 1024)
    return _parse_bip39_cached(BIP39_ENGLISH_WORDLIST_SHA256, raw)


def _valid_bip39_checksum(idxs: Sequence[int]) -> bool:
    n = len(idxs)
    cs_len = n // 3
    ent_bytes = ((n * 11) - cs_len) // 8
    bits = 0
    for idx in idxs:
        bits = (bits << 11) | idx
    actual_cs = bits & ((1 << cs_len) - 1)
    ent = (bits >> cs_len).to_bytes(ent_bytes, "big")
    return actual_cs == (hashlib.sha256(ent).digest()[0] >> (8 - cs_len))


def _has_bare_bip39_mnemonic(text: str, deadline: float) -> int | None:
    wmap = load_bip39_word_index()
    run: list[tuple[int, int]] = []
    word_cnt = 0
    for ln_no, line in enumerate(text.splitlines(), 1):
        if (ln_no & 63) == 0:
            _check_deadline(deadline, "BIP-39 scan")
        for m in _WORD_RE.finditer(line):
            word_cnt += 1
            if (word_cnt & 255) == 0:
                _check_deadline(deadline, "BIP-39 sub-line scan")
            idx = wmap.get(m.group(0).lower())
            if idx is None:
                run.clear(); continue
            run.append((idx, ln_no))
            if len(run) > 24:
                run = run[-24:]
            rlen = len(run)
            for n in (24, 21, 18, 15, 12):
                if rlen >= n and _valid_bip39_checksum([p[0] for p in run[rlen - n :]]):
                    return run[rlen - n][1]
    return None


def strip_unicode_16_default_ignorables(text: str, deadline: float, *, ranges: tuple[tuple[int, int], ...], starts: tuple[int, ...]) -> tuple[str, list[tuple[int, int]]]:
    out, hits, line_no = [], [], 1
    for i, ch in enumerate(text):
        if (i & 4095) == 0:
            _check_deadline(deadline, "View 2 ignorable strip")
        if ch == "\n":
            line_no += 1
        cp = ord(ch)
        idx = bisect.bisect_right(starts, cp) - 1
        if idx >= 0 and ranges[idx][0] <= cp <= ranges[idx][1]:
            hits.append((line_no, cp))
        else:
            out.append(ch)
    return "".join(out), hits


def apply_unicode_16_nfkc(text: str) -> str:
    """Apply Unicode 16.0.0 NFKC normalization including the version-gated 16.0 delta table."""
    if _APPLY_UNICODE_16_NFKC_DELTA:
        text = text.translate(_UNICODE_16_TRANS)
    return unicodedata.normalize("NFKC", text)


def _normalize_nfkc_chunked(text: str, deadline: float) -> str:
    _check_deadline(deadline, "View 2 NFKC")
    if len(text) <= 65_536:
        out = apply_unicode_16_nfkc(text)
        _check_deadline(deadline, "View 2 NFKC")
        return out
    parts: list[str] = []
    pos, n = 0, len(text)
    while pos < n:
        _check_deadline(deadline, "View 2 NFKC chunk")
        end = min(n, pos + 65_536)
        if end < n and (nl := text.rfind("\n", pos, end)) > pos:
            end = nl + 1
        parts.append(apply_unicode_16_nfkc(text[pos:end]))
        pos = end
    return "".join(parts)


def _eval_ast_int(node: ast.AST, depth: int = 0) -> int | None:
    if depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_ast_int(node.operand, depth + 1)
        return (-v) if v is not None else None
    return None


def _eval_ast_str(node: ast.AST, deadline: float, depth: int = 0) -> str | None:
    if depth > MAX_AST_DEPTH:
        raise ScrubLimitError("AST string-folding recursion depth budget exceeded")
    _check_deadline(deadline, "View 3 AST eval")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lv, rv = _eval_ast_str(node.left, deadline, depth + 1), _eval_ast_str(node.right, deadline, depth + 1)
        if lv is not None and rv is not None:
            if len(lv) + len(rv) > MAX_FOLDED_STR_LEN:
                raise ScrubLimitError("AST string-folding budget exceeded")
            return lv + rv
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        ls, ri = _eval_ast_str(node.left, deadline, depth + 1), _eval_ast_int(node.right)
        if ls is None or ri is None:
            ls, ri = _eval_ast_str(node.right, deadline, depth + 1), _eval_ast_int(node.left)
        if ls is not None and ri is not None:
            if ri <= 0:
                return ""
            if len(ls) * ri > MAX_FOLDED_STR_LEN:
                raise ScrubLimitError("AST string-multiplication budget exceeded (fail-closed)")
            return ls * ri
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        tot = 0
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                tot += len(v.value)
                if tot > MAX_FOLDED_STR_LEN:
                    raise ScrubLimitError("AST f-string folding budget exceeded")
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                fv = _eval_ast_str(v.value, deadline, depth + 1)
                if fv is not None:
                    tot += len(fv)
                    if tot > MAX_FOLDED_STR_LEN:
                        raise ScrubLimitError("AST f-string folding budget exceeded")
                    parts.append(fv)
        return "".join(parts) if parts else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" and len(node.args) == 1:
        sep = _eval_ast_str(node.func.value, deadline, depth + 1)
        if sep is not None and isinstance(node.args[0], (ast.List, ast.Tuple)):
            elts = [_eval_ast_str(e, deadline, depth + 1) for e in node.args[0].elts]
            if all(e is not None for e in elts):
                out = sep.join(e for e in elts if e is not None)
                if len(out) > MAX_FOLDED_STR_LEN:
                    raise ScrubLimitError("AST join folding budget exceeded")
                return out
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "decode" and isinstance(node.func.value, ast.Call):
        inn = node.func.value
        if isinstance(inn.func, ast.Name) and inn.func.id == "bytes" and len(inn.args) == 1 and isinstance(inn.args[0], (ast.List, ast.Tuple)):
            nums = [e.value for e in inn.args[0].elts if isinstance(e, ast.Constant) and isinstance(e.value, int) and 0 <= e.value <= 255]
            if len(nums) == len(inn.args[0].elts):
                return bytes(nums).decode("utf-8", errors="ignore")
    return None


def _fold_python_ast_strings(source: str, deadline: float) -> list[str]:
    _check_deadline(deadline, "View 3 AST parse")
    if len(source.encode("utf-8", errors="ignore")) > MAX_AST_INPUT_BYTES or source.count("\n") > MAX_AST_INPUT_LINES:
        raise ScrubLimitError("AST pre-parse input budget exceeded (fail-closed)")
    trees: list[ast.AST] = []
    try:
        trees.append(ast.parse(source))
    except (RecursionError, MemoryError) as exc:
        raise ScrubLimitError("AST parse resource budget exceeded") from exc
    except SyntaxError:
        for ln in source.splitlines():
            _check_deadline(deadline, "View 3 AST fallback")
            st = ln.strip()
            if not st or not any(q in st for q in ('"', "'")):
                continue
            try:
                trees.append(ast.parse(st))
            except (RecursionError, MemoryError) as exc:
                raise ScrubLimitError("AST parse resource budget exceeded") from exc
            except SyntaxError:
                pass
    folded, total_len = [], 0
    for tree in trees:
        for idx, n in enumerate(ast.walk(tree)):
            if (idx & 255) == 0:
                _check_deadline(deadline, "View 3 AST walk")
            if isinstance(n, (ast.Constant, ast.BinOp, ast.Call, ast.JoinedStr)):
                s = _eval_ast_str(n, deadline, 0)
                if s and len(s) >= 8:
                    total_len += len(s)
                    if total_len > MAX_EXPANDED_BYTES:
                        raise ScrubLimitError("View 3 AST folded output exceeded 2 MiB expansion budget")
                    folded.append(s)
    return folded


def _decode_str_escape(src: str, pos: int, n: int) -> tuple[str, int]:
    if pos >= n:
        return "", pos
    ch = src[pos]
    simple = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "`": "`", "$": "$", "0": "\x00"}
    if ch in simple:
        return simple[ch], pos + 1
    if ch == "x" and pos + 3 <= n:
        try:
            return chr(int(src[pos + 1 : pos + 3], 16)), pos + 3
        except ValueError:
            pass
    if ch == "u":
        if pos + 2 < n and src[pos + 1] == "{" and (end := src.find("}", pos + 2)) != -1 and end - pos <= 10:
            try:
                return chr(int(src[pos + 2 : end], 16)), end + 1
            except ValueError:
                pass
        elif pos + 5 <= n:
            try:
                return chr(int(src[pos + 1 : pos + 5], 16)), pos + 5
            except ValueError:
                pass
    return ch, pos + 1


def _fold_js_rust_strings(source: str, deadline: float, depth: int = 0) -> tuple[str, list[str]]:
    """Single-pass linear O(n) JS/Rust comment stripper and string/raw-string/template/concat! folder."""
    if depth > 8:
        raise ScrubLimitError("View 3 JS/Rust template nesting depth exceeded")
    n, i, last_chk, line_start = len(source), 0, 0, True
    no_cmt: list[str] = []
    tokens: list[tuple[str, str]] = []
    while i < n:
        if i - last_chk >= 1024:
            _check_deadline(deadline, "View 3 JS/Rust lexer"); last_chk = i
        c = source[i]
        if c == "\n":
            no_cmt.append(c); line_start = True; i += 1; continue
        if c in " \t\r":
            no_cmt.append(c); i += 1; continue
        if c == "/" and i + 1 < n and source[i + 1] == "/":
            j = source.find("\n", i + 2); i = n if j == -1 else j; no_cmt.append(" "); continue
        if c == "/" and i + 1 < n and source[i + 1] == "*":
            j = source.find("*/", i + 2); i = n if j == -1 else j + 2; no_cmt.append(" "); continue
        if c == "#" and line_start:
            j = source.find("\n", i + 1); i = n if j == -1 else j; no_cmt.append(" "); continue
        line_start = False
        # Rust raw strings r#*"..."#* or br#*"..."#*
        if (c == "r" or (c == "b" and i + 1 < n and source[i + 1] == "r")) and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
            p = i + (2 if c == "b" else 1)
            q = p
            while q < n and source[q] == "#":
                q += 1
            if q < n and source[q] == '"':
                closer = '"' + ("#" * (q - p))
                end = source.find(closer, q + 1)
                if end != -1:
                    val = source[q + 1 : end]
                    no_cmt.append(source[i : end + len(closer)]); tokens.append(("STR", val)); i = end + len(closer); continue
        # Rust byte string b"..."
        if c == "b" and i + 1 < n and source[i + 1] == '"' and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
            i += 1; c = '"'
        if c in ('"', "'"):
            qch, start, buf, i = c, i, [], i + 1
            while i < n and source[i] != qch:
                if i - last_chk >= 1024:
                    _check_deadline(deadline, "View 3 JS/Rust string"); last_chk = i
                if source[i] == "\\":
                    ch_d, i = _decode_str_escape(source, i + 1, n); buf.append(ch_d)
                elif source[i] == "\n":
                    break
                else:
                    buf.append(source[i]); i += 1
            if i < n and source[i] == qch:
                i += 1
            no_cmt.append(source[start:i]); tokens.append(("STR", "".join(buf))); continue
        if c == "`":
            start, buf, i = i, [], i + 1
            while i < n and source[i] != "`":
                if i - last_chk >= 1024:
                    _check_deadline(deadline, "View 3 JS template"); last_chk = i
                if source[i] == "\\":
                    ch_d, i = _decode_str_escape(source, i + 1, n); buf.append(ch_d)
                elif source[i] == "$" and i + 1 < n and source[i + 1] == "{":
                    expr_start, brace, i = i + 2, 1, i + 2
                    while i < n and brace > 0:
                        if i - last_chk >= 1024:
                            _check_deadline(deadline, "View 3 JS template expr"); last_chk = i
                        if source[i] == "{":
                            brace += 1
                        elif source[i] == "}":
                            brace -= 1
                        elif source[i] in ('"', "'", "`"):
                            qq, i = source[i], i + 1
                            while i < n and source[i] != qq:
                                i += 2 if source[i] == "\\" else 1
                        i += 1
                    _, sub_folded = _fold_js_rust_strings(source[expr_start : (i - 1 if brace == 0 else i)], deadline, depth + 1)
                    if sub_folded:
                        buf.append("".join(sub_folded))
                else:
                    buf.append(source[i]); i += 1
            if i < n and source[i] == "`":
                i += 1
            no_cmt.append(source[start:i]); tokens.append(("STR", "".join(buf))); continue
        if c.isalpha() or c == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            ident = source[i:j]; no_cmt.append(ident); tokens.append(("ID", ident)); i = j; continue
        no_cmt.append(c); tokens.append(("OP", c)); i += 1

    # Strictly O(n) two-pass linear token folding (zero quadratic rescan on nested brackets)
    folded, total_len = [], 0
    def _emit(val: str) -> None:
        nonlocal total_len
        if val and (depth > 0 or len(val) >= 4):
            total_len += len(val)
            if total_len > MAX_EXPANDED_BYTES:
                raise ScrubLimitError("View 3 folded output exceeded 2 MiB expansion cap")
            folded.append(val)

    merged: list[tuple[str, str]] = []
    ti, tn = 0, len(tokens)
    while ti < tn:
        if (ti & 255) == 0:
            _check_deadline(deadline, "View 3 token merge")
        if tokens[ti][0] == "STR":
            parts = [tokens[ti][1]]; ti += 1
            while ti < tn:
                if (ti & 255) == 0:
                    _check_deadline(deadline, "View 3 string concat")
                if tokens[ti][0] == "STR":
                    parts.append(tokens[ti][1]); ti += 1
                elif tokens[ti] == ("OP", "+") and ti + 1 < tn and tokens[ti + 1][0] == "STR":
                    parts.append(tokens[ti + 1][1]); ti += 2
                else:
                    break
            joined = "".join(parts); _emit(joined); merged.append(("STR", joined))
        else:
            merged.append(tokens[ti]); ti += 1

    ti, mn = 0, len(merged)
    while ti < mn:
        if (ti & 255) == 0:
            _check_deadline(deadline, "View 3 token fold")
        kind, val = merged[ti]
        if kind == "ID" and val == "concat" and ti + 2 < mn and merged[ti + 1] == ("OP", "!") and merged[ti + 2] == ("OP", "("):
            j, parts = ti + 3, []
            while j < mn and merged[j] != ("OP", ")"):
                if (j & 255) == 0:
                    _check_deadline(deadline, "View 3 concat!")
                if merged[j][0] == "STR":
                    parts.append(merged[j][1])
                j += 1
            if parts:
                _emit("".join(parts))
            ti = j + 1; continue
        if kind == "OP" and val == "[":
            j, parts = ti + 1, []
            while j < mn and merged[j] != ("OP", "]"):
                if (j & 255) == 0:
                    _check_deadline(deadline, "View 3 array fold")
                if merged[j][0] == "STR":
                    parts.append(merged[j][1]); j += 1
                elif merged[j] == ("OP", ","):
                    j += 1
                else:
                    parts = []; break
            if parts and j + 4 < mn and merged[j] == ("OP", "]") and merged[j + 1] == ("OP", ".") and merged[j + 2] == ("ID", "join") and merged[j + 3] == ("OP", "("):
                sep = merged[j + 4][1] if merged[j + 4][0] == "STR" else ""
                _emit(sep.join(parts)); ti = j + 5; continue
            ti = j if (j > ti and j < mn and merged[j] == ("OP", "[")) else (j + 1 if j > ti else ti + 1); continue
        ti += 1
    return "".join(no_cmt), folded


def _build_collapsed_and_folded_view(text: str, deadline: float) -> str:
    _check_deadline(deadline, "View 3")
    no_cmt, js_rust_folded = _fold_js_rust_strings(text, deadline)
    collapsed = re.sub(r"\s+", " ", no_cmt)
    extras: list[str] = _fold_python_ast_strings(text, deadline)
    extras.extend(s for s in js_rust_folded if len(s) >= 8)
    for m in _BYTE_ARR_RE.finditer(no_cmt):
        _check_deadline(deadline, "View 3 byte array")
        vals = [int(tok, 0) for tok in re.findall(r"0[xX][0-9a-fA-F]{1,2}|\d{1,3}", m.group(0))]
        if all(0 <= v <= 255 for v in vals):
            dec = bytes(vals).decode("utf-8", errors="ignore")
            if dec.isprintable():
                extras.append(dec)
    for m in _FROM_CHARCODE_RE.finditer(no_cmt):
        _check_deadline(deadline, "View 3 fromCharCode")
        nums = [int(tok) for tok in re.findall(r"\d+", m.group(1))]
        if nums and all(0 <= v <= 0x10FFFF for v in nums):
            dec = "".join(chr(v) for v in nums)
            if dec and sum(ch.isprintable() or ch in "\r\n\t" for ch in dec) / len(dec) >= 0.85:
                extras.append(dec)
    out = collapsed + ("\n" + "\n".join(extras) if extras else "")
    if len(out.encode("utf-8", errors="ignore")) > MAX_EXPANDED_BYTES:
        raise ScrubLimitError("View 3 folded output exceeded 2 MiB expansion cap")
    return out


def _extract_decoded_candidates(chunk: str, deadline: float) -> list[str]:
    _check_deadline(deadline, "View 4")
    cands: list[str] = []
    if "%" in chunk:
        for m in _PCT_CAND_RE.finditer(chunk):
            _check_deadline(deadline, "View 4 percent-decode")
            u = urllib.parse.unquote(m.group(0))
            if u != m.group(0):
                cands.append(u)
    if "\\x" in chunk or "\\u" in chunk or "\\U" in chunk:
        for m in _HEX_ESCAPES_RE.finditer(chunk):
            _check_deadline(deadline, "View 4 escape-decode")
            try:
                cands.append(m.group(0).encode("ascii").decode("unicode_escape"))
            except Exception:
                pass
    for m in _B64_CAND_RE.finditer(chunk):
        _check_deadline(deadline, "View 4 base64-decode")
        tok = re.sub(r"[\r\n]+", "", m.group(1))
        if len(tok) < 16:
            continue
        padded = tok + ("=" * ((4 - (len(tok) % 4)) % 4))
        for fn in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                s = fn(padded.encode("ascii")).decode("utf-8", errors="strict")
            except Exception:
                continue
            if s and sum(ch.isprintable() or ch in "\r\n\t" for ch in s) / len(s) >= 0.85:
                cands.append(s); break
    for m in _HEX_CAND_RE.finditer(chunk):
        _check_deadline(deadline, "View 4 hex-decode")
        try:
            s = bytes.fromhex(m.group(1)).decode("utf-8", errors="strict")
        except (ValueError, UnicodeDecodeError):
            continue
        if s and sum(ch.isprintable() or ch in "\r\n\t" for ch in s) / len(s) >= 0.85:
            cands.append(s)
    return cands


def _build_recursive_decoded_view(
    text: str,
    deadline: float,
    *,
    ranges: tuple[tuple[int, int], ...],
    starts: tuple[int, ...],
) -> tuple[str, bool, list[tuple[int, int]]]:
    frontier, seen, collected, total_b = [text], {text}, [], 0
    ign_hits: list[tuple[int, int]] = []
    for _ in range(MAX_DECODE_DEPTH):
        _check_deadline(deadline, "View 4 recursion")
        nxt: list[str] = []
        for chunk in frontier:
            for c in _extract_decoded_candidates(chunk, deadline):
                stripped, dec_ign = strip_unicode_16_default_ignorables(c, deadline, ranges=ranges, starts=starts)
                if dec_ign:
                    ign_hits.extend(dec_ign)
                norm = _normalize_nfkc_chunked(stripped, deadline)
                for cand in (c, norm) if norm != c else (c,):
                    if cand in seen:
                        continue
                    total_b += len(cand.encode("utf-8", errors="ignore"))
                    if total_b > MAX_EXPANDED_BYTES:
                        raise ScrubLimitError("scrub expanded decoded byte budget exceeded (2 MiB cap)")
                    seen.add(cand); collected.append(cand); nxt.append(cand)
        if not nxt:
            return "\n".join(collected), False, ign_hits
        frontier = nxt
    _check_deadline(deadline, "View 4 depth probe")
    depth_exceeded = any(c not in seen for ch in frontier for c in _extract_decoded_candidates(ch, deadline))
    return "\n".join(collected), depth_exceeded, ign_hits


def _scrub_colocated_secrets(line: str) -> str:
    out = line
    for rx in _COLOCATED_SECRET_RES:
        out = rx.sub("[REDACTED]", out)
    return out


def _redacted_excerpt(lines: Sequence[str], line_no: int, col_start: int, col_end: int, rule_id: str) -> str:
    if rule_id in _SECRET_RULES:
        return f"<redacted {rule_id} match at col {col_start + 1}..{max(col_end, col_start + 1)}>"
    if not (1 <= line_no <= len(lines)):
        return ""
    ln = lines[line_no - 1]
    masked = ln[:col_start] + f"[REDACTED:{rule_id}]" + ln[col_end:]
    return _scrub_colocated_secrets(masked)[:160]


def _resolve_spdx_category(rel_file: str, is_header_decl: bool, override: str | None) -> str:
    sfx = Path(rel_file).suffix.lower() if rel_file != "<memory>" else ""
    if sfx in _CODE_EXTS:
        return "third_party_code"
    if sfx in _DATA_EXTS:
        return override if override is not None else "dataset_and_base_weights"
    if override is not None:
        return override
    return "third_party_code" if is_header_decl else ("dataset_and_base_weights" if rel_file == "<memory>" else "third_party_code")


def _verify_provenance_digest(provenance: Any, text: str, rel_file: str, category: str) -> bool:
    if not isinstance(provenance, Mapping):
        return False
    sha, lic = provenance.get("origin_commit_sha"), provenance.get("license_spdx")
    if not isinstance(sha, str) or not _SHA40_RE.match(sha) or len(set(sha.lower())) < 4 or not isinstance(lic, str):
        return False
    try:
        evaluate_spdx_no_denied_leaves(lic, category=category)  # type: ignore[arg-type]
    except SpdxError:
        return False
    entry: Mapping[str, Any] = provenance
    if isinstance((fmap := provenance.get("files")), Mapping):
        cand = fmap.get(rel_file) or fmap.get(Path(rel_file).name)
        if not isinstance(cand, Mapping):
            return False
        entry = cand
    exp_s256, exp_b3 = entry.get("file_sha256", entry.get("sha256")), entry.get("file_blake3", entry.get("blake3"))
    if exp_s256 is None and exp_b3 is None:
        return False
    raw_b = text.encode("utf-8")
    if exp_s256 is not None and (not isinstance(exp_s256, str) or not _HEX64_RE.match(exp_s256) or hashlib.sha256(raw_b).hexdigest() != exp_s256):
        return False
    if exp_b3 is not None and (not isinstance(exp_b3, str) or not _HEX64_RE.match(exp_b3) or blake3.blake3(raw_b).hexdigest() != exp_b3):
        return False
    return True


def _scan_view(
    text: str,
    *,
    rel_file: str,
    view_name: str,
    deadline: float,
    license_category: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    priv_full: Mapping[str, str] | None = None,
    priv_pref: Mapping[str, str] | None = None,
) -> list[ScrubFinding]:
    _check_deadline(deadline, view_name)
    findings: list[ScrubFinding] = []
    if not text:
        return findings
    lines = text.splitlines()
    line_starts = [0]
    for idx, ln in enumerate(text.splitlines(keepends=True)):
        if (idx & 255) == 0:
            _check_deadline(deadline, f"{view_name}:line-index")
        line_starts.append(line_starts[-1] + len(ln))

    def _pos_to_lc(pos: int) -> tuple[int, int]:
        idx = bisect.bisect_right(line_starts, pos) - 1
        return idx + 1, pos - line_starts[idx]

    def _add(rule: str, action: str, start: int, end: int, detail: str, repl: str | None = None) -> None:
        _check_deadline(deadline, f"{view_name}:{rule}")
        ln, col = _pos_to_lc(start)
        findings.append(ScrubFinding(rel_file, rule, action, view_name, ln, detail, replacement=repl, excerpt=_redacted_excerpt(lines, ln, col, col + max(1, end - start), rule)))

    _check_deadline(deadline, f"{view_name}:SCRUB-01")
    for rx, msg in ((_SCRUB01_NSEC_RE, "nsec private key"), (_SCRUB01_CTOR_RE, "raw private key constructor"), (_SCRUB01_RECOVERY_RE, "recovery key/.pkarr secret"), (_SCRUB01_MNEMONIC_HINT_RE, "explicit mnemonic/seed phrase assignment")):
        for m in rx.finditer(text):
            _add("SCRUB-01", "reject", m.start(), m.end(), msg)
    for m in _SCRUB01_HEX64_RE.finditer(text):
        prefix = text[max(0, m.start() - 48) : m.start()]
        km = _KEY_BEFORE_HEX_RE.search(prefix)
        if km and km.group(1).lower() in ALLOWED_DIGEST_FIELD_NAMES:
            continue
        if (km and _SCRUB01_KEY_IDENT_RE.search(km.group(1))) or _SCRUB01_KEY_IDENT_RE.search(prefix):
            _add("SCRUB-01", "reject", m.start(), m.end(), "unexempted 64-hex private/seed key material")
    if (mn_ln := _has_bare_bip39_mnemonic(text, deadline)) is not None:
        findings.append(ScrubFinding(rel_file, "SCRUB-01", "reject", view_name, mn_ln, "valid-checksum BIP-39 mnemonic detected", excerpt=f"<redacted SCRUB-01 match at line {mn_ln}>"))

    _check_deadline(deadline, f"{view_name}:SCRUB-02")
    for rx, msg in ((_SCRUB02_SESSION_RE, "Pubky session secret"), (_SCRUB02_SIGNUP_RE, "Pubky signup/invite token"), (_SCRUB02_CONN_RE, "TEST_PUBKY_CONNECTION_STRING password leak")):
        for m in rx.finditer(text):
            _add("SCRUB-02", "reject", m.start(), m.end(), msg)
    for m in _SCRUB02_ADMIN_RE.finditer(text):
        if m.group(1) == "[REDACTED_CK_SCRUB]":
            continue
        _add("SCRUB-02", "reject", m.start(), m.end(), "X-Admin-Password secret")

    _check_deadline(deadline, f"{view_name}:SCRUB-03")
    for m in _SCRUB03_RE.finditer(text):
        _add("SCRUB-03", "reject", m.start(), m.end(), "cloud/VCS/LLM/PEM/JWT credential detected")
    for m in _SCRUB03_ENV_RE.finditer(text):
        if m.group(2) == "[REDACTED_CK_SCRUB]":
            continue
        _add("SCRUB-03", "reject", m.start(), m.end(), "secret environment variable assignment detected")

    _check_deadline(deadline, f"{view_name}:SCRUB-04")
    rw_action = "rewrite" if view_name == "raw" else "reject"
    for m in _SCRUB04_EMAIL_RE.finditer(text):
        if m.group(2).lower() not in ALLOWED_EMAIL_DOMAINS:
            _add("SCRUB-04", rw_action, m.start(), m.end(), "non-example email address detected", repl=("user@example.com" if rw_action == "rewrite" else None))
    for m in _SCRUB04_REJECT_RE.finditer(text):
        _add("SCRUB-04", "reject", m.start(), m.end(), "PII phone or gov ID detected")

    _check_deadline(deadline, f"{view_name}:SCRUB-05")
    for rx, msg, repl in ((_SCRUB05_PATH_RE, "local user path leakage", "/workspace/"), (_SCRUB05_IP_RE, "private RFC1918 IP", "127.0.0.1"), (_SCRUB05_LAN_RE, "LAN .local hostname", "localhost")):
        for m in rx.finditer(text):
            _add("SCRUB-05", rw_action, m.start(), m.end(), msg, repl=(repl if rw_action == "rewrite" else None))

    _check_deadline(deadline, f"{view_name}:SCRUB-06")
    for rx, msg in ((_SCRUB06_PROMPT_RE, "prompt-injection marker"), (_SCRUB06_SHELL_RE, "malicious shell payload")):
        for m in rx.finditer(text):
            _add("SCRUB-06", "reject", m.start(), m.end(), msg)

    _check_deadline(deadline, f"{view_name}:SCRUB-07")
    for m in _SCRUB07_RESTRICTIVE_RE.finditer(text):
        _add("SCRUB-07", "reject", m.start(), m.end(), f"disallowed license marker {m.group(0)!r}")
    has_valid_code_header = False
    for m in _SCRUB07_SPDX_DECL_RE.finditer(text):
        is_hdr = m.group(1) is not None
        expr = (m.group(1) or m.group(2) or "").strip().rstrip("*/-->").strip()
        if not expr:
            continue
        eff_cat = _resolve_spdx_category(rel_file, is_hdr, license_category)
        try:
            evaluate_spdx_no_denied_leaves(expr, category=eff_cat)  # type: ignore[arg-type]
            ln_idx = _pos_to_lc(m.start())[0]
            if is_hdr and eff_cat == "third_party_code" and ln_idx <= 15 and lines[ln_idx - 1].lstrip().startswith(("#", "//", "/*", "*", "--", ";")):
                has_valid_code_header = True
        except SpdxError:
            _add("SCRUB-07", "reject", m.start(), m.end(), f"non-OL9 SPDX license declaration rejected for category {eff_cat!r}")
    sfx = Path(rel_file).suffix.lower() if rel_file != "<memory>" else ""
    if view_name == "raw" and rel_file != "<memory>" and text.strip() and not has_valid_code_header:
        if sfx in _CODE_EXTS:
            if not _verify_provenance_digest(provenance, text, rel_file, "third_party_code"):
                findings.append(ScrubFinding(rel_file, "SCRUB-07", "reject", "raw", 1, "headerless external code missing Ring 1/2 SPDX header and verified provenance digest"))
        elif sfx not in _DATA_EXTS:
            req_cat = "dataset_and_base_weights" if license_category == "dataset_and_base_weights" else "third_party_code"
            if not _verify_provenance_digest(provenance, text, rel_file, req_cat):
                findings.append(ScrubFinding(rel_file, "SCRUB-07", "reject", "raw", 1, "unknown-extension file missing SPDX header and verified provenance digest"))

    _check_deadline(deadline, f"{view_name}:SCRUB-08")
    for m in _SCRUB08_RE.finditer(text):
        _add("SCRUB-08", "reject", m.start(), m.end(), "private-answer/oracle hash forbidden in public manifests")
    for m in _SCRUB08_KEY_RE.finditer(text):
        _add("SCRUB-08", "reject", m.start(), m.end(), f"banned unsalted private hash field {m.group(0)!r}")
    if priv_full or priv_pref:
        pf = priv_full or {}
        pp = priv_pref or {}
        for m in _HEX_TOKEN_RE.finditer(text):
            hx = m.group(1).lower()
            if len(hx) in {32, 40, 64, 96, 128} and hx in pf:
                _add("SCRUB-08", "reject", m.start(), m.end(), f"unsalted {pf[hx]} digest of sealed private prompt/oracle detected")
            elif len(hx) >= 32 and hx[:32] in pp:
                _add("SCRUB-08", "reject", m.start(), m.end(), f"truncated unsalted {pp[hx[:32]]} prefix of sealed private prompt/oracle detected")
    return findings


def _compute_rewritten_text(raw_text: str) -> str:
    txt = _SCRUB05_PATH_RE.sub("/workspace/", raw_text)
    txt = _SCRUB05_IP_RE.sub("127.0.0.1", txt)
    txt = _SCRUB05_LAN_RE.sub("localhost", txt)
    return _SCRUB04_EMAIL_RE.sub(lambda m: m.group(0) if m.group(2).lower() in ALLOWED_EMAIL_DOMAINS else "user@example.com", txt)


def _build_private_digest_tables(
    private_oracle_answers: Sequence[str],
    private_prompts: Sequence[str],
) -> tuple[dict[str, str], dict[str, str]]:
    priv_full: dict[str, str] = {}
    priv_pref: dict[str, str] = {}
    for item in (*private_oracle_answers, *private_prompts):
        for var in {item, item.strip()}:
            if not var:
                continue
            rb = var.encode("utf-8")
            md5 = hashlib.md5(rb).hexdigest()
            s1 = hashlib.sha1(rb).hexdigest()
            s256 = hashlib.sha256(rb).hexdigest()
            b3 = blake3.blake3(rb).hexdigest()
            s384 = hashlib.sha384(rb).hexdigest()
            s512 = hashlib.sha512(rb).hexdigest()
            priv_full[md5] = "MD5"
            priv_full[s1] = "SHA-1"
            priv_full[s256] = "SHA-256"
            priv_full[b3] = "BLAKE3"
            priv_full[s384] = "SHA-384"
            priv_full[s512] = "SHA-512"
            priv_pref[s1[:32]] = "SHA-1"
            priv_pref[s256[:32]] = "SHA-256"
            priv_pref[b3[:32]] = "BLAKE3"
            priv_pref[s384[:32]] = "SHA-384"
            priv_pref[s512[:32]] = "SHA-512"
    return priv_full, priv_pref


def scrub_text(
    text: str,
    *,
    rel_file: str = "<memory>",
    max_cpu_ms: float = MAX_CPU_MS,
    license_category: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    private_oracle_answers: Sequence[str] = (),
    private_prompts: Sequence[str] = (),
    require_permissive_spdx: bool = False,
    _budget: Any = None,
) -> tuple[list[ScrubFinding], str]:
    """Scan UTF-8 text across all 4 canonical views with fail-closed caps and depth > 3 rejection."""
    if license_category is not None and license_category not in {"third_party_code", "dataset_and_base_weights"}:
        raise ValueError(f"invalid license_category {license_category!r}")
    ranges, starts, _ = load_unicode_16_default_ignorable_ranges()
    if "\x00" in text:
        raise ScrubContainmentError(f"NUL byte rejected in {rel_file}")
    deadline = time.monotonic() + (max_cpu_ms / 1000.0)
    priv_full, priv_pref = _build_private_digest_tables(private_oracle_answers, private_prompts)
    findings: list[ScrubFinding] = []
    if rel_file != "<memory>":
        p = Path(rel_file)
        if p.name.lower() in _SENSITIVE_NAMES or p.suffix.lower() in _SENSITIVE_EXTS:
            findings.append(ScrubFinding(rel_file, "SCRUB-01", "reject", "raw", 1, f"private key or recovery artifact filename rejected ({p.name})", excerpt="<redacted SCRUB-01 path match>"))
    limit_hit = False
    budget_tok = _ACTIVE_SCRUB_BUDGET.set(_budget)
    try:
        if _budget is not None and not _budget.check_time():
            raise ScrubLimitError("decode/AST/CPU budget exceeded during SCRUB scan (entry)")
        findings.extend(_scan_view(text, rel_file=rel_file, view_name="raw", deadline=deadline, license_category=license_category, provenance=provenance, priv_full=priv_full, priv_pref=priv_pref))
        stripped, ign_hits = strip_unicode_16_default_ignorables(text, deadline, ranges=ranges, starts=starts)
        if ign_hits:
            sample = ", ".join(f"U+{cp:04X}" for _, cp in ign_hits[:8])
            findings.append(ScrubFinding(rel_file, "SCRUB-06", "reject", "nfkc_stripped", ign_hits[0][0], f"Unicode 16.0.0 Default_Ignorable_Code_Point detected ({len(ign_hits)}: {sample})", excerpt=f"<redacted SCRUB-06 ignorable codepoint at line {ign_hits[0][0]}>"))
        nfkc_view = _normalize_nfkc_chunked(stripped, deadline)
        if nfkc_view != text:
            findings.extend(_scan_view(nfkc_view, rel_file=rel_file, view_name="nfkc_stripped", deadline=deadline, license_category=license_category, provenance=provenance, priv_full=priv_full, priv_pref=priv_pref))
        folded_view = _build_collapsed_and_folded_view(nfkc_view, deadline)
        findings.extend(_scan_view(folded_view, rel_file=rel_file, view_name="collapsed_ast_folded", deadline=deadline, license_category=license_category, provenance=provenance, priv_full=priv_full, priv_pref=priv_pref))
        decoded_view, depth_exceeded, dec_ign_hits = _build_recursive_decoded_view(nfkc_view + "\n" + folded_view, deadline, ranges=ranges, starts=starts)
        if dec_ign_hits:
            sample = ", ".join(f"U+{cp:04X}" for _, cp in dec_ign_hits[:8])
            findings.append(ScrubFinding(rel_file, "SCRUB-06", "reject", "decoded_recursive", dec_ign_hits[0][0], f"Unicode 16.0.0 Default_Ignorable_Code_Point detected in decoded view ({len(dec_ign_hits)}: {sample})", excerpt=f"<redacted SCRUB-06 ignorable codepoint at line {dec_ign_hits[0][0]}>"))
        if depth_exceeded:
            findings.append(ScrubFinding(rel_file, "SCRUB-06", "reject", "decoded_recursive", 1, f"decode obfuscation depth exceeded max_decode_depth={MAX_DECODE_DEPTH} (fail-closed)"))
        if decoded_view:
            findings.extend(_scan_view(decoded_view, rel_file=rel_file, view_name="decoded_recursive", deadline=deadline, license_category=license_category, provenance=provenance, priv_full=priv_full, priv_pref=priv_pref))
        if require_permissive_spdx:
            has_spdx_hdr = False
            eff_cat = license_category or "third_party_code"
            for sm in _SCRUB07_SPDX_DECL_RE.finditer(nfkc_view):
                if sm.group(1) is None:
                    continue
                expr = sm.group(1).strip().rstrip("*/-->").strip()
                try:
                    evaluate_spdx_no_denied_leaves(expr, category=eff_cat)  # type: ignore[arg-type]
                    has_spdx_hdr = True
                    break
                except SpdxError:
                    pass
            if not has_spdx_hdr:
                findings.append(ScrubFinding(rel_file, "SCRUB-07", "reject", "nfkc_stripped", 1, "missing affirmative Ring 2 permissive SPDX provenance header"))
    except ScrubLimitError as exc:
        limit_hit = True
        findings.append(ScrubFinding(rel_file, "SCRUB-06", "reject", "resource_limit", 1, str(exc)))
    finally:
        _ACTIVE_SCRUB_BUDGET.reset(budget_tok)

    seen_k: set[tuple[str, str, str, int, str]] = set()
    has_secret = any(f.action == "reject" and f.rule_id in _SECRET_RULES for f in findings)
    raw_rw = {(f.rule_id, f.detail) for f in findings if f.view == "raw" and f.action == "rewrite"}
    uniq: list[ScrubFinding] = []
    for f in findings:
        if f.view in {"collapsed_ast_folded", "nfkc_stripped"} and f.rule_id in {"SCRUB-04", "SCRUB-05"} and (f.rule_id, f.detail) in raw_rw:
            continue
        safe_detail = _scrub_colocated_secrets(f.detail)
        key = (f.file, f.rule_id, f.view, f.line, safe_detail)
        if key not in seen_k:
            seen_k.add(key)
            safe_exc = f"<redacted {f.rule_id} match at line {f.line}>" if (has_secret and f.excerpt is not None) else f.excerpt
            uniq.append(ScrubFinding(f.file, f.rule_id, f.action, f.view, f.line, safe_detail, replacement=f.replacement, excerpt=safe_exc))
    return uniq, (text if limit_hit else _compute_rewritten_text(text))


def _open_dir_chain_nofollow(path: Path) -> int:
    if ".." in path.parts:
        raise ScrubContainmentError(f"path traversal segment '..' rejected: {path}")
    abs_p = Path(os.path.abspath(path))
    o_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    o_nof = o_dir | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", o_dir)
    try:
        for idx, seg in enumerate(abs_p.parts[1:], 1):
            try:
                nxt = os.open(seg, o_nof, dir_fd=cur_fd)
            except OSError as exc:
                if sys.platform == "darwin" and idx == 1 and seg in _MACOS_OS_ROOT_LINKS:
                    try:
                        target = os.readlink(seg, dir_fd=cur_fd)
                    except OSError:
                        target = ""
                    if target in {f"private/{seg}", f"/private/{seg}"}:
                        priv_fd = os.open("private", o_nof, dir_fd=cur_fd)
                        try:
                            nxt = os.open(seg, o_nof, dir_fd=priv_fd)
                        finally:
                            os.close(priv_fd)
                    else:
                        raise ScrubContainmentError(f"symlink rejected: /{seg}") from exc
                else:
                    raise ScrubContainmentError(f"symlink, non-directory, or unreadable ancestor {seg!r}: {exc}") from exc
            os.close(cur_fd); cur_fd = nxt
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _read_regular_at(dir_fd: int, name: str, rel: str) -> tuple[bytes, tuple[int, int]]:
    try:
        lst = os.lstat(name, dir_fd=dir_fd)
    except OSError as exc:
        raise ScrubContainmentError(f"inaccessible path {rel}: {exc}") from exc
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or lst.st_nlink > 1:
        raise ScrubContainmentError(f"symlink, FIFO, or hardlink rejected: {rel}")
    try:
        ffd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    except OSError as exc:
        raise ScrubContainmentError(f"cannot open {rel}: {exc}") from exc
    try:
        fst = os.fstat(ffd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino) or fst.st_nlink > 1 or fst.st_size > MAX_EXPANDED_BYTES:
            os.close(ffd)
            raise ScrubContainmentError(f"non-regular, hardlinked, >2 MiB, or swapped file rejected: {rel}")
        with os.fdopen(ffd, "rb") as fh:
            raw = fh.read(MAX_EXPANDED_BYTES + 1)
    except ScrubContainmentError:
        raise
    except OSError as exc:
        raise ScrubContainmentError(f"read failed on {rel}: {exc}") from exc
    if len(raw) > MAX_EXPANDED_BYTES:
        raise ScrubContainmentError(f"file exceeded 2 MiB scrub cap during read: {rel}")
    return raw, (fst.st_dev, fst.st_ino)


def _atomic_rewrite_at(dir_fd: int, name: str, expected_id: tuple[int, int], rel: str, content: str) -> None:
    try:
        lst = os.lstat(name, dir_fd=dir_fd)
    except OSError as exc:
        raise ScrubContainmentError(f"target missing before rewrite {rel}: {exc}") from exc
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or lst.st_nlink > 1 or (lst.st_dev, lst.st_ino) != expected_id:
        raise ScrubContainmentError(f"TOCTOU target change before apply rewrite: {rel}")
    tmp = f".{name}.{secrets.token_hex(6)}.scrubtmp"
    tfd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600, dir_fd=dir_fd)
    try:
        with os.fdopen(tfd, "wb") as fh:
            fh.write(content.encode("utf-8")); fh.flush(); os.fsync(fh.fileno())
        lst2 = os.lstat(name, dir_fd=dir_fd)
        if stat.S_ISLNK(lst2.st_mode) or lst2.st_nlink > 1 or (lst2.st_dev, lst2.st_ino) != expected_id:
            raise ScrubContainmentError(f"TOCTOU symlink/inode swap detected at replace: {rel}")
        os.replace(tmp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    except Exception:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise


def scrub_path(target: Path, *, preview: bool = True, apply_rewrites: bool = False, license_category: str | None = None, provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if preview and apply_rewrites:
        raise ValueError("cannot combine --preview with --apply")
    if ".." in target.parts:
        raise ScrubContainmentError(f"path traversal segment '..' rejected: {target}")
    ucd_digest = verify_unicode_16_table_integrity()
    all_findings: list[dict[str, Any]] = []
    diffs: dict[str, list[str]] = {}
    pending: list[tuple[int, str, tuple[int, int], str, str, str]] = []
    files_scanned = 0

    def _scan_one(dir_fd: int, name: str, rel: str, full_disp: str) -> None:
        nonlocal files_scanned
        raw, fid = _read_regular_at(dir_fd, name, rel)
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ScrubContainmentError(f"invalid UTF-8 in {rel}: {exc}") from exc
        files_scanned += 1
        f_list, proposed = scrub_text(text, rel_file=rel, license_category=license_category, provenance=provenance)
        all_findings.extend(f.to_dict() for f in f_list)
        has_secret_reject = any(f.action == "reject" and f.rule_id in _SECRET_RULES for f in f_list)
        has_limit = any(f.view == "resource_limit" for f in f_list)
        if proposed != text and not has_limit:
            diffs[rel] = ["<diff suppressed: file contains rejected secrets>"] if has_secret_reject else list(difflib.unified_diff(text.splitlines(keepends=True), proposed.splitlines(keepends=True), fromfile=f"a/{rel}", tofile=f"b/{rel}"))
            if apply_rewrites and not preview:
                pending.append((os.dup(dir_fd), name, fid, rel, proposed, full_disp))

    def _walk_fd(dir_fd: int, rel_prefix: str, disp_prefix: Path) -> None:
        try:
            entries = sorted(os.listdir(dir_fd))
        except OSError as exc:
            raise ScrubContainmentError(f"unreadable directory during scrub walk: {exc}") from exc
        for name in entries:
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            try:
                st = os.lstat(name, dir_fd=dir_fd)
            except OSError as exc:
                raise ScrubContainmentError(f"inaccessible entry {rel}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise ScrubContainmentError(f"symlink rejected: {rel}")
            if stat.S_ISDIR(st.st_mode):
                try:
                    sub_fd = os.open(name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
                except OSError as exc:
                    raise ScrubContainmentError(f"unreadable directory during scrub walk: {rel}: {exc}") from exc
                try:
                    _walk_fd(sub_fd, rel, disp_prefix / name)
                finally:
                    os.close(sub_fd)
            elif stat.S_ISREG(st.st_mode):
                _scan_one(dir_fd, name, rel, str(disp_prefix / name))
            else:
                raise ScrubContainmentError(f"non-regular file (FIFO/socket/device) rejected: {rel}")

    abs_target = Path(os.path.abspath(target))
    if not abs_target.name:
        raise ScrubContainmentError("refusing filesystem root scrub target")
    parent_fd = _open_dir_chain_nofollow(abs_target.parent)
    try:
        try:
            tst = os.lstat(abs_target.name, dir_fd=parent_fd)
        except OSError as exc:
            raise ScrubContainmentError(f"target inaccessible: {target}: {exc}") from exc
        if stat.S_ISLNK(tst.st_mode):
            raise ScrubContainmentError(f"symlink target rejected: {target}")
        if stat.S_ISREG(tst.st_mode):
            _scan_one(parent_fd, abs_target.name, abs_target.name, str(target))
        elif stat.S_ISDIR(tst.st_mode):
            try:
                root_fd = os.open(abs_target.name, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
            except OSError as exc:
                raise ScrubContainmentError(f"unreadable directory target: {target}: {exc}") from exc
            try:
                _walk_fd(root_fd, "", target)
            finally:
                os.close(root_fd)
        else:
            raise ScrubContainmentError(f"non-regular target rejected: {target}")

        reject_count = sum(1 for f in all_findings if f["action"] == "reject")
        rewrite_count = sum(1 for f in all_findings if f["action"] == "rewrite")
        mutated: list[str] = []
        post_findings: list[dict[str, Any]] = []
        applied = False
        if apply_rewrites and not preview and reject_count == 0 and pending:
            for pfd, name, fid, rel, proposed, full_disp in pending:
                _atomic_rewrite_at(pfd, name, fid, rel, proposed)
                mutated.append(full_disp)
                pf, _ = scrub_text(proposed, rel_file=rel, license_category=license_category, provenance=provenance)
                post_findings.extend(f.to_dict() for f in pf)
            applied = True
    finally:
        os.close(parent_fd)
        for pfd, *_ in pending:
            os.close(pfd)

    clean = (reject_count == 0 and rewrite_count == 0) if not applied else (len(post_findings) == 0)
    return {
        "schema": "common-knowledge.scrub.v1", "preview": bool(preview), "applied": applied, "clean": clean,
        "unicode_table_sha256": ucd_digest, "files_scanned": files_scanned,
        "reject_count": reject_count, "rewrite_count": rewrite_count, "findings": all_findings,
        "post_apply_findings": post_findings, "diffs": diffs, "mutated_files": mutated, "exit_code": 0 if clean else 1,
    }
