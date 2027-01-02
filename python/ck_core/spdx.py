# SPDX-License-Identifier: Apache-2.0
"""OL9 Three-Ring SPDX 2.2 boolean expression parser and selected-branch evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from ck_core.constants import (
    ALLOWED_SPDX_WITH_PAIRS, BANNED_PACKAGE_EXACT, BANNED_PACKAGE_PREFIXES,
    DATASET_AND_BASE_WEIGHTS_SPDX, FIRST_PARTY_SPDX, HARD_DENIED_SPDX_EXACT,
    HARD_DENIED_SPDX_PREFIXES, PUBLIC_DOMAIN_PROVENANCE, PUBLIC_DOMAIN_SPDX,
    THIRD_PARTY_CODE_SPDX,
)

MAX_SPDX_BYTES, MAX_SPDX_TOKENS, MAX_SPDX_DEPTH = 4096, 256, 32
_ASCII_WS, _PEP503_RE = frozenset(" \t\n\r"), re.compile(r"[-_.]+")
LicenseCategory = Literal["first_party", "third_party_code", "dataset_and_base_weights"]
_ALLOWLISTS: dict[LicenseCategory, frozenset[str]] = {
    "first_party": frozenset(FIRST_PARTY_SPDX),
    "third_party_code": frozenset(THIRD_PARTY_CODE_SPDX),
    "dataset_and_base_weights": frozenset(DATASET_AND_BASE_WEIGHTS_SPDX),
}


class SpdxError(ValueError):
    """Raised when an SPDX expression is malformed or rejected by OL9 policy."""


def canonicalize_pep503(name: str) -> str:
    s = name.strip().lower()
    if s.startswith("@") and "/" in s:
        scope, pkg = s.split("/", 1)
        return f"{scope}/{_PEP503_RE.sub('-', pkg)}"
    return _PEP503_RE.sub("-", s)


@dataclass(frozen=True)
class _Simple:
    license_id: str
    exception: str | None = None


@dataclass(frozen=True)
class _And:
    left: _Expr
    right: _Expr


@dataclass(frozen=True)
class _Or:
    left: _Expr
    right: _Expr


_Expr = _Simple | _And | _Or


def _tokenize(expr: str) -> list[tuple[str, str]]:
    if len(expr.encode("utf-8")) > MAX_SPDX_BYTES:
        raise SpdxError(f"SPDX expression exceeds {MAX_SPDX_BYTES}-byte cap")
    tokens, i, n = [], 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _ASCII_WS:
            i += 1
            continue
        if len(tokens) >= MAX_SPDX_TOKENS:
            raise SpdxError(f"SPDX expression exceeds {MAX_SPDX_TOKENS}-token cap")
        if ch in "()":
            tokens.append(("LPAREN" if ch == "(" else "RPAREN", ch))
            i += 1
            continue
        start = i
        while i < n and expr[i].isascii() and (expr[i].isalnum() or expr[i] in "-.+_"):
            i += 1
        if i == start:
            raise SpdxError(f"unexpected character {ch!r} in SPDX expression")
        w = expr[start:i]
        tokens.append((w, w) if w in {"AND", "OR", "WITH"} else ("IDENT", w))
    if not tokens:
        raise SpdxError("empty SPDX expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens, self._pos, self._depth = tokens, 0, 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def parse(self) -> _Expr:
        node = self._parse_or()
        if self._pos != len(self._tokens):
            raise SpdxError(f"trailing token {self._tokens[self._pos][1]!r}")
        return node

    def _parse_or(self) -> _Expr:
        left = self._parse_and()
        while (tok := self._peek()) is not None and tok[0] == "OR":
            self._pos += 1
            left = _Or(left, self._parse_and())
        return left

    def _parse_and(self) -> _Expr:
        left = self._parse_primary()
        while (tok := self._peek()) is not None and tok[0] == "AND":
            self._pos += 1
            left = _And(left, self._parse_primary())
        return left

    def _parse_primary(self) -> _Expr:
        tok = self._peek()
        if tok is None:
            raise SpdxError("unexpected end of SPDX expression")
        if tok[0] == "LPAREN":
            self._depth += 1
            if self._depth > MAX_SPDX_DEPTH:
                raise SpdxError(f"SPDX parenthesis nesting exceeds depth {MAX_SPDX_DEPTH}")
            self._pos += 1
            inner = self._parse_or()
            if (c := self._peek()) is None or c[0] != "RPAREN":
                raise SpdxError("unclosed '(' in SPDX expression")
            self._pos += 1
            self._depth -= 1
            return inner
        if tok[0] == "IDENT":
            self._pos += 1
            lic, exc = tok[1], None
            if (nxt := self._peek()) is not None and nxt[0] == "WITH":
                self._pos += 1
                if (et := self._peek()) is None or et[0] != "IDENT":
                    raise SpdxError("expected SPDX exception identifier after WITH")
                self._pos += 1
                exc = et[1]
            return _Simple(license_id=lic, exception=exc)
        raise SpdxError(f"expected license identifier or '(', got {tok[1]!r}")


def is_hard_denied_spdx(license_id: str) -> bool:
    return license_id.upper() in HARD_DENIED_SPDX_EXACT or any(license_id.lower().startswith(p.lower()) for p in HARD_DENIED_SPDX_PREFIXES)


def _eval_candidates(node: _Expr, category: LicenseCategory) -> list[tuple[str, frozenset[str]]]:
    allow = _ALLOWLISTS[category]
    if isinstance(node, _Simple):
        if is_hard_denied_spdx(node.license_id) or node.license_id not in allow:
            return []
        if node.exception is not None:
            if category == "first_party" or (node.license_id, node.exception) not in ALLOWED_SPDX_WITH_PAIRS:
                return []
            return [(f"{node.license_id} WITH {node.exception}", frozenset({node.license_id}))]
        return [(node.license_id, frozenset({node.license_id}))]
    if isinstance(node, _And):
        lc, rc = _eval_candidates(node.left, category), _eval_candidates(node.right, category)
        out: list[tuple[str, frozenset[str]]] = []
        for ls, ll in lc:
            for rs, rl in rc:
                if len(out) >= 64:
                    return out
                out.append((f"({ls} AND {rs})", ll | rl))
        return out
    return (_eval_candidates(node.left, category) + _eval_candidates(node.right, category))[:64]


def validate_public_domain_provenance(code: str) -> str:
    if code not in PUBLIC_DOMAIN_PROVENANCE:
        raise SpdxError(f"invalid public_domain_provenance {code!r}")
    return code


def _provenance_matches(leaves: frozenset[str], category: LicenseCategory, prov: str | None) -> tuple[bool, str]:
    pd = leaves & PUBLIC_DOMAIN_SPDX
    if category != "dataset_and_base_weights":
        return (prov is None, "public_domain_provenance is only valid for dataset_and_base_weights")
    if not pd:
        return (prov is None, "public_domain_provenance supplied for non-public-domain chosen branch")
    if prov is None:
        return (False, "public_domain_provenance required for chosen CC0-1.0, PDM-1.0, or Unlicense branch")
    if prov not in PUBLIC_DOMAIN_PROVENANCE:
        return (False, f"invalid public_domain_provenance {prov!r}")
    if "CC0-1.0" in pd and prov == "pdm_1_0":
        return (False, "CC0-1.0 is incompatible with public_domain_provenance 'pdm_1_0'")
    if "PDM-1.0" in pd and prov == "cc0_dedication":
        return (False, "PDM-1.0 is incompatible with public_domain_provenance 'cc0_dedication'")
    return (True, "")


def evaluate_spdx_with_leaves(expr: str, category: LicenseCategory = "third_party_code", public_domain_provenance: str | None = None) -> tuple[str, frozenset[str]]:
    if not isinstance(expr, str) or not expr:
        raise SpdxError("SPDX expression must be a non-empty string")
    if category not in _ALLOWLISTS:
        raise SpdxError(f"unknown permissive license category {category!r}")
    if public_domain_provenance is not None:
        if category != "dataset_and_base_weights":
            raise SpdxError("public_domain_provenance is only valid for dataset_and_base_weights")
        validate_public_domain_provenance(public_domain_provenance)
    cands = _eval_candidates(_Parser(_tokenize(expr)).parse(), category)
    if not cands:
        raise SpdxError(f"no branch of {expr!r} satisfied permissive {category} allowlist")
    last_reason = "no branch satisfied public_domain_provenance rules"
    for chosen, leaves in cands:
        ok, reason = _provenance_matches(leaves, category, public_domain_provenance)
        if ok:
            return chosen, leaves
        last_reason = reason
    raise SpdxError(last_reason)


def evaluate_spdx(expr: str, category: LicenseCategory = "third_party_code", public_domain_provenance: str | None = None) -> str:
    return evaluate_spdx_with_leaves(expr, category=category, public_domain_provenance=public_domain_provenance)[0]


def validate_spdx_expression(expr: str, category: LicenseCategory = "third_party_code", public_domain_provenance: str | None = None) -> str:
    return evaluate_spdx(expr, category=category, public_domain_provenance=public_domain_provenance)


CLASSIFIER_TO_SPDX: dict[str, str] = {
    "License :: OSI Approved :: Apache Software License": "Apache-2.0", "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: BSD License": "BSD-3-Clause", "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: zlib/libpng License": "Zlib", "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: OSI Approved :: PostgreSQL License": "PostgreSQL", "License :: OSI Approved :: Boost Software License 1.0 (BSL-1.0)": "BSL-1.0",
}
_LEGACY_SHORT_LIC = {"BSD": "BSD-3-Clause", "BSD License": "BSD-3-Clause", "MIT License": "MIT", "Apache 2.0": "Apache-2.0", "Apache Software License": "Apache-2.0"}
_RESTRICTIVE_TEXT_RE = re.compile(r"(?i)(?:gnu\s+(?:general|lesser|affero)|mozilla\s+public|eclipse\s+public|business\s+source|non[\s_-]*commercial|cc[\s_-]*by[\s_-]*(?:nc|sa|nd)|\b(?:a?gpl|lgpl|mpl|sspl|busl|cddl|epl|odbl|proprietary|copyleft)\b)")
_PREAMBLE_MARKERS: dict[str, tuple[str, ...]] = {
    "BSD-3-Clause": ("redistribution and use in source and binary forms",), "MIT": ("permission is hereby granted, free of charge",),
    "Apache-2.0": ("apache license", "2.0"), "ISC": ("permission to use, copy, modify",),
    "Zlib": ("altered source versions",), "PSF-2.0": ("python software foundation",),
    "BSL-1.0": ("boost software license",), "PostgreSQL": ("postgresql",),
}
_PEP508_TOK_RE = re.compile(r"""\s*(?:(===|==|!=|<=|>=|~=|<(?!>)|>|\(|\))|'([^']*)'|"([^"]*)"|(not\s+in\b|and\b|or\b|in\b)|([A-Za-z_][A-Za-z0-9_.]*))""")
_STRICT_VER_VARS = frozenset({"python_version", "python_full_version", "implementation_version"})
_PEP508_VER_VARS = _STRICT_VER_VARS | {"platform_release"}
_PEP508_IDENT = r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?"
_PEP508_HEAD_RE = re.compile(rf"^\s*({_PEP508_IDENT})(?:\s*\[\s*([^\]]*)\s*\])?(?:\s*(.*))?\s*$")
_PEP508_URL_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://|file:)[^\s]+$")
_PEP440_RE = re.compile(r"^\s*v?(?:(?P<ep>\d+)!)?(?P<rel>\d+(?:\.\d+)*)(?:[-_.]?(?P<pl>a|alpha|b|beta|c|rc|pre|preview)[-_.]?(?P<pn>\d*))?(?:-(?P<po1>\d+)|[-_.]?(?P<pol>post|rev|r)[-_.]?(?P<po2>\d*))?(?:[-_.]?(?P<dl>dev)[-_.]?(?P<dn>\d*))?(?:\+(?P<loc>[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*))?\s*$", re.I)
MAX_PEP508_BYTES, MAX_PEP508_TOKENS, MAX_PEP508_DEPTH = 4096, 256, 32


class _Sent:
    def __init__(self, hi: bool) -> None: self._hi = hi
    def __lt__(self, o: object) -> bool: return False if self._hi else (o is not self)
    def __gt__(self, o: object) -> bool: return (o is not self) if self._hi else False
    def __le__(self, o: object) -> bool: return (o is self) if self._hi else True
    def __ge__(self, o: object) -> bool: return True if self._hi else (o is self)

_INF, _NEG_INF = _Sent(True), _Sent(False)
_PRE_MAP = {"a": "a", "alpha": "a", "b": "b", "beta": "b", "c": "rc", "rc": "rc", "pre": "rc", "preview": "rc"}

def _ast_has_denied_leaf(node: _Expr) -> bool:
    return is_hard_denied_spdx(node.license_id) if isinstance(node, _Simple) else (_ast_has_denied_leaf(node.left) or _ast_has_denied_leaf(node.right))

def _ast_allowlisted_leaves(node: _Expr, category: LicenseCategory) -> frozenset[str]:
    return (frozenset({node.license_id}) if node.license_id in _ALLOWLISTS[category] else frozenset()) if isinstance(node, _Simple) else (_ast_allowlisted_leaves(node.left, category) | _ast_allowlisted_leaves(node.right, category))

def _assert_ast_all_leaves_allowed(node: _Expr, category: LicenseCategory) -> frozenset[str]:
    if isinstance(node, _Simple):
        if is_hard_denied_spdx(node.license_id):
            raise SpdxError(f"SPDX expression contains a hard-denied license leaf {node.license_id!r}")
        if node.license_id not in _ALLOWLISTS[category]:
            raise SpdxError(f"SPDX leaf {node.license_id!r} is outside permissive {category} allowlist")
        if node.exception is not None:
            if category == "first_party" or (node.license_id, node.exception) not in ALLOWED_SPDX_WITH_PAIRS:
                raise SpdxError(f"SPDX WITH pair '{node.license_id} WITH {node.exception}' is not allowed for {category}")
        return frozenset({node.license_id})
    return _assert_ast_all_leaves_allowed(node.left, category) | _assert_ast_all_leaves_allowed(node.right, category)

def evaluate_spdx_no_denied_leaves(expr: str, category: LicenseCategory = "third_party_code", public_domain_provenance: str | None = None) -> tuple[str, frozenset[str]]:
    if not isinstance(expr, str) or not expr.strip(): raise SpdxError("SPDX expression must be a non-empty string")
    if category not in _ALLOWLISTS: raise SpdxError(f"unknown permissive license category {category!r}")
    ast = _Parser(_tokenize(expr)).parse()
    leaves = _assert_ast_all_leaves_allowed(ast, category)
    return evaluate_spdx_with_leaves(expr, category=category, public_domain_provenance=public_domain_provenance)[0], leaves


CYCLONEDX_COMPONENT_TYPES: frozenset[str] = frozenset({
    "application", "framework", "library", "container", "platform", "operating-system",
    "device", "device-driver", "firmware", "file", "machine-learning-model", "data",
})
MAX_CDX_DEPTH = 32
MAX_CDX_TOTAL_COMPONENTS = 65_536
MAX_PERCENT_DECODE_ROUNDS = 4
_CDX_UUID_URN_RE = re.compile(r"\Aurn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
_CDX_ISO8601_Z_RE = re.compile(r"\A\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z\Z")
_CDX_HEX_LOWER_RE = re.compile(r"\A[0-9a-f]+\Z")
_CDX_HASH_LEN_BY_ALG: dict[str, int] = {"SHA-256": 64, "SHA-384": 96, "SHA-512": 128}
_CDX_RING3_EXACT_SEGMENTS: frozenset[str] = frozenset({"nvidia", "cuda", "pynvml"})
_CDX_RING3_PREFIXES: tuple[str, ...] = (
    "nvidia-", "nvidia_", "cuda-", "cuda_", "cudnn", "cublas", "nccl",
    "tensorrt", "nvml", "pynvml", "cu11", "cu12", "triton-", "com.nvidia", "com-nvidia",
)
_CDX_SEG_SPLIT_RE = re.compile(r"[/@?#:&=]+")


def _has_control_chars(s: str) -> bool:
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in s)


def _is_ascii_hex(b: int) -> bool:
    return (0x30 <= b <= 0x39) or (0x41 <= b <= 0x46) or (0x61 <= b <= 0x66)


def _percent_decode_once_strict(s: str) -> str:
    raw = s.encode("utf-8")
    out = bytearray()
    i, n = 0, len(raw)
    while i < n:
        b = raw[i]
        if b == 0x25:
            if i + 2 >= n:
                raise ValueError("truncated percent-escape")
            if not (_is_ascii_hex(raw[i + 1]) and _is_ascii_hex(raw[i + 2])):
                raise ValueError("malformed percent-escape")
            out.append(int(raw[i + 1 : i + 3], 16))
            i += 3
        else:
            out.append(b)
            i += 1
    try:
        return out.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError("percent-decoded bytes are not valid UTF-8") from exc


def _decode_percent_variants_strict(raw: str) -> list[str]:
    if _has_control_chars(raw):
        raise ValueError("control character disallowed")
    variants: list[str] = [raw]
    cur = raw
    for _ in range(MAX_PERCENT_DECODE_ROUNDS):
        if "%" not in cur:
            return variants
        nxt = _percent_decode_once_strict(cur)
        if _has_control_chars(nxt):
            raise ValueError("decoded control character disallowed")
        if nxt == cur:
            return variants
        variants.append(nxt)
        cur = nxt
    if "%" in cur:
        raise ValueError(f"percent-decoding did not converge within {MAX_PERCENT_DECODE_ROUNDS} rounds")
    return variants


def is_valid_cyclonedx_purl(purl: str) -> bool:
    """Return True when purl satisfies Package URL syntax with valid bounded percent-escapes."""
    if not isinstance(purl, str) or not purl:
        return False
    if _has_control_chars(purl) or any(ch.isspace() for ch in purl):
        return False
    if not purl.startswith("pkg:"):
        return False
    rest = purl[4:]
    if "#" in rest:
        rest, subpath = rest.split("#", 1)
        if not subpath:
            return False
    if "?" in rest:
        rest, qualifiers = rest.split("?", 1)
        if not qualifiers:
            return False
    if "/" not in rest:
        return False
    ptype, after_type = rest.split("/", 1)
    if (
        not ptype
        or not ("a" <= ptype[0] <= "z")
        or any(not (("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ".+-") for ch in ptype[1:])
    ):
        return False
    if "@" not in after_type:
        return False
    path_part, version = after_type.split("@", 1)
    if not path_part or not version or any(not seg for seg in path_part.split("/")):
        return False
    try:
        _decode_percent_variants_strict(purl)
    except ValueError:
        return False
    return True


def _matches_forbidden_token(raw: str) -> bool:
    low = raw.strip().lower()
    if not low:
        return False
    norm = canonicalize_pep503(low)
    return (
        low in BANNED_PACKAGE_EXACT
        or norm in BANNED_PACKAGE_EXACT
        or low in _CDX_RING3_EXACT_SEGMENTS
        or norm in _CDX_RING3_EXACT_SEGMENTS
        or any(low.startswith(p) or norm.startswith(p) for p in BANNED_PACKAGE_PREFIXES)
        or any(low.startswith(p) or norm.startswith(p) for p in _CDX_RING3_PREFIXES)
    )


def is_forbidden_ring3_component(raw: str) -> bool:
    """Return True when raw name, group, or purl matches Ring 3 vendor bans, OL9 banned packages, or invalid/over-encoded escapes."""
    if not isinstance(raw, str):
        return True
    if not raw.strip():
        return _has_control_chars(raw)
    try:
        variants = _decode_percent_variants_strict(raw)
    except ValueError:
        return True
    for variant in variants:
        if _matches_forbidden_token(variant):
            return True
        for seg in _CDX_SEG_SPLIT_RE.split(variant):
            if seg and _matches_forbidden_token(seg):
                return True
    return False


def extract_cyclonedx_license_expression(entry: Any) -> str:
    """Extract canonical SPDX string from a CycloneDX 1.6 license entry, rejecting dual-key and license.name smuggling."""
    if not isinstance(entry, dict):
        raise SpdxError("CycloneDX license entry must be an object")
    has_expr = "expression" in entry
    has_lic = "license" in entry
    if has_expr and has_lic:
        raise SpdxError("CycloneDX license entry cannot specify both 'expression' and 'license'")
    if has_expr:
        expr = entry["expression"]
        if not isinstance(expr, str) or not expr.strip():
            raise SpdxError("CycloneDX license 'expression' must be a non-empty string")
        return expr
    if has_lic:
        lic = entry["license"]
        if not isinstance(lic, dict):
            raise SpdxError("CycloneDX 'license' field must be an object")
        if "name" in lic:
            raise SpdxError("CycloneDX 'license.name' is disallowed (use canonical SPDX 'license.id' or 'expression')")
        lic_id = lic.get("id")
        if not isinstance(lic_id, str) or not lic_id.strip():
            raise SpdxError("CycloneDX 'license.id' must be a non-empty SPDX string")
        return lic_id
    raise SpdxError("CycloneDX license entry must specify canonical SPDX 'expression' or 'license.id'")


def _collect_cyclonedx_license_entries(
    entries: Any,
    *,
    category: LicenseCategory,
    label: str,
    errors: list[str],
    out_chosen_exprs: list[str],
    out_chosen_leaves: set[str],
) -> None:
    if not isinstance(entries, list) or not entries:
        errors.append(f"[sbom] {label}: missing or invalid non-empty 'licenses' array")
        return
    for entry in entries:
        try:
            expr = extract_cyclonedx_license_expression(entry)
            evaluate_spdx_no_denied_leaves(expr, category=category)
            chosen_expr, chosen_leaves = evaluate_spdx_with_leaves(expr, category=category)
            out_chosen_exprs.append(chosen_expr)
            out_chosen_leaves.update(chosen_leaves)
        except SpdxError as exc:
            errors.append(f"[sbom] {label}: failed permissive {category} license gate ({exc})")


def validate_cyclonedx_license_entries(
    entries: Any,
    *,
    category: LicenseCategory,
    label: str = "licenses",
) -> tuple[list[str], set[str]]:
    """Validate a CycloneDX 1.6 licenses array under strict all-leaf OL9 rules, returning (chosen_exprs, chosen_leaves)."""
    errors: list[str] = []
    chosen_exprs: list[str] = []
    chosen_leaves: set[str] = set()
    _collect_cyclonedx_license_entries(
        entries,
        category=category,
        label=label,
        errors=errors,
        out_chosen_exprs=chosen_exprs,
        out_chosen_leaves=chosen_leaves,
    )
    if errors:
        raise SpdxError(errors[0])
    return chosen_exprs, chosen_leaves


def validate_cyclonedx_sbom_document(
    sbom: Any,
    *,
    category: LicenseCategory = "third_party_code",
    allow_empty_components: bool = False,
    require_version_field: bool = False,
    require_serial_number: bool = False,
    require_component_type: bool = False,
    require_sha256_hash: bool = False,
    reject_all_zero_hashes: bool = False,
) -> tuple[list[str], set[str], set[str]]:
    """Shared CycloneDX 1.6 OL9 validator returning (errors, first_party_chosen_leaves, third_party_chosen_leaves)."""
    errors: list[str] = []
    fp_leaves: set[str] = set()
    tp_leaves: set[str] = set()
    if not isinstance(sbom, dict):
        return ["[sbom] root must be a JSON object"], fp_leaves, tp_leaves
    if sbom.get("bomFormat") != "CycloneDX" or sbom.get("specVersion") != "1.6":
        errors.append("[sbom] bomFormat must be 'CycloneDX' and specVersion '1.6'")
    if require_version_field or "version" in sbom:
        ver_val = sbom.get("version")
        if not isinstance(ver_val, int) or isinstance(ver_val, bool) or ver_val < 1:
            errors.append("[sbom] 'version' must be integer >= 1")
    if require_serial_number or "serialNumber" in sbom:
        sn = sbom.get("serialNumber")
        if not isinstance(sn, str) or not _CDX_UUID_URN_RE.match(sn):
            errors.append("[sbom] 'serialNumber' must match urn:uuid:<uuid>")

    total_components = 0

    def _walk_component(
        comp: Any,
        label: str,
        cat: LicenseCategory,
        child_cat: LicenseCategory,
        require_purl_hash: bool,
        depth: int,
    ) -> None:
        nonlocal total_components
        total_components += 1
        if depth > MAX_CDX_DEPTH or total_components > MAX_CDX_TOTAL_COMPONENTS or not isinstance(comp, dict):
            errors.append(f"[sbom] {label}: invalid component object, depth, or component count cap")
            return
        if require_component_type or "type" in comp:
            if comp.get("type") not in CYCLONEDX_COMPONENT_TYPES:
                errors.append(f"[sbom] {label}: invalid CycloneDX 1.6 type {comp.get('type')!r}")
        name, ver = comp.get("name"), comp.get("version")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"[sbom] {label}: missing non-empty 'name'")
            disp = label
        else:
            disp = name
            if is_forbidden_ring3_component(name):
                errors.append(f"[sbom] banned package in SBOM: {name}=={ver}")
        if not isinstance(ver, str) or not ver.strip() or _has_control_chars(ver):
            errors.append(f"[sbom] {disp}: missing non-empty 'version'")
        if "group" in comp:
            grp = comp["group"]
            if not isinstance(grp, str):
                errors.append(f"[sbom] {disp}: 'group' must be a string")
            elif is_forbidden_ring3_component(grp):
                errors.append(f"[sbom] banned package group in SBOM: {grp!r} ({disp})")
        if require_purl_hash or "purl" in comp:
            purl = comp.get("purl")
            if not isinstance(purl, str) or not is_valid_cyclonedx_purl(purl):
                errors.append(f"[sbom] {disp}=={ver}: missing or invalid 'purl'")
            elif is_forbidden_ring3_component(purl):
                errors.append(f"[sbom] banned package in SBOM purl: {purl!r}")
        if require_purl_hash or "hashes" in comp:
            hashes = comp.get("hashes")
            if not isinstance(hashes, list) or not hashes:
                errors.append(f"[sbom] {disp}=={ver}: missing required 'hashes'")
            else:
                has_sha256 = False
                for h in hashes:
                    alg, content = (h.get("alg"), h.get("content")) if isinstance(h, dict) else (None, None)
                    exp_len = _CDX_HASH_LEN_BY_ALG.get(alg) if isinstance(alg, str) else None
                    bad_zero = reject_all_zero_hashes and isinstance(content, str) and all(c == "0" for c in content)
                    if not exp_len or not isinstance(content, str) or len(content) != exp_len or not _CDX_HEX_LOWER_RE.match(content) or bad_zero:
                        errors.append(f"[sbom] {disp}=={ver}: malformed hash entry {h!r}")
                    elif alg == "SHA-256":
                        has_sha256 = True
                if require_sha256_hash and not has_sha256:
                    errors.append(f"[sbom] {disp}=={ver}: missing SHA-256 hash")
        target_leaves = fp_leaves if cat == "first_party" else tp_leaves
        _collect_cyclonedx_license_entries(
            comp.get("licenses"),
            category=cat,
            label=f"{disp}=={ver}",
            errors=errors,
            out_chosen_exprs=[],
            out_chosen_leaves=target_leaves,
        )
        if "components" in comp:
            nested = comp["components"]
            if not isinstance(nested, list):
                errors.append(f"[sbom] {disp}: nested 'components' must be an array")
            else:
                for idx, ch in enumerate(nested):
                    _walk_component(ch, f"{label}.components[{idx}]", child_cat, child_cat, True, depth + 1)

    md = sbom.get("metadata")
    if not isinstance(md, dict):
        errors.append("[sbom] missing or invalid 'metadata' object")
    else:
        if "timestamp" in md:
            ts = md["timestamp"]
            try:
                if not isinstance(ts, str) or not _CDX_ISO8601_Z_RE.match(ts):
                    raise ValueError("bad format")
                datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                errors.append("[sbom] metadata.timestamp must be valid ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ)")
        if "licenses" in md:
            _collect_cyclonedx_license_entries(
                md["licenses"],
                category="first_party",
                label="metadata.licenses",
                errors=errors,
                out_chosen_exprs=[],
                out_chosen_leaves=fp_leaves,
            )
        mc = md.get("component")
        if not isinstance(mc, dict):
            errors.append("[sbom] missing or invalid 'metadata.component'")
        else:
            _walk_component(mc, "metadata.component", "first_party", category, False, 0)

    comps = sbom.get("components")
    if not isinstance(comps, list):
        errors.append("[sbom] 'components' must be an array")
    else:
        if not comps and not allow_empty_components:
            errors.append("[sbom] 'components' must not be empty")
        for idx, comp in enumerate(comps):
            _walk_component(comp, f"components[{idx}]", category, category, True, 0)

    return errors, fp_leaves, tp_leaves

def resolve_python_dist_spdx(dist: object, pkg_name: str) -> str:
    """Fail-closed SPDX resolver across License-Expression, legacy License, and all License :: classifiers."""
    meta = dist.metadata  # type: ignore[attr-defined]
    raw_cls = (meta.get_all("Classifier") if hasattr(meta, "get_all") else meta.get("Classifier")) or []
    lic_cls = [c for c in ([raw_cls] if isinstance(raw_cls, str) else raw_cls) if isinstance(c, str) and c.startswith("License ::")]
    if bad := [c for c in lic_cls if c not in CLASSIFIER_TO_SPDX]: raise SpdxError(f"{pkg_name!r} carries unallowlisted license classifier {bad[0]!r}")
    mapped = list(dict.fromkeys(CLASSIFIER_TO_SPDX[c] for c in lic_cls))
    def _check_cls(leaves: frozenset[str]) -> None:
        for cid in mapped:
            if cid not in leaves and not (cid == "BSD-3-Clause" and bool(leaves & {"BSD-2-Clause", "BSD-3-Clause"})):
                raise SpdxError(f"{pkg_name!r} classifier {cid!r} contradicts license leaves {sorted(leaves)}")
    expr, raw_lic = (meta.get("License-Expression") or "").strip(), (meta.get("License") or "").strip()
    if expr:
        _, leaves = evaluate_spdx_no_denied_leaves(expr, category="third_party_code"); _check_cls(leaves)
        if raw_lic and "\n" not in raw_lic and len(raw_lic) <= 96:
            if not (evaluate_spdx_no_denied_leaves(_LEGACY_SHORT_LIC.get(raw_lic, raw_lic), category="third_party_code")[1] <= leaves):
                raise SpdxError(f"{pkg_name!r} legacy License {raw_lic!r} contradicts License-Expression {expr!r}")
        return expr
    if raw_lic:
        if "\n" not in raw_lic and len(raw_lic) <= 96:
            norm = _LEGACY_SHORT_LIC.get(raw_lic, raw_lic); _check_cls(evaluate_spdx_no_denied_leaves(norm, category="third_party_code")[1]); return norm
        if not mapped: raise SpdxError(f"{pkg_name!r} multiline legacy License lacks verifiable OSI classifiers")
        lines = raw_lic.splitlines()[:35]
        hdr = "\n".join(lines[: next((i for i, ln in enumerate(lines) if i >= 5 and (ln.strip().startswith("----") or ln.lstrip().startswith("Name:"))), len(lines))])[:2500]
        if _RESTRICTIVE_TEXT_RE.search(hdr): raise SpdxError(f"{pkg_name!r} multiline legacy License primary header contains restrictive prose")
        if any(not all(m in hdr.lower() for m in _PREAMBLE_MARKERS.get(cid, ())) for cid in mapped):
            raise SpdxError(f"{pkg_name!r} multiline legacy License primary header contradicts classifiers {mapped}")
    if not mapped: raise SpdxError(f"{pkg_name!r} lacks verifiable SPDX license metadata")
    cand = " OR ".join(mapped); evaluate_spdx_no_denied_leaves(cand, category="third_party_code"); return cand


def _pep508_env(extra: str) -> dict[str, str]:
    import os, platform, sys
    vi, iv = sys.version_info, sys.implementation.version
    impl_v = f"{iv.major}.{iv.minor}.{iv.micro}" + (f"{iv.releaselevel[0]}{iv.serial}" if iv.releaselevel != "final" else "")
    return {"os_name": os.name, "sys_platform": sys.platform, "platform_machine": platform.machine(), "platform_python_implementation": platform.python_implementation(), "platform_release": platform.release(), "platform_system": platform.system(), "platform_version": platform.version(), "python_version": f"{vi.major}.{vi.minor}", "python_full_version": f"{vi.major}.{vi.minor}.{vi.micro}", "implementation_name": sys.implementation.name, "implementation_version": impl_v, "extra": canonicalize_pep503(extra)}


def _parse_pep440(s: str) -> tuple[int, tuple[int, ...], tuple[int, ...], tuple[object, ...], tuple[object, ...], bool, bool, bool] | None:
    m = _PEP440_RE.match(s)
    if not m: return None
    ep, raw_rel = int(m.group("ep") or 0), tuple(int(p) for p in m.group("rel").split("."))
    rel = raw_rel
    while rel and rel[-1] == 0: rel = rel[:-1]
    pre = (_PRE_MAP[m.group("pl").lower()], int(m.group("pn") or 0)) if m.group("pl") else None
    post = ("post", int(m.group("po1") or m.group("po2") or 0)) if (m.group("po1") or m.group("pol")) else None
    dev = ("dev", int(m.group("dn") or 0)) if m.group("dl") else None
    loc_s = m.group("loc")
    loc = tuple((int(p), "") if p.isdigit() else (-1, p.lower()) for p in re.split(r"[-_.]", loc_s)) if loc_s else None
    _pre: object = _NEG_INF if (pre is None and post is None and dev is not None) else (_INF if pre is None else pre)
    _post: object = _NEG_INF if post is None else post
    _dev: object = _INF if dev is None else dev
    pub: tuple[object, ...] = (ep, rel, _pre, _post, _dev, _NEG_INF)
    full: tuple[object, ...] = (ep, rel, _pre, _post, _dev, _NEG_INF if loc is None else loc)
    return ep, raw_rel, rel, pub, full, (pre is not None or dev is not None), (post is not None), (loc is not None)


def _validate_pep440_spec(op: str, ver: str) -> None:
    if op == "===":
        if not ver: raise ValueError("empty === version")
        return
    if ver.endswith(".*"):
        if op not in {"==", "!="}: raise ValueError(f"wildcard not allowed with operator {op!r}")
        p = _parse_pep440(ver[:-2])
        if p is None or p[5] or p[6] or p[7]: raise ValueError(f"invalid PEP 440 wildcard version {ver!r}")
        return
    p = _parse_pep440(ver)
    if p is None: raise ValueError(f"invalid PEP 440 version {ver!r}")
    if op == "~=" and (len(p[1]) < 2 or p[7]): raise ValueError(f"invalid compatible release specifier ~={ver!r}")
    if op in {"<", "<=", ">", ">="} and p[7]: raise ValueError(f"local version disallowed with {op!r}")


def _pep440_match(lhs: str, op: str, rhs: str) -> bool | None:
    if op == "===": return lhs.lower() == rhs.lower()
    if rhs.endswith(".*"):
        _validate_pep440_spec(op, rhs)
        lv, rv = _parse_pep440(lhs), _parse_pep440(rhs[:-2])
        if lv is None or rv is None: return None
        pad = lv[1] + (0,) * max(0, len(rv[1]) - len(lv[1]))
        hit = lv[0] == rv[0] and pad[: len(rv[1])] == rv[1]
        return hit if op == "==" else (not hit)
    if op == "~=":
        _validate_pep440_spec(op, rhs)
        lv, rv = _parse_pep440(lhs), _parse_pep440(rhs)
        if lv is None or rv is None: raise ValueError(f"invalid ~= operand {lhs!r}")
        pref = rv[1][:-1]; pad = lv[1] + (0,) * max(0, len(pref) - len(lv[1]))
        return lv[3] >= rv[3] and lv[0] == rv[0] and pad[: len(pref)] == pref
    lv, rv = _parse_pep440(lhs), _parse_pep440(rhs)
    if lv is None or rv is None: return None
    if op == "<": return bool(lv[4] < rv[3]) and not (lv[5] and not rv[5] and lv[0] == rv[0] and lv[2] == rv[2])
    if op == ">": return bool(lv[4] > rv[3]) and not (((lv[6] and not rv[6]) or lv[7]) and lv[0] == rv[0] and lv[2] == rv[2])
    lk, rk = (lv[4], rv[4]) if (op in {"==", "!="} and rv[7]) else (lv[3], rv[3])
    return {"==": lk == rk, "!=": lk != rk, "<=": lk <= rk, ">=": lk >= rk}.get(op)  # type: ignore[operator]


def _tokenize_pep508_marker(marker: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []; pos, n, depth = 0, len(marker), 0
    while pos < n:
        if marker[pos].isspace(): pos += 1; continue
        if len(toks) >= MAX_PEP508_TOKENS: raise ValueError(f"PEP 508 marker exceeds {MAX_PEP508_TOKENS}-token cap")
        m = _PEP508_TOK_RE.match(marker, pos)
        if not m: raise ValueError(f"invalid PEP 508 marker token at {marker[pos:]!r}")
        pos = m.end()
        if g := m.group(1):
            depth += (1 if g == "(" else (-1 if g == ")" else 0))
            if depth < 0 or depth > MAX_PEP508_DEPTH: raise ValueError("PEP 508 marker parenthesis depth/balance invalid")
            toks.append(("OP" if g not in "()" else g, g))
        elif m.group(2) is not None or m.group(3) is not None: toks.append(("STR", m.group(2) if m.group(2) is not None else m.group(3)))
        elif m.group(4): kw = re.sub(r"\s+", " ", m.group(4)); toks.append((kw if kw in {"and", "or"} else "OP", kw))
        else: toks.append(("VAR", m.group(5)))
    if not toks or depth != 0: raise ValueError("empty or unbalanced PEP 508 marker")
    for (k1, v1), (k2, v2), (k3, v3) in zip(toks, toks[1:], toks[2:]):
        if k2 != "OP": continue
        if k1 == k3: raise ValueError(f"PEP 508 marker comparison requires one variable and one string, got ({k1}, {k3})")
        if v2 in {"in", "not in"}: continue
        any_v = (k1 == "VAR" and v1 in _PEP508_VER_VARS) or (k3 == "VAR" and v3 in _PEP508_VER_VARS)
        strict_v = (k1 == "VAR" and v1 in _STRICT_VER_VARS) or (k3 == "VAR" and v3 in _STRICT_VER_VARS)
        if v2 == "===":
            if not any_v or (k3 == "STR" and not v3): raise ValueError("arbitrary equality === requires a version variable and non-empty RHS")
        elif strict_v:
            if k3 == "STR": _validate_pep440_spec(v2, v3)
            if k1 == "STR" and _parse_pep440(v1) is None: raise ValueError(f"invalid PEP 440 LHS version {v1!r}")
        elif any_v:
            if k3 == "STR" and (v3.endswith(".*") or v2 == "~="): _validate_pep440_spec(v2, v3)
            if k1 == "STR" and v1.endswith(".*"): raise ValueError(f"wildcard disallowed on LHS {v1!r}")
        elif v2 not in {"==", "!="}:
            raise ValueError(f"ordered operator {v2!r} requires a version marker variable")
    return toks


def _parse_pep508_head(head: str) -> tuple[str, set[str]]:
    m = _PEP508_HEAD_RE.fullmatch(head)
    if not m: raise ValueError(f"invalid PEP 508 requirement head {head!r}")
    name, ex_raw, rest = m.group(1), m.group(2), (m.group(3) or "").strip()
    dex: set[str] = set()
    if ex_raw is not None and ex_raw.strip():
        parts = [p.strip() for p in ex_raw.split(",")]
        if any(not re.fullmatch(_PEP508_IDENT, p) for p in parts): raise ValueError(f"invalid PEP 508 extras {ex_raw!r}")
        dex = {canonicalize_pep503(p) for p in parts}
    if not rest: return name, dex
    if rest.startswith("@"):
        if not _PEP508_URL_RE.fullmatch(url := rest[1:].strip()): raise ValueError(f"invalid PEP 508 URL {url!r}")
        return name, dex
    if rest.startswith("("):
        if not rest.endswith(")"): raise ValueError(f"unclosed version specifier '(' in {head!r}")
        rest = rest[1:-1].strip()
    if not rest: return name, dex
    for sp in rest.split(","):
        if not (sm := re.fullmatch(r"\s*(===|==|!=|<=|>=|~=|<(?!>)|>)\s*([^\s,()]+)\s*", sp)): raise ValueError(f"invalid PEP 508 version specifier {sp!r} in {head!r}")
        _validate_pep440_spec(sm.group(1), sm.group(2))
    return name, dex

def _eval_pep508_marker(toks: list[tuple[str, str]], env: dict[str, str]) -> bool:
    idx = 0
    def _val() -> tuple[str, str]:
        nonlocal idx
        if idx >= len(toks): raise ValueError("unexpected end of PEP 508 marker")
        k, v = toks[idx]; idx += 1
        if k == "STR": return ("STR", v)
        if k == "VAR" and v in env: return (v, env[v])
        raise ValueError(f"unknown PEP 508 marker operand {v!r}")
    def _cmp(lk: str, lv: str, op: str, rk: str, rv: str) -> bool:
        if "extra" in (lk, rk): lv, rv = canonicalize_pep503(lv), canonicalize_pep503(rv)
        if op in {"in", "not in"}: return (lv in rv) if op == "in" else (lv not in rv)
        if lk in _STRICT_VER_VARS or rk in _STRICT_VER_VARS:
            if (res := _pep440_match(lv, op, rv)) is None: raise ValueError(f"invalid PEP 440 version comparison ({lv!r} {op} {rv!r})")
            return res
        if lk == "platform_release" or rk == "platform_release":
            if (res := _pep440_match(lv, op, rv)) is not None: return res
        if op == "==": return lv == rv
        if op == "!=": return lv != rv
        raise ValueError(f"unsupported PEP 508 marker operator {op!r} on ({lv!r}, {rv!r})")
    def _atom() -> bool:
        nonlocal idx
        if idx < len(toks) and toks[idx][0] == "(":
            idx += 1; res = _or()
            if idx >= len(toks) or toks[idx][0] != ")": raise ValueError("unclosed '(' in PEP 508 marker")
            idx += 1; return res
        lk, lv = _val()
        if idx >= len(toks) or toks[idx][0] != "OP": raise ValueError("expected operator in PEP 508 marker")
        op = toks[idx][1]; idx += 1; rk, rv = _val(); return _cmp(lk, lv, op, rk, rv)
    def _and() -> bool:
        nonlocal idx; res = _atom()
        while idx < len(toks) and toks[idx][0] == "and": idx += 1; rhs = _atom(); res = res and rhs
        return res
    def _or() -> bool:
        nonlocal idx; res = _and()
        while idx < len(toks) and toks[idx][0] == "or": idx += 1; rhs = _and(); res = res or rhs
        return res
    out = _or()
    if idx != len(toks): raise ValueError(f"trailing PEP 508 marker token {toks[idx][1]!r}")
    return out


def eval_pep508_requirement(dep: str, extras: set[str]) -> tuple[bool, str, set[str]]:
    """Evaluate a PEP 508 requirement string fail-closed with bounded resources and PEP 440 parity."""
    if not isinstance(dep, str) or not dep.strip() or len(dep.encode("utf-8")) > MAX_PEP508_BYTES:
        raise ValueError(f"PEP 508 requirement invalid or exceeds {MAX_PEP508_BYTES}-byte cap")
    head, marker = (dep.split(";", 1) if ";" in dep else (dep, None))
    toks = _tokenize_pep508_marker(marker) if marker is not None else None
    try:
        import packaging as _pkg
        from packaging.requirements import Requirement
    except ImportError:
        dname, dex = _parse_pep508_head(head)
        return (True if toks is None else (_eval_pep508_marker(toks, _pep508_env("")) or any(_eval_pep508_marker(toks, _pep508_env(ex)) for ex in extras))), dname, dex
    try:
        r = Requirement(dep); dex = {canonicalize_pep503(x) for x in r.extras}
        if r.marker is None or toks is None: return True, r.name, dex
        if int(_pkg.__version__.split(".")[0]) >= 25:
            return (r.marker.evaluate({"extra": ""}) or any(r.marker.evaluate({"extra": ex}) for ex in extras)), r.name, dex
        return (_eval_pep508_marker(toks, _pep508_env("")) or any(_eval_pep508_marker(toks, _pep508_env(ex)) for ex in extras)), r.name, dex
    except Exception as exc:
        raise ValueError(f"invalid PEP 508 requirement {dep!r}: {exc}") from exc
