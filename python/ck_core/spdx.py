# SPDX-License-Identifier: Apache-2.0
"""OL9 Three-Ring SPDX 2.2 boolean expression parser and selected-branch evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ck_core.constants import (
    ALLOWED_SPDX_WITH_PAIRS, DATASET_AND_BASE_WEIGHTS_SPDX, FIRST_PARTY_SPDX,
    HARD_DENIED_SPDX_EXACT, HARD_DENIED_SPDX_PREFIXES, PUBLIC_DOMAIN_PROVENANCE,
    PUBLIC_DOMAIN_SPDX, THIRD_PARTY_CODE_SPDX,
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
            return [(f"{node.license_id} WITH {node.exception}", frozenset({node.license_id}))] if (node.license_id, node.exception) in ALLOWED_SPDX_WITH_PAIRS else []
        return [(node.license_id, frozenset({node.license_id}))]
    if isinstance(node, _And):
        lc, rc = _eval_candidates(node.left, category), _eval_candidates(node.right, category)
        return [(f"({ls} AND {rs})", ll | rl) for ls, ll in lc for rs, rl in rc][:64]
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
        raise SpdxError(f"unknown OL9 license category {category!r}")
    if public_domain_provenance is not None:
        if category != "dataset_and_base_weights":
            raise SpdxError("public_domain_provenance is only valid for dataset_and_base_weights")
        validate_public_domain_provenance(public_domain_provenance)
    cands = _eval_candidates(_Parser(_tokenize(expr)).parse(), category)
    if not cands:
        raise SpdxError(f"no branch of {expr!r} satisfied OL9 {category} allowlist")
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
