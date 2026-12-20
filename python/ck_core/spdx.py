# SPDX-License-Identifier: Apache-2.0
"""OL9 Three-Ring SPDX 2.2 boolean expression parser and evaluator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from ck_core.constants import (
    ALLOWED_SPDX_WITH_PAIRS,
    DATASET_AND_BASE_WEIGHTS_SPDX,
    FIRST_PARTY_SPDX,
    HARD_DENIED_SPDX_EXACT,
    HARD_DENIED_SPDX_PREFIXES,
    PUBLIC_DOMAIN_PROVENANCE,
    PUBLIC_DOMAIN_SPDX,
    THIRD_PARTY_CODE_SPDX,
)

MAX_SPDX_BYTES = 4096
MAX_SPDX_TOKENS = 256
MAX_SPDX_DEPTH = 32
_ASCII_WS = frozenset(" \t\n\r")
_PEP503_RE = re.compile(r"[-_.]+")

LicenseCategory = Literal["first_party", "third_party_code", "dataset_and_base_weights"]

_ALLOWLISTS: dict[LicenseCategory, frozenset[str]] = {
    "first_party": frozenset(FIRST_PARTY_SPDX),
    "third_party_code": frozenset(THIRD_PARTY_CODE_SPDX),
    "dataset_and_base_weights": frozenset(DATASET_AND_BASE_WEIGHTS_SPDX),
}


class SpdxError(ValueError):
    """Raised when an SPDX expression is malformed or rejected by OL9 policy."""


def canonicalize_pep503(name: str) -> str:
    """Normalize package names per PEP 503 (preserving @scope/ prefix for npm)."""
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
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in _ASCII_WS:
            i += 1
            continue
        if len(tokens) >= MAX_SPDX_TOKENS:
            raise SpdxError(f"SPDX expression exceeds {MAX_SPDX_TOKENS}-token cap")
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        start = i
        while i < n and (expr[i].isascii() and (expr[i].isalnum() or expr[i] in "-.+_")):
            i += 1
        if i == start:
            raise SpdxError(f"unexpected character {ch!r} in SPDX expression")
        word = expr[start:i]
        tokens.append((word, word) if word in {"AND", "OR", "WITH"} else ("IDENT", word))
    if not tokens:
        raise SpdxError("empty SPDX expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._depth = 0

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
            closing = self._peek()
            if closing is None or closing[0] != "RPAREN":
                raise SpdxError("unclosed '(' in SPDX expression")
            self._pos += 1
            self._depth -= 1
            return inner
        if tok[0] == "IDENT":
            self._pos += 1
            lic, exc = tok[1], None
            if (nxt := self._peek()) is not None and nxt[0] == "WITH":
                self._pos += 1
                exc_tok = self._peek()
                if exc_tok is None or exc_tok[0] != "IDENT":
                    raise SpdxError("expected SPDX exception identifier after WITH")
                self._pos += 1
                exc = exc_tok[1]
            return _Simple(license_id=lic, exception=exc)
        raise SpdxError(f"expected license identifier or '(', got {tok[1]!r}")


def _collect_leaves(node: _Expr, out: list[str]) -> None:
    if isinstance(node, _Simple):
        out.append(node.license_id)
    else:
        _collect_leaves(node.left, out)
        _collect_leaves(node.right, out)


def is_hard_denied_spdx(license_id: str) -> bool:
    if license_id.upper() in HARD_DENIED_SPDX_EXACT:
        return True
    low = license_id.lower()
    return any(low.startswith(p.lower()) for p in HARD_DENIED_SPDX_PREFIXES)


def _eval(node: _Expr, category: LicenseCategory) -> str:
    allowlist = _ALLOWLISTS[category]
    if isinstance(node, _Simple):
        if is_hard_denied_spdx(node.license_id):
            raise SpdxError(f"SPDX license {node.license_id!r} is explicitly hard-denied under OL9")
        if node.license_id not in allowlist:
            raise SpdxError(f"SPDX license {node.license_id!r} is not in OL9 {category} allowlist")
        if node.exception is not None:
            if (node.license_id, node.exception) not in ALLOWED_SPDX_WITH_PAIRS:
                raise SpdxError(
                    f"SPDX WITH pair '{node.license_id} WITH {node.exception}' is not permitted under OL9"
                )
            return f"{node.license_id} WITH {node.exception}"
        return node.license_id
    if isinstance(node, _And):
        return f"({_eval(node.left, category)} AND {_eval(node.right, category)})"
    try:
        return _eval(node.left, category)
    except SpdxError as lerr:
        try:
            return _eval(node.right, category)
        except SpdxError as rerr:
            raise SpdxError(f"no disjunct satisfied OL9 {category}: ({lerr}) OR ({rerr})") from rerr


def validate_public_domain_provenance(code: str) -> str:
    if code not in PUBLIC_DOMAIN_PROVENANCE:
        raise SpdxError(f"invalid public_domain_provenance {code!r}")
    return code


def evaluate_spdx(
    expr: str,
    category: LicenseCategory = "third_party_code",
    public_domain_provenance: str | None = None,
) -> str:
    """Parse and evaluate an SPDX 2.2 expression with OL9 category and public-domain provenance rules."""
    if not isinstance(expr, str) or not expr:
        raise SpdxError("SPDX expression must be a non-empty string")
    if category not in _ALLOWLISTS:
        raise SpdxError(f"unknown OL9 license category {category!r}")
    parsed = _Parser(_tokenize(expr)).parse()
    leaves: list[str] = []
    _collect_leaves(parsed, leaves)
    has_pd_leaf = any(leaf in PUBLIC_DOMAIN_SPDX for leaf in leaves)

    if public_domain_provenance is not None:
        if category != "dataset_and_base_weights":
            raise SpdxError("public_domain_provenance is only valid for dataset_and_base_weights")
        validate_public_domain_provenance(public_domain_provenance)
        if not has_pd_leaf:
            raise SpdxError(
                "public_domain_provenance supplied for expression without CC0-1.0, PDM-1.0, or Unlicense"
            )
    elif category == "dataset_and_base_weights" and has_pd_leaf:
        raise SpdxError(
            "public_domain_provenance is required when expression references CC0-1.0, PDM-1.0, or Unlicense"
        )

    return _eval(parsed, category)


def validate_spdx_expression(
    expr: str,
    category: LicenseCategory = "third_party_code",
    public_domain_provenance: str | None = None,
) -> str:
    return evaluate_spdx(expr, category=category, public_domain_provenance=public_domain_provenance)
