# SPDX-License-Identifier: Apache-2.0
"""OL9 Three-Ring SPDX 2.2 boolean expression parser and evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ck_core.constants import (
    ALLOWED_SPDX_EXCEPTIONS,
    DATASET_AND_BASE_WEIGHTS_SPDX,
    FIRST_PARTY_SPDX,
    HARD_DENIED_SPDX_EXACT,
    HARD_DENIED_SPDX_PREFIXES,
    PUBLIC_DOMAIN_PROVENANCE,
    THIRD_PARTY_CODE_SPDX,
)

LicenseCategory = Literal["first_party", "third_party_code", "dataset_and_base_weights"]

_ALLOWLISTS: dict[LicenseCategory, frozenset[str]] = {
    "first_party": frozenset(FIRST_PARTY_SPDX),
    "third_party_code": frozenset(THIRD_PARTY_CODE_SPDX),
    "dataset_and_base_weights": frozenset(DATASET_AND_BASE_WEIGHTS_SPDX),
}


class SpdxError(ValueError):
    """Raised when an SPDX expression is malformed or rejected by OL9 policy."""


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
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        start = i
        while i < n and (expr[i].isalnum() or expr[i] in "-.+_"):
            i += 1
        if i == start:
            raise SpdxError(f"unexpected character {ch!r} in SPDX expression {expr!r}")
        word = expr[start:i]
        if word in {"AND", "OR", "WITH"}:
            tokens.append((word, word))
        else:
            tokens.append(("IDENT", word))
    if not tokens:
        raise SpdxError("empty SPDX expression")
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> tuple[str, str] | None:
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def parse(self) -> _Expr:
        node = self._parse_or()
        if self._pos != len(self._tokens):
            raise SpdxError(f"trailing token {self._tokens[self._pos][1]!r} in SPDX expression")
        return node

    def _parse_or(self) -> _Expr:
        left = self._parse_and()
        while (tok := self._peek()) is not None and tok[0] == "OR":
            self._pos += 1
            right = self._parse_and()
            left = _Or(left, right)
        return left

    def _parse_and(self) -> _Expr:
        left = self._parse_primary()
        while (tok := self._peek()) is not None and tok[0] == "AND":
            self._pos += 1
            right = self._parse_primary()
            left = _And(left, right)
        return left

    def _parse_primary(self) -> _Expr:
        tok = self._peek()
        if tok is None:
            raise SpdxError("unexpected end of SPDX expression")
        if tok[0] == "LPAREN":
            self._pos += 1
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing[0] != "RPAREN":
                raise SpdxError("unclosed '(' in SPDX expression")
            self._pos += 1
            return inner
        if tok[0] == "IDENT":
            self._pos += 1
            lic = tok[1]
            exc: str | None = None
            nxt = self._peek()
            if nxt is not None and nxt[0] == "WITH":
                self._pos += 1
                exc_tok = self._peek()
                if exc_tok is None or exc_tok[0] != "IDENT":
                    raise SpdxError("expected SPDX exception identifier after WITH")
                self._pos += 1
                exc = exc_tok[1]
            return _Simple(license_id=lic, exception=exc)
        raise SpdxError(f"expected license identifier or '(', got {tok[1]!r}")


def is_hard_denied_spdx(license_id: str) -> bool:
    upper = license_id.upper()
    if upper in HARD_DENIED_SPDX_EXACT:
        return True
    lower = license_id.lower()
    return any(lower.startswith(prefix.lower()) for prefix in HARD_DENIED_SPDX_PREFIXES)


def _eval(node: _Expr, category: LicenseCategory) -> str:
    allowlist = _ALLOWLISTS[category]
    if isinstance(node, _Simple):
        if is_hard_denied_spdx(node.license_id):
            raise SpdxError(
                f"SPDX license {node.license_id!r} is explicitly hard-denied under OL9"
            )
        if node.license_id not in allowlist:
            raise SpdxError(
                f"SPDX license {node.license_id!r} is not in OL9 {category} allowlist"
            )
        if node.exception is not None:
            if node.exception not in ALLOWED_SPDX_EXCEPTIONS:
                raise SpdxError(
                    f"SPDX exception {node.exception!r} is not permitted under OL9"
                )
            return f"{node.license_id} WITH {node.exception}"
        return node.license_id
    if isinstance(node, _And):
        left = _eval(node.left, category)
        right = _eval(node.right, category)
        return f"({left} AND {right})"
    # _Or: succeeds iff at least one disjunct passes; record chosen permissive branch.
    try:
        return _eval(node.left, category)
    except SpdxError as left_err:
        try:
            return _eval(node.right, category)
        except SpdxError as right_err:
            raise SpdxError(
                f"no disjunct satisfied OL9 {category}: ({left_err}) OR ({right_err})"
            ) from right_err


def validate_spdx_expression(
    expr: str,
    category: LicenseCategory = "third_party_code",
) -> str:
    """Validate an SPDX 2.2 boolean expression and return the chosen permissive branch."""
    if not isinstance(expr, str) or not expr.strip():
        raise SpdxError("SPDX expression must be a non-empty string")
    if category not in _ALLOWLISTS:
        raise SpdxError(f"unknown OL9 license category {category!r}")
    parsed = _Parser(_tokenize(expr.strip())).parse()
    return _eval(parsed, category)


def validate_public_domain_provenance(code: str) -> str:
    """Validate a public-domain provenance code against the canonical OL9 enum."""
    if code not in PUBLIC_DOMAIN_PROVENANCE:
        raise SpdxError(
            f"invalid public_domain_provenance {code!r}; expected one of {PUBLIC_DOMAIN_PROVENANCE}"
        )
    return code
