# SPDX-License-Identifier: Apache-2.0
"""Strict RFC 7493 I-JSON parser and RFC 8785 JCS canonicalizer."""

from __future__ import annotations

from collections.abc import Mapping
import json
import math
from typing import Any

MAX_SAFE_INT = 9_007_199_254_740_991
MIN_SAFE_INT = -MAX_SAFE_INT


class JsonContractError(ValueError):
    """Raised on duplicate keys, non-finite numbers, BOM, or invalid I-JSON/JCS input."""


def _no_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise JsonContractError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _reject_constant(token: str) -> Any:
    raise JsonContractError(f"non-standard JSON numeric constant forbidden: {token!r}")


def _parse_float_strict(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise JsonContractError(f"IEEE 754 binary64 overflow or non-finite float: {raw!r}")
    return val


def _check_no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        try:
            obj.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise JsonContractError(f"unpaired Unicode surrogate in JSON string: {exc}") from exc
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_surrogates(k)
            _check_no_surrogates(v)
    elif isinstance(obj, list):
        for item in obj:
            _check_no_surrogates(item)


def _parse_int_strict(raw: str) -> int:
    if len(raw) > 310:
        raise JsonContractError(f"JSON integer exceeds IEEE 754 binary64 range: {len(raw)} digits")
    val = int(raw)
    try:
        if not math.isfinite(float(val)):
            raise JsonContractError("JSON integer overflows IEEE 754 binary64")
    except OverflowError as exc:
        raise JsonContractError("JSON integer overflows IEEE 754 binary64") from exc
    return val


def _parse_float_safe(raw: str) -> float:
    val = _parse_float_strict(raw)
    if abs(val) > MAX_SAFE_INT:
        raise JsonContractError("number outside RFC 7493 safe range [-(2^53-1), 2^53-1]")
    return val


def _parse_int_safe(raw: str) -> int:
    if len(raw.lstrip("-")) > 16:
        raise JsonContractError("integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]")
    val = int(raw)
    if not MIN_SAFE_INT <= val <= MAX_SAFE_INT:
        raise JsonContractError("integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]")
    return val


def assert_ijson_safe_integers(obj: Any) -> None:
    if isinstance(obj, int) and not isinstance(obj, bool):
        if not MIN_SAFE_INT <= obj <= MAX_SAFE_INT:
            raise JsonContractError("integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]")
    elif isinstance(obj, float):
        if not math.isfinite(obj) or abs(obj) > MAX_SAFE_INT:
            raise JsonContractError("number outside RFC 7493 safe range [-(2^53-1), 2^53-1]")
    elif isinstance(obj, Mapping):
        for value in obj.values():
            assert_ijson_safe_integers(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            assert_ijson_safe_integers(value)


def loads_strict_ijson(raw: str | bytes, *, reject_unsafe_ints: bool = False) -> Any:
    """Parse strict RFC 7493 I-JSON rejecting UTF-8 BOM, duplicate keys, surrogates, and non-finite numbers."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(raw)
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise JsonContractError("UTF-8 BOM is forbidden in strict I-JSON")
        try:
            text = raw_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise JsonContractError(f"invalid UTF-8 in JSON input: {exc}") from exc
    else:
        text = raw
        if text.startswith("\ufeff"):
            raise JsonContractError("UTF-8 BOM is forbidden in strict I-JSON")

    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_no_duplicate_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_float_safe if reject_unsafe_ints else _parse_float_strict,
            parse_int=_parse_int_safe if reject_unsafe_ints else _parse_int_strict,
        )
    except JsonContractError:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError, OverflowError) as exc:
        raise JsonContractError(f"invalid JSON syntax or nesting: {exc}") from exc

    try:
        _check_no_surrogates(parsed)
    except RecursionError as exc:
        raise JsonContractError(f"excessive JSON nesting depth: {exc}") from exc
    return parsed


def format_ecma262_number(value: int | float) -> str:
    """Format a finite JSON number per ECMA-262 Number::toString (RFC 8785 Section 3.2.2.3)."""
    if isinstance(value, bool):
        raise JsonContractError("boolean passed to number formatter")
    if isinstance(value, int):
        if MIN_SAFE_INT <= value <= MAX_SAFE_INT:
            return str(value)
        try:
            value = float(value)
        except OverflowError as exc:
            raise JsonContractError("integer overflows IEEE 754 binary64 in JCS") from exc

    if not math.isfinite(value):
        raise JsonContractError(f"non-finite float cannot be serialized in JCS: {value!r}")
    if value == 0.0:
        return "0"

    sign = "-" if value < 0.0 else ""
    abs_val = abs(value)
    if abs_val.is_integer() and abs_val <= float(MAX_SAFE_INT):
        return f"{sign}{int(abs_val)}"

    # Python repr(float) uses David Gay's shortest round-trip IEEE 754 decimal representation.
    rep = repr(abs_val).lower()
    if "e" in rep:
        mant, exp_str = rep.split("e", 1)
        exp10 = int(exp_str)
    else:
        mant = rep
        exp10 = 0

    if "." in mant:
        int_part, frac_part = mant.split(".", 1)
        digits = int_part + frac_part
        n = len(int_part) + exp10
    else:
        digits = mant
        n = len(mant) + exp10

    # Strip leading zeros (adjusting n) and trailing zeros.
    stripped_lead = digits.lstrip("0")
    n -= len(digits) - len(stripped_lead)
    s = stripped_lead.rstrip("0")
    k = len(s)

    if k <= n <= 21:
        body = s + ("0" * (n - k))
    elif 0 < n <= 21:
        body = f"{s[:n]}.{s[n:]}"
    elif -6 < n <= 0:
        body = "0." + ("0" * (-n)) + s
    else:
        exp_val = n - 1
        exp_sign = "+" if exp_val >= 0 else "-"
        mant_out = s if k == 1 else f"{s[0]}.{s[1:]}"
        body = f"{mant_out}e{exp_sign}{abs(exp_val)}"

    return f"{sign}{body}"


def _escape_jcs_string(text: str) -> str:
    out: list[str] = ['"']
    for ch in text:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif code == 0x08:
            out.append("\\b")
        elif code == 0x09:
            out.append("\\t")
        elif code == 0x0A:
            out.append("\\n")
        elif code == 0x0C:
            out.append("\\f")
        elif code == 0x0D:
            out.append("\\r")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        elif 0xD800 <= code <= 0xDFFF:
            raise JsonContractError("unpaired surrogate forbidden in RFC 8785 JCS")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _serialize_jcs(value: Any, parts: list[str]) -> None:
    if value is None:
        parts.append("null")
    elif isinstance(value, bool):
        parts.append("true" if value else "false")
    elif isinstance(value, (int, float)):
        parts.append(format_ecma262_number(value))
    elif isinstance(value, str):
        parts.append(_escape_jcs_string(value))
    elif isinstance(value, list):
        parts.append("[")
        for idx, item in enumerate(value):
            if idx:
                parts.append(",")
            _serialize_jcs(item, parts)
        parts.append("]")
    elif isinstance(value, dict):
        parts.append("{")
        for k in value:
            if not isinstance(k, str):
                raise JsonContractError(f"JSON object key must be str, got {type(k).__name__}")
        # RFC 8785 Section 3.2.3: sort property names by UTF-16 code units.
        try:
            items = sorted(value.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        except UnicodeEncodeError as exc:
            raise JsonContractError(f"invalid Unicode key in RFC 8785 JCS: {exc}") from exc
        for idx, (k, v) in enumerate(items):
            if idx:
                parts.append(",")
            parts.append(_escape_jcs_string(k))
            parts.append(":")
            _serialize_jcs(v, parts)
        parts.append("}")
    else:
        raise JsonContractError(f"unsupported type for RFC 8785 JCS: {type(value).__name__}")


def canonicalize_jcs(value: Any) -> bytes:
    """Serialize any JSON-compatible Python value to UTF-8 RFC 8785 JCS bytes."""
    parts: list[str] = []
    try:
        _serialize_jcs(value, parts)
        return "".join(parts).encode("utf-8", errors="strict")
    except (UnicodeEncodeError, RecursionError) as exc:
        raise JsonContractError(f"RFC 8785 JCS serialization failed: {exc}") from exc
