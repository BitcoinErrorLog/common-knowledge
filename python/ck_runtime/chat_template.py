# SPDX-License-Identifier: Apache-2.0
"""Single canonical SHA-256-pinned qwen3-ck-v1.jinja chat template loader and renderer for serve and LoRA."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ck_runtime.tensor_io import read_regular_nofollow

# Hardcoded literal SHA-256 pin for python/ck_runtime/templates/qwen3-ck-v1.jinja (never derived dynamically).
QWEN3_CK_V1_TEMPLATE_SHA256 = "ffde5de800fda830bd60bd8bb0173bfca009bc31a51ebf46adcf926c698b6ad3"
QWEN3_CK_V1_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "qwen3-ck-v1.jinja"


class ChatTemplateIntegrityError(ValueError):
    """Raised when the pinned qwen3-ck-v1.jinja template is missing, unsafe, or fails SHA-256 verification."""


def load_qwen3_ck_v1_template(
    template_path: Path | None = None,
    *,
    expected_sha256: str = QWEN3_CK_V1_TEMPLATE_SHA256,
) -> tuple[str, str]:
    """Load qwen3-ck-v1.jinja via O_NOFOLLOW + hardlink checks and verify exact SHA-256 on every load."""
    path = QWEN3_CK_V1_TEMPLATE_PATH if template_path is None else template_path
    try:
        raw = read_regular_nofollow(path, max_bytes=262_144, check_hardlink=True)
    except Exception as exc:
        raise ChatTemplateIntegrityError(f"failed to read pinned chat template {path}: {exc}") from exc
    actual = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or not hmac.compare_digest(actual, expected_sha256):
        raise ChatTemplateIntegrityError(
            f"chat template SHA-256 mismatch for {path}: {actual} != pinned {expected_sha256}"
        )
    return raw.decode("utf-8", errors="strict"), actual


def _jinja_tojson(value: Any) -> str:
    return (
        json.dumps(value)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("'", "\\u0027")
    )


def _render_qwen3_ck_v1_pure_python(
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool | None = None,
) -> str:
    out: list[str] = []
    total = len(messages)
    for idx, msg in enumerate(messages):
        raw_content = msg.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            content = _jinja_tojson(raw_content)

        role = str(msg["role"])
        if role == "tool":
            if idx == 0 or str(messages[idx - 1].get("role")) != "tool":
                out.append("<|im_start|>user")
            out.append("\n<tool_response>\n")
            out.append(content)
            out.append("\n</tool_response>")
            if idx == total - 1 or str(messages[idx + 1].get("role")) != "tool":
                out.append("<|im_end|>\n")
        elif role == "assistant":
            out.append("<|im_start|>assistant\n")
            out.append(content)
            tool_calls = msg.get("tool_calls")
            if tool_calls:
                for tc_idx, tc_raw in enumerate(tool_calls):
                    if (tc_idx == 0 and content) or tc_idx > 0:
                        out.append("\n")
                    fn_obj = tc_raw.get("function") if isinstance(tc_raw, Mapping) else None
                    tc = fn_obj if fn_obj else tc_raw
                    out.append('<tool_call>\n{"name": ')
                    out.append(_jinja_tojson(tc["name"]))
                    out.append(', "arguments": ')
                    args_val = tc.get("arguments")
                    if args_val is not None:
                        out.append(args_val if isinstance(args_val, str) else _jinja_tojson(args_val))
                    else:
                        out.append("{}")
                    out.append("}\n</tool_call>")
            out.append("<|im_end|>\n")
        else:
            out.append("<|im_start|>")
            out.append(role)
            out.append("\n")
            out.append(content)
            out.append("<|im_end|>\n")

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if enable_thinking is False:
            out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def render_qwen3_ck_v1_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool | None = None,
    template_path: Path | None = None,
    expected_sha256: str = QWEN3_CK_V1_TEMPLATE_SHA256,
) -> str:
    """Verify qwen3-ck-v1.jinja SHA-256 on load and render messages identically for serving and LoRA SFT."""
    tpl_text, _ = load_qwen3_ck_v1_template(template_path, expected_sha256=expected_sha256)
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        return _render_qwen3_ck_v1_pure_python(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    env = ImmutableSandboxedEnvironment()
    ctx: dict[str, Any] = {"messages": list(messages), "add_generation_prompt": bool(add_generation_prompt)}
    if enable_thinking is not None:
        ctx["enable_thinking"] = enable_thinking
    return env.from_string(tpl_text).render(**ctx)


PINNED_QWEN3_CHAT_TEMPLATE, _ = load_qwen3_ck_v1_template()
