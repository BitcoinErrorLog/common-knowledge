#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-container atomic HMAC-SHA256 verdict emitter and bounded O_NOFOLLOW reader for ck-verifier."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import sys
from pathlib import Path

VERDICT_HMAC_DOMAIN = b"common-knowledge-verdict-v1\x00"
MAX_VERDICT_JSON_BYTES = 16_384
MAX_KEY_FILE_BYTES = 256
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _zeroize(buf: bytearray) -> None:
    for i in range(len(buf)):
        buf[i] = 0


def _open_dir_nofollow(directory: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(directory, flags)


def _read_regular_nofollow_in_dir(dir_fd: int, filename: str, *, max_bytes: int) -> bytes:
    if not filename or "/" in filename or filename in {".", ".."}:
        raise ValueError(f"invalid filename: {filename!r}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(filename, flags, dir_fd=dir_fd)
    try:
        fh = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError(f"non-regular or hardlinked file rejected: {filename}")
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes}-byte cap: {filename}")
        data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"file exceeded {max_bytes}-byte cap during read: {filename}")
        return data


def _read_verdict_key_buf(key_path: Path) -> bytearray:
    dir_fd = _open_dir_nofollow(key_path.parent)
    raw_buf = bytearray()
    try:
        raw_bytes = _read_regular_nofollow_in_dir(dir_fd, key_path.name, max_bytes=MAX_KEY_FILE_BYTES)
        raw_buf.extend(raw_bytes)
        text = bytes(raw_buf).decode("ascii", errors="strict").strip()
        if not _HEX64_RE.match(text):
            raise ValueError("verdict key must be 64 lowercase hex characters (32 bytes)")
        return bytearray(bytes.fromhex(text))
    finally:
        os.close(dir_fd)
        _zeroize(raw_buf)


def canonical_verdict_body(
    *,
    task_id: str,
    passed: bool,
    assertions_run: int,
    run_nonce: str,
    candidate_patch_sha256: str,
) -> tuple[dict[str, object], bytes]:
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    if not isinstance(passed, bool):
        raise ValueError("passed must be a boolean")
    if not isinstance(assertions_run, int) or isinstance(assertions_run, bool) or assertions_run < 1:
        raise ValueError("assertions_run must be an integer >= 1")
    if not _HEX64_RE.match(run_nonce):
        raise ValueError("run_nonce must be 64 lowercase hex characters")
    if not _HEX64_RE.match(candidate_patch_sha256):
        raise ValueError("candidate_patch_sha256 must be 64 lowercase hex characters")
    body: dict[str, object] = {
        "assertions_run": assertions_run,
        "candidate_patch_sha256": candidate_patch_sha256,
        "ck_verifier_v1": True,
        "passed": passed,
        "run_nonce": run_nonce,
        "task_id": task_id,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return body, encoded


def emit_verdict_file(
    *,
    task_id: str,
    passed: bool,
    assertions_run: int,
    run_nonce: str,
    candidate_patch_sha256: str,
    key_path: Path,
    out_path: Path,
) -> Path:
    body, canonical_bytes = canonical_verdict_body(
        task_id=task_id,
        passed=passed,
        assertions_run=assertions_run,
        run_nonce=run_nonce,
        candidate_patch_sha256=candidate_patch_sha256,
    )
    key_buf = _read_verdict_key_buf(key_path)
    try:
        mac = hmac.new(bytes(key_buf), VERDICT_HMAC_DOMAIN + canonical_bytes, hashlib.sha256).hexdigest()
    finally:
        _zeroize(key_buf)

    verdict_doc = dict(body)
    verdict_doc["verdict_hmac"] = mac
    payload = json.dumps(verdict_doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"
    if len(payload) > MAX_VERDICT_JSON_BYTES:
        raise ValueError(f"verdict payload exceeds {MAX_VERDICT_JSON_BYTES}-byte cap")

    dir_fd = _open_dir_nofollow(out_path.parent)
    tmp_name = f".verdict.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    tfd = -1
    try:
        try:
            existing = os.lstat(out_path.name, dir_fd=dir_fd)
            if stat.S_ISLNK(existing.st_mode) or not stat.S_ISREG(existing.st_mode) or existing.st_nlink != 1:
                raise ValueError(f"refusing to overwrite non-regular or hardlinked target: {out_path}")
        except FileNotFoundError:
            pass
        wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        tfd = os.open(tmp_name, wflags, 0o600, dir_fd=dir_fd)
        with os.fdopen(tfd, "wb") as fh:
            tfd = -1
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, out_path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        return out_path
    except Exception:
        if tfd >= 0:
            os.close(tfd)
        try:
            os.unlink(tmp_name, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def read_verdict_file(out_path: Path) -> bytes:
    dir_fd = _open_dir_nofollow(out_path.parent)
    try:
        return _read_regular_nofollow_in_dir(dir_fd, out_path.name, max_bytes=MAX_VERDICT_JSON_BYTES)
    finally:
        os.close(dir_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Emit or read ck-verifier HMAC-SHA256 verdict.json atomically")
    parser.add_argument("--read", action="store_true", help="Read verdict.json with O_NOFOLLOW and bounded size")
    parser.add_argument("--task-id", default="")
    parser.add_argument("--passed", choices=("true", "false"), default="false")
    parser.add_argument("--assertions-run", type=int, default=0)
    parser.add_argument("--run-nonce", default=os.environ.get("CK_RUN_NONCE", ""))
    parser.add_argument("--candidate-digest", default=os.environ.get("CK_CANDIDATE_PATCH_SHA256", ""))
    parser.add_argument("--key-file", default=os.environ.get("CK_VERDICT_KEY_FILE", "/run/ck-verdict-key/verdict.key"))
    parser.add_argument("--out-file", default=os.environ.get("CK_VERDICT_FILE", "/run/ck-verdict/verdict.json"))
    args = parser.parse_args(argv)

    out_path = Path(args.out_file)
    try:
        if args.read:
            raw = read_verdict_file(out_path)
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()
            return 0
        emit_verdict_file(
            task_id=args.task_id,
            passed=(args.passed == "true"),
            assertions_run=args.assertions_run,
            run_nonce=args.run_nonce,
            candidate_patch_sha256=args.candidate_digest,
            key_path=Path(args.key_file),
            out_path=out_path,
        )
        return 0
    except Exception as exc:
        print(f"FATAL: ck-verifier verdict error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
