#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated BEP 52 BitTorrent v2-only worker (`enable_dht=false`; `ck-dht` owns all DHT)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

EXIT_CODE_SEEDING_UNAVAILABLE = 24
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _bdecode(raw: bytes, idx: int = 0) -> tuple[Any, int]:
    if idx >= len(raw):
        raise ValueError("unexpected EOF in bencode")
    tag = raw[idx : idx + 1]
    if tag == b"i":
        end = raw.index(b"e", idx + 1)
        num_s = raw[idx + 1 : end]
        if not num_s or num_s == b"-0" or (len(num_s) > 1 and num_s.startswith(b"0")) or num_s.startswith(b"-0"):
            raise ValueError("non-canonical bencode integer")
        return int(num_s), end + 1
    if tag == b"l":
        out, pos = [], idx + 1
        while raw[pos : pos + 1] != b"e":
            val, pos = _bdecode(raw, pos)
            out.append(val)
        return out, pos + 1
    if tag == b"d":
        out_d, pos, prev_k = {}, idx + 1, None
        while raw[pos : pos + 1] != b"e":
            k, pos = _bdecode(raw, pos)
            if not isinstance(k, bytes) or (prev_k is not None and k <= prev_k):
                raise ValueError("non-canonical bencode dict")
            prev_k = k
            out_d[k], pos = _bdecode(raw, pos)
        return out_d, pos + 1
    colon = raw.index(b":", idx)
    length = int(raw[idx:colon])
    if length < 0 or colon + 1 + length > len(raw):
        raise ValueError("invalid bencode byte string")
    return raw[colon + 1 : colon + 1 + length], colon + 1 + length


def verify_bep52_v2_only_torrent(torrent_path: Path, expected_btih_v2: str) -> dict[str, Any]:
    if torrent_path.is_symlink() or not torrent_path.is_file():
        raise ValueError("torrent path must be a regular non-symlink file")
    raw = torrent_path.read_bytes()
    if not raw.startswith(b"d"):
        raise ValueError("torrent root must be bencode dict")
    pos, prev_k, info_raw, top = 1, None, None, {}
    while raw[pos : pos + 1] != b"e":
        k, pos = _bdecode(raw, pos)
        if not isinstance(k, bytes) or (prev_k is not None and k <= prev_k):
            raise ValueError("non-canonical top-level torrent dict")
        prev_k, val_start = k, pos
        top[k], pos = _bdecode(raw, pos)
        if k == b"info":
            info_raw = raw[val_start:pos]
    info = top.get(b"info")
    if pos + 1 != len(raw) or info_raw is None or not isinstance(info, dict):
        raise ValueError("trailing bytes or missing info dict")
    if info.get(b"meta version") != 2 or b"pieces" in info or b"files" in info or not isinstance(info.get(b"file tree"), dict):
        raise ValueError("BEP 52 v2-only required (meta version=2, file tree present, no v1 pieces/files)")
    btih_v2 = hashlib.sha256(info_raw).hexdigest()
    if btih_v2 != expected_btih_v2:
        raise ValueError(f"btih_v2 mismatch: expected {expected_btih_v2}, got {btih_v2}")
    return {"btih_v2": btih_v2, "piece_length": int(info[b"piece length"]), "name": info[b"name"].decode("utf-8")}


def validate_isolation_config(cfg: dict[str, Any], seed_mode: bool) -> dict[str, Any]:
    for flag in ("enable_dht", "enable_upnp", "enable_natpmp", "enable_lsd"):
        if cfg.get(flag) is not False:
            raise ValueError(f"libtorrent {flag} MUST be false")
    if cfg.get("anonymous_mode") is not True:
        raise ValueError("libtorrent anonymous_mode MUST be true")
    btih = cfg.get("btih_v2", "")
    if not isinstance(btih, str) or not HEX64_RE.match(btih):
        raise ValueError("invalid 64-hex btih_v2 in config")
    listen = cfg.get("listen_interface")
    if seed_mode:
        if not isinstance(listen, str) or ":" not in listen or not (1 <= int(listen.rsplit(":", 1)[1]) <= 65535):
            raise ValueError("seed mode requires explicit listen_interface '<ip>:<1..65535>'")
    else:
        if listen is None:
            listen = "127.0.0.1:0"
        elif not isinstance(listen, str) or ":" not in listen or not (0 <= int(listen.rsplit(":", 1)[1]) <= 65535):
            raise ValueError("invalid listen_interface in config")
        if cfg.get("unchoke_slots_limit") != 0 or cfg.get("max_upload_kib_s") != 0 or cfg.get("reject_peer_requests") is not True:
            raise ValueError("zero-upload mode requires unchoke_slots_limit=0, max_upload_kib_s=0, reject_peer_requests=true")
        if any(cfg.get(k) is not False for k in ("seed_mode", "upload_mode", "share_mode")):
            raise ValueError("zero-upload mode forbids seed_mode/upload_mode/share_mode")
    peers: list[tuple[str, int]] = []
    for raw_peer in cfg.get("explicit_peers", []):
        if not isinstance(raw_peer, str) or ":" not in raw_peer:
            raise ValueError(f"invalid explicit peer '{raw_peer}'")
        ip, p_i = raw_peer.rsplit(":", 1)[0], int(raw_peer.rsplit(":", 1)[1])
        if not (1 <= p_i <= 65535):
            raise ValueError(f"invalid explicit peer port '{raw_peer}'")
        peers.append((ip, p_i))
    return {
        "btih_v2": btih,
        "listen_interface": listen,
        "explicit_peers": peers,
        "web_seeds": [u for u in cfg.get("web_seeds", []) if isinstance(u, str) and u],
        "max_connections": max(1, int(cfg.get("max_connections", 32))),
        "max_upload_kib_s": int(cfg.get("max_upload_kib_s", 0)),
        "unchoke_slots_limit": int(cfg.get("unchoke_slots_limit", 0)),
        "prefer_utp_ledbat": bool(cfg.get("prefer_utp_ledbat", True)),
        "seed_mode": seed_mode,
    }


def build_session_settings(v: dict[str, Any]) -> dict[str, Any]:
    sm = v["seed_mode"]
    # libtorrent interprets upload_rate_limit == 0 as unlimited; use 1 B/s + 0 unchoke slots for zero-upload.
    return {
        "enable_dht": False,
        "enable_upnp": False,
        "enable_natpmp": False,
        "enable_lsd": False,
        "anonymous_mode": True,
        "listen_interfaces": v["listen_interface"],
        "unchoke_slots_limit": v["unchoke_slots_limit"] if sm else 0,
        "active_seeds": 64 if sm else 0,
        "upload_rate_limit": max(1024, v["max_upload_kib_s"] * 1024) if sm else 1,
        "connections_limit": v["max_connections"],
        "enable_incoming_utp": v["prefer_utp_ledbat"],
        "enable_outgoing_utp": v["prefer_utp_ledbat"],
        "allow_multiple_connections_per_ip": False,
        "enable_outgoing_tcp": True,
        "enable_incoming_tcp": sm,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Common Knowledge isolated BEP 52 v2-only libtorrent worker")
    ap.add_argument("--torrent", required=True, type=Path)
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--enable-dht", required=True, choices=["false"])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--zero-upload", action="store_true")
    mode.add_argument("--seed", action="store_true")
    ap.add_argument("--timeout-secs", type=int, default=600)
    ap.add_argument("--duration-secs", type=int, default=0)
    ap.add_argument("--dry-run-config", action="store_true")
    args = ap.parse_args(argv)
    if args.enable_dht != "false" or args.config.is_symlink() or not args.config.is_file() or args.dir.is_symlink():
        print("ERROR: invalid args or symlink path", file=sys.stderr)
        return 2
    args.dir.mkdir(parents=True, exist_ok=True)
    validated = validate_isolation_config(json.loads(args.config.read_text(encoding="utf-8")), seed_mode=args.seed)
    meta = verify_bep52_v2_only_torrent(args.torrent, validated["btih_v2"])
    settings = build_session_settings(validated)
    if args.dry_run_config:
        print(json.dumps({"ok": True, "meta": meta, "settings": settings, "peer_count": len(validated["explicit_peers"])}))
        return 0
    try:
        import libtorrent as lt  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"ERROR: CK_SEEDING_UNAVAILABLE: python libtorrent bindings missing ({exc})", file=sys.stderr)
        return EXIT_CODE_SEEDING_UNAVAILABLE

    stop = False

    def _on_stop(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    ses = lt.session(settings)
    ti = lt.torrent_info(str(args.torrent))
    ih = ti.info_hashes()
    if not ih.has_v2() or ih.has_v1() or str(ih.v2).lower() != validated["btih_v2"]:
        print("ERROR: libtorrent rejected non-BEP52-v2-only torrent", file=sys.stderr)
        return 2
    atp = lt.add_torrent_params()
    atp.ti, atp.save_path = ti, str(args.dir)
    if args.zero_upload:
        atp.flags &= ~(lt.torrent_flags.seed_mode | lt.torrent_flags.upload_mode | lt.torrent_flags.share_mode)
    handle = ses.add_torrent(atp)
    for ip, port in validated["explicit_peers"]:
        handle.connect_peer((ip, port))
    if not args.seed:
        for url in validated["web_seeds"]:
            handle.add_url_seed(url)
    started = time.monotonic()
    while not stop:
        st = handle.status()
        if args.zero_upload:
            if st.total_payload_upload > 0:
                handle.pause()
                print("ERROR: zero-upload invariant violated", file=sys.stderr)
                return 2
            if st.is_seeding:
                handle.pause()
                ses.remove_torrent(handle)
                print(json.dumps({"ok": True, "mode": "zero-upload", "btih_v2": validated["btih_v2"], "bytes": st.total_done}))
                return 0
            if args.timeout_secs > 0 and (time.monotonic() - started) > args.timeout_secs:
                handle.pause()
                return 23
        elif args.duration_secs > 0 and (time.monotonic() - started) >= args.duration_secs:
            break
        time.sleep(0.25)
    handle.pause()
    ses.remove_torrent(handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
