#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated BEP 52 BitTorrent v2-only worker (`enable_dht=false`; `ck-dht` owns all DHT)."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

EXIT_CODE_SEEDING_UNAVAILABLE = 24
HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
MAX_URL_LEN = 2048


def _is_public_unicast_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv4Address):
        a, b, c, _ = ip.packed
        blocked = (
            a in (0, 10, 127)
            or a >= 224
            or (a == 100 and 64 <= b <= 127)
            or (a == 169 and b == 254)
            or (a == 172 and 16 <= b <= 31)
            or (a == 192 and (b == 168 or (b == 0 and c in (0, 2)) or (b == 88 and c == 99)))
            or (a == 198 and (b in (18, 19) or (b == 51 and c == 100)))
            or (a == 203 and b == 0 and c == 113)
        )
        return not blocked
    segs = [int.from_bytes(ip.packed[i : i + 2], "big") for i in range(0, 16, 2)]
    special = (
        (segs[0] == 0x2001 and (segs[1] < 0x0200 or segs[1] == 0x0DB8))
        or segs[0] == 0x2002
        or (segs[0] == 0x3FFF and segs[1] < 0x1000)
    )
    return (segs[0] & 0xE000) == 0x2000 and not special


def validate_web_seed_url(url: str, allow_private: bool, resolve_dns: bool = False) -> str:
    if not isinstance(url, str) or not url or len(url) > MAX_URL_LEN:
        raise ValueError("invalid web_seed URL length")
    if "#" in url or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("web_seed URL contains fragment or control/whitespace character")
    parts = urlsplit(url)
    if parts.scheme == "https":
        default_port = 443
    elif parts.scheme == "http" and allow_private:
        default_port = 80
    else:
        raise ValueError(f"non-https web_seed URL rejected: {url}")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("web_seed URL credentials forbidden")
    host = parts.hostname
    port = parts.port or default_port
    if not host or not (1 <= port <= 65535):
        raise ValueError("invalid web_seed host or port")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if not allow_private and not _is_public_unicast_ip(ip):
            raise ValueError(f"private/non-public web_seed IP rejected: {host}")
    elif not allow_private and host.lower() in ("localhost", "localhost.localdomain"):
        raise ValueError(f"private web_seed host rejected: {host}")
    if resolve_dns and not allow_private:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        if not infos:
            raise ValueError(f"web_seed DNS lookup returned no addresses: {host}")
        for info in infos:
            resolved = ipaddress.ip_address(info[4][0])
            if not _is_public_unicast_ip(resolved):
                raise ValueError(f"web_seed resolved to private/non-public IP: {resolved}")
    return url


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
    if b"announce" in top or b"announce-list" in top:
        raise ValueError("torrent-embedded trackers (announce/announce-list) forbidden in isolated worker")
    if info.get(b"meta version") != 2 or b"pieces" in info or b"files" in info or not isinstance(info.get(b"file tree"), dict):
        raise ValueError("BEP 52 v2-only required (meta version=2, file tree present, no v1 pieces/files)")
    btih_v2 = hashlib.sha256(info_raw).hexdigest()
    if btih_v2 != expected_btih_v2:
        raise ValueError(f"btih_v2 mismatch: expected {expected_btih_v2}, got {btih_v2}")
    return {"btih_v2": btih_v2, "piece_length": int(info[b"piece length"]), "name": info[b"name"].decode("utf-8")}


def _normalize_listen_interfaces(cfg: dict[str, Any], seed_mode: bool) -> str:
    raw_list = cfg.get("listen_interfaces")
    raw_single = cfg.get("listen_interface")
    if raw_list is not None and raw_single is not None:
        norm_list = ",".join(raw_list) if isinstance(raw_list, list) else raw_list
        if norm_list != raw_single:
            raise ValueError("conflicting listen_interfaces and listen_interface in config")
    raw = raw_list if raw_list is not None else raw_single
    if raw is None:
        if seed_mode:
            raise ValueError("seed mode requires explicit listen_interfaces '<ip>:<1..65535>'")
        return "127.0.0.1:0"
    if isinstance(raw, list):
        if not raw or not all(isinstance(x, str) and x for x in raw):
            raise ValueError("listen_interfaces list must contain non-empty strings")
        entries = raw
    elif isinstance(raw, str) and raw:
        entries = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        raise ValueError("invalid listen_interfaces in config")
    if not entries:
        raise ValueError("empty listen_interfaces in config")
    for entry in entries:
        if ":" not in entry:
            raise ValueError(f"invalid listen interface '{entry}'")
        port = int(entry.rsplit(":", 1)[1])
        if seed_mode and not (1 <= port <= 65535):
            raise ValueError(f"seed mode requires listen port 1..=65535, got '{entry}'")
        if not seed_mode and not (0 <= port <= 65535):
            raise ValueError(f"invalid listen port in '{entry}'")
    return ",".join(entries)


def _normalize_peers(cfg: dict[str, Any]) -> list[tuple[str, int]]:
    has_inj = "injected_peers" in cfg and cfg["injected_peers"] is not None
    has_exp = "explicit_peers" in cfg and cfg["explicit_peers"] is not None
    if has_inj and has_exp and cfg["injected_peers"] != cfg["explicit_peers"]:
        raise ValueError("conflicting injected_peers and explicit_peers in config")
    raw_peers = cfg["injected_peers"] if has_inj else cfg.get("explicit_peers", [])
    if not isinstance(raw_peers, list):
        raise ValueError("injected_peers must be a list")
    peers: list[tuple[str, int]] = []
    for raw_peer in raw_peers:
        if not isinstance(raw_peer, str) or ":" not in raw_peer:
            raise ValueError(f"invalid peer '{raw_peer}'")
        host, port_s = raw_peer.rsplit(":", 1)
        host_clean = host.strip("[]")
        ipaddress.ip_address(host_clean)
        port = int(port_s)
        if not (1 <= port <= 65535):
            raise ValueError(f"invalid peer port '{raw_peer}'")
        peers.append((host_clean, port))
    return peers


def validate_isolation_config(
    cfg: dict[str, Any], seed_mode: bool, allow_private_mirror: bool = False
) -> dict[str, Any]:
    for flag in ("enable_dht", "enable_upnp", "enable_natpmp", "enable_lsd"):
        if cfg.get(flag) is not False:
            raise ValueError(f"libtorrent {flag} MUST be false")
    if cfg.get("anonymous_mode") is not True:
        raise ValueError("libtorrent anonymous_mode MUST be true")
    btih = cfg.get("btih_v2", "")
    if not isinstance(btih, str) or not HEX64_RE.match(btih):
        raise ValueError("invalid 64-hex btih_v2 in config")
    dht_ih = cfg.get("dht_info_hash_hex")
    if dht_ih is not None:
        if not isinstance(dht_ih, str) or not HEX40_RE.match(dht_ih) or dht_ih != btih[:40]:
            raise ValueError("dht_info_hash_hex disagrees with truncated btih_v2")
    listen = _normalize_listen_interfaces(cfg, seed_mode)
    if not seed_mode:
        if cfg.get("unchoke_slots_limit") != 0 or cfg.get("max_upload_kib_s") != 0 or cfg.get("reject_peer_requests") is not True:
            raise ValueError("zero-upload mode requires unchoke_slots_limit=0, max_upload_kib_s=0, reject_peer_requests=true")
        if any(cfg.get(k) is not False for k in ("seed_mode", "upload_mode", "share_mode")):
            raise ValueError("zero-upload mode forbids seed_mode/upload_mode/share_mode")
    peers = _normalize_peers(cfg)
    allow_priv = bool(allow_private_mirror or cfg.get("allow_private_web_seeds", False))
    raw_ws = cfg.get("web_seeds", [])
    if not isinstance(raw_ws, list):
        raise ValueError("web_seeds must be a list")
    web_seeds = [validate_web_seed_url(u, allow_private=allow_priv, resolve_dns=False) for u in raw_ws]
    return {
        "btih_v2": btih,
        "listen_interfaces": listen,
        "injected_peers": peers,
        "web_seeds": web_seeds,
        "allow_private_web_seeds": allow_priv,
        "max_connections": max(1, int(cfg.get("max_connections", 32))),
        "max_upload_kib_s": int(cfg.get("max_upload_kib_s", 0)),
        "unchoke_slots_limit": int(cfg.get("unchoke_slots_limit", 0)),
        "prefer_utp_ledbat": bool(cfg.get("prefer_utp_ledbat", True)),
        "seed_mode": seed_mode,
    }


def build_session_settings(v: dict[str, Any]) -> dict[str, Any]:
    sm = v["seed_mode"]
    # libtorrent treats upload_rate_limit == 0 as unlimited; use 1 B/s + 0 unchoke/optimistic slots
    # + max_uploads=0 + incoming listeners disabled for fail-closed zero-upload mode.
    return {
        "enable_dht": False,
        "enable_upnp": False,
        "enable_natpmp": False,
        "enable_lsd": False,
        "anonymous_mode": True,
        "listen_interfaces": v["listen_interfaces"],
        "unchoke_slots_limit": v["unchoke_slots_limit"] if sm else 0,
        "num_optimistic_unchoke_slots": 1 if sm else 0,
        "active_seeds": 64 if sm else 0,
        "upload_rate_limit": max(1024, v["max_upload_kib_s"] * 1024) if sm else 1,
        "choking_algorithm": 0,
        "seed_choking_algorithm": 1,
        "connections_limit": v["max_connections"],
        "enable_incoming_utp": v["prefer_utp_ledbat"] if sm else False,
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
    ap.add_argument("--timeout-secs", type=int, default=300)
    ap.add_argument("--duration-secs", type=int, default=0)
    ap.add_argument("--allow-private-mirror", action="store_true")
    ap.add_argument("--dry-run-config", action="store_true")
    args = ap.parse_args(argv)
    if args.enable_dht != "false" or args.config.is_symlink() or not args.config.is_file() or args.dir.is_symlink():
        print("ERROR: invalid args or symlink path", file=sys.stderr)
        return 2
    args.dir.mkdir(parents=True, exist_ok=True)
    validated = validate_isolation_config(
        json.loads(args.config.read_text(encoding="utf-8")),
        seed_mode=args.seed,
        allow_private_mirror=args.allow_private_mirror,
    )
    meta = verify_bep52_v2_only_torrent(args.torrent, validated["btih_v2"])
    settings = build_session_settings(validated)
    if args.dry_run_config:
        guards = {
            "reject_peer_requests": not args.seed,
            "max_uploads": validated["unchoke_slots_limit"] if args.seed else 0,
            "incoming_disabled": not args.seed,
        }
        print(
            json.dumps(
                {
                    "ok": True,
                    "meta": meta,
                    "settings": settings,
                    "peer_count": len(validated["injected_peers"]),
                    "web_seed_count": len(validated["web_seeds"]),
                    "zero_upload_guards": guards,
                }
            )
        )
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
    if hasattr(ti, "clear_trackers"):
        ti.clear_trackers()
    atp = lt.add_torrent_params()
    atp.ti, atp.save_path = ti, str(args.dir)
    if args.zero_upload:
        atp.flags &= ~(
            lt.torrent_flags.seed_mode
            | lt.torrent_flags.upload_mode
            | lt.torrent_flags.share_mode
            | lt.torrent_flags.auto_managed
        )
        atp.max_uploads = 0
        atp.upload_limit = 1
    handle = ses.add_torrent(atp)
    if hasattr(handle, "replace_trackers"):
        handle.replace_trackers([])
    if args.zero_upload:
        handle.set_max_uploads(0)
        handle.set_upload_limit(1)
    for ip, port in validated["injected_peers"]:
        handle.connect_peer((ip, port))
    if not args.seed:
        for url in validated["web_seeds"]:
            validate_web_seed_url(url, allow_private=validated["allow_private_web_seeds"], resolve_dns=True)
            handle.add_url_seed(url)
    started = time.monotonic()
    while not stop:
        st = handle.status()
        if args.zero_upload:
            if st.total_payload_upload > 0 or getattr(st, "num_uploads", 0) > 0:
                handle.pause()
                ses.remove_torrent(handle)
                print("ERROR: zero-upload invariant violated", file=sys.stderr)
                return 2
            if st.is_seeding:
                handle.pause()
                ses.remove_torrent(handle)
                print(json.dumps({"ok": True, "mode": "zero-upload", "btih_v2": validated["btih_v2"], "bytes": st.total_done}))
                return 0
            if args.timeout_secs > 0 and (time.monotonic() - started) > args.timeout_secs:
                handle.pause()
                ses.remove_torrent(handle)
                return 23
        elif args.duration_secs > 0 and (time.monotonic() - started) >= args.duration_secs:
            break
        time.sleep(0.25)
    handle.pause()
    ses.remove_torrent(handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
