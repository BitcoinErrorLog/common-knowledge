# SPDX-License-Identifier: Apache-2.0
"""Live wire-interop smoke tests for BEP 52 TCP seeder, ck_bt_worker isolation, and Rust rustls BEP 19 HTTPS Range."""

from __future__ import annotations

import json, os, subprocess, sys
from pathlib import Path
from typing import Any

from ck_core.paths import compute_bundle_merkle_blake3
from ck_diloco.records import build_bep52_v2_info_dict, file_digests
from ck_diloco.parity import _verify_bep52_peer
from tests.integration_3party.homeserver import build_ephemeral_pki, start_bep52_seeder, start_tls_bep19_mirror

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "crates" / "ck-p2p" / "scripts" / "ck_bt_worker.py"


def _find_rust_bin(name: str) -> Path:
    tdir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    for sub in ("debug", "release"):
        cand = tdir / sub / name
        if cand.is_file():
            return cand
    raise RuntimeError(f"built Rust binary {name!r} not found under {tdir}")


def _bencode(obj: Any) -> bytes:
    if isinstance(obj, int): return f"i{obj}e".encode("ascii")
    if isinstance(obj, bytes): return f"{len(obj)}:".encode("ascii") + obj
    if isinstance(obj, str): b = obj.encode("utf-8"); return f"{len(b)}:".encode("ascii") + b
    if isinstance(obj, list): return b"l" + b"".join(_bencode(x) for x in obj) + b"e"
    if isinstance(obj, dict):
        items = sorted(((k.encode("utf-8") if isinstance(k, str) else k), v) for k, v in obj.items())
        return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in items) + b"e"
    raise TypeError(type(obj))


def _make_bundle(bdir: Path) -> tuple[dict[str, Any], bytes, str]:
    (bdir / "meta").mkdir(parents=True, exist_ok=True)
    hdr = b'{"w":{"dtype":"U8","shape":[40000],"data_offsets":[0,40000]}}'
    st_bytes = len(hdr).to_bytes(8, "little") + hdr + bytes((i * 7 + 3) % 251 for i in range(40_000))
    files_spec = [
        ("weights.safetensors", st_bytes),
        ("meta/manifest.json", b'{"schema_version":"common-knowledge.wire-smoke.v1"}\n'),
    ]
    entries: list[dict[str, Any]] = []
    for rel, raw in files_spec:
        (bdir / rel).write_bytes(raw)
        entries.append({"relative_path": rel, **file_digests(raw, piece_length=16_384)})
    entries.sort(key=lambda e: e["relative_path"].encode("utf-8"))
    info_dict, btih_v2 = build_bep52_v2_info_dict(
        "ck-wire-smoke", [(e["relative_path"], e["byte_length"], e["pieces_root"]) for e in entries], 16_384, is_multi_file=True,
    )
    torrent_bytes = _bencode({b"info": info_dict, b"piece layers": {}})
    manifest = {
        "bundle_merkle_blake3": compute_bundle_merkle_blake3(entries),
        "bundle_locators": [{
            "scheme": "btih-v2", "infohash_v2": btih_v2, "torrent_name": "ck-wire-smoke",
            "magnet_uri": f"magnet:?xt=urn:btmh:1220{btih_v2}&dn=ck-wire-smoke",
            "piece_length": 16_384, "is_multi_file": True,
        }],
        "files": entries,
    }
    return manifest, torrent_bytes, btih_v2


def test_bep52_live_tcp_peer_and_worker_dht_isolation(tmp_path: Path) -> None:
    bdir = tmp_path / "bundle"
    manifest, torrent_bytes, btih_v2 = _make_bundle(bdir)
    srv, stop, th, port = start_bep52_seeder(bdir, manifest, tamper_first_byte=False)
    try:
        ok, total = _verify_bep52_peer(f"127.0.0.1:{port}", manifest, allow_loopback=True, timeout_sec=5.0)
        assert ok is True and total == sum(int(f["byte_length"]) for f in manifest["files"])
    finally:
        stop.set(); srv.close(); th.join(timeout=2.0)

    # Negative: tampered piece over live TCP MUST fail closed
    srv_b, stop_b, th_b, port_b = start_bep52_seeder(bdir, manifest, tamper_first_byte=True)
    try:
        ok_b, _ = _verify_bep52_peer(f"127.0.0.1:{port_b}", manifest, allow_loopback=True, timeout_sec=5.0)
        assert ok_b is False
    finally:
        stop_b.set(); srv_b.close(); th_b.join(timeout=2.0)

    # Real ck_bt_worker.py config gate: enable_dht=false + zero_upload passes; enable_dht=true fails closed
    tpath, cfg_path, bad_cfg_path = tmp_path / "b.torrent", tmp_path / "worker.json", tmp_path / "bad_worker.json"
    tpath.write_bytes(torrent_bytes)
    cfg = {
        "enable_dht": False, "enable_lsd": False, "enable_upnp": False, "enable_natpmp": False,
        "anonymous_mode": True, "btih_v2": btih_v2, "dht_info_hash_hex": btih_v2[:40],
        "listen_interfaces": "127.0.0.1:0", "unchoke_slots_limit": 0, "max_upload_kib_s": 0,
        "reject_peer_requests": True, "seed_mode": False, "upload_mode": False, "share_mode": False,
        "injected_peers": [f"127.0.0.1:{port}"], "web_seeds": [], "max_connections": 8, "prefer_utp_ledbat": True,
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    res = subprocess.run([sys.executable, str(WORKER_SCRIPT), "--torrent", str(tpath), "--dir", str(tmp_path / "dl"),
                          "--config", str(cfg_path), "--enable-dht=false", "--zero-upload", "--dry-run-config"],
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    out_j = json.loads(res.stdout)
    assert out_j["ok"] is True and out_j["settings"]["enable_dht"] is False and out_j["peer_count"] == 1 and out_j["web_seed_count"] == 0

    bad_cfg_path.write_text(json.dumps(dict(cfg, enable_dht=True)), encoding="utf-8")
    bad_res = subprocess.run([sys.executable, str(WORKER_SCRIPT), "--torrent", str(tpath), "--dir", str(tmp_path / "dl2"),
                              "--config", str(bad_cfg_path), "--enable-dht=false", "--zero-upload", "--dry-run-config"],
                             capture_output=True, text=True, check=False)
    assert bad_res.returncode != 0


def test_rustls_bep19_https_range_interop_via_ck_p2p_binary(tmp_path: Path) -> None:
    ck_p2p, bdir = _find_rust_bin("ck-p2p"), tmp_path / "bundle"
    _make_bundle(bdir)
    pki = build_ephemeral_pki(tmp_path / "tls")
    desc_path, tor_path, info_name_ref = tmp_path / "desc.json", tmp_path / "b.torrent", [bdir.name]
    srv, th, mirror_url = start_tls_bep19_mirror(bdir, info_name_ref, pki["srv_cert"], pki["srv_key"])
    try:
        pack_res = subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384",
                                   "--mirror", mirror_url, "--out", str(desc_path), "--torrent-out", str(tor_path)],
                                  capture_output=True, text=True, check=False)
        assert pack_res.returncode == 0, pack_res.stderr
        info_name_ref[0] = json.loads(desc_path.read_text(encoding="utf-8"))["info_name"]

        # Untrusted CA must fail closed in Rust rustls client
        bad_fetch = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_path), "--torrent", str(tor_path),
                                    "--store", str(tmp_path / "store_bad"), "--transport", "https", "--allow-private-mirror"],
                                   capture_output=True, text=True, check=False)
        assert bad_fetch.returncode != 0

        # Pinned ephemeral CA succeeds end-to-end with verified BLAKE3/SHA-256/pieces_root bundle
        ok_fetch = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_path), "--torrent", str(tor_path),
                                   "--store", str(tmp_path / "store_ok"), "--transport", "https",
                                   "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"])],
                                  capture_output=True, text=True, check=False)
        assert ok_fetch.returncode == 0 and "VERIFIED:" in ok_fetch.stdout, ok_fetch.stderr
    finally:
        srv.shutdown(); srv.server_close(); th.join(timeout=2.0)
