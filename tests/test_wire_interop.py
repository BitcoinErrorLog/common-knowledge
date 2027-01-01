# SPDX-License-Identifier: Apache-2.0
"""Live wire-interop smoke tests for BEP 52 TCP seeder, live libtorrent worker zero-upload/DHT isolation, and Rust rustls BEP 19 HTTPS Range."""
from __future__ import annotations
import json, os, select, shutil, ssl, subprocess, sys, urllib.error, urllib.request
from pathlib import Path
from typing import Any
import pytest
from ck_core.paths import compute_bundle_merkle_blake3
from ck_diloco.parity import _verify_bep52_peer
from ck_diloco.records import build_bep52_v2_info_dict, file_digests
from tests.integration_3party.homeserver import build_ephemeral_pki, start_bep52_seeder, start_tls_bep19_mirror
REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_SCRIPT = REPO_ROOT / "crates" / "ck-p2p" / "scripts" / "ck_bt_worker.py"
def _is_ci_strict() -> bool:
    return os.environ.get("CK_CI_STRICT", "").strip().lower() in {"1", "true", "yes"}


def _rust_bin(name: str) -> Path:
    tdir = Path(os.environ.get("CARGO_TARGET_DIR", str(REPO_ROOT / "target")))
    for sub in ("debug", "release"):
        if (c := tdir / sub / name).is_file(): return c
    msg = f"missing Rust binary {name!r} under {tdir}; run 'cargo build --workspace --locked' (set CK_CI_STRICT=1 to fail closed)"
    if _is_ci_strict(): raise RuntimeError(msg)
    pytest.skip(msg)
def _bencode(o: Any) -> bytes:
    if isinstance(o, int): return f"i{o}e".encode("ascii")
    if isinstance(o, bytes): return f"{len(o)}:".encode("ascii") + o
    if isinstance(o, str): b = o.encode("utf-8"); return f"{len(b)}:".encode("ascii") + b
    if isinstance(o, list): return b"l" + b"".join(_bencode(x) for x in o) + b"e"
    if isinstance(o, dict): return b"d" + b"".join(_bencode(k) + _bencode(v) for k, v in sorted(((k.encode("utf-8") if isinstance(k, str) else k), v) for k, v in o.items())) + b"e"
    raise TypeError(type(o))
def _make_bundle(bdir: Path) -> tuple[dict[str, Any], bytes, str]:
    (bdir / "meta").mkdir(parents=True, exist_ok=True); (bdir / "config").mkdir(parents=True, exist_ok=True)
    hdr = b'{"w":{"dtype":"U8","shape":[40000],"data_offsets":[0,40000]}}'
    tpl = b"{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}\n"
    entries = []
    for rel, raw in (("weights.safetensors", len(hdr).to_bytes(8, "little") + hdr + bytes((i * 7 + 3) % 251 for i in range(40_000))),
                     ("meta/manifest.json", b'{"schema_version":"common-knowledge.wire-smoke.v1"}\n'),
                     ("config/qwen3-ck-v1-nothink.jinja", tpl)):
        (bdir / rel).write_bytes(raw); entries.append({"relative_path": rel, **file_digests(raw, piece_length=16_384)})
    entries.sort(key=lambda e: e["relative_path"].encode("utf-8"))
    info_dict, btih_v2 = build_bep52_v2_info_dict("ck-wire-smoke", [(e["relative_path"], e["byte_length"], e["pieces_root"]) for e in entries], 16_384, is_multi_file=True)
    manifest = {"bundle_merkle_blake3": compute_bundle_merkle_blake3(entries), "files": entries,
                "bundle_locators": [{"scheme": "btih-v2", "infohash_v2": btih_v2, "torrent_name": "ck-wire-smoke", "magnet_uri": f"magnet:?xt=urn:btmh:1220{btih_v2}&dn=ck-wire-smoke", "piece_length": 16_384, "is_multi_file": True}]}
    return manifest, _bencode({b"info": info_dict, b"piece layers": {}}), btih_v2
def _worker_cfg(btih_v2: str, port: int) -> dict[str, Any]:
    return {"enable_dht": False, "enable_lsd": False, "enable_upnp": False, "enable_natpmp": False, "anonymous_mode": True, "btih_v2": btih_v2, "dht_info_hash_hex": btih_v2[:40], "listen_interfaces": "0.0.0.0:0", "unchoke_slots_limit": 0, "max_upload_kib_s": 0, "reject_peer_requests": True, "seed_mode": False, "upload_mode": False, "share_mode": False, "injected_peers": [f"127.0.0.1:{port}"], "web_seeds": [], "max_connections": 8, "prefer_utp_ledbat": True}
def _find_libtorrent_python() -> tuple[str, dict[str, str]] | None:
    for py in [sys.executable] + (["/usr/bin/python3"] if Path("/usr/bin/python3").is_file() and sys.executable != "/usr/bin/python3" else []):
        for pp in ("", "/usr/lib/python3/dist-packages"):
            env = dict(os.environ, **({"PYTHONPATH": f"{pp}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else pp} if pp else {}))
            if subprocess.run([py, "-c", "import libtorrent"], env=env, capture_output=True, check=False).returncode == 0: return py, env
    return None
def test_bep52_live_tcp_peer_and_worker_dht_isolation(tmp_path: Path) -> None:
    bdir = tmp_path / "bundle"; manifest, torrent_bytes, btih_v2 = _make_bundle(bdir)
    for tamper, expect_ok in ((False, True), (True, False)):
        srv, stop, th, port = start_bep52_seeder(bdir, manifest, tamper_first_byte=tamper)
        try:
            ok, total = _verify_bep52_peer(f"127.0.0.1:{port}", manifest, allow_loopback=True, timeout_sec=5.0)
            assert ok is expect_ok and (not expect_ok or total == sum(int(f["byte_length"]) for f in manifest["files"]))
        finally: stop.set(); srv.close(); th.join(timeout=2.0)
    tpath, cfg_p, bad_p = tmp_path / "b.torrent", tmp_path / "worker.json", tmp_path / "bad.json"
    tpath.write_bytes(torrent_bytes); cfg = _worker_cfg(btih_v2, port)
    cfg_p.write_text(json.dumps(cfg), encoding="utf-8"); bad_p.write_text(json.dumps({**cfg, "enable_dht": True}), encoding="utf-8")
    res = subprocess.run([sys.executable, str(WORKER_SCRIPT), "--torrent", str(tpath), "--dir", str(tmp_path / "dl"), "--config", str(cfg_p), "--enable-dht=false", "--zero-upload", "--dry-run-config"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr; oj = json.loads(res.stdout)
    assert oj["ok"] is True and oj["settings"]["enable_dht"] is False and oj["settings"]["listen_interfaces"] == "0.0.0.0:0" and oj["settings"]["upload_rate_limit"] == 0 and oj["peer_count"] == 1
    assert subprocess.run([sys.executable, str(WORKER_SCRIPT), "--torrent", str(tpath), "--dir", str(tmp_path / "dl2"), "--config", str(bad_p), "--enable-dht=false", "--zero-upload", "--dry-run-config"], capture_output=True, check=False).returncode != 0
def test_ck_bt_worker_live_libtorrent_zero_upload_and_dht_disabled(tmp_path: Path) -> None:
    """Real libtorrent seeder -> real ck_bt_worker.py (no --dry-run-config); fails closed when CK_REQUIRE_LIVE_LIBTORRENT=1."""
    if (found := _find_libtorrent_python()) is None:
        if os.environ.get("CK_REQUIRE_LIVE_LIBTORRENT") == "1": pytest.fail("CK_REQUIRE_LIVE_LIBTORRENT=1 set but python3-libtorrent is unavailable")
        pytest.skip("libtorrent not installed in local Python environment")
    lt_py, lt_env = found; bdir, dl_dir, desc_p, tor_p = tmp_path / "bundle", tmp_path / "live_dl", tmp_path / "desc.json", tmp_path / "real.torrent"; _make_bundle(bdir)
    assert subprocess.run([str(_rust_bin("ck-p2p")), "p2p", "pack", str(bdir), "--piece-length", "16384", "--out", str(desc_p), "--torrent-out", str(tor_p)], capture_output=True, check=False).returncode == 0
    desc = json.loads(desc_p.read_text(encoding="utf-8")); bt = desc["transports"]["bittorrent_v2"]; seed_root = tmp_path / "seed_root"; shutil.copytree(bdir, seed_root / desc["info_name"])
    seeder_code = ("import libtorrent as lt,sys,time\nses=lt.session({'enable_dht':False,'enable_lsd':False,'enable_upnp':False,'enable_natpmp':False,'listen_interfaces':'127.0.0.1:0','allow_multiple_connections_per_ip':True})\n"
        "atp=lt.add_torrent_params();atp.ti=lt.torrent_info(sys.argv[1]);atp.save_path=sys.argv[2];atp.flags&=~(lt.torrent_flags.auto_managed|lt.torrent_flags.paused);h=ses.add_torrent(atp)\n"
        "for _ in range(200):\n  if h.status().is_seeding: break\n  time.sleep(0.05)\nassert h.status().is_seeding;print(ses.listen_port(),flush=True)\nwhile True: time.sleep(0.2)\n")
    seeder = subprocess.Popen([lt_py, "-c", seeder_code, str(tor_p), str(seed_root)], env=lt_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert seeder.stdout is not None and select.select([seeder.stdout], [], [], 15.0)[0]
        port_s = seeder.stdout.readline().strip(); assert port_s.isdigit(), seeder.stderr.read() if seeder.stderr else ""
        cfg_p = tmp_path / "live.json"; cfg_p.write_text(json.dumps(_worker_cfg(bt["btih_v2"], int(port_s))), encoding="utf-8")
        res = subprocess.run([lt_py, str(WORKER_SCRIPT), "--torrent", str(tor_p), "--dir", str(dl_dir), "--config", str(cfg_p), "--enable-dht=false", "--zero-upload", "--timeout-secs", "20"], env=lt_env, capture_output=True, text=True, check=False, timeout=30)
        assert res.returncode == 0, f"{res.stderr}\n{res.stdout}"; out = json.loads(res.stdout)
        assert out["ok"] is True and out["dht_running"] is False and out["total_payload_upload"] == 0 and out["bytes"] == sum(int(f["byte_length"]) for f in desc["files"])
        v_entries = []
        for f in desc["files"]:
            got = (dl_dir / desc["info_name"] / f["relative_path"]).read_bytes(); dig = file_digests(got, piece_length=16_384)
            assert got == (bdir / f["relative_path"]).read_bytes() and dig["sha256"] == f["sha256"] and dig["blake3"] == f["blake3"]
            v_entries.append({"relative_path": f["relative_path"], **dig})
        assert compute_bundle_merkle_blake3(v_entries) == desc["bundle_merkle_blake3"]
    finally:
        seeder.terminate()
        try: seeder.wait(timeout=5)
        except subprocess.TimeoutExpired: seeder.kill(); seeder.wait(timeout=5)
def test_rustls_bep19_https_range_interop_via_ck_p2p_binary(tmp_path: Path) -> None:
    ck_p2p, bdir = _rust_bin("ck-p2p"), tmp_path / "bundle"; _make_bundle(bdir); (tmp_path / "secret.txt").write_text("do-not-serve", encoding="utf-8")
    pki, desc_p, tor_p, iname_ref, req_log = build_ephemeral_pki(tmp_path / "tls"), tmp_path / "desc.json", tmp_path / "b.torrent", [bdir.name], []
    srv, th, mirror_url = start_tls_bep19_mirror(bdir, iname_ref, pki["srv_cert"], pki["srv_key"], req_log=req_log)
    try:
        assert subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384", "--mirror", mirror_url, "--out", str(desc_p), "--torrent-out", str(tor_p)], capture_output=True, check=False).returncode == 0
        desc = json.loads(desc_p.read_text(encoding="utf-8")); iname_ref[0] = desc["info_name"]; ctx = ssl.create_default_context(cafile=str(pki["ca_cert"]))
        expect = ["--expect-bundle", desc["bundle_merkle_blake3"]]
        for bad_rel in ("%2e%2e/secret.txt", "..%2fsecret.txt", "../secret.txt"):
            with pytest.raises(urllib.error.HTTPError) as ei: urllib.request.urlopen(f"{mirror_url}{iname_ref[0]}/{bad_rel}", context=ctx, timeout=5)
            assert ei.value.code == 404
        bare = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_p), "--torrent", str(tor_p), "--store", str(tmp_path / "s_bare"), "--transport", "https", "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"])], capture_output=True, text=True, check=False)
        assert bare.returncode == 2 and "trust anchor" in bare.stderr
        assert subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_p), "--torrent", str(tor_p), "--store", str(tmp_path / "s_bad"), "--transport", "https", "--allow-private-mirror", *expect], capture_output=True, check=False).returncode != 0
        ok_r = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_p), "--torrent", str(tor_p), "--store", str(tmp_path / "s_ok"), "--transport", "https", "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"]), *expect], capture_output=True, text=True, check=False)
        assert ok_r.returncode == 0 and "VERIFIED:" in ok_r.stdout, ok_r.stderr
        assert (Path(ok_r.stdout.strip().split("VERIFIED:", 1)[1].strip().splitlines()[0]) / "config" / "qwen3-ck-v1-nothink.jinja").is_file()
        unanchored = subprocess.run([str(ck_p2p), "p2p", "fetch", str(desc_p), "--torrent", str(tor_p), "--store", str(tmp_path / "s_unanchored"), "--transport", "https", "--allow-private-mirror", "--ca-cert", str(pki["ca_cert"]), "--untrusted-descriptor"], capture_output=True, text=True, check=False)
        assert unanchored.returncode == 0 and "FETCHED_UNANCHORED:" in unanchored.stdout and "VERIFIED:" not in unanchored.stdout, unanchored.stderr
        udir = Path(unanchored.stdout.strip().split("FETCHED_UNANCHORED:", 1)[1].strip().splitlines()[0])
        assert not (udir.parent / f"{udir.name}.verified.json").exists()
        assert sum(1 for e in req_log if e["status"] == 206 and (e["range"] or "").startswith("bytes=") and (e["content_range"] or "").startswith("bytes ")) >= 3
    finally: srv.shutdown(); srv.server_close(); th.join(timeout=2.0)


def test_ck_p2p_pack_strips_placeholder_default_and_rejects_rfc2606_hosts(tmp_path: Path) -> None:
    ck_p2p, bdir = _rust_bin("ck-p2p"), tmp_path / "bundle"
    _make_bundle(bdir)
    desc_p, tor_p = tmp_path / "desc.json", tmp_path / "b.torrent"
    r_local = subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384", "--out", str(desc_p), "--torrent-out", str(tor_p)], capture_output=True, text=True, check=False)
    assert r_local.returncode == 0, r_local.stderr
    desc = json.loads(desc_p.read_text(encoding="utf-8"))
    assert desc["transports"]["bittorrent_v2"]["torrent_manifest_uri"] == ""
    assert "example.org" not in desc_p.read_text(encoding="utf-8")

    r_bad_mirror = subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384", "--mirror", "https://mirror.example.org/ck/", "--out", str(tmp_path / "bad1.json")], capture_output=True, text=True, check=False)
    assert r_bad_mirror.returncode == 2 and "RFC 2606 placeholder" in r_bad_mirror.stderr

    r_bad_uri = subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384", "--torrent-manifest-uri", "https://cdn.example.net/ck/b.torrent", "--out", str(tmp_path / "bad2.json")], capture_output=True, text=True, check=False)
    assert r_bad_uri.returncode == 2 and "RFC 2606 placeholder" in r_bad_uri.stderr

    r_allow = subprocess.run([str(ck_p2p), "p2p", "pack", str(bdir), "--piece-length", "16384", "--mirror", "https://mirror.example.org/ck/", "--allow-placeholder-locators", "--out", str(tmp_path / "ok_allow.json")], capture_output=True, text=True, check=False)
    assert r_allow.returncode == 0, r_allow.stderr
