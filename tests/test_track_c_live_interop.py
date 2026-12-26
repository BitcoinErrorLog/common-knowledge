# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Track C live interoperability fixes and Round 2 security closures."""
from __future__ import annotations

import copy, hashlib, http.server, importlib.util, json, os, re, socket, struct, subprocess, sys, threading, types
from pathlib import Path
from typing import Any

import blake3, pytest

from ck_core.cli import main as ck_cli_main
from ck_core.constants import A_V4_NEG_MIN_SHIFT
from ck_core.crypto import b64url_encode_nopad, ed25519_sign
from ck_core.jcs import canonicalize_jcs
from ck_diloco import checkpoint as ckpt_mod
from ck_diloco.checkpoint import CheckpointError, MmapSafetensorsDict, _VerifiedPrivateMmapSnapshot, load_and_verify_checkpoint
from ck_diloco.parity import PARITY_PROFILES, _verify_bep52_peer
from ck_diloco.records import bencode, pubkey_z32_from_seed
from ck_diloco.runner import DeterministicTokenStream, DiLoCoConfig, DiLoCoRunner, ModelArchSpec
from ck_eval.drill import DRILL_BUNDLE_SIG_DOMAIN, REQUIRED_GATES, _sign_gate_receipt, bind_drill_receipts, compute_c07_task_receipts_blake3, verify_drill_receipts
from ck_eval.sandbox import sign_sandbox_receipt
from ck_runtime.bm25 import build_bm25_index, estimate_bpe_tokens, query_bm25_index
from test_ck_diloco_runtime_parity import COMMIT_40, COORD_SEED, _make_project_and_experiment, _make_tok16_shard
from test_ck_eval_drill import RUNNER_PK, RUNNER_SEED, _sample_config, _valid_full_receipts

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKER_PATH = REPO_ROOT / "crates" / "ck-p2p" / "scripts" / "ck_bt_worker.py"
C05_FLOAT_A, C05_FLOAT_B = 2.7944295766246796e-9, 3.2897209964794085e-9


def test_finding2_bt_worker_zero_upload_flags_resume_and_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("ck_bt_worker_test", WORKER_PATH); assert spec and spec.loader
    worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    tpath, cfg_p, out_dir = tmp_path / "b.torrent", tmp_path / "cfg.json", tmp_path / "dl"
    info = {b"file tree": {b"a.txt": {b"": {b"length": 4, b"pieces root": b"\x11" * 32}}}, b"meta version": 2, b"name": b"ck-unit", b"piece length": 16384}
    btih = hashlib.sha256(bencode(info)).hexdigest(); tpath.write_bytes(bencode({b"info": info}))
    cfg_p.write_text(json.dumps({"btih_v2": btih, "enable_dht": False, "enable_upnp": False, "enable_natpmp": False, "enable_lsd": False, "anonymous_mode": True, "reject_peer_requests": True, "unchoke_slots_limit": 0, "seed_mode": False, "upload_mode": False, "share_mode": False, "max_upload_kib_s": 0, "max_connections": 16, "prefer_utp_ledbat": True, "listen_interfaces": "127.0.0.1:0", "injected_peers": ["93.184.216.34:6881"], "web_seeds": []}), encoding="utf-8")

    def _run(payload_up: int) -> tuple[int, dict[str, Any]]:
        rec: dict[str, Any] = {"unset_flags": [], "resumed": False, "paused": False, "removed": False, "peers": []}
        class _Flags: disable_pex, seed_mode, upload_mode, share_mode, auto_managed, paused = 1, 2, 4, 8, 16, 32
        class _Atp:
            def __init__(self) -> None: self.flags, self.max_uploads, self.upload_limit, self.ti, self.save_path = 48, -1, -1, None, ""
        class _Handle:
            def replace_trackers(self, ts: list[Any]) -> None: rec["trackers"] = ts
            def set_max_uploads(self, n: int) -> None: rec["max_uploads"] = n
            def set_upload_limit(self, n: int) -> None: rec["upload_limit"] = n
            def unset_flags(self, f: int) -> None: rec["unset_flags"].append(f)
            def resume(self) -> None: rec["resumed"] = True
            def pause(self) -> None: rec["paused"] = True
            def connect_peer(self, ep: tuple[str, int]) -> None: rec["peers"].append(ep)
            def status(self) -> Any: return types.SimpleNamespace(total_payload_upload=payload_up, num_uploads=0, is_seeding=True, total_done=4)
        class _Session:
            def __init__(self, settings: dict[str, Any]) -> None: rec["settings"] = settings
            def is_dht_running(self) -> bool: return False
            def add_torrent(self, atp: _Atp) -> _Handle: rec["atp_flags"], rec["atp_max_uploads"], rec["atp_upload_limit"] = atp.flags, atp.max_uploads, atp.upload_limit; return _Handle()
            def remove_torrent(self, _h: _Handle) -> None: rec["removed"] = True
        class _Ti:
            def __init__(self, _p: str) -> None: pass
            def info_hashes(self) -> Any: return types.SimpleNamespace(has_v2=lambda: True, has_v1=lambda: False, v2=btih)
            def clear_trackers(self) -> None: pass
            def set_web_seeds(self, _ws: list[Any]) -> None: pass
        monkeypatch.setitem(sys.modules, "libtorrent", types.SimpleNamespace(torrent_flags=_Flags, add_torrent_params=_Atp, session=_Session, torrent_info=_Ti))
        return worker.main(["--torrent", str(tpath), "--dir", str(out_dir), "--config", str(cfg_p), "--enable-dht=false", "--zero-upload", "--timeout-secs", "5"]), rec

    rc_ok, rec_ok = _run(0)
    assert rc_ok == 0 and rec_ok["settings"]["listen_interfaces"] == "0.0.0.0:0" and rec_ok["settings"]["upload_rate_limit"] == 0 and rec_ok["settings"]["enable_incoming_tcp"] is False and rec_ok["settings"]["enable_incoming_utp"] is False
    assert rec_ok["max_uploads"] == 0 and rec_ok["upload_limit"] == 0 and rec_ok["atp_max_uploads"] == 0 and rec_ok["atp_upload_limit"] == 0 and (rec_ok["atp_flags"] & 48) == 0 and rec_ok["unset_flags"] == [48] and rec_ok["resumed"] is True
    assert rec_ok["peers"] == [("93.184.216.34", 6881)] and json.loads(capsys.readouterr().out)["total_payload_upload"] == 0
    rc_bad, rec_bad = _run(1)
    assert rc_bad == 2 and rec_bad["paused"] is True and rec_bad["removed"] is True


def test_finding3_candidate_shim_normalizes_nanoid_relative_entry_safely(tmp_path: Path) -> None:
    for cf_name in ("Containerfile", "Containerfile.legacy-0.18"):
        joined = re.sub(r"\\\n", "", (REPO_ROOT / "containers" / "ck-candidate" / cf_name).read_text(encoding="utf-8"))
        m = re.search(r"(printf '%s\\n' .*?\| python3 -); chmod 0444 /opt/ck/guest-sdk-sbom\.cdx\.json", joined); assert m is not None
        gate_sh = m.group(1).replace("| python3 -", '| "$CK_TEST_PY" -')
        root = tmp_path / cf_name.replace(".", "_"); nm = root / "node_modules"; pkg = nm / "nanoid"
        (pkg / "non-secure").mkdir(parents=True); (pkg / "node_modules" / "nested").mkdir(parents=True)
        (pkg / "package.json").write_text(json.dumps({"name": "nanoid", "version": "5.0.0", "license": "MIT"}), encoding="utf-8")
        (pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted...", encoding="utf-8")
        for fn, body in (("index.cjs", "module.exports = {};\n"), ("index.js", "export const nanoid = () => '';\n"), ("index.d.ts", "export function nanoid(): string;\n"), ("payload.txt", "not js\n")):
            (pkg / "non-secure" / fn).write_text(body, encoding="utf-8")
        (root / "outside.js").write_text("evil\n", encoding="utf-8")
        (pkg / "node_modules" / "nested" / "package.json").write_text(json.dumps({"name": "nested", "version": "1.0.0", "license": "MIT"}), encoding="utf-8")
        (pkg / "node_modules" / "nested" / "index.js").write_text("export {};\n", encoding="utf-8")
        stub = root / "bin_stub"; stub.write_bytes(b"stub")
        def _run(sub_doc: dict[str, Any]) -> int:
            (pkg / "non-secure" / "package.json").write_text(json.dumps(sub_doc), encoding="utf-8")
            env = {**os.environ, "CK_TEST_PY": sys.executable, "CK_NM_ROOT": str(nm), "CK_SBOM_OUT": str(root / "sbom.json"), "CK_NODE_BIN": str(stub), "CK_RUSTC_BIN": str(stub), "CK_LLD_BIN": str(stub), "CK_PYTHON_BIN": str(stub)}
            return subprocess.run(["/bin/sh", "-ceu", gate_sh], env=env, capture_output=True, check=False).returncode
        assert _run({"type": "module", "main": "index.cjs", "module": "index.js", "react-native": "index.js", "types": "index.d.ts"}) == 0 and _run({"browser": "./index.js"}) == 0 and _run({"browser": "index.js"}) == 0 and _run({"browser": {"./index.js": False, "fs": False}}) == 0
        for bad in ({"react-native": "../../../outside.js"}, {"react-native": "/etc/passwd.js"}, {"react-native": "@scope/evil.js"}, {"react-native": "node:fs.js"}, {"react-native": "../node_modules/nested/index.js"}, {"react-native": "index"}, {"react-native": "./payload.txt"}, {"browser": "payload.txt"}, {"browser": {"./index.js": "./payload.txt"}}, {"browser": {"./payload.txt": False}}, {"browser": {"../non-secure/payload.txt": False}}):
            assert _run(bad) != 0, (cf_name, bad)
        sym = pkg / "non-secure" / "sym.js"; sym.symlink_to(root / "outside.js")
        try: assert _run({"react-native": "sym.js"}) != 0
        finally: sym.unlink()


def test_finding5_and_6_checkpoint_readonly_cas_hardlinks_and_bep52_v2_handshake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj, exp, ds = _make_project_and_experiment(COORD_SEED)
    proj_b3, ds_b3 = blake3.blake3(canonicalize_jcs(proj)).hexdigest(), blake3.blake3(canonicalize_jcs(ds)).hexdigest()
    cfg = DiLoCoConfig.smoke(inner_steps_h=2, ef_warmup_steps=2)
    s1, s2 = _make_tok16_shard(tmp_path / "p1.tok16", vocab_size=cfg.vocab_size, n_tokens=1024, salt=1), _make_tok16_shard(tmp_path / "p2.tok16", vocab_size=cfg.vocab_size, n_tokens=1024, salt=2)
    st1 = DeterministicTokenStream([s1], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=1, dataset_manifest_blake3=ds_b3, pool_name="pool1", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    st2 = DeterministicTokenStream([s2], vocab_size=cfg.vocab_size, seq_len=cfg.seq_len, permutation_seed=1, dataset_manifest_blake3=ds_b3, pool_name="pool2", microbatches_per_step=cfg.microbatches_per_step, seqs_per_microbatch=cfg.seqs_per_microbatch)
    ckpt_dir = tmp_path / "ckpt"
    manifest, _ = DiLoCoRunner(cfg, st1, probe_stream=st2).save_checkpoint(checkpoint_dir=ckpt_dir, project_record=proj, experiment_record=exp, dataset_manifests=[ds], seed_32b=COORD_SEED, created_at_micros=1_797_772_600_000_000, checkpoint_seq=0, code_commit_sha=COMMIT_40, mirror_base_url="https://mirror-a.common-knowledge.pubky.org/ck/checkpoints/")

    (tmp_path / "ckpt.verified.json").write_text("{}", encoding="utf-8")
    baseline = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3)
    assert baseline["publisher_authorized"]; orig_w0 = list(baseline["model_weights"]["model.embed_tokens.weight"][1])
    (ckpt_dir / "verified.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CheckpointError, match="inventory mismatch"): load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3)
    (ckpt_dir / "verified.json").unlink()

    def _close_mm(ld: dict[str, Any]) -> None:
        ld["model_weights"].close(); ld["outer_opt_state"].close()
        for d in (ld["inner_optim_slots"], ld["slot_weights_slots"], ld["ef_residuals_slots"]):
            for v in d.values(): v.close()

    # R3 P1 #1: Single-link (st_nlink == 1) writable-FS mmap TOCTOU immunity:
    # (a) post-verification in-place overwrite, (b) hardlink creation + overwrite after mapping, (c) single-link path replacement between hashing and mmap!
    model_p = ckpt_dir / "model.safetensors"
    orig_model_bytes = model_p.read_bytes()
    alt_model_bytes = orig_model_bytes[:-4] + struct.pack("<f", 444.0)
    try:
        # (c) Path replacement between _verify_safetensors_file_streaming and MmapSafetensorsDict (single-link, writable FS, allow_readonly_cas_hardlinks=True and False).
        orig_verify = ckpt_mod._verify_safetensors_file_streaming
        def _swap_single_link(p: Path, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            res = orig_verify(p, **kw)
            if p.name == "model.safetensors":
                rep = tmp_path / "replacement.safetensors"; rep.write_bytes(alt_model_bytes); os.replace(rep, model_p)
            return res
        for allow_hl in (False, True):
            model_p.write_bytes(orig_model_bytes)
            with monkeypatch.context() as mp:
                mp.setattr(ckpt_mod, "DEFAULT_MAX_MATERIALIZE_BYTES", 1)
                mp.setattr(ckpt_mod, "_verify_safetensors_file_streaming", _swap_single_link)
                ld_sw = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3, allow_readonly_cas_hardlinks=allow_hl)
            try:
                assert ld_sw["tensor_storage_mode"] == "mmap" and ld_sw["model_weights"]["model.embed_tokens.weight"][1].to_list() == orig_w0
                # (a) Post-mapping chmod + in-place overwrite on st_nlink == 1
                os.chmod(model_p, 0o644); model_p.write_bytes(orig_model_bytes[:-4] + struct.pack("<f", -333.0))
                assert ld_sw["model_weights"]["model.embed_tokens.weight"][1].to_list() == orig_w0
                # (b) Hardlink created after mapping + chmod + overwrite via new alias
                late_hl = tmp_path / f"late_hl_{int(allow_hl)}"
                os.link(model_p, late_hl)
                try:
                    os.chmod(late_hl, 0o644); late_hl.write_bytes(orig_model_bytes[:-4] + struct.pack("<f", -555.0))
                    assert ld_sw["model_weights"]["model.embed_tokens.weight"][1].to_list() == orig_w0
                finally: late_hl.unlink()
            finally: _close_mm(ld_sw)
        # Standalone MmapSafetensorsDict on writable-FS st_nlink == 1 is isolated from subsequent overwrite; P2 #1 non-POSIX delete-on-close snapshot accepted on "nt" and rejected on "posix".
        model_p.write_bytes(orig_model_bytes)
        with MmapSafetensorsDict(model_p) as mm_direct:
            model_p.write_bytes(alt_model_bytes)
            assert mm_direct["model.embed_tokens.weight"][1].to_list() == orig_w0
        model_p.write_bytes(orig_model_bytes)
        win_like = tmp_path / "win_tmp.safetensors"; win_like.write_bytes(orig_model_bytes)
        with open(win_like, "rb") as wf:
            snap = _VerifiedPrivateMmapSnapshot(wf, len(orig_model_bytes))
            with pytest.raises(CheckpointError, match="unsafe private mmap"): MmapSafetensorsDict(model_p, _verified_snapshot=snap)
            with monkeypatch.context() as mp:
                mp.setattr(ckpt_mod.os, "name", "nt")
                with MmapSafetensorsDict(model_p, _verified_snapshot=snap) as mm_nt:
                    assert mm_nt["model.embed_tokens.weight"][1].to_list() == orig_w0
    finally:
        os.chmod(model_p, 0o644); model_p.write_bytes(orig_model_bytes)

    cas_root = tmp_path / "cas_blobs"; cas_root.mkdir()
    linked_files = [ckpt_dir / e["relative_path"] for e in manifest["files"]]
    alias_map = {e["relative_path"]: cas_root / f"blob_{i}" for i, e in enumerate(manifest["files"])}
    for rel, ap in alias_map.items(): os.link(ckpt_dir / rel, ap)
    def _overwrite_alias(raw: bytes) -> None:
        os.chmod(alias_map["model.safetensors"], 0o644); alias_map["model.safetensors"].write_bytes(raw); os.chmod(alias_map["model.safetensors"], 0o444)
    try:
        for opt in (False, True):
            with pytest.raises(CheckpointError, match="hardlinked"): load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3, allow_readonly_cas_hardlinks=opt)
        for fp in linked_files: os.chmod(fp, 0o444)
        with pytest.raises(CheckpointError, match="hardlinked"): load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3)
        with pytest.raises(CheckpointError, match="unsafe mmap"): MmapSafetensorsDict(ckpt_dir / "model.safetensors", allow_readonly_cas_hardlinks=True)

        orig_verify = ckpt_mod._verify_safetensors_file_streaming
        def _mutating_verify(p: Path, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            res = orig_verify(p, **kw)
            if p.name == "model.safetensors": _overwrite_alias(orig_model_bytes[:-4] + struct.pack("<f", 999.0))
            return res
        with monkeypatch.context() as mp:
            mp.setattr(ckpt_mod, "_verify_safetensors_file_streaming", _mutating_verify)
            loaded_mem = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3, allow_readonly_cas_hardlinks=True)
        assert loaded_mem["tensor_storage_mode"] == "memory" and list(loaded_mem["model_weights"]["model.embed_tokens.weight"][1]) == orig_w0
        with pytest.raises(CheckpointError, match="digest mismatch"): load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3, allow_readonly_cas_hardlinks=True)

        _overwrite_alias(orig_model_bytes)
        with monkeypatch.context() as mp:
            mp.setattr(ckpt_mod, "DEFAULT_MAX_MATERIALIZE_BYTES", 1)
            loaded_mm = load_and_verify_checkpoint(ckpt_dir, manifest, expected_project_blake3=proj_b3, allow_readonly_cas_hardlinks=True)
        assert loaded_mm["tensor_storage_mode"] == "mmap"
        _overwrite_alias(orig_model_bytes[:-4] + struct.pack("<f", -777.0))
        try: assert loaded_mm["model_weights"]["model.embed_tokens.weight"][1].to_list() == orig_w0
        finally: _close_mm(loaded_mm)
    finally:
        _overwrite_alias(orig_model_bytes)
        for fp in linked_files: os.chmod(fp, 0o644)

    bt_loc = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    ih_trunc, plen = bytes.fromhex(bt_loc["infohash_v2"])[:20], int(bt_loc["piece_length"])
    ordered = sorted(manifest["files"], key=lambda e: tuple(p.encode("utf-8") for p in e["relative_path"].split("/")))
    fcache = {f["relative_path"]: (ckpt_dir / f["relative_path"]).read_bytes() for f in ordered}
    pmap, pcur = {}, 0
    for f in ordered:
        n_p = (int(f["byte_length"]) + plen - 1) // plen
        for k in range(n_p): pmap[pcur + k] = (f["relative_path"], k * plen)
        pcur += n_p

    def _start_peer(reply_byte27: int, *, reply_ih: bytes = ih_trunc, reply_proto: bytes = b"\x13BitTorrent protocol") -> tuple[socket.socket, threading.Event, str]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", 0)); srv.listen(4); srv.settimeout(0.1); stop = threading.Event()
        def _rx(conn: socket.socket, n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                try: ch = conn.recv(n - len(buf))
                except OSError: break
                if not ch: break
                buf.extend(ch)
            return bytes(buf)
        def _loop() -> None:
            while not stop.is_set():
                try: conn, _ = srv.accept()
                except OSError: continue
                with conn:
                    conn.settimeout(3.0)
                    if len(_rx(conn, 68)) != 68: continue
                    conn.sendall(reply_proto + bytes([0, 0, 0, 0, 0, 0x10, 0, reply_byte27]) + reply_ih + b"-LT20A0-123456789012" + struct.pack(">IBIB", 1, 14, 1, 1))
                    while not stop.is_set():
                        lb = _rx(conn, 4)
                        if len(lb) != 4: break
                        ln = struct.unpack(">I", lb)[0]
                        if ln == 0: continue
                        body = _rx(conn, ln)
                        if len(body) != ln or body[0] != 6: continue
                        idx, begin, rlen = struct.unpack(">III", body[1:13]); rel, poff = pmap[idx]
                        blk = fcache[rel][poff + begin : min(poff + begin + rlen, poff + plen, len(fcache[rel]))]
                        conn.sendall(struct.pack(">IBII", 9 + len(blk), 7, idx, begin) + blk)
        threading.Thread(target=_loop, daemon=True).start()
        return srv, stop, f"127.0.0.1:{srv.getsockname()[1]}"

    peers = [_start_peer(0x05), _start_peer(0x05, reply_ih=b"\x00" * 20), _start_peer(0x05, reply_proto=b"HTTP/1.1 400 BadReq\n")]
    try:
        assert _verify_bep52_peer(peers[0][2], manifest, allow_loopback=True, timeout_sec=5.0) == (True, sum(int(f["byte_length"]) for f in ordered))
        assert _verify_bep52_peer(peers[1][2], manifest, allow_loopback=True, timeout_sec=3.0) == (False, 0)
        assert _verify_bep52_peer(peers[2][2], manifest, allow_loopback=True, timeout_sec=3.0) == (False, 0)
    finally:
        for s, ev, _ in peers: ev.set(); s.close()


def test_finding7_jcs_sub_1e8_c05_float_roundtrip() -> None:
    assert canonicalize_jcs({"a": C05_FLOAT_A, "b": C05_FLOAT_B}) == b'{"a":2.7944295766246796e-9,"b":3.2897209964794085e-9}'


def test_finding8_verifier_smoke_check_polls_pkarr_until_http_200() -> None:
    sm = (REPO_ROOT / "containers" / "ck-verifier" / "smoke-check.sh").read_text(encoding="utf-8")
    assert "http.client.HTTPConnection" in sm and "urllib.request" not in sm
    pk = "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo"
    def _run_poll(mode: str, fail_first: int = 0) -> int:
        calls = [0]
        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_: Any) -> None: pass
            def do_GET(self) -> None:
                calls[0] += 1
                if self.path == "/redirect-target": self.send_response(200); self.send_header("Content-Length", "4"); self.end_headers(); self.wfile.write(b"EVIL"); return
                if mode in ("301", "302"): self.send_response(int(mode)); self.send_header("Location", "/redirect-target"); self.send_header("Content-Length", "0"); self.end_headers(); return
                ok = self.path == f"/{pk}" and calls[0] > fail_first
                self.send_response(200 if ok else 404); self.send_header("Content-Length", "4" if ok else "0"); self.end_headers()
                if ok: self.wfile.write(b"PKAR")
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            m = re.search(r"(pkarr_url = .*?did not return HTTP 200\"\))", sm, re.S); assert m is not None
            snippet = "import http.client, time\n" + m.group(1).replace("range(40)", "range(5)").replace("time.sleep(0.25)", "time.sleep(0.02)")
            return subprocess.run([sys.executable, "-c", f"pk_p = {srv.server_address[1]}\nexp_pk = {pk!r}\n" + snippet], capture_output=True, check=False).returncode
        finally: srv.shutdown(); srv.server_close()
    assert _run_poll("ok", fail_first=2) == 0 and _run_poll("ok", fail_first=10) != 0 and _run_poll("301") != 0 and _run_poll("302") != 0


def test_finding9_and_r2_3_drill_receipt_hardening_and_bm25(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert A_V4_NEG_MIN_SHIFT == 1e-2 and PARITY_PROFILES["same_arch_deterministic"].neg_control_min_shift == 1e-2
    cfg = _sample_config(); base, obs_pk = _valid_full_receipts(cfg)
    raw = {g: {k: v for k, v in base[g].items() if k != "gate_signature"} for g in REQUIRED_GATES}
    _resign = lambda mod, **kw: bind_drill_receipts(mod, runner_seed_hex=RUNNER_SEED, drill_run_nonce=kw.pop("drill_run_nonce", base["C-01"]["drill_run_nonce"]), **kw)
    _v = lambda r, **kw: verify_drill_receipts(r, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, allow_historical_replay=True, **kw)

    m_edge = copy.deepcopy(raw); m_edge["C-05"]["a_v4_neg_prev_shift"] = m_edge["C-05"]["a_v4_neg_next_shift"] = 1e-2
    assert _v(_resign(m_edge)).passed is True
    for fld in ("a_v4_neg_prev_shift", "a_v4_neg_next_shift"):
        m_low = copy.deepcopy(raw); m_low["C-05"][fld] = 9.9e-3
        sc_low = _v(_resign(m_low)); assert sc_low.passed is False and any("A-V4-NEG" in e for e in sc_low.errors["C-05"])

    m_reh = copy.deepcopy(raw)
    for g in REQUIRED_GATES: m_reh[g]["rehearsal_mode"] = True
    r_reh = _resign(m_reh); sc_reh = _v(r_reh)
    assert sc_reh.passed is False and all(sc_reh.gates[g] is False for g in REQUIRED_GATES) and _v(r_reh, allow_rehearsal=True).passed is True

    r_zero = copy.deepcopy(base)
    for g in REQUIRED_GATES[1:]:
        r_zero[g]["host_isolation_attestation_blake3"] = "0" * 64; r_zero[g].pop("gate_signature", None)
        r_zero[g]["gate_signature"] = _sign_gate_receipt(g, r_zero[g], RUNNER_SEED)
    bs = {k: v for k, v in r_zero["bundle_signature"].items() if k != "sig"}
    bs["gate_digests"] = {g: blake3.blake3(canonicalize_jcs(r_zero[g])).hexdigest() for g in REQUIRED_GATES}
    r_zero["bundle_signature"] = {**bs, "sig": b64url_encode_nopad(ed25519_sign(bytes.fromhex(RUNNER_SEED), DRILL_BUNDLE_SIG_DOMAIN + canonicalize_jcs(bs)))}
    sc_zero = _v(r_zero); assert sc_zero.passed is False and all(sc_zero.gates[g] is False for g in REQUIRED_GATES[1:])

    m_strip = copy.deepcopy(raw)
    for g, ks in (("C-02", ("dht_evidence", "indexer_verified_records")), ("C-03", ("retrieval_timings", "corrupt_piece_negative_control_rc")), ("C-04", ("merkle_checks", "purity_results")), ("C-05", ("tampered_slot_negative_control", "live_bep19_mirror", "fortification1_150m_live_microbatch")), ("C-06", ("observer_indexer_result", "observer_rwe_seal", "observer_pkarr_fork", "observer_rust_fsm_probe", "observer_host_isolation_attestation_blake3")), ("C-07", ("per_task_summary_4096", "multi_ctx_results", "generation_summary", "isolation_and_negative_controls", "gguf_sha256"))):
        for k in ks: m_strip[g].pop(k, None)
    sc_strip = _v(_resign(m_strip)); assert sc_strip.passed is False and all(sc_strip.gates[g] is False for g in REQUIRED_GATES[1:])

    # R3 P1 #2a, P1 #2b, P2 #3: canonical receipt invariants, live nonce/digest anti-replay, historical pinning, and CLI exposure.
    vseed, vseed2, h1, h2 = "55" * 32, "44" * 32, "1" * 64, "2" * 64
    vpk, vpk2 = pubkey_z32_from_seed(bytes.fromhex(vseed)), pubkey_z32_from_seed(bytes.fromhex(vseed2))
    def _mk_tr(tid: str, ctx: int, ok: bool, *, nonce: str | None = None, seed: str = vseed, **ov: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"suite_id": "agent-skills", "suite_seal_sha256": h1, "task_id": tid, "example_id": tid, "arm": "candidate", "context_length": ctx, "oracle_manifest_sha256": h1, "oracle_salt": "a" * 32, "salted_oracle_manifest_blake3": h1, "oracle_tamper": False, "candidate_image_digest": f"sha256:{h1}", "verifier_image_digest": f"sha256:{h2}", "base_model_sha256": h1, "adapter_sha256": "none", "retrieval_pack_sha256": h2, "decoding_config_sha256": h1, "candidate_patch_sha256": h1, "stdout_blake3": h1, "stderr_blake3": h2, "candidate_exit_code": 0, "verifier_exit_code": 0, "assertions_run": 2, "passed": ok, "verdict": "pass" if ok else "hard_fail", "cleanup_ok": True, "executed_in_candidate": True, "verified_by_verifier": True, "evaluator_owned_assertions": True, "admin_port_isolated": True, "errors": [], **ov}
        if nonce is not None: body["drill_run_nonce"] = nonce
        return sign_sandbox_receipt(body, seed).to_dict()
    def _mk_bundle(nonce: str | None = None, *, mut_4096: dict[str, Any] | None = None, mut_mc: dict[str, Any] | None = None, seed_0: str = vseed) -> dict[str, list[dict[str, Any]]]:
        return {"ctx_4096": [_mk_tr(f"t-{i:02d}", 4096, i < 15, nonce=nonce, seed=(seed_0 if i == 0 else vseed), **(mut_4096 or {} if i == 0 else {})) for i in range(20)], "multi_ctx": [_mk_tr("t-00", 2048, True, nonce=nonce, **(mut_mc or {})), _mk_tr("t-01", 8192, True, nonce=nonce)]}

    live_nonce, old_nonce = "aa" * 32, "bb" * 32
    tr_live = _mk_bundle(live_nonce)
    live_rec = _resign(copy.deepcopy(raw), drill_run_nonce=live_nonce, c07_task_receipts=tr_live)
    _v_live = lambda r, **kw: verify_drill_receipts(r, config=cfg, trusted_drill_runner_pubkeys={RUNNER_PK}, authorized_observer_pubkeys={obs_pk}, expected_drill_run_nonce=r["C-01"]["drill_run_nonce"], max_age_seconds=300, now_micros=r["bundle_signature"]["signed_at"] + 10_000_000, **kw)
    assert _v_live(live_rec, c07_task_receipts=tr_live, trusted_verifier_pubkeys={vpk}).passed is True
    assert _v_live(live_rec, c07_task_receipts=tr_live).gates["C-07"] is False
    # Live replay blocked: legacy receipts without drill_run_nonce, receipts with old_nonce (even if re-bound into C-07), and C-07 missing c07_task_receipts_blake3.
    tr_legacy, tr_old = _mk_bundle(None), _mk_bundle(old_nonce)
    assert _v_live(live_rec, c07_task_receipts=tr_legacy, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    assert _v_live(_resign(copy.deepcopy(raw), drill_run_nonce=live_nonce, c07_task_receipts=tr_old), c07_task_receipts=tr_old, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    assert _v_live(_resign(copy.deepcopy(raw), drill_run_nonce=live_nonce), c07_task_receipts=tr_live, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    # Historical pre-R3 archive requires explicit expected_c07_task_receipts_blake3 pin.
    legacy_b3 = compute_c07_task_receipts_blake3(tr_legacy)
    assert _v(base, c07_task_receipts=tr_legacy, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    assert _v(base, c07_task_receipts=tr_legacy, trusted_verifier_pubkeys={vpk}, expected_c07_task_receipts_blake3="f" * 64).gates["C-07"] is False
    assert _v(base, c07_task_receipts=tr_legacy, trusted_verifier_pubkeys={vpk}, expected_c07_task_receipts_blake3=legacy_b3).passed is True
    assert _v(base, expected_c07_task_receipts_blake3=legacy_b3).gates["C-07"] is False
    # Canonical execution/outcome contradictions, failed multi-ctx verifier, duplicates, extra receipts, suite/signer inconsistency, and post-signing extra keys MUST all fail closed.
    bad_cases = [
        _mk_bundle(live_nonce, mut_4096={"executed_in_candidate": False}),
        _mk_bundle(live_nonce, mut_4096={"evaluator_owned_assertions": False}),
        _mk_bundle(live_nonce, mut_4096={"passed": True, "verdict": "fail"}),
        _mk_bundle(live_nonce, mut_4096={"passed": False, "verdict": "pass"}),
        _mk_bundle(live_nonce, mut_4096={"candidate_exit_code": 137, "passed": True, "verdict": "pass"}),
        _mk_bundle(live_nonce, mut_4096={"candidate_exit_code": 256, "passed": False, "verdict": "hard_fail"}),
        _mk_bundle(live_nonce, mut_4096={"verifier_exit_code": 1, "passed": True, "verdict": "pass"}),
        _mk_bundle(live_nonce, mut_4096={"assertions_run": 0, "passed": True, "verdict": "pass"}),
        _mk_bundle(live_nonce, mut_mc={"verifier_exit_code": 1, "assertions_run": 0, "passed": False, "verdict": "hard_fail"}),
        _mk_bundle(live_nonce, mut_4096={"suite_id": "other-suite"}),
        _mk_bundle(live_nonce, seed_0=vseed2),
    ]
    for bc in bad_cases:
        rec_bc = _resign(copy.deepcopy(raw), drill_run_nonce=live_nonce, c07_task_receipts=bc)
        assert _v_live(rec_bc, c07_task_receipts=bc, trusted_verifier_pubkeys={vpk, vpk2}).gates["C-07"] is False
    dup_tr = copy.deepcopy(tr_live); dup_tr["ctx_4096"].append(copy.deepcopy(dup_tr["ctx_4096"][0]))
    assert _v_live(live_rec, c07_task_receipts=dup_tr, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    extra_tr = copy.deepcopy(tr_live); extra_tr["multi_ctx"].append(_mk_tr("t-02", 8192, True, nonce=live_nonce))
    assert _v_live(_resign(copy.deepcopy(raw), drill_run_nonce=live_nonce, c07_task_receipts=extra_tr), c07_task_receipts=extra_tr, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    bad_extra = copy.deepcopy(tr_live); bad_extra["ctx_4096"][0]["eval_elapsed_sec"] = 1.25
    assert _v_live(live_rec, c07_task_receipts=bad_extra, trusted_verifier_pubkeys={vpk}).gates["C-07"] is False
    # P2 #3: CLI exposure (--c07-task-receipts file & dir, --trusted-verifier-pubkey, --expected-c07-task-receipts-blake3).
    cfg_p, live_p, leg_p, tr_f, tr_d = tmp_path / "cfg.json", tmp_path / "live.json", tmp_path / "leg.json", tmp_path / "tr.json", tmp_path / "tr_dir"
    cfg_p.write_text(json.dumps({"orig_coordinator_ipv4": cfg.orig_coordinator_ipv4, "orig_homeserver_ipv4s": list(cfg.orig_homeserver_ipv4s), "allowed_mirror_ipv4s": list(cfg.allowed_mirror_ipv4s), "orig_coordinator_ipv6": cfg.orig_coordinator_ipv6, "orig_homeserver_ipv6s": list(cfg.orig_homeserver_ipv6s), "allowed_mirror_ipv6s": list(cfg.allowed_mirror_ipv6s), "orig_coordinator_domain": cfg.orig_coordinator_domain, "allowed_mirror_domains": list(cfg.allowed_mirror_domains), "disable_ipv6": cfg.disable_ipv6}), encoding="utf-8")
    live_p.write_text(json.dumps(live_rec), encoding="utf-8"); leg_p.write_text(json.dumps(base), encoding="utf-8")
    tr_f.write_text(json.dumps(tr_legacy), encoding="utf-8"); tr_d.mkdir()
    for i, item in enumerate([*tr_live["ctx_4096"], *tr_live["multi_ctx"]]): (tr_d / f"r{i:02d}.json").write_text(json.dumps(item), encoding="utf-8")
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(live_p), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk, "--allow-historical-replay", "--c07-task-receipts", str(tr_d), "--trusted-verifier-pubkey", vpk]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(leg_p), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk, "--allow-historical-replay", "--c07-task-receipts", str(tr_f), "--trusted-verifier-pubkey", vpk, "--expected-c07-task-receipts-blake3", legacy_b3]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True
    assert ck_cli_main(["drill", "verify-receipts", "--config", str(cfg_p), "--receipts", str(leg_p), "--trusted-drill-runner-pubkey", RUNNER_PK, "--authorized-observer-pubkey", obs_pk, "--allow-historical-replay", "--c07-task-receipts", str(tr_f), "--trusted-verifier-pubkey", vpk]) == 2
    capsys.readouterr()

    idx = build_bm25_index([{"doc_id": "d1", "text": "pubky homeserver " + ("x" * 70)}, {"doc_id": "d2", "text": "pubky homeserver short"}])
    hits = query_bm25_index(idx, "pubky homeserver", top_k=5, max_bpe_tokens=15)
    assert estimate_bpe_tokens("x" * 70) >= 20 and [h["doc_id"] for h in hits] == ["d2"] and hits[0]["bpe_token_estimate"] <= 15


def test_finding9_polish_torch_rng_isolation(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    arch = ModelArchSpec("mini-iso", vocab_size=32, d_model=16, n_layers=1, n_q_heads=2, n_kv_heads=2, head_dim=8, ffn_dim=32)
    s1, s2 = tmp_path / "t1.tok16", tmp_path / "t2.tok16"
    s1.write_bytes(struct.pack("<512H", *[i % 32 for i in range(512)])); s2.write_bytes(struct.pack("<512H", *[(i + 5) % 32 for i in range(512)]))
    st1 = DeterministicTokenStream([s1], vocab_size=32, seq_len=8, permutation_seed=1, dataset_manifest_blake3="0" * 64, pool_name="pool1", microbatches_per_step=4, seqs_per_microbatch=1)
    st2 = DeterministicTokenStream([s2], vocab_size=32, seq_len=8, permutation_seed=1, dataset_manifest_blake3="0" * 64, pool_name="pool2", microbatches_per_step=4, seqs_per_microbatch=1)
    torch.manual_seed(12345); before = torch.get_rng_state().clone()
    r1 = DiLoCoRunner(DiLoCoConfig.for_arch(arch, seq_len=8, microbatches_per_step=4, seqs_per_microbatch=1), st1, probe_stream=st2, use_torch_backend=True)
    r2 = DiLoCoRunner(DiLoCoConfig.for_arch(arch, seq_len=8, microbatches_per_step=4, seqs_per_microbatch=1), st1, probe_stream=st2, use_torch_backend=True)
    assert torch.equal(torch.get_rng_state(), before)
    t1, t2 = r1.run_steps(1), r2.run_steps(1)
    assert torch.equal(torch.get_rng_state(), before) and r1.rng_state["torch_cpu_rng_hex"] == r2.rng_state["torch_cpu_rng_hex"] and t1[0]["loss"] == t2[0]["loss"]
    assert all(torch.equal(p1, p2) for p1, p2 in zip(r1._torch_model.parameters(), r2._torch_model.parameters()))
