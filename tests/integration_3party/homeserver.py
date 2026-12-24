# SPDX-License-Identifier: Apache-2.0
"""Real TLS Pubky-compatible homeserver, BEP 19 Range mirror, BEP 52 TCP seeder, and TLS PKI helpers."""

from __future__ import annotations

import base64, hashlib, http.server, os, socket, ssl, struct, subprocess, threading, urllib.parse
from pathlib import Path
from typing import Any


def build_ephemeral_pki(tls_dir: Path) -> dict[str, Any]:
    """Mint a real ephemeral X.509 CA + server cert + mTLS client cert and server SHA-256 fingerprint."""
    tls_dir.mkdir(parents=True, exist_ok=True)
    ca_c, ca_k = tls_dir / "ca.pem", tls_dir / "ca.key"
    srv_c, srv_k, srv_csr, srv_ext = tls_dir / "srv.pem", tls_dir / "srv.key", tls_dir / "srv.csr", tls_dir / "srv.ext"
    cli_c, cli_k, cli_csr, cli_ext = tls_dir / "cli.pem", tls_dir / "cli.key", tls_dir / "cli.csr", tls_dir / "cli.ext"
    run = lambda args: subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=CK3PartyCA",
         "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign",
         "-keyout", str(ca_k), "-out", str(ca_c)])
    run(["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-keyout", str(srv_k), "-out", str(srv_csr)])
    srv_ext.write_text("basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n", encoding="utf-8")
    run(["openssl", "x509", "-req", "-in", str(srv_csr), "-CA", str(ca_c), "-CAkey", str(ca_k), "-CAcreateserial", "-out", str(srv_c), "-days", "1", "-extfile", str(srv_ext)])
    run(["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=ck-worker", "-keyout", str(cli_k), "-out", str(cli_csr)])
    cli_ext.write_text("basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=clientAuth\n", encoding="utf-8")
    run(["openssl", "x509", "-req", "-in", str(cli_csr), "-CA", str(ca_c), "-CAkey", str(ca_k), "-CAcreateserial", "-out", str(cli_c), "-days", "1", "-extfile", str(cli_ext)])
    der = subprocess.check_output(["openssl", "x509", "-in", str(srv_c), "-outform", "DER"], stderr=subprocess.DEVNULL)
    return {"ca_cert": ca_c, "srv_cert": srv_c, "srv_key": srv_k, "cli_cert": cli_c, "cli_key": cli_k, "srv_cert_sha256": hashlib.sha256(der).hexdigest()}


def quoted_blake3_etag(raw: bytes) -> str:
    import blake3
    return '"' + base64.b64encode(blake3.blake3(raw).digest()).decode("ascii") + '"'


class PubkyTestHomeserver:
    """Real TLS Pubky-compatible homeserver with numeric BIGINT /events-stream cursors and 44-char BLAKE3 ETags."""

    def __init__(self, owner_z32: str, srv_cert: Path, srv_key: Path, *, initial_cursor: int = 1000) -> None:
        self.owner_z32, self._lock, self._cursor = owner_z32, threading.Lock(), initial_cursor
        self._store: dict[str, tuple[bytes, str]] = {}
        self._events: list[tuple[int, str, str, str | None]] = []
        hs = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *args: Any) -> None: pass
            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path == "/events-stream":
                    qs = urllib.parse.parse_qs(parsed.query)
                    after, limit = int(qs.get("cursor", ["0"])[0]), int(qs.get("limit", ["200"])[0])
                    with hs._lock:
                        evs = [e for e in hs._events if e[0] > after][:limit]
                    lines: list[str] = []
                    for cur, op, uri, etag in evs:
                        lines.extend([f"event: {op}", f"data: {uri}", f"data: cursor: {cur}"])
                        if etag is not None: lines.append(f"data: content_hash: {etag.strip(chr(34))}")
                        lines.append("")
                    body = ("\n".join(lines) + "\n").encode("utf-8")
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
                with hs._lock:
                    entry = hs._store.get(parsed.path)
                if entry is None:
                    self.send_response(404); self.send_header("Content-Length", "0"); self.end_headers(); return
                raw, etag = entry
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("ETag", etag); self.send_header("X-Pubky-Owner", hs.owner_z32)
                self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(srv_cert), str(srv_key))
        self._srv.socket = ctx.wrap_socket(self._srv.socket, server_side=True)
        self.port = self._srv.server_address[1]
        self.base_url = f"https://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def put_bytes(self, storage_path: str, raw: bytes, *, override_etag: str | None = None, owner_pubkey: str | None = None) -> int:
        etag = override_etag if override_etag is not None else quoted_blake3_etag(raw)
        uri = f"pubky://{owner_pubkey or self.owner_z32}{storage_path}"
        with self._lock:
            self._cursor += 1
            cur = self._cursor
            self._store[storage_path] = (raw, etag)
            self._events.append((cur, "PUT", uri, etag))
            return cur

    def stop(self) -> None:
        self._srv.shutdown(); self._srv.server_close(); self._thread.join(timeout=2.0)


def start_tls_bep19_mirror(bundle_dir: Path, info_name_ref: list[str], srv_cert: Path, srv_key: Path, *, static_etag: str | None = None) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    class _H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *args: Any) -> None: pass
        def _resolve(self) -> bytes | None:
            prefix = f"/{info_name_ref[0]}/"
            path_only = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
            if not path_only.startswith(prefix): return None
            fp = bundle_dir / path_only[len(prefix):]
            return fp.read_bytes() if fp.is_file() else None
        def _etag(self, raw: bytes) -> str:
            return static_etag if static_etag is not None else quoted_blake3_etag(raw)
        def do_HEAD(self) -> None:
            raw = self._resolve()
            if raw is None:
                self.send_response(404); self.send_header("Content-Length", "0"); self.send_header("Connection", "close"); self.end_headers(); return
            self.send_response(200); self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(len(raw)))
            self.send_header("ETag", self._etag(raw)); self.send_header("Connection", "close"); self.end_headers()
        def do_GET(self) -> None:
            raw = self._resolve()
            if raw is None:
                self.send_response(404); self.send_header("Content-Length", "0"); self.send_header("Connection", "close"); self.end_headers(); return
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                s_s, e_s = rng[6:].split("-", 1)
                s, e = int(s_s), min(int(e_s) if e_s else len(raw) - 1, len(raw) - 1)
                chunk = raw[s : e + 1]
                self.send_response(206); self.send_header("Content-Range", f"bytes {s}-{e}/{len(raw)}")
            else:
                chunk = raw; self.send_response(200)
            self.send_header("Accept-Ranges", "bytes"); self.send_header("Content-Length", str(len(chunk)))
            self.send_header("ETag", self._etag(raw)); self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(chunk)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(srv_cert), str(srv_key))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    return srv, th, f"https://127.0.0.1:{srv.server_address[1]}/"


def start_bep52_seeder(bundle_dir: Path, manifest: dict[str, Any], *, tamper_first_byte: bool = False) -> tuple[socket.socket, threading.Event, threading.Thread, int]:
    bt = next(loc for loc in manifest["bundle_locators"] if loc["scheme"] == "btih-v2")
    ih_trunc, piece_len = bytes.fromhex(bt["infohash_v2"])[:20], int(bt["piece_length"])
    ordered = sorted(manifest["files"], key=lambda e: tuple(p.encode("utf-8") for p in e["relative_path"].split("/")))
    piece_map: dict[int, tuple[str, int]] = {}
    p_cur = 0
    for f in ordered:
        n_pcs = (int(f["byte_length"]) + piece_len - 1) // piece_len
        for k in range(n_pcs): piece_map[p_cur + k] = (f["relative_path"], k * piece_len)
        p_cur += n_pcs

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0)); srv.listen(4); srv.settimeout(0.1)
    stop = threading.Event()

    def _rx(conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            c = conn.recv(n - len(buf))
            if not c: break
            buf.extend(c)
        return bytes(buf)

    def _loop() -> None:
        while not stop.is_set():
            try: conn, _ = srv.accept()
            except (socket.timeout, OSError): continue
            with conn:
                conn.settimeout(3.0)
                hs = _rx(conn, 68)
                if len(hs) != 68 or hs[:20] != b"\x13BitTorrent protocol" or (hs[27] & 0x10) == 0 or hs[28:48] != ih_trunc: continue
                conn.sendall(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x14" + ih_trunc + b"-LT20A0-123456789012")
                lb = _rx(conn, 4)
                if len(lb) != 4: continue
                _rx(conn, struct.unpack(">I", lb)[0])
                conn.sendall(struct.pack(">IB", 1, 14) + struct.pack(">IB", 1, 1))
                while not stop.is_set():
                    lb = _rx(conn, 4)
                    if len(lb) != 4: break
                    ln = struct.unpack(">I", lb)[0]
                    if ln == 0: continue
                    body = _rx(conn, ln)
                    if len(body) != 13 or body[0] != 6: break
                    idx, begin, rlen = struct.unpack(">III", body[1:13])
                    rel, foff = piece_map[idx]
                    blk = bytearray((bundle_dir / rel).read_bytes()[foff + begin : foff + begin + rlen])
                    if tamper_first_byte and idx == 0 and begin == 0 and blk: blk[0] ^= 0xFF
                    conn.sendall(struct.pack(">IBII", 9 + len(blk), 7, idx, begin) + bytes(blk))

    th = threading.Thread(target=_loop, daemon=True); th.start()
    return srv, stop, th, srv.getsockname()[1]


def optional_external_homeserver_urls() -> tuple[str | None, str | None]:
    """Optional hook to bind live pubky-homeserver container/testnet endpoints when configured."""
    return os.environ.get("CK_3PARTY_HOMESERVER_1_URL"), os.environ.get("CK_3PARTY_HOMESERVER_2_URL")
