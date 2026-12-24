# SPDX-License-Identifier: Apache-2.0
"""Loopback TLS Pubky-protocol homeserver fixture, hardened BEP 19 Range mirror, BEP 52 TCP seeder/client, and TLS PKI helpers."""
from __future__ import annotations
import base64, hashlib, http.server, os, socket, ssl, stat, struct, subprocess, threading, urllib.parse, urllib.request
from pathlib import Path
from typing import Any
MAX_BT_FRAME_BYTES, MAX_BT_BLOCK_BYTES, MAX_PUT_BODY_BYTES = 65_536, 32_768, 2 * 1024 * 1024
def _send(h: http.server.BaseHTTPRequestHandler, code: int, body: bytes = b"", headers: dict[str, str] | None = None, *, close: bool = False) -> None:
    h.send_response(code)
    for k, v in (headers or {}).items(): h.send_header(k, v)
    h.send_header("Content-Length", str(len(body)))
    if close: h.send_header("Connection", "close")
    h.end_headers()
    if body: h.wfile.write(body)
def _wrap_tls(srv: http.server.ThreadingHTTPServer, cert: Path, key: Path) -> threading.Thread:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(str(cert), str(key))
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start(); return th
def _rx_exact(c: socket.socket, n: int, *, strict: bool = False) -> bytes:
    if n < 0 or n > MAX_BT_FRAME_BYTES:
        if strict: raise RuntimeError("frame cap")
        return b""
    buf = bytearray()
    while len(buf) < n:
        if not (ch := c.recv(n - len(buf))):
            if strict: raise RuntimeError("short BEP 52 read")
            break
        buf.extend(ch)
    return bytes(buf)
def build_ephemeral_pki(tls_dir: Path) -> dict[str, Any]:
    tls_dir.mkdir(parents=True, exist_ok=True)
    ca_c, ca_k, srv_c, srv_k, cli_c, cli_k = [tls_dir / x for x in ("ca.pem", "ca.key", "srv.pem", "srv.key", "cli.pem", "cli.key")]
    run = lambda a: subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=CK3PartyCA", "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign", "-keyout", str(ca_k), "-out", str(ca_c)])
    for cn, nm, k, c, ext_t in (
        ("/CN=localhost", "srv", srv_k, srv_c, "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost,IP:127.0.0.1\n"),
        ("/CN=ck-worker", "cli", cli_k, cli_c, "basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=clientAuth\n"),
    ):
        csr, ext = tls_dir / f"{nm}.csr", tls_dir / f"{nm}.ext"; ext.write_text(ext_t, encoding="utf-8")
        run(["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-subj", cn, "-keyout", str(k), "-out", str(csr)])
        run(["openssl", "x509", "-req", "-in", str(csr), "-CA", str(ca_c), "-CAkey", str(ca_k), "-CAcreateserial", "-out", str(c), "-days", "1", "-extfile", str(ext)])
    der = subprocess.check_output(["openssl", "x509", "-in", str(srv_c), "-outform", "DER"], stderr=subprocess.DEVNULL)
    return {"ca_cert": ca_c, "srv_cert": srv_c, "srv_key": srv_k, "cli_cert": cli_c, "cli_key": cli_k, "srv_cert_sha256": hashlib.sha256(der).hexdigest()}
def quoted_blake3_etag(raw: bytes) -> str:
    import blake3
    return '"' + base64.b64encode(blake3.blake3(raw).digest()).decode("ascii") + '"'
def https_put_record(base_url: str, storage_path: str, raw: bytes, *, ca_cert: Path | None = None, owner_pubkey: str | None = None, override_etag: str | None = None, timeout_sec: float = 10.0) -> int:
    ctx = ssl.create_default_context(cafile=str(ca_cert)) if ca_cert is not None else ssl.create_default_context()
    hdrs = {"Content-Type": "application/json", **({"X-Pubky-Owner": owner_pubkey} if owner_pubkey else {}), **({"X-Test-Override-ETag": override_etag} if override_etag is not None else {})}
    with urllib.request.urlopen(urllib.request.Request(f"{base_url.rstrip('/')}{storage_path}", data=raw, method="PUT", headers=hdrs), context=ctx, timeout=timeout_sec) as r:
        if r.status not in (200, 201, 204): raise RuntimeError(f"HTTPS PUT {storage_path} -> {r.status}")
        cur = r.headers.get("X-Pubky-Cursor", "0"); return int(cur) if cur.isdigit() else 0
class PubkyTestHomeserver:
    """Loopback TLS Pubky-protocol homeserver fixture with HTTPS PUT/GET, numeric BIGINT /events-stream, and BLAKE3 ETags."""
    def __init__(self, owner_z32: str, srv_cert: Path, srv_key: Path, *, initial_cursor: int = 1000) -> None:
        self.owner_z32, self._lock, self._cursor = owner_z32, threading.Lock(), initial_cursor
        self._store: dict[str, tuple[bytes, str]] = {}; self._events: list[tuple[int, str, str, str | None]] = []; hs = self
        class _H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a: Any) -> None: pass
            def do_PUT(self) -> None:
                p, cl = urllib.parse.urlsplit(self.path).path, int(self.headers.get("Content-Length", "-1"))
                if not p.startswith("/pub/") or cl < 0 or cl > MAX_PUT_BODY_BYTES: return _send(self, 400)
                cur = hs.put_bytes(p, self.rfile.read(cl), override_etag=self.headers.get("X-Test-Override-ETag"), owner_pubkey=self.headers.get("X-Pubky-Owner") or hs.owner_z32)
                _send(self, 201, headers={"X-Pubky-Cursor": str(cur)})
            def do_GET(self) -> None:
                sp = urllib.parse.urlsplit(self.path)
                if sp.path == "/events-stream":
                    qs = urllib.parse.parse_qs(sp.query); after, lim = int(qs.get("cursor", ["0"])[0]), int(qs.get("limit", ["200"])[0])
                    with hs._lock: evs = [e for e in hs._events if e[0] > after][:lim]
                    lines = [x for cur, op, uri, et in evs for x in ([f"event: {op}", f"data: {uri}", f"data: cursor: {cur}"] + ([f"data: content_hash: {et.strip(chr(34))}"] if et else []) + [""])]
                    return _send(self, 200, ("\n".join(lines) + "\n").encode("utf-8"), {"Content-Type": "text/event-stream; charset=utf-8"})
                with hs._lock: entry = hs._store.get(sp.path)
                if entry is None: return _send(self, 404)
                _send(self, 200, entry[0], {"Content-Type": "application/json", "ETag": entry[1], "X-Pubky-Owner": hs.owner_z32})
        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._thread = _wrap_tls(self._srv, srv_cert, srv_key)
        self.port, self.base_url = self._srv.server_address[1], f"https://127.0.0.1:{self._srv.server_address[1]}"
    def put_bytes(self, storage_path: str, raw: bytes, *, override_etag: str | None = None, owner_pubkey: str | None = None) -> int:
        etag = override_etag if override_etag is not None else quoted_blake3_etag(raw); uri = f"pubky://{owner_pubkey or self.owner_z32}{storage_path}"
        with self._lock:
            self._cursor += 1; self._store[storage_path] = (raw, etag); self._events.append((self._cursor, "PUT", uri, etag)); return self._cursor
    def stop(self) -> None: self._srv.shutdown(); self._srv.server_close(); self._thread.join(timeout=2.0)
def _read_confined_regular_file(root_dir: Path, raw_url_path: str, info_name: str) -> bytes | None:
    prefix, raw_p = f"/{info_name}/", urllib.parse.urlsplit(raw_url_path).path
    if "\x00" in raw_p or "\\" in raw_p or any(s in (".", "..") or any(x in s.lower() for x in ("%2e", "%2f", "%5c")) for s in raw_p.split("/") if s): return None
    dec = urllib.parse.unquote(raw_p)
    if not dec.startswith(prefix) or "\x00" in dec or "\\" in dec: return None
    rel = dec[len(prefix):]; parts = rel.split("/")
    if not rel or rel.startswith("/") or any(not p or p in (".", "..") for p in parts): return None
    rres = root_dir.resolve()
    if not (rres / Path(*parts)).resolve().is_relative_to(rres): return None
    df, ff, dfd = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), -1
    try:
        dfd = os.open(rres, df)
        for seg in parts[:-1]: nxt = os.open(seg, df, dir_fd=dfd); os.close(dfd); dfd = nxt
        fd = os.open(parts[-1], ff, dir_fd=dfd)
        try:
            with os.fdopen(fd, "rb") as fh:
                st = os.fstat(fh.fileno()); return fh.read() if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 else None
        except Exception:
            try: os.close(fd)
            except OSError: pass
            return None
    except OSError: return None
    finally:
        if dfd >= 0: os.close(dfd)
def start_tls_bep19_mirror(bundle_dir: Path, info_name_ref: list[str], srv_cert: Path, srv_key: Path, *, static_etag: str | None = None, req_log: list[dict[str, Any]] | None = None) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    lk = threading.Lock()
    def _rec(m: str, p: str, r: str | None, st: int, cr: str | None = None) -> None:
        if req_log is not None:
            with lk: req_log.append({"method": m, "path": p, "range": r, "status": st, "content_range": cr})
    class _H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a: Any) -> None: pass
        def _etag(self, raw: bytes) -> str: return static_etag if static_etag is not None else quoted_blake3_etag(raw)
        def do_HEAD(self) -> None:
            raw = _read_confined_regular_file(bundle_dir, self.path, info_name_ref[0])
            if raw is None: _rec("HEAD", self.path, None, 404); return _send(self, 404, close=True)
            _rec("HEAD", self.path, None, 200); _send(self, 200, b"", {"Accept-Ranges": "bytes", "Content-Length": str(len(raw)), "ETag": self._etag(raw)}, close=True)
        def do_GET(self) -> None:
            raw, rng = _read_confined_regular_file(bundle_dir, self.path, info_name_ref[0]), self.headers.get("Range")
            if raw is None: _rec("GET", self.path, rng, 404); return _send(self, 404, close=True)
            hdrs = {"Accept-Ranges": "bytes", "ETag": self._etag(raw)}
            if rng and rng.startswith("bytes="):
                ss, es = rng[6:].split("-", 1); s, e = int(ss), min(int(es) if es else len(raw) - 1, len(raw) - 1)
                if s < 0 or e < s or s >= len(raw): _rec("GET", self.path, rng, 416); return _send(self, 416, close=True)
                cr = f"bytes {s}-{e}/{len(raw)}"; _rec("GET", self.path, rng, 206, cr); hdrs["Content-Range"] = cr
                return _send(self, 206, raw[s : e + 1], hdrs, close=True)
            _rec("GET", self.path, rng, 200); _send(self, 200, raw, hdrs, close=True)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    return srv, _wrap_tls(srv, srv_cert, srv_key), f"https://127.0.0.1:{srv.server_address[1]}/"
def _bep52_meta(manifest: dict[str, Any]) -> tuple[bytes, int, list[dict[str, Any]]]:
    bt = next(l for l in manifest["bundle_locators"] if l["scheme"] == "btih-v2")
    return bytes.fromhex(bt["infohash_v2"])[:20], int(bt["piece_length"]), sorted(manifest["files"], key=lambda e: tuple(p.encode("utf-8") for p in e["relative_path"].split("/")))
def start_bep52_seeder(bundle_dir: Path, manifest: dict[str, Any], *, tamper_first_byte: bool = False) -> tuple[socket.socket, threading.Event, threading.Thread, int]:
    ih_trunc, plen, ordered = _bep52_meta(manifest); fcache = {f["relative_path"]: (bundle_dir / f["relative_path"]).read_bytes() for f in ordered}; pmap: dict[int, tuple[str, int]] = {}; pcur = 0
    for f in ordered:
        np = (int(f["byte_length"]) + plen - 1) // plen
        for k in range(np): pmap[pcur + k] = (f["relative_path"], k * plen)
        pcur += np
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0)); srv.listen(8); srv.settimeout(0.1); stop = threading.Event()
    def _serve(conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5.0); hs = _rx_exact(conn, 68)
            if len(hs) != 68 or hs[:20] != b"\x13BitTorrent protocol" or (hs[27] & 0x10) == 0 or hs[28:48] != ih_trunc: return
            conn.sendall(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x14" + ih_trunc + b"-LT20A0-123456789012" + struct.pack(">IBIB", 1, 14, 1, 1))
            while not stop.is_set():
                if len(lb := _rx_exact(conn, 4)) != 4: break
                if (ln := struct.unpack(">I", lb)[0]) == 0: continue
                if ln > MAX_BT_FRAME_BYTES or len(body := _rx_exact(conn, ln)) != ln: break
                if body[0] in (0, 1, 2, 3, 4, 5, 8, 9, 13, 14, 15, 16, 17, 20): continue
                if body[0] != 6 or len(body) != 13: break
                idx, begin, rlen = struct.unpack(">III", body[1:13]); ent = pmap.get(idx)
                if ent is None or rlen == 0 or rlen > MAX_BT_BLOCK_BYTES or begin >= plen: break
                data = fcache[ent[0]]; start = ent[1] + begin
                if start >= len(data): break
                blk = bytearray(data[start : min(start + rlen, ent[1] + plen, len(data))])
                if tamper_first_byte and idx == 0 and begin == 0 and blk: blk[0] ^= 0xFF
                conn.sendall(struct.pack(">IBII", 9 + len(blk), 7, idx, begin) + bytes(blk))
    def _loop() -> None:
        while not stop.is_set():
            try: conn, _ = srv.accept()
            except (socket.timeout, OSError): continue
            threading.Thread(target=_serve, args=(conn,), daemon=True).start()
    th = threading.Thread(target=_loop, daemon=True); th.start(); return srv, stop, th, srv.getsockname()[1]
def download_bep52_bundle(peer_addr: str, manifest: dict[str, Any], out_dir: Path, *, timeout_sec: float = 5.0) -> int:
    ih, plen, ordered = _bep52_meta(manifest); host, port_s = peer_addr.rsplit(":", 1); total = pidx = 0
    with socket.create_connection((host, int(port_s)), timeout=timeout_sec) as c:
        c.settimeout(timeout_sec); c.sendall(b"\x13BitTorrent protocol\x00\x00\x00\x00\x00\x10\x00\x10" + ih + b"-CK0100-3partyclient")
        phs = _rx_exact(c, 68, strict=True)
        if phs[:20] != b"\x13BitTorrent protocol" or (phs[27] & 0x10) == 0 or phs[28:48] != ih: raise RuntimeError("bad BEP 52 handshake")
        c.sendall(struct.pack(">IB", 1, 2))
        while not ((ln := struct.unpack(">I", _rx_exact(c, 4, strict=True))[0]) and _rx_exact(c, ln, strict=True)[0] == 1): pass
        for f in ordered:
            tot, data = int(f["byte_length"]), bytearray()
            for k in range((tot + plen - 1) // plen):
                pb, off = min(plen, tot - k * plen), 0
                while off < pb:
                    blk = min(16_384, pb - off); c.sendall(struct.pack(">IBIII", 13, 6, pidx, off, blk))
                    body = _rx_exact(c, struct.unpack(">I", _rx_exact(c, 4, strict=True))[0], strict=True)
                    if len(body) < 9 or body[0] != 7: raise RuntimeError("expected BEP 52 Piece")
                    data.extend(body[9:]); off += blk
                pidx += 1
            dst = out_dir / f["relative_path"]; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(bytes(data)); total += len(data)
    return total
def optional_external_homeserver_urls() -> tuple[str | None, str | None]:
    return os.environ.get("CK_3PARTY_HOMESERVER_1_URL"), os.environ.get("CK_3PARTY_HOMESERVER_2_URL")
