#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Cold-boot smoke check for ck-verifier: /proc/net loopback-only 5432/6288, stdin curl /info, z32 check.
set -eu

TESTNET_DIR="${CK_TESTNET_DIR:-/var/lib/pubky-testnet}"
ADMIN_TOKEN_FILE="${CK_ADMIN_PASSWORD_FILE:-${TESTNET_DIR}/admin.token}"
PGRUN="${CK_PGRUN:-/run/postgresql}"
PG_PORT="${CK_PG_PORT:-5432}"
EXPECTED_PUBKEY="${CK_TESTNET_PUBKEY:-8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo}"

test -S "${PGRUN}/.s.PGSQL.${PG_PORT}" || { echo "FAIL: missing PostgreSQL Unix socket" >&2; exit 1; }
test -r "${ADMIN_TOKEN_FILE}" || { echo "FAIL: missing CSPRNG admin token file" >&2; exit 1; }
VERDICT_DIR="${CK_VERDICT_DIR:-/run/ck-verdict}"
[ -d "${VERDICT_DIR}" ] && [ ! -L "${VERDICT_DIR}" ] && [ -w "${VERDICT_DIR}" ] || { echo "FAIL: ${VERDICT_DIR} is not writable by UID 1001" >&2; exit 1; }
VERDICT_KEY_FILE="${CK_VERDICT_KEY_FILE:-/run/ck-verdict-key/verdict.key}"
[ -f "${VERDICT_KEY_FILE}" ] && [ ! -L "${VERDICT_KEY_FILE}" ] && [ -r "${VERDICT_KEY_FILE}" ] || { echo "FAIL: verdict key file ${VERDICT_KEY_FILE} unreadable or unsafe for UID 1001" >&2; exit 1; }

python3 - "${PG_PORT}" "${CK_DHT_BOOTSTRAP##*:}" "${CK_PKARR_RELAY_PORT:-15411}" "${CK_HTTP_RELAY_PORT:-15412}" "${CK_HOMESERVER_HTTP_PORT:-6286}" "${CK_HOMESERVER_HTTPS_PORT:-6287}" "${EXPECTED_PUBKEY}" <<'PY'
import http.client, re, socket, sys, time
from pathlib import Path

pg_p, dht_p, pk_p, hr_p, hs_h, hs_s = (int(x) for x in sys.argv[1:7])
exp_pk = sys.argv[7]
if not re.fullmatch(r"[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]", exp_pk):
    raise SystemExit(f"FAIL: invalid EXPECTED_PUBKEY format: {exp_pk!r}")
for port in (pg_p, pk_p, hr_p, hs_h, hs_s, 6288):
    for _ in range(40):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5): break
        except OSError: time.sleep(0.25)
    else: raise SystemExit(f"FAIL: TCP 127.0.0.1:{port} not ready")

def _proc(path: str, st: str | None) -> list[tuple[str, int]]:
    p = Path(path)
    if not p.exists(): return []
    return [(c[1].split(":")[0].upper(), int(c[1].split(":")[1], 16)) for ln in p.read_text().splitlines()[1:] if len(c := ln.split()) >= 4 and (st is None or c[3] == st)]

if not any(p == dht_p and a == "0100007F" for a, p in _proc("/proc/net/udp", None)):
    raise SystemExit(f"FAIL: DHT UDP 127.0.0.1:{dht_p} not bound")
t4, t6 = _proc("/proc/net/tcp", "0A"), _proc("/proc/net/tcp6", "0A")
for fp in (pg_p, 6288):
    if any(p == fp and a != "0100007F" for a, p in t4) or any(p == fp for _, p in t6):
        raise SystemExit(f"FAIL: port {fp} bound outside 127.0.0.1")

pkarr_url = f"http://127.0.0.1:{pk_p}/{exp_pk}"
for _ in range(40):
    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", pk_p, timeout=1.0)
        conn.request("GET", f"/{exp_pk}", headers={"Host": f"127.0.0.1:{pk_p}", "Connection": "close"})
        resp = conn.getresponse()
        body = resp.read(1)
        if resp.status == 200 and body:
            break
    except (OSError, http.client.HTTPException):
        pass
    finally:
        if conn is not None:
            conn.close()
    time.sleep(0.25)
else:
    raise SystemExit(f"FAIL: PKARR relay {pkarr_url} did not return HTTP 200")
PY

ADMIN_PASS="$(cat "${ADMIN_TOKEN_FILE}")"
INFO_JSON="$(printf 'header = "X-Admin-Password: %s"\nurl = "http://127.0.0.1:6288/info"\n' "${ADMIN_PASS}" | curl -fsS --max-time 3 --config -)"
curl -fsS --max-time 3 "http://127.0.0.1:${CK_HOMESERVER_HTTP_PORT:-6286}/" >/dev/null
node -e 'const [pk, info] = process.argv.slice(1); if (!/^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$/.test(pk) || !info.trim()) process.exit(1);' "${EXPECTED_PUBKEY}" "${INFO_JSON}"
echo "PASS: ck-verifier smoke check verified (pubkey=${EXPECTED_PUBKEY}, admin=127.0.0.1:6288 isolated)"
