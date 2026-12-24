#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Rootless --read-only entrypoint for ck-verifier (unified UID 1001, PostgreSQL 18 + pubky-testnet v0.20.0).
set -eu

[ "$(id -u)" -eq 1001 ] || { echo "FATAL: ck-verifier must run as UID 1001" >&2; exit 64; }
PGDATA="${CK_PGDATA:-/var/lib/ck-pgdata}"
PGRUN="${CK_PGRUN:-/run/postgresql}"
PG_USER="${CK_PG_USER:-ck_verifier}"
TESTNET_DIR="${CK_TESTNET_DIR:-/var/lib/pubky-testnet}"
ORACLE_DIR="${CK_ORACLE_DIR:-/opt/ck/oracle}"
ORACLE_MANIFEST="${CK_ORACLE_MANIFEST:-/opt/ck/oracle.sha256.json}"
VERDICT_DIR="${CK_VERDICT_DIR:-/run/ck-verdict}"
PG_PORT="${CK_PG_PORT:-5432}"

[ "${CK_ADMIN_BIND:-127.0.0.1:6288}" = "127.0.0.1:6288" ] || { echo "FATAL: CK_ADMIN_BIND must be 127.0.0.1:6288" >&2; exit 64; }
[ -r "${ORACLE_MANIFEST}" ] || { echo "FATAL: missing oracle manifest ${ORACLE_MANIFEST}" >&2; exit 65; }
[ -d "${VERDICT_DIR}" ] && [ ! -L "${VERDICT_DIR}" ] && [ -w "${VERDICT_DIR}" ] || { echo "FATAL: ${VERDICT_DIR} must be a writable non-symlink directory for UID 1001" >&2; exit 64; }
VERDICT_KEY_FILE="${CK_VERDICT_KEY_FILE:-/run/ck-verdict-key/verdict.key}"
[ -f "${VERDICT_KEY_FILE}" ] && [ ! -L "${VERDICT_KEY_FILE}" ] && [ -r "${VERDICT_KEY_FILE}" ] || { echo "FATAL: verdict key file ${VERDICT_KEY_FILE} unreadable or unsafe for UID 1001" >&2; exit 65; }

# Fail-closed TOCTOU-free SHA-256 + mandatory BLAKE3 verification over /opt/ck/oracle.
python3 - "${ORACLE_DIR}" "${ORACLE_MANIFEST}" <<'PY'
import hashlib, json, os, stat, sys
from pathlib import Path
import blake3

odir = Path(sys.argv[1]).resolve()
fl = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
def _read_reg(p: Path) -> bytes:
    fd = os.open(p, fl)
    try: fh = os.fdopen(fd, "rb")
    except Exception: os.close(fd); raise
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise SystemExit(f"oracle_tamper: non-regular or hardlinked {p}")
        return fh.read()

expected = json.loads(_read_reg(Path(sys.argv[2])).decode("utf-8")).get("files")
if not isinstance(expected, dict) or not expected:
    raise SystemExit("oracle_tamper: empty manifest")
actual = {}
for dp, dns, fns in os.walk(odir, followlinks=False):
    dns.sort()
    if any((Path(dp) / d).is_symlink() for d in dns):
        raise SystemExit("oracle_tamper: symlink dir")
    for fn in sorted(fns):
        fp = Path(dp) / fn
        raw = _read_reg(fp)
        actual[fp.relative_to(odir).as_posix()] = {"sha256": hashlib.sha256(raw).hexdigest(), "blake3": blake3.blake3(raw).hexdigest()}
if set(actual) != set(expected) or any(actual[k] != {"sha256": expected[k].get("sha256"), "blake3": expected[k].get("blake3")} for k in expected):
    raise SystemExit("oracle_tamper: digest or file-set mismatch")
PY

PG_PASS="$(openssl rand -hex 32)"
ADMIN_PASS="$(openssl rand -hex 32)"
export CK_ADMIN_PASSWORD_FILE="${TESTNET_DIR}/admin.token"
umask 077
printf '%s' "${ADMIN_PASS}" > "${CK_ADMIN_PASSWORD_FILE}"
chmod 0600 "${CK_ADMIN_PASSWORD_FILE}"

# Initialize PostgreSQL 18 directly under UID 1001 (peer + scram-sha-256, numeric 127.0.0.1, zero trust).
if [ ! -f "${PGDATA}/PG_VERSION" ]; then
  PW_FILE="${TESTNET_DIR}/pg.pw"
  printf '%s' "${PG_PASS}" > "${PW_FILE}"; chmod 0600 "${PW_FILE}"
  initdb -D "${PGDATA}" -U "${PG_USER}" --auth-local=peer --auth-host=scram-sha-256 --pwfile="${PW_FILE}" >/dev/null
  rm -f "${PW_FILE}"
  printf 'local all %s peer\nhost all all 127.0.0.1/32 scram-sha-256\n' "${PG_USER}" > "${PGDATA}/pg_hba.conf"
  chmod 0600 "${PGDATA}/pg_hba.conf"
  printf "listen_addresses = '127.0.0.1'\nport = %s\nunix_socket_directories = '%s'\npassword_encryption = 'scram-sha-256'\nssl = off\nio_method = 'sync'\n" "${PG_PORT}" "${PGRUN}" >> "${PGDATA}/postgresql.conf"
fi

pg_ctl -D "${PGDATA}" -l "${TESTNET_DIR}/postgres.log" -o "-c io_method=sync" -w start >/dev/null
PGPASSWORD="${PG_PASS}" createdb -h 127.0.0.1 -p "${PG_PORT}" -U "${PG_USER}" pubky_testnet 2>/dev/null || true

HOMESERVER_TOML="${TESTNET_DIR}/homeserver.toml"
PERSIST_DIR="${TESTNET_DIR}/persist"
mkdir -p "${PERSIST_DIR}"
chmod 0700 "${PERSIST_DIR}"
rm -f "${PERSIST_DIR}/config.toml"
cat > "${HOMESERVER_TOML}" <<EOF
[general]
signup_mode = "open"

[admin]
enabled = true
listen_socket = "127.0.0.1:6288"
admin_password = "${ADMIN_PASS}"

[metrics]
enabled = false
listen_socket = "127.0.0.1:6289"

[pkdns]
icann_domain = "localhost"
EOF
chmod 0600 "${HOMESERVER_TOML}"

export PUBKY_TESTNET_DATABASE_URL="postgres://${PG_USER}:${PG_PASS}@127.0.0.1:${PG_PORT}/pubky_testnet"

cleanup() {
  [ -n "${TESTNET_PID:-}" ] && { kill "${TESTNET_PID}" 2>/dev/null || true; wait "${TESTNET_PID}" 2>/dev/null || true; }
  pg_ctl -D "${PGDATA}" -m fast stop >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

/usr/local/bin/pubky-testnet --homeserver-config "${HOMESERVER_TOML}" persist "${PERSIST_DIR}" >"${TESTNET_DIR}/pubky-testnet.log" 2>&1 &
TESTNET_PID=$!
/usr/local/bin/ck-verifier-smoke-check.sh
[ "$#" -gt 0 ] && exec "$@"
wait "${TESTNET_PID}"
