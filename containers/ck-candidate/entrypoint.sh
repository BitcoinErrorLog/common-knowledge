#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Unprivileged entrypoint for ck-candidate (UID 65532): enforces :ro oracle/patch/SDKs,
# bridge isolation against verifier 5432/6288, and evaluator-owned /opt/ck/oracle commands only.
set -eu

[ "$(id -u)" -eq 65532 ] || { echo "FATAL: ck-candidate must run as UID 65532" >&2; exit 64; }
[ -z "${CK_VERDICT_KEY_FILE:-}" ] || { echo "FATAL: ck-candidate must never receive CK_VERDICT_KEY_FILE" >&2; exit 64; }
[ ! -e /run/ck-verdict ] && [ ! -e /run/ck-verdict-key ] || { echo "FATAL: ck-candidate must never mount /run/ck-verdict" >&2; exit 64; }
for ro_dir in "${CK_ORACLE_DIR:-/opt/ck/oracle}" /workspace/patch /opt/ck/node_modules /opt/ck/cargo-cache; do
  [ -d "${ro_dir}" ] && [ -w "${ro_dir}" ] && { echo "FATAL: ${ro_dir} must be read-only" >&2; exit 64; }
done

if [ -n "${CK_VERIFIER_HOST:-}" ]; then
  python3 - "${CK_VERIFIER_HOST}" <<'PY'
import socket, sys
for port in (5432, 6288):
    try:
        with socket.create_connection((sys.argv[1], port), timeout=1.0):
            raise SystemExit(f"FATAL: bridge isolation breach: {sys.argv[1]}:{port} reachable")
    except OSError:
        pass
PY
fi

[ "$#" -ge 2 ] || { echo "FATAL: ck-candidate requires an evaluator-owned /opt/ck/oracle command" >&2; exit 64; }
case "$1" in
  node|python3)
    case "$2" in
      *..*) echo "FATAL: path traversal disallowed in oracle target" >&2; exit 64 ;;
      /opt/ck/oracle/*) ;;
      *) echo "FATAL: command target must reside under /opt/ck/oracle/" >&2; exit 64 ;;
    esac
    ;;
  cargo)
    printf '%s\n' "$@" | grep -q '\.\.' && { echo "FATAL: path traversal disallowed" >&2; exit 64; }
    printf '%s\n' "$@" | grep -q -- '--offline' || { echo "FATAL: cargo must run --offline" >&2; exit 64; }
    printf '%s\n' "$@" | grep -q '/opt/ck/oracle/' || { echo "FATAL: cargo manifest must reside under /opt/ck/oracle/" >&2; exit 64; }
    ;;
  *) echo "FATAL: disallowed candidate runner $1" >&2; exit 64 ;;
esac
exec "$@"
