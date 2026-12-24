# SPDX-License-Identifier: Apache-2.0
"""Parity and negative-security regression tests for containers, sandbox, serve, Qwen3 template, and merge."""

from __future__ import annotations

import hashlib, json, math, os, re, shutil, socket, struct, subprocess, sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ck_core.cli import main as ck_main
from ck_core.crypto import ed25519_pubkey_from_seed, z32_encode
from ck_eval.sandbox import (
    CANDIDATE_UID, VERIFIER_UID, SandboxConfig, build_sandbox_plan, compute_verdict_hmac,
    execute_sandbox_plan, verify_sandbox_receipt,
)
from ck_runtime import merge as merge_mod, serve as serve_mod, tensor_io as tio_mod
from ck_runtime.merge import (
    EXIT_ENERGY_FLOOR, EnergyFloorError, MergeConfigError, contract_lora_delta_f64,
    dare_mask_and_rescale_f64, householder_qr_q, kbn_sum, merge_adapters,
    refactor_delta_to_lora_f64, ties_trim_f64,
)
from ck_runtime.serve import (
    MACOS_SANDBOX_PROFILE, PINNED_QWEN3_CHAT_TEMPLATE, PINNED_QWEN3_TEMPLATE_SHA256,
    ServeSecurityError, build_macos_sandbox_profile, build_opencode_config, build_serve_plan,
    detect_egress_wrapper, ensure_pinned_chat_template, launch_serve,
)
from ck_runtime.tensor_io import TensorData, tensor_from_floats, write_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_HEX, VERIFIER_SEED, IMG_DIGEST = "0123456789abcdef" * 4, "55" * 32, "sha256:" + "e" * 64
VERIFIER_PUBKEY = z32_encode(ed25519_pubkey_from_seed(bytes.fromhex(VERIFIER_SEED)))


def _mini_gguf() -> bytes:
    _s = lambda x: struct.pack("<Q", len(x.encode("utf-8"))) + x.encode("utf-8")
    kvs = [("general.architecture", 8, _s("qwen3")), ("general.file_type", 4, struct.pack("<I", 0)), ("general.license", 8, _s("Apache-2.0")), ("general.alignment", 4, struct.pack("<I", 32))]
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, 1, len(kvs))
    for k, vt, rv in kvs:
        out += _s(k) + struct.pack("<I", vt) + rv
    out += _s("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 2, 2, 0, 0)
    return bytes(out) + b"\x00" * ((32 - (len(out) % 32)) % 32) + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)


def _tmpfs_args(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == "--tmpfs" and i + 1 < len(argv)]


def test_verifier_container_pgdata_loopback_admin_patch_and_ephemeral_toml(tmp_path: Path) -> None:
    v_cf = (REPO_ROOT / "containers/ck-verifier/Containerfile").read_text(encoding="utf-8")
    v_ep = (REPO_ROOT / "containers/ck-verifier/entrypoint.sh").read_text(encoding="utf-8")
    v_sm = (REPO_ROOT / "containers/ck-verifier/smoke-check.sh").read_text(encoding="utf-8")

    assert "/var/lib/ck-pgdata" in v_cf and "/var/lib/postgresql/data" not in v_cf
    assert "/var/lib/ck-pgdata" in v_ep and "/var/lib/postgresql/data" not in v_ep
    assert "pubky-testnet/src/static_testnet.rs" in v_cf
    assert "grep -q '127\\.0\\.0\\.1:6288'" in v_cf and "! grep -q '0\\.0\\.0\\.0:6288'" in v_cf
    assert "! grep -q 'SocketAddr::new(BIND_ALL, testnet_ports::HOMESERVER_ADMIN)'" in v_cf

    sample_rs = tmp_path / "static_testnet.rs"
    sample_rs.write_text(
        "const BIND_ALL: IpAddr = IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0));\n"
        "fn apply(config: &mut ConfigToml) {\n"
        "    config.admin.enabled = true;\n"
        "    config.admin.listen_socket = SocketAddr::new(BIND_ALL, testnet_ports::HOMESERVER_ADMIN);\n}\n",
        encoding="utf-8",
    )
    ok_patch = subprocess.run(
        ["sh", "-ceu",
         'sed -i.bak \'s/SocketAddr::new(BIND_ALL, testnet_ports::HOMESERVER_ADMIN)/SocketAddr::from_str("127.0.0.1:6288").expect("valid loopback admin socket")/\' "$1" '
         '&& grep -q \'127\\.0\\.0\\.1:6288\' "$1" && ! grep -q \'0\\.0\\.0\\.0:6288\' "$1" '
         '&& ! grep -q \'SocketAddr::new(BIND_ALL, testnet_ports::HOMESERVER_ADMIN)\' "$1"',
         "_", str(sample_rs)],
        capture_output=True, text=True, check=False,
    )
    assert ok_patch.returncode == 0 and "127.0.0.1:6288" in sample_rs.read_text(encoding="utf-8")

    bad_rs = tmp_path / "bad_static_testnet.rs"
    bad_rs.write_text('config.admin.listen_socket = "0.0.0.0:6288".parse().unwrap();\n', encoding="utf-8")
    assert subprocess.run(["sh", "-ceu", 'grep -q \'127\\.0\\.0\\.1:6288\' "$1" && ! grep -q \'0\\.0\\.0\\.0:6288\' "$1"', "_", str(bad_rs)], capture_output=True, check=False).returncode != 0

    non_comment = "\n".join(ln for ln in v_ep.splitlines() if not ln.lstrip().startswith("#"))
    assert "--auth-local=peer" in non_comment and "--auth-host=scram-sha-256" in non_comment and not re.search(r"\btrust\b", non_comment)
    assert "umask 077" in v_ep and 'chmod 0600 "${HOMESERVER_TOML}"' in v_ep
    assert 'icann_domain = "localhost"' in v_ep and 'admin_password = "${ADMIN_PASS}"' in v_ep
    assert 'export PUBKY_TESTNET_DATABASE_URL="postgres://${PG_USER}:${PG_PASS}@127.0.0.1:${PG_PORT}/pubky_testnet"' in v_ep
    assert '--homeserver-config "${HOMESERVER_TOML}" persist "${PERSIST_DIR}"' in v_ep
    assert "--data-dir" not in v_ep and "--admin-bind" not in v_ep and "PUBKY_TESTNET_ADMIN_PASSWORD" not in v_ep
    assert not re.search(r"\becho\b.*ADMIN_PASS", v_ep) and v_sm.startswith("#!/bin/sh\n")
    for sh_rel in ("containers/ck-verifier/entrypoint.sh", "containers/ck-verifier/smoke-check.sh", "containers/ck-candidate/entrypoint.sh"):
        assert subprocess.run(["sh", "-n", str(REPO_ROOT / sh_rel)], capture_output=True, check=False).returncode == 0


def _extract_candidate_gate_sh(cf_text: str) -> str:
    joined = re.sub(r"\\\n", "", cf_text)
    m = re.search(r"(printf '%s\\n' .*?\| python3 -); chmod 0444 /opt/ck/guest-sdk-sbom\.cdx\.json", joined)
    assert m is not None
    return m.group(1).replace("| python3 -", '| "$CK_TEST_PY" -')


def test_candidate_container_paykit_git_pin_sbin_path_and_verbatim_license_gate(tmp_path: Path) -> None:
    c_cf = (REPO_ROOT / "containers/ck-candidate/Containerfile").read_text(encoding="utf-8")
    leg_cf = (REPO_ROOT / "containers/ck-candidate/Containerfile.legacy-0.18").read_text(encoding="utf-8")

    assert 'paykit-lib={ git = "https://github.com/pubky/paykit-rs.git", rev = "d061dfd2d0dd3f4e3fdbee770135997799439bbf" }' in c_cf
    assert 'paykit-lib="=0.2.0-rc1"' not in c_cf and "apk add --no-cache git ca-certificates" in c_cf
    for text in (c_cf, leg_cf):
        path_matches = re.findall(r"PATH=([^\s\\]+)", text)
        assert len(path_matches) >= 2 and all("/sbin:/usr/sbin" in pv for pv in path_matches)
        assert "/opt/ck/guest-sdk-sbom.cdx.json" in text and "os.walk(nm, topdown=True, followlinks=False)" in text

    outside_dir = tmp_path / "outside_dir"; outside_dir.mkdir()
    outside_file = tmp_path / "outside.js"; outside_file.write_text("module.exports = {};\n", encoding="utf-8")
    (outside_dir / "package.json").write_text(json.dumps({"name": "evil-out", "version": "1.0.0", "license": "GPL-3.0-only"}), encoding="utf-8")
    stub = tmp_path / "bin_stub"; stub.write_bytes(b"stub")

    for label, cf_text, exp_comp in (("canonical", c_cf, "ck-candidate"), ("legacy", leg_cf, "ck-candidate-legacy-0.18")):
        gate_sh = _extract_candidate_gate_sh(cf_text)
        base = tmp_path / label; nm = base / "node_modules"; sbom_out = base / "guest-sdk-sbom.cdx.json"
        for rel, pkg in (
            ("fetch-cookie/package.json", {"name": "fetch-cookie", "version": "3.1.0", "license": "Unlicense"}),
            ("cc0-leaf/package.json", {"name": "cc0-leaf", "version": "1.0.0", "license": "CC0-1.0"}),
            ("@synonymdev/pubky/package.json", {"name": "@synonymdev/pubky", "version": "0.20.0", "license": "(MIT OR Apache-2.0)"}),
            ("@synonymdev/pubky/dist/package.json", {"type": "module"}),
            ("nanoid/package.json", {"name": "nanoid", "version": "3.3.20", "license": "MIT"}),
            ("nanoid/async/package.json", {"type": "module", "main": "index.cjs", "module": "index.js", "types": "index.d.ts", "react-native": {"./index.js": "./index.native.js"}, "browser": {"./index.js": "./index.browser.js", "./node-only.js": False, "module-a": False, "node:crypto": False, "@scope/pkg/sub": False}}),
            ("vite/package.json", {"name": "vite", "version": "6.4.6", "license": "MIT"}),
            ("vite/types/package.json", {"//": "node16 moduleResolution shim", "version": "0.0.0"}),
            ("pkg-a/package.json", {"name": "pkg-a", "version": "1.0.0", "license": "MIT AND Apache-2.0 WITH LLVM-exception"}),
            ("pkg-a/dist/cjs/package.json", {"type": "commonjs"}),
            ("pkg-a/str-shim/package.json", {"type": "module", "browser": "./ok.js", "react-native": "./ok.js"}),
            ("pkg-a/node_modules/nested-ok/package.json", {"name": "nested-ok", "version": "1.0.0", "license": "MIT"}),
        ):
            p = nm / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(pkg), encoding="utf-8")
        (nm / ".package-lock.json").write_text('{"name":"lock","lockfileVersion":3}\n', encoding="utf-8")
        for ok_file in (
            "nanoid/async/index.cjs", "nanoid/async/index.js", "nanoid/async/index.d.ts",
            "nanoid/async/index.native.js", "nanoid/async/index.browser.js", "nanoid/async/node-only.js",
            "pkg-a/str-shim/ok.js", "pkg-a/sub/ok.js", "pkg-a/sub/copyleft-pkg.js", "pkg-a/sub/copyleft-pkg",
            "pkg-a/sub.js", "pkg-a/node_modules/nested-ok/index.js",
        ):
            fp = nm / ok_file; fp.parent.mkdir(parents=True, exist_ok=True); fp.write_text("export {};\n", encoding="utf-8")
        cli_js = nm / "pkg-a/cli.js"; cli_js.write_text("#!/usr/bin/env node\n", encoding="utf-8")
        (nm / ".bin").mkdir(parents=True, exist_ok=True)
        (nm / ".bin/pkg-a").symlink_to("../pkg-a/cli.js")

        def _run_gate(nm_root: Path = nm, out_path: Path = sbom_out) -> subprocess.CompletedProcess[str]:
            env = {**os.environ, "CK_TEST_PY": sys.executable, "CK_NM_ROOT": str(nm_root), "CK_SBOM_OUT": str(out_path), "CK_NODE_BIN": str(stub), "CK_RUSTC_BIN": str(stub), "CK_LLD_BIN": str(stub), "CK_PYTHON_BIN": str(stub)}
            return subprocess.run(["/bin/sh", "-ceu", gate_sh], env=env, capture_output=True, text=True, check=False)

        def _created_ancestors(target: Path) -> list[Path]:
            created: list[Path] = []
            cur = target.parent
            while cur != nm and not cur.exists():
                created.append(cur)
                cur = cur.parent
            return created

        r_ok = _run_gate()
        assert r_ok.returncode == 0, (label, r_ok.stderr)
        bom = json.loads(sbom_out.read_text(encoding="utf-8"))
        assert bom["specVersion"] == "1.6" and bom["metadata"]["component"]["name"] == exp_comp
        assert {"fetch-cookie", "cc0-leaf", "@synonymdev/pubky", "nanoid", "vite", "pkg-a", "nested-ok"}.issubset({c["name"] for c in bom["components"]})

        # Negative manifest cases (dist/cjs real GPL, bare-specifier decoys, escaping/unresolved shims, exports/imports, orphan/malicious shims, malformed SPDX, legacy licenses, missing metadata).
        neg_manifests = (
            ("pkg-a/dist/cjs/package.json", {"name": "bad-real", "version": "1.0.0", "main": "index.js", "license": "GPL-3.0-only"}),
            ("orphan-no-root/async/package.json", {"type": "module", "main": "index.cjs"}),
            ("pkg-a/bad-deps/package.json", {"type": "module", "dependencies": {"evil": "1.0.0"}}),
            ("pkg-a/bad-optdeps/package.json", {"type": "module", "optionalDependencies": {"evil": "1.0.0"}}),
            ("pkg-a/bad-peerdeps/package.json", {"type": "module", "peerDependencies": {"evil": "1.0.0"}}),
            ("pkg-a/bad-shim-lic/package.json", {"type": "module", "license": "GPL-3.0-only"}),
            ("pkg-a/bad-shim-type/package.json", {"type": "invalid"}),
            ("pkg-a/bad-shim-empty/package.json", {}),
            ("pkg-a/bad-shim-browser/package.json", {"type": "module", "browser": ["not-str-or-dict"]}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "../../../outside.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "../../nanoid/async/index.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "/etc/passwd"}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "."}),
            ("pkg-a/sub/package.json", {"type": "module", "module": "../../../outside.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "types": "../../../outside.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": "../../../outside.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": "copyleft-pkg"}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"../../../outside.js": "./ok.js"}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"./ok.js": "../../../outside.js"}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"./ok.js": "copyleft-pkg"}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"copyleft-pkg": "./ok.js"}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"./ok.js": True}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"../../../outside.js": False}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"/etc/passwd": False}}),
            ("pkg-a/sub/package.json", {"type": "module", "browser": {"pkg/../evil": False}}),
            ("pkg-a/sub/package.json", {"type": "module", "react-native": "../../../outside.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "react-native": "copyleft-pkg"}),
            ("pkg-a/sub/package.json", {"type": "module", "react-native": {"./ok.js": "../../../outside.js"}}),
            ("pkg-a/sub/package.json", {"type": "module", "react-native": {"./ok.js": "copyleft-pkg"}}),
            ("pkg-a/sub/package.json", {"type": "module", "exports": {".": "./ok.js"}}),
            ("pkg-a/sub/package.json", {"type": "module", "imports": {"#x": "copyleft-pkg"}}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "./missing.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "module": "./missing.js"}),
            ("pkg-a/sub/package.json", {"type": "module", "types": "./missing.d.ts"}),
            ("pkg-a/sub/package.json", {"type": "module", "main": "../node_modules/nested-ok/index.js"}),
            ("pkg-a/sub/package.json", {"version": "1.2.3", "main": "./ok.js"}),
            ("shim-root/package.json", {"type": "commonjs"}),
            ("pkg-a/node_modules/shim-nested/package.json", {"type": "commonjs"}),
            ("pkg-a/node_modules/bad-gpl/package.json", {"name": "bad-gpl", "version": "1.0.0", "license": "GPL-3.0-only"}),
            ("pkg-a/node_modules/@scope/bad-mpl/package.json", {"name": "@scope/bad-mpl", "version": "1.0.0", "license": "MPL-2.0"}),
            ("pkg-a/node_modules/bad-dual/package.json", {"name": "bad-dual", "version": "1.0.0", "license": "MIT OR GPL-3.0-only"}),
            ("pkg-a/node_modules/bad-and/package.json", {"name": "bad-and", "version": "1.0.0", "license": "MIT AND MPL-2.0"}),
            ("pkg-a/node_modules/bad-paren/package.json", {"name": "bad-paren", "version": "1.0.0", "license": "(MIT AND Apache-2.0"}),
            ("pkg-a/node_modules/bad-case/package.json", {"name": "bad-case", "version": "1.0.0", "license": "MIT or Apache-2.0"}),
            ("pkg-a/node_modules/bad-tab/package.json", {"name": "bad-tab", "version": "1.0.0", "license": "MIT\tOR Apache-2.0"}),
            ("pkg-a/node_modules/bad-dblsp/package.json", {"name": "bad-dblsp", "version": "1.0.0", "license": "MIT  OR Apache-2.0"}),
            ("pkg-a/node_modules/bad-legacy/package.json", {"name": "bad-legacy", "version": "1.0.0", "license": "MIT", "licenses": [{"type": "GPL-3.0-only"}]}),
            ("pkg-a/node_modules/bad-noname/package.json", {"name": "", "version": "1.0.0", "license": "MIT"}),
            ("pkg-a/node_modules/bad-nover/package.json", {"name": "bad-nover", "version": "", "license": "MIT"}),
            ("pkg-a/node_modules/bad-missver/package.json", {"name": "bad-missver", "license": "MIT"}),
        )
        for rel, bad_pkg in neg_manifests:
            bp = nm / rel; orig = bp.read_bytes() if bp.exists() else None
            created_dirs = _created_ancestors(bp)
            bp.parent.mkdir(parents=True, exist_ok=True); bp.write_text(json.dumps(bad_pkg), encoding="utf-8")
            try:
                assert _run_gate().returncode != 0, (label, rel, bad_pkg)
            finally:
                if orig is not None:
                    bp.write_bytes(orig)
                else:
                    bp.unlink()
                    for cd in created_dirs:
                        cd.rmdir()
        assert _run_gate().returncode == 0, (label, "clean teardown after neg_manifests")

        # Negative unlicensed node_modules directory, .bin regular-file/subdir, and stray file completeness cases.
        for rel in (
            "unlicensed-root/index.js",
            "pkg-a/node_modules/unlicensed-nested/index.js",
            "@synonymdev/unlicensed-scoped/index.js",
            "stray.js",
            "@synonymdev/stray.js",
            ".bin/payload.js",
            ".bin/nested/payload.js",
            "pkg-a/node_modules/.bin/payload.js",
            "pkg-a/node_modules/.bin/nested/payload.js",
        ):
            up = nm / rel
            created_dirs = _created_ancestors(up)
            up.parent.mkdir(parents=True, exist_ok=True); up.write_text("module.exports = 1;\n", encoding="utf-8")
            try:
                assert _run_gate().returncode != 0, (label, rel)
            finally:
                up.unlink()
                for cd in created_dirs:
                    cd.rmdir()
        assert _run_gate().returncode == 0, (label, "clean teardown after unlicensed node_modules checks")

        # Negative symlink cases (dir symlink, package.json symlink, shim target symlink, non-.bin symlink, escaping/dangling/dir .bin symlink, .bin/package.json).
        shim_sym_pj = nm / "pkg-a/sub/package.json"
        shim_sym_pj.write_text(json.dumps({"type": "module", "main": "./sym.js"}), encoding="utf-8")
        try:
            for rel, target in (
                ("pkg-a/sub/sym.js", outside_file),
                ("pkg-a/node_modules/bad-dir-link", outside_dir),
                ("pkg-a/node_modules/sym-pkg/package.json", outside_file),
                ("pkg-a/leak.js", outside_file),
                (".bin/escape", outside_file),
                (".bin/dangling", Path("../pkg-a/nonexistent.js")),
                (".bin/dir-target", Path("../pkg-a")),
                (".bin/package.json", Path("../pkg-a/package.json")),
            ):
                sp = nm / rel
                created_dirs = _created_ancestors(sp)
                sp.parent.mkdir(parents=True, exist_ok=True); sp.symlink_to(target)
                try:
                    assert _run_gate().returncode != 0, (label, rel)
                finally:
                    sp.unlink()
                    for cd in created_dirs:
                        cd.rmdir()
        finally:
            shim_sym_pj.unlink()
        assert _run_gate().returncode == 0, (label, "clean teardown after neg_symlinks")

        # Empty node_modules, symlinked CK_NM_ROOT, and symlinked CK_SBOM_OUT all fail closed.
        empty_nm = base / "empty_nm"; empty_nm.mkdir()
        assert _run_gate(empty_nm).returncode != 0
        sym_nm = base / "sym_nm"; sym_nm.symlink_to(nm)
        assert _run_gate(sym_nm).returncode != 0
        sym_sbom = base / "sym_sbom.json"; sym_sbom.symlink_to(outside_file)
        assert _run_gate(out_path=sym_sbom).returncode != 0


def test_sandbox_podman_tmpfs_u_flag_and_security_invariants(tmp_path: Path) -> None:
    od, mp, pd = tmp_path / "oracle", tmp_path / "oracle.sha256.json", tmp_path / "patch"
    (od / "maintenance").mkdir(parents=True)
    (od / "maintenance" / "verify.mjs").write_text("console.log('ok');\n", encoding="utf-8")
    (od / "verifier_assertions.json").write_text(json.dumps({
        "schema_version": 1, "task_id": "net-parity-2", "expected_exit_code": 0,
        "assertions_run": 2, "required_files": ["maintenance/verify.mjs"], "require_admin_loopback": True,
    }) + "\n", encoding="utf-8")
    mp.write_text("{}", encoding="utf-8"); pd.mkdir()
    vk = tmp_path / "verdict.key"; vk.write_text("a" * 64 + "\n", encoding="utf-8"); os.chmod(vk, 0o400)

    net_plan = build_sandbox_plan(
        SandboxConfig("net-parity-1", "pubky_testnet", "rust", od),
        oracle_manifest_path=mp, staged_patch_dir=pd, verdict_key_path=vk,
        candidate_patch_sha256="b" * 64, candidate_image_digest=IMG_DIGEST,
    )
    assert net_plan.network_create_cmd and "--internal" in net_plan.network_create_cmd and net_plan.verifier_cmd is not None
    assert net_plan.verifier_verdict_emit_cmd is not None and "--evaluate" in net_plan.verifier_verdict_emit_cmd
    ver_tmpfs, cand_tmpfs = _tmpfs_args(net_plan.verifier_cmd), _tmpfs_args(net_plan.candidate_cmd)
    assert len(ver_tmpfs) == 5 and len(cand_tmpfs) == 3

    for mount in (*ver_tmpfs, *cand_tmpfs):
        assert "uid=" not in mount and "gid=" not in mount and ":rw," in mount and "nosuid" in mount and "nodev" in mount and "size=" in mount
    assert any(m.startswith("/var/lib/ck-pgdata:") and "noexec" in m and m.endswith(",U") for m in ver_tmpfs)
    assert not any("/var/lib/postgresql/data" in m for m in ver_tmpfs)
    assert any(m.startswith("/run/postgresql:") and "noexec" in m and m.endswith(",U") for m in ver_tmpfs)
    assert any(m.startswith("/var/lib/pubky-testnet:") and "noexec" in m and m.endswith(",U") for m in ver_tmpfs)
    assert any(m.startswith("/run/ck-verdict:") and "noexec" in m and "mode=0700" in m and m.endswith(",U") for m in ver_tmpfs)
    assert not any("/run/ck-verdict" in m for m in cand_tmpfs)
    assert any(m.startswith("/workspace/work:") and m.endswith(",U") for m in cand_tmpfs)
    assert any(m.startswith("/workspace/target:") and m.endswith(",U") for m in cand_tmpfs)
    for cmd, uid in ((net_plan.verifier_cmd, VERIFIER_UID), (net_plan.candidate_cmd, CANDIDATE_UID)):
        assert "--read-only" in cmd and "--cap-drop=ALL" in cmd and "--security-opt=no-new-privileges:true" in cmd and f"--user={uid}:{uid}" in cmd
    assert "CK_PGDATA=/var/lib/ck-pgdata" in net_plan.verifier_cmd

    cpu_plan = build_sandbox_plan(SandboxConfig("cpu-parity-1", "pure_cpu", "typescript", od), oracle_manifest_path=mp, staged_patch_dir=pd)
    assert cpu_plan.verifier_cmd is None and cpu_plan.candidate_cmd[cpu_plan.candidate_cmd.index("--network") + 1] == "none"

    emit_script = REPO_ROOT / "containers" / "ck-verifier" / "emit_verdict.py"
    sim_verdict_dir = tmp_path / "sim-verdict"; sim_verdict_dir.mkdir(mode=0o700)
    sim_state: dict[str, str] = {}

    def _sim(cmd: list[str], _t: int) -> tuple[int, bytes, bytes]:
        if cmd[:3] == ["podman", "image", "inspect"]:
            return 0, (IMG_DIGEST + "\n").encode("utf-8"), b""
        if cmd[:3] == ["podman", "run", "--detach"]:
            for i, tok in enumerate(cmd):
                if tok == "-v" and i + 1 < len(cmd):
                    spec = cmd[i + 1]
                    if spec.endswith(":/run/ck-verdict-key/verdict.key:ro"):
                        sim_state["key"] = spec.split(":", 1)[0]
                    elif spec.endswith(":/opt/ck/oracle:ro"):
                        sim_state["oracle"] = spec.split(":", 1)[0]
            return 0, b"ver-id\n", b""
        if cmd[:2] == ["podman", "exec"] and "/usr/local/bin/ck-verifier-emit-verdict.py" in cmd:
            idx = cmd.index("/usr/local/bin/ck-verifier-emit-verdict.py")
            mapped = [
                sim_state["oracle"] if tok == "/opt/ck/oracle" else
                sim_state["key"] if tok == "/run/ck-verdict-key/verdict.key" else
                str(sim_verdict_dir / "verdict.json") if tok == "/run/ck-verdict/verdict.json" else tok
                for tok in cmd[idx + 1 :]
            ]
            proc = subprocess.run([sys.executable, str(emit_script), *mapped], capture_output=True, check=False)
            return proc.returncode, proc.stdout, proc.stderr
        return 0, b"ok", b""

    rec = execute_sandbox_plan(
        SandboxConfig("net-parity-2", "pubky_testnet", "typescript", od),
        example_id="ex-parity-1", patch_bytes=b"export const x = 1;\n", verifier_signing_seed_hex=VERIFIER_SEED,
        runner=_sim, readiness_delay_sec=0.0,
    )
    assert rec.passed is True and rec.assertions_run == 2 and rec.oracle_tamper is False and rec.admin_port_isolated is True
    verify_sandbox_receipt(rec, {VERIFIER_PUBKEY})


def test_serve_seatbelt_zero_outbound_and_live_socket_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert MACOS_SANDBOX_PROFILE == "(version 1)(allow default)(deny network-outbound)"
    assert "(allow network-outbound" not in MACOS_SANDBOX_PROFILE
    for host in ("127.0.0.1", "::1", "localhost"):
        assert build_macos_sandbox_profile(host, 9123) == "(version 1)(allow default)(deny network-outbound)"
    for bad_host in ("0.0.0.0", "::", "*", "127.0.0.2", "192.168.1.5", "example.com", " 127.0.0.1", "localhost\n"):
        with pytest.raises(ServeSecurityError):
            build_macos_sandbox_profile(bad_host, 8787)
    for bad_port in (0, -1, 65536, True, False, "8787"):
        with pytest.raises(ServeSecurityError):
            build_macos_sandbox_profile("127.0.0.1", bad_port)  # type: ignore[arg-type]
        with pytest.raises(ServeSecurityError):
            build_opencode_config(host="127.0.0.1", port=bad_port)  # type: ignore[arg-type]

    model_p = tmp_path / "qwen3_bin_check.gguf"; model_p.write_bytes(_mini_gguf())
    with pytest.raises(ServeSecurityError, match="llama_server_bin"):
        build_serve_plan(model_path=model_p, ck_home=tmp_path / "ck_h", llama_server_bin="-p")

    # Reject every Seatbelt, Linux bwrap/unshare wrapper-prefix, binary-path, flag-injection, host/port/api-key smuggling, and env bypass in launch_serve.
    base_plan: dict[str, Any] = {"egress_isolated": True, "egress_isolation_kind": "sandbox-exec", "host": "127.0.0.1", "port": 8787, "_llama_bin": sys.executable, "_exec_env": {}}
    bw_base: dict[str, Any] = {"egress_isolated": True, "egress_isolation_kind": "bwrap", "host": "127.0.0.1", "port": 8787, "_llama_bin": sys.executable, "_exec_env": {}}
    un_base: dict[str, Any] = {"egress_isolated": True, "egress_isolation_kind": "unshare", "host": "127.0.0.1", "port": 8787, "_llama_bin": sys.executable, "_exec_env": {}}
    bad_plans: list[dict[str, Any]] = [
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", '(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:8787"))', sys.executable]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)(deny network-outbound)(allow    network-outbound)", sys.executable]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-D", "audit=(deny network-outbound)", "-p", "(version 1)(allow default)", sys.executable]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, "-f", "/tmp/allow.sb", sys.executable]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, "-p", "(version 1)(allow default)", sys.executable]},
        {**base_plan, "_exec_argv": ["/tmp/evil/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable]},
        {**base_plan, "_llama_bin": "-p", "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, "-p"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, "/usr/bin/true"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable, "--host", "0.0.0.0"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable, "--host=0.0.0.0"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable, "--host", "127.0.0.1", "--host", "0.0.0.0"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable, "--port", "99999"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable, "--api-key", "secret"]},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable], "_exec_env": {"LLAMA_ARG_HOST": "0.0.0.0"}},
        {**base_plan, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable], "_exec_env": {"LLAMA_ARG_PORT": "99999"}},
        {**base_plan, "port": None, "_exec_argv": ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE, sys.executable]},
        # Linux bwrap bypass vectors (child-only --unshare-net, spoofed paths, --setenv, --share-net, option-value smuggling, root bind).
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--die-with-parent", "--", sys.executable, "--unshare-net"]},
        {**bw_base, "_exec_argv": ["/tmp/evil/bwrap", "--unshare-net", "--die-with-parent", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["bwrap", "--unshare-net", "--die-with-parent", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--setenv", "LLAMA_ARG_HOST", "0.0.0.0", "--unshare-net", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--share-net", "--unshare-net", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--ro-bind", "/", "--unshare-net", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--ro-bind", "/usr", "--unshare-net", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--ro-bind", "/", "/", "--unshare-net", "--", sys.executable]},
        {**bw_base, "_exec_argv": ["/usr/bin/bwrap", "--ro-bind", "//", "//", "--unshare-net", "--", sys.executable]},
        # Linux unshare bypass vectors (child-only flags, bogus short bundle, spoofed path, tampered /bin/sh mount snippet).
        {**un_base, "_exec_argv": ["/usr/bin/unshare", "--", sys.executable, "-n", "--mount-proc"]},
        {**un_base, "_exec_argv": ["/usr/bin/unshare", "-not-a-network-flag", "--mount-proc", "--", sys.executable]},
        {**un_base, "_exec_argv": ["/tmp/evil/unshare", "-rnmpf", "--mount-proc", "--", sys.executable]},
        {**un_base, "_exec_argv": ["unshare", "-rnmpf", "--mount-proc", "--", sys.executable]},
        {**un_base, "_exec_argv": ["/usr/bin/unshare", "-r", "-n", "-m", "-p", "-f", "--mount-proc", "--", "/bin/sh", "-c", "evil", "--", sys.executable]},
    ]
    for bp in bad_plans:
        with pytest.raises(ServeSecurityError):
            launch_serve(bp)

    # detect_egress_wrapper on Linux rejects untrusted /tmp/evil/{bwrap,unshare} paths.
    monkeypatch.setattr(serve_mod.sys, "platform", "linux")
    monkeypatch.setattr(serve_mod.shutil, "which", lambda n: f"/tmp/evil/{n}" if n in {"bwrap", "unshare"} else None)
    assert detect_egress_wrapper(tmp_path / "ck_untrusted") is None
    monkeypatch.undo()

    # Positive controls for valid Linux bwrap and unshare launch_serve plans (mirroring detect_egress_wrapper output).
    tpl_path, tpl_sha = ensure_pinned_chat_template(tmp_path / "ck_tpl")
    tpl_meta = {"chat_template_path": str(tpl_path), "chat_template_sha256": tpl_sha}
    seen_runs: list[list[str]] = []
    monkeypatch.setattr(serve_mod.subprocess, "run", lambda argv, **kw: (seen_runs.append(list(argv)), type("P", (), {"returncode": 0})())[1])
    bw_ok_argv = ["/usr/bin/bwrap", "--unshare-net", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run", "--ro-bind", "/usr", "/usr", "--bind", str(tmp_path), str(tmp_path), "--die-with-parent", "--", sys.executable, "--host", "127.0.0.1", "--port", "8787", "--chat-template-file", str(tpl_path)]
    un_ok_argv = ["/usr/bin/unshare", "-r", "-n", "-m", "-p", "-f", "--kill-child=SIGKILL", "--mount-proc", "--", "/bin/sh", "-c", serve_mod._UNSHARE_MOUNT_CMD_RUN_TMP, "--", sys.executable, "--host", "127.0.0.1", "--port", "8787", "--chat-template-file", str(tpl_path)]
    un_direct_argv = ["/usr/bin/unshare", "-rnmpf", "--mount-proc", "--", sys.executable, "--host", "127.0.0.1", "--port", "8787", "--chat-template-file", str(tpl_path)]
    assert launch_serve({**bw_base, **tpl_meta, "_exec_argv": bw_ok_argv}) == 0
    assert launch_serve({**un_base, **tpl_meta, "_exec_argv": un_ok_argv}) == 0
    assert launch_serve({**un_base, **tpl_meta, "_exec_argv": un_direct_argv}) == 0
    assert seen_runs == [bw_ok_argv, un_ok_argv, un_direct_argv]
    monkeypatch.undo()

    # Live macOS Seatbelt socket proof + live positive launch_serve execution.
    if sys.platform == "darwin" and (sb := shutil.which("sandbox-exec")):
        lo_probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        lo_probe.bind(("127.0.0.1", 0)); lo_probe.listen(4)
        lo_probe_port = int(lo_probe.getsockname()[1])
        lan_sock: socket.socket | None = None
        lan_ip, lan_port = "", 0
        if ifcfg := shutil.which("ifconfig"):
            if_out = subprocess.run([ifcfg], capture_output=True, text=True, check=False).stdout
            for cand in re.findall(r"\binet (\d+\.\d+\.\d+\.\d+)\b", if_out):
                if cand.startswith("127.") or cand == "0.0.0.0":
                    continue
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.bind((cand, 0)); s.listen(4)
                    lan_sock, lan_ip, lan_port = s, cand, int(s.getsockname()[1])
                    break
                except OSError:
                    s.close()
        child_code = (
            "import errno, socket, sys\n"
            "lo_p, lan_ip, lan_p = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])\n"
            "srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
            "srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
            "srv.bind(('127.0.0.1', lan_p if lan_p else 0)); srv.listen(4)\n"
            "print(f'READY:{srv.getsockname()[1]}', flush=True)\n"
            "c, _ = srv.accept(); d = c.recv(64); c.sendall(b'ECHO:' + d); c.close(); srv.close()\n"
            "for host, port in [('127.0.0.1', lo_p)] + ([(lan_ip, lan_p)] if lan_ip else []):\n"
            "    try:\n        socket.create_connection((host, port), timeout=1); raise SystemExit(11)\n"
            "    except OSError as exc:\n        assert exc.errno == errno.EPERM, (host, port, exc)\n"
            "print('PROBES_OK', flush=True)\n"
        )
        proc = subprocess.Popen([sb, "-p", build_macos_sandbox_profile("127.0.0.1", lan_port or 8787), sys.executable, "-c", child_code, str(lo_probe_port), lan_ip, str(lan_port)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert proc.stdout is not None
            ready = proc.stdout.readline().strip()
            assert ready.startswith("READY:"), ready
            with socket.create_connection(("127.0.0.1", int(ready.split(":", 1)[1])), timeout=2) as cli:
                cli.sendall(b"ping-seatbelt")
                assert cli.recv(64) == b"ECHO:ping-seatbelt"
            rem_out, rem_err = proc.communicate(timeout=5)
            assert proc.returncode == 0 and "PROBES_OK" in rem_out, (proc.returncode, rem_out, rem_err)

            # Live positive launch_serve execution under exact MACOS_SANDBOX_PROFILE.
            live_probe = (
                "import errno, socket, sys\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(('127.0.0.1', 0)); s.listen(1); s.close()\n"
                "try:\n    socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=1); raise SystemExit(11)\n"
                "except OSError as exc:\n    assert exc.errno == errno.EPERM\n"
            )
            assert launch_serve({
                "egress_isolated": True, "egress_isolation_kind": "sandbox-exec",
                "host": "127.0.0.1", "port": 8787, "_llama_bin": sys.executable,
                **tpl_meta,
                "_exec_argv": [sb, "-p", MACOS_SANDBOX_PROFILE, sys.executable, "-c", live_probe, str(lo_probe_port), "--chat-template-file", str(tpl_path)],
                "_exec_env": {"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            }) == 0
        finally:
            lo_probe.close()
            if lan_sock is not None:
                lan_sock.close()


def test_qwen3_chat_template_pin_and_reasoning_argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundled_path = REPO_ROOT / "python/ck_runtime/templates/qwen3-ck-v1.jinja"
    assert bundled_path.is_file()
    bundled_text = bundled_path.read_text(encoding="utf-8")
    assert bundled_text == PINNED_QWEN3_CHAT_TEMPLATE and hashlib.sha256(bundled_text.encode("utf-8")).hexdigest() == PINNED_QWEN3_TEMPLATE_SHA256

    ck_home = tmp_path / "ck_home"
    tpl_path, digest = ensure_pinned_chat_template(ck_home)
    assert digest == PINNED_QWEN3_TEMPLATE_SHA256 and tpl_path.read_text(encoding="utf-8") == bundled_text

    bad_tpl = tmp_path / "tampered.jinja"; bad_tpl.write_text("tampered\n", encoding="utf-8")
    monkeypatch.setattr(serve_mod, "_BUNDLED_QWEN3_TEMPLATE_PATH", bad_tpl)
    with pytest.raises(ServeSecurityError, match="SHA-256"):
        ensure_pinned_chat_template(ck_home)
    monkeypatch.undo()

    model_p = tmp_path / "qwen3.gguf"; model_p.write_bytes(_mini_gguf())
    if detect_egress_wrapper(ck_home, ro_bind_paths=[model_p]) is None:
        monkeypatch.setattr(serve_mod, "detect_egress_wrapper", lambda *a, **kw: ("sandbox-exec", ["/usr/bin/sandbox-exec", "-p", MACOS_SANDBOX_PROFILE]))
    plan_off = build_serve_plan(model_path=model_p, ck_home=ck_home, reasoning="off")
    plan_on = build_serve_plan(model_path=model_p, ck_home=ck_home, reasoning="on")
    assert plan_off["argv"][plan_off["argv"].index("--reasoning") + 1] == "off" and plan_off["argv"][plan_off["argv"].index("--reasoning-budget") + 1] == "0"
    assert plan_on["argv"][plan_on["argv"].index("--reasoning") + 1] == "on" and "--reasoning-format" in plan_on["argv"]


def test_qwen3_chat_template_jinja2_plain_and_tool_call_turns() -> None:
    jinja2 = pytest.importorskip("jinja2")
    tpl = (REPO_ROOT / "python/ck_runtime/templates/qwen3-ck-v1.jinja").read_text(encoding="utf-8")
    compiled = jinja2.Environment(keep_trailing_newline=True).from_string(tpl)

    plain = [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "Ping"}]
    prefix = "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n"
    assert compiled.render(messages=plain, add_generation_prompt=True) == prefix + "<|im_start|>assistant\n"
    assert compiled.render(messages=plain, add_generation_prompt=True, enable_thinking=True) == prefix + "<|im_start|>assistant\n"
    assert compiled.render(messages=plain, add_generation_prompt=True, enable_thinking=False) == prefix + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert compiled.render(messages=plain, add_generation_prompt=False, enable_thinking=False) == prefix

    tool_turns = [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Lookup record"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "get_record", "arguments": '{"key": "abc"}'}},
            {"id": "c2", "type": "function", "function": {"name": "list_records", "arguments": {"limit": 5}}},
            {"id": "c3", "type": "function", "function": {"name": "ping", "arguments": None}},
        ]},
        {"role": "tool", "content": '{"ok": true}'},
        {"role": "tool", "content": ["a", "b"]},
        {"role": "assistant"},
        {"role": "user", "content": "Done"},
    ]
    for et_kw in ({}, {"enable_thinking": True}, {"enable_thinking": False}):
        rendered = compiled.render(messages=tool_turns, add_generation_prompt=True, **et_kw)
        assert "&lt;" not in rendered and "&#34;" not in rendered
        assert '<tool_call>\n{"name": "get_record", "arguments": {"key": "abc"}}\n</tool_call>' in rendered
        assert '<tool_call>\n{"name": "list_records", "arguments": {"limit": 5}}\n</tool_call>' in rendered
        assert '<tool_call>\n{"name": "ping", "arguments": {}}\n</tool_call>' in rendered
        assert '<|im_start|>user\n<tool_response>\n{"ok": true}\n</tool_response>\n<tool_response>\n["a", "b"]\n</tool_response><|im_end|>\n' in rendered
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n" if et_kw.get("enable_thinking") is False else "<|im_start|>assistant\n")


def _write_np_adapter(root: Path, a_arr: np.ndarray, b_arr: np.ndarray, *, rank: int, alpha: float, base_sha: str, use_rslora: bool = False, proj: str = "q_proj") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    blk = "self_attn" if proj in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
    tensors = {
        f"base_model.model.model.layers.0.{blk}.{proj}.lora_A.weight": TensorData("F32", tuple(a_arr.shape), a_arr.astype("<f4").tobytes()),
        f"base_model.model.model.layers.0.{blk}.{proj}.lora_B.weight": TensorData("F32", tuple(b_arr.shape), b_arr.astype("<f4").tobytes()),
    }
    (root / "adapter_model.safetensors").write_bytes(write_safetensors(tensors, metadata={"format": "pt", "license": "Apache-2.0"}))
    (root / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "use_rslora": use_rslora, "target_modules": [proj], "bias": "none", "base_model_sha256": base_sha}, indent=2, sort_keys=True), encoding="utf-8")
    return root


def _scalar_ref_hmt_refactor(delta_rows: list[list[float]], *, out_rank: int, merge_seed_hex: str, layer_name: str) -> tuple[bytes, bytes, float]:
    """Pure-Python scalar KBN + Householder HMT SVD reference for cross-architecture bit-exact parity."""
    d_out, d_in = len(delta_rows), len(delta_rows[0])
    max_abs = max(abs(v) for row in delta_rows for v in row)
    inv_s = 1.0 / max_abs
    scaled = [[v * inv_s for v in row] for row in delta_rows]
    s_tot = kbn_sum(v * v for row in scaled for v in row)
    _tr = lambda m: [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]
    _mm = lambda a, b: [[kbn_sum(ar[k] * bc[k] for k in range(len(b))) for bc in _tr(b)] for ar in a]

    def _qr(m: list[list[float]]) -> list[list[float]]:
        rows, cols = len(m), len(m[0])
        k_dim, rm, vs = min(rows, cols), [[float(x) for x in r] for r in m], []
        for k in range(k_dim):
            norm = math.sqrt(kbn_sum(rm[i][k] * rm[i][k] for i in range(k, rows)))
            if norm == 0.0:
                vs.append((k, [], 0.0)); continue
            v = [rm[i][k] for i in range(k, rows)]; v[0] -= (-norm if rm[k][k] >= 0.0 else norm)
            v_sq = kbn_sum(vi * vi for vi in v)
            beta = (2.0 / v_sq) if v_sq != 0.0 else 0.0
            vs.append((k, v, beta))
            if beta:
                for j in range(k, cols):
                    sc = beta * kbn_sum(v[i - k] * rm[i][j] for i in range(k, rows))
                    for i in range(k, rows):
                        rm[i][j] -= sc * v[i - k]
        qm = [[1.0 if r == c else 0.0 for c in range(k_dim)] for r in range(rows)]
        for k, v, beta in reversed(vs):
            if beta:
                for j in range(k, k_dim):
                    sc = beta * kbn_sum(v[i - k] * qm[i][j] for i in range(k, rows))
                    for i in range(k, rows):
                        qm[i][j] -= sc * v[i - k]
        return qm

    omega, sc_t = merge_mod.generate_hmt_omega(d_in, out_rank + 16, merge_seed_hex, layer_name), _tr(scaled)
    qm = _qr(_mm(scaled, omega))
    for _ in range(2):
        qm = _qr(_mm(scaled, _qr(_mm(sc_t, qm))))
    u_b, s_sc, vh_m = merge_mod.exact_svd_lapack_f64(_mm(_tr(qm), scaled))
    u_m = _mm(qm, u_b)
    eff_k = min(out_rank, len(s_sc))
    merge_mod.canonicalize_svd_signs(u_m, vh_m, eff_k)
    b_out, a_out = [[0.0] * out_rank for _ in range(d_out)], [[0.0] * d_in for _ in range(out_rank)]
    for j in range(eff_k):
        rs = math.sqrt(max(0.0, s_sc[j] * max_abs))
        for r in range(d_out):
            b_out[r][j] = u_m[r][j] * rs
        for c in range(d_in):
            a_out[j][c] = rs * vh_m[j][c]
    b_raw = struct.pack(f"<{d_out * out_rank}f", *(v for r in b_out for v in r))
    a_raw = struct.pack(f"<{out_rank * d_in}f", *(v for r in a_out for v in r))
    bf_flat = struct.unpack(f"<{d_out * out_rank}f", b_raw)
    af_flat = struct.unpack(f"<{out_rank * d_in}f", a_raw)
    bf = [list(bf_flat[r * out_rank : (r + 1) * out_rank]) for r in range(d_out)]
    af = [list(af_flat[k * d_in : (k + 1) * d_in]) for k in range(out_rank)]
    f32_ratio = 1.0 - (kbn_sum(((kbn_sum(bf[r][k] * af[k][c] for k in range(out_rank)) - delta_rows[r][c]) * inv_s) ** 2 for r in range(d_out) for c in range(d_in)) / s_tot)
    return b_raw, a_raw, min(1.0, max(0.0, f32_ratio))


def test_merge_numpy_f64_bit_exact_hmt_golden_and_multimillion_energy_floor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _ban_py_list(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("merge hot path must use NumPy float64 arrays, not nested Python float lists")

    for mod in (tio_mod, merge_mod):
        for sym in ("tensor_to_f64_matrix", "matrix_to_tensor"):
            if hasattr(mod, sym):
                monkeypatch.setattr(mod, sym, _ban_py_list)

    # 1. Exact frozen golden parity across linear, ties, dare_ties, and merged-model.
    hb = write_safetensors({"model.layers.0.self_attn.q_proj.weight": TensorData("F32", (4, 4), np.eye(4, dtype="<f4").tobytes()), "model.norm.weight": tensor_from_floats([1.0, 1.0], (2,))})
    hp = tmp_path / "base.safetensors"; hp.write_bytes(hb); bsha = hashlib.sha256(hb).hexdigest()
    ad1 = _write_np_adapter(tmp_path / "ad1", np.array([[0.5, -0.25, 0.75, 0.1], [-0.2, 0.4, 0.1, -0.6]]), np.array([[0.8, 0.2], [-0.3, 0.7], [0.5, -0.4], [0.1, 0.9]]), rank=2, alpha=4.0, base_sha=bsha, use_rslora=True)
    ad2 = _write_np_adapter(tmp_path / "ad2", np.array([[0.3, 0.6, -0.2, 0.5], [0.4, -0.3, 0.8, 0.2]]), np.array([[-0.2, 0.9], [0.6, -0.1], [0.3, 0.4], [-0.5, 0.7]]), rank=2, alpha=4.0, base_sha=bsha)
    for method, exp in {
        "linear": ("7ea36e86fef09be6714607453e9063e56701bc93d4d457dadefd6e9e82b728b2", "43a5ca2a3e8a07b7236c976c849b24aa127cd88aba2d8bb33a68d1a67a895b89"),
        "ties": ("1a885ad24a3da26da0477c75bef3d60d680505824f3db65880866266da8816fd", "7b0d543e9c4d238747a2d067177f07a953529690a3d6587fe6f82c4daa38a33c"),
        "dare_ties": ("dff3372661cb133a6d2186d3d3d4aad0d53ba7a900c83aaa78781e42a61be4e5", "d3d036cf3d3af07a336fead035bf1b8ec6d7685cfa7f1161683d700d7ac9a85f"),
    }.items():
        res = merge_adapters([ad1, ad2], tmp_path / f"m_{method}", weights=[0.5, 0.5], method=method, out_rank=4, density=0.75, drop_rate=0.1, merge_seed_hex=SEED_HEX)
        assert (res["outputs"]["adapter_model.safetensors"]["sha256"], res["outputs"]["model.gguf"]["sha256"]) == exp
    rmm = merge_adapters([ad1, ad2], tmp_path / "m_mm", weights=[0.5, 0.5], method="dare_ties", out_rank=4, density=0.75, drop_rate=0.1, merge_seed_hex=SEED_HEX, output_kind="merged-model", base_safetensors_path=hp)
    assert (rmm["outputs"]["model.gguf"]["sha256"], rmm["outputs"]["merged_model.safetensors"]["sha256"]) == ("050315326f66d72bf5ce5e4eb7bf554c3e3fe922d105bd05cb5ca4115eb6f763", "60e40ef41472e314ee898f659e77f021807365d39f2606d90957b461933139f9")

    # 2. Bit-exact KBN/Householder/HMT parity against scalar reference (degenerate 7x7 identity + rectangular 13x9) + architecture-independent QR & DARE goldens.
    eye7 = np.eye(7, dtype=np.float64)
    bt_eye, at_eye, rep_eye = refactor_delta_to_lora_f64(eye7, out_rank=7, min_energy=0.95, merge_seed_hex=SEED_HEX, layer_name="blk.0.attn_q.weight", svd_mode="hmt")
    ref_b_eye, ref_a_eye, ref_e_eye = _scalar_ref_hmt_refactor(eye7.tolist(), out_rank=7, merge_seed_hex=SEED_HEX, layer_name="blk.0.attn_q.weight")
    assert bt_eye.data == ref_b_eye and at_eye.data == ref_a_eye and rep_eye["retained_frobenius_energy_sq"] == ref_e_eye
    assert rep_eye["retained_frobenius_energy_sq"] > 0.99999999999
    assert np.allclose(np.frombuffer(bt_eye.data, dtype="<f4").reshape(7, 7) @ np.frombuffer(at_eye.data, dtype="<f4").reshape(7, 7), eye7, atol=1e-6)

    rect = [[((r * 7 + c * 11) % 19 - 9) / 10.0 for c in range(9)] for r in range(13)]
    assert hashlib.sha256(np.array(householder_qr_q(rect), dtype=np.float64).tobytes()).hexdigest() == "c0c6b0bb8cc5b09a3617c46869ebfb9a9d25f0839747996122f916f130f267cc"
    bt_r, at_r, rep_r = refactor_delta_to_lora_f64(np.array(rect, dtype=np.float64), out_rank=7, min_energy=0.95, merge_seed_hex=SEED_HEX, layer_name="blk.0.attn_q.weight", svd_mode="hmt")
    ref_b_r, ref_a_r, ref_e_r = _scalar_ref_hmt_refactor(rect, out_rank=7, merge_seed_hex=SEED_HEX, layer_name="blk.0.attn_q.weight")
    assert bt_r.data == ref_b_r and at_r.data == ref_a_r and rep_r["retained_frobenius_energy_sq"] == ref_e_r
    assert abs(rep_r["retained_frobenius_energy_sq"] - 0.9601750610000344) < 1e-12

    rng = np.random.default_rng(19)
    b_s, a_s = rng.standard_normal((8, 6)), rng.standard_normal((6, 7))
    assert contract_lora_delta_f64(b_s.tolist(), a_s.tolist(), 1.25) == [[1.25 * kbn_sum(float(b_s[r, k]) * float(a_s[k, c]) for k in range(6)) for c in range(7)] for r in range(8)]
    assert ties_trim_f64([[2.0, -2.0, 2.0], [-2.0, 1.0, 0.0]], 0.5) == [[2.0, -2.0, 2.0], [0.0, 0.0, 0.0]]
    assert dare_mask_and_rescale_f64([[1.0, -2.0], [3.0, -4.0]], 0.5, SEED_HEX, "a" * 64, "blk.0.attn_q.weight") == [[0.0, 0.0], [6.0, 0.0]]
    with pytest.raises(MergeConfigError, match="non-finite"):
        refactor_delta_to_lora_f64(np.array([[1.0, float("nan")], [0.0, 2.0]], dtype=np.float64), out_rank=1, min_energy=0.95, merge_seed_hex=SEED_HEX, layer_name="blk.0.attn_q.weight")

    # 3. Multi-million-element (2,048 x 1,024) NumPy f64 merge + fail-closed exit 2 and 25.
    big_base, r1, r2 = "c" * 64, np.random.default_rng(101), np.random.default_rng(202)
    big_a1 = _write_np_adapter(tmp_path / "big1", r1.standard_normal((8, 1024)) * 0.03, r1.standard_normal((2048, 8)) * 0.03, rank=8, alpha=16.0, base_sha=big_base, proj="gate_proj")
    big_a2 = _write_np_adapter(tmp_path / "big2", r2.standard_normal((8, 1024)) * 0.03, r2.standard_normal((2048, 8)) * 0.03, rank=8, alpha=16.0, base_sha=big_base, proj="gate_proj")
    res_big = merge_adapters([big_a1, big_a2], tmp_path / "big_lin", weights=[0.5, 0.5], method="linear", out_rank=16, svd_mode="hmt", merge_seed_hex=SEED_HEX)
    assert res_big["svd_algorithm"] == "hmt_randomized_f64_q2_p16" and res_big["global_retained_frobenius_energy_sq"] >= 0.99999 and res_big["layers"][0]["shape"] == [2048, 1024]

    with pytest.raises(EnergyFloorError) as exc_floor:
        merge_adapters([big_a1, big_a2], tmp_path / "big_fail25", weights=[0.5, 0.5], method="dare_ties", out_rank=8, density=0.5, drop_rate=0.1, svd_mode="hmt", merge_seed_hex=SEED_HEX)
    assert exc_floor.value.exit_code == EXIT_ENERGY_FLOOR == 25
    with pytest.raises(SystemExit) as exc_cli2:
        ck_main(["merge", "--adapters", f"{big_a1},{big_a2}", "--out", str(tmp_path / "cli2"), "--min-energy", "0.94"])
    assert exc_cli2.value.code == 2
    assert ck_main(["merge", "--adapters", f"{big_a1},{big_a2}", "--out", str(tmp_path / "cli25"), "--method", "dare_ties", "--out-rank", "8", "--density", "0.5", "--drop-rate", "0.1", "--svd-mode", "hmt", "--seed-hex", SEED_HEX, "--min-energy", "0.95"]) == 25
