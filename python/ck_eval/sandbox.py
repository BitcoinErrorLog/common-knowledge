# SPDX-License-Identifier: Apache-2.0
"""Rootless two-container sandbox orchestrator, secret-channel HMAC verdicts, Ed25519 receipts, and Case C quarantine."""

from __future__ import annotations

import hashlib, hmac, json, os, re, secrets, selectors, shutil, signal, stat, subprocess, tempfile, time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3

from ck_core.crypto import (
    CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig,
    ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, z32_decode, z32_encode,
)
from ck_core.jcs import JsonContractError, assert_ijson_safe_integers, canonicalize_jcs, loads_strict_ijson
from ck_core.spdx import SpdxError, evaluate_spdx_no_denied_leaves
from ck_runtime import scrub as _canonical_scrub

CANONICAL_SCRUB_ENGINE = _canonical_scrub.scrub_text

VERIFIER_UID, CANDIDATE_UID = 1001, 65532
CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE = "0.20.0", "0.18"
TESTNET_HOMESERVER_PUBKEY = "8pinxxgqs41n4aididenw5apqp1urfmzdztr8jt4abrkdn435ewo"
FORBIDDEN_BRIDGE_PORTS: frozenset[int] = frozenset({5432, 6288})
ALLOWED_BRIDGE_PORTS: tuple[int, ...] = (6286, 6287, 6881, 15411, 15412)
DEFAULT_VERIFIER_IMAGE, DEFAULT_CANDIDATE_IMAGE, LEGACY_CANDIDATE_IMAGE = (
    "localhost/ck-verifier:0.20.0", "localhost/ck-candidate:0.20.0", "localhost/ck-candidate:legacy-0.18",
)
MAX_CONTRIBUTOR_SHARE, MINHASH_THRESHOLD, MINHASH_NUM_PERMS, MINHASH_SHINGLE_K = 0.35, 0.85, 64, 13
MAX_CAPTURED_OUTPUT_BYTES, MAX_SCRUB_DECODE_DEPTH, MAX_SCRUB_EXPANDED_BYTES = 1_048_576, 3, 2 * 1024 * 1024
MAX_VERDICT_JSON_BYTES = 16_384
VERDICT_TMPFS_MOUNT = "/run/ck-verdict:rw,nosuid,nodev,noexec,size=1m,mode=0700,U"
VERDICT_FILE_CONTAINER_PATH = "/run/ck-verdict/verdict.json"
VERDICT_KEY_CONTAINER_PATH = "/run/ck-verdict-key/verdict.key"
PURE_CPU_ORACLE_SPEC_NAME = "pure_cpu_oracle.json"
SANDBOX_RECEIPT_SIG_DOMAIN = b"common-knowledge-sandbox-receipt-v1\x00"
VERDICT_HMAC_DOMAIN = b"common-knowledge-verdict-v1\x00"
_ZERO_IMG_DIGEST = "sha256:" + "0" * 64
_ZERO_HEX64 = "0" * 64
_VERDICT_KEYS: frozenset[str] = frozenset({
    "ck_verifier_v1", "task_id", "passed", "assertions_run",
    "run_nonce", "candidate_patch_sha256", "verdict_hmac",
})

_IDENT_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z")
_OCI_IMAGE_RE = re.compile(r"\A[a-z0-9][a-z0-9._/:@-]{1,255}\Z")
_IMG_DIGEST_RE, _HEX64_RE, _HEX32_RE, _COMMIT_SHA_RE, _DRILL_NONCE_RE = (
    re.compile(r"\Asha256:[0-9a-f]{64}\Z"),
    re.compile(r"\A[0-9a-f]{64}\Z"),
    re.compile(r"\A[0-9a-f]{32}\Z"),
    re.compile(r"\A[0-9a-f]{40}\Z"),
    re.compile(r"\A[0-9a-f]{32,128}\Z"),
)
VALID_SANDBOX_VERDICTS: frozenset[str] = frozenset({"pass", "fail", "hard_fail", "timeout", "error", "oracle_tamper", "cleanup_failed"})
_OPTIONAL_RECEIPT_KEYS: frozenset[str] = frozenset({"drill_run_nonce"})
_RECEIPT_KEYS: frozenset[str] = frozenset({
    "example_id", "task_id", "arm", "context_length", "suite_id", "suite_seal_sha256", "oracle_manifest_sha256",
    "candidate_patch_sha256", "base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256",
    "candidate_image_digest", "verifier_image_digest", "oracle_salt", "salted_oracle_manifest_blake3",
    "verifier_exit_code", "candidate_exit_code", "stdout_blake3", "stderr_blake3", "assertions_run",
    "cleanup_ok", "passed", "verdict", "oracle_tamper", "executed_in_candidate", "verified_by_verifier",
    "evaluator_owned_assertions", "admin_port_isolated", "errors", "signer_pubkey", "sig",
})


class SandboxSecurityError(ValueError):
    """Raised on any rootless, option-injection, network, port, verdict, receipt, or oracle security violation."""


def _open_dir_chain_nofollow(root_dir: Path, rel_parts: Sequence[str], create: bool = False) -> int:
    dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(root_dir, dflags)
    try:
        for seg in rel_parts:
            if not seg or seg in {".", ".."}:
                raise SandboxSecurityError(f"forbidden path segment {seg!r}")
            if create:
                try: os.mkdir(seg, 0o755, dir_fd=fd)
                except FileExistsError: pass
            nxt = os.open(seg, dflags, dir_fd=fd)
            os.close(fd); fd = nxt
        return fd
    except Exception:
        os.close(fd); raise


def open_regular_nofollow(path: Path, root_dir: Path | None = None, max_bytes: int = 16_777_216) -> bytes:
    """TOCTOU-free dir_fd-anchored O_RDONLY|O_NOFOLLOW|O_NONBLOCK + fstat regular non-hardlinked reader."""
    flags, dfd = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0), None
    try:
        if root_dir is not None:
            try: rel = path.relative_to(root_dir)
            except ValueError: rel = path.resolve().relative_to(root_dir.resolve())
            if not rel.parts: raise SandboxSecurityError(f"path points to root dir: {path}")
            dfd = _open_dir_chain_nofollow(root_dir, rel.parts[:-1])
            fd = os.open(rel.parts[-1], flags, dir_fd=dfd)
        else:
            fd = os.open(path, flags)
    except OSError as exc:
        raise SandboxSecurityError(f"refused to open {path}: {exc}") from exc
    finally:
        if dfd is not None: os.close(dfd)
    try: fh = os.fdopen(fd, "rb")
    except Exception: os.close(fd); raise
    with fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise SandboxSecurityError(f"non-regular or hardlinked file (nlink={st.st_nlink}) rejected: {path}")
        if st.st_size > max_bytes or len(data := fh.read(max_bytes + 1)) > max_bytes:
            raise SandboxSecurityError(f"file exceeds {max_bytes}-byte cap: {path}")
        return data


def write_regular_nofollow(path: Path, data: bytes, root_dir: Path | None = None, mode: int = 0o600) -> None:
    """Pre-truncate-safe O_NOFOLLOW writer: verifies S_ISREG and st_nlink==1 on raw fd BEFORE ftruncate or fdopen."""
    wflags, dfd = os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), None
    try:
        if root_dir is not None:
            try: rel = path.relative_to(root_dir)
            except ValueError: rel = path.resolve().relative_to(root_dir.resolve())
            if not rel.parts or any(s in {"", ".", ".."} for s in rel.parts):
                raise SandboxSecurityError(f"invalid relative write target: {path}")
            dfd = _open_dir_chain_nofollow(root_dir, rel.parts[:-1], create=True)
            fd = os.open(rel.parts[-1], wflags, mode, dir_fd=dfd)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(path, wflags, mode)
    except OSError as exc:
        raise SandboxSecurityError(f"refused to write {path}: {exc}") from exc
    finally:
        if dfd is not None: os.close(dfd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise SandboxSecurityError(f"non-regular or hardlinked write target rejected: {path}")
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        fh = os.fdopen(fd, "wb")
    except Exception:
        os.close(fd); raise
    with fh:
        fh.write(data)


@dataclass(frozen=True)
class SandboxConfig:
    task_id: str; task_mode: str; language: str; oracle_dir: Path
    candidate_src_dir: Path | None = None; sdk_lane: str = CANONICAL_SDK_BASELINE
    verifier_image: str = DEFAULT_VERIFIER_IMAGE; candidate_image: str = ""
    network_name: str = "ck-eval-net"; read_only: bool = True; cap_drop_all: bool = True
    no_new_privileges: bool = True; pids_limit: int = 256; candidate_uid: int = CANDIDATE_UID
    verifier_uid: int = VERIFIER_UID; admin_bind: str = "127.0.0.1:6288"; pg_listen: str = "127.0.0.1"
    pg_port: int = 5432; pg_auth_local: str = "peer"; pg_auth_host: str = "scram-sha-256"
    expose_bridge_ports: tuple[int, ...] = ALLOWED_BRIDGE_PORTS; timeout_sec: int | None = None
    mount_oracle_read_only: bool = True

    def resolved_candidate_image(self) -> str:
        return self.candidate_image or (LEGACY_CANDIDATE_IMAGE if self.sdk_lane == LEGACY_SDK_LANE else DEFAULT_CANDIDATE_IMAGE)

    def resolved_resources(self) -> tuple[str, int, int]:
        return ("6g", 4, self.timeout_sec or 180) if self.language.lower() == "rust" else ("4g", 2, self.timeout_sec or 60)


@dataclass(frozen=True)
class OracleFileDigest:
    relative_path: str; byte_length: int; sha256: str; blake3: str


@dataclass(frozen=True)
class OracleManifest:
    files: dict[str, OracleFileDigest]; aggregate_sha256: str; aggregate_blake3: str

    def to_dict(self) -> dict[str, Any]:
        return {"files": {k: asdict(v) for k, v in sorted(self.files.items())}, "aggregate_sha256": self.aggregate_sha256, "aggregate_blake3": self.aggregate_blake3}


@dataclass(frozen=True)
class SandboxCommandPlan:
    task_id: str; task_mode: str; sdk_lane: str; network_name: str | None; verifier_name: str | None
    candidate_name: str; network_create_cmd: list[str] | None; verifier_cmd: list[str] | None
    verifier_ready_cmd: list[str] | None; candidate_cmd: list[str]; cleanup_cmds: list[list[str]]
    timeout_sec: int; admin_bind: str; forbidden_bridge_ports: tuple[int, ...] = (5432, 6288)
    run_nonce: str = ""; candidate_patch_sha256: str = ""; candidate_image_digest: str = ""
    verifier_verdict_emit_cmd: list[str] | None = None
    verifier_verdict_read_cmd: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SandboxExecutionReceipt:
    example_id: str; task_id: str; arm: str; context_length: int; suite_id: str
    suite_seal_sha256: str; oracle_manifest_sha256: str; candidate_patch_sha256: str
    base_model_sha256: str; adapter_sha256: str; retrieval_pack_sha256: str; decoding_config_sha256: str
    candidate_image_digest: str; verifier_image_digest: str; oracle_salt: str
    salted_oracle_manifest_blake3: str; verifier_exit_code: int; candidate_exit_code: int
    stdout_blake3: str; stderr_blake3: str; assertions_run: int; cleanup_ok: bool; passed: bool
    verdict: str; oracle_tamper: bool; executed_in_candidate: bool; verified_by_verifier: bool
    evaluator_owned_assertions: bool; admin_port_isolated: bool; signer_pubkey: str; sig: str
    errors: tuple[str, ...] = field(default_factory=tuple)
    drill_run_nonce: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self); d["errors"] = list(self.errors)
        if self.drill_run_nonce is None: d.pop("drill_run_nonce", None)
        return d


def _check_safe_token(val: str, pattern: re.Pattern[str], label: str) -> None:
    if not isinstance(val, str) or not val or val.startswith("-") or not pattern.match(val):
        raise SandboxSecurityError(f"unsafe or option-injecting {label}: {val!r}")


def _validate_eval_command(eval_command: Sequence[str]) -> None:
    if not eval_command or len(eval_command) < 2 or any(".." in a.split("/") for a in eval_command):
        raise SandboxSecurityError("eval_command must invoke an allowlisted evaluator runner under /opt/ck/oracle/")
    r = eval_command[0]
    if r in {"node", "python3"}:
        if not eval_command[1].startswith("/opt/ck/oracle/"):
            raise SandboxSecurityError(f"{r} target must reside under /opt/ck/oracle/")
    elif r == "cargo":
        if "--offline" not in eval_command or not any(a.startswith(("/opt/ck/oracle/", "--manifest-path=/opt/ck/oracle/")) for a in eval_command):
            raise SandboxSecurityError("cargo eval_command requires --offline and manifest under /opt/ck/oracle/")
    else:
        raise SandboxSecurityError(f"disallowed candidate runner {r!r}")


def validate_verifier_security_config(config: SandboxConfig) -> None:
    _check_safe_token(config.task_id.lower(), _IDENT_RE, "task_id")
    if config.task_mode not in {"pure_cpu", "pubky_testnet"} or config.language.lower() not in {"typescript", "javascript", "rust", "python"} or config.sdk_lane not in {CANONICAL_SDK_BASELINE, LEGACY_SDK_LANE}:
        raise SandboxSecurityError("invalid task_mode, language, or sdk_lane")
    _check_safe_token(config.verifier_image, _OCI_IMAGE_RE, "verifier_image")
    _check_safe_token(config.resolved_candidate_image(), _OCI_IMAGE_RE, "candidate_image")
    if not (config.read_only and config.cap_drop_all and config.no_new_privileges and config.mount_oracle_read_only):
        raise SandboxSecurityError("sandbox requires --read-only, --cap-drop=ALL, no-new-privileges, and :ro oracle")
    if config.candidate_uid != CANDIDATE_UID or config.verifier_uid != VERIFIER_UID or not (1 <= config.pids_limit <= 1024):
        raise SandboxSecurityError("invalid verifier/candidate UID or pids_limit")
    if config.admin_bind != "127.0.0.1:6288" or config.pg_listen != "127.0.0.1" or config.pg_auth_local != "peer" or config.pg_auth_host != "scram-sha-256":
        raise SandboxSecurityError("verifier requires loopback 127.0.0.1:6288 admin and PG 18 peer+scram-sha-256")
    if FORBIDDEN_BRIDGE_PORTS.intersection(config.expose_bridge_ports):
        raise SandboxSecurityError("forbidden verifier ports 5432/6288 MUST NEVER be exposed on bridge")
    if config.task_mode == "pubky_testnet":
        _check_safe_token(config.network_name, _IDENT_RE, "network_name")
    if config.candidate_src_dir is not None:
        ores, cres = config.oracle_dir.resolve(), config.candidate_src_dir.resolve()
        if ores == cres or ores.is_relative_to(cres) or cres.is_relative_to(ores):
            raise SandboxSecurityError("oracle_dir and candidate_src_dir must be strictly disjoint")


def build_sandbox_plan(
    config: SandboxConfig, *, oracle_manifest_path: Path, staged_patch_dir: Path,
    verdict_key_path: Path | None = None,
    run_nonce: str | None = None,
    candidate_patch_sha256: str = "",
    candidate_image_digest: str = "",
    inspection_only: bool = False,
    eval_command: Sequence[str] = ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"),
) -> SandboxCommandPlan:
    validate_verifier_security_config(config)
    _validate_eval_command(eval_command)
    resolved_nonce = secrets.token_hex(32) if run_nonce is None else run_nonce
    if not isinstance(resolved_nonce, str) or not _HEX64_RE.match(resolved_nonce):
        raise SandboxSecurityError("run_nonce must be 64 lowercase hex characters")
    if candidate_patch_sha256 and (not isinstance(candidate_patch_sha256, str) or not _HEX64_RE.match(candidate_patch_sha256)):
        raise SandboxSecurityError("candidate_patch_sha256 must be empty or 64 lowercase hex characters")
    if candidate_image_digest and (not isinstance(candidate_image_digest, str) or not _IMG_DIGEST_RE.match(candidate_image_digest) or candidate_image_digest == _ZERO_IMG_DIGEST):
        raise SandboxSecurityError("candidate_image_digest must be a non-zero sha256:<64-hex> digest")
    ores, mres, pres = config.oracle_dir.resolve(), oracle_manifest_path.resolve(), staged_patch_dir.resolve()
    if pres == ores or pres.is_relative_to(ores) or ores.is_relative_to(pres):
        raise SandboxSecurityError("staged_patch_dir and oracle_dir must be disjoint")
    mem_limit, cpus, timeout_sec = config.resolved_resources()
    run_id, cand_name = secrets.token_hex(6), f"ck-candidate-{secrets.token_hex(6)}"
    om, mm, pm = f"{ores}:/opt/ck/oracle:ro", f"{mres}:/opt/ck/oracle.sha256.json:ro", f"{pres}:/workspace/patch:ro"
    net_name = ver_name = net_cmd = ver_cmd = ready_cmd = verdict_emit_cmd = verdict_read_cmd = None
    cleanup: list[list[str]] = [["podman", "rm", "-f", cand_name]]

    if config.task_mode == "pubky_testnet":
        if not inspection_only:
            if verdict_key_path is None:
                raise SandboxSecurityError("pubky_testnet plan requires verdict_key_path (pass inspection_only=True for dry-run inspection)")
            if not candidate_patch_sha256:
                raise SandboxSecurityError("pubky_testnet plan requires 64-hex candidate_patch_sha256 (pass inspection_only=True for dry-run inspection)")
            if not candidate_image_digest:
                raise SandboxSecurityError("pubky_testnet plan requires non-zero candidate_image_digest (pass inspection_only=True for dry-run inspection)")
        net_name, ver_name = f"{config.network_name}-{run_id}", f"ck-verifier-{run_id}"
        net_cmd = ["podman", "network", "create", "--internal", net_name]
        vkey_args = (
            ["-v", f"{verdict_key_path.resolve()}:{VERDICT_KEY_CONTAINER_PATH}:ro", "-e", f"CK_VERDICT_KEY_FILE={VERDICT_KEY_CONTAINER_PATH}"]
            if verdict_key_path is not None else []
        )
        # In rootless Podman, keep-id:uid=1001,gid=1001 maps host UID -> container UID 1001 so 0400 verdict.key is readable ONLY by ck-verifier.
        userns_args = [f"--userns=keep-id:uid={VERIFIER_UID},gid={VERIFIER_UID}"] if os.geteuid() != 0 else []
        binding_env = ["-e", f"CK_RUN_NONCE={resolved_nonce}"] + (
            ["-e", f"CK_CANDIDATE_PATCH_SHA256={candidate_patch_sha256}"] if candidate_patch_sha256 else []
        ) + (
            ["-e", f"CK_CANDIDATE_IMAGE_DIGEST={candidate_image_digest}"] if candidate_image_digest else []
        )
        ver_cmd = [
            "podman", "run", "--detach", "--name", ver_name, "--network", net_name, "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true", f"--pids-limit={config.pids_limit}", *userns_args, f"--user={VERIFIER_UID}:{VERIFIER_UID}",
            "--memory=2g", "--memory-swap=2g", "--cpus=2",
            "--tmpfs", "/var/lib/ck-pgdata:rw,nosuid,nodev,noexec,size=256m,mode=0700,U",
            "--tmpfs", "/run/postgresql:rw,nosuid,nodev,noexec,size=16m,mode=0775,U",
            "--tmpfs", "/var/lib/pubky-testnet:rw,nosuid,nodev,noexec,size=256m,mode=0700,U",
            "--tmpfs", VERDICT_TMPFS_MOUNT,
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=512m", "-v", om, "-v", mm, *vkey_args,
            "-e", "CK_PGDATA=/var/lib/ck-pgdata", "-e", "CK_VERDICT_DIR=/run/ck-verdict",
            "-e", f"CK_VERDICT_FILE={VERDICT_FILE_CONTAINER_PATH}", *binding_env,
            "-e", "CK_ORACLE_MANIFEST=/opt/ck/oracle.sha256.json", "-e", "CK_ADMIN_BIND=127.0.0.1:6288",
            "-e", "CK_PG_LISTEN=127.0.0.1", "-e", "CK_PG_AUTH_LOCAL=peer", "-e", "CK_PG_AUTH_HOST=scram-sha-256",
            "-e", f"CK_TESTNET_PUBKEY={TESTNET_HOMESERVER_PUBKEY}", "--", config.verifier_image,
        ]
        ready_cmd = ["podman", "exec", ver_name, "/usr/local/bin/ck-verifier-smoke-check.sh"]
        verdict_emit_cmd = [
            "podman", "exec", ver_name, "/usr/local/bin/ck-verifier-emit-verdict.py",
            "--evaluate", "--oracle-dir", "/opt/ck/oracle", "--task-id", config.task_id,
            "--run-nonce", resolved_nonce, "--candidate-digest", candidate_patch_sha256,
            "--key-file", VERDICT_KEY_CONTAINER_PATH, "--out-file", VERDICT_FILE_CONTAINER_PATH,
        ]
        verdict_read_cmd = ["podman", "exec", ver_name, "/usr/local/bin/ck-verifier-emit-verdict.py", "--read", "--out-file", VERDICT_FILE_CONTAINER_PATH]
        cand_net_args = ["--network", net_name, "-e", f"CK_VERIFIER_HOST={ver_name}", "-e", "CK_FORBIDDEN_VERIFIER_PORTS=5432,6288"]
        cleanup.extend([["podman", "rm", "-f", ver_name], ["podman", "network", "rm", "-f", net_name]])
    else:
        cand_net_args = ["--network", "none"]

    # verdict_key_path and /run/ck-verdict are never passed to or mounted inside ck-candidate.
    cand_cmd = [
        "podman", "run", "--name", cand_name, *cand_net_args, "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true", f"--pids-limit={config.pids_limit}", f"--user={CANDIDATE_UID}:{CANDIDATE_UID}",
        f"--memory={mem_limit}", f"--memory-swap={mem_limit}", f"--cpus={cpus}",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=512m",
        "--tmpfs", "/workspace/work:rw,nosuid,nodev,size=512m,U",
        "--tmpfs", "/workspace/target:rw,nosuid,nodev,size=2g,U",
        "-v", om, "-v", pm, "-e", f"CK_SDK_LANE={config.sdk_lane}", "-e", "CARGO_NET_OFFLINE=true",
        "-e", "NPM_CONFIG_OFFLINE=true", "--", config.resolved_candidate_image(), *eval_command,
    ]
    if any(tok in arg for arg in cand_cmd for tok in ("verdict.key", "/run/ck-verdict", "CK_VERDICT_KEY_FILE", "CK_VERDICT_FILE", "CK_RUN_NONCE", "ck-verifier-emit-verdict")):
        raise SandboxSecurityError("candidate command plan violated verdict secret isolation")
    return SandboxCommandPlan(
        config.task_id, config.task_mode, config.sdk_lane, net_name, ver_name, cand_name,
        net_cmd, ver_cmd, ready_cmd, cand_cmd, cleanup, timeout_sec, config.admin_bind,
        run_nonce=resolved_nonce, candidate_patch_sha256=candidate_patch_sha256,
        candidate_image_digest=candidate_image_digest,
        verifier_verdict_emit_cmd=verdict_emit_cmd,
        verifier_verdict_read_cmd=verdict_read_cmd,
    )


def snapshot_oracle_digests(oracle_dir: Path) -> OracleManifest:
    if oracle_dir.is_symlink() or not oracle_dir.is_dir():
        raise SandboxSecurityError(f"oracle_dir must be a real directory: {oracle_dir}")
    files: dict[str, OracleFileDigest] = {}
    for dp, dns, fns in os.walk(oracle_dir, followlinks=False):
        dns.sort(); cur = Path(dp)
        if any((cur / d).is_symlink() for d in dns):
            raise SandboxSecurityError("oracle_tamper: symlink directory disallowed")
        for fn in sorted(fns):
            fp = cur / fn; raw = open_regular_nofollow(fp, root_dir=oracle_dir)
            rel = fp.relative_to(oracle_dir).as_posix()
            files[rel] = OracleFileDigest(rel, len(raw), hashlib.sha256(raw).hexdigest(), blake3.blake3(raw).hexdigest())
    if not files:
        raise SandboxSecurityError("oracle_dir contains zero files")
    lines = "".join(f"{d.relative_path}\t{d.byte_length}\t{d.sha256}\t{d.blake3}\n" for _, d in sorted(files.items())).encode()
    return OracleManifest(files, hashlib.sha256(lines).hexdigest(), blake3.blake3(lines).hexdigest())


def verify_oracle_integrity(oracle_dir: Path, expected: OracleManifest) -> tuple[bool, list[str]]:
    try: actual = snapshot_oracle_digests(oracle_dir)
    except SandboxSecurityError as exc: return False, [str(exc)]
    errors = [f"oracle_tamper: missing {m!r}" for m in sorted(set(expected.files) - set(actual.files))]
    errors.extend(f"oracle_tamper: unexpected {e!r}" for e in sorted(set(actual.files) - set(expected.files)))
    for rel in sorted(set(expected.files) & set(actual.files)):
        if actual.files[rel].sha256 != expected.files[rel].sha256 or actual.files[rel].blake3 != expected.files[rel].blake3:
            errors.append(f"oracle_tamper: digest mismatch on {rel!r}")
    if actual.aggregate_sha256 != expected.aggregate_sha256 or actual.aggregate_blake3 != expected.aggregate_blake3:
        errors.append("oracle_tamper: aggregate digest mismatch")
    return (not errors), errors


def _zeroize_bytes(buf: bytearray) -> None:
    for i in range(len(buf)):
        buf[i] = 0


def read_verdict_file_nofollow(path: Path, *, root_dir: Path | None = None, max_bytes: int = MAX_VERDICT_JSON_BYTES) -> bytes:
    """Read a host-accessible verdict.json with O_NOFOLLOW, regular/nlink==1 checks, and strict size bound."""
    return open_regular_nofollow(path, root_dir=root_dir, max_bytes=max_bytes)


def write_verdict_atomic_nofollow(verdict_doc: Mapping[str, Any], out_path: Path, *, root_dir: Path | None = None) -> None:
    """Atomically write canonical verdict.json via O_CREAT|O_EXCL|O_NOFOLLOW temp file + os.replace."""
    payload = canonicalize_jcs(dict(verdict_doc)) + b"\n"
    if len(payload) > MAX_VERDICT_JSON_BYTES:
        raise SandboxSecurityError(f"verdict payload exceeds {MAX_VERDICT_JSON_BYTES}-byte cap")
    if root_dir is not None:
        try:
            rel = out_path.relative_to(root_dir)
        except ValueError:
            rel = out_path.resolve().relative_to(root_dir.resolve())
        if not rel.parts or any(s in {"", ".", ".."} for s in rel.parts):
            raise SandboxSecurityError(f"invalid relative verdict path: {out_path}")
        dfd = _open_dir_chain_nofollow(root_dir, rel.parts[:-1], create=True)
        fname = rel.parts[-1]
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        dflags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        dfd = os.open(out_path.parent, dflags)
        fname = out_path.name
    tmp_name = f".verdict.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    tfd = -1
    try:
        try:
            st = os.lstat(fname, dir_fd=dfd)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                raise SandboxSecurityError(f"refusing to overwrite non-regular/hardlinked verdict target: {out_path}")
        except FileNotFoundError:
            pass
        wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        tfd = os.open(tmp_name, wflags, 0o600, dir_fd=dfd)
        with os.fdopen(tfd, "wb") as fh:
            tfd = -1
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, fname, src_dir_fd=dfd, dst_dir_fd=dfd)
    except Exception:
        if tfd >= 0:
            os.close(tfd)
        try:
            os.unlink(tmp_name, dir_fd=dfd)
        except OSError:
            pass
        raise
    finally:
        os.close(dfd)


def compute_verdict_hmac(
    secret_hex: str,
    *,
    task_id: str,
    passed: bool,
    assertions_run: int,
    run_nonce: str,
    candidate_patch_sha256: str,
) -> str:
    """Compute per-run verifier-only HMAC-SHA256 over canonical verdict payload bound to run_nonce and candidate digest."""
    if not isinstance(secret_hex, str) or not _HEX64_RE.match(secret_hex):
        raise SandboxSecurityError("verdict secret_hex must be 64 lowercase hex characters (32 bytes)")
    if not isinstance(run_nonce, str) or not _HEX64_RE.match(run_nonce):
        raise SandboxSecurityError("verdict run_nonce must be 64 lowercase hex characters")
    if not isinstance(candidate_patch_sha256, str) or not _HEX64_RE.match(candidate_patch_sha256):
        raise SandboxSecurityError("verdict candidate_patch_sha256 must be 64 lowercase hex characters")
    if not isinstance(passed, bool) or not isinstance(assertions_run, int) or isinstance(assertions_run, bool) or assertions_run < 1:
        raise SandboxSecurityError("invalid verdict passed/assertions_run fields")
    body = canonicalize_jcs({
        "ck_verifier_v1": True,
        "task_id": task_id,
        "passed": passed,
        "assertions_run": assertions_run,
        "run_nonce": run_nonce,
        "candidate_patch_sha256": candidate_patch_sha256,
    })
    key_buf = bytearray(bytes.fromhex(secret_hex))
    try:
        return hmac.new(bytes(key_buf), VERDICT_HMAC_DOMAIN + body, hashlib.sha256).hexdigest()
    finally:
        _zeroize_bytes(key_buf)


def verify_authenticated_verdict(
    verdict_payload: Mapping[str, Any] | bytes | Path | None,
    expected_task_id: str,
    secret_hex: str,
    *,
    expected_run_nonce: str,
    expected_candidate_patch_sha256: str,
    root_dir: Path | None = None,
) -> tuple[bool, int, str | None]:
    """Authenticate verifier verdict using bounded O_NOFOLLOW read, constant-time HMAC-SHA256, and nonce/digest binding."""
    if verdict_payload is None:
        return False, 0, "missing_verifier_verdict"
    if isinstance(verdict_payload, Path):
        try:
            verdict_payload = read_verdict_file_nofollow(verdict_payload, root_dir=root_dir, max_bytes=MAX_VERDICT_JSON_BYTES)
        except SandboxSecurityError:
            return False, 0, "unsafe_verifier_verdict_file"
    if isinstance(verdict_payload, (bytes, bytearray)) and len(verdict_payload) > MAX_VERDICT_JSON_BYTES:
        return False, 0, "oversized_verifier_verdict"
    if isinstance(verdict_payload, str) and len(verdict_payload.encode("utf-8")) > MAX_VERDICT_JSON_BYTES:
        return False, 0, "oversized_verifier_verdict"
    try:
        obj = loads_strict_ijson(verdict_payload) if isinstance(verdict_payload, (bytes, bytearray, str)) else dict(verdict_payload)
    except (JsonContractError, TypeError, ValueError):
        return False, 0, "malformed_verifier_verdict"
    if not isinstance(obj, dict) or set(obj.keys()) != _VERDICT_KEYS:
        return False, 0, "invalid_verifier_verdict_schema"
    if obj.get("ck_verifier_v1") is not True or obj.get("task_id") != expected_task_id:
        return False, 0, "invalid_verifier_verdict_binding"
    nonce_v, cand_dig_v = obj.get("run_nonce"), obj.get("candidate_patch_sha256")
    if not isinstance(nonce_v, str) or not _HEX64_RE.match(nonce_v) or not hmac.compare_digest(nonce_v, expected_run_nonce):
        return False, 0, "replayed_verdict_nonce"
    if not isinstance(cand_dig_v, str) or not _HEX64_RE.match(cand_dig_v) or not hmac.compare_digest(cand_dig_v, expected_candidate_patch_sha256):
        return False, 0, "mismatched_verdict_candidate_digest"
    n_assert, passed_v, supplied_mac = obj.get("assertions_run"), obj.get("passed"), obj.get("verdict_hmac")
    if not isinstance(passed_v, bool) or not isinstance(n_assert, int) or isinstance(n_assert, bool) or n_assert < 1 or not isinstance(supplied_mac, str) or not _HEX64_RE.match(supplied_mac):
        return False, 0, "invalid_verifier_verdict_fields"
    expected_mac = compute_verdict_hmac(
        secret_hex,
        task_id=expected_task_id,
        passed=passed_v,
        assertions_run=n_assert,
        run_nonce=expected_run_nonce,
        candidate_patch_sha256=expected_candidate_patch_sha256,
    )
    if not hmac.compare_digest(expected_mac, supplied_mac):
        return False, 0, "forged_verdict_hmac"
    return (passed_v, n_assert, None if passed_v else "verifier_verdict_failed")


def _strict_json_equal(actual: Any, expected: Any) -> bool:
    """Deep JSON equality that rejects Python bool/int conflation (True != 1, False != 0) at every nesting level."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_strict_json_equal(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(_strict_json_equal(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    return type(actual) is type(expected) and actual == expected


def evaluate_pure_cpu_host_oracle(
    *,
    oracle_dir: Path,
    task_id: str,
    cand_rc: int,
    stdout_bytes: bytes,
    stderr_bytes: bytes,
    stdout_truncated: bool = False,
    stderr_truncated: bool = False,
) -> tuple[bool, int] | None:
    """Evaluate evaluator-owned pure_cpu_oracle.json on the host (never trusting unverified candidate stdout)."""
    spec_path = oracle_dir / PURE_CPU_ORACLE_SPEC_NAME
    if not spec_path.exists() and not spec_path.is_symlink():
        return None
    raw = open_regular_nofollow(spec_path, root_dir=oracle_dir, max_bytes=262_144)
    spec = loads_strict_ijson(raw)
    if not isinstance(spec, dict) or spec.get("schema_version") != 1 or spec.get("task_id") != task_id:
        raise SandboxSecurityError("invalid pure_cpu_oracle.json header or task_id binding")
    exp_rc = spec.get("expected_exit_code", 0)
    assertions_run = spec.get("assertions_run")
    if (
        not isinstance(exp_rc, int)
        or isinstance(exp_rc, bool)
        or exp_rc < 0
        or exp_rc > 255
        or exp_rc == 137
        or not isinstance(assertions_run, int)
        or isinstance(assertions_run, bool)
        or assertions_run < 1
    ):
        raise SandboxSecurityError("pure_cpu_oracle.json requires expected_exit_code in 0..255 (excluding reserved timeout 137) and assertions_run >= 1")

    has_check = False
    ok = (cand_rc == exp_rc)
    # Fail closed unconditionally on stdout or stderr capture truncation.
    if stdout_truncated or stderr_truncated:
        ok = False
    if "expected_stdout_sha256" in spec:
        has_check = True
        exp_s256 = spec["expected_stdout_sha256"]
        if not isinstance(exp_s256, str) or not _HEX64_RE.match(exp_s256):
            raise SandboxSecurityError("invalid expected_stdout_sha256 in pure_cpu_oracle.json")
        ok = ok and hmac.compare_digest(hashlib.sha256(stdout_bytes).hexdigest(), exp_s256)
    if "expected_stdout_blake3" in spec:
        has_check = True
        exp_b3 = spec["expected_stdout_blake3"]
        if not isinstance(exp_b3, str) or not _HEX64_RE.match(exp_b3):
            raise SandboxSecurityError("invalid expected_stdout_blake3 in pure_cpu_oracle.json")
        ok = ok and hmac.compare_digest(blake3.blake3(stdout_bytes).hexdigest(), exp_b3)
    if "required_stdout_lines" in spec:
        has_check = True
        req_lines = spec["required_stdout_lines"]
        if not isinstance(req_lines, list) or not req_lines or not all(isinstance(x, str) for x in req_lines):
            raise SandboxSecurityError("required_stdout_lines must be a non-empty list of strings")
        out_lines = set(stdout_bytes.decode("utf-8", errors="replace").splitlines())
        ok = ok and all(ln in out_lines for ln in req_lines)
    if "expected_json_fields" in spec:
        has_check = True
        exp_fields = spec["expected_json_fields"]
        if not isinstance(exp_fields, dict) or not exp_fields:
            raise SandboxSecurityError("expected_json_fields must be a non-empty JSON object")
        try:
            parsed_out = loads_strict_ijson(stdout_bytes)
        except (JsonContractError, ValueError):
            ok = False
        else:
            ok = ok and isinstance(parsed_out, dict) and all(
                (k in parsed_out) and _strict_json_equal(parsed_out[k], v)
                for k, v in exp_fields.items()
            )
    if "forbidden_stderr_substrings" in spec:
        forb = spec["forbidden_stderr_substrings"]
        if not isinstance(forb, list) or not forb or not all(isinstance(x, str) and x for x in forb):
            raise SandboxSecurityError("forbidden_stderr_substrings must be a non-empty list of non-empty strings")
        has_check = True
        err_txt = stderr_bytes.decode("utf-8", errors="replace")
        ok = ok and not any(sub in err_txt for sub in forb)
    if not has_check:
        raise SandboxSecurityError("pure_cpu_oracle.json must declare at least one deterministic output assertion")
    return ok, assertions_run


def inspect_image_digest(image_ref: str, runner: Callable[[list[str], int], tuple[int, bytes, bytes]] | None = None) -> str:
    """Resolve immutable OCI digest via `podman image inspect`, failing closed on missing or all-zero digest."""
    _check_safe_token(image_ref, _OCI_IMAGE_RE, "image_ref")
    exec_fn = runner or _run_bounded
    rc, out, err = exec_fn(["podman", "image", "inspect", "--format", "{{.Digest}}", "--", image_ref], 15)
    dig = out.decode("utf-8", errors="ignore").strip().splitlines()[0].strip() if out.strip() else ""
    if rc != 0 or not _IMG_DIGEST_RE.match(dig) or dig == _ZERO_IMG_DIGEST:
        raise SandboxSecurityError(f"failed to resolve non-zero OCI digest for {image_ref!r}: rc={rc} {err.decode('utf-8','ignore')[:80]}")
    return dig


def sign_sandbox_receipt(unsigned_body: Mapping[str, Any], verifier_seed_hex: str) -> SandboxExecutionReceipt:
    seed = bytes.fromhex(verifier_seed_hex)
    signer = z32_encode(ed25519_pubkey_from_seed(seed))
    payload: dict[str, Any] = {k: v for k, v in unsigned_body.items() if k != "sig"}
    if payload.get("drill_run_nonce") is None:
        payload.pop("drill_run_nonce", None)
    elif not isinstance(payload["drill_run_nonce"], str) or not _DRILL_NONCE_RE.match(payload["drill_run_nonce"]):
        raise SandboxSecurityError("receipt.drill_run_nonce must be 32..128 lowercase hex characters")
    payload["signer_pubkey"] = signer
    pkeys = set(payload.keys()) | {"sig"}
    if not (_RECEIPT_KEYS <= pkeys <= (_RECEIPT_KEYS | _OPTIONAL_RECEIPT_KEYS)):
        raise SandboxSecurityError(f"receipt missing/extra keys: {sorted(pkeys ^ _RECEIPT_KEYS)}")
    try:
        assert_ijson_safe_integers(payload)
    except JsonContractError as exc:
        raise SandboxSecurityError(str(exc)) from exc
    sig = b64url_encode_nopad(ed25519_sign(seed, SANDBOX_RECEIPT_SIG_DOMAIN + canonicalize_jcs(payload)))
    return SandboxExecutionReceipt(**{**payload, "sig": sig, "errors": tuple(payload.get("errors", ()))})


def derive_sandbox_receipt_outcome(rec: Mapping[str, Any]) -> bool:
    """Validate canonical execution/isolation/cleanup invariants and derive coherent boolean pass outcome."""
    if not (
        rec.get("oracle_tamper") is False and rec.get("executed_in_candidate") is True
        and rec.get("verified_by_verifier") is True and rec.get("evaluator_owned_assertions") is True
        and rec.get("admin_port_isolated") is True and rec.get("cleanup_ok") is True
    ):
        raise SandboxSecurityError("sandbox receipt failed mandatory execution/isolation/cleanup invariants")
    verdict, cand_rc, ver_rc, asserts = rec.get("verdict"), rec.get("candidate_exit_code"), rec.get("verifier_exit_code"), rec.get("assertions_run")
    if not isinstance(verdict, str) or verdict not in VALID_SANDBOX_VERDICTS or verdict in {"oracle_tamper", "cleanup_failed"}:
        raise SandboxSecurityError(f"invalid or contradictory sandbox receipt verdict: {verdict!r}")
    if isinstance(cand_rc, bool) or not isinstance(cand_rc, int) or not (0 <= cand_rc <= 255):
        raise SandboxSecurityError(f"sandbox receipt candidate_exit_code out of [0, 255]: {cand_rc!r}")
    if isinstance(ver_rc, bool) or not isinstance(ver_rc, int) or ver_rc < 0:
        raise SandboxSecurityError(f"sandbox receipt verifier_exit_code invalid: {ver_rc!r}")
    if isinstance(asserts, bool) or not isinstance(asserts, int) or asserts < 0:
        raise SandboxSecurityError(f"sandbox receipt assertions_run invalid: {asserts!r}")
    derived = (verdict == "pass" and cand_rc != 137 and ver_rc == 0 and asserts >= 1)
    if not isinstance(rec.get("passed"), bool) or rec["passed"] is not derived:
        raise SandboxSecurityError(f"contradictory sandbox receipt passed={rec.get('passed')!r} vs derived={derived!r}")
    return derived


def verify_sandbox_receipt(receipt: SandboxExecutionReceipt | Mapping[str, Any], trusted_verifier_pubkeys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not trusted_verifier_pubkeys:
        raise SandboxSecurityError("trusted_verifier_pubkeys must be non-empty")
    rec = receipt.to_dict() if isinstance(receipt, SandboxExecutionReceipt) else dict(receipt)
    try:
        assert_ijson_safe_integers(rec)
    except JsonContractError as exc:
        raise SandboxSecurityError(str(exc)) from exc
    rkeys = set(rec.keys())
    if not (_RECEIPT_KEYS <= rkeys <= (_RECEIPT_KEYS | _OPTIONAL_RECEIPT_KEYS)):
        raise SandboxSecurityError("sandbox receipt failed closed-world schema key check")
    if "drill_run_nonce" in rec and (not isinstance(rec["drill_run_nonce"], str) or not _DRILL_NONCE_RE.match(rec["drill_run_nonce"])):
        raise SandboxSecurityError("receipt.drill_run_nonce must be 32..128 lowercase hex characters")
    for bk in ("oracle_tamper", "passed", "cleanup_ok", "executed_in_candidate", "verified_by_verifier", "evaluator_owned_assertions", "admin_port_isolated"):
        if not isinstance(rec[bk], bool): raise SandboxSecurityError(f"receipt.{bk} must be boolean")
    for ik in ("context_length", "verifier_exit_code", "candidate_exit_code", "assertions_run"):
        if not isinstance(rec[ik], int) or isinstance(rec[ik], bool): raise SandboxSecurityError(f"receipt.{ik} must be integer")
    if rec["assertions_run"] < 0 or not _IMG_DIGEST_RE.match(str(rec["candidate_image_digest"])) or rec["candidate_image_digest"] == _ZERO_IMG_DIGEST:
        raise SandboxSecurityError("invalid assertions_run or non-zero candidate_image_digest required")
    if rec["verifier_image_digest"] != "none" and (not _IMG_DIGEST_RE.match(str(rec["verifier_image_digest"])) or rec["verifier_image_digest"] == _ZERO_IMG_DIGEST):
        raise SandboxSecurityError("invalid or zeroed verifier_image_digest")
    for hk in ("suite_seal_sha256", "oracle_manifest_sha256", "candidate_patch_sha256", "base_model_sha256", "decoding_config_sha256"):
        if not _HEX64_RE.match(str(rec[hk])) or rec[hk] == _ZERO_HEX64:
            raise SandboxSecurityError(f"receipt.{hk} requires non-zero 64-hex digest")
    for ok in ("adapter_sha256", "retrieval_pack_sha256"):
        if rec[ok] != "none" and (not _HEX64_RE.match(str(rec[ok])) or rec[ok] == _ZERO_HEX64):
            raise SandboxSecurityError(f"receipt.{ok} must be 'none' or non-zero 64-hex digest")
    for dk in ("stdout_blake3", "stderr_blake3", "salted_oracle_manifest_blake3"):
        if not isinstance(rec[dk], str) or not _HEX64_RE.match(rec[dk]):
            raise SandboxSecurityError(f"receipt.{dk} must be a 64-hex digest")
    if not isinstance(rec["oracle_salt"], str) or not _HEX32_RE.match(rec["oracle_salt"]):
        raise SandboxSecurityError("receipt.oracle_salt must be a 32-hex nonce")
    signer, sig_str = rec["signer_pubkey"], rec["sig"]
    if not isinstance(signer, str) or signer not in trusted_verifier_pubkeys or not isinstance(sig_str, str):
        raise SandboxSecurityError(f"untrusted or missing receipt signer_pubkey: {signer!r}")
    unsigned = {k: v for k, v in rec.items() if k != "sig"}
    try:
        ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig_str), SANDBOX_RECEIPT_SIG_DOMAIN + canonicalize_jcs(unsigned))
    except CryptoContractError as exc:
        raise SandboxSecurityError(f"invalid sandbox receipt signature: {exc}") from exc
    return rec


def _run_bounded_ex(cmd: list[str], timeout_s: int, max_bytes: int = MAX_CAPTURED_OUTPUT_BYTES) -> tuple[int, bytes, bytes, bool, bool]:
    """Run cmd with bounded stdout/stderr capture, draining pipes to EOF and reporting exact truncation flags."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, data="out")
    sel.register(proc.stderr, selectors.EVENT_READ, data="err")
    bufs = {"out": bytearray(), "err": bytearray()}
    trunc = {"out": False, "err": False}
    deadline, timed_out = time.monotonic() + timeout_s, False
    try:
        while sel.get_map():
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                try: os.killpg(proc.pid, signal.SIGKILL)
                except OSError: proc.kill()
                break
            for key, _ in sel.select(timeout=min(rem, 0.25)):
                chunk = os.read(key.fileobj.fileno(), 65_536)  # type: ignore[union-attr]
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                buf = bufs[key.data]
                if len(buf) < max_bytes:
                    take = min(len(chunk), max_bytes - len(buf))
                    buf.extend(chunk[:take])
                    if take < len(chunk):
                        trunc[key.data] = True
                else:
                    trunc[key.data] = True
        rc = 137 if timed_out else proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        if timed_out: proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except OSError: proc.kill()
        proc.wait(); rc = 137
    finally:
        sel.close(); proc.stdout.close(); proc.stderr.close()
    return rc, bytes(bufs["out"]), bytes(bufs["err"]), trunc["out"], trunc["err"]


def _run_bounded(cmd: list[str], timeout_s: int, max_bytes: int = MAX_CAPTURED_OUTPUT_BYTES) -> tuple[int, bytes, bytes]:
    rc, out, err, _, _ = _run_bounded_ex(cmd, timeout_s, max_bytes=max_bytes)
    return rc, out, err


def execute_sandbox_plan(
    config: SandboxConfig, *, example_id: str, patch_bytes: bytes, verifier_signing_seed_hex: str,
    arm: str = "synthetic", context_length: int = 4096, suite_id: str = "synthetic-v1",
    suite_seal_sha256: str = "1" * 64, base_model_sha256: str = "2" * 64,
    adapter_sha256: str = "none", retrieval_pack_sha256: str = "none", decoding_config_sha256: str = "3" * 64,
    candidate_image_digest: str | None = None, verifier_image_digest: str | None = None,
    eval_command: Sequence[str] = ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"),
    runner: Callable[[list[str], int], tuple[Any, ...]] | None = None,
    verifier_verdict_fn: Callable[[str, SandboxCommandPlan, int], Mapping[str, Any] | bytes | None] | None = None,
    pure_cpu_oracle_fn: Callable[[Path, OracleManifest, bytes, int, bytes, bytes], tuple[bool, int]] | None = None,
    readiness_retries: int = 10, readiness_delay_sec: float = 0.05,
    drill_run_nonce: str | None = None,
) -> SandboxExecutionReceipt:
    """Orchestrate two-container execution with live image-digest inspection, verifier-only HMAC verdicts, and host pure_cpu oracle verification."""
    pre_oracle = snapshot_oracle_digests(config.oracle_dir)
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    def _exec_with_trunc(cmd: list[str], timeout_s: int) -> tuple[int, bytes, bytes, bool, bool]:
        if runner is None:
            return _run_bounded_ex(cmd, timeout_s)
        res = runner(cmd, timeout_s)
        if len(res) == 5:
            rc_v, out_v, err_v, out_t, err_t = res
            return int(rc_v), bytes(out_v), bytes(err_v), bool(out_t), bool(err_t)
        if len(res) == 3:
            rc_v, out_v, err_v = res
            out_b, err_b = bytes(out_v), bytes(err_v)
            out_t = len(out_b) > MAX_CAPTURED_OUTPUT_BYTES
            err_t = len(err_b) > MAX_CAPTURED_OUTPUT_BYTES
            if out_t:
                out_b = out_b[:MAX_CAPTURED_OUTPUT_BYTES]
            if err_t:
                err_b = err_b[:MAX_CAPTURED_OUTPUT_BYTES]
            return int(rc_v), out_b, err_b, out_t, err_t
        raise SandboxSecurityError(f"runner must return a 3-tuple or 5-tuple, got length {len(res)}")

    def _exec_simple(cmd: list[str], timeout_s: int) -> tuple[int, bytes, bytes]:
        rc_v, out_v, err_v, _, _ = _exec_with_trunc(cmd, timeout_s)
        return rc_v, out_v, err_v

    cand_dig = candidate_image_digest if candidate_image_digest else inspect_image_digest(config.resolved_candidate_image(), runner=_exec_simple)
    if cand_dig == _ZERO_IMG_DIGEST or not _IMG_DIGEST_RE.match(cand_dig):
        raise SandboxSecurityError(f"candidate_image_digest must be resolved non-zero sha256 digest, got {cand_dig!r}")
    if config.task_mode == "pubky_testnet":
        ver_dig = verifier_image_digest if verifier_image_digest else inspect_image_digest(config.verifier_image, runner=_exec_simple)
        if ver_dig == _ZERO_IMG_DIGEST or not _IMG_DIGEST_RE.match(ver_dig):
            raise SandboxSecurityError(f"verifier_image_digest must be resolved non-zero sha256 digest, got {ver_dig!r}")
    else:
        ver_dig = "none"

    verdict_secret_buf = bytearray(secrets.token_bytes(32))
    verdict_secret_hex = bytes(verdict_secret_buf).hex()
    run_nonce = secrets.token_hex(32)
    stage_root = patch_dir = verdict_key_file = plan = None
    ver_rc, cand_rc, stdout_b, stderr_b, raw_verdict = 0, 1, b"", b"", None
    stdout_trunc = stderr_trunc = False
    executed_in_cand = verified_by_ver = False
    run_errors, cleanup_errors = [], []

    try:
        stage_root = Path(tempfile.mkdtemp(prefix="ck-sandbox-stage-"))
        os.chmod(stage_root, 0o700)
        patch_dir = stage_root / "patch"; patch_dir.mkdir(mode=0o700)
        write_regular_nofollow(patch_dir / "candidate.patch", patch_bytes, root_dir=patch_dir, mode=0o444)
        os.chmod(patch_dir, 0o555)
        manifest_file = stage_root / "oracle.sha256.json"
        write_regular_nofollow(manifest_file, json.dumps(pre_oracle.to_dict(), sort_keys=True).encode(), root_dir=stage_root, mode=0o444)
        if config.task_mode == "pubky_testnet":
            verdict_key_file = stage_root / "verdict.key"
            write_regular_nofollow(verdict_key_file, verdict_secret_hex.encode("ascii"), root_dir=stage_root, mode=0o400)
            if os.geteuid() == 0:
                os.chown(verdict_key_file, VERIFIER_UID, VERIFIER_UID)
        plan = build_sandbox_plan(
            config,
            oracle_manifest_path=manifest_file,
            staged_patch_dir=patch_dir,
            verdict_key_path=verdict_key_file,
            run_nonce=run_nonce,
            candidate_patch_sha256=patch_sha,
            candidate_image_digest=cand_dig,
            eval_command=eval_command,
        )

        if config.task_mode == "pubky_testnet":
            assert plan.network_create_cmd and plan.verifier_cmd and plan.verifier_ready_cmd
            nrc, _, nerr = _exec_simple(plan.network_create_cmd, 15)
            if nrc != 0:
                ver_rc = nrc; run_errors.append(f"network_create_failed: rc={nrc} {nerr.decode('utf-8','ignore')[:80]}")
            else:
                vrc, _, verr = _exec_simple(plan.verifier_cmd, 30)
                if vrc != 0:
                    ver_rc = vrc; run_errors.append(f"verifier_start_failed: rc={vrc} {verr.decode('utf-8','ignore')[:80]}")
                else:
                    for _ in range(max(1, readiness_retries)):
                        if _exec_simple(plan.verifier_ready_cmd, 10)[0] == 0:
                            verified_by_ver = True; break
                        if readiness_delay_sec > 0: time.sleep(readiness_delay_sec)
                    if not verified_by_ver:
                        ver_rc = 69; run_errors.append("verifier_readiness_failed")
        else:
            verified_by_ver = True

        if verified_by_ver:
            executed_in_cand = True
            cand_rc, stdout_b, stderr_b, stdout_trunc, stderr_trunc = _exec_with_trunc(plan.candidate_cmd, plan.timeout_sec)
            if stdout_trunc:
                run_errors.append("stdout_truncated")
            if stderr_trunc:
                run_errors.append("stderr_truncated")
            if cand_rc != 137 and not stdout_trunc and not stderr_trunc:
                if verifier_verdict_fn is not None:
                    if cand_rc == 0:
                        raw_verdict = verifier_verdict_fn(verdict_secret_hex, plan, cand_rc)
                elif (
                    plan.verifier_name is not None
                    and plan.verifier_verdict_emit_cmd is not None
                    and plan.verifier_verdict_read_cmd is not None
                ):
                    emit_cmd = [*plan.verifier_verdict_emit_cmd, "--candidate-rc", str(cand_rc)]
                    verc, _, veerr, _, _ = _exec_with_trunc(emit_cmd, 30)
                    if verc != 0:
                        ver_rc = verc
                        run_errors.append(f"verifier_verdict_emit_failed: rc={verc} {veerr.decode('utf-8','ignore')[:80]}")
                    else:
                        vfrc, vfout, vferr, vfout_t, _ = _exec_with_trunc(plan.verifier_verdict_read_cmd, 10)
                        if vfrc != 0:
                            ver_rc = vfrc
                            run_errors.append(f"verifier_verdict_read_failed: rc={vfrc} {vferr.decode('utf-8','ignore')[:80]}")
                            raw_verdict = None
                        elif vfout_t:
                            ver_rc = 1
                            run_errors.append("oversized_verifier_verdict")
                            raw_verdict = None
                        else:
                            raw_verdict = vfout
                elif config.task_mode == "pure_cpu":
                    host_oracle_res: tuple[bool, int] | None = None
                    try:
                        if pure_cpu_oracle_fn is not None:
                            host_oracle_res = pure_cpu_oracle_fn(config.oracle_dir, pre_oracle, patch_bytes, cand_rc, stdout_b, stderr_b)
                        else:
                            host_oracle_res = evaluate_pure_cpu_host_oracle(
                                oracle_dir=config.oracle_dir,
                                task_id=config.task_id,
                                cand_rc=cand_rc,
                                stdout_bytes=stdout_b,
                                stderr_bytes=stderr_b,
                                stdout_truncated=stdout_trunc,
                                stderr_truncated=stderr_trunc,
                            )
                    except (SandboxSecurityError, JsonContractError, ValueError) as exc:
                        run_errors.append(f"pure_cpu_oracle_error: {exc}")
                        host_oracle_res = None
                    if host_oracle_res is not None:
                        h_passed, h_asserts = host_oracle_res
                        if isinstance(h_passed, bool) and isinstance(h_asserts, int) and not isinstance(h_asserts, bool) and h_asserts >= 1:
                            h_mac = compute_verdict_hmac(
                                verdict_secret_hex,
                                task_id=config.task_id,
                                passed=h_passed,
                                assertions_run=h_asserts,
                                run_nonce=run_nonce,
                                candidate_patch_sha256=patch_sha,
                            )
                            host_verdict_dir = stage_root / "verdict"
                            host_verdict_dir.mkdir(mode=0o700, exist_ok=True)
                            host_verdict_path = host_verdict_dir / "verdict.json"
                            write_verdict_atomic_nofollow(
                                {
                                    "ck_verifier_v1": True,
                                    "task_id": config.task_id,
                                    "passed": h_passed,
                                    "assertions_run": h_asserts,
                                    "run_nonce": run_nonce,
                                    "candidate_patch_sha256": patch_sha,
                                    "verdict_hmac": h_mac,
                                },
                                host_verdict_path,
                                root_dir=stage_root,
                            )
                            raw_verdict = read_verdict_file_nofollow(host_verdict_path, root_dir=stage_root)
                        else:
                            run_errors.append("invalid_pure_cpu_oracle_result")
    finally:
        for ccmd in (plan.cleanup_cmds if plan is not None else ()):
            try:
                crc, _, cerr = _exec_simple(ccmd, 15)
                if crc != 0: cleanup_errors.append(f"cleanup_failed({' '.join(ccmd[:3])}): rc={crc} {cerr.decode('utf-8','ignore')[:60]}")
            except Exception as exc:
                cleanup_errors.append(f"cleanup_exception({' '.join(ccmd[:3])}): {exc}")
        if verdict_key_file is not None and (verdict_key_file.exists() or verdict_key_file.is_symlink()):
            try:
                os.chmod(verdict_key_file, 0o600)
                write_regular_nofollow(verdict_key_file, b"\x00" * 64, root_dir=stage_root, mode=0o600)
                verdict_key_file.unlink()
            except Exception as exc:
                cleanup_errors.append(f"verdict_key_cleanup_failed: {exc}")
        _zeroize_bytes(verdict_secret_buf)
        if patch_dir is not None and patch_dir.exists():
            try:
                os.chmod(patch_dir, 0o700)
            except OSError as exc:
                cleanup_errors.append(f"patch_dir_cleanup_failed: {exc}")
        if stage_root is not None and stage_root.exists():
            try:
                shutil.rmtree(stage_root)
            except Exception as exc:
                cleanup_errors.append(f"stage_cleanup_failed: {exc}")

    ok_oracle, oracle_errs = verify_oracle_integrity(config.oracle_dir, pre_oracle)
    should_verify_verdict = executed_in_cand and cand_rc != 137 and not stdout_trunc and not stderr_trunc and ver_rc == 0 and (raw_verdict is not None or cand_rc == 0)
    verdict_ok, assertions_run, v_err = (
        verify_authenticated_verdict(
            raw_verdict,
            config.task_id,
            verdict_secret_hex,
            expected_run_nonce=run_nonce,
            expected_candidate_patch_sha256=patch_sha,
        )
        if should_verify_verdict
        else (False, 0, None)
    )
    if v_err: run_errors.append(v_err)
    cleanup_ok, all_errors = (not cleanup_errors), (run_errors + cleanup_errors + oracle_errs)
    verdict, passed = (
        ("oracle_tamper", False) if not ok_oracle else
        ("hard_fail", False) if not (verified_by_ver and executed_in_cand) else
        ("timeout", False) if cand_rc == 137 else
        ("cleanup_failed", False) if not cleanup_ok else
        ("pass", True) if (ver_rc == 0 and verdict_ok and not stdout_trunc and not stderr_trunc and (verifier_verdict_fn is None or cand_rc == 0)) else ("hard_fail", False)
    )
    salt = secrets.token_hex(16)
    return sign_sandbox_receipt({
        "example_id": example_id, "task_id": config.task_id, "arm": arm, "context_length": context_length,
        "suite_id": suite_id, "suite_seal_sha256": suite_seal_sha256, "oracle_manifest_sha256": pre_oracle.aggregate_sha256,
        "candidate_patch_sha256": patch_sha, "base_model_sha256": base_model_sha256, "adapter_sha256": adapter_sha256,
        "retrieval_pack_sha256": retrieval_pack_sha256, "decoding_config_sha256": decoding_config_sha256,
        "candidate_image_digest": cand_dig, "verifier_image_digest": ver_dig, "oracle_salt": salt,
        "salted_oracle_manifest_blake3": blake3.blake3((salt + ":" + pre_oracle.aggregate_blake3).encode()).hexdigest(),
        "verifier_exit_code": ver_rc, "candidate_exit_code": cand_rc,
        "stdout_blake3": blake3.blake3(stdout_b).hexdigest(), "stderr_blake3": blake3.blake3(stderr_b).hexdigest(),
        "assertions_run": assertions_run, "cleanup_ok": cleanup_ok, "passed": passed, "verdict": verdict,
        "oracle_tamper": not ok_oracle, "executed_in_candidate": executed_in_cand, "verified_by_verifier": verified_by_ver,
        "evaluator_owned_assertions": True,
        "admin_port_isolated": (config.admin_bind == "127.0.0.1:6288" and not FORBIDDEN_BRIDGE_PORTS.intersection(config.expose_bridge_ports)),
        "errors": all_errors,
        **({"drill_run_nonce": drill_run_nonce} if drill_run_nonce is not None else {}),
    }, verifier_signing_seed_hex)


def scrub_patch_4view(text: str, private_answers: Sequence[str] = ()) -> list[str]:
    """Delegate four-view SCRUB-01..SCRUB-08 patch screening to the single canonical ck_runtime.scrub engine."""
    try:
        findings, _ = CANONICAL_SCRUB_ENGINE(text, private_oracle_answers=private_answers)
    except _canonical_scrub.ScrubContainmentError:
        return ["SCRUB-06:containment"]
    hits: list[str] = []
    for f in findings:
        tag = f"{f.rule_id}:{f.view}" if f.rule_id in {"SCRUB-06", "SCRUB-08"} else f.rule_id
        if tag not in hits:
            hits.append(tag)
    return hits


def _minhash_sig(text: str) -> tuple[int, ...]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    k = min(MINHASH_SHINGLE_K, len(words)) if words else 0
    shingles = {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)} if k > 0 else {""}
    return tuple(min(int.from_bytes(blake3.blake3(f"mh:{p}:".encode() + s.encode()).digest()[:8], "little") for s in shingles) for p in range(MINHASH_NUM_PERMS))


def evaluate_synthetic_batch(
    submissions: Sequence[Mapping[str, Any]], receipts_by_id: Mapping[str, SandboxExecutionReceipt | Mapping[str, Any]], *,
    trusted_verifier_pubkeys: frozenset[str] | set[str], quarantine_path: Path, selection_report_path: Path,
    sealed_reference_texts: Sequence[str], private_oracle_answers: Sequence[str] = (),
    scrub_fn: Callable[[str], list[Any]] | None = None, decontam_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Fail-closed OL11 synthetic ingestion requiring non-empty sealed_reference_texts and verified signed receipts."""
    if not trusted_verifier_pubkeys:
        raise SandboxSecurityError("trusted_verifier_pubkeys is required")
    sealed_shingles = [
        {" ".join(w[i : i + 5]) for i in range(len(w) - 4)}
        for txt in (sealed_reference_texts or ()) if isinstance(txt, str) and txt.strip()
        for w in [re.findall(r"[a-z0-9_]+", txt.lower())] if len(w) >= 5
    ]
    if not sealed_shingles:
        raise ValueError("sealed_reference_texts must contain at least one non-empty sealed reference (>= 5 tokens)")

    by_spec: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sub in submissions: by_spec[str(sub["task_spec_id"])].append(sub)
    contradicting_ids: dict[str, list[str]] = {}
    for group in by_spec.values():
        if len(group) >= 2 and len({str(s["expected_output_hash"]) for s in group if s.get("expected_output_hash")}) > 1:
            ids = sorted(str(s["example_id"]) for s in group)
            for eid in ids: contradicting_ids[eid] = [o for o in ids if o != eid]

    q_rows, r_rows, prelim, seen_hashes, accepted_mh = [], [], [], set(), []
    def _log(eid: str, sid: str, status: str, reason: str, **extra: Any) -> None:
        r_rows.append({"example_id": eid, "task_spec_id": sid, "status": status, "reason": reason, **extra})

    for sub in submissions:
        eid, spec_id, patch_sha = str(sub["example_id"]), str(sub["task_spec_id"]), str(sub.get("patch_sha256", ""))
        pos_tags, author_ok = int(sub.get("positive_tags", 0)), bool(sub.get("author_approved", False))
        if eid in contradicting_ids:
            q_rows.append({"example_id": eid, "task_spec_id": spec_id, "reason": "case_c_conflict", "contradicting_ids": contradicting_ids[eid], "positive_tags_ignored": pos_tags})
            _log(eid, spec_id, "quarantined", "case_c_conflict"); continue
        try: evaluate_spdx_no_denied_leaves(str(sub.get("license_spdx", "")), category="third_party_code")
        except SpdxError as exc: _log(eid, spec_id, "rejected", "spdx_reject", detail=str(exc)); continue
        if not _COMMIT_SHA_RE.match(str(sub.get("origin_commit_sha", ""))):
            _log(eid, spec_id, "rejected", "spdx_reject", detail="missing 40-hex origin_commit_sha"); continue

        patch_text = sub.get("patch_text")
        if not isinstance(patch_text, str) or not patch_text.strip() or hashlib.sha256(patch_text.encode()).hexdigest() != patch_sha:
            _log(eid, spec_id, "rejected", "case_a_bypass_blocked", detail="missing patch_text or sha256 mismatch"); continue
        if scrub_patch_4view(patch_text, private_oracle_answers) or (scrub_fn is not None and scrub_fn(patch_text)):
            _log(eid, spec_id, "rejected", "scrub_reject"); continue
        words = re.findall(r"[a-z0-9_]+", patch_text.lower())
        cand_s = {" ".join(words[i : i + 5]) for i in range(max(0, len(words) - 4))}
        if any(cand_s and (len(cand_s & rs) / len(cand_s | rs)) >= 0.15 for rs in sealed_shingles) or (decontam_fn is not None and not decontam_fn(patch_text)):
            _log(eid, spec_id, "rejected", "decontam_hit"); continue

        raw_rec = receipts_by_id.get(eid)
        if raw_rec is None: _log(eid, spec_id, "rejected", "case_a_bypass_blocked"); continue
        try: rec = verify_sandbox_receipt(raw_rec, trusted_verifier_pubkeys)
        except SandboxSecurityError as exc: _log(eid, spec_id, "rejected", "case_a_bypass_blocked", detail=str(exc)); continue

        if not (rec["example_id"] == eid and rec["task_id"] == spec_id and rec["candidate_patch_sha256"] == patch_sha and rec["executed_in_candidate"] and rec["verified_by_verifier"] and rec["evaluator_owned_assertions"] and rec["admin_port_isolated"]):
            _log(eid, spec_id, "rejected", "case_a_bypass_blocked"); continue
        if rec["oracle_tamper"] or rec["verdict"] == "oracle_tamper":
            q_rows.append({"example_id": eid, "task_spec_id": spec_id, "reason": "oracle_tamper"})
            _log(eid, spec_id, "quarantined", "oracle_tamper"); continue
        if not (rec["passed"] and rec["cleanup_ok"] and rec["assertions_run"] >= 1 and rec["verifier_exit_code"] == 0 and 0 <= rec["candidate_exit_code"] <= 255 and rec["candidate_exit_code"] != 137 and rec["verdict"] == "pass"):
            qr = "case_c_conflict" if (pos_tags > 0 or author_ok) else "verifier_fail"
            q_rows.append({"example_id": eid, "task_spec_id": spec_id, "reason": qr, "positive_tags_ignored": pos_tags, "author_approved_ignored": author_ok})
            _log(eid, spec_id, "quarantined", qr); continue

        mh = _minhash_sig(patch_text)
        if patch_sha in seen_hashes or any((sum(1 for a, b in zip(mh, p) if a == b) / MINHASH_NUM_PERMS) >= MINHASH_THRESHOLD for p in accepted_mh):
            _log(eid, spec_id, "rejected", "duplicate"); continue
        seen_hashes.add(patch_sha); accepted_mh.append(mh); prelim.append(sub)

    accepted_ids: list[str] = []
    if len(prelim) >= 3:
        cap, counts = max(1, int(len(prelim) * MAX_CONTRIBUTOR_SHARE)), defaultdict(int)
        for sub in prelim:
            eid, sid, contrib = str(sub["example_id"]), str(sub["task_spec_id"]), str(sub.get("contributor_pubkey", "unknown"))
            if counts[contrib] >= cap: _log(eid, sid, "rejected", "diversity_cap_exceeded")
            else: counts[contrib] += 1; accepted_ids.append(eid); _log(eid, sid, "accepted", "accepted")
    else:
        for sub in prelim: accepted_ids.append(str(sub["example_id"])); _log(str(sub["example_id"]), str(sub["task_spec_id"]), "accepted", "accepted")

    q_b = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in q_rows).encode()
    s_b = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in r_rows).encode()
    write_regular_nofollow(quarantine_path, q_b); write_regular_nofollow(selection_report_path, s_b)
    return {
        "accepted_ids": accepted_ids, "quarantined_ids": [r["example_id"] for r in q_rows],
        "quarantined_conflict_count": sum(1 for r in q_rows if r["reason"] == "case_c_conflict"),
        "quarantine_path": str(quarantine_path), "quarantine_sha256": hashlib.sha256(q_b).hexdigest(),
        "selection_report_path": str(selection_report_path), "selection_report_sha256": hashlib.sha256(s_b).hexdigest(),
        "report_rows": r_rows,
    }
