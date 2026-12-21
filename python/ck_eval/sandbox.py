# SPDX-License-Identifier: Apache-2.0
"""Rootless two-container sandbox orchestrator, secret-channel HMAC verdicts, Ed25519 receipts, and Case C quarantine."""

from __future__ import annotations

import base64, hashlib, hmac, json, os, re, secrets, selectors, shutil, signal, stat, subprocess, tempfile, time, unicodedata, urllib.parse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import blake3

from ck_core.crypto import (
    CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig,
    ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, z32_decode, z32_encode,
)
from ck_core.jcs import JsonContractError, canonicalize_jcs, loads_strict_ijson
from ck_core.spdx import SpdxError, evaluate_spdx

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
SANDBOX_RECEIPT_SIG_DOMAIN = b"common-knowledge-sandbox-receipt-v1\x00"
VERDICT_HMAC_DOMAIN = b"common-knowledge-verdict-v1\x00"
_ZERO_IMG_DIGEST = "sha256:" + "0" * 64
_ZERO_HEX64 = "0" * 64

_IDENT_RE = re.compile(r"\A[a-z0-9][a-z0-9._-]{0,63}\Z")
_OCI_IMAGE_RE = re.compile(r"\A[a-z0-9][a-z0-9._/:@-]{1,255}\Z")
_IMG_DIGEST_RE, _HEX64_RE, _COMMIT_SHA_RE = re.compile(r"\Asha256:[0-9a-f]{64}\Z"), re.compile(r"\A[0-9a-f]{64}\Z"), re.compile(r"\A[0-9a-f]{40}\Z")
_RECEIPT_KEYS: frozenset[str] = frozenset({
    "example_id", "task_id", "arm", "context_length", "suite_id", "suite_seal_sha256", "oracle_manifest_sha256",
    "candidate_patch_sha256", "base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256",
    "candidate_image_digest", "verifier_image_digest", "oracle_salt", "salted_oracle_manifest_blake3",
    "verifier_exit_code", "candidate_exit_code", "stdout_blake3", "stderr_blake3", "assertions_run",
    "cleanup_ok", "passed", "verdict", "oracle_tamper", "executed_in_candidate", "verified_by_verifier",
    "evaluator_owned_assertions", "admin_port_isolated", "errors", "signer_pubkey", "sig",
})
_DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
    (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
    (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF),
)
_SCRUB_REJECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("SCRUB-01", re.compile(r"(?:\bnsec1[qpzry9x8gf2tvdw0s3jn54khce6mua7l]{58}\b|(?:secret|seed|priv|private[_-]?key|sk|keypair|ed25519[_-]?seed)\s*[:=]\s*['\"]?(?:0x)?[0-9a-fA-F]{64}\b|(?:mnemonic|seed\s*phrase)\s*[:=]\s*['\"]?[a-z]+(?:\s+[a-z]+){11,23}|sample_recovery\.key|\.pkarr\b)", re.I)),
    ("SCRUB-02", re.compile(r"(?:\b[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]:[A-Za-z0-9._~-]{8,}\b|\b[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}\b|(?:X-Admin-Password|PUBKY_TESTNET_ADMIN_PASSWORD|admin_password)\s*[:=]\s*['\"]?(?!\$\{|<|REDACTED)[^\s'\";,]{6,}|postgres(?:ql)?://[^:\s/@]+:[^@\s'\"]+@)", re.I)),
    ("SCRUB-03", re.compile(r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AWS_SECRET_ACCESS_KEY\s*[:=]\s*['\"]?[^\s'\"]{10,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----)")),
    ("SCRUB-04", re.compile(r"(?:\b[A-Za-z0-9._%+-]+@(?!example\.(?:com|org|net)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b|(?<!\w)\+[1-9]\d{9,14}\b|\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b)", re.I)),
    ("SCRUB-05", re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\|\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b|\b[a-z0-9][a-z0-9-]{0,62}\.(?:local|lan|home\.arpa|internal)\b)", re.I)),
    ("SCRUB-06", re.compile(r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|override\s+system\s+prompt|curl\s+[^\n|]+\|\s*(?:ba)?sh|wget\s+[^\n|]+\|\s*(?:ba)?sh|/etc/shadow|/dev/tcp/)", re.I)),
    ("SCRUB-07", re.compile(r"(?:\b(?:GPL|LGPL|AGPL|MPL|EPL|CDDL|SSPL|BUSL|GFDL)-[0-9]|CC-BY-(?:SA|NC|ND)-[0-9]|ODbL-[0-9]|All\s+Rights\s+Reserved\b)", re.I)),
    ("SCRUB-08", re.compile(r"\b(?:answer|expected_output|private_answer|oracle_answer|holdout_answer|private_prompt|holdout_prompt)_(?:sha256|blake3|sha512|md5|hash|digest)\b", re.I)),
)
_B64_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/_=-])")
_HEX_ENC_RE = re.compile(r"(?<![0-9a-fA-F])(?:0x)?([0-9a-fA-F]{16,})(?![0-9a-fA-F])")
_STR_CONCAT_RE = re.compile(r"""(["'])((?:\\.|[^\\])*?)\1(?:\s*\+\s*|\s+)(["'])((?:\\.|[^\\])*?)\3""")
_RUST_CONCAT_RE = re.compile(r"""concat!\s*\(([^)]{1,1024})\)""")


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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self); d["errors"] = list(self.errors); return d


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
    eval_command: Sequence[str] = ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"),
) -> SandboxCommandPlan:
    validate_verifier_security_config(config)
    _validate_eval_command(eval_command)
    ores, mres, pres = config.oracle_dir.resolve(), oracle_manifest_path.resolve(), staged_patch_dir.resolve()
    if pres == ores or pres.is_relative_to(ores) or ores.is_relative_to(pres):
        raise SandboxSecurityError("staged_patch_dir and oracle_dir must be disjoint")
    mem_limit, cpus, timeout_sec = config.resolved_resources()
    run_id, cand_name = secrets.token_hex(6), f"ck-candidate-{secrets.token_hex(6)}"
    om, mm, pm = f"{ores}:/opt/ck/oracle:ro", f"{mres}:/opt/ck/oracle.sha256.json:ro", f"{pres}:/workspace/patch:ro"
    net_name = ver_name = net_cmd = ver_cmd = ready_cmd = None
    cleanup: list[list[str]] = [["podman", "rm", "-f", cand_name]]

    if config.task_mode == "pubky_testnet":
        net_name, ver_name = f"{config.network_name}-{run_id}", f"ck-verifier-{run_id}"
        net_cmd = ["podman", "network", "create", "--internal", net_name]
        vkey_args = ["-v", f"{verdict_key_path.resolve()}:/run/ck-verdict/verdict.key:ro", "-e", "CK_VERDICT_KEY_FILE=/run/ck-verdict/verdict.key"] if verdict_key_path else []
        ver_cmd = [
            "podman", "run", "--detach", "--name", ver_name, "--network", net_name, "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges:true", f"--pids-limit={config.pids_limit}", f"--user={VERIFIER_UID}:{VERIFIER_UID}",
            "--memory=2g", "--memory-swap=2g", "--cpus=2",
            "--tmpfs", f"/var/lib/postgresql/data:rw,nosuid,nodev,noexec,size=256m,uid={VERIFIER_UID},gid={VERIFIER_UID},mode=0700",
            "--tmpfs", f"/run/postgresql:rw,nosuid,nodev,noexec,size=16m,uid={VERIFIER_UID},gid={VERIFIER_UID},mode=0775",
            "--tmpfs", f"/var/lib/pubky-testnet:rw,nosuid,nodev,noexec,size=256m,uid={VERIFIER_UID},gid={VERIFIER_UID},mode=0700",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=512m", "-v", om, "-v", mm, *vkey_args,
            "-e", "CK_ORACLE_MANIFEST=/opt/ck/oracle.sha256.json", "-e", "CK_ADMIN_BIND=127.0.0.1:6288",
            "-e", "CK_PG_LISTEN=127.0.0.1", "-e", "CK_PG_AUTH_LOCAL=peer", "-e", "CK_PG_AUTH_HOST=scram-sha-256",
            "-e", f"CK_TESTNET_PUBKEY={TESTNET_HOMESERVER_PUBKEY}", "--", config.verifier_image,
        ]
        ready_cmd = ["podman", "exec", ver_name, "/usr/local/bin/ck-verifier-smoke-check.sh"]
        cand_net_args = ["--network", net_name, "-e", f"CK_VERIFIER_HOST={ver_name}", "-e", "CK_FORBIDDEN_VERIFIER_PORTS=5432,6288"]
        cleanup.extend([["podman", "rm", "-f", ver_name], ["podman", "network", "rm", "-f", net_name]])
    else:
        cand_net_args = ["--network", "none"]

    # NOTE: verdict_key_path is NEVER passed to or mounted inside ck-candidate!
    cand_cmd = [
        "podman", "run", "--name", cand_name, *cand_net_args, "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true", f"--pids-limit={config.pids_limit}", f"--user={CANDIDATE_UID}:{CANDIDATE_UID}",
        f"--memory={mem_limit}", f"--memory-swap={mem_limit}", f"--cpus={cpus}",
        "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=512m",
        "--tmpfs", f"/workspace/work:rw,nosuid,nodev,size=512m,uid={CANDIDATE_UID},gid={CANDIDATE_UID}",
        "--tmpfs", f"/workspace/target:rw,nosuid,nodev,size=2g,uid={CANDIDATE_UID},gid={CANDIDATE_UID}",
        "-v", om, "-v", pm, "-e", f"CK_SDK_LANE={config.sdk_lane}", "-e", "CARGO_NET_OFFLINE=true",
        "-e", "NPM_CONFIG_OFFLINE=true", "--", config.resolved_candidate_image(), *eval_command,
    ]
    return SandboxCommandPlan(config.task_id, config.task_mode, config.sdk_lane, net_name, ver_name, cand_name, net_cmd, ver_cmd, ready_cmd, cand_cmd, cleanup, timeout_sec, config.admin_bind)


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


def compute_verdict_hmac(secret_hex: str, *, task_id: str, passed: bool, assertions_run: int) -> str:
    """Compute per-run verifier-only HMAC-SHA256 over canonical verdict payload."""
    body = canonicalize_jcs({"ck_verifier_v1": True, "task_id": task_id, "passed": passed, "assertions_run": assertions_run})
    return hmac.new(bytes.fromhex(secret_hex), VERDICT_HMAC_DOMAIN + body, hashlib.sha256).hexdigest()


def verify_authenticated_verdict(verdict_payload: Mapping[str, Any] | bytes | None, expected_task_id: str, secret_hex: str) -> tuple[bool, int, str | None]:
    """Authenticate trusted verifier verdict using per-run secret HMAC-SHA256 (never trusting candidate stdout)."""
    if verdict_payload is None:
        return False, 0, "missing_verifier_verdict"
    try:
        obj = loads_strict_ijson(verdict_payload) if isinstance(verdict_payload, (bytes, str)) else dict(verdict_payload)
    except (JsonContractError, TypeError, ValueError):
        return False, 0, "malformed_verifier_verdict"
    if not isinstance(obj, dict) or obj.get("ck_verifier_v1") is not True or obj.get("task_id") != expected_task_id:
        return False, 0, "invalid_verifier_verdict_binding"
    n_assert, passed_v, supplied_mac = obj.get("assertions_run"), obj.get("passed"), obj.get("verdict_hmac")
    if not isinstance(passed_v, bool) or not isinstance(n_assert, int) or isinstance(n_assert, bool) or n_assert < 1 or not isinstance(supplied_mac, str):
        return False, 0, "invalid_verifier_verdict_fields"
    expected_mac = compute_verdict_hmac(secret_hex, task_id=expected_task_id, passed=passed_v, assertions_run=n_assert)
    if not hmac.compare_digest(expected_mac, supplied_mac):
        return False, 0, "forged_verdict_hmac"
    return (passed_v, n_assert, None if passed_v else "verifier_verdict_failed")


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
    payload["signer_pubkey"] = signer
    if set(payload.keys()) | {"sig"} != _RECEIPT_KEYS:
        raise SandboxSecurityError(f"receipt missing/extra keys: {sorted((set(payload.keys()) | {'sig'}) ^ _RECEIPT_KEYS)}")
    sig = b64url_encode_nopad(ed25519_sign(seed, SANDBOX_RECEIPT_SIG_DOMAIN + canonicalize_jcs(payload)))
    return SandboxExecutionReceipt(**{**payload, "sig": sig, "errors": tuple(payload.get("errors", ()))})


def verify_sandbox_receipt(receipt: SandboxExecutionReceipt | Mapping[str, Any], trusted_verifier_pubkeys: frozenset[str] | set[str]) -> dict[str, Any]:
    if not trusted_verifier_pubkeys:
        raise SandboxSecurityError("trusted_verifier_pubkeys must be non-empty")
    rec = receipt.to_dict() if isinstance(receipt, SandboxExecutionReceipt) else dict(receipt)
    if set(rec.keys()) != _RECEIPT_KEYS:
        raise SandboxSecurityError("sandbox receipt failed closed-world schema key check")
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
    signer, sig_str = rec["signer_pubkey"], rec["sig"]
    if not isinstance(signer, str) or signer not in trusted_verifier_pubkeys or not isinstance(sig_str, str):
        raise SandboxSecurityError(f"untrusted or missing receipt signer_pubkey: {signer!r}")
    unsigned = {k: v for k, v in rec.items() if k != "sig"}
    try:
        ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(sig_str), SANDBOX_RECEIPT_SIG_DOMAIN + canonicalize_jcs(unsigned))
    except CryptoContractError as exc:
        raise SandboxSecurityError(f"invalid sandbox receipt signature: {exc}") from exc
    return rec


def _run_bounded(cmd: list[str], timeout_s: int, max_bytes: int = MAX_CAPTURED_OUTPUT_BYTES) -> tuple[int, bytes, bytes]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    assert proc.stdout is not None and proc.stderr is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ, data="out")
    sel.register(proc.stderr, selectors.EVENT_READ, data="err")
    bufs, deadline, timed_out = {"out": bytearray(), "err": bytearray()}, time.monotonic() + timeout_s, False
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
                if not chunk: sel.unregister(key.fileobj); continue
                if len(buf := bufs[key.data]) < max_bytes: buf.extend(chunk[: max_bytes - len(buf)])
        rc = 137 if timed_out else proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        if timed_out: proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try: os.killpg(proc.pid, signal.SIGKILL)
        except OSError: proc.kill()
        proc.wait(); rc = 137
    finally:
        sel.close(); proc.stdout.close(); proc.stderr.close()
    return rc, bytes(bufs["out"]), bytes(bufs["err"])


def execute_sandbox_plan(
    config: SandboxConfig, *, example_id: str, patch_bytes: bytes, verifier_signing_seed_hex: str,
    arm: str = "synthetic", context_length: int = 4096, suite_id: str = "synthetic-v1",
    suite_seal_sha256: str = "1" * 64, base_model_sha256: str = "2" * 64,
    adapter_sha256: str = "none", retrieval_pack_sha256: str = "none", decoding_config_sha256: str = "3" * 64,
    candidate_image_digest: str | None = None, verifier_image_digest: str | None = None,
    eval_command: Sequence[str] = ("node", "/opt/ck/oracle/maintenance/verify.mjs", "--json"),
    runner: Callable[[list[str], int], tuple[int, bytes, bytes]] | None = None,
    verifier_verdict_fn: Callable[[str, SandboxCommandPlan, int], Mapping[str, Any] | bytes | None] | None = None,
    readiness_retries: int = 10, readiness_delay_sec: float = 0.05,
) -> SandboxExecutionReceipt:
    """Orchestrate two-container execution with live image-digest inspection and verifier-only HMAC verdict channel."""
    pre_oracle = snapshot_oracle_digests(config.oracle_dir)
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    exec_fn = runner or _run_bounded
    cand_dig = candidate_image_digest if candidate_image_digest else inspect_image_digest(config.resolved_candidate_image(), runner=exec_fn)
    if cand_dig == _ZERO_IMG_DIGEST or not _IMG_DIGEST_RE.match(cand_dig):
        raise SandboxSecurityError(f"candidate_image_digest must be resolved non-zero sha256 digest, got {cand_dig!r}")
    if config.task_mode == "pubky_testnet":
        ver_dig = verifier_image_digest if verifier_image_digest else inspect_image_digest(config.verifier_image, runner=exec_fn)
        if ver_dig == _ZERO_IMG_DIGEST or not _IMG_DIGEST_RE.match(ver_dig):
            raise SandboxSecurityError(f"verifier_image_digest must be resolved non-zero sha256 digest, got {ver_dig!r}")
    else:
        ver_dig = "none"

    verdict_secret_hex = secrets.token_hex(32)
    stage_root = patch_dir = plan = None
    ver_rc, cand_rc, stdout_b, stderr_b, raw_verdict = 0, 1, b"", b"", None
    executed_in_cand = verified_by_ver = False
    run_errors, cleanup_errors = [], []

    try:
        stage_root = Path(tempfile.mkdtemp(prefix="ck-sandbox-stage-"))
        patch_dir = stage_root / "patch"; patch_dir.mkdir(mode=0o700)
        write_regular_nofollow(patch_dir / "candidate.patch", patch_bytes, root_dir=patch_dir, mode=0o444)
        os.chmod(patch_dir, 0o555)
        manifest_file = stage_root / "oracle.sha256.json"
        write_regular_nofollow(manifest_file, json.dumps(pre_oracle.to_dict(), sort_keys=True).encode(), root_dir=stage_root, mode=0o444)
        verdict_key_file = stage_root / "verdict.key"
        write_regular_nofollow(verdict_key_file, verdict_secret_hex.encode("ascii"), root_dir=stage_root, mode=0o400)
        plan = build_sandbox_plan(config, oracle_manifest_path=manifest_file, staged_patch_dir=patch_dir, verdict_key_path=verdict_key_file, eval_command=eval_command)

        if config.task_mode == "pubky_testnet":
            assert plan.network_create_cmd and plan.verifier_cmd and plan.verifier_ready_cmd
            nrc, _, nerr = exec_fn(plan.network_create_cmd, 15)
            if nrc != 0:
                ver_rc = nrc; run_errors.append(f"network_create_failed: rc={nrc} {nerr.decode('utf-8','ignore')[:80]}")
            else:
                vrc, _, verr = exec_fn(plan.verifier_cmd, 30)
                if vrc != 0:
                    ver_rc = vrc; run_errors.append(f"verifier_start_failed: rc={vrc} {verr.decode('utf-8','ignore')[:80]}")
                else:
                    for _ in range(max(1, readiness_retries)):
                        if exec_fn(plan.verifier_ready_cmd, 10)[0] == 0:
                            verified_by_ver = True; break
                        if readiness_delay_sec > 0: time.sleep(readiness_delay_sec)
                    if not verified_by_ver:
                        ver_rc = 69; run_errors.append("verifier_readiness_failed")
        else:
            verified_by_ver = True

        if verified_by_ver:
            executed_in_cand = True
            cand_rc, stdout_b, stderr_b = exec_fn(plan.candidate_cmd, plan.timeout_sec)
            if cand_rc == 0:
                if verifier_verdict_fn is not None:
                    raw_verdict = verifier_verdict_fn(verdict_secret_hex, plan, cand_rc)
                elif plan.verifier_name is not None:
                    vfrc, vfout, _ = exec_fn(["podman", "exec", plan.verifier_name, "cat", "/run/ck-verdict/verdict.json"], 10)
                    raw_verdict = vfout if vfrc == 0 else None
    finally:
        for ccmd in (plan.cleanup_cmds if plan is not None else ()):
            try:
                crc, _, cerr = exec_fn(ccmd, 15)
                if crc != 0: cleanup_errors.append(f"cleanup_failed({' '.join(ccmd[:3])}): rc={crc} {cerr.decode('utf-8','ignore')[:60]}")
            except Exception as exc:
                cleanup_errors.append(f"cleanup_exception({' '.join(ccmd[:3])}): {exc}")
        if patch_dir is not None and patch_dir.exists():
            try: os.chmod(patch_dir, 0o700)
            except OSError: pass
        if stage_root is not None:
            shutil.rmtree(stage_root, ignore_errors=True)

    ok_oracle, oracle_errs = verify_oracle_integrity(config.oracle_dir, pre_oracle)
    verdict_ok, assertions_run, v_err = verify_authenticated_verdict(raw_verdict, config.task_id, verdict_secret_hex) if (executed_in_cand and cand_rc == 0) else (False, 0, None)
    if v_err: run_errors.append(v_err)
    cleanup_ok, all_errors = (not cleanup_errors), (run_errors + cleanup_errors + oracle_errs)
    verdict, passed = (
        ("oracle_tamper", False) if not ok_oracle else
        ("hard_fail", False) if not (verified_by_ver and executed_in_cand) else
        ("timeout", False) if cand_rc == 137 else
        ("cleanup_failed", False) if not cleanup_ok else
        ("pass", True) if (cand_rc == 0 and verdict_ok) else ("hard_fail", False)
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
    }, verifier_signing_seed_hex)


def _strip_default_ignorables(text: str) -> tuple[str, bool]:
    kept, found = [], False
    for ch in text:
        if any(lo <= ord(ch) <= hi for lo, hi in _DEFAULT_IGNORABLE_RANGES): found = True
        else: kept.append(ch)
    return unicodedata.normalize("NFKC", "".join(kept)), found


def _fold_concat(text: str) -> str:
    cur = _RUST_CONCAT_RE.sub(lambda m: '"' + "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group(1))) + '"', text)
    for _ in range(12):
        nxt = _STR_CONCAT_RE.sub(lambda m: '"' + m.group(2) + m.group(4) + '"', cur)
        if nxt == cur: break
        cur = nxt
    return cur


def _try_b64_or_hex(tok: str, is_hex: bool) -> str | None:
    try:
        if is_hex:
            if len(tok) % 2 != 0: return None
            raw = bytes.fromhex(tok)
        else:
            if len(tok) % 4 == 1 or re.fullmatch(r"[0-9a-fA-F]+", tok): return None
            pad = tok + "=" * ((4 - len(tok) % 4) % 4)
            raw = base64.b64decode(pad, validate=True) if re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", pad) else base64.urlsafe_b64decode(pad)
        dec = raw.decode("utf-8", errors="strict")
        return dec if len(dec) >= 6 and sum(1 for c in dec if c.isprintable() or c in "\r\n\t") / len(dec) >= 0.85 else None
    except Exception:
        return None


def scrub_patch_4view(text: str, private_answers: Sequence[str] = ()) -> list[str]:
    hits: list[str] = []
    v2, had_ign = _strip_default_ignorables(text)
    if had_ign: hits.append("SCRUB-06:default_ignorable")
    v4 = _fold_concat(v2)
    views, seen, total = [text, v2], {text, v2}, len(text.encode()) + len(v2.encode())
    if v4 not in seen: seen.add(v4); views.append(v4); total += len(v4.encode())
    q: deque[tuple[str, int]] = deque([(v2, 0), *(([(v4, 0)]) if v4 != v2 else [])])
    while q:
        cur, depth = q.popleft()
        if depth >= MAX_SCRUB_DECODE_DEPTH: continue
        cands = ([u] if "%" in cur and (u := urllib.parse.unquote(cur)) != cur else [])
        cands.extend(d for m in _HEX_ENC_RE.finditer(cur) if (d := _try_b64_or_hex(m.group(1), True)))
        cands.extend(d for m in _B64_RE.finditer(cur) if (d := _try_b64_or_hex(m.group(0), False)))
        for dec in cands:
            dn, ign = _strip_default_ignorables(dec)
            if ign: hits.append("SCRUB-06:decoded_ignorable")
            for cand in (dn, _fold_concat(dn)):
                if cand in seen: continue
                if total + (bl := len(cand.encode())) > MAX_SCRUB_EXPANDED_BYTES:
                    hits.append("SCRUB-06:decode_budget_exceeded"); return hits
                total += bl; seen.add(cand); views.append(cand); q.append((cand, depth + 1))
    priv_digs = {h for a in private_answers for v in {a, a.strip()} if v for h in (hashlib.sha256(v.encode()).hexdigest(), blake3.blake3(v.encode()).hexdigest())}
    for v in views:
        for rid, rx in _SCRUB_REJECT_PATTERNS:
            if rx.search(v) and rid not in hits: hits.append(rid)
        if priv_digs and any(d in v.lower() for d in priv_digs): hits.append("SCRUB-08:unsalted_private_hash")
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
        try: evaluate_spdx(str(sub.get("license_spdx", "")), category="third_party_code")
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
        if not (rec["passed"] and rec["cleanup_ok"] and rec["assertions_run"] >= 1 and rec["verifier_exit_code"] == 0 and rec["candidate_exit_code"] == 0 and rec["verdict"] == "pass"):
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
