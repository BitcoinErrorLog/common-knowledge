# SPDX-License-Identifier: Apache-2.0
"""Strict loopback-only offline llama-server runner, mandatory netns AF_UNIX bridge, and OpenCode config (`ck serve`)."""

from __future__ import annotations

import hashlib, http.client, json, os, re, secrets, shutil, socket, stat, subprocess, sys, tempfile, threading, urllib.parse
from pathlib import Path
from typing import Any, Sequence

from ck_core.validators import ArtifactValidationError, validate_gguf_bytes
from ck_runtime.fit import VALID_QWEN3_CONTEXTS
from ck_runtime.tensor_io import assert_no_symlink_components, atomic_write_bytes, parse_gguf_header, read_regular_nofollow

DEFAULT_HOST, DEFAULT_PORT = "127.0.0.1", 8787
STRICT_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1"})
_SEATBELT_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MAX_SUN_PATH_BYTES = 100
_VALID_EGRESS_KINDS = frozenset({"bwrap", "unshare", "sandbox-exec"})

PINNED_QWEN3_CHAT_TEMPLATE = (
    "{%- for message in messages %}\n"
    "    {%- set content = '' %}\n"
    "    {%- if message['content'] is defined and message['content'] is not none %}\n"
    "        {%- if message['content'] is string %}\n"
    "            {%- set content = message['content'] %}\n"
    "        {%- else %}\n"
    "            {%- set content = message['content'] | tojson %}\n"
    "        {%- endif %}\n"
    "    {%- endif %}\n"
    "    {%- if message['role'] == 'tool' %}\n"
    "        {%- if loop.first or messages[loop.index0 - 1]['role'] != 'tool' %}\n"
    "            {{- '<|im_start|>user' }}\n"
    "        {%- endif %}\n"
    "        {{- '\\n<tool_response>\\n' }}{{- content }}{{- '\\n</tool_response>' }}\n"
    "        {%- if loop.last or messages[loop.index0 + 1]['role'] != 'tool' %}\n"
    "            {{- '<|im_end|>\\n' }}\n"
    "        {%- endif %}\n"
    "    {%- elif message['role'] == 'assistant' %}\n"
    "        {{- '<|im_start|>assistant\\n' }}{{- content }}\n"
    "        {%- if message['tool_calls'] is defined and message['tool_calls'] %}\n"
    "            {%- for tool_call in message['tool_calls'] %}\n"
    "                {%- if (loop.first and content) or (not loop.first) %}\n"
    "                    {{- '\\n' }}\n"
    "                {%- endif %}\n"
    "                {%- if tool_call['function'] is defined and tool_call['function'] %}\n"
    "                    {%- set tool_call = tool_call['function'] %}\n"
    "                {%- endif %}\n"
    "                {{- '<tool_call>\\n{\"name\": ' }}{{- tool_call['name'] | tojson }}{{- ', \"arguments\": ' }}\n"
    "                {%- if tool_call['arguments'] is defined and tool_call['arguments'] is not none %}\n"
    "                    {%- if tool_call['arguments'] is string %}\n"
    "                        {{- tool_call['arguments'] }}\n"
    "                    {%- else %}\n"
    "                        {{- tool_call['arguments'] | tojson }}\n"
    "                    {%- endif %}\n"
    "                {%- else %}\n"
    "                    {{- '{}' }}\n"
    "                {%- endif %}\n"
    "                {{- '}\\n</tool_call>' }}\n"
    "            {%- endfor %}\n"
    "        {%- endif %}\n"
    "        {{- '<|im_end|>\\n' }}\n"
    "    {%- else %}\n"
    "        {{- '<|im_start|>' }}{{- message['role'] }}{{- '\\n' }}{{- content }}{{- '<|im_end|>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif -%}\n"
)
# Hardcoded literal SHA-256 pin (never derived dynamically at runtime).
PINNED_QWEN3_TEMPLATE_SHA256 = "ffde5de800fda830bd60bd8bb0173bfca009bc31a51ebf46adcf926c698b6ad3"
_BUNDLED_QWEN3_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "qwen3-ck-v1.jinja"
MACOS_SANDBOX_PROFILE = "(version 1)(allow default)(deny network-outbound)"
_BWRAP_MINIMAL_RO = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d")
_FORBIDDEN_RO_DIRS = frozenset({Path("/"), Path("/home"), Path("/Users"), Path("/etc"), Path("/var"), Path("/run"), Path("/tmp"), Path("/proc"), Path("/dev")})
_STRIPPED_ENV_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
_TRUSTED_WRAPPER_DIRS = ("/usr/bin", "/bin", "/usr/local/bin", "/run/current-system/sw/bin")
_FORBIDDEN_WRAPPER_PREFIXES = ("/tmp/", "/private/tmp/", "/var/tmp/", "/private/var/tmp/")
_BWRAP_ZERO_ARG_FLAGS = frozenset({"--unshare-net", "--die-with-parent"})
_BWRAP_ONE_ARG_FLAGS = frozenset({"--dev", "--proc", "--tmpfs"})
_BWRAP_TWO_ARG_FLAGS = frozenset({"--ro-bind", "--bind"})
_UNSHARE_MOUNT_CMD_RUN = 'mount -t tmpfs -o mode=0700,size=16m tmpfs /run && exec "$@"'
_UNSHARE_MOUNT_CMD_RUN_TMP = 'mount -t tmpfs -o mode=0700,size=16m tmpfs /run && mount -t tmpfs -o mode=0700,size=64m tmpfs /tmp && exec "$@"'
_UNSHARE_MOUNT_CMDS = frozenset({_UNSHARE_MOUNT_CMD_RUN, _UNSHARE_MOUNT_CMD_RUN_TMP})
_UNSHARE_EXACT_FLAGS = frozenset({"--net", "-n", "--mount-proc", "--map-root-user", "-r", "--mount", "-m", "--pid", "-p", "--fork", "-f", "--kill-child=SIGKILL"})
_UNSHARE_SHORT_BUNDLE_RE = re.compile(r"\A-[rnmpf]+\Z")


def _is_trusted_wrapper_realpath(resolved: str) -> bool:
    if any(resolved.startswith(pfx) for pfx in _FORBIDDEN_WRAPPER_PREFIXES):
        return False
    trusted_parents = {os.path.realpath(d) for d in _TRUSTED_WRAPPER_DIRS} | set(_TRUSTED_WRAPPER_DIRS)
    return str(Path(resolved).parent) in trusted_parents


def _is_trusted_wrapper_bin(path_str: str, kind: str) -> bool:
    if not isinstance(path_str, str) or not path_str or not os.path.isabs(path_str):
        return False
    if os.path.normpath(path_str) != path_str or Path(path_str).name != kind:
        return False
    if any(path_str.startswith(pfx) for pfx in _FORBIDDEN_WRAPPER_PREFIXES):
        return False
    if kind == "sandbox-exec":
        return os.path.realpath(path_str) == os.path.realpath("/usr/bin/sandbox-exec")
    which_p = shutil.which(kind)
    if which_p is not None and _is_trusted_wrapper_realpath(os.path.realpath(which_p)):
        return os.path.realpath(path_str) == os.path.realpath(which_p)
    if str(Path(path_str).parent) not in _TRUSTED_WRAPPER_DIRS:
        return False
    if os.path.lexists(path_str):
        return _is_trusted_wrapper_realpath(os.path.realpath(path_str))
    return True


def _validate_bwrap_opts(wrapper_opts: Sequence[str]) -> bool:
    has_unshare_net = False
    i, n = 0, len(wrapper_opts)
    while i < n:
        tok = wrapper_opts[i]
        if tok in _BWRAP_ZERO_ARG_FLAGS:
            if tok == "--unshare-net":
                has_unshare_net = True
            i += 1
        elif tok in _BWRAP_ONE_ARG_FLAGS:
            if i + 1 >= n or not wrapper_opts[i + 1]:
                return False
            i += 2
        elif tok in _BWRAP_TWO_ARG_FLAGS:
            if i + 2 >= n or not wrapper_opts[i + 1] or not wrapper_opts[i + 2]:
                return False
            if os.path.normpath(wrapper_opts[i + 1]).lstrip("/") == "" or os.path.normpath(wrapper_opts[i + 2]).lstrip("/") == "":
                return False
            i += 3
        else:
            return False
    return has_unshare_net


def _validate_unshare_opts(wrapper_opts: Sequence[str]) -> bool:
    has_net = False
    has_mount_proc = False
    for tok in wrapper_opts:
        if tok in _UNSHARE_EXACT_FLAGS:
            if tok in {"--net", "-n"}:
                has_net = True
            elif tok == "--mount-proc":
                has_mount_proc = True
        elif _UNSHARE_SHORT_BUNDLE_RE.match(tok):
            if "n" in tok[1:]:
                has_net = True
        else:
            return False
    return has_net and has_mount_proc


def build_macos_sandbox_profile(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> str:
    if not isinstance(host, str) or host not in _SEATBELT_LOOPBACK_HOSTS:
        raise ServeSecurityError(f"invalid sandbox loopback endpoint {host!r}:{port!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ServeSecurityError(f"invalid sandbox loopback port {port!r}")
    return MACOS_SANDBOX_PROFILE


class ServeSecurityError(ValueError):
    """Fail-closed error raised on non-loopback bind, template pin mismatch, or egress-isolation failure."""


def is_strict_loopback_host(host: str) -> bool:
    """Return True strictly for exact literal '127.0.0.1' or '::1' (rejecting whitespace, localhost, 0.0.0.0, etc.)."""
    return isinstance(host, str) and host in STRICT_LOOPBACK_HOSTS


def _ensure_owner_only_dir(path: Path) -> Path:
    try:
        assert_no_symlink_components(path)
    except ArtifactValidationError as exc:
        raise ServeSecurityError(f"refusing symlinked runtime directory: {exc}") from exc
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise ServeSecurityError(f"non-directory runtime path rejected: {path}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ServeSecurityError(f"foreign-owned runtime directory rejected: {path}")
    os.chmod(path, 0o700)
    return path


def ensure_server_api_token(ck_home: Path) -> tuple[str, Path]:
    runtime_dir = _ensure_owner_only_dir(ck_home / "runtime")
    token_path = runtime_dir / "server.token"
    if token_path.is_symlink():
        raise ServeSecurityError(f"refusing symlinked API token file: {token_path}")
    if token_path.is_file():
        os.chmod(token_path, 0o600)
        try:
            tok = read_regular_nofollow(token_path, max_bytes=4096, check_hardlink=True).decode("utf-8").strip()
        except (ArtifactValidationError, UnicodeDecodeError) as exc:
            raise ServeSecurityError(f"cannot read server.token: {exc}") from exc
        if len(tok) < 32:
            raise ServeSecurityError("existing server.token shorter than 32 hex chars")
        return tok, token_path
    tok = secrets.token_hex(32)
    fd = os.open(token_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(tok + "\n")
    except Exception:
        if token_path.exists():
            token_path.unlink()
        raise
    os.chmod(token_path, 0o600)
    return tok, token_path


def ensure_pinned_chat_template(ck_home: Path, *, expected_sha256: str = PINNED_QWEN3_TEMPLATE_SHA256) -> tuple[Path, str]:
    """Verify and atomically materialize Common Knowledge's hardcoded SHA-256-pinned Qwen3 chat template."""
    raw = PINNED_QWEN3_CHAT_TEMPLATE.encode("utf-8")
    if _BUNDLED_QWEN3_TEMPLATE_PATH.exists() or _BUNDLED_QWEN3_TEMPLATE_PATH.is_symlink():
        try:
            bundled = read_regular_nofollow(_BUNDLED_QWEN3_TEMPLATE_PATH, check_hardlink=True)
        except ArtifactValidationError as exc:
            raise ServeSecurityError(str(exc)) from exc
        if bundled != raw or hashlib.sha256(bundled).hexdigest() != expected_sha256:
            raise ServeSecurityError(f"bundled chat template SHA-256 {hashlib.sha256(bundled).hexdigest()} != pinned {expected_sha256}")
    mem_digest = hashlib.sha256(raw).hexdigest()
    if mem_digest != expected_sha256:
        raise ServeSecurityError(f"in-memory chat template SHA-256 {mem_digest} != pinned {expected_sha256}")
    tpl_dir = _ensure_owner_only_dir(_ensure_owner_only_dir(ck_home / "runtime") / "templates")
    tpl_path = tpl_dir / "qwen3-ck-v1.jinja"
    try:
        atomic_write_bytes(tpl_path, raw)
        disk_digest = hashlib.sha256(read_regular_nofollow(tpl_path, check_hardlink=True)).hexdigest()
    except ArtifactValidationError as exc:
        raise ServeSecurityError(str(exc)) from exc
    if disk_digest != expected_sha256:
        raise ServeSecurityError(f"on-disk chat template SHA-256 {disk_digest} != pinned {expected_sha256}")
    return tpl_path, disk_digest


def build_offline_env(base_env: dict[str, str] | None = None, *, api_token: str | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    for k in _STRIPPED_ENV_KEYS:
        env.pop(k, None)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "DO_NOT_TRACK": "1", "LLAMA_ARG_NO_WEBUI": "1"})
    if api_token is not None:
        env["LLAMA_API_KEY"] = api_token
    return env


def build_opencode_env(ck_home: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build an offline OpenCode subprocess env with CK_LOCAL_API_KEY loaded from owner-only 0600 server.token."""
    token_path = ck_home / "runtime" / "server.token"
    try:
        assert_no_symlink_components(token_path, check_leaf_hardlink=True)
        st = os.lstat(token_path)
        if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600:
            raise ServeSecurityError(f"server.token must be a regular 0600 file: {token_path}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ServeSecurityError(f"foreign-owned server.token rejected: {token_path}")
        tok = read_regular_nofollow(token_path, max_bytes=4096, check_hardlink=True).decode("utf-8").strip()
    except (ArtifactValidationError, OSError, UnicodeDecodeError) as exc:
        raise ServeSecurityError(f"cannot load OpenCode CK_LOCAL_API_KEY from {token_path}: {exc}") from exc
    if len(tok) < 32:
        raise ServeSecurityError("server.token shorter than 32 chars")
    env = build_offline_env(base_env)
    env["CK_LOCAL_API_KEY"] = tok
    return env


def _safe_prefix_lib_dirs(bin_path: Path, *, include_prefix: bool = False) -> list[Path]:
    home_p, prefix = Path.home().resolve(), bin_path.parent.parent
    if prefix in _FORBIDDEN_RO_DIRS or prefix == home_p or any(prefix.is_relative_to(b) for b in (Path("/etc"), Path("/var"), Path("/run"))):
        return []
    if include_prefix and len(prefix.parts) >= 4 and not any(prefix.is_relative_to(b) for b in (Path("/usr"), Path("/tmp"), home_p)):
        return [prefix.resolve()]
    out = [(prefix / sub).resolve() for sub in ("lib", "lib64") if (prefix / sub).is_dir()]
    if include_prefix and (prefix / "pyvenv.cfg").is_file():
        out.append((prefix / "pyvenv.cfg").resolve())
    return out


def _collect_binary_ro_binds(bin_spec: str) -> list[Path]:
    resolved = shutil.which(bin_spec) or bin_spec
    raw_p = Path(resolved)
    if not raw_p.is_file():
        return []
    binds: list[Path] = []
    def _add_exe(p: Path, *, include_prefix: bool = False) -> None:
        if not p.exists():
            return
        abs_p, res_p = Path(os.path.abspath(p)), p.resolve()
        binds.append(res_p)
        if abs_p != res_p:
            binds.append(abs_p)
        binds.extend(_safe_prefix_lib_dirs(res_p, include_prefix=include_prefix))
        if abs_p.parent != res_p.parent:
            binds.extend(_safe_prefix_lib_dirs(abs_p, include_prefix=include_prefix))
    _add_exe(raw_p)
    try:
        with open(raw_p, "rb") as fh:
            head = fh.readline(256)
        if head.startswith(b"#!"):
            parts = head[2:].decode("utf-8", errors="ignore").strip().split()
            if parts:
                interp = parts[1] if (Path(parts[0]).name == "env" and len(parts) > 1) else parts[0]
                ip = Path(shutil.which(interp) or interp)
                if ip.is_file():
                    _add_exe(ip, include_prefix=True)
    except OSError:
        pass
    return binds


def _dedup_bwrap_ro_binds(extra_ro: Sequence[Path], rw_dirs: Sequence[Path]) -> list[str]:
    home_s = str(Path.home().resolve())
    forbidden = {str(p) for p in _FORBIDDEN_RO_DIRS} | {home_s}
    rw_resolved = [Path(os.path.abspath(d)) for d in rw_dirs]
    sys_present = [p for p in _BWRAP_MINIMAL_RO if os.path.exists(p)]
    cands = sorted({os.path.abspath(str(p)) for p in extra_ro if os.path.exists(os.path.abspath(str(p)))}, key=lambda s: (len(Path(s).parts), s))
    out: list[str] = list(sys_present)
    dir_mounts = [Path(p) for p in sys_present if os.path.isdir(p)]
    for s in cands:
        if s in forbidden:
            continue
        ps = Path(s)
        if any(ps == rw or ps.is_relative_to(rw) for rw in rw_resolved):
            continue
        if s in out or any(ps.is_relative_to(dm) for dm in dir_mounts):
            continue
        out.append(s)
        if os.path.isdir(s):
            dir_mounts.append(ps)
    return out


def detect_egress_wrapper(
    ck_home: Path, extra_bind_dirs: Sequence[Path] = (), *, ro_bind_paths: Sequence[Path] = (),
    host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
) -> tuple[str, list[str]] | None:
    """Detect a functional OS zero-egress sandbox wrapper with minimal filesystem/socket exposure."""
    if sys.platform.startswith("linux"):
        if (bwrap := shutil.which("bwrap")) and _is_trusted_wrapper_realpath(os.path.realpath(bwrap)):
            bwrap_argv = [bwrap, "--unshare-net", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run"]
            rw_dirs = [ck_home, *extra_bind_dirs]
            for ro_s in _dedup_bwrap_ro_binds(ro_bind_paths, rw_dirs):
                bwrap_argv.extend(["--ro-bind", ro_s, ro_s])
            for rw_d in sorted({os.path.abspath(str(d)) for d in rw_dirs}, key=lambda s: (len(Path(s).parts), s)):
                bwrap_argv.extend(["--bind", rw_d, rw_d])
            bwrap_argv.extend(["--die-with-parent", "--"])
            if subprocess.run([*bwrap_argv, "/bin/true"], capture_output=True, check=False, timeout=5).returncode == 0:
                return ("bwrap", bwrap_argv)
        if (unshare := shutil.which("unshare")) and _is_trusted_wrapper_realpath(os.path.realpath(unshare)):
            all_paths = [ck_home, *extra_bind_dirs, *ro_bind_paths]
            uses_tmp = any(str(p).startswith("/tmp/") or str(p) == "/tmp" for p in all_paths)
            mount_cmd = _UNSHARE_MOUNT_CMD_RUN if uses_tmp else _UNSHARE_MOUNT_CMD_RUN_TMP
            unshare_argv = [unshare, "-r", "-n", "-m", "-p", "-f", "--kill-child=SIGKILL", "--mount-proc", "--", "/bin/sh", "-c", mount_cmd, "--"]
            if subprocess.run([*unshare_argv, "/bin/true"], capture_output=True, check=False, timeout=5).returncode == 0:
                return ("unshare", unshare_argv)
        return None
    if sys.platform == "darwin" and (sb := shutil.which("sandbox-exec")):
        if os.path.realpath(sb) != os.path.realpath("/usr/bin/sandbox-exec"):
            return None
        prof = build_macos_sandbox_profile(host, port)
        if subprocess.run([sb, "-p", prof, "/usr/bin/true"], capture_output=True, check=False, timeout=5).returncode == 0:
            return ("sandbox-exec", [sb, "-p", prof])
    return None


def _allocate_short_socket_dir() -> tuple[Path, Path]:
    base_tmp = Path(tempfile.gettempdir())
    if len(os.fsencode(base_tmp)) > 60:
        base_tmp = Path("/tmp")
    raw_dir = Path(tempfile.mkdtemp(prefix="ck-srv-", dir=str(base_tmp)))
    try:
        st = os.lstat(raw_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
            raise ServeSecurityError(f"unsafe temporary socket directory: {raw_dir}")
        os.chmod(raw_dir, 0o700)
        sock_path = raw_dir / "l.sock"
        if len(os.fsencode(sock_path)) > MAX_SUN_PATH_BYTES:
            raise ServeSecurityError(f"AF_UNIX socket path exceeds {MAX_SUN_PATH_BYTES} bytes: {sock_path}")
        return raw_dir, sock_path
    except Exception:
        try:
            raw_dir.rmdir()
        except OSError:
            pass
        raise


class LoopbackUnixBridge:
    """Host-side strict TCP loopback (127.0.0.1/::1) <-> shared AF_UNIX bridge with active-socket shutdown."""

    def __init__(self, host: str, port: int, unix_socket_path: Path) -> None:
        if not is_strict_loopback_host(host):
            raise ServeSecurityError(f"bridge host must be 127.0.0.1 or ::1, got {host!r}")
        if len(os.fsencode(unix_socket_path)) > MAX_SUN_PATH_BYTES:
            raise ServeSecurityError(f"AF_UNIX socket path exceeds {MAX_SUN_PATH_BYTES} bytes: {unix_socket_path}")
        self.host, self.unix_socket_path = host, unix_socket_path
        self._stop, self._lock = threading.Event(), threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._handlers: set[threading.Thread] = set()
        self._srv = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, int(port)))
        self._srv.listen(64)
        self._srv.settimeout(0.25)
        self.port = int(self._srv.getsockname()[1])
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        with self._lock:
            socks, handlers = list(self._active_sockets), list(self._handlers)
        for s in socks:
            for fn in (lambda x: x.shutdown(socket.SHUT_RDWR), lambda x: x.close()):
                try:
                    fn(s)
                except OSError:
                    pass
        self._thread.join(timeout=2.0)
        for h in handlers:
            h.join(timeout=2.0)

    def _pipe(self, src: socket.socket, dst: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                data = src.recv(65_536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _handle(self, client: socket.socket) -> None:
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        with self._lock:
            if self._stop.is_set():
                client.close(); upstream.close(); return
            self._active_sockets.add(client); self._active_sockets.add(upstream)
        try:
            upstream.settimeout(2.0); upstream.connect(str(self.unix_socket_path)); upstream.settimeout(None)
            t1 = threading.Thread(target=self._pipe, args=(client, upstream), daemon=True)
            t2 = threading.Thread(target=self._pipe, args=(upstream, client), daemon=True)
            t1.start(); t2.start(); t1.join(); t2.join()
        except OSError:
            pass
        finally:
            with self._lock:
                self._active_sockets.discard(client); self._active_sockets.discard(upstream)
                self._handlers.discard(threading.current_thread())
            for s in (client, upstream):
                try:
                    s.close()
                except OSError:
                    pass

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            th = threading.Thread(target=self._handle, args=(conn,), daemon=True)
            with self._lock:
                if self._stop.is_set():
                    conn.close(); break
                self._handlers.add(th)
            th.start()


def build_opencode_config(
    *, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, ctx_size: int = 8192, max_output: int = 2048,
    reasoning: bool = True, model_id: str = "qwen3-4b-ck", model_name: str = "Qwen3 4B --pure Q4_0 + Common Knowledge LoRA",
) -> dict[str, Any]:
    if not is_strict_loopback_host(host):
        raise ServeSecurityError(f"OpenCode local provider baseURL must bind 127.0.0.1 or ::1, got {host!r}")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ServeSecurityError(f"invalid port={port!r}")
    base_host = f"[{host}]" if ":" in host else host
    return {
        "$schema": "https://opencode.ai/config.json",
        "enabled_providers": ["ck-local"],
        "model": f"ck-local/{model_id}",
        "provider": {
            "ck-local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Common Knowledge Local (llama.cpp)",
                "options": {"baseURL": f"http://{base_host}:{int(port)}/v1", "apiKey": "{env:CK_LOCAL_API_KEY}"},
                "models": {model_id: {"name": model_name, "limit": {"context": int(ctx_size), "output": int(max_output)}, "tool_call": True, "reasoning": bool(reasoning)}},
            }
        },
    }


def build_serve_plan(
    *, model_path: Path, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, ctx_size: int = 4096,
    slots: int = 1, flash_attn: str = "on", reasoning: str = "off", reasoning_format: str = "deepseek",
    reasoning_budget: int | None = None, lora_paths: Sequence[Path] = (), lora_scaled: Sequence[str] = (),
    ck_home: Path | None = None, llama_server_bin: str = "llama-server",
    write_opencode_config: Path | None = None, validate_artifacts: bool = True,
) -> dict[str, Any]:
    """Validate strict loopback, hardcoded template SHA-256 pin, token-via-env, and mandatory OS egress isolation."""
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ServeSecurityError(f"invalid port={port!r}")
    if not is_strict_loopback_host(host):
        raise ServeSecurityError(f"non-loopback or non-canonical bind host {host!r} rejected (only '127.0.0.1' or '::1' permitted)")
    if ctx_size not in VALID_QWEN3_CONTEXTS or slots < 1 or flash_attn not in {"on", "off"} or reasoning not in {"off", "auto", "on"}:
        raise ServeSecurityError(f"invalid ctx_size={ctx_size}, slots={slots}, flash_attn={flash_attn!r}, or reasoning={reasoning!r}")
    if not isinstance(llama_server_bin, str) or not llama_server_bin or llama_server_bin.startswith("-"):
        raise ServeSecurityError(f"invalid llama_server_bin={llama_server_bin!r}")

    try:
        if validate_artifacts:
            prefix = read_regular_nofollow(model_path, max_bytes=16 * 1024 * 1024)
            parse_gguf_header(prefix, skip_large_arrays=True, total_size=model_path.stat().st_size)
        else:
            read_regular_nofollow(model_path, max_bytes=1)
        for lp in lora_paths:
            raw_lp = read_regular_nofollow(lp)
            if validate_artifacts:
                validate_gguf_bytes(raw_lp, require_v3=True)
    except ArtifactValidationError as exc:
        raise ServeSecurityError(str(exc)) from exc

    raw_home = ck_home if ck_home is not None else Path(os.environ.get("CK_HOME", str(Path.home() / ".ck")))
    _ensure_owner_only_dir(raw_home)
    home = raw_home.resolve()
    token, token_path = ensure_server_api_token(home)
    tpl_path, tpl_sha = ensure_pinned_chat_template(home)
    runtime_dir = _ensure_owner_only_dir(home / "runtime")

    temp_sock_dir: Path | None = None
    unix_sock: Path | None = None
    cand_sock = runtime_dir / "llama.sock"
    extra_binds: list[Path] = []
    if sys.platform.startswith("linux") and len(os.fsencode(cand_sock)) > MAX_SUN_PATH_BYTES:
        temp_sock_dir, cand_sock = _allocate_short_socket_dir()
        extra_binds.append(temp_sock_dir)
    ro_binds = [model_path.resolve(), *[lp.resolve() for lp in lora_paths], *_collect_binary_ro_binds(llama_server_bin)]
    try:
        detected = detect_egress_wrapper(home, extra_bind_dirs=extra_binds, ro_bind_paths=ro_binds, host=host, port=port)
        if detected is None:
            raise ServeSecurityError("OS zero-egress wrapper (bwrap/unshare on Linux, sandbox-exec on macOS) is required and unavailable")
        egress_kind, egress_prefix = detected
        if egress_kind in {"bwrap", "unshare"}:
            unix_sock = cand_sock
        elif temp_sock_dir is not None:
            temp_sock_dir.rmdir(); temp_sock_dir = None
    except Exception:
        if temp_sock_dir is not None and temp_sock_dir.exists():
            try:
                temp_sock_dir.rmdir()
            except OSError:
                pass
        raise

    use_unix_bridge = egress_kind in {"bwrap", "unshare"} and unix_sock is not None
    bind_args = ["--host", str(unix_sock)] if use_unix_bridge else ["--host", host, "--port", str(port)]
    server_argv = [
        *egress_prefix, llama_server_bin, "--model", str(model_path), *bind_args,
        "--ctx-size", str(ctx_size), "--parallel", str(slots), "--flash-attn", flash_attn,
        "--api-key-file", str(token_path), "--chat-template-file", str(tpl_path), "--no-webui", "--metrics",
    ]
    if reasoning == "off":
        server_argv.extend(["--reasoning", "off", "--reasoning-budget", "0"])
    else:
        server_argv.extend(["--reasoning", reasoning, "--reasoning-format", reasoning_format])
        if reasoning_budget is not None:
            server_argv.extend(["--reasoning-budget", str(int(reasoning_budget))])
    for lp in lora_paths:
        server_argv.extend(["--lora", str(lp)])
    for spec in lora_scaled:
        server_argv.extend(["--lora-scaled", spec])

    oc_cfg = build_opencode_config(host=host, port=port, ctx_size=ctx_size, max_output=min(2048, ctx_size // 2), reasoning=(reasoning != "off"))
    if write_opencode_config is not None:
        try:
            atomic_write_bytes(write_opencode_config, (json.dumps(oc_cfg, indent=2) + "\n").encode("utf-8"))
        except ArtifactValidationError as exc:
            raise ServeSecurityError(str(exc)) from exc

    return {
        "schema": "common-knowledge.serve-plan.v1",
        "host": host, "port": int(port), "loopback_only": True,
        "egress_isolated": True, "egress_isolation_kind": egress_kind,
        "bridge_mode": "af_unix_netns" if use_unix_bridge else "sandbox_loopback",
        "unix_socket_path": str(unix_sock) if use_unix_bridge else None,
        "token_path": str(token_path), "token_delivery": "env:LLAMA_API_KEY+api-key-file",
        "opencode_api_key_env": "CK_LOCAL_API_KEY", "opencode_token_source": str(token_path),
        "chat_template_path": str(tpl_path), "chat_template_sha256": tpl_sha, "pinned_template_enforced": True,
        "argv": server_argv, "opencode_config": oc_cfg,
        "_exec_argv": server_argv, "_exec_env": build_offline_env(api_token=token),
        "_llama_bin": llama_server_bin, "_temp_sock_dir": str(temp_sock_dir) if temp_sock_dir is not None else None,
    }


def verify_local_chat_endpoint(base_url: str, api_key: str, *, timeout_s: float = 5.0) -> dict[str, Any]:
    """Send a strict loopback-only /health + /v1/chat/completions probe against a running local server."""
    p = urllib.parse.urlparse(base_url)
    if p.scheme != "http" or not p.hostname or not is_strict_loopback_host(p.hostname):
        raise ServeSecurityError(f"verify_local_chat_endpoint requires http://127.0.0.1 or http://[::1], got {base_url!r}")
    conn = http.client.HTTPConnection(p.hostname, port=(p.port or 80), timeout=timeout_s)
    try:
        conn.request("GET", "/health")
        h_resp = conn.getresponse()
        h_body = h_resp.read(65_536)
        if h_resp.status != 200:
            raise ServeSecurityError(f"/health returned HTTP {h_resp.status}")
        payload = json.dumps({"model": "qwen3-4b-ck", "messages": [{"role": "user", "content": "ping"}], "temperature": 0.0}).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        c_resp = conn.getresponse()
        c_body = c_resp.read(1_048_576)
        if c_resp.status != 200:
            raise ServeSecurityError(f"/v1/chat/completions returned HTTP {c_resp.status}")
        return {"health_status": h_resp.status, "health_bytes": len(h_body), "chat_status": c_resp.status, "chat_response": json.loads(c_body.decode("utf-8"))}
    finally:
        conn.close()


def _safe_unlink_socket(sock_p: Path) -> None:
    if sock_p.is_symlink():
        raise ServeSecurityError(f"refusing symlinked unix socket path: {sock_p}")
    try:
        st = os.lstat(sock_p)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not (stat.S_ISSOCK(st.st_mode) or stat.S_ISREG(st.st_mode)):
        raise ServeSecurityError(f"refusing unexpected file type at unix socket path: {sock_p}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise ServeSecurityError(f"refusing foreign-owned file at unix socket path: {sock_p}")
    sock_p.unlink()


def launch_serve(plan: dict[str, Any]) -> int:
    kind = plan.get("egress_isolation_kind")
    raw_argv = plan.get("_exec_argv")
    if plan.get("egress_isolated") is not True or kind not in _VALID_EGRESS_KINDS or not isinstance(raw_argv, (list, tuple)) or not raw_argv or not all(isinstance(a, str) and bool(a) for a in raw_argv):
        raise ServeSecurityError("OS zero-egress wrapper (bwrap/unshare/sandbox-exec) is required to launch serve")
    exec_argv = list(raw_argv)
    if Path(exec_argv[0]).name != kind:
        raise ServeSecurityError("OS zero-egress wrapper (bwrap/unshare/sandbox-exec) is required to launch serve")
    target_bin = plan.get("_llama_bin", "llama-server")
    if not isinstance(target_bin, str) or not target_bin or target_bin.startswith("-"):
        raise ServeSecurityError(f"weak or unhardened {kind} sandbox argv rejected")
    host = plan.get("host")
    if not isinstance(host, str) or not is_strict_loopback_host(host):
        raise ServeSecurityError(f"launch_serve requires strict loopback host, got {host!r}")
    if not _is_trusted_wrapper_bin(exec_argv[0], kind):
        raise ServeSecurityError(f"weak or unhardened {kind} sandbox argv rejected")

    if kind == "sandbox-exec":
        if len(exec_argv) < 4 or exec_argv[1] != "-p" or exec_argv[2] != MACOS_SANDBOX_PROFILE:
            raise ServeSecurityError("weak or unhardened sandbox-exec sandbox argv rejected")
        cmd_idx = 4 if exec_argv[3] == "--" else 3
        if len(exec_argv) <= cmd_idx or exec_argv[cmd_idx] != target_bin or exec_argv[cmd_idx].startswith("-"):
            raise ServeSecurityError("weak or unhardened sandbox-exec sandbox argv rejected")
    elif kind == "bwrap":
        if "--" not in exec_argv:
            raise ServeSecurityError("weak or unhardened bwrap sandbox argv rejected")
        first_dd = exec_argv.index("--")
        wrapper_opts = exec_argv[1:first_dd]
        if not _validate_bwrap_opts(wrapper_opts) or len(exec_argv) <= first_dd + 1 or exec_argv[first_dd + 1] != target_bin:
            raise ServeSecurityError("weak or unhardened bwrap sandbox argv rejected")
        cmd_idx = first_dd + 1
    else:
        if "--" not in exec_argv:
            raise ServeSecurityError("weak or unhardened unshare sandbox argv rejected")
        first_dd = exec_argv.index("--")
        wrapper_opts = exec_argv[1:first_dd]
        if not _validate_unshare_opts(wrapper_opts) or len(exec_argv) <= first_dd + 1:
            raise ServeSecurityError("weak or unhardened unshare sandbox argv rejected")
        next_tok = exec_argv[first_dd + 1]
        if next_tok == "/bin/sh" or Path(next_tok).name == "sh":
            if (
                len(exec_argv) <= first_dd + 5
                or exec_argv[first_dd + 1 : first_dd + 3] != ["/bin/sh", "-c"]
                or exec_argv[first_dd + 3] not in _UNSHARE_MOUNT_CMDS
                or exec_argv[first_dd + 4] != "--"
                or exec_argv[first_dd + 5] != target_bin
            ):
                raise ServeSecurityError("weak or unhardened unshare sandbox argv rejected")
            cmd_idx = first_dd + 5
        else:
            if next_tok != target_bin:
                raise ServeSecurityError("weak or unhardened unshare sandbox argv rejected")
            cmd_idx = first_dd + 1

    plan_port = plan.get("port")
    if isinstance(plan_port, bool) or not isinstance(plan_port, int) or not (1 <= plan_port <= 65535):
        raise ServeSecurityError(f"launch_serve requires valid port, got {plan_port!r}")

    allow_unix_host = plan.get("bridge_mode") == "af_unix_netns" and isinstance(plan.get("unix_socket_path"), str)
    unix_host = str(plan["unix_socket_path"]) if allow_unix_host else None
    child_args = exec_argv[cmd_idx + 1 :]
    idx = 0
    while idx < len(child_args):
        arg = child_args[idx]
        if arg == "--host" or arg.startswith("--host="):
            if arg == "--host":
                if idx + 1 >= len(child_args):
                    raise ServeSecurityError("missing --host value in serve argv")
                hval = child_args[idx + 1]; idx += 2
            else:
                hval = arg.split("=", 1)[1]; idx += 1
            if not ((allow_unix_host and hval == unix_host) or (is_strict_loopback_host(hval) and hval == host)):
                raise ServeSecurityError(f"disallowed --host value in serve argv: {hval!r}")
            continue
        if arg == "--port" or arg.startswith("--port="):
            if arg == "--port":
                if idx + 1 >= len(child_args):
                    raise ServeSecurityError("missing --port value in serve argv")
                pval = child_args[idx + 1]; idx += 2
            else:
                pval = arg.split("=", 1)[1]; idx += 1
            if not (pval.isascii() and pval.isdigit()) or not (1 <= int(pval) <= 65535) or int(pval) != plan_port:
                raise ServeSecurityError(f"disallowed --port value in serve argv: {pval!r}")
            continue
        if arg == "--api-key" or arg.startswith("--api-key="):
            raise ServeSecurityError("cleartext --api-key on argv rejected; use --api-key-file")
        idx += 1

    raw_env = plan.get("_exec_env")
    if not isinstance(raw_env, dict):
        raise ServeSecurityError("launch_serve requires dict _exec_env")
    exec_env = {str(k): str(v) for k, v in raw_env.items() if str(k) not in _STRIPPED_ENV_KEYS}
    if "LLAMA_ARG_HOST" in exec_env:
        eh = exec_env["LLAMA_ARG_HOST"]
        if not ((allow_unix_host and eh == unix_host) or (is_strict_loopback_host(eh) and eh == host)):
            raise ServeSecurityError(f"non-loopback LLAMA_ARG_HOST rejected: {eh!r}")
    if "LLAMA_ARG_PORT" in exec_env:
        ep = exec_env["LLAMA_ARG_PORT"]
        if not (ep.isascii() and ep.isdigit()) or not (1 <= int(ep) <= 65535) or int(ep) != plan_port:
            raise ServeSecurityError(f"invalid LLAMA_ARG_PORT rejected: {ep!r}")

    if shutil.which(target_bin) is None and not Path(target_bin).is_file():
        raise FileNotFoundError(f"llama-server binary not found: {target_bin!r}")
    bridge: LoopbackUnixBridge | None = None
    sock_p: Path | None = None
    temp_dir: Path | None = Path(plan["_temp_sock_dir"]) if plan.get("_temp_sock_dir") else None
    if allow_unix_host and unix_host is not None:
        sock_p = Path(unix_host)
        _ensure_owner_only_dir(sock_p.parent)
        _safe_unlink_socket(sock_p)
        bridge = LoopbackUnixBridge(host, plan_port, sock_p)
        bridge.start()
    try:
        return int(subprocess.run(exec_argv, shell=False, env=exec_env, umask=0o177, check=False).returncode)
    finally:
        if bridge is not None:
            bridge.close()
        if sock_p is not None and not sock_p.is_symlink() and sock_p.exists():
            try:
                _safe_unlink_socket(sock_p)
            except ServeSecurityError:
                pass
        if temp_dir is not None and not temp_dir.is_symlink() and temp_dir.is_dir():
            try:
                st = os.lstat(temp_dir)
                if not hasattr(os, "getuid") or st.st_uid == os.getuid():
                    temp_dir.rmdir()
            except OSError:
                pass
