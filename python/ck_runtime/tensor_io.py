# SPDX-License-Identifier: Apache-2.0
"""Clean-room zero-pickle safetensors/GGUF v3 tensor I/O, streaming writers, safe file I/O, and Qwen3 maps."""

from __future__ import annotations

import contextlib, errno, hashlib, json, math, os, re, secrets, stat, struct, sys, tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import blake3
import numpy as np

from ck_core.jcs import JsonContractError, loads_strict_ijson
from ck_core.validators import (
    ArtifactValidationError, GGML_TYPES, GGUF_SCALAR_SIZES, MAX_GGUF_METADATA_BYTES, MAX_TENSOR_NUMEL,
    SAFETENSORS_DTYPE_BYTES, _check_finite_floats, _max_json_depth, validate_gguf_bytes, validate_safetensors_bytes,
)


_FINITE_SCAN_SLICE_BYTES = 1_048_576


def _check_finite_floats_fast(dtype: str, raw: memoryview) -> None:
    nbytes = len(raw)
    if dtype == "F32":
        if nbytes % 4 != 0:
            raise ArtifactValidationError("F32 buffer length not divisible by 4")
        for off in range(0, nbytes, _FINITE_SCAN_SLICE_BYTES):
            if not bool(np.all(np.isfinite(np.frombuffer(raw[off : off + _FINITE_SCAN_SLICE_BYTES], dtype="<f4")))):
                raise ArtifactValidationError("non-finite F32 value (NaN or Inf) detected")
    elif dtype == "F64":
        if nbytes % 8 != 0:
            raise ArtifactValidationError("F64 buffer length not divisible by 8")
        for off in range(0, nbytes, _FINITE_SCAN_SLICE_BYTES):
            if not bool(np.all(np.isfinite(np.frombuffer(raw[off : off + _FINITE_SCAN_SLICE_BYTES], dtype="<f8")))):
                raise ArtifactValidationError("non-finite F64 value (NaN or Inf) detected")
    elif dtype == "F16":
        if nbytes % 2 != 0:
            raise ArtifactValidationError("F16 buffer length not divisible by 2")
        mask = np.uint16(0x7C00)
        for off in range(0, nbytes, _FINITE_SCAN_SLICE_BYTES):
            if bool(np.any((np.frombuffer(raw[off : off + _FINITE_SCAN_SLICE_BYTES], dtype="<u2") & mask) == mask)):
                raise ArtifactValidationError("non-finite F16 value (NaN or Inf) detected")
    elif dtype == "BF16":
        if nbytes % 2 != 0:
            raise ArtifactValidationError("BF16 buffer length not divisible by 2")
        mask = np.uint16(0x7F80)
        for off in range(0, nbytes, _FINITE_SCAN_SLICE_BYTES):
            if bool(np.any((np.frombuffer(raw[off : off + _FINITE_SCAN_SLICE_BYTES], dtype="<u2") & mask) == mask)):
                raise ArtifactValidationError("non-finite BF16 value (NaN or Inf) detected")
    else:
        _check_finite_floats(dtype, raw)

GGUF_TYPE_UINT8, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16 = 0, 1, 2, 3
GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL = 4, 5, 6, 7
GGUF_TYPE_STRING, GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, GGUF_TYPE_INT64, GGUF_TYPE_FLOAT64 = 8, 9, 10, 11, 12

_GGUF_SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
_ST_TO_GGML = {"F32": 0, "F16": 1, "I8": 24, "I16": 25, "I32": 26, "I64": 27, "F64": 28, "BF16": 30}
_GGML_TO_ST = {v: k for k, v in _ST_TO_GGML.items()}
_DTYPE_FMT = {"F32": "f", "F64": "d", "F16": "e", "U8": "B", "I8": "b", "U16": "H", "I16": "h", "U32": "I", "I32": "i", "U64": "Q", "I64": "q"}
_FLOAT_DTYPES = frozenset({"F32", "F64", "F16", "BF16"})
_HF_TO_GGUF = {("self_attn", "q_proj"): "attn_q", ("self_attn", "k_proj"): "attn_k", ("self_attn", "v_proj"): "attn_v", ("self_attn", "o_proj"): "attn_output", ("mlp", "gate_proj"): "ffn_gate", ("mlp", "up_proj"): "ffn_up", ("mlp", "down_proj"): "ffn_down"}
_GGUF_TO_HF = {v: k for k, v in _HF_TO_GGUF.items()}
_BASE_HF_TO_GGUF = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
_BASE_GGUF_TO_HF = {v: k for k, v in _BASE_HF_TO_GGUF.items()}
_PEFT_RE = re.compile(r"\A(?:base_model\.model\.)?(?:model\.)?layers\.(?P<layer>\d+)\.(?P<block>self_attn|mlp)\.(?P<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(?P<side>[AB])(?:\.default)?\.weight\Z")
_GGUF_RE = re.compile(r"\Ablk\.(?P<layer>\d+)\.(?P<proj>attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight\.lora_(?P<side>[ab])\Z")
_GGUF_W_RE = re.compile(r"\Ablk\.(?P<layer>\d+)\.(?P<proj>attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight\Z")
_HF_W_RE = re.compile(r"\Amodel\.layers\.(?P<layer>\d+)\.(?P<block>self_attn|mlp)\.(?P<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight\Z")
_HF_NORM_RE = re.compile(r"\Amodel\.layers\.(?P<layer>\d+)\.(?P<kind>input_layernorm|post_attention_layernorm|self_attn\.q_norm|self_attn\.k_norm)\.weight\Z")
_HF_NORM_MAP = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm"}
_DARWIN_OS_LINKS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})


class IncompleteHeaderError(ArtifactValidationError):
    """Raised when a streamed GGUF or safetensors prefix ends before header completion."""


class RawGgufBytes(bytes):
    """Verbatim pre-encoded GGUF metadata payload bytes for lossless KV passthrough."""


@dataclass(frozen=True)
class TensorData:
    dtype: str; shape: tuple[int, ...]; data: bytes
    numel = property(lambda self: math.prod(self.shape))


def file_digests(raw: bytes) -> dict[str, Any]:
    return {"byte_length": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "blake3": blake3.blake3(raw).hexdigest()}


def assert_no_symlink_components(path: Path, *, check_leaf_hardlink: bool = False) -> None:
    parts = Path(os.path.abspath(path)).parts
    cur = Path(parts[0])
    for idx, part in enumerate(parts[1:], 1):
        cur = cur / part
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            break
        if stat.S_ISLNK(st.st_mode):
            if sys.platform == "darwin" and idx == 1 and cur in _DARWIN_OS_LINKS and os.readlink(cur) in {f"private/{cur.name}", f"/private/{cur.name}"}:
                continue
            raise ArtifactValidationError(f"symlink rejected: {cur}")
        if (idx < len(parts) - 1 and not stat.S_ISDIR(st.st_mode)) or (idx == len(parts) - 1 and check_leaf_hardlink and stat.S_ISREG(st.st_mode) and st.st_nlink > 1):
            raise ArtifactValidationError(f"non-directory ancestor or hardlink rejected: {cur}")


def fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_REG_NOFOLLOW_FLAGS = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)


def _open_dir_chain_nofollow(path: Path) -> int:
    if ".." in path.parts:
        raise ArtifactValidationError(f"parent traversal rejected in directory path: {path}")
    parts = Path(os.path.abspath(path)).parts
    if not parts or parts[0] != os.sep:
        raise ArtifactValidationError(f"expected absolute directory path: {path}")
    fd = os.open(os.sep, _DIR_NOFOLLOW_FLAGS)
    try:
        for idx, seg in enumerate(parts[1:], 1):
            try:
                nxt = os.open(seg, _DIR_NOFOLLOW_FLAGS, dir_fd=fd)
            except OSError as exc:
                if sys.platform == "darwin" and idx == 1 and seg in {"tmp", "var", "etc"} and exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    if os.readlink(f"/{seg}") not in {f"private/{seg}", f"/private/{seg}"}:
                        raise ArtifactValidationError(f"symlink rejected: /{seg}") from exc
                    priv_fd = os.open("private", _DIR_NOFOLLOW_FLAGS, dir_fd=fd)
                    try:
                        nxt = os.open(seg, _DIR_NOFOLLOW_FLAGS, dir_fd=priv_fd)
                    finally:
                        os.close(priv_fd)
                else:
                    raise ArtifactValidationError(f"symlink or non-directory component rejected at {seg!r} in {path}: {exc}") from exc
            try:
                if not stat.S_ISDIR(os.fstat(nxt).st_mode):
                    raise ArtifactValidationError(f"non-directory component rejected at {seg!r} in {path}")
                old_fd, fd = fd, nxt
            except BaseException:
                with contextlib.suppress(OSError): os.close(nxt)
                raise
            with contextlib.suppress(OSError): os.close(old_fd)
    except BaseException:
        with contextlib.suppress(OSError): os.close(fd)
        raise
    return fd


def _finalize_regular_fd(fd: int, label: Any, *, max_bytes: int | None = None, check_hardlink: bool = True) -> tuple[int, os.stat_result]:
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (check_hardlink and fst.st_nlink > 1):
            raise ArtifactValidationError(f"non-regular or hardlinked file rejected: {label}")
        if max_bytes is not None and (max_bytes < 0 or fst.st_size > max_bytes):
            raise ArtifactValidationError(f"file {label} size {fst.st_size} exceeds cap {max_bytes}")
        o_nb = getattr(os, "O_NONBLOCK", 0)
        if fcntl is not None and o_nb and ((fl := fcntl.fcntl(fd, fcntl.F_GETFL)) & o_nb):
            fcntl.fcntl(fd, fcntl.F_SETFL, fl & ~o_nb)
    except BaseException:
        os.close(fd); raise
    return fd, fst


def _open_regular_at_dir_fd(dir_fd: int, name: str, *, max_bytes: int | None = None, check_hardlink: bool = True) -> tuple[int, os.stat_result]:
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ArtifactValidationError(f"invalid leaf filename {name!r}")
    try:
        fd = os.open(name, _REG_NOFOLLOW_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        raise ArtifactValidationError(f"{'symlink rejected' if exc.errno == errno.ELOOP else 'cannot open without following symlinks'}: {name!r}: {exc}") from exc
    return _finalize_regular_fd(fd, repr(name), max_bytes=max_bytes, check_hardlink=check_hardlink)


def _open_regular_nofollow(path: Path, *, check_hardlink: bool = False, max_bytes: int | None = None) -> int:
    assert_no_symlink_components(path, check_leaf_hardlink=check_hardlink)
    try:
        fd = os.open(path, _REG_NOFOLLOW_FLAGS)
    except OSError as exc:
        raise ArtifactValidationError(f"cannot open {path}: {exc}") from exc
    return _finalize_regular_fd(fd, path, max_bytes=max_bytes, check_hardlink=check_hardlink)[0]


MAX_EAGER_READ_BYTES = 134_217_728


def read_regular_nofollow(
    path: Path,
    *,
    max_bytes: int | None = None,
    check_hardlink: bool = False,
    reject_if_exceeds: bool = False,
) -> bytes:
    if max_bytes is not None and max_bytes < 0:
        raise ArtifactValidationError(f"invalid negative max_bytes {max_bytes}")
    fd = _open_regular_nofollow(
        path,
        check_hardlink=check_hardlink,
        max_bytes=(max_bytes if reject_if_exceeds else None),
    )
    with os.fdopen(fd, "rb") as fh:
        st0 = os.fstat(fh.fileno())
        if max_bytes is not None and not reject_if_exceeds:
            return fh.read(max_bytes)
        if reject_if_exceeds and st0.st_size > MAX_EAGER_READ_BYTES:
            raise ArtifactValidationError(
                f"file {path} size {st0.st_size} exceeds eager-read cap {MAX_EAGER_READ_BYTES}; use a streaming FD path"
            )
        if reject_if_exceeds and max_bytes is not None:
            data = fh.read(min(st0.st_size, max_bytes) + 1)
            if len(data) > max_bytes:
                raise ArtifactValidationError(f"file {path} exceeds cap {max_bytes}")
        else:
            data = fh.read()
        st1 = os.fstat(fh.fileno())
        if (st1.st_dev, st1.st_ino, st1.st_size, st1.st_mtime_ns) != (
            st0.st_dev, st0.st_ino, st0.st_size, st0.st_mtime_ns
        ) or len(data) != st0.st_size:
            raise ArtifactValidationError(f"concurrent modification detected while reading {path}")
        return data


def fd_stat_key(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def pread_exact(fd: int, offset: int, n_bytes: int, label: str = "fd") -> bytes:
    if offset < 0 or n_bytes < 0:
        raise ArtifactValidationError(f"invalid pread bounds ({offset}, {n_bytes}) on {label}")
    if n_bytes == 0:
        return b""
    parts, cur, rem = [], offset, n_bytes
    while rem > 0:
        ch = os.pread(fd, min(rem, 1_048_576), cur)
        if not ch:
            raise ArtifactValidationError(f"unexpected EOF reading {label} at offset {cur}")
        parts.append(ch); cur += len(ch); rem -= len(ch)
    return parts[0] if len(parts) == 1 else b"".join(parts)


def stream_fd_raw_slice(fd: int, offset: int, n_bytes: int, chunk_size: int = 1_048_576) -> Iterator[bytes]:
    if offset < 0 or n_bytes < 0:
        raise ArtifactValidationError(f"invalid slice bounds ({offset}, {n_bytes})")
    cur, rem = offset, n_bytes
    while rem > 0:
        ch = os.pread(fd, min(rem, chunk_size), cur)
        if not ch:
            raise ArtifactValidationError(f"unexpected EOF streaming fd at offset {cur}")
        yield ch; cur += len(ch); rem -= len(ch)


def stream_fd_digests(fd: int) -> dict[str, Any]:
    h256, hb3, pos = hashlib.sha256(), blake3.blake3(), 0
    while ch := os.pread(fd, 1_048_576, pos):
        h256.update(ch); hb3.update(ch); pos += len(ch)
    return {"byte_length": pos, "sha256": h256.hexdigest(), "blake3": hb3.hexdigest()}


def verify_pinned_fd(
    fd: int,
    st0: os.stat_result,
    *,
    path: Path | None = None,
    expected_sha256: str | None = None,
    check_hardlink: bool = True,
    label: str = "input",
) -> None:
    st1 = os.fstat(fd)
    if not stat.S_ISREG(st1.st_mode) or (check_hardlink and st1.st_nlink != 1) or fd_stat_key(st1) != fd_stat_key(st0):
        raise ArtifactValidationError(f"concurrent modification detected on pinned {label} fd")
    if path is not None:
        try:
            pst = os.lstat(path)
        except OSError as exc:
            raise ArtifactValidationError(f"pinned {label} pathname vanished or inaccessible: {exc}") from exc
        if (pst.st_dev, pst.st_ino) != (st0.st_dev, st0.st_ino):
            raise ArtifactValidationError(f"concurrent pathname swap detected on pinned {label}")
    if expected_sha256 is not None:
        if stream_fd_digests(fd)["sha256"] != expected_sha256 or fd_stat_key(os.fstat(fd)) != fd_stat_key(st0):
            raise ArtifactValidationError(f"pinned {label} digest changed during merge")


def stream_file_digests(path: Path, *, check_hardlink: bool = False) -> dict[str, Any]:
    fd = _open_regular_nofollow(path, check_hardlink=check_hardlink)
    try:
        return stream_fd_digests(fd)
    finally:
        os.close(fd)


def stream_raw_slice(path: Path, offset: int, n_bytes: int, chunk_size: int = 1_048_576) -> Iterator[bytes]:
    fd = _open_regular_nofollow(path)
    try:
        yield from stream_fd_raw_slice(fd, offset, n_bytes, chunk_size=chunk_size)
    finally:
        os.close(fd)


def publish_exclusive_at_dir_fd(out_dir_fd: int, tmp_name: str, leaf_name: str, pub_st: os.stat_result, *, published: list[tuple[str, int, int]] | None = None) -> tuple[int, int]:
    linked = unlinked_tmp = False
    vfd = -1
    try:
        try:
            os.link(tmp_name, leaf_name, src_dir_fd=out_dir_fd, dst_dir_fd=out_dir_fd, follow_symlinks=False)
        except FileExistsError as exc:
            raise ArtifactValidationError(f"refusing to overwrite existing output target {leaf_name!r}") from exc
        linked = True
        os.unlink(tmp_name, dir_fd=out_dir_fd)
        unlinked_tmp = True
        os.fsync(out_dir_fd)
        vfd, vst = _open_regular_at_dir_fd(out_dir_fd, leaf_name, check_hardlink=True)
        if (vst.st_dev, vst.st_ino, vst.st_size) != (pub_st.st_dev, pub_st.st_ino, pub_st.st_size):
            raise ArtifactValidationError(f"published {leaf_name!r} failed post-link inode verification")
        os.close(vfd); vfd = -1; linked = False
        ident = (pub_st.st_dev, pub_st.st_ino)
        if published is not None:
            published.append((leaf_name, ident[0], ident[1]))
        return ident
    except BaseException as exc:
        if vfd >= 0:
            with contextlib.suppress(OSError):
                os.close(vfd)
        if not unlinked_tmp:
            try:
                os.unlink(tmp_name, dir_fd=out_dir_fd)
            except FileNotFoundError:
                pass
            except OSError as rb_exc:
                exc.add_note(f"rollback unlink of {tmp_name!r} failed: {rb_exc}")
        if linked:
            rollback_published_at_dir_fd(out_dir_fd, [(leaf_name, pub_st.st_dev, pub_st.st_ino)], exc)
        raise


def rollback_published_at_dir_fd(out_dir_fd: int, published: Sequence[tuple[str, int, int]], exc: BaseException) -> None:
    unlinked_any = False
    for leaf_name, dev, ino in reversed(published):
        try:
            cur_st = os.lstat(leaf_name, dir_fd=out_dir_fd)
            if (cur_st.st_dev, cur_st.st_ino) == (dev, ino):
                os.unlink(leaf_name, dir_fd=out_dir_fd); unlinked_any = True
            else:
                exc.add_note(f"rollback skipped unlink of {leaf_name!r}: inode changed")
        except FileNotFoundError:
            pass
        except OSError as rb_exc:
            exc.add_note(f"rollback unlink of published {leaf_name!r} failed: {rb_exc}")
    if unlinked_any:
        try: os.fsync(out_dir_fd)
        except OSError as rb_exc: exc.add_note(f"rollback fsync failed: {rb_exc}")


def _atomic_stream_write(out_path: Path, header_bytes: bytes, body_writer: Callable[[Callable[[bytes], None]], None], *, no_clobber: bool = False, dir_fd: int | None = None, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    if dir_fd is not None and not no_clobber:
        raise ArtifactValidationError("dir_fd requires no_clobber=True")
    leaf = out_path.name
    if not leaf or "/" in leaf or "\\" in leaf or leaf in {".", ".."}:
        raise ArtifactValidationError(f"invalid output filename {leaf!r}")
    if dir_fd is None:
        assert_no_symlink_components(out_path, check_leaf_hardlink=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    h256, hb3, total = hashlib.sha256(), blake3.blake3(), [0]
    def _write_fd(fd_in: int) -> os.stat_result:
        try:
            fh = os.fdopen(fd_in, "wb")
        except BaseException:
            with contextlib.suppress(OSError): os.close(fd_in)
            raise
        with fh:
            def _emit(buf: bytes) -> None:
                fh.write(buf); h256.update(buf); hb3.update(buf); total[0] += len(buf)
            _emit(header_bytes); body_writer(_emit); fh.flush(); os.fsync(fh.fileno())
            return os.fstat(fh.fileno())
    if no_clobber:
        owns_dfd = dir_fd is None
        dfd = _open_dir_chain_nofollow(out_path.parent.resolve(strict=True)) if owns_dfd else dir_fd
        assert dfd is not None
        tmp_name, created_tmp = f".{leaf}.{secrets.token_hex(12)}.tmp", False
        try:
            tfd = os.open(tmp_name, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0), 0o600, dir_fd=dfd)
            created_tmp = True
            pub_st = _write_fd(tfd)
            if pre_publish_check is not None:
                pre_publish_check()
            created_tmp = False
            publish_exclusive_at_dir_fd(dfd, tmp_name, leaf, pub_st, published=published)
            return {"byte_length": total[0], "sha256": h256.hexdigest(), "blake3": hb3.hexdigest()}
        except BaseException as exc:
            if created_tmp:
                try: os.unlink(tmp_name, dir_fd=dfd)
                except OSError as rb_exc: exc.add_note(f"rollback unlink of {tmp_name!r} failed: {rb_exc}")
            raise
        finally:
            if owns_dfd:
                with contextlib.suppress(OSError): os.close(dfd)
    fd, tmp = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{leaf}.", suffix=".tmp")
    try:
        _write_fd(fd)
        if pre_publish_check is not None:
            pre_publish_check()
        os.replace(tmp, out_path); fsync_dir(out_path.parent)
        return {"byte_length": total[0], "sha256": h256.hexdigest(), "blake3": hb3.hexdigest()}
    except BaseException:
        if os.path.exists(tmp):
            with contextlib.suppress(OSError): os.unlink(tmp)
        raise


def atomic_write_bytes(path: Path, data: bytes, *, no_clobber: bool = False, dir_fd: int | None = None, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> None:
    _atomic_stream_write(path, data, lambda _emit: None, no_clobber=no_clobber, dir_fd=dir_fd, pre_publish_check=pre_publish_check, published=published)


def f32_to_bf16_u16(value: float) -> int:
    if not math.isfinite(value):
        raise ArtifactValidationError(f"non-finite BF16 value: {value!r}")
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16


def bf16_u16_to_f32(bits: int) -> float:
    val = struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]
    if not math.isfinite(val):
        raise ArtifactValidationError("non-finite BF16 tensor element")
    return float(val)


def dequant_q4_0_bytes(raw: bytes, numel: int) -> bytes:
    if numel % 32 != 0 or len(raw) != (numel // 32) * 18:
        raise ArtifactValidationError(f"invalid Q4_0 buffer length {len(raw)} for numel={numel}")
    out = bytearray()
    for off in range(0, len(raw), 18):
        d = float(struct.unpack_from("<e", raw, off)[0])
        if not math.isfinite(d):
            raise ArtifactValidationError("non-finite Q4_0 block scale")
        qs = raw[off + 2 : off + 18]
        out += struct.pack("<32f", *([((b & 0x0F) - 8) * d for b in qs] + [((b >> 4) - 8) * d for b in qs]))
    return bytes(out)


def tensor_from_floats(values: Sequence[float], shape: Sequence[int], dtype: str = "F32") -> TensorData:
    shp = tuple(int(d) for d in shape)
    if any(d < 0 for d in shp) or len(values) != math.prod(shp) or any(not math.isfinite(v) for v in values) or dtype not in _FLOAT_DTYPES:
        raise ArtifactValidationError(f"invalid float tensor shape={shp!r} dtype={dtype!r}")
    n = len(values)
    raw = b"" if not n else (struct.pack(f"<{n}H", *(f32_to_bf16_u16(v) for v in values)) if dtype == "BF16" else struct.pack(f"<{n}{_DTYPE_FMT[dtype]}", *values))
    return TensorData(dtype, shp, raw)


def tensor_from_ints(values: Sequence[int], shape: Sequence[int], dtype: str) -> TensorData:
    shp = tuple(int(d) for d in shape)
    if dtype not in _DTYPE_FMT or dtype in _FLOAT_DTYPES or any(d < 0 for d in shp) or len(values) != math.prod(shp):
        raise ArtifactValidationError(f"invalid int tensor shape={shp!r} dtype={dtype!r}")
    return TensorData(dtype, shp, struct.pack(f"<{len(values)}{_DTYPE_FMT[dtype]}", *values) if values else b"")


def tensor_to_f64_list(tensor: TensorData) -> list[float]:
    n = tensor.numel
    if n == 0:
        return []
    if tensor.dtype not in _FLOAT_DTYPES:
        raise ArtifactValidationError(f"tensor dtype {tensor.dtype!r} is not float")
    out = [bf16_u16_to_f32(b) for b in struct.unpack(f"<{n}H", tensor.data)] if tensor.dtype == "BF16" else [float(x) for x in struct.unpack(f"<{n}{_DTYPE_FMT[tensor.dtype]}", tensor.data)]
    if any(not math.isfinite(x) for x in out):
        raise ArtifactValidationError("non-finite float decoded from tensor")
    return out


def tensor_to_f64_matrix(tensor: TensorData) -> list[list[float]]:
    if len(tensor.shape) != 2:
        raise ArtifactValidationError(f"expected 2D tensor, got {tensor.shape!r}")
    r, c, flat = tensor.shape[0], tensor.shape[1], tensor_to_f64_list(tensor)
    return [flat[i * c : (i + 1) * c] for i in range(r)]


def matrix_to_tensor(matrix: Sequence[Sequence[float]], dtype: str = "F32") -> TensorData:
    rows, cols = len(matrix), (len(matrix[0]) if matrix else 0)
    if any(len(row) != cols for row in matrix):
        raise ArtifactValidationError("ragged 2D matrix")
    return tensor_from_floats([float(x) for row in matrix for x in row], (rows, cols), dtype=dtype)


def parse_safetensors_header_prefix(data: bytes, *, total_size: int | None = None) -> dict[str, Any]:
    if len(data) < 8:
        raise IncompleteHeaderError("safetensors prefix shorter than 8 bytes")
    hlen = struct.unpack_from("<Q", data, 0)[0]
    if not (2 <= hlen <= 104_857_600):
        raise ArtifactValidationError(f"safetensors header length {hlen} out of bounds")
    if 8 + hlen > len(data):
        raise IncompleteHeaderError(f"need {8 + hlen} bytes for safetensors header")
    try:
        header = loads_strict_ijson(data[8 : 8 + hlen])
    except (JsonContractError, RecursionError, OverflowError, ValueError) as exc:
        raise ArtifactValidationError(f"invalid safetensors header JSON: {exc}") from exc
    if not isinstance(header, dict) or _max_json_depth(header, limit=4) > 4:
        raise ArtifactValidationError("safetensors header must be JSON object with depth <= 4")
    intervals, metadata = [], {}
    for key, val in header.items():
        if key == "__metadata__":
            if not isinstance(val, dict) or not all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in val.items()) or len(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 65_536:
                raise ArtifactValidationError("invalid or oversized safetensors __metadata__")
            metadata = {str(mk): str(mv) for mk, mv in val.items()}; continue
        if len(intervals) >= 65_536 or not isinstance(val, dict) or set(val) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactValidationError(f"malformed descriptor for {key!r}")
        dt, shp, offs = val["dtype"], val["shape"], val["data_offsets"]
        if not isinstance(dt, str) or dt not in SAFETENSORS_DTYPE_BYTES or not isinstance(shp, list) or any(not isinstance(d, int) or isinstance(d, bool) or d < 0 for d in shp) or not isinstance(offs, list) or len(offs) != 2 or any(not isinstance(o, int) or isinstance(o, bool) or o < 0 for o in offs) or offs[0] > offs[1] or math.prod(shp) > MAX_TENSOR_NUMEL or offs[1] - offs[0] != math.prod(shp) * SAFETENSORS_DTYPE_BYTES[dt]:
            raise ArtifactValidationError(f"invalid dtype/shape/offsets for {key!r}")
        intervals.append((offs[0], offs[1], dt, key, [int(d) for d in shp]))
    intervals.sort(key=lambda x: (x[0], x[1]))
    cursor, tensors = 0, []
    for b0, b1, dt, nm, shp in intervals:
        if b0 != cursor:
            raise ArtifactValidationError(f"overlapping or gapped safetensors offsets at {nm!r}")
        cursor = b1; tensors.append({"name": nm, "dtype": dt, "shape": shp, "begin": b0, "end": b1, "n_bytes": b1 - b0})
    if total_size is not None and 8 + hlen + cursor != total_size:
        raise ArtifactValidationError(f"safetensors size mismatch: {8 + hlen + cursor} != {total_size}")
    return {"header_bytes": hlen, "data_start_offset": 8 + hlen, "tensor_count": len(tensors), "total_tensor_bytes": cursor, "metadata": metadata, "tensors": tensors}


def read_safetensors(data: bytes) -> tuple[dict[str, str], dict[str, TensorData]]:
    validate_safetensors_bytes(data)
    hdr = parse_safetensors_header_prefix(data, total_size=len(data))
    payload = memoryview(data)[int(hdr["data_start_offset"]) :]
    return dict(hdr["metadata"]), {d["name"]: TensorData(d["dtype"], tuple(d["shape"]), bytes(payload[d["begin"] : d["end"]])) for d in hdr["tensors"]}


def read_safetensors_tensor_slice_fd(fd: int, desc: Mapping[str, Any], data_start: int) -> TensorData:
    return TensorData(str(desc["dtype"]), tuple(int(d) for d in desc["shape"]), pread_exact(fd, data_start + int(desc["begin"]), int(desc["n_bytes"]), label=str(desc["name"])))


def read_safetensors_tensor_slice(path: Path, desc: Mapping[str, Any], data_start: int) -> TensorData:
    return TensorData(str(desc["dtype"]), tuple(int(d) for d in desc["shape"]), b"".join(stream_raw_slice(path, data_start + int(desc["begin"]), int(desc["n_bytes"]))))


def write_safetensors(tensors: Mapping[str, TensorData], metadata: Mapping[str, str] | None = None) -> bytes:
    header: dict[str, Any] = {"__metadata__": {str(k): str(metadata[k]) for k in sorted(metadata)}} if metadata else {}
    chunks, off = [], 0
    for name in sorted(tensors):
        t = tensors[name]
        if t.dtype not in SAFETENSORS_DTYPE_BYTES or len(t.data) != t.numel * SAFETENSORS_DTYPE_BYTES[t.dtype]:
            raise ArtifactValidationError(f"invalid tensor {name!r}")
        header[name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [off, off + len(t.data)]}
        chunks.append(t.data); off += len(t.data)
    hraw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out = struct.pack("<Q", len(hraw)) + hraw + b"".join(chunks)
    validate_safetensors_bytes(out)
    return out


def stream_write_safetensors(out_path: Path, specs: Sequence[tuple[str, str, Sequence[int], int]], payload_iter: Iterable[tuple[str, str, Iterable[bytes]]], metadata: Mapping[str, str] | None = None, *, no_clobber: bool = False, dir_fd: int | None = None, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    header: dict[str, Any] = {"__metadata__": {str(k): str(metadata[k]) for k in sorted(metadata)}} if metadata else {}
    off, smap = 0, {}
    for nm, dt, shp, nb in specs:
        if dt not in SAFETENSORS_DTYPE_BYTES or nb != math.prod(shp) * SAFETENSORS_DTYPE_BYTES[dt]:
            raise ArtifactValidationError(f"invalid streaming safetensors spec for {nm!r}")
        header[nm] = {"dtype": dt, "shape": [int(d) for d in shp], "data_offsets": [off, off + nb]}; smap[nm] = (dt, nb); off += nb
    hraw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    def _body(emit: Callable[[bytes], None]) -> None:
        seen = 0
        for nm, dt, chunks in payload_iter:
            edt, enb = smap[nm]
            if dt != edt:
                raise ArtifactValidationError(f"dtype mismatch streaming {nm!r}")
            w = 0
            for ch in chunks:
                if dt in _FLOAT_DTYPES:
                    _check_finite_floats_fast(dt, memoryview(ch))
                emit(ch); w += len(ch)
            if w != enb:
                raise ArtifactValidationError(f"byte length mismatch streaming {nm!r}: {w} != {enb}")
            seen += 1
        if seen != len(specs):
            raise ArtifactValidationError("streaming safetensors tensor count mismatch")
    return _atomic_stream_write(out_path, struct.pack("<Q", len(hraw)) + hraw, _body, no_clobber=no_clobber, dir_fd=dir_fd, pre_publish_check=pre_publish_check, published=published)


class _PrefixReader:
    def __init__(self, data: bytes, bound: int | None = None) -> None:
        self.data, self.pos, self.bound = data, 0, (len(data) if bound is None else bound)

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.bound:
            raise IncompleteHeaderError(f"truncated GGUF prefix at {self.pos}") if (n >= 0 and self.pos + n > len(self.data)) else ArtifactValidationError("GGUF metadata cap exceeded")
        out = self.data[self.pos : self.pos + n]; self.pos += n; return out

    u32 = lambda self: int(struct.unpack("<I", self.take(4))[0])
    u64 = lambda self: int(struct.unpack("<Q", self.take(8))[0])

    def string(self) -> str:
        ln = self.u64()
        if ln > 1_048_576:
            raise ArtifactValidationError(f"GGUF string length {ln} > 1 MiB")
        try:
            return self.take(ln).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ArtifactValidationError(f"invalid UTF-8 in GGUF string: {exc}") from exc


def _decode_gguf_value(reader: _PrefixReader, vt: int, *, skip_large_arrays: bool, depth: int = 0) -> Any:
    if depth > 4:
        raise ArtifactValidationError("GGUF nested array depth exceeded")
    if vt == GGUF_TYPE_STRING:
        return reader.string()
    if vt == GGUF_TYPE_ARRAY:
        et, cnt = reader.u32(), reader.u64()
        if cnt > 1_048_576:
            raise ArtifactValidationError(f"GGUF array length {cnt} > 1,048,576")
        if et in GGUF_SCALAR_SIZES:
            raw = reader.take(cnt * GGUF_SCALAR_SIZES[et])
            if et == GGUF_TYPE_BOOL and (raw.count(0) + raw.count(1) != len(raw)):
                raise ArtifactValidationError("invalid GGUF bool byte in array")
            return {"_skipped_array_len": cnt} if (skip_large_arrays and cnt > 256) else [bool(b) if et == GGUF_TYPE_BOOL else struct.unpack_from(_GGUF_SCALAR_FMT[et], raw, i * GGUF_SCALAR_SIZES[et])[0] for i, b in (enumerate(raw) if et == GGUF_TYPE_BOOL else ((i, 0) for i in range(cnt)))]
        if et == GGUF_TYPE_STRING:
            if skip_large_arrays and cnt > 256:
                for _ in range(cnt):
                    sl = reader.u64()
                    if sl > 1_048_576:
                        raise ArtifactValidationError("GGUF string length > 1 MiB")
                    reader.take(sl)
                return {"_skipped_array_len": cnt}
            return [reader.string() for _ in range(cnt)]
        if et == GGUF_TYPE_ARRAY:
            return [_decode_gguf_value(reader, et, skip_large_arrays=skip_large_arrays, depth=depth + 1) for _ in range(cnt)]
        raise ArtifactValidationError(f"unknown GGUF array element type {et}")
    if vt not in _GGUF_SCALAR_FMT:
        raise ArtifactValidationError(f"unknown GGUF scalar type {vt}")
    val = struct.unpack(_GGUF_SCALAR_FMT[vt], reader.take(GGUF_SCALAR_SIZES[vt]))[0]
    if vt == GGUF_TYPE_BOOL:
        if val not in (0, 1):
            raise ArtifactValidationError(f"invalid GGUF bool byte {val}")
        return bool(val)
    return val


def parse_gguf_header(data: bytes, *, require_v3: bool = False, skip_large_arrays: bool = True, total_size: int | None = None) -> dict[str, Any]:
    if len(data) < 24:
        raise IncompleteHeaderError("GGUF prefix shorter than 24 bytes")
    r = _PrefixReader(data)
    if r.take(4) != b"GGUF":
        raise ArtifactValidationError("invalid GGUF magic bytes")
    ver = r.u32()
    if ver != 3 and (require_v3 or ver != 2):
        raise ArtifactValidationError(f"unsupported GGUF version {ver}")
    tc, kc = r.u64(), r.u64()
    if tc > 65_536 or kc > 65_536:
        raise ArtifactValidationError("GGUF tensor_count or kv_count exceeds 65,536")
    r.bound = min(len(data), r.pos + MAX_GGUF_METADATA_BYTES)
    kv, kv_t, kv_raw = {}, {}, {}
    for _ in range(kc):
        k = r.string()
        if k in kv:
            raise ArtifactValidationError(f"duplicate GGUF metadata key: {k!r}")
        vt = r.u32(); vs = r.pos; kv_t[k] = vt; kv[k] = _decode_gguf_value(r, vt, skip_large_arrays=skip_large_arrays); kv_raw[k] = data[vs : r.pos]
    align = kv.get("general.alignment", 32)
    if ("general.alignment" in kv_t and kv_t["general.alignment"] not in (GGUF_TYPE_UINT32, GGUF_TYPE_UINT64)) or not isinstance(align, int) or isinstance(align, bool) or not (32 <= align <= 4096) or (align & (align - 1)) != 0:
        raise ArtifactValidationError(f"invalid GGUF alignment {align!r}")
    if "general.file_type" in kv_t and (kv_t["general.file_type"] not in (GGUF_TYPE_UINT32, GGUF_TYPE_UINT64) or not isinstance(kv["general.file_type"], int) or isinstance(kv["general.file_type"], bool)):
        raise ArtifactValidationError(f"invalid GGUF general.file_type {kv['general.file_type']!r} (expected UINT32/UINT64)")
    seen, tensors, intervals, total_b = set(), [], [], 0
    for _ in range(tc):
        nm = r.string()
        if not nm:
            raise ArtifactValidationError("empty GGUF tensor name rejected")
        if nm in seen:
            raise ArtifactValidationError(f"duplicate GGUF tensor name: {nm!r}")
        seen.add(nm); nd = r.u32()
        if not (1 <= nd <= 4):
            raise ArtifactValidationError(f"GGUF tensor {nm!r} n_dims outside [1, 4]")
        dims = [r.u64() for _ in range(nd)]
        gt, off = r.u32(), r.u64()
        if any(d == 0 for d in dims) or math.prod(dims) > MAX_TENSOR_NUMEL or gt not in GGML_TYPES or off % align != 0 or dims[0] % GGML_TYPES[gt][1] != 0:
            raise ArtifactValidationError(f"invalid dims/type/offset for {nm!r}")
        tname, be, bb = GGML_TYPES[gt]
        nb = (dims[0] // be) * bb * math.prod(dims[1:])
        total_b += nb; intervals.append((off, off + nb, nm))
        tensors.append({"name": nm, "dims": dims, "ggml_type": gt, "ggml_type_name": tname, "offset": off, "n_bytes": nb})
    r.bound = len(data)
    ds = ((r.pos + align - 1) // align) * align
    if ds > len(data):
        raise IncompleteHeaderError(f"GGUF header alignment padding truncated ({ds} > {len(data)})")
    if any(b != 0 for b in data[r.pos : ds]):
        raise ArtifactValidationError("non-zero GGUF header alignment padding")
    intervals.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    for s, e, nm in intervals:
        if s < cur:
            raise ArtifactValidationError(f"overlapping GGUF tensor offsets at {nm!r}")
        cur = e
    if total_size is not None and total_size not in (ds + cur, ds + ((cur + align - 1) // align) * align):
        raise ArtifactValidationError(f"GGUF file size {total_size} mismatches tensor region end {ds + cur}")
    return {"version": ver, "kv_count": kc, "tensor_count": tc, "alignment": align, "metadata": kv, "kv_types": kv_t, "kv_raw": kv_raw, "tensors": tensors, "header_end_offset": r.pos, "data_start_offset": ds, "total_tensor_bytes": total_b}


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8", errors="strict")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_value(vt: int, val: Any) -> bytes:
    if vt == GGUF_TYPE_STRING:
        return _pack_gguf_str(str(val))
    if vt == GGUF_TYPE_ARRAY:
        return struct.pack("<IQ", int(val[0]), len(val[1])) + b"".join(_pack_gguf_value(int(val[0]), el) for el in val[1])
    if vt == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if bool(val) else 0)
    if vt not in _GGUF_SCALAR_FMT or (vt in (GGUF_TYPE_FLOAT32, GGUF_TYPE_FLOAT64) and not math.isfinite(float(val))):
        raise ArtifactValidationError(f"invalid GGUF KV value ({vt}, {val!r})")
    return struct.pack(_GGUF_SCALAR_FMT[vt], val)


def _build_gguf_header_bytes(kv: Mapping[str, tuple[int, Any]], specs: Sequence[tuple[str, Sequence[int], int, int]], alignment: int) -> tuple[bytes, dict[str, tuple[int, int, int]]]:
    if not (32 <= alignment <= 4096) or (alignment & (alignment - 1)) != 0:
        raise ArtifactValidationError(f"invalid GGUF alignment {alignment}")
    kv_items = sorted([(k, kv[k][0], kv[k][1]) for k in kv] + ([] if "general.alignment" in kv else [("general.alignment", GGUF_TYPE_UINT32, alignment)]), key=lambda x: x[0])
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(specs), len(kv_items))
    for k, vt, v in kv_items:
        out += _pack_gguf_str(k) + struct.pack("<I", vt) + (bytes(v) if isinstance(v, RawGgufBytes) else _pack_gguf_value(vt, v))
    lay, cur = {}, 0
    for nm, gdims, gt, nb in specs:
        pad = (alignment - (cur % alignment)) % alignment; off = cur + pad; lay[nm] = (pad, gt, nb); cur = off + nb
        out += _pack_gguf_str(nm) + struct.pack("<I", len(gdims)) + b"".join(struct.pack("<Q", int(d)) for d in gdims) + struct.pack("<IQ", gt, off)
    return bytes(out) + b"\x00" * ((alignment - (len(out) % alignment)) % alignment), lay


def write_gguf_v3(kv: Mapping[str, tuple[int, Any]], tensors: Mapping[str, tuple[TensorData, Sequence[int]]], *, alignment: int = 32, pure_training_profile: bool = False) -> bytes:
    specs = [(nm, gd, _ST_TO_GGML[td.dtype], len(td.data)) for nm, (td, gd) in sorted(tensors.items()) if td.dtype in _ST_TO_GGML]
    if len(specs) != len(tensors):
        raise ArtifactValidationError("unsupported dtype in GGUF v3 tensor map")
    hdr, lay = _build_gguf_header_bytes(kv, specs, alignment)
    raw = hdr + b"".join((b"\x00" * lay[nm][0]) + tensors[nm][0].data for nm, _, _, _ in specs)
    validate_gguf_bytes(raw, require_v3=True, pure_training_profile=pure_training_profile)
    return raw


def stream_write_gguf_v3(out_path: Path, kv: Mapping[str, tuple[int, Any]], specs: Sequence[tuple[str, Sequence[int], int, int]], payload_iter: Iterable[tuple[str, Iterable[bytes]]], *, alignment: int = 32, no_clobber: bool = False, dir_fd: int | None = None, pre_publish_check: Callable[[], None] | None = None, published: list[tuple[str, int, int]] | None = None) -> dict[str, Any]:
    hdr, lay = _build_gguf_header_bytes(kv, specs, alignment)
    def _body(emit: Callable[[bytes], None]) -> None:
        seen = 0
        for nm, chunks in payload_iter:
            pad, gt, enb = lay[nm]
            if pad:
                emit(b"\x00" * pad)
            dt, w = _GGML_TO_ST.get(gt), 0
            for ch in chunks:
                if dt in _FLOAT_DTYPES:
                    _check_finite_floats_fast(dt, memoryview(ch))
                emit(ch); w += len(ch)
            if w != enb:
                raise ArtifactValidationError(f"byte length mismatch streaming GGUF {nm!r}: {w} != {enb}")
            seen += 1
        if seen != len(specs):
            raise ArtifactValidationError("streaming GGUF tensor count mismatch")
    return _atomic_stream_write(out_path, hdr, _body, no_clobber=no_clobber, dir_fd=dir_fd, pre_publish_check=pre_publish_check, published=published)


def read_gguf_tensor_slice_fd(fd: int, desc: Mapping[str, Any], data_start: int) -> TensorData:
    gt = int(desc["ggml_type"])
    if gt not in _GGML_TO_ST:
        raise ArtifactValidationError(f"quantized tensor {desc['name']!r} not dense-readable")
    return TensorData(_GGML_TO_ST[gt], tuple(reversed([int(d) for d in desc["dims"]])), pread_exact(fd, data_start + int(desc["offset"]), int(desc["n_bytes"]), label=str(desc["name"])))


def read_gguf_tensor_slice(path: Path, desc: Mapping[str, Any], data_start: int) -> TensorData:
    gt = int(desc["ggml_type"])
    if gt not in _GGML_TO_ST:
        raise ArtifactValidationError(f"quantized tensor {desc['name']!r} not dense-readable")
    return TensorData(_GGML_TO_ST[gt], tuple(reversed([int(d) for d in desc["dims"]])), b"".join(stream_raw_slice(path, data_start + int(desc["offset"]), int(desc["n_bytes"]))))


def read_gguf_tensors(data: bytes, *, require_v3: bool = True) -> tuple[dict[str, Any], dict[str, tuple[TensorData, list[int]]]]:
    validate_gguf_bytes(data, require_v3=require_v3)
    hdr = parse_gguf_header(data, require_v3=require_v3, skip_large_arrays=False, total_size=len(data))
    ds, out = int(hdr["data_start_offset"]), {}
    for d in hdr["tensors"]:
        gt = int(d["ggml_type"])
        if gt not in _GGML_TO_ST:
            raise ArtifactValidationError(f"quantized tensor {d['name']!r} not dense-readable")
        gd = [int(x) for x in d["dims"]]
        out[str(d["name"])] = (TensorData(_GGML_TO_ST[gt], tuple(reversed(gd)), data[ds + int(d["offset"]) : ds + int(d["offset"]) + int(d["n_bytes"])]), gd)
    return hdr["metadata"], out


def canonical_adapter_sha256(kind: str, tensor_file: Path, data_start: int, layer_descs: Mapping[str, tuple[dict[str, Any], dict[str, Any]]], *, fd: int | None = None) -> str:
    entries = sorted([(gguf_to_peft_lora_name(f"{bl}.lora_{s}"), (int(d["shape"][0]), int(d["shape"][1])) if kind == "safetensors" else (int(d["dims"][1]), int(d["dims"][0])), d) for bl, (da, db) in layer_descs.items() for s, d in (("a", da), ("b", db))], key=lambda x: x[0])
    header, off = {}, 0
    for pn, shp, _ in entries:
        nb = shp[0] * shp[1] * 4; header[pn] = {"dtype": "F32", "shape": [shp[0], shp[1]], "data_offsets": [off, off + nb]}; off += nb
    hraw = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    h = hashlib.sha256(); h.update(struct.pack("<Q", len(hraw))); h.update(hraw)
    for _, shp, d in entries:
        td = (read_safetensors_tensor_slice_fd(fd, d, data_start) if kind == "safetensors" else read_gguf_tensor_slice_fd(fd, d, data_start)) if fd is not None else (read_safetensors_tensor_slice(tensor_file, d, data_start) if kind == "safetensors" else read_gguf_tensor_slice(tensor_file, d, data_start))
        td = tensor_from_floats(tensor_to_f64_list(td), shp, "F32") if td.dtype != "F32" else td
        _check_finite_floats_fast("F32", memoryview(td.data)); h.update(td.data)
    return h.hexdigest()


def peft_to_gguf_lora_name(peft_name: str) -> str:
    if not (m := _PEFT_RE.match(peft_name)):
        raise ArtifactValidationError(f"unsupported PEFT LoRA name: {peft_name!r}")
    return f"blk.{int(m.group('layer'))}.{_HF_TO_GGUF[(m.group('block'), m.group('proj'))]}.weight.lora_{m.group('side').lower()}"


def gguf_to_peft_lora_name(gguf_name: str) -> str:
    if not (m := _GGUF_RE.match(gguf_name)):
        raise ArtifactValidationError(f"unsupported GGUF LoRA name: {gguf_name!r}")
    blk, proj = _GGUF_TO_HF[m.group("proj")]
    return f"base_model.model.model.layers.{int(m.group('layer'))}.{blk}.{proj}.lora_{m.group('side').upper()}.weight"


def gguf_to_hf_base_weight_name(gguf_weight_name: str) -> str:
    if gguf_weight_name in _BASE_GGUF_TO_HF:
        return _BASE_GGUF_TO_HF[gguf_weight_name]
    if not (m := _GGUF_W_RE.match(gguf_weight_name)):
        raise ArtifactValidationError(f"unsupported GGUF base weight name: {gguf_weight_name!r}")
    blk, proj = _GGUF_TO_HF[m.group("proj")]
    return f"model.layers.{int(m.group('layer'))}.{blk}.{proj}.weight"


def hf_to_gguf_base_weight_name(hf_name: str) -> str:
    if hf_name in _BASE_HF_TO_GGUF:
        return _BASE_HF_TO_GGUF[hf_name]
    if m := _HF_W_RE.match(hf_name):
        return f"blk.{int(m.group('layer'))}.{_HF_TO_GGUF[(m.group('block'), m.group('proj'))]}.weight"
    return f"blk.{int(m.group('layer'))}.{_HF_NORM_MAP[m.group('kind')]}.weight" if (m := _HF_NORM_RE.match(hf_name)) else hf_name


def canonical_layer_base_from_lora_name(name: str) -> tuple[str, str]:
    base, side = (name if _GGUF_RE.match(name) else peft_to_gguf_lora_name(name)).rsplit(".lora_", 1)
    return base, side
