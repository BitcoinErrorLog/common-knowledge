# SPDX-License-Identifier: Apache-2.0
"""Pure-Python ELF, Mach-O (thin & fat), and PE/COFF binary dependency & dlopen scanners."""

from __future__ import annotations

import re
import struct
from pathlib import Path

from ck_core.constants import BANNED_NATIVE_LIBRARY_PREFIXES

_LC_DYLIB_CMDS = frozenset({0x0000000C, 0x80000018, 0x8000001F})
_FAT_MAGICS = frozenset({0xCAFEBABE, 0xBEBAFECA, 0xCAFEBABF, 0xBFBAFECA})
_THIN_MAGICS = {0xFEEDFACE: (">", False), 0xCEFAEDFE: ("<", False), 0xFEEDFACF: (">", True), 0xCFFAEDFE: ("<", True)}
_ASCII_STR_RE = re.compile(rb"[\x20-\x7e]{5,}")


def is_banned_native_lib(lib_name: str) -> bool:
    base = Path(lib_name.replace("\\", "/")).name.lower()
    return any(base.startswith(p) for p in BANNED_NATIVE_LIBRARY_PREFIXES)


def _cstr(buf: bytes, offset: int, limit: int | None = None) -> str:
    bound = len(buf) if limit is None else min(len(buf), limit)
    if offset < 0 or offset >= bound:
        return ""
    nul = buf.find(b"\x00", offset, bound)
    return buf[offset : (bound if nul == -1 else nul)].decode("utf-8", errors="replace")


def parse_elf_dependencies(raw: bytes) -> tuple[list[str], bool]:
    """Extract ELF DT_NEEDED shared libraries and whether dlopen/dlsym/dlmopen is imported."""
    if len(raw) < 52 or not raw.startswith(b"\x7fELF") or raw[4] not in (1, 2):
        return [], False
    is64, end = raw[4] == 2, ("<" if raw[5] == 1 else ">")
    if is64 and len(raw) >= 64:
        e_shoff = struct.unpack_from(f"{end}Q", raw, 40)[0]
        e_shentsize, e_shnum = struct.unpack_from(f"{end}HH", raw, 58)
    else:
        e_shoff = struct.unpack_from(f"{end}I", raw, 32)[0]
        e_shentsize, e_shnum = struct.unpack_from(f"{end}HH", raw, 46)

    sections: list[tuple[int, int, int, int, int]] = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        if off + e_shentsize > len(raw):
            break
        if is64 and e_shentsize >= 64:
            sh_type = struct.unpack_from(f"{end}I", raw, off + 4)[0]
            sh_off, sh_sz = struct.unpack_from(f"{end}QQ", raw, off + 24)
            sh_link = struct.unpack_from(f"{end}I", raw, off + 40)[0]
            sh_ent = struct.unpack_from(f"{end}Q", raw, off + 56)[0]
        elif not is64 and e_shentsize >= 40:
            sh_type = struct.unpack_from(f"{end}I", raw, off + 4)[0]
            sh_off, sh_sz, sh_link = struct.unpack_from(f"{end}III", raw, off + 16)
            sh_ent = struct.unpack_from(f"{end}I", raw, off + 36)[0]
        else:
            break
        sections.append((sh_type, sh_off, sh_sz, sh_link, sh_ent))

    needed: list[str] = []
    has_dlopen = False
    for sh_type, sh_off, sh_sz, sh_link, sh_ent in sections:
        if sh_link >= len(sections):
            continue
        _, s_off, s_sz, _, _ = sections[sh_link]
        if s_off + s_sz > len(raw) or sh_off + sh_sz > len(raw):
            continue
        strtab = raw[s_off : s_off + s_sz]
        if sh_type == 6:  # SHT_DYNAMIC
            step, fmt = (16, f"{end}QQ") if is64 else (8, f"{end}II")
            for pos in range(sh_off, sh_off + sh_sz - step + 1, step):
                tag, val = struct.unpack_from(fmt, raw, pos)
                if tag == 0:
                    break
                if tag == 1 and (name := _cstr(strtab, val)):
                    needed.append(name)
        elif sh_type == 11 and sh_ent >= 16:  # SHT_DYNSYM
            for pos in range(sh_off, sh_off + sh_sz - sh_ent + 1, sh_ent):
                if _cstr(strtab, struct.unpack_from(f"{end}I", raw, pos)[0]) in {"dlopen", "dlsym", "dlmopen"}:
                    has_dlopen = True
    return needed, has_dlopen


def parse_macho_dependencies(raw: bytes) -> list[str]:
    """Extract Mach-O LC_LOAD_DYLIB / LC_LOAD_WEAK_DYLIB / LC_REEXPORT_DYLIB paths (thin & fat)."""
    if len(raw) < 28:
        return []
    magic = struct.unpack_from(">I", raw, 0)[0]
    if magic in _FAT_MAGICS:
        is64 = magic in {0xCAFEBABF, 0xBFBAFECA}
        end = ">" if magic in {0xCAFEBABE, 0xCAFEBABF} else "<"
        nfat, step = struct.unpack_from(f"{end}I", raw, 4)[0], (32 if is64 else 20)
        libs: list[str] = []
        for idx in range(min(nfat, 32)):
            pos = 8 + idx * step
            if pos + step > len(raw):
                break
            off, sz = struct.unpack_from(f"{end}{'QQ' if is64 else 'II'}", raw, pos + 8)
            if off + sz <= len(raw):
                libs.extend(parse_macho_dependencies(raw[off : off + sz]))
        return libs
    if magic not in _THIN_MAGICS:
        return []
    end, is64 = _THIN_MAGICS[magic]
    pos = 32 if is64 else 28
    if len(raw) < pos:
        return []
    libs = []
    for _ in range(min(struct.unpack_from(f"{end}I", raw, 16)[0], 4096)):
        if pos + 8 > len(raw):
            break
        cmd, cmdsize = struct.unpack_from(f"{end}II", raw, pos)
        if cmdsize < 8 or pos + cmdsize > len(raw):
            break
        if cmd in _LC_DYLIB_CMDS and cmdsize >= 12:
            name = _cstr(raw, pos + struct.unpack_from(f"{end}I", raw, pos + 8)[0], pos + cmdsize)
            if name:
                libs.append(name)
        pos += cmdsize
    return libs


def parse_pe_dependencies(raw: bytes) -> list[str]:
    """Extract imported DLL names from PE32 / PE32+ IMAGE_IMPORT_DESCRIPTOR tables."""
    if len(raw) < 0x40 or not raw.startswith(b"MZ"):
        return []
    pe_off = struct.unpack_from("<I", raw, 0x3C)[0]
    if pe_off + 26 > len(raw) or raw[pe_off : pe_off + 4] != b"PE\x00\x00":
        return []
    num_sec = struct.unpack_from("<H", raw, pe_off + 6)[0]
    opt_sz = struct.unpack_from("<H", raw, pe_off + 20)[0]
    opt_off = pe_off + 24
    if opt_off + opt_sz > len(raw) or opt_sz < 112:
        return []
    opt_magic = struct.unpack_from("<H", raw, opt_off)[0]
    dd_off = opt_off + (96 if opt_magic == 0x10B else 112 if opt_magic == 0x20B else 0)
    if dd_off == opt_off or dd_off + 16 > opt_off + opt_sz:
        return []
    imp_rva, imp_sz = struct.unpack_from("<II", raw, dd_off + 8)
    if imp_rva == 0 or imp_sz == 0:
        return []
    secs: list[tuple[int, int, int]] = []
    for idx in range(min(num_sec, 256)):
        pos = opt_off + opt_sz + idx * 40
        if pos + 40 > len(raw):
            break
        vsz, va, rsz, rptr = struct.unpack_from("<IIII", raw, pos + 8)
        secs.append((va, max(vsz, rsz), rptr))

    def rva_off(rva: int) -> int | None:
        return next((rptr + (rva - va) for va, span, rptr in secs if va <= rva < va + span), None)

    desc_off = rva_off(imp_rva)
    if desc_off is None:
        return []
    dlls: list[str] = []
    for idx in range(4096):
        pos = desc_off + idx * 20
        if pos + 20 > len(raw):
            break
        ot, _, _, name_rva, ft = struct.unpack_from("<IIIII", raw, pos)
        if ot == 0 and name_rva == 0 and ft == 0:
            break
        if (noff := rva_off(name_rva)) is not None and (dll := _cstr(raw, noff)):
            dlls.append(dll)
    return dlls


def is_native_binary_bytes(raw: bytes) -> bool:
    return len(raw) >= 4 and (
        raw.startswith((b"\x7fELF", b"MZ"))
        or struct.unpack_from(">I", raw, 0)[0] in (_FAT_MAGICS | set(_THIN_MAGICS))
    )


def scan_binary_artifact(path: Path) -> list[str]:
    """Audit an ELF, Mach-O, or PE/COFF binary for banned libraries and covert dlopen references."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [f"[binary-scan] {path}: unreadable binary ({exc})"]
    if not is_native_binary_bytes(raw):
        return [f"[binary-scan] {path}: unsupported binary format"]

    has_dlopen = False
    if raw.startswith(b"\x7fELF"):
        kind, (deps, has_dlopen) = "elf", parse_elf_dependencies(raw)
    elif raw.startswith(b"MZ"):
        kind, deps = "pe", parse_pe_dependencies(raw)
    else:
        kind, deps = "macho", parse_macho_dependencies(raw)

    errors = [f"[{kind}-dep] {path}: banned linked native library {lib!r}" for lib in deps if is_banned_native_lib(lib)]
    strings = [m.group(0).decode("ascii") for m in _ASCII_STR_RE.finditer(raw)]
    if not has_dlopen:
        has_dlopen = any(s in {"dlopen", "dlsym", "dlmopen", "LoadLibraryA", "LoadLibraryW"} for s in strings)
    dep_set = set(deps)
    bad_strs = sorted(
        {t for t in strings if any(e in t.lower() for e in (".so", ".dll", ".dylib")) and is_banned_native_lib(t) and t not in dep_set}
    )
    note = "with dynamic loader symbol" if has_dlopen else "in binary strings"
    errors.extend(f"[{kind}-dlopen] {path}: banned native library reference {b!r} ({note})" for b in bad_strs)
    return errors
