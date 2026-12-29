// SPDX-License-Identifier: Apache-2.0

//! Overflow-safe zero-pickle structural validators for `safetensors`, `GGUF`, `.tok16`, and unpacked source trees.

#![deny(clippy::cast_possible_truncation)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;

use crate::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use crate::paths::validate_relative_path;
use crate::spdx::{evaluate_spdx_no_denied_leaves, LicenseCategory};
use crate::SAFETENSORS_HEADER_HARD_CAP;

pub const MAX_SOURCE_FILE_BYTES: usize = 1_048_576;
pub const MAX_SOURCE_TREE_BYTES: usize = 16_777_216;
pub const MAX_SOURCE_TREE_FILES: usize = 4_096;
pub const MAX_GGUF_METADATA_BYTES: usize = 67_108_864;
pub const MAX_TENSOR_NUMEL: u128 = 1u128 << 62;
pub const MAX_JSON_FILE_BYTES: u64 = 33_554_432;
pub const MAX_JSONL_LINE_BYTES: usize = 4_194_304;
const STREAM_BUF_BYTES: usize = 65_536;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError(pub String);
impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ValidationError {}

fn verr(m: impl Into<String>) -> ValidationError {
    ValidationError(m.into())
}
fn ensure(cond: bool, msg: &str) -> Result<(), ValidationError> {
    if cond {
        Ok(())
    } else {
        Err(verr(msg))
    }
}
fn some_or<T>(o: Option<T>, m: &str) -> Result<T, ValidationError> {
    o.ok_or_else(|| verr(m))
}
fn to_usize(v: u64, label: &str) -> Result<usize, ValidationError> {
    usize::try_from(v).map_err(|_| verr(format!("{label} overflows usize")))
}

fn is_pickle_ident(b: &[u8]) -> bool {
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b.iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_' || c == b'.')
}

fn read_nl<'a>(s: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let rel = s[*pos..].iter().position(|&b| b == b'\n')?;
    let line = &s[*pos..*pos + rel];
    *pos += rel + 1;
    Some(line)
}

fn sn(s: &[u8], pos: &mut usize, n: usize) -> bool {
    let Some(end) = pos.checked_add(n).filter(|&e| e <= s.len()) else {
        return false;
    };
    *pos = end;
    true
}

fn slp(s: &[u8], pos: &mut usize, w: usize, signed: bool) -> bool {
    let n = match (w, s.get(*pos..*pos + w)) {
        (1, Some(b)) => Some(usize::from(b[0])),
        (4, Some(b)) if signed => usize::try_from(i32::from_le_bytes(b.try_into().unwrap())).ok(),
        (4, Some(b)) => usize::try_from(u32::from_le_bytes(b.try_into().unwrap())).ok(),
        (8, Some(b)) => usize::try_from(u64::from_le_bytes(b.try_into().unwrap())).ok(),
        _ => None,
    };
    n.and_then(|v| v.checked_add(w))
        .is_some_and(|t| sn(s, pos, t))
}

fn is_executable_ascii_pickle(data: &[u8]) -> bool {
    const ZERO_ARG: &[u8] =
        b"()012NQR]abdelostu}\x81\x85\x86\x87\x88\x89\x8f\x90\x91\x92\x94\x97\x98";
    let s = &data[..data.len().min(65_536)];
    let (mut pos, mut ops, mut sp, mut ex) = (0usize, 0usize, 0usize, false);
    while pos < s.len() {
        ops += 1;
        if ops > 512 {
            return true;
        }
        let op = s[pos];
        pos += 1;
        match op {
            b'.' => return ex,
            b'c' | b'i' => {
                let (Some(m), Some(n)) = (read_nl(s, &mut pos), read_nl(s, &mut pos)) else {
                    return false;
                };
                ex |= is_pickle_ident(m) && is_pickle_ident(n);
            }
            0x93 => ex |= sp >= 2,
            0x82..=0x84 if sn(s, &mut pos, 1 << (op - 0x82)) => ex = true,
            b'S' | b'V' if read_nl(s, &mut pos).is_some() => sp += 1,
            b'U' | 0x8C if slp(s, &mut pos, 1, false) => sp += 1,
            b'T' | b'X' if slp(s, &mut pos, 4, op == b'T') => sp += 1,
            0x8D if slp(s, &mut pos, 8, false) => sp += 1,
            b'C' | 0x8A if slp(s, &mut pos, 1, false) => {}
            b'B' | 0x8B if slp(s, &mut pos, 4, op == 0x8B) => {}
            0x8E | 0x96 if slp(s, &mut pos, 8, false) => {}
            _ if ZERO_ARG.contains(&op) => {}
            _ if b"ILFgpP".contains(&op) && read_nl(s, &mut pos).is_some() => {}
            _ if b"Khq\x80".contains(&op) && sn(s, &mut pos, 1) => {}
            b'M' if sn(s, &mut pos, 2) => {}
            _ if b"Jjr".contains(&op) && sn(s, &mut pos, 4) => {}
            b'G' | 0x95 if sn(s, &mut pos, 8) => {}
            _ => return false,
        }
    }
    data.len() > 65_536
}

pub fn reject_banned_magic_and_polyglots(data: &[u8]) -> Result<(), ValidationError> {
    let p2 = data.get(..2).unwrap_or(&[]);
    let p4 = data.get(..4).unwrap_or(&[]);
    let bad = matches!(
        p2,
        b"\x80\x02" | b"\x80\x03" | b"\x80\x04" | b"\x80\x05" | b"MZ" | b"\x1f\x8b"
    ) || matches!(
        p4,
        b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08" | b"(dp0" | b"cos\n" | b"cnt\n" | b"\x7fELF"
    ) || matches!(
        p4,
        b"\xfe\xed\xfa\xce"
            | b"\xce\xfa\xed\xfe"
            | b"\xfe\xed\xfa\xcf"
            | b"\xcf\xfa\xed\xfe"
            | b"\xca\xfe\xba\xbe"
            | b"\x00asm"
            | b"\x28\xb5\x2f\xfd"
    ) || data.starts_with(b"ccopy_reg")
        || data.starts_with(b"cposix");
    ensure(!bad, "rejected banned magic header")?;
    ensure(
        !is_executable_ascii_pickle(data),
        "rejected executable protocol-0/1 pickle",
    )?;
    ensure(
        !(data.len() >= 262 && &data[257..262] == b"ustar"),
        "rejected TAR ustar",
    )?;
    let tail = &data[data.len().saturating_sub(65_557)..];
    ensure(
        !tail.windows(4).any(|w| w == b"PK\x05\x06"),
        "rejected ZIP EOCD polyglot",
    )
}

fn st_dtype_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
        "I16" | "U16" | "F16" | "BF16" => Some(2),
        "I32" | "U32" | "F32" => Some(4),
        "I64" | "U64" | "F64" => Some(8),
        _ => None,
    }
}

fn check_finite(dtype: &str, b: &[u8]) -> Result<(), ValidationError> {
    let f2 = |c: &[u8]| u16::from_le_bytes([c[0], c[1]]);
    let bad = match dtype {
        "F32" => b
            .chunks_exact(4)
            .any(|c| !f32::from_le_bytes(c.try_into().unwrap()).is_finite()),
        "F64" => b
            .chunks_exact(8)
            .any(|c| !f64::from_le_bytes(c.try_into().unwrap()).is_finite()),
        "F16" => b.chunks_exact(2).any(|c| (f2(c) & 0x7C00) == 0x7C00),
        "BF16" => b.chunks_exact(2).any(|c| (f2(c) & 0x7F80) == 0x7F80),
        "F8_E5M2" => b.iter().any(|&x| (x & 0x7C) == 0x7C),
        "F8_E4M3" => b.iter().any(|&x| (x & 0x7F) == 0x7F),
        _ => false,
    };
    ensure(!bad, "non-finite float tensor element")
}

pub fn validate_safetensors_bytes(data: &[u8]) -> Result<usize, ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    let mut cur = Cursor::new(data);
    validate_safetensors_stream(&mut cur, data.len() as u64, data)
}

fn ggml_quantized_float_fields(tname: &str) -> Option<(usize, &'static [(usize, bool)])> {
    match tname {
        "Q4_0" => Some((18, &[(0, false)])),
        "Q4_1" => Some((20, &[(0, false), (2, false)])),
        "Q5_0" => Some((22, &[(0, false)])),
        "Q5_1" => Some((24, &[(0, false), (2, false)])),
        "Q8_0" => Some((34, &[(0, false)])),
        "Q8_1" => Some((36, &[(0, false), (2, false)])),
        "Q2_K" => Some((84, &[(80, false), (82, false)])),
        "Q3_K" => Some((110, &[(108, false)])),
        "Q4_K" => Some((144, &[(0, false), (2, false)])),
        "Q5_K" => Some((176, &[(0, false), (2, false)])),
        "Q6_K" => Some((210, &[(208, false)])),
        "Q8_K" => Some((292, &[(0, true)])),
        "TQ1_0" => Some((54, &[(52, false)])),
        "TQ2_0" => Some((66, &[(64, false)])),
        _ => None,
    }
}

fn check_quantized_finite(
    blk_bytes: usize,
    fields: &[(usize, bool)],
    buf: &[u8],
) -> Result<(), ValidationError> {
    ensure(
        blk_bytes > 0 && buf.len() % blk_bytes == 0,
        "unaligned quantized GGUF tensor chunk",
    )?;
    for blk in buf.chunks_exact(blk_bytes) {
        for &(off, is_f32) in fields {
            if is_f32 {
                let v = f32::from_le_bytes(blk[off..off + 4].try_into().unwrap());
                ensure(v.is_finite(), "non-finite quantized GGUF F32 block scale")?;
            } else {
                let bits = u16::from_le_bytes([blk[off], blk[off + 1]]);
                ensure(
                    (bits & 0x7C00) != 0x7C00,
                    "non-finite quantized GGUF F16 block scale",
                )?;
            }
        }
    }
    Ok(())
}

fn ggml_info(t: u32) -> Option<(&'static str, u64, u64)> {
    match t {
        0 => Some(("F32", 1, 4)),
        1 => Some(("F16", 1, 2)),
        2 => Some(("Q4_0", 32, 18)),
        3 => Some(("Q4_1", 32, 20)),
        6 => Some(("Q5_0", 32, 22)),
        7 => Some(("Q5_1", 32, 24)),
        8 => Some(("Q8_0", 32, 34)),
        9 => Some(("Q8_1", 32, 36)),
        10 => Some(("Q2_K", 256, 84)),
        11 => Some(("Q3_K", 256, 110)),
        12 => Some(("Q4_K", 256, 144)),
        13 => Some(("Q5_K", 256, 176)),
        14 => Some(("Q6_K", 256, 210)),
        15 => Some(("Q8_K", 256, 292)),
        24 => Some(("I8", 1, 1)),
        25 => Some(("I16", 1, 2)),
        26 => Some(("I32", 1, 4)),
        27 => Some(("I64", 1, 8)),
        28 => Some(("F64", 1, 8)),
        30 => Some(("BF16", 1, 2)),
        34 => Some(("TQ1_0", 256, 54)),
        35 => Some(("TQ2_0", 256, 66)),
        _ => None,
    }
}

pub fn gguf_file_type_profile(ft: u64) -> Option<(u32, &'static [u32])> {
    match ft {
        0 => Some((0, &[0])),
        1 => Some((1, &[0, 1])),
        2 => Some((2, &[0, 1, 2, 30])),
        3 => Some((3, &[0, 1, 3, 30])),
        7 => Some((8, &[0, 1, 8, 30])),
        8 => Some((6, &[0, 1, 6, 30])),
        9 => Some((7, &[0, 1, 7, 30])),
        10 => Some((10, &[0, 1, 10, 11, 14, 30])),
        11 | 12 => Some((11, &[0, 1, 11, 12, 14, 30])),
        13 => Some((11, &[0, 1, 11, 12, 13, 14, 30])),
        14 | 15 => Some((12, &[0, 1, 12, 13, 14, 30])),
        16 | 17 => Some((13, &[0, 1, 13, 14, 30])),
        18 => Some((14, &[0, 1, 14, 30])),
        32 => Some((30, &[0, 30])),
        36 => Some((34, &[0, 1, 30, 34])),
        37 => Some((35, &[0, 1, 30, 35])),
        _ => None,
    }
}

pub fn is_gguf_utility(low: &str, nd: u32, gt: u32) -> bool {
    const S: &[&str] = &[
        ".norm.weight",
        "_norm.weight",
        "output_norm.weight",
        ".bias",
        "rope_freqs.weight",
        "ffn_gate_inp.weight",
        "pos_embd.weight",
    ];
    let hit = |s: &&str| {
        if s.starts_with(['.', '_']) {
            low.ends_with(*s)
        } else {
            low == *s || low.ends_with(&format!(".{s}"))
        }
    };
    matches!(gt, 0 | 1 | 30) && (nd == 1 || S.iter().any(hit))
}

pub fn is_gguf_fallback_role(low: &str) -> bool {
    const R: &[&str] = &[
        "token_embd",
        "output",
        "attn_v",
        "attn_output",
        "ffn_down",
        "ffn_down_exps",
        "ssm_out",
    ];
    low.split('.').any(|s| R.contains(&s))
}

fn gguf_scalar_size(vt: u32) -> Option<usize> {
    match vt {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

enum GVal {
    Str(String),
    Uint(u64),
    Other,
}

pub fn validate_gguf_bytes(
    data: &[u8],
    require_v3: bool,
    pure_train: bool,
) -> Result<(u32, usize), ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    validate_gguf_stream(Cursor::new(data), data.len() as u64, require_v3, pure_train)
}

pub fn validate_tok16_bytes(
    data: &[u8],
    vocab: u32,
    expected: Option<usize>,
) -> Result<usize, ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    let mut cur = Cursor::new(data);
    validate_tok16_stream(&mut cur, data.len() as u64, Some(vocab), expected)
}

pub fn validate_archive_entry_paths(
    entries: &[(&str, u32)],
    allow_exec: bool,
) -> Result<Vec<String>, ValidationError> {
    ensure(!entries.is_empty(), "empty archive entry list")?;
    let (mut seen, mut out) = (HashSet::new(), Vec::with_capacity(entries.len()));
    for &(rel, mode) in entries {
        ensure(
            (mode & 0o170_000) == 0o100_000 && (allow_exec || (mode & 0o111) == 0),
            "bad mode",
        )?;
        validate_relative_path(rel, true).map_err(|e| verr(e.0))?;
        ensure(seen.insert(rel.to_ascii_lowercase()), "case-fold collision")?;
        out.push(rel.to_owned());
    }
    out.sort();
    Ok(out)
}

pub fn validate_unpacked_source_tree(
    root: &Path,
    allow_exec: bool,
) -> Result<Vec<String>, ValidationError> {
    validate_unpacked_source_tree_with_limits(
        root,
        allow_exec,
        MAX_SOURCE_FILE_BYTES,
        MAX_SOURCE_TREE_BYTES,
        MAX_SOURCE_TREE_FILES,
    )
}

fn io_err<T, E: fmt::Display>(r: Result<T, E>) -> Result<T, ValidationError> {
    r.map_err(|e| verr(e.to_string()))
}

pub fn validate_unpacked_source_tree_with_limits(
    root: &Path,
    allow_exec: bool,
    max_file: usize,
    max_total: usize,
    max_files: usize,
) -> Result<Vec<String>, ValidationError> {
    let rmeta = io_err(fs::symlink_metadata(root))?;
    let rft = rmeta.file_type();
    ensure(
        !rft.is_symlink() && rft.is_dir(),
        "root must be non-symlink dir",
    )?;
    let (mut paths, mut seen, mut total, mut stack) =
        (Vec::new(), HashSet::new(), 0usize, vec![root.to_path_buf()]);
    while let Some(dir) = stack.pop() {
        for entry in io_err(fs::read_dir(&dir))? {
            let path = io_err(entry)?.path();
            let meta = io_err(fs::symlink_metadata(&path))?;
            let ft = meta.file_type();
            if ft.is_dir() {
                stack.push(path);
                continue;
            }
            ensure(
                !ft.is_symlink() && ft.is_file(),
                "symlink/FIFO/device rejected",
            )?;
            let rel = io_err(path.strip_prefix(root))?
                .to_string_lossy()
                .replace('\\', "/");
            validate_relative_path(&rel, true).map_err(|e| verr(e.0))?;
            let ok_cap = seen.insert(rel.to_ascii_lowercase()) && paths.len() < max_files;
            ensure(ok_cap, "collision or file cap")?;
            let mut opts = OpenOptions::new();
            opts.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt as _;
                opts.custom_flags(libc::O_NOFOLLOW);
            }
            let file = io_err(opts.open(&path))?;
            let fm = io_err(file.metadata())?;
            ensure(fm.is_file(), "opened non-regular file")?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
                let ok = fm.nlink() == 1
                    && fm.dev() == meta.dev()
                    && fm.ino() == meta.ino()
                    && (allow_exec || (fm.permissions().mode() & 0o111) == 0);
                ensure(ok, "hardlink, TOCTOU swap, or executable rejected")?;
            }
            let lim = u64::try_from(max_file).map_err(|_| verr("bad max_file"))?;
            ensure(fm.len() <= lim, "file exceeds per-file cap")?;
            let mut raw = Vec::new();
            io_err(file.take(lim.saturating_add(1)).read_to_end(&mut raw))?;
            total = some_or(total.checked_add(raw.len()), "byte overflow")?;
            ensure(
                raw.len() <= max_file && total <= max_total,
                "source byte cap",
            )?;
            reject_banned_magic_and_polyglots(&raw)?;
            ensure(
                !raw.contains(&0) && std::str::from_utf8(&raw).is_ok(),
                "bad UTF-8/NUL",
            )?;
            paths.push(rel);
        }
    }
    ensure(!paths.is_empty(), "empty source tree")?;
    paths.sort();
    Ok(paths)
}

pub fn open_regular_nofollow(path: &Path) -> Result<(File, u64), ValidationError> {
    let meta = io_err(fs::symlink_metadata(path))?;
    let ft = meta.file_type();
    ensure(
        !ft.is_symlink() && ft.is_file(),
        "symlink or non-regular file rejected",
    )?;
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = io_err(opts.open(path))?;
    let fm = io_err(file.metadata())?;
    ensure(fm.is_file(), "opened non-regular file")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        ensure(
            fm.dev() == meta.dev() && fm.ino() == meta.ino(),
            "TOCTOU swap rejected",
        )?;
    }
    Ok((file, fm.len()))
}

fn read_head_tail_sample(f: &mut File, tot: u64) -> Result<Vec<u8>, ValidationError> {
    io_err(f.seek(SeekFrom::Start(0)))?;
    let head_len = usize::try_from(tot.min(STREAM_BUF_BYTES as u64)).unwrap_or(STREAM_BUF_BYTES);
    let mut sample = vec![0u8; head_len];
    io_err(f.read_exact(&mut sample))?;
    let head_u64 = u64::try_from(head_len).unwrap_or(u64::MAX);
    if tot > head_u64 {
        let rem = tot - head_u64;
        let tlen = usize::try_from(rem.min(65_557)).unwrap_or(65_557);
        let back = i64::try_from(tlen).map_err(|_| verr("tail overflow"))?;
        io_err(f.seek(SeekFrom::End(-back)))?;
        let mut tail = vec![0u8; tlen];
        io_err(f.read_exact(&mut tail))?;
        sample.extend_from_slice(&tail);
    }
    Ok(sample)
}

fn stream_file_chunks<R: Read + Seek>(
    f: &mut R,
    off: u64,
    mut rem: u64,
    step: usize,
    mut cb: impl FnMut(&[u8]) -> Result<(), ValidationError>,
) -> Result<(), ValidationError> {
    ensure(step > 0 && step <= STREAM_BUF_BYTES, "bad stream step")?;
    io_err(f.seek(SeekFrom::Start(off)))?;
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let step_u64 = u64::try_from(step).unwrap_or(1);
    while rem > 0 {
        let chunk_u64 = rem.min(STREAM_BUF_BYTES as u64);
        let aligned = (chunk_u64 / step_u64) * step_u64;
        ensure(aligned > 0, "unaligned chunk")?;
        let tk = usize::try_from(aligned).map_err(|_| verr("chunk overflow"))?;
        io_err(f.read_exact(&mut buf[..tk]))?;
        cb(&buf[..tk])?;
        rem -= aligned;
    }
    Ok(())
}

fn read_line_capped(
    r: &mut BufReader<File>,
    cap: usize,
    out: &mut Vec<u8>,
) -> Result<bool, ValidationError> {
    out.clear();
    loop {
        let av = io_err(r.fill_buf())?;
        if av.is_empty() {
            return Ok(!out.is_empty());
        }
        let take = av.len().min((cap + 1).saturating_sub(out.len()));
        let hit = av[..take].iter().position(|&b| {
            out.push(b);
            b == b'\n'
        });
        r.consume(hit.map_or(take, |i| i + 1));
        ensure(out.len() <= cap, "text/JSONL line exceeds 4 MiB cap")?;
        if hit.is_some() {
            return Ok(true);
        }
    }
}

fn validate_safetensors_stream<R: Read + Seek>(
    f: &mut R,
    tot: u64,
    sample: &[u8],
) -> Result<usize, ValidationError> {
    ensure(tot >= 10 && sample.len() >= 8, "safetensors < 10 bytes")?;
    let hlen_u64 = u64::from_le_bytes(sample[..8].try_into().unwrap());
    let cap_u64 = u64::try_from(SAFETENSORS_HEADER_HARD_CAP).unwrap_or(u64::MAX);
    let ok_len =
        (2..=cap_u64).contains(&hlen_u64) && 8u64.checked_add(hlen_u64).is_some_and(|e| e <= tot);
    ensure(ok_len, "safetensors header out of bounds")?;
    let hlen = to_usize(hlen_u64, "header_len")?;
    let mut hb = vec![0u8; hlen];
    io_err(f.seek(SeekFrom::Start(8)))?;
    io_err(f.read_exact(&mut hb))?;
    let hdr = parse_strict_ijson(&hb).map_err(|e| verr(e.0))?;
    ensure(hdr.max_depth() <= 4, "safetensors header depth > 4")?;
    let entries = hdr.as_object().ok_or_else(|| verr("header not object"))?;
    let payload_len = tot - 8 - hlen_u64;
    let (mut intervals, mut t_cnt) = (Vec::new(), 0usize);

    for (key, val) in entries {
        if key == "__metadata__" {
            let meta = some_or(val.as_object(), "__metadata__ not object")?;
            let ok = meta.iter().all(|(_, mv)| mv.as_str().is_some())
                && canonicalize_jcs(val).map_err(|e| verr(e.0))?.len() <= 65_536;
            ensure(ok, "invalid or oversized __metadata__")?;
            continue;
        }
        t_cnt += 1;
        ensure(t_cnt <= 65_536, "tensor_count > 65,536")?;
        let desc = some_or(val.as_object(), "tensor desc not object")?;
        let dtype = some_or(val.get("dtype").and_then(JsonValue::as_str), "no dtype")?;
        let elem_b = some_or(st_dtype_bytes(dtype), "disallowed dtype")?;
        let shape = some_or(val.get("shape").and_then(JsonValue::as_array), "no shape")?;
        let offs = some_or(
            val.get("data_offsets").and_then(JsonValue::as_array),
            "no offsets",
        )?;
        ensure(
            desc.len() == 3 && offs.len() == 2,
            "malformed tensor descriptor",
        )?;
        let beg = some_or(offs[0].as_u64(), "bad begin")?;
        let end = some_or(offs[1].as_u64(), "bad end")?;
        ensure(beg <= end && end <= payload_len, "out-of-bounds offsets")?;
        let mut numel = 1u128;
        for d in shape {
            let dim = some_or(d.as_u64(), "invalid dim")?;
            numel = some_or(numel.checked_mul(u128::from(dim)), "numel overflow")?;
            ensure(numel <= MAX_TENSOR_NUMEL, "numel > 2^62")?;
        }
        let exp = some_or(numel.checked_mul(elem_b as u128), "size overflow")?;
        ensure(u128::from(end - beg) == exp, "byte length != shape * dtype")?;
        intervals.push((beg, end, dtype.to_owned()));
    }

    intervals.sort_by_key(|&(b, e, _)| (b, e));
    let mut cur = 0u64;
    for (beg, end, dt) in intervals {
        ensure(
            beg == cur,
            "safetensors offsets must be dense and non-overlapping",
        )?;
        let step = some_or(st_dtype_bytes(&dt), "dtype")?;
        if matches!(
            dt.as_str(),
            "F32" | "F64" | "F16" | "BF16" | "F8_E5M2" | "F8_E4M3"
        ) {
            stream_file_chunks(f, 8 + hlen_u64 + beg, end - beg, step, |c| {
                check_finite(&dt, c)
            })?;
        }
        cur = end;
    }
    ensure(cur == payload_len, "safetensors trailing bytes")?;
    Ok(t_cnt)
}

pub fn validate_safetensors_file(path: &Path) -> Result<usize, ValidationError> {
    let (mut f, tot) = open_regular_nofollow(path)?;
    let sample = read_head_tail_sample(&mut f, tot)?;
    reject_banned_magic_and_polyglots(&sample)?;
    validate_safetensors_stream(&mut f, tot, &sample)
}

struct StreamGgufReader<R: Read + Seek> {
    r: BufReader<R>,
    bound: u64,
}
impl<R: Read + Seek> StreamGgufReader<R> {
    fn pos(&mut self) -> Result<u64, ValidationError> {
        io_err(self.r.stream_position())
    }
    fn read_exact_bounded(&mut self, buf: &mut [u8]) -> Result<(), ValidationError> {
        let pos = self.pos()?;
        let n = u64::try_from(buf.len()).map_err(|_| verr("GGUF len overflow"))?;
        let end = some_or(pos.checked_add(n), "GGUF overflow")?;
        ensure(end <= self.bound, "GGUF EOF or metadata cap")?;
        io_err(self.r.read_exact(buf))
    }
    fn u32(&mut self) -> Result<u32, ValidationError> {
        let mut b = [0u8; 4];
        self.read_exact_bounded(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64, ValidationError> {
        let mut b = [0u8; 8];
        self.read_exact_bounded(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self) -> Result<String, ValidationError> {
        let len_u64 = self.u64()?;
        let len = to_usize(len_u64, "str_len")?;
        ensure(len <= 1_048_576, "GGUF string > 1 MiB")?;
        let end = some_or(self.pos()?.checked_add(len_u64), "GGUF overflow")?;
        ensure(end <= self.bound, "GGUF EOF or metadata cap")?;
        let mut b = vec![0u8; len];
        self.read_exact_bounded(&mut b)?;
        String::from_utf8(b).map_err(|_| verr("bad UTF-8"))
    }
    fn skip_bytes(&mut self, n: u64) -> Result<(), ValidationError> {
        let pos = self.pos()?;
        let end = some_or(pos.checked_add(n), "GGUF overflow")?;
        ensure(end <= self.bound, "GGUF EOF or metadata cap")?;
        let rel = i64::try_from(n).map_err(|_| verr("GGUF seek overflow"))?;
        io_err(self.r.seek_relative(rel))
    }
    fn read_val(&mut self, vt: u32, depth: usize) -> Result<GVal, ValidationError> {
        ensure(depth <= 4, "GGUF array depth > 4")?;
        if vt == 8 {
            return Ok(GVal::Str(self.string()?));
        }
        if vt == 9 {
            let (elem, cnt) = (self.u32()?, self.u64()?);
            ensure(cnt <= 1_048_576, "GGUF array > 1,048,576")?;
            if let Some(sz) = gguf_scalar_size(elem) {
                let sz_u64 = u64::try_from(sz).unwrap_or(0);
                if elem == 7 {
                    let mut rem = cnt;
                    let mut buf = [0u8; 4096];
                    while rem > 0 {
                        let tk = usize::try_from(rem.min(4096)).unwrap_or(4096);
                        self.read_exact_bounded(&mut buf[..tk])?;
                        ensure(buf[..tk].iter().all(|&b| b <= 1), "bad GGUF bool")?;
                        rem -= u64::try_from(tk).unwrap_or(0);
                    }
                } else {
                    self.skip_bytes(some_or(cnt.checked_mul(sz_u64), "arr overflow")?)?;
                }
            } else if elem == 8 || elem == 9 {
                for _ in 0..cnt {
                    self.read_val(elem, depth + 1)?;
                }
            } else {
                return Err(verr("unknown GGUF array elem"));
            }
            return Ok(GVal::Other);
        }
        let sz = some_or(gguf_scalar_size(vt), "unknown KV type")?;
        let mut raw = [0u8; 8];
        self.read_exact_bounded(&mut raw[..sz])?;
        match vt {
            4 => Ok(GVal::Uint(u64::from(u32::from_le_bytes(
                raw[..4].try_into().unwrap(),
            )))),
            10 => Ok(GVal::Uint(u64::from_le_bytes(raw))),
            7 if raw[0] > 1 => Err(verr("bad GGUF bool")),
            _ => Ok(GVal::Other),
        }
    }
}

fn validate_gguf_stream<R: Read + Seek>(
    mut f: R,
    tot: u64,
    require_v3: bool,
    pure_train: bool,
) -> Result<(u32, usize), ValidationError> {
    ensure(tot >= 24, "GGUF < 24 bytes")?;
    io_err(f.seek(SeekFrom::Start(0)))?;
    let mut r = StreamGgufReader {
        r: BufReader::with_capacity(STREAM_BUF_BYTES, f),
        bound: tot,
    };
    let mut magic = [0u8; 4];
    r.read_exact_bounded(&mut magic)?;
    ensure(&magic == b"GGUF", "invalid GGUF magic")?;
    let ver = r.u32()?;
    ensure(
        ver == 3 || (!require_v3 && ver == 2),
        "unsupported GGUF version",
    )?;
    let (t_cnt, kv_cnt) = (to_usize(r.u64()?, "t_cnt")?, to_usize(r.u64()?, "kv_cnt")?);
    ensure(t_cnt <= 65_536 && kv_cnt <= 65_536, "GGUF counts > 65,536")?;

    let meta_cap = u64::try_from(MAX_GGUF_METADATA_BYTES).unwrap_or(u64::MAX);
    r.bound = tot.min(r.pos()?.saturating_add(meta_cap));
    let mut kv = HashMap::new();
    for _ in 0..kv_cnt {
        let key = r.string()?;
        ensure(!kv.contains_key(&key), "duplicate GGUF KV key")?;
        let vt = r.u32()?;
        kv.insert(key, r.read_val(vt, 0)?);
    }

    let has_arch = matches!(kv.get("general.architecture"), Some(GVal::Str(s)) if !s.is_empty());
    ensure(has_arch, "no architecture")?;
    let ft = match kv.get("general.file_type") {
        Some(GVal::Uint(v)) => *v,
        _ => return Err(verr("missing general.file_type")),
    };
    let (primary, allowed) = some_or(gguf_file_type_profile(ft), "unsupported general.file_type")?;
    let is_mixed_k = (10..=17).contains(&ft);
    if let Some(lic) = kv.get("general.license") {
        let GVal::Str(s) = lic else {
            return Err(verr("general.license not string"));
        };
        evaluate_spdx_no_denied_leaves(s, LicenseCategory::DatasetAndBaseWeights)
            .map_err(|e| verr(e.message))?;
    }
    let align = match kv.get("general.alignment") {
        None => 32u64,
        Some(GVal::Uint(a)) if (32..=4096).contains(a) && a.is_power_of_two() => *a,
        _ => return Err(verr("invalid general.alignment")),
    };

    let (mut seen, mut descs) = (HashSet::new(), Vec::with_capacity(t_cnt));
    let (mut w2d_total, mut w2d_primary) = (0usize, 0usize);
    for _ in 0..t_cnt {
        let t_key = r.string()?;
        ensure(
            !t_key.is_empty() && seen.insert(t_key.clone()),
            "duplicate or empty GGUF tensor",
        )?;
        let nd = r.u32()?;
        ensure((1..=4).contains(&nd), "GGUF n_dims outside [1, 4]")?;
        let nd_us = usize::try_from(nd).map_err(|_| verr("nd overflow"))?;
        let (mut dims, mut numel) = (Vec::with_capacity(nd_us), 1u128);
        for _ in 0..nd {
            let d = r.u64()?;
            ensure(d > 0, "zero GGUF dim")?;
            numel = some_or(numel.checked_mul(u128::from(d)), "GGUF numel overflow")?;
            ensure(numel <= MAX_TENSOR_NUMEL, "GGUF numel > 2^62")?;
            dims.push(d);
        }
        let gt = r.u32()?;
        let (tname, blk_e, blk_b) = some_or(ggml_info(gt), "unknown ggml_type")?;
        let compat =
            allowed.contains(&gt) && (!pure_train || matches!(gt, 0 | 1 | 2 | 8 | 30 | 34 | 35));
        ensure(compat, "GGUF ggml_type incompatible with general.file_type")?;
        let low = t_key.to_ascii_lowercase();
        if !is_gguf_utility(&low, nd, gt) {
            w2d_total += 1;
            if gt == primary {
                w2d_primary += 1;
            } else if is_mixed_k {
                ensure(
                    is_gguf_fallback_role(&low),
                    "GGUF fallback quant on core weight",
                )?;
            } else {
                let eo = low.split('.').any(|s| matches!(s, "token_embd" | "output"));
                ensure(
                    !pure_train && matches!(gt, 0 | 1 | 30) && eo,
                    "GGUF pure needs primary",
                )?;
            }
        }
        let off = r.u64()?;
        ensure(
            off % align == 0 && dims[0] % blk_e == 0,
            "GGUF align/block error",
        )?;
        let mut rows = 1u128;
        for &d in &dims[1..] {
            rows = some_or(rows.checked_mul(u128::from(d)), "GGUF rows overflow")?;
        }
        let nb = some_or(
            u128::from(dims[0] / blk_e)
                .checked_mul(u128::from(blk_b))
                .and_then(|v| v.checked_mul(rows)),
            "GGUF size overflow",
        )?;
        let nb_u = u64::try_from(nb).map_err(|_| verr("GGUF n_bytes overflows u64"))?;
        descs.push((
            off,
            some_or(off.checked_add(nb_u), "GGUF end overflow")?,
            tname,
        ));
    }
    if is_mixed_k && w2d_total > 0 {
        ensure(
            w2d_primary.saturating_mul(2) >= w2d_total,
            "GGUF mixed <50% primary",
        )?;
    }
    let needs_primary = w2d_total > 0 || (t_cnt > 0 && !matches!(primary, 0 | 1 | 30));
    ensure(
        !needs_primary || w2d_primary > 0,
        "GGUF needs >=1 primary core weight",
    )?;
    r.bound = tot;
    let pos = r.pos()?;
    let dstart = some_or(pos.div_ceil(align).checked_mul(align), "dstart overflow")?;
    ensure(dstart <= tot, "bad GGUF header pad")?;
    let mut file = r.r.into_inner();
    let zchk = |c: &[u8]| ensure(c.iter().all(|&b| b == 0), "bad GGUF zero pad");
    stream_file_chunks(&mut file, pos, dstart - pos, 1, zchk)?;
    let payload_len = tot - dstart;
    descs.sort_by_key(|&(s, e, _)| (s, e));
    let mut cur = 0u64;
    for (s, e, tname) in descs {
        ensure(s >= cur && e <= payload_len, "bad GGUF layout")?;
        stream_file_chunks(&mut file, dstart + cur, s - cur, 1, zchk)?;
        if let Some(step) = match tname {
            "F16" | "BF16" => Some(2usize),
            "F32" => Some(4),
            "F64" => Some(8),
            _ => None,
        } {
            stream_file_chunks(&mut file, dstart + s, e - s, step, |c| {
                check_finite(tname, c)
            })?;
        } else if let Some((blk_b, fields)) = ggml_quantized_float_fields(tname) {
            stream_file_chunks(&mut file, dstart + s, e - s, blk_b, |c| {
                check_quantized_finite(blk_b, fields, c)
            })?;
        } else if !matches!(tname, "I8" | "I16" | "I32" | "I64") {
            return Err(verr("unsupported GGUF tensor type for finite check"));
        }
        cur = e;
    }
    let aend = some_or(cur.div_ceil(align).checked_mul(align), "aend overflow")?;
    ensure(
        payload_len == cur || payload_len == aend,
        "bad GGUF EOF pad",
    )?;
    stream_file_chunks(&mut file, dstart + cur, payload_len - cur, 1, zchk)?;
    Ok((ver, t_cnt))
}

pub fn validate_gguf_file(
    path: &Path,
    require_v3: bool,
    pure_train: bool,
) -> Result<(u32, usize), ValidationError> {
    let (mut f, tot) = open_regular_nofollow(path)?;
    let sample = read_head_tail_sample(&mut f, tot)?;
    reject_banned_magic_and_polyglots(&sample)?;
    validate_gguf_stream(f, tot, require_v3, pure_train)
}

fn validate_tok16_stream<R: Read + Seek>(
    f: &mut R,
    tot: u64,
    vocab: Option<u32>,
    expected: Option<usize>,
) -> Result<usize, ValidationError> {
    ensure(tot > 0 && tot % 2 == 0, "bad .tok16")?;
    let cnt = to_usize(tot / 2, "tok16 count")?;
    ensure(expected.is_none_or(|e| e == cnt), ".tok16 count mismatch")?;
    if let Some(v) = vocab {
        ensure((1..=65_536).contains(&v), "bad .tok16 vocab")?;
        stream_file_chunks(f, 0, tot, 2, |c| {
            let ok = c
                .chunks_exact(2)
                .all(|p| u32::from(u16::from_le_bytes([p[0], p[1]])) < v);
            ensure(ok, ".tok16 vocab violation")
        })?;
    }
    Ok(cnt)
}

pub fn validate_tok16_file(
    path: &Path,
    vocab: Option<u32>,
    expected: Option<usize>,
) -> Result<usize, ValidationError> {
    let (mut f, tot) = open_regular_nofollow(path)?;
    let sample = read_head_tail_sample(&mut f, tot)?;
    reject_banned_magic_and_polyglots(&sample)?;
    validate_tok16_stream(&mut f, tot, vocab, expected)
}

fn validate_parquet_stream(f: &mut File, tot: u64, head: &[u8]) -> Result<(), ValidationError> {
    ensure(
        tot >= 12 && head.len() >= 4 && &head[..4] == b"PAR1",
        "parquet magic",
    )?;
    let mut tail = [0u8; 8];
    io_err(f.seek(SeekFrom::End(-8)))?;
    io_err(f.read_exact(&mut tail))?;
    let flen = u64::from(u32::from_le_bytes(tail[..4].try_into().unwrap()));
    let meta_cap = u64::try_from(MAX_GGUF_METADATA_BYTES).unwrap_or(u64::MAX);
    let ok = &tail[4..] == b"PAR1"
        && flen > 0
        && flen <= meta_cap
        && flen.checked_add(12).is_some_and(|e| e <= tot);
    ensure(ok, "PAR1/footer")?;
    let mut prev = Vec::<u8>::new();
    stream_file_chunks(f, tot - 8 - flen, flen, 1, |c| {
        prev.extend(c.iter().map(u8::to_ascii_lowercase));
        for bad in [b"pandas".as_slice(), b"pickle", b"__reduce__"] {
            ensure(!prev.windows(bad.len()).any(|w| w == bad), "parquet meta")?;
        }
        prev.drain(..prev.len().saturating_sub(16));
        Ok(())
    })
}

pub fn validate_parquet_file(path: &Path) -> Result<(), ValidationError> {
    let (mut f, tot) = open_regular_nofollow(path)?;
    let sample = read_head_tail_sample(&mut f, tot)?;
    reject_banned_magic_and_polyglots(&sample)?;
    validate_parquet_stream(&mut f, tot, &sample)
}

const MAX_CDX_DEPTH: usize = 32;
const MAX_CDX_TOTAL_COMPONENTS: usize = 65_536;
const MAX_PERCENT_DECODE_ROUNDS: usize = 4;

const BANNED_RING3_EXACT: &[&str] = &[
    "tqdm",
    "certifi",
    "pynvml",
    "nvidia-ml-py",
    "mkl",
    "mkl-service",
    "intel-openmp",
    "forgather",
    "mergekit",
    "torf",
    "mktorrent",
    "crowdgpt",
    "hypercore",
    "hyperswarm",
    "hyperdrive",
    "hyperblobs",
    "hyperbee",
    "hyperdb",
    "autobase",
    "corestore",
    "hyperdht",
    "bare",
    "pear",
    "rocksdb-native",
    "udx-native",
    "sodium-native",
    "zeroconf",
    "anthropic",
    "openai",
    "nvidia",
    "cuda",
];

const BANNED_RING3_PREFIXES: &[&str] = &[
    "nvidia-",
    "nvidia_",
    "cupy-",
    "@qvac/",
    "qvac",
    "intel-mkl",
    "mkl-",
    "cuda-",
    "cuda_",
    "cudnn",
    "cublas",
    "nccl",
    "tensorrt",
    "nvml",
    "pynvml",
    "cu11",
    "cu12",
    "triton-",
    "com.nvidia",
    "com-nvidia",
];

fn has_control_chars(s: &str) -> bool {
    s.chars().any(char::is_control)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_once_strict(s: &str) -> Result<String, ()> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(());
            }
            let hi = hex_nibble(bytes[i + 1]).ok_or(())?;
            let lo = hex_nibble(bytes[i + 2]).ok_or(())?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| ())
}

fn decode_percent_variants_strict(raw: &str) -> Result<Vec<String>, ()> {
    if has_control_chars(raw) {
        return Err(());
    }
    let mut variants = vec![raw.to_string()];
    let mut cur = raw.to_string();
    for _ in 0..MAX_PERCENT_DECODE_ROUNDS {
        if !cur.contains('%') {
            return Ok(variants);
        }
        let nxt = percent_decode_once_strict(&cur)?;
        if has_control_chars(&nxt) {
            return Err(());
        }
        if nxt == cur {
            return Ok(variants);
        }
        variants.push(nxt.clone());
        cur = nxt;
    }
    if cur.contains('%') {
        return Err(());
    }
    Ok(variants)
}

fn collapse_pep503_runs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_sep = false;
    for ch in s.chars() {
        if matches!(ch, '-' | '_' | '.') {
            if !prev_sep {
                out.push('-');
                prev_sep = true;
            }
        } else {
            out.push(ch);
            prev_sep = false;
        }
    }
    out
}

fn canonicalize_pep503(name: &str) -> String {
    let s = name.trim().to_lowercase();
    if s.starts_with('@') {
        if let Some((scope, pkg)) = s.split_once('/') {
            return format!("{scope}/{}", collapse_pep503_runs(pkg));
        }
    }
    collapse_pep503_runs(&s)
}

fn is_valid_cyclonedx_purl(purl: &str) -> bool {
    if purl.is_empty() || has_control_chars(purl) || purl.chars().any(char::is_whitespace) {
        return false;
    }
    let Some(mut rest) = purl.strip_prefix("pkg:") else {
        return false;
    };
    if let Some((before, subpath)) = rest.split_once('#') {
        if subpath.is_empty() {
            return false;
        }
        rest = before;
    }
    if let Some((before, qualifiers)) = rest.split_once('?') {
        if qualifiers.is_empty() {
            return false;
        }
        rest = before;
    }
    let Some((ptype, after_type)) = rest.split_once('/') else {
        return false;
    };
    let mut ptype_bytes = ptype.bytes();
    let Some(first) = ptype_bytes.next() else {
        return false;
    };
    if !first.is_ascii_lowercase()
        || !ptype_bytes.all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'+' | b'-')
        })
    {
        return false;
    }
    let Some((path_part, version)) = after_type.split_once('@') else {
        return false;
    };
    if path_part.is_empty() || version.is_empty() || path_part.split('/').any(str::is_empty) {
        return false;
    }
    decode_percent_variants_strict(purl).is_ok()
}

fn matches_forbidden_token(raw: &str) -> bool {
    let low = raw.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    let norm = canonicalize_pep503(&low);
    BANNED_RING3_EXACT.contains(&low.as_str())
        || BANNED_RING3_EXACT.contains(&norm.as_str())
        || BANNED_RING3_PREFIXES
            .iter()
            .any(|p| low.starts_with(p) || norm.starts_with(p))
}

fn is_forbidden_ring3_component(s: &str) -> bool {
    if s.trim().is_empty() {
        return has_control_chars(s);
    }
    let Ok(variants) = decode_percent_variants_strict(s) else {
        return true;
    };
    for variant in &variants {
        if matches_forbidden_token(variant) {
            return true;
        }
        for seg in variant.split(['/', '@', '?', '#', ':', '=', '&']) {
            if !seg.is_empty() && matches_forbidden_token(seg) {
                return true;
            }
        }
    }
    false
}

fn validate_cdx_license_entries(
    licenses: &[JsonValue],
    category: LicenseCategory,
) -> Result<(), ValidationError> {
    ensure(!licenses.is_empty(), "CycloneDX component missing licenses")?;
    for entry in licenses {
        ensure(
            entry.as_object().is_some(),
            "CycloneDX license entry not object",
        )?;
        let has_expr = entry.get("expression").is_some();
        let has_lic = entry.get("license").is_some();
        ensure(
            !(has_expr && has_lic),
            "CycloneDX license entry cannot specify both expression and license",
        )?;
        if let Some(expr) = entry.get("expression").and_then(JsonValue::as_str) {
            evaluate_spdx_no_denied_leaves(expr, category).map_err(|e| verr(e.message))?;
        } else if let Some(lic) = entry.get("license").filter(|v| v.as_object().is_some()) {
            ensure(
                lic.get("name").is_none(),
                "CycloneDX license object cannot specify license.name",
            )?;
            let id = some_or(
                lic.get("id").and_then(JsonValue::as_str),
                "CycloneDX license entry requires SPDX license.id or expression",
            )?;
            evaluate_spdx_no_denied_leaves(id, category).map_err(|e| verr(e.message))?;
        } else {
            return Err(verr(
                "CycloneDX license entry must specify SPDX expression or license.id",
            ));
        }
    }
    Ok(())
}

fn validate_cdx_component(
    comp: &JsonValue,
    category: LicenseCategory,
    child_category: LicenseCategory,
    depth: usize,
    total: &mut usize,
) -> Result<(), ValidationError> {
    ensure(
        depth <= MAX_CDX_DEPTH,
        "CycloneDX component nesting depth > 32",
    )?;
    *total += 1;
    ensure(
        *total <= MAX_CDX_TOTAL_COMPONENTS,
        "CycloneDX total components > 65,536",
    )?;
    ensure(comp.as_object().is_some(), "CycloneDX component not object")?;
    let name = some_or(
        comp.get("name")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.trim().is_empty()),
        "CycloneDX component missing non-empty name",
    )?;
    ensure(
        !is_forbidden_ring3_component(name),
        "CycloneDX component rejected by OL9 Ring 3 vendor ban",
    )?;
    if let Some(ver_val) = comp.get("version") {
        let ver = some_or(
            ver_val
                .as_str()
                .filter(|s| !s.trim().is_empty() && !has_control_chars(s)),
            "CycloneDX component version must be non-empty string without control chars",
        )?;
        let _ = ver;
    }
    if let Some(group_val) = comp.get("group") {
        let group = some_or(
            group_val.as_str(),
            "CycloneDX component group must be string",
        )?;
        ensure(
            !is_forbidden_ring3_component(group),
            "CycloneDX component group rejected by OL9 Ring 3 vendor ban",
        )?;
    }
    if let Some(purl_val) = comp.get("purl") {
        let purl = some_or(purl_val.as_str(), "CycloneDX component purl must be string")?;
        ensure(
            is_valid_cyclonedx_purl(purl),
            "CycloneDX component purl invalid or contains malformed percent-escape",
        )?;
        ensure(
            !is_forbidden_ring3_component(purl),
            "CycloneDX component purl rejected by OL9 Ring 3 vendor ban",
        )?;
    }
    let lics = some_or(
        comp.get("licenses").and_then(JsonValue::as_array),
        "CycloneDX component missing licenses array",
    )?;
    validate_cdx_license_entries(lics, category)?;
    if let Some(children_val) = comp.get("components") {
        let children = some_or(
            children_val.as_array(),
            "CycloneDX nested components must be array",
        )?;
        for child in children {
            validate_cdx_component(child, child_category, child_category, depth + 1, total)?;
        }
    }
    Ok(())
}

pub fn validate_cyclonedx_sbom_json(val: &JsonValue) -> Result<(), ValidationError> {
    ensure(
        val.as_object().is_some(),
        "CycloneDX SBOM root must be object",
    )?;
    ensure(
        val.get("bomFormat").and_then(JsonValue::as_str) == Some("CycloneDX"),
        "CycloneDX SBOM requires bomFormat == 'CycloneDX'",
    )?;
    ensure(
        val.get("specVersion").and_then(JsonValue::as_str) == Some("1.6"),
        "CycloneDX SBOM requires specVersion == '1.6'",
    )?;
    let mut total = 0usize;
    let meta_val = some_or(
        val.get("metadata"),
        "CycloneDX SBOM requires metadata object",
    )?;
    ensure(
        meta_val.as_object().is_some(),
        "CycloneDX metadata must be object",
    )?;
    if let Some(meta_lics_val) = meta_val.get("licenses") {
        let meta_lics = some_or(
            meta_lics_val.as_array(),
            "CycloneDX metadata.licenses must be array",
        )?;
        validate_cdx_license_entries(meta_lics, LicenseCategory::FirstParty)?;
    }
    let meta_comp = some_or(
        meta_val.get("component"),
        "CycloneDX SBOM requires metadata.component object",
    )?;
    validate_cdx_component(
        meta_comp,
        LicenseCategory::FirstParty,
        LicenseCategory::ThirdPartyCode,
        0,
        &mut total,
    )?;
    let components = some_or(
        val.get("components").and_then(JsonValue::as_array),
        "CycloneDX SBOM requires components array",
    )?;
    ensure(
        !components.is_empty(),
        "CycloneDX SBOM components must contain 1..=65,536 entries",
    )?;
    for comp in components {
        validate_cdx_component(
            comp,
            LicenseCategory::ThirdPartyCode,
            LicenseCategory::ThirdPartyCode,
            0,
            &mut total,
        )?;
    }
    Ok(())
}

pub fn validate_jinja_template_bytes(data: &[u8]) -> Result<(), ValidationError> {
    ensure(
        data.len() <= MAX_SOURCE_FILE_BYTES,
        "jinja template > 1 MiB",
    )?;
    reject_banned_magic_and_polyglots(data)?;
    ensure(!data.contains(&0), "jinja template NUL")?;
    std::str::from_utf8(data).map_err(|_| verr("jinja template UTF-8"))?;
    Ok(())
}

pub fn validate_artifact_file(
    path: &Path,
    relative_path: &str,
    expected_byte_length: u64,
) -> Result<(), ValidationError> {
    validate_artifact_file_with_role(path, relative_path, expected_byte_length, None)
}

pub fn validate_artifact_extension(relative_path: &str) -> Result<(), ValidationError> {
    validate_relative_path(relative_path, true).map_err(|e| verr(e.0))?;
    let rp = Path::new(relative_path);
    let ext = rp
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    let fname = rp
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_uppercase)
        .unwrap_or_default();
    match ext.as_deref() {
        Some(
            "safetensors" | "gguf" | "tok16" | "parquet" | "json" | "jinja" | "jsonl" | "txt"
            | "md" | "py" | "rs" | "toml" | "sh" | "yml" | "yaml" | "cfg" | "ini" | "csv" | "tsv"
            | "lock",
        ) => Ok(()),
        None if matches!(
            fname.as_str(),
            "LICENSE" | "NOTICE" | "README" | "AUTHORS" | "COPYING"
        ) =>
        {
            Ok(())
        }
        _ => Err(verr(format!("unsupported artifact: {relative_path}"))),
    }
}

pub fn validate_artifact_file_with_role(
    path: &Path,
    relative_path: &str,
    expected_byte_length: u64,
    role: Option<&str>,
) -> Result<(), ValidationError> {
    validate_artifact_extension(relative_path)?;
    let (mut f, tot) = open_regular_nofollow(path)?;
    ensure(tot == expected_byte_length, "file size mismatch")?;
    let sample = read_head_tail_sample(&mut f, tot)?;
    reject_banned_magic_and_polyglots(&sample)?;
    let rp = Path::new(relative_path);
    let ext = rp
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase);
    let is_sbom =
        role == Some("sbom_cyclonedx") || relative_path.to_ascii_lowercase().ends_with(".cdx.json");
    if is_sbom {
        ensure(
            ext.as_deref() == Some("json"),
            "sbom_cyclonedx artifact must use .json extension",
        )?;
    }
    let fname = rp
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_uppercase)
        .unwrap_or_default();
    match ext.as_deref() {
        Some("safetensors") => validate_safetensors_stream(&mut f, tot, &sample).map(|_| ()),
        Some("gguf") => validate_gguf_stream(f, tot, false, false).map(|_| ()),
        Some("tok16") => validate_tok16_stream(&mut f, tot, None, None).map(|_| ()),
        Some("parquet") => validate_parquet_stream(&mut f, tot, &sample),
        Some("json") => {
            ensure(tot <= MAX_JSON_FILE_BYTES, "JSON > 32 MiB")?;
            io_err(f.seek(SeekFrom::Start(0)))?;
            let mut raw = Vec::new();
            io_err(f.take(MAX_JSON_FILE_BYTES + 1).read_to_end(&mut raw))?;
            ensure(
                u64::try_from(raw.len()).unwrap_or(u64::MAX) == tot,
                "JSON read mismatch",
            )?;
            let parsed = parse_strict_ijson(&raw).map_err(|e| verr(e.0))?;
            if is_sbom {
                validate_cyclonedx_sbom_json(&parsed)?;
            }
            Ok(())
        }
        Some("jinja") => {
            let cap = u64::try_from(MAX_SOURCE_FILE_BYTES).unwrap_or(u64::MAX);
            ensure(tot <= cap, "jinja template > 1 MiB")?;
            io_err(f.seek(SeekFrom::Start(0)))?;
            let mut raw = Vec::new();
            io_err(f.take(cap + 1).read_to_end(&mut raw))?;
            ensure(
                u64::try_from(raw.len()).unwrap_or(u64::MAX) == tot,
                "jinja read mismatch",
            )?;
            validate_jinja_template_bytes(&raw)
        }
        Some(
            "jsonl" | "txt" | "md" | "py" | "rs" | "toml" | "sh" | "yml" | "yaml" | "cfg" | "ini"
            | "csv" | "tsv" | "lock",
        ) => {
            let is_jl = ext.as_deref() == Some("jsonl");
            io_err(f.seek(SeekFrom::Start(0)))?;
            let mut br = BufReader::with_capacity(STREAM_BUF_BYTES, f);
            let mut line = Vec::new();
            while read_line_capped(&mut br, MAX_JSONL_LINE_BYTES, &mut line)? {
                ensure(!line.contains(&0), "text NUL")?;
                let s = std::str::from_utf8(&line).map_err(|_| verr("UTF-8"))?;
                if is_jl && !s.trim().is_empty() {
                    parse_strict_ijson(s.trim().as_bytes()).map_err(|e| verr(e.0))?;
                }
            }
            Ok(())
        }
        None if matches!(
            fname.as_str(),
            "LICENSE" | "NOTICE" | "README" | "AUTHORS" | "COPYING"
        ) =>
        {
            io_err(f.seek(SeekFrom::Start(0)))?;
            let mut br = BufReader::with_capacity(STREAM_BUF_BYTES, f);
            let mut line = Vec::new();
            while read_line_capped(&mut br, MAX_JSONL_LINE_BYTES, &mut line)? {
                ensure(!line.contains(&0), "text NUL")?;
                std::str::from_utf8(&line).map_err(|_| verr("UTF-8"))?;
            }
            Ok(())
        }
        _ => Err(verr(format!(
            "unsupported artifact extension for '{relative_path}'"
        ))),
    }
}

#[cfg(test)]
mod quantized_finite_tests {
    use super::*;

    /// Independent literal `ggml-common.h` byte-offset specs (NOT derived from production tables):
    /// (name, ggml_type, optional file_type, blk_elems, blk_bytes, &[(offset, is_f32)]).
    const LITERAL_GGML_LAYOUTS: &[(&str, u32, Option<u32>, u64, usize, &[(usize, bool)])] = &[
        ("Q4_0", 2, Some(2), 32, 18, &[(0, false)]),
        ("Q4_1", 3, Some(3), 32, 20, &[(0, false), (2, false)]),
        ("Q5_0", 6, Some(8), 32, 22, &[(0, false)]),
        ("Q5_1", 7, Some(9), 32, 24, &[(0, false), (2, false)]),
        ("Q8_0", 8, Some(7), 32, 34, &[(0, false)]),
        ("Q8_1", 9, None, 32, 36, &[(0, false), (2, false)]),
        ("Q2_K", 10, Some(10), 256, 84, &[(80, false), (82, false)]),
        ("Q3_K", 11, Some(12), 256, 110, &[(108, false)]),
        ("Q4_K", 12, Some(15), 256, 144, &[(0, false), (2, false)]),
        ("Q5_K", 13, Some(17), 256, 176, &[(0, false), (2, false)]),
        ("Q6_K", 14, Some(18), 256, 210, &[(208, false)]),
        ("Q8_K", 15, None, 256, 292, &[(0, true)]),
        ("TQ1_0", 34, Some(36), 256, 54, &[(52, false)]),
        ("TQ2_0", 35, Some(37), 256, 66, &[(64, false)]),
    ];

    fn mk_gguf(ft: u32, ggml_type: u32, blk_elems: u64, body: &[u8]) -> Vec<u8> {
        let gs = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend([gs("general.architecture"), 8u32.to_le_bytes().to_vec(), gs("qwen3")].concat());
        out.extend([gs("general.file_type"), 4u32.to_le_bytes().to_vec(), ft.to_le_bytes().to_vec()].concat());
        out.extend(gs("blk.0.attn_q.weight"));
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(blk_elems * 2).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&ggml_type.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.resize(out.len().div_ceil(32) * 32, 0);
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn all_14_quantized_block_formats_reject_nan_and_inf_scales_with_literal_offsets() {
        let tmp = std::env::temp_dir().join(format!("ck_lit_q_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        for &(name, gt, ft_opt, blk_elems, blk_b, lit_fields) in LITERAL_GGML_LAYOUTS {
            let (prod_b, prod_fields) = ggml_quantized_float_fields(name).expect(name);
            assert_eq!((prod_b, prod_fields), (blk_b, lit_fields), "layout mismatch for {name}");
            // Fill all non-scale payload bytes with 0xFF so any 1-byte offset drift false-fails.
            let mut valid_blk = vec![0xFFu8; blk_b];
            for &(off, is_f32) in lit_fields {
                if is_f32 {
                    valid_blk[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
                } else {
                    valid_blk[off..off + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
                }
            }
            let two_blocks = [valid_blk.as_slice(), valid_blk.as_slice()].concat();
            assert!(check_quantized_finite(prod_b, prod_fields, &two_blocks).is_ok(), "{name} valid 0xFF payload failed");
            if let Some(ft) = ft_opt {
                let good_gg = mk_gguf(ft, gt, blk_elems, &two_blocks);
                assert!(validate_gguf_bytes(&good_gg, true, false).is_ok(), "{name} valid bytes failed");
                let gp = tmp.join(format!("{name}_ok.gguf"));
                std::fs::write(&gp, &good_gg).unwrap();
                assert!(validate_gguf_file(&gp, true, false).is_ok(), "{name} valid file failed");
            }
            for &(off, is_f32) in lit_fields {
                let bads: Vec<Vec<u8>> = if is_f32 {
                    vec![f32::INFINITY.to_le_bytes().to_vec(), f32::NEG_INFINITY.to_le_bytes().to_vec(), f32::NAN.to_le_bytes().to_vec()]
                } else {
                    vec![0x7C00u16.to_le_bytes().to_vec(), 0xFC00u16.to_le_bytes().to_vec(), 0x7E00u16.to_le_bytes().to_vec()]
                };
                for (i, pat) in bads.iter().enumerate() {
                    let mut buf = two_blocks.clone();
                    buf[blk_b + off..blk_b + off + pat.len()].copy_from_slice(pat);
                    assert!(check_quantized_finite(prod_b, prod_fields, &buf).is_err(), "{name} off={off} pat={i}");
                    if let Some(ft) = ft_opt {
                        let bad_gg = mk_gguf(ft, gt, blk_elems, &buf);
                        assert!(validate_gguf_bytes(&bad_gg, true, false).is_err(), "{name} bytes off={off}");
                        let bp = tmp.join(format!("{name}_bad_{off}_{i}.gguf"));
                        std::fs::write(&bp, &bad_gg).unwrap();
                        assert!(validate_gguf_file(&bp, true, false).is_err(), "{name} file off={off}");
                    }
                }
            }
            assert!(check_quantized_finite(prod_b, prod_fields, &vec![0u8; blk_b - 1]).is_err());
        }
        assert!(ggml_quantized_float_fields("IQ4_XS").is_none());
        let sp = tmp.join("sparse_tdesc_bomb.gguf");
        {
            use std::io::Write;
            let gs = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
            let mut f = std::fs::File::create(&sp).unwrap();
            f.write_all(&[&b"GGUF"[..], &3u32.to_le_bytes(), &65u64.to_le_bytes(), &2u64.to_le_bytes()].concat()).unwrap();
            f.write_all(&[gs("general.architecture"), 8u32.to_le_bytes().to_vec(), gs("qwen3"), gs("general.file_type"), 4u32.to_le_bytes().to_vec(), 2u32.to_le_bytes().to_vec()].concat()).unwrap();
            for i in 0..65u32 {
                let pfx = format!("t{i:02}");
                f.write_all(&[&1_048_576u64.to_le_bytes()[..], pfx.as_bytes()].concat()).unwrap();
                f.seek(SeekFrom::Current(1_048_576 - (pfx.len() as i64))).unwrap();
                f.write_all(&[&1u32.to_le_bytes()[..], &32u64.to_le_bytes(), &2u32.to_le_bytes(), &(u64::from(i) * 32).to_le_bytes()].concat()).unwrap();
            }
            let end_pos = f.stream_position().unwrap();
            f.set_len(end_pos.div_ceil(32) * 32 + 65 * 32).unwrap();
        }
        let err = validate_gguf_file(&sp, true, false).unwrap_err();
        assert!(err.0.contains("metadata cap"), "unexpected err: {}", err.0);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
