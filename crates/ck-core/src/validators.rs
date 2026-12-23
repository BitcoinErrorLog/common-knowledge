// SPDX-License-Identifier: Apache-2.0

//! Overflow-safe zero-pickle structural validators for `safetensors`, `GGUF`, `.tok16`, and unpacked source trees.

#![deny(clippy::cast_possible_truncation)]

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Read as _;
use std::path::Path;

use crate::jcs::{canonicalize_jcs, parse_strict_ijson, JsonValue};
use crate::paths::validate_relative_path;
use crate::spdx::{validate_spdx_expression, LicenseCategory};
use crate::SAFETENSORS_HEADER_HARD_CAP;

pub const MAX_SOURCE_FILE_BYTES: usize = 1_048_576;
pub const MAX_SOURCE_TREE_BYTES: usize = 16_777_216;
pub const MAX_SOURCE_TREE_FILES: usize = 4_096;
pub const MAX_GGUF_METADATA_BYTES: usize = 67_108_864;
pub const MAX_TENSOR_NUMEL: u128 = 1u128 << 62;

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
    ensure(data.len() >= 10, "safetensors < 10 bytes")?;
    let hlen = to_usize(
        u64::from_le_bytes(data[..8].try_into().unwrap()),
        "header_len",
    )?;
    let ok_len = (2..=SAFETENSORS_HEADER_HARD_CAP).contains(&hlen)
        && 8usize.checked_add(hlen).is_some_and(|e| e <= data.len());
    ensure(ok_len, "safetensors header out of bounds")?;
    let hdr = parse_strict_ijson(&data[8..8 + hlen]).map_err(|e| verr(e.0))?;
    ensure(hdr.max_depth() <= 4, "safetensors header depth > 4")?;
    let entries = hdr.as_object().ok_or_else(|| verr("header not object"))?;
    let payload = &data[8 + hlen..];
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
        let beg = to_usize(some_or(offs[0].as_u64(), "bad begin")?, "begin")?;
        let end = to_usize(some_or(offs[1].as_u64(), "bad end")?, "end")?;
        ensure(beg <= end && end <= payload.len(), "out-of-bounds offsets")?;
        let mut numel = 1u128;
        for d in shape {
            let dim = some_or(d.as_u64(), "invalid dim")?;
            numel = some_or(numel.checked_mul(u128::from(dim)), "numel overflow")?;
            ensure(numel <= MAX_TENSOR_NUMEL, "numel > 2^62")?;
        }
        let exp = some_or(numel.checked_mul(elem_b as u128), "size overflow")?;
        ensure((end - beg) as u128 == exp, "byte length != shape * dtype")?;
        intervals.push((beg, end, dtype.to_owned()));
    }

    intervals.sort_by_key(|&(b, e, _)| (b, e));
    let mut cur = 0usize;
    for (beg, end, dt) in intervals {
        ensure(
            beg == cur,
            "safetensors offsets must be dense and non-overlapping",
        )?;
        check_finite(&dt, &payload[beg..end])?;
        cur = end;
    }
    ensure(cur == payload.len(), "safetensors trailing bytes")?;
    Ok(t_cnt)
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

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    bound: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ValidationError> {
        let end = some_or(self.pos.checked_add(n), "GGUF overflow")?;
        ensure(end <= self.bound, "GGUF EOF or metadata cap")?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, ValidationError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, ValidationError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, ValidationError> {
        let len = to_usize(self.u64()?, "str_len")?;
        ensure(len <= 1_048_576, "GGUF string > 1 MiB")?;
        std::str::from_utf8(self.take(len)?)
            .map(ToOwned::to_owned)
            .map_err(|_| verr("bad UTF-8"))
    }
    fn read_val(&mut self, vt: u32, depth: usize) -> Result<GVal, ValidationError> {
        ensure(depth <= 4, "GGUF array depth > 4")?;
        if vt == 8 {
            return Ok(GVal::Str(self.string()?));
        }
        if vt == 9 {
            let (elem, cnt) = (self.u32()?, to_usize(self.u64()?, "arr_cnt")?);
            ensure(cnt <= 1_048_576, "GGUF array > 1,048,576")?;
            if let Some(sz) = gguf_scalar_size(elem) {
                self.take(some_or(cnt.checked_mul(sz), "arr overflow")?)?;
            } else if elem == 8 || elem == 9 {
                for _ in 0..cnt {
                    self.read_val(elem, depth + 1)?;
                }
            } else {
                return Err(verr("unknown GGUF array elem"));
            }
            return Ok(GVal::Other);
        }
        let raw = self.take(some_or(gguf_scalar_size(vt), "unknown KV type")?)?;
        match vt {
            4 => Ok(GVal::Uint(u64::from(u32::from_le_bytes(
                raw.try_into().unwrap(),
            )))),
            10 => Ok(GVal::Uint(u64::from_le_bytes(raw.try_into().unwrap()))),
            7 if raw[0] > 1 => Err(verr("bad GGUF bool")),
            _ => Ok(GVal::Other),
        }
    }
}

pub fn validate_gguf_bytes(
    data: &[u8],
    require_v3: bool,
    pure_train: bool,
) -> Result<(u32, usize), ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    ensure(data.len() >= 24, "GGUF < 24 bytes")?;
    let mut r = Reader {
        data,
        pos: 0,
        bound: data.len(),
    };
    ensure(r.take(4)? == b"GGUF", "invalid GGUF magic")?;
    let ver = r.u32()?;
    ensure(
        ver == 3 || (!require_v3 && ver == 2),
        "unsupported GGUF version",
    )?;
    let (t_cnt, kv_cnt) = (to_usize(r.u64()?, "t_cnt")?, to_usize(r.u64()?, "kv_cnt")?);
    ensure(t_cnt <= 65_536 && kv_cnt <= 65_536, "GGUF counts > 65,536")?;

    r.bound = data
        .len()
        .min(r.pos.saturating_add(MAX_GGUF_METADATA_BYTES));
    let mut kv = HashMap::new();
    for _ in 0..kv_cnt {
        let key = r.string()?;
        ensure(!kv.contains_key(&key), "duplicate GGUF KV key")?;
        let vt = r.u32()?;
        kv.insert(key, r.read_val(vt, 0)?);
    }
    r.bound = data.len();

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
        validate_spdx_expression(s, LicenseCategory::DatasetAndBaseWeights)
            .map_err(|e| verr(e.message))?;
    }
    let align = match kv.get("general.alignment") {
        None => 32usize,
        Some(GVal::Uint(a)) if (32..=4096).contains(a) && a.is_power_of_two() => {
            to_usize(*a, "align")?
        }
        _ => return Err(verr("invalid general.alignment")),
    };

    let (mut seen, mut descs) = (HashSet::new(), Vec::with_capacity(t_cnt));
    let (mut w2d_total, mut w2d_primary) = (0usize, 0usize);
    for _ in 0..t_cnt {
        let t_key = r.string()?;
        ensure(seen.insert(t_key.clone()), "duplicate GGUF tensor")?;
        let nd = r.u32()?;
        ensure((1..=4).contains(&nd), "GGUF n_dims outside [1, 4]")?;
        let (mut dims, mut numel) = (Vec::with_capacity(nd as usize), 1u128);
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
        let off = to_usize(r.u64()?, "tensor offset")?;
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
        let nb_u = usize::try_from(nb).map_err(|_| verr("GGUF n_bytes overflows usize"))?;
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
    let dstart = some_or(r.pos.div_ceil(align).checked_mul(align), "dstart overflow")?;
    ensure(
        dstart <= data.len() && data[r.pos..dstart].iter().all(|&b| b == 0),
        "bad GGUF header pad",
    )?;
    let payload = &data[dstart..];
    descs.sort_by_key(|&(s, e, _)| (s, e));
    let mut cur = 0usize;
    for (s, e, tname) in descs {
        ensure(
            s >= cur && e <= payload.len() && payload[cur..s].iter().all(|&b| b == 0),
            "bad GGUF layout",
        )?;
        if matches!(tname, "F16" | "BF16" | "F32" | "F64") {
            check_finite(tname, &payload[s..e])?;
        }
        cur = e;
    }
    let aend = some_or(cur.div_ceil(align).checked_mul(align), "aend overflow")?;
    ensure(
        (payload.len() == cur || payload.len() == aend) && payload[cur..].iter().all(|&b| b == 0),
        "bad GGUF EOF pad",
    )?;
    Ok((ver, t_cnt))
}

pub fn validate_tok16_bytes(
    data: &[u8],
    vocab: u32,
    expected: Option<usize>,
) -> Result<usize, ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    ensure(
        (1..=65_536).contains(&vocab) && !data.is_empty() && data.len() % 2 == 0,
        "bad .tok16",
    )?;
    let cnt = data.len() / 2;
    let ok = expected.is_none_or(|e| e == cnt)
        && data
            .chunks_exact(2)
            .all(|p| u32::from(u16::from_le_bytes([p[0], p[1]])) < vocab);
    ensure(ok, ".tok16 count or vocab violation")?;
    Ok(cnt)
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
