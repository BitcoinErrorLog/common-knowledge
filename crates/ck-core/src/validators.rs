// SPDX-License-Identifier: Apache-2.0

//! Zero-pickle structural validators for `safetensors`, `GGUF`, `.tok16`, and unpacked source trees.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs;
use std::path::Path;

use crate::jcs::{parse_strict_ijson, JsonValue};
use crate::paths::validate_relative_path;
use crate::spdx::{validate_spdx_expression, LicenseCategory};
use crate::SAFETENSORS_HEADER_HARD_CAP;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError(pub String);

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ValidationError {}

const BANNED_MAGICS: &[(&[u8], &str)] = &[
    (b"PK\x03\x04", "ZIP archive"),
    (b"PK\x05\x06", "ZIP empty archive"),
    (b"PK\x07\x08", "ZIP spanned archive"),
    (b"\x80\x02", "Python pickle v2"),
    (b"\x80\x03", "Python pickle v3"),
    (b"\x80\x04", "Python pickle v4"),
    (b"\x80\x05", "Python pickle v5"),
    (b"(dp0", "Python pickle v0"),
    (b"ccopy_reg", "Python pickle global"),
    (b"cposix", "Python pickle posix"),
    (b"cos\n", "Python pickle os"),
    (b"cnt\n", "Python pickle nt"),
    (b"\x7fELF", "ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O 32"),
    (b"\xce\xfa\xed\xfe", "Mach-O 32 LE"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64"),
    (b"\xcf\xfa\xed\xfe", "Mach-O 64 LE"),
    (b"\xca\xfe\xba\xbe", "Mach-O fat"),
    (b"MZ", "PE/MZ executable"),
    (b"\x00asm", "WASM binary"),
    (b"\x1f\x8b", "GZIP archive"),
    (b"\x28\xb5\x2f\xfd", "ZSTD archive"),
];

pub fn reject_banned_magic_and_polyglots(data: &[u8]) -> Result<(), ValidationError> {
    for &(magic, label) in BANNED_MAGICS {
        if data.starts_with(magic) {
            return Err(ValidationError(format!("rejected banned magic ({label})")));
        }
    }
    if data.len() >= 262 && &data[257..262] == b"ustar" {
        return Err(ValidationError("rejected TAR ustar archive".into()));
    }
    let tail_start = data.len().saturating_sub(65_557);
    if data[tail_start..].windows(4).any(|w| w == b"PK\x05\x06") {
        return Err(ValidationError("rejected trailing ZIP EOCD polyglot".into()));
    }
    Ok(())
}

fn safetensors_dtype_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
        "I16" | "U16" | "F16" | "BF16" => Some(2),
        "I32" | "U32" | "F32" => Some(4),
        "I64" | "U64" | "F64" => Some(8),
        _ => None,
    }
}

fn check_finite_floats(dtype: &str, bytes: &[u8]) -> Result<(), ValidationError> {
    match dtype {
        "F32" => {
            for c in bytes.chunks_exact(4) {
                if !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite() {
                    return Err(ValidationError("non-finite F32 tensor element".into()));
                }
            }
        }
        "F64" => {
            for c in bytes.chunks_exact(8) {
                let arr: [u8; 8] = c.try_into().unwrap();
                if !f64::from_le_bytes(arr).is_finite() {
                    return Err(ValidationError("non-finite F64 tensor element".into()));
                }
            }
        }
        "F16" => {
            for c in bytes.chunks_exact(2) {
                if (u16::from_le_bytes([c[0], c[1]]) & 0x7C00) == 0x7C00 {
                    return Err(ValidationError("non-finite F16 tensor element".into()));
                }
            }
        }
        "BF16" => {
            for c in bytes.chunks_exact(2) {
                if (u16::from_le_bytes([c[0], c[1]]) & 0x7F80) == 0x7F80 {
                    return Err(ValidationError("non-finite BF16 tensor element".into()));
                }
            }
        }
        "F8_E5M2" => {
            if bytes.iter().any(|&b| (b & 0x7C) == 0x7C) {
                return Err(ValidationError("non-finite F8_E5M2 tensor element".into()));
            }
        }
        "F8_E4M3" => {
            if bytes.iter().any(|&b| (b & 0x7F) == 0x7F) {
                return Err(ValidationError("non-finite F8_E4M3 tensor element".into()));
            }
        }
        _ => {}
    }
    Ok(())
}

/// Validates a `safetensors` byte buffer against Gate 7 & `common-knowledge-v1.md` Section 3.2.
pub fn validate_safetensors_bytes(data: &[u8]) -> Result<usize, ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    if data.len() < 10 {
        return Err(ValidationError("safetensors file shorter than 10 bytes".into()));
    }
    let header_len = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    if !(2..=SAFETENSORS_HEADER_HARD_CAP).contains(&header_len) {
        return Err(ValidationError("safetensors header length outside [2, 100 MiB]".into()));
    }
    if 8usize.checked_add(header_len).is_none_or(|end| end > data.len()) {
        return Err(ValidationError("safetensors header exceeds file length".into()));
    }

    let header = parse_strict_ijson(&data[8..8 + header_len])
        .map_err(|e| ValidationError(format!("invalid safetensors header JSON: {e}")))?;
    if header.max_depth() > 4 {
        return Err(ValidationError("safetensors header exceeds nesting depth 4".into()));
    }
    let entries = header
        .as_object()
        .ok_or_else(|| ValidationError("safetensors header must be a JSON object".into()))?;

    let payload = &data[8 + header_len..];
    let mut intervals: Vec<(usize, usize, String)> = Vec::new();
    let mut tensor_count = 0usize;

    for (key, val) in entries {
        if key == "__metadata__" {
            let meta = val
                .as_object()
                .ok_or_else(|| ValidationError("__metadata__ must be flat object".into()))?;
            let mut meta_bytes = 0usize;
            for (mk, mv) in meta {
                let s = mv
                    .as_str()
                    .ok_or_else(|| ValidationError("__metadata__ values must be strings".into()))?;
                meta_bytes = meta_bytes.saturating_add(mk.len() + s.len());
            }
            if meta_bytes > 65_536 {
                return Err(ValidationError("__metadata__ exceeds 65,536 bytes".into()));
            }
            continue;
        }
        tensor_count += 1;
        if tensor_count > 65_536 {
            return Err(ValidationError("safetensors tensor_count exceeds 65,536".into()));
        }
        let desc = val
            .as_object()
            .ok_or_else(|| ValidationError("tensor descriptor must be object".into()))?;
        if desc.len() != 3 {
            return Err(ValidationError("tensor descriptor must have exact 3 keys".into()));
        }
        let dtype = val
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| ValidationError("missing tensor dtype".into()))?;
        let elem_bytes = safetensors_dtype_bytes(dtype)
            .ok_or_else(|| ValidationError(format!("disallowed dtype '{dtype}'")))?;
        let shape = val
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| ValidationError("missing tensor shape".into()))?;
        let offsets = val
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| ValidationError("missing data_offsets".into()))?;
        if offsets.len() != 2 {
            return Err(ValidationError("data_offsets must have 2 elements".into()));
        }
        let begin = offsets[0]
            .as_u64()
            .ok_or_else(|| ValidationError("invalid begin offset".into()))? as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| ValidationError("invalid end offset".into()))? as usize;
        if begin > end || end > payload.len() {
            return Err(ValidationError("out-of-bounds tensor offsets".into()));
        }
        let mut numel: u128 = 1;
        for d in shape {
            let dim = d
                .as_u64()
                .ok_or_else(|| ValidationError("negative or invalid tensor dim".into()))?;
            numel = numel
                .checked_mul(u128::from(dim))
                .ok_or_else(|| ValidationError("tensor numel overflow".into()))?;
        }
        let expected_bytes = numel
            .checked_mul(elem_bytes as u128)
            .ok_or_else(|| ValidationError("tensor byte length overflow".into()))?;
        if (end - begin) as u128 != expected_bytes {
            return Err(ValidationError("tensor byte length != shape * dtype".into()));
        }
        intervals.push((begin, end, dtype.to_owned()));
    }

    intervals.sort_by_key(|&(b, e, _)| (b, e));
    let mut cursor = 0usize;
    for (begin, end, dtype) in intervals {
        if begin != cursor {
            return Err(ValidationError("safetensors offsets must be dense and non-overlapping".into()));
        }
        check_finite_floats(&dtype, &payload[begin..end])?;
        cursor = end;
    }
    if cursor != payload.len() {
        return Err(ValidationError("safetensors has trailing unreferenced bytes".into()));
    }
    Ok(tensor_count)
}

fn ggml_type_info(t: u32) -> Option<(&'static str, u64, u64)> {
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

fn gguf_scalar_size(vtype: u32) -> Option<usize> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ValidationError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ValidationError("GGUF offset overflow".into()))?;
        if end > self.data.len() {
            return Err(ValidationError("unexpected EOF parsing GGUF".into()));
        }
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
        let len = self.u64()? as usize;
        if len > 1_048_576 {
            return Err(ValidationError("GGUF string exceeds 1 MiB".into()));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .map_err(|_| ValidationError("invalid UTF-8 in GGUF string".into()))
    }

    fn read_value(&mut self, vtype: u32, depth: usize) -> Result<GgufVal, ValidationError> {
        if depth > 4 {
            return Err(ValidationError("GGUF nested array depth exceeded".into()));
        }
        if vtype == 8 {
            return Ok(GgufVal::Str(self.string()?));
        }
        if vtype == 9 {
            let elem = self.u32()?;
            let count = self.u64()? as usize;
            if count > 1_048_576 {
                return Err(ValidationError("GGUF array exceeds 1,048,576 elements".into()));
            }
            if let Some(sz) = gguf_scalar_size(elem) {
                let bytes = count
                    .checked_mul(sz)
                    .ok_or_else(|| ValidationError("GGUF array size overflow".into()))?;
                self.take(bytes)?;
            } else if elem == 8 || elem == 9 {
                for _ in 0..count {
                    self.read_value(elem, depth + 1)?;
                }
            } else {
                return Err(ValidationError("unknown GGUF array element type".into()));
            }
            return Ok(GgufVal::Other);
        }
        let sz = gguf_scalar_size(vtype)
            .ok_or_else(|| ValidationError(format!("unknown GGUF KV type {vtype}")))?;
        let raw = self.take(sz)?;
        match vtype {
            4 => Ok(GgufVal::Uint(u64::from(u32::from_le_bytes(raw.try_into().unwrap())))),
            10 => Ok(GgufVal::Uint(u64::from_le_bytes(raw.try_into().unwrap()))),
            7 if raw[0] > 1 => Err(ValidationError("invalid GGUF bool byte".into())),
            _ => Ok(GgufVal::Other),
        }
    }
}

enum GgufVal {
    Str(String),
    Uint(u64),
    Other,
}

/// Validates a GGUF binary buffer against Gate 7 & `common-knowledge-v1.md` Section 3.2.
pub fn validate_gguf_bytes(data: &[u8], require_v3: bool) -> Result<(u32, usize), ValidationError> {
    reject_banned_magic_and_polyglots(data)?;
    if data.len() < 24 {
        return Err(ValidationError("GGUF shorter than 24 bytes".into()));
    }
    let mut r = Reader { data, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err(ValidationError("invalid GGUF magic".into()));
    }
    let version = r.u32()?;
    if version != 3 && (require_v3 || version != 2) {
        return Err(ValidationError(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = r.u64()? as usize;
    let kv_count = r.u64()? as usize;
    if tensor_count > 65_536 || kv_count > 65_536 {
        return Err(ValidationError("GGUF tensor/kv count exceeds 65,536".into()));
    }

    let kv_start = r.pos;
    let mut kv: HashMap<String, GgufVal> = HashMap::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        if kv.contains_key(&key) {
            return Err(ValidationError(format!("duplicate GGUF KV key '{key}'")));
        }
        let vtype = r.u32()?;
        let val = r.read_value(vtype, 0)?;
        if r.pos - kv_start > 67_108_864 {
            return Err(ValidationError("GGUF metadata exceeds 64 MiB".into()));
        }
        kv.insert(key, val);
    }

    match kv.get("general.architecture") {
        Some(GgufVal::Str(s)) if !s.is_empty() => {}
        _ => return Err(ValidationError("missing GGUF general.architecture".into())),
    }
    if let Some(lic_val) = kv.get("general.license") {
        match lic_val {
            GgufVal::Str(s) => {
                validate_spdx_expression(s, LicenseCategory::DatasetAndBaseWeights)
                    .map_err(|e| ValidationError(format!("GGUF general.license rejected: {e}")))?;
            }
            _ => return Err(ValidationError("GGUF general.license must be string".into())),
        }
    }
    let alignment = match kv.get("general.alignment") {
        None => 32usize,
        Some(GgufVal::Uint(a)) if (32..=4096).contains(a) && a.is_power_of_two() => *a as usize,
        _ => return Err(ValidationError("invalid GGUF general.alignment".into())),
    };

    let mut seen_tensors = HashSet::new();
    let mut descs: Vec<(usize, usize, &'static str)> = Vec::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        if !seen_tensors.insert(name.clone()) {
            return Err(ValidationError(format!("duplicate GGUF tensor '{name}'")));
        }
        let n_dims = r.u32()?;
        if !(1..=4).contains(&n_dims) {
            return Err(ValidationError("GGUF n_dims outside [1, 4]".into()));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = r.u64()?;
            if d == 0 {
                return Err(ValidationError("GGUF tensor has zero dimension".into()));
            }
            dims.push(d);
        }
        let ggml_type = r.u32()?;
        let (tname, blk_elems, blk_bytes) = ggml_type_info(ggml_type)
            .ok_or_else(|| ValidationError(format!("unknown ggml_type {ggml_type}")))?;
        let offset = r.u64()? as usize;
        if offset % alignment != 0 {
            return Err(ValidationError("GGUF tensor offset not aligned".into()));
        }
        if dims[0] % blk_elems != 0 {
            return Err(ValidationError("GGUF dim0 not divisible by block size".into()));
        }
        let mut rows: u128 = 1;
        for &d in &dims[1..] {
            rows = rows
                .checked_mul(u128::from(d))
                .ok_or_else(|| ValidationError("GGUF rows overflow".into()))?;
        }
        let n_bytes = u128::from(dims[0] / blk_elems)
            .checked_mul(u128::from(blk_bytes))
            .and_then(|v| v.checked_mul(rows))
            .ok_or_else(|| ValidationError("GGUF tensor byte size overflow".into()))?
            as usize;
        let end = offset
            .checked_add(n_bytes)
            .ok_or_else(|| ValidationError("GGUF tensor end overflow".into()))?;
        descs.push((offset, end, tname));
    }

    let data_start = r.pos.div_ceil(alignment) * alignment;
    if data_start > data.len() {
        return Err(ValidationError("GGUF header padding exceeds EOF".into()));
    }
    if data[r.pos..data_start].iter().any(|&b| b != 0) {
        return Err(ValidationError("non-zero GGUF header alignment padding".into()));
    }

    let payload = &data[data_start..];
    descs.sort_by_key(|&(s, e, _)| (s, e));
    let mut cursor = 0usize;
    for (start, end, tname) in descs {
        if start < cursor || end > payload.len() {
            return Err(ValidationError("GGUF tensor overlaps or exceeds EOF".into()));
        }
        if payload[cursor..start].iter().any(|&b| b != 0) {
            return Err(ValidationError("non-zero GGUF inter-tensor padding".into()));
        }
        if matches!(tname, "F16" | "BF16" | "F32" | "F64") {
            check_finite_floats(tname, &payload[start..end])?;
        }
        cursor = end;
    }
    if payload[cursor..].iter().any(|&b| b != 0) || payload.len() - cursor >= alignment {
        return Err(ValidationError("GGUF trailing bytes or non-zero padding".into()));
    }
    Ok((version, tensor_count))
}

/// Validates a `.tok16` (`uint16_le`) token shard buffer.
pub fn validate_tok16_bytes(
    data: &[u8],
    vocab_size: u32,
    expected_token_count: Option<usize>,
) -> Result<usize, ValidationError> {
    if vocab_size == 0 || vocab_size > 65_536 {
        return Err(ValidationError("invalid vocab_size for .tok16".into()));
    }
    if data.is_empty() || data.len() % 2 != 0 {
        return Err(ValidationError(".tok16 must be non-empty with even byte length".into()));
    }
    let count = data.len() / 2;
    if let Some(exp) = expected_token_count {
        if count != exp {
            return Err(ValidationError(".tok16 token_count mismatch".into()));
        }
    }
    for pair in data.chunks_exact(2) {
        let tok = u32::from(u16::from_le_bytes([pair[0], pair[1]]));
        if tok >= vocab_size {
            return Err(ValidationError(format!(".tok16 token {tok} >= vocab_size {vocab_size}")));
        }
    }
    Ok(count)
}

/// Validates an unpacked UTF-8 source tree (rejecting symlinks, FIFOs/devices, traversal, executables, binaries).
pub fn validate_unpacked_source_tree(
    root: &Path,
    allow_executables: bool,
) -> Result<Vec<String>, ValidationError> {
    if !root.is_dir() {
        return Err(ValidationError("source tree root is not a directory".into()));
    }
    let mut paths = Vec::new();
    let mut seen_fold = HashSet::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| ValidationError(e.to_string()))? {
            let entry = entry.map_err(|e| ValidationError(e.to_string()))?;
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).map_err(|e| ValidationError(e.to_string()))?;
            let ftype = meta.file_type();
            if ftype.is_symlink() {
                return Err(ValidationError(format!("symlink rejected: {}", path.display())));
            }
            if ftype.is_dir() {
                stack.push(path);
                continue;
            }
            if !ftype.is_file() {
                return Err(ValidationError(format!(
                    "FIFO/device/socket rejected: {}",
                    path.display()
                )));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                if !allow_executables && (meta.permissions().mode() & 0o111) != 0 {
                    return Err(ValidationError(format!(
                        "executable file disallowed: {}",
                        path.display()
                    )));
                }
            }
            let rel = path
                .strip_prefix(root)
                .map_err(|e| ValidationError(e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            validate_relative_path(&rel, true).map_err(|e| ValidationError(e.0))?;
            if !seen_fold.insert(rel.to_ascii_lowercase()) {
                return Err(ValidationError(format!("case-fold collision on '{rel}'")));
            }
            let raw = fs::read(&path).map_err(|e| ValidationError(e.to_string()))?;
            reject_banned_magic_and_polyglots(&raw)?;
            if raw.contains(&0) || std::str::from_utf8(&raw).is_err() {
                return Err(ValidationError(format!("non-UTF-8 or NUL byte in '{rel}'")));
            }
            paths.push(rel);
        }
    }
    if paths.is_empty() {
        return Err(ValidationError("unpacked source tree must not be empty".into()));
    }
    paths.sort();
    Ok(paths)
}
