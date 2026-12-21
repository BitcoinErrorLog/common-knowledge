// SPDX-License-Identifier: Apache-2.0

//! Strict canonical BEP 3 / BEP 52 / KRPC bencode encoder and decoder.

use std::collections::BTreeMap;
use std::fmt;

pub const MAX_BENCODE_DEPTH: usize = 32;
pub const MAX_BENCODE_ITEMS: usize = 131_072;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BVal {
    Int(i64),
    Bytes(Vec<u8>),
    List(Vec<BVal>),
    Dict(BTreeMap<Vec<u8>, BVal>),
}

impl BVal {
    pub fn bytes(b: impl Into<Vec<u8>>) -> Self {
        Self::Bytes(b.into())
    }
    pub fn str(s: &str) -> Self {
        Self::Bytes(s.as_bytes().to_vec())
    }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        std::str::from_utf8(self.as_bytes()?).ok()
    }
    pub fn as_list(&self) -> Option<&[BVal]> {
        match self {
            Self::List(l) => Some(l),
            _ => None,
        }
    }
    pub fn as_dict(&self) -> Option<&BTreeMap<Vec<u8>, BVal>> {
        match self {
            Self::Dict(d) => Some(d),
            _ => None,
        }
    }
    pub fn dict_get(&self, k: &[u8]) -> Option<&BVal> {
        self.as_dict()?.get(k)
    }
    pub fn get_bytes(&self, k: &[u8]) -> Option<&[u8]> {
        self.dict_get(k)?.as_bytes()
    }
    pub fn get_str(&self, k: &[u8]) -> Option<&str> {
        self.dict_get(k)?.as_str()
    }
    pub fn get_int(&self, k: &[u8]) -> Option<i64> {
        self.dict_get(k)?.as_int()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BencodeError(pub String);
impl fmt::Display for BencodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for BencodeError {}
fn berr(m: &str) -> BencodeError {
    BencodeError(m.into())
}

pub fn dict(pairs: impl IntoIterator<Item = (&'static str, BVal)>) -> BVal {
    BVal::Dict(
        pairs
            .into_iter()
            .map(|(k, v)| (k.as_bytes().to_vec(), v))
            .collect(),
    )
}

pub fn encode(val: &BVal) -> Vec<u8> {
    let mut out = Vec::new();
    encode_into(val, &mut out);
    out
}

pub fn encode_into(val: &BVal, out: &mut Vec<u8>) {
    match val {
        BVal::Int(n) => out.extend_from_slice(format!("i{n}e").as_bytes()),
        BVal::Bytes(b) => {
            out.extend_from_slice(format!("{}:", b.len()).as_bytes());
            out.extend_from_slice(b);
        }
        BVal::List(xs) => {
            out.push(b'l');
            xs.iter().for_each(|x| encode_into(x, out));
            out.push(b'e');
        }
        BVal::Dict(m) => {
            out.push(b'd');
            for (k, v) in m {
                out.extend_from_slice(format!("{}:", k.len()).as_bytes());
                out.extend_from_slice(k);
                encode_into(v, out);
            }
            out.push(b'e');
        }
    }
}

pub fn decode(data: &[u8]) -> Result<BVal, BencodeError> {
    let mut pos = 0;
    let v = dec_one(data, &mut pos, 0)?;
    (pos == data.len())
        .then_some(v)
        .ok_or_else(|| berr("trailing bytes"))
}

fn dec_one(d: &[u8], pos: &mut usize, depth: usize) -> Result<BVal, BencodeError> {
    if depth > MAX_BENCODE_DEPTH {
        return Err(berr("depth exceeded"));
    }
    match *d.get(*pos).ok_or_else(|| berr("EOF"))? {
        b'i' => {
            *pos += 1;
            let rel = d[*pos..]
                .iter()
                .position(|&b| b == b'e')
                .ok_or_else(|| berr("no e"))?;
            let end = *pos + rel;
            let r = &d[*pos..end];
            let dig = if r.first() == Some(&b'-') { &r[1..] } else { r };
            if dig.is_empty()
                || !dig.iter().all(u8::is_ascii_digit)
                || r == b"-0"
                || (dig.len() > 1 && dig[0] == b'0')
            {
                return Err(berr("non-canonical int"));
            }
            let n = std::str::from_utf8(r)
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| berr("int"))?;
            *pos = end + 1;
            Ok(BVal::Int(n))
        }
        b'l' => {
            *pos += 1;
            let mut xs = Vec::new();
            while d.get(*pos) != Some(&b'e') {
                if xs.len() >= MAX_BENCODE_ITEMS {
                    return Err(berr("list cap"));
                }
                xs.push(dec_one(d, pos, depth + 1)?);
            }
            *pos += 1;
            Ok(BVal::List(xs))
        }
        b'd' => {
            *pos += 1;
            let (mut map, mut prev): (BTreeMap<Vec<u8>, BVal>, Option<Vec<u8>>) =
                (BTreeMap::new(), None);
            while d.get(*pos) != Some(&b'e') {
                if map.len() >= MAX_BENCODE_ITEMS {
                    return Err(berr("dict cap"));
                }
                let k = dec_bytes(d, pos)?;
                if prev.as_deref().is_some_and(|p| k.as_slice() <= p) {
                    return Err(berr("unsorted or duplicate dict key"));
                }
                let v = dec_one(d, pos, depth + 1)?;
                prev = Some(k.clone());
                map.insert(k, v);
            }
            *pos += 1;
            Ok(BVal::Dict(map))
        }
        b'0'..=b'9' => Ok(BVal::Bytes(dec_bytes(d, pos)?)),
        _ => Err(berr("bad bencode tag")),
    }
}

fn dec_bytes(d: &[u8], pos: &mut usize) -> Result<Vec<u8>, BencodeError> {
    let rel = d[*pos..]
        .iter()
        .position(|&b| b == b':')
        .ok_or_else(|| berr("no ':'"))?;
    let col = *pos + rel;
    let r = &d[*pos..col];
    if r.is_empty() || (r.len() > 1 && r[0] == b'0') || !r.iter().all(u8::is_ascii_digit) {
        return Err(berr("non-canonical len"));
    }
    let len: usize = std::str::from_utf8(r)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| berr("len"))?;
    let end = (col + 1)
        .checked_add(len)
        .filter(|&e| e <= d.len())
        .ok_or_else(|| berr("truncated"))?;
    *pos = end;
    Ok(d[col + 1..end].to_vec())
}
