// SPDX-License-Identifier: Apache-2.0

//! Clean-room `ck-p2p`: BEP 52, pre-network MTD + publisher auth, BEP 19 Range, CSPRNG staging,
//! streaming zero-pickle validators, and opt-in seeding.

#![forbid(unsafe_code)]

pub mod anchor;
pub mod bep52;
pub mod descriptor;
pub mod https_range;
pub mod seeding;

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum P2pError {
    Bep52(String),
    Descriptor(String),
    Ssrf(String),
    RangeProtocol(String),
    EtagPreconditionFailed(String),
    Integrity(String),
    Policy(String),
    SeedingUnavailable(String),
    Io(String),
}
impl P2pError {
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::SeedingUnavailable(_) => 24,
            _ => 2,
        }
    }
}
impl From<std::io::Error> for P2pError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}
impl fmt::Display for P2pError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for P2pError {}

pub(crate) fn hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
pub(crate) fn ok_e(c: bool, f: fn(String) -> P2pError, m: &str) -> Result<(), P2pError> {
    c.then_some(()).ok_or_else(|| f(m.into()))
}
pub(crate) fn some_e<T>(o: Option<T>, f: fn(String) -> P2pError, m: &str) -> Result<T, P2pError> {
    o.ok_or_else(|| f(m.into()))
}
