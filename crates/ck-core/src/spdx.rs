// SPDX-License-Identifier: Apache-2.0

//! OL9 Three-Ring SPDX 2.2 boolean expression parser and allowlist evaluator.

use std::fmt;

pub const MAX_SPDX_BYTES: usize = 4096;
pub const MAX_SPDX_TOKENS: usize = 256;
pub const MAX_SPDX_DEPTH: usize = 32;

pub const FIRST_PARTY_SPDX: &[&str] = &["Apache-2.0"];
pub const THIRD_PARTY_CODE_SPDX: &[&str] = &[
    "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
    "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
];
pub const DATASET_AND_BASE_WEIGHTS_SPDX: &[&str] = &[
    "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Unlicense",
    "CC0-1.0", "PDM-1.0", "CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0", "CDLA-Permissive-2.0",
];
pub const PUBLIC_DOMAIN_SPDX: &[&str] = &["CC0-1.0", "PDM-1.0", "Unlicense"];
pub const PUBLIC_DOMAIN_PROVENANCE: &[&str] = &["us_gov_work", "copyright_expired", "cc0_dedication", "pdm_1_0"];
pub const ALLOWED_SPDX_WITH_PAIRS: &[(&str, &str)] = &[("Apache-2.0", "LLVM-exception")];

const DENIED_PREFIXES: &[&str] = &[
    "MPL-", "GPL-", "LGPL-", "AGPL-", "SSPL-", "EPL-", "CDDL-", "BUSL-",
    "CC-BY-NC-", "CC-BY-SA-", "CC-BY-ND-", "ODbL-", "GFDL-", "OpenRAIL",
    "RAIL-", "Llama-", "Gemma-", "Meta-", "LicenseRef-",
];
const DENIED_EXACT: &[&str] = &["UNLICENSED", "Proprietary", "NOASSERTION", "NONE", "Public-Domain"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LicenseCategory {
    FirstParty,
    ThirdPartyCode,
    DatasetAndBaseWeights,
}

impl LicenseCategory {
    pub fn allowlist(self) -> &'static [&'static str] {
        match self {
            Self::FirstParty => FIRST_PARTY_SPDX,
            Self::ThirdPartyCode => THIRD_PARTY_CODE_SPDX,
            Self::DatasetAndBaseWeights => DATASET_AND_BASE_WEIGHTS_SPDX,
        }
    }

    pub fn from_name(name: &str) -> Result<Self, SpdxError> {
        match name {
            "first_party" => Ok(Self::FirstParty),
            "third_party_code" => Ok(Self::ThirdPartyCode),
            "dataset_and_base_weights" => Ok(Self::DatasetAndBaseWeights),
            _ => Err(SpdxError::new(format!("unknown OL9 license category '{name}'"))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpdxError {
    pub message: String,
}
impl SpdxError {
    fn new(msg: impl Into<String>) -> Self { Self { message: msg.into() } }
}
impl fmt::Display for SpdxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.message) }
}
impl std::error::Error for SpdxError {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token { LParen, RParen, And, Or, With, Ident(String) }

fn tokenize(input: &str) -> Result<Vec<Token>, SpdxError> {
    if input.len() > MAX_SPDX_BYTES {
        return Err(SpdxError::new(format!("SPDX expression exceeds {MAX_SPDX_BYTES}-byte cap")));
    }
    let (mut tokens, bytes, mut i) = (Vec::new(), input.as_bytes(), 0);
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') { i += 1; continue; }
        if tokens.len() >= MAX_SPDX_TOKENS {
            return Err(SpdxError::new(format!("SPDX expression exceeds {MAX_SPDX_TOKENS}-token cap")));
        }
        if b == b'(' { tokens.push(Token::LParen); i += 1; continue; }
        if b == b')' { tokens.push(Token::RParen); i += 1; continue; }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'.' | b'+' | b'_')) {
            i += 1;
        }
        if i == start {
            return Err(SpdxError::new(format!("unexpected character in SPDX expression at byte {i}")));
        }
        tokens.push(match &input[start..i] {
            "AND" => Token::And,
            "OR" => Token::Or,
            "WITH" => Token::With,
            w => Token::Ident(w.to_string()),
        });
    }
    if tokens.is_empty() { return Err(SpdxError::new("empty SPDX expression")); }
    Ok(tokens)
}

#[derive(Debug, Clone)]
enum Expr {
    Simple { license: String, exception: Option<String> },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
}

struct Parser { tokens: Vec<Token>, pos: usize, depth: usize }

impl Parser {
    fn parse(tokens: Vec<Token>) -> Result<Expr, SpdxError> {
        let mut p = Self { tokens, pos: 0, depth: 0 };
        let expr = p.parse_or()?;
        if p.pos != p.tokens.len() { return Err(SpdxError::new("trailing tokens in SPDX expression")); }
        Ok(expr)
    }
    fn peek(&self) -> Option<&Token> { self.tokens.get(self.pos) }
    fn parse_or(&mut self) -> Result<Expr, SpdxError> {
        let mut left = self.parse_and()?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.pos += 1;
            left = Expr::Or(Box::new(left), Box::new(self.parse_and()?));
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, SpdxError> {
        let mut left = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::And)) {
            self.pos += 1;
            left = Expr::And(Box::new(left), Box::new(self.parse_primary()?));
        }
        Ok(left)
    }
    fn parse_primary(&mut self) -> Result<Expr, SpdxError> {
        match self.peek().cloned() {
            Some(Token::LParen) => {
                self.depth += 1;
                if self.depth > MAX_SPDX_DEPTH {
                    return Err(SpdxError::new(format!("SPDX parenthesis depth exceeds {MAX_SPDX_DEPTH}")));
                }
                self.pos += 1;
                let inner = self.parse_or()?;
                if !matches!(self.peek(), Some(Token::RParen)) {
                    return Err(SpdxError::new("unclosed '(' in SPDX expression"));
                }
                self.pos += 1;
                self.depth -= 1;
                Ok(inner)
            }
            Some(Token::Ident(lic)) => {
                self.pos += 1;
                let exception = if matches!(self.peek(), Some(Token::With)) {
                    self.pos += 1;
                    match self.peek().cloned() {
                        Some(Token::Ident(exc)) => { self.pos += 1; Some(exc) }
                        _ => return Err(SpdxError::new("expected exception identifier after WITH")),
                    }
                } else { None };
                Ok(Expr::Simple { license: lic, exception })
            }
            _ => Err(SpdxError::new("expected SPDX license identifier or '('")),
        }
    }
}

fn collect_leaves<'a>(expr: &'a Expr, out: &mut Vec<&'a str>) {
    match expr {
        Expr::Simple { license, .. } => out.push(license.as_str()),
        Expr::And(l, r) | Expr::Or(l, r) => { collect_leaves(l, out); collect_leaves(r, out); }
    }
}

fn is_hard_denied(id: &str) -> bool {
    DENIED_EXACT.iter().any(|d| d.eq_ignore_ascii_case(id))
        || DENIED_PREFIXES.iter().any(|p| id.to_ascii_lowercase().starts_with(&p.to_ascii_lowercase()))
}

fn eval_expr(expr: &Expr, category: LicenseCategory) -> Result<String, SpdxError> {
    match expr {
        Expr::Simple { license, exception } => {
            if is_hard_denied(license) {
                return Err(SpdxError::new(format!("SPDX license '{license}' is hard-denied under OL9")));
            }
            if !category.allowlist().contains(&license.as_str()) {
                return Err(SpdxError::new(format!("SPDX license '{license}' not in OL9 {category:?} allowlist")));
            }
            if let Some(exc) = exception {
                if !ALLOWED_SPDX_WITH_PAIRS.contains(&(license.as_str(), exc.as_str())) {
                    return Err(SpdxError::new(format!("SPDX pair '{license} WITH {exc}' not permitted")));
                }
                Ok(format!("{license} WITH {exc}"))
            } else {
                Ok(license.clone())
            }
        }
        Expr::And(l, r) => Ok(format!("({} AND {})", eval_expr(l, category)?, eval_expr(r, category)?)),
        Expr::Or(l, r) => eval_expr(l, category).or_else(|_| eval_expr(r, category)),
    }
}

pub fn is_valid_public_domain_provenance(code: &str) -> bool {
    PUBLIC_DOMAIN_PROVENANCE.contains(&code)
}

pub fn evaluate_spdx(expr: &str, category: LicenseCategory, public_domain_provenance: Option<&str>) -> Result<String, SpdxError> {
    let parsed = Parser::parse(tokenize(expr)?)?;
    let mut leaves = Vec::new();
    collect_leaves(&parsed, &mut leaves);
    let has_pd = leaves.iter().any(|l| PUBLIC_DOMAIN_SPDX.contains(l));

    if let Some(prov) = public_domain_provenance {
        if category != LicenseCategory::DatasetAndBaseWeights || !is_valid_public_domain_provenance(prov) || !has_pd {
            return Err(SpdxError::new("invalid or inconsistent public_domain_provenance"));
        }
    } else if category == LicenseCategory::DatasetAndBaseWeights && has_pd {
        return Err(SpdxError::new("public_domain_provenance required for CC0-1.0, PDM-1.0, or Unlicense"));
    }
    eval_expr(&parsed, category)
}

pub fn validate_spdx_expression(expr: &str, category: LicenseCategory) -> Result<String, SpdxError> {
    evaluate_spdx(expr, category, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlists_with_pairs_and_bounds() {
        assert_eq!((FIRST_PARTY_SPDX.len(), THIRD_PARTY_CODE_SPDX.len(), DATASET_AND_BASE_WEIGHTS_SPDX.len(), PUBLIC_DOMAIN_PROVENANCE.len()), (1, 12, 12, 4));
        assert!(evaluate_spdx("Apache-2.0 WITH LLVM-exception", LicenseCategory::ThirdPartyCode, None).is_ok());
        assert!(evaluate_spdx("CC0-1.0 WITH LLVM-exception", LicenseCategory::DatasetAndBaseWeights, Some("cc0_dedication")).is_err());
        assert!(evaluate_spdx("BSL-1.0", LicenseCategory::ThirdPartyCode, None).is_ok());
        assert!(evaluate_spdx("BUSL-1.1", LicenseCategory::ThirdPartyCode, None).is_err());
        assert!(evaluate_spdx("MIT\u{00a0}OR\u{00a0}GPL-3.0-only", LicenseCategory::ThirdPartyCode, None).is_err());
        assert!(evaluate_spdx(&format!("{}MIT{}", "(".repeat(33), ")".repeat(33)), LicenseCategory::ThirdPartyCode, None).is_err());
        assert!(evaluate_spdx(&("MIT OR ".repeat(700) + "MIT"), LicenseCategory::ThirdPartyCode, None).is_err());
    }

    #[test]
    fn provenance_and_denylist_parity() {
        for expr in ["CC0-1.0", "CC0-1.0 AND MIT", "PDM-1.0 AND Apache-2.0", "Unlicense AND MIT", "(CC0-1.0 OR Apache-2.0) AND MIT"] {
            assert!(evaluate_spdx(expr, LicenseCategory::DatasetAndBaseWeights, None).is_err());
            assert!(evaluate_spdx(expr, LicenseCategory::DatasetAndBaseWeights, Some("cc0_dedication")).is_ok());
        }
        assert!(evaluate_spdx("Apache-2.0", LicenseCategory::DatasetAndBaseWeights, Some("cc0_dedication")).is_err());
        assert!(evaluate_spdx("CC0-1.0", LicenseCategory::ThirdPartyCode, Some("cc0_dedication")).is_err());
        for lic in THIRD_PARTY_CODE_SPDX {
            assert_eq!(evaluate_spdx(lic, LicenseCategory::ThirdPartyCode, None).unwrap(), *lic);
        }
        for bad in ["MPL-2.0", "MPL-2.0 AND MIT", "GPL-3.0-only", "LGPL-2.1-or-later", "AGPL-3.0-only", "BUSL-1.1", "CC-BY-NC-4.0", "CC-BY-SA-4.0", "CC-BY-ND-4.0", "ODbL-1.0", "LicenseRef-X", "NOASSERTION", "NONE", "Public-Domain", ""] {
            assert!(evaluate_spdx(bad, LicenseCategory::ThirdPartyCode, None).is_err());
            assert!(evaluate_spdx(bad, LicenseCategory::DatasetAndBaseWeights, None).is_err());
        }
    }
}
