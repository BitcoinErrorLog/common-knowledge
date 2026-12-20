// SPDX-License-Identifier: Apache-2.0

//! OL9 Three-Ring SPDX 2.2 boolean expression parser and allowlist evaluator.

use std::fmt;

/// Ring 1 first-party code and trained weights SPDX allowlist.
pub const FIRST_PARTY_SPDX: &[&str] = &["Apache-2.0"];

/// Ring 2A third-party code SPDX allowlist (exact 12-item OL9 set).
pub const THIRD_PARTY_CODE_SPDX: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Zlib",
    "Unicode-3.0",
    "BSL-1.0",
    "PostgreSQL",
    "PSF-2.0",
    "curl",
];

/// Ring 2B datasets and base weights SPDX allowlist (exact 12-item OL9 set).
pub const DATASET_AND_BASE_WEIGHTS_SPDX: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "0BSD",
    "Unlicense",
    "CC0-1.0",
    "PDM-1.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "ODC-By-1.0",
    "CDLA-Permissive-2.0",
];

/// Public-domain provenance enum required alongside `CC0-1.0`, `PDM-1.0`, or `Unlicense`.
pub const PUBLIC_DOMAIN_PROVENANCE: &[&str] = &[
    "us_gov_work",
    "copyright_expired",
    "cc0_dedication",
    "pdm_1_0",
];

/// Strictly permissive SPDX exceptions allowed after `WITH`.
pub const ALLOWED_SPDX_EXCEPTIONS: &[&str] = &["LLVM-exception"];

/// Hard-denied SPDX prefixes (note: `BUSL-` is denied while Boost `BSL-1.0` is allowed).
const DENIED_PREFIXES: &[&str] = &[
    "MPL-",
    "GPL-",
    "LGPL-",
    "AGPL-",
    "SSPL-",
    "EPL-",
    "CDDL-",
    "BUSL-",
    "CC-BY-NC-",
    "CC-BY-SA-",
    "CC-BY-ND-",
    "ODbL-",
    "GFDL-",
    "OpenRAIL",
    "RAIL-",
    "Llama-",
    "Gemma-",
    "Meta-",
    "LicenseRef-",
];

const DENIED_EXACT: &[&str] = &[
    "UNLICENSED",
    "Proprietary",
    "NOASSERTION",
    "NONE",
    "Public-Domain",
];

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpdxError {
    pub message: String,
}

impl SpdxError {
    fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for SpdxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SpdxError {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    LParen,
    RParen,
    And,
    Or,
    With,
    Ident(String),
}

fn tokenize(input: &str) -> Result<Vec<Token>, SpdxError> {
    let mut tokens = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'(' {
            tokens.push(Token::LParen);
            i += 1;
            continue;
        }
        if b == b')' {
            tokens.push(Token::RParen);
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c.is_ascii_alphanumeric() || matches!(c, b'-' | b'.' | b'+' | b'_') {
                i += 1;
            } else {
                break;
            }
        }
        if i == start {
            return Err(SpdxError::new(format!(
                "unexpected character '{}' in SPDX expression",
                input[i..].chars().next().unwrap_or('?')
            )));
        }
        let word = &input[start..i];
        match word {
            "AND" => tokens.push(Token::And),
            "OR" => tokens.push(Token::Or),
            "WITH" => tokens.push(Token::With),
            _ => tokens.push(Token::Ident(word.to_string())),
        }
    }
    if tokens.is_empty() {
        return Err(SpdxError::new("empty SPDX expression"));
    }
    Ok(tokens)
}

#[derive(Debug, Clone)]
enum Expr {
    Simple {
        license: String,
        exception: Option<String>,
    },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn parse(tokens: Vec<Token>) -> Result<Expr, SpdxError> {
        let mut p = Self { tokens, pos: 0 };
        let expr = p.parse_or()?;
        if p.pos != p.tokens.len() {
            return Err(SpdxError::new("trailing tokens in SPDX expression"));
        }
        Ok(expr)
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn parse_or(&mut self) -> Result<Expr, SpdxError> {
        let mut left = self.parse_and()?;
        while matches!(self.peek(), Some(Token::Or)) {
            self.pos += 1;
            let right = self.parse_and()?;
            left = Expr::Or(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, SpdxError> {
        let mut left = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::And)) {
            self.pos += 1;
            let right = self.parse_primary()?;
            left = Expr::And(Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_primary(&mut self) -> Result<Expr, SpdxError> {
        match self.peek().cloned() {
            Some(Token::LParen) => {
                self.pos += 1;
                let inner = self.parse_or()?;
                match self.peek() {
                    Some(Token::RParen) => {
                        self.pos += 1;
                        Ok(inner)
                    }
                    _ => Err(SpdxError::new("unclosed '(' in SPDX expression")),
                }
            }
            Some(Token::Ident(lic)) => {
                self.pos += 1;
                let exception = if matches!(self.peek(), Some(Token::With)) {
                    self.pos += 1;
                    match self.peek().cloned() {
                        Some(Token::Ident(exc)) => {
                            self.pos += 1;
                            Some(exc)
                        }
                        _ => {
                            return Err(SpdxError::new("expected exception identifier after WITH"))
                        }
                    }
                } else {
                    None
                };
                Ok(Expr::Simple {
                    license: lic,
                    exception,
                })
            }
            _ => Err(SpdxError::new("expected SPDX license identifier or '('")),
        }
    }
}

fn is_hard_denied(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    if DENIED_EXACT
        .iter()
        .any(|d| d.eq_ignore_ascii_case(id))
    {
        return true;
    }
    DENIED_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(&prefix.to_ascii_lowercase()))
}

fn eval_expr(expr: &Expr, category: LicenseCategory) -> Result<String, SpdxError> {
    match expr {
        Expr::Simple { license, exception } => {
            if is_hard_denied(license) {
                return Err(SpdxError::new(format!(
                    "SPDX license '{license}' is explicitly hard-denied under OL9"
                )));
            }
            if !category.allowlist().contains(&license.as_str()) {
                return Err(SpdxError::new(format!(
                    "SPDX license '{license}' is not in OL9 {:?} allowlist",
                    category
                )));
            }
            if let Some(exc) = exception {
                if !ALLOWED_SPDX_EXCEPTIONS.contains(&exc.as_str()) {
                    return Err(SpdxError::new(format!(
                        "SPDX exception '{exc}' is not permitted under OL9"
                    )));
                }
                Ok(format!("{license} WITH {exc}"))
            } else {
                Ok(license.clone())
            }
        }
        Expr::And(left, right) => {
            let l = eval_expr(left, category)?;
            let r = eval_expr(right, category)?;
            Ok(format!("({l} AND {r})"))
        }
        Expr::Or(left, right) => {
            if let Ok(chosen) = eval_expr(left, category) {
                return Ok(chosen);
            }
            eval_expr(right, category)
        }
    }
}

/// Parses and validates an SPDX 2.2 expression against the OL9 category allowlist.
/// Returns the chosen permissive license branch on success.
pub fn validate_spdx_expression(
    expr: &str,
    category: LicenseCategory,
) -> Result<String, SpdxError> {
    let tokens = tokenize(expr.trim())?;
    let parsed = Parser::parse(tokens)?;
    eval_expr(&parsed, category)
}

/// Checks whether a public-domain provenance code is in the canonical OL9 enum.
pub fn is_valid_public_domain_provenance(code: &str) -> bool {
    PUBLIC_DOMAIN_PROVENANCE.contains(&code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_counts_match_ol9() {
        assert_eq!(FIRST_PARTY_SPDX, &["Apache-2.0"]);
        assert_eq!(THIRD_PARTY_CODE_SPDX.len(), 12);
        assert_eq!(DATASET_AND_BASE_WEIGHTS_SPDX.len(), 12);
        assert_eq!(PUBLIC_DOMAIN_PROVENANCE.len(), 4);
    }

    #[test]
    fn accepts_all_ring2_code_licenses_and_or_branches() {
        for lic in THIRD_PARTY_CODE_SPDX {
            assert_eq!(
                validate_spdx_expression(lic, LicenseCategory::ThirdPartyCode).unwrap(),
                *lic
            );
        }
        assert_eq!(
            validate_spdx_expression("CC0-1.0 OR Apache-2.0", LicenseCategory::ThirdPartyCode)
                .unwrap(),
            "Apache-2.0"
        );
        assert_eq!(
            validate_spdx_expression(
                "Apache-2.0 WITH LLVM-exception",
                LicenseCategory::ThirdPartyCode
            )
            .unwrap(),
            "Apache-2.0 WITH LLVM-exception"
        );
        assert_eq!(
            validate_spdx_expression("MIT AND BSD-3-Clause", LicenseCategory::ThirdPartyCode)
                .unwrap(),
            "(MIT AND BSD-3-Clause)"
        );
        // Boost BSL-1.0 must pass while Business Source BUSL-1.1 must fail.
        assert!(validate_spdx_expression("BSL-1.0", LicenseCategory::ThirdPartyCode).is_ok());
        assert!(validate_spdx_expression("BUSL-1.1", LicenseCategory::ThirdPartyCode).is_err());
    }

    #[test]
    fn rejects_copyleft_mpl_nc_and_proprietary() {
        let banned = [
            "MPL-2.0",
            "MPL-2.0 AND MIT",
            "GPL-3.0-only",
            "LGPL-2.1-or-later",
            "AGPL-3.0-only",
            "BUSL-1.1",
            "CC-BY-NC-4.0",
            "CC-BY-SA-4.0",
            "CC-BY-ND-4.0",
            "ODbL-1.0",
            "LicenseRef-Proprietary",
            "NOASSERTION",
            "NONE",
            "Public-Domain",
            "",
        ];
        for expr in banned {
            assert!(
                validate_spdx_expression(expr, LicenseCategory::ThirdPartyCode).is_err(),
                "expected code category to reject {expr:?}"
            );
            assert!(
                validate_spdx_expression(expr, LicenseCategory::DatasetAndBaseWeights).is_err(),
                "expected dataset category to reject {expr:?}"
            );
        }
    }

    #[test]
    fn accepts_all_ring2_dataset_licenses_and_pd_provenance() {
        for lic in DATASET_AND_BASE_WEIGHTS_SPDX {
            assert_eq!(
                validate_spdx_expression(lic, LicenseCategory::DatasetAndBaseWeights).unwrap(),
                *lic
            );
        }
        for code in PUBLIC_DOMAIN_PROVENANCE {
            assert!(is_valid_public_domain_provenance(code));
        }
        assert!(!is_valid_public_domain_provenance("public_domain"));
    }
}
