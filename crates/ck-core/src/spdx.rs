// SPDX-License-Identifier: Apache-2.0

//! OL9 Three-Ring SPDX 2.2 boolean expression parser and selected-branch allowlist evaluator.

use std::collections::HashSet;
use std::fmt;

pub const MAX_SPDX_BYTES: usize = 4096;
pub const MAX_SPDX_TOKENS: usize = 256;
pub const MAX_SPDX_DEPTH: usize = 32;

pub const FIRST_PARTY_SPDX: &[&str] = &["Apache-2.0"];
pub const THIRD_PARTY_CODE_SPDX: &[&str] = &[
    "Apache-2.0",
    "MIT",
    "MIT-0",
    "BSD-1-Clause",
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
    "CC0-1.0",
    "Unlicense",
];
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
pub const PUBLIC_DOMAIN_SPDX: &[&str] = &["CC0-1.0", "PDM-1.0", "Unlicense"];
pub const PUBLIC_DOMAIN_PROVENANCE: &[&str] = &[
    "us_gov_work",
    "copyright_expired",
    "cc0_dedication",
    "pdm_1_0",
];
pub const ALLOWED_SPDX_WITH_PAIRS: &[(&str, &str)] = &[("Apache-2.0", "LLVM-exception")];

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

    pub fn from_name(name: &str) -> Result<Self, SpdxError> {
        match name {
            "first_party" => Ok(Self::FirstParty),
            "third_party_code" => Ok(Self::ThirdPartyCode),
            "dataset_and_base_weights" => Ok(Self::DatasetAndBaseWeights),
            _ => Err(SpdxError::new(format!(
                "unknown permissive license category '{name}'"
            ))),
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
    if input.len() > MAX_SPDX_BYTES {
        return Err(SpdxError::new("SPDX expression exceeds byte cap"));
    }
    let (mut tokens, bytes, mut i) = (Vec::new(), input.as_bytes(), 0);
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
            continue;
        }
        if tokens.len() >= MAX_SPDX_TOKENS {
            return Err(SpdxError::new("SPDX expression exceeds token cap"));
        }
        if b == b'(' || b == b')' {
            tokens.push(if b == b'(' {
                Token::LParen
            } else {
                Token::RParen
            });
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len()
            && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'.' | b'+' | b'_'))
        {
            i += 1;
        }
        if i == start {
            return Err(SpdxError::new("unexpected character in SPDX expression"));
        }
        tokens.push(match &input[start..i] {
            "AND" => Token::And,
            "OR" => Token::Or,
            "WITH" => Token::With,
            w => Token::Ident(w.to_string()),
        });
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
    depth: usize,
}

impl Parser {
    fn parse(tokens: Vec<Token>) -> Result<Expr, SpdxError> {
        let mut p = Self {
            tokens,
            pos: 0,
            depth: 0,
        };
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
                    return Err(SpdxError::new("SPDX parenthesis depth exceeded"));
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
    let low = id.to_ascii_lowercase();
    DENIED_EXACT.iter().any(|d| d.eq_ignore_ascii_case(id))
        || DENIED_PREFIXES
            .iter()
            .any(|p| low.starts_with(&p.to_ascii_lowercase()))
}

fn eval_candidates(expr: &Expr, cat: LicenseCategory) -> Vec<(String, HashSet<&str>)> {
    match expr {
        Expr::Simple { license, exception } => {
            if is_hard_denied(license) || !cat.allowlist().contains(&license.as_str()) {
                return Vec::new();
            }
            let mut leaves = HashSet::new();
            leaves.insert(license.as_str());
            if let Some(exc) = exception {
                if cat == LicenseCategory::FirstParty
                    || !ALLOWED_SPDX_WITH_PAIRS.contains(&(license.as_str(), exc.as_str()))
                {
                    return Vec::new();
                }
                vec![(format!("{license} WITH {exc}"), leaves)]
            } else {
                vec![(license.clone(), leaves)]
            }
        }
        Expr::And(l, r) => {
            let (lc, rc) = (eval_candidates(l, cat), eval_candidates(r, cat));
            let mut out = Vec::new();
            'outer: for (ls, ll) in &lc {
                for (rs, rl) in &rc {
                    if out.len() >= 64 {
                        break 'outer;
                    }
                    let mut merged = ll.clone();
                    merged.extend(rl.iter().copied());
                    out.push((format!("({ls} AND {rs})"), merged));
                }
            }
            out
        }
        Expr::Or(l, r) => {
            let mut out = eval_candidates(l, cat);
            out.extend(eval_candidates(r, cat));
            out.truncate(64);
            out
        }
    }
}

pub fn is_valid_public_domain_provenance(code: &str) -> bool {
    PUBLIC_DOMAIN_PROVENANCE.contains(&code)
}

fn provenance_matches(
    leaves: &HashSet<&str>,
    cat: LicenseCategory,
    prov: Option<&str>,
) -> Result<(), &'static str> {
    let pd: Vec<&str> = leaves
        .iter()
        .copied()
        .filter(|l| PUBLIC_DOMAIN_SPDX.contains(l))
        .collect();
    if cat != LicenseCategory::DatasetAndBaseWeights {
        return prov
            .is_none()
            .then_some(())
            .ok_or("provenance only valid for datasets");
    }
    if pd.is_empty() {
        return prov
            .is_none()
            .then_some(())
            .ok_or("provenance supplied for non-PD chosen branch");
    }
    let p = prov.ok_or("public_domain_provenance required for chosen PD branch")?;
    if !is_valid_public_domain_provenance(p) {
        return Err("invalid public_domain_provenance");
    }
    if pd.contains(&"CC0-1.0") && p == "pdm_1_0" {
        return Err("CC0-1.0 is incompatible with pdm_1_0");
    }
    if pd.contains(&"PDM-1.0") && p == "cc0_dedication" {
        return Err("PDM-1.0 is incompatible with cc0_dedication");
    }
    Ok(())
}

pub fn evaluate_spdx_with_leaves(
    expr: &str,
    category: LicenseCategory,
    public_domain_provenance: Option<&str>,
) -> Result<(String, HashSet<String>), SpdxError> {
    if let Some(p) = public_domain_provenance {
        if category != LicenseCategory::DatasetAndBaseWeights
            || !is_valid_public_domain_provenance(p)
        {
            return Err(SpdxError::new(
                "invalid public_domain_provenance or category",
            ));
        }
    }
    let parsed = Parser::parse(tokenize(expr)?)?;
    let candidates = eval_candidates(&parsed, category);
    if candidates.is_empty() {
        return Err(SpdxError::new("no branch satisfied permissive allowlist"));
    }
    let mut last_err = "no branch satisfied provenance rules";
    for (chosen, leaves) in candidates {
        match provenance_matches(&leaves, category, public_domain_provenance) {
            Ok(()) => {
                let owned: HashSet<String> = leaves.into_iter().map(str::to_string).collect();
                return Ok((chosen, owned));
            }
            Err(reason) => last_err = reason,
        }
    }
    Err(SpdxError::new(last_err))
}

pub fn evaluate_spdx(
    expr: &str,
    category: LicenseCategory,
    public_domain_provenance: Option<&str>,
) -> Result<String, SpdxError> {
    evaluate_spdx_with_leaves(expr, category, public_domain_provenance).map(|(c, _)| c)
}

pub fn validate_spdx_expression(
    expr: &str,
    category: LicenseCategory,
) -> Result<String, SpdxError> {
    evaluate_spdx(expr, category, None)
}

fn assert_ast_all_leaves_allowed(
    expr: &Expr,
    cat: LicenseCategory,
    out: &mut HashSet<String>,
) -> Result<(), SpdxError> {
    match expr {
        Expr::Simple { license, exception } => {
            if is_hard_denied(license) {
                return Err(SpdxError::new(format!(
                    "SPDX expression contains hard-denied license leaf '{license}'"
                )));
            }
            if !cat.allowlist().contains(&license.as_str()) {
                return Err(SpdxError::new(format!(
                    "SPDX leaf '{license}' is outside permissive {cat:?} allowlist"
                )));
            }
            if let Some(exc) = exception {
                if cat == LicenseCategory::FirstParty
                    || !ALLOWED_SPDX_WITH_PAIRS.contains(&(license.as_str(), exc.as_str()))
                {
                    return Err(SpdxError::new(format!(
                        "SPDX WITH pair '{license} WITH {exc}' is not allowed for {cat:?}"
                    )));
                }
            }
            out.insert(license.clone());
            Ok(())
        }
        Expr::And(l, r) | Expr::Or(l, r) => {
            assert_ast_all_leaves_allowed(l, cat, out)?;
            assert_ast_all_leaves_allowed(r, cat, out)
        }
    }
}

pub fn evaluate_spdx_no_denied_leaves_with_provenance(
    expr: &str,
    category: LicenseCategory,
    public_domain_provenance: Option<&str>,
) -> Result<(String, HashSet<String>), SpdxError> {
    let parsed = Parser::parse(tokenize(expr)?)?;
    let mut leaves = HashSet::new();
    assert_ast_all_leaves_allowed(&parsed, category, &mut leaves)?;
    let (chosen, _) = evaluate_spdx_with_leaves(expr, category, public_domain_provenance)?;
    Ok((chosen, leaves))
}

pub fn evaluate_spdx_no_denied_leaves(
    expr: &str,
    category: LicenseCategory,
) -> Result<(String, HashSet<String>), SpdxError> {
    evaluate_spdx_no_denied_leaves_with_provenance(expr, category, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlists_selected_branch_and_bounds() {
        let (ds, tp) = (
            LicenseCategory::DatasetAndBaseWeights,
            LicenseCategory::ThirdPartyCode,
        );
        assert_eq!(
            (
                FIRST_PARTY_SPDX.len(),
                THIRD_PARTY_CODE_SPDX.len(),
                DATASET_AND_BASE_WEIGHTS_SPDX.len(),
                PUBLIC_DOMAIN_PROVENANCE.len()
            ),
            (1, 16, 12, 4)
        );
        assert_eq!(evaluate_spdx("CC0-1.0", tp, None).unwrap(), "CC0-1.0");
        assert_eq!(evaluate_spdx("Unlicense", tp, None).unwrap(), "Unlicense");
        assert_eq!(evaluate_spdx("MIT-0", tp, None).unwrap(), "MIT-0");
        assert_eq!(
            evaluate_spdx("BSD-1-Clause", tp, None).unwrap(),
            "BSD-1-Clause"
        );
        assert!(evaluate_spdx(
            "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
            tp,
            None
        )
        .is_ok());
        assert!(evaluate_spdx_no_denied_leaves(
            "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
            tp
        )
        .is_ok());
        assert!(evaluate_spdx_no_denied_leaves("CC0-1.0 OR MIT-0 OR Apache-2.0", tp).is_ok());
        assert!(evaluate_spdx_no_denied_leaves("MIT OR Apache-2.0 OR BSD-1-Clause", tp).is_ok());
        assert!(evaluate_spdx_no_denied_leaves(
            "CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception",
            tp
        )
        .is_ok());
        let fp = LicenseCategory::FirstParty;
        for (bad_nd, cat) in [
            ("BSD-3-Clause OR MPL-2.0", tp),
            ("MPL-2.0", tp),
            ("MIT OR GPL-3.0-only", tp),
            ("MIT OR MPL-2.0", tp),
            ("MIT OR CC-BY-4.0", tp),
            ("MIT OR DocumentRef-Evil", tp),
            ("MIT OR Apache-2.0+", tp),
            ("MIT OR Apache-2.0 WITH LicenseRef-Evil", tp),
            ("MIT OR Apache-2.0 WITH GPL-3.0-only", tp),
            ("MIT OR CC0-1.0 WITH LLVM-exception", tp),
            ("CC0-1.0 OR AGPL-3.0-only", tp),
            ("CC0-1.0 OR Apache-2.0", fp),
            ("Unlicense OR Apache-2.0", fp),
            ("Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil", fp),
            ("Apache-2.0 WITH LLVM-exception", fp),
            ("MIT OR GPL-3.0-only", ds),
            ("MIT OR MPL-2.0", ds),
            ("MIT OR Apache-2.0 WITH LicenseRef-Evil", ds),
            ("CC0-1.0 OR AGPL-3.0-only", ds),
        ] {
            assert!(
                evaluate_spdx_no_denied_leaves(bad_nd, cat).is_err(),
                "expected strict reject for '{bad_nd}' in {cat:?}"
            );
        }
        assert_eq!(evaluate_spdx("MIT OR CC0-1.0", ds, None).unwrap(), "MIT");
        assert_eq!(evaluate_spdx("CC0-1.0 OR MIT", ds, None).unwrap(), "MIT");
        assert_eq!(
            evaluate_spdx("GPL-3.0-only OR CC0-1.0", ds, Some("cc0_dedication")).unwrap(),
            "CC0-1.0"
        );
        assert!(evaluate_spdx("Apache-2.0 WITH LLVM-exception", tp, None).is_ok());
        for (expr, cat, prov) in [
            ("GPL-3.0-only OR CC0-1.0", ds, None),
            ("CC0-1.0", ds, Some("pdm_1_0")),
            ("PDM-1.0", ds, Some("cc0_dedication")),
            ("CC0-1.0", tp, Some("cc0_dedication")),
            ("CC0-1.0 WITH LLVM-exception", ds, Some("cc0_dedication")),
            ("MIT\u{00a0}OR\u{00a0}GPL-3.0-only", tp, None),
            ("BSD-3-Clause AND MPL-2.0", tp, None),
        ] {
            assert!(evaluate_spdx(expr, cat, prov).is_err());
        }
        assert!(evaluate_spdx(
            &format!("{}MIT{}", "(".repeat(33), ")".repeat(33)),
            tp,
            None
        )
        .is_err());
    }

    #[test]
    fn provenance_and_denylist_parity() {
        let (ds, tp) = (
            LicenseCategory::DatasetAndBaseWeights,
            LicenseCategory::ThirdPartyCode,
        );
        for expr in ["CC0-1.0", "CC0-1.0 AND MIT", "Unlicense AND MIT"] {
            assert!(evaluate_spdx(expr, ds, None).is_err());
            assert!(evaluate_spdx(expr, ds, Some("cc0_dedication")).is_ok());
        }
        assert!(evaluate_spdx("PDM-1.0 AND Apache-2.0", ds, Some("pdm_1_0")).is_ok());
        assert!(evaluate_spdx("Apache-2.0", ds, Some("cc0_dedication")).is_err());
        for bad in [
            "MPL-2.0",
            "GPL-3.0-only",
            "LGPL-2.1-or-later",
            "AGPL-3.0-only",
            "BUSL-1.1",
            "CC-BY-NC-4.0",
            "ODbL-1.0",
            "LicenseRef-X",
            "NOASSERTION",
            "NONE",
            "Public-Domain",
            "",
        ] {
            assert!(evaluate_spdx(bad, tp, None).is_err());
        }
    }
}
