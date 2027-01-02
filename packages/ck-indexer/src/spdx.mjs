// SPDX-License-Identifier: Apache-2.0
// OL9 Three-Ring SPDX 2.2 boolean expression evaluator & semantic record license/attestation checks.

export const MAX_SPDX_BYTES = 4096, MAX_SPDX_TOKENS = 256, MAX_SPDX_DEPTH = 32;
export const FIRST_PARTY_SPDX = Object.freeze(["Apache-2.0"]);
export const THIRD_PARTY_CODE_SPDX = Object.freeze([
  "Apache-2.0", "MIT", "MIT-0", "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
  "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
  "CC0-1.0", "Unlicense",
]);
export const DATASET_AND_BASE_WEIGHTS_SPDX = Object.freeze([
  "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Unlicense",
  "CC0-1.0", "PDM-1.0", "CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0", "CDLA-Permissive-2.0",
]);
export const PUBLIC_DOMAIN_SPDX = new Set(["CC0-1.0", "PDM-1.0", "Unlicense"]);
export const PUBLIC_DOMAIN_PROVENANCE = new Set(["us_gov_work", "copyright_expired", "cc0_dedication", "pdm_1_0"]);

const ALLOWED_WITH = new Set(["Apache-2.0|LLVM-exception"]);
const DENIED_PREFIXES = [
  "mpl-", "gpl-", "lgpl-", "agpl-", "sspl-", "epl-", "cddl-", "busl-",
  "cc-by-nc-", "cc-by-sa-", "cc-by-nd-", "odbl-", "gfdl-", "openrail",
  "rail-", "llama-", "gemma-", "meta-", "licenseref-",
];
const DENIED_EXACT = new Set(["unlicensed", "proprietary", "noassertion", "none", "public-domain"]);
const ALLOWLISTS = {
  first_party: new Set(FIRST_PARTY_SPDX),
  third_party_code: new Set(THIRD_PARTY_CODE_SPDX),
  dataset_and_base_weights: new Set(DATASET_AND_BASE_WEIGHTS_SPDX),
};

export class SpdxError extends Error {
  constructor(message) { super(message); this.name = "SpdxError"; }
}
const assertX = (ok, msg) => { if (!ok) throw new SpdxError(msg); };

function tokenize(input) {
  assertX(typeof input === "string" && Buffer.byteLength(input, "utf8") <= MAX_SPDX_BYTES, "SPDX expression missing or exceeds byte cap");
  const tokens = [];
  let i = 0;
  while (i < input.length) {
    const ch = input.charCodeAt(i);
    if (ch === 32 || ch === 9 || ch === 10 || ch === 13) { i++; continue; }
    assertX(tokens.length < MAX_SPDX_TOKENS, "SPDX token cap exceeded");
    if (ch === 40 || ch === 41) { tokens.push({ t: ch === 40 ? "(" : ")" }); i++; continue; }
    const start = i;
    while (i < input.length) {
      const c = input.charCodeAt(i);
      if (!((c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 45 || c === 46 || c === 43 || c === 95)) break;
      i++;
    }
    assertX(i > start, "unexpected character in SPDX expression");
    const w = input.slice(start, i);
    tokens.push(w === "AND" || w === "OR" || w === "WITH" ? { t: w } : { t: "ID", v: w });
  }
  assertX(tokens.length > 0, "empty SPDX expression");
  return tokens;
}

function parseSpdx(tokens) {
  let pos = 0, depth = 0;
  const peek = () => tokens[pos];
  const parseOr = () => { let l = parseAnd(); while (peek()?.t === "OR") { pos++; l = { k: "OR", l, r: parseAnd() }; } return l; };
  const parseAnd = () => { let l = parsePrimary(); while (peek()?.t === "AND") { pos++; l = { k: "AND", l, r: parsePrimary() }; } return l; };
  function parsePrimary() {
    const tok = peek();
    if (tok?.t === "(") {
      assertX(++depth <= MAX_SPDX_DEPTH, "SPDX parenthesis depth exceeded");
      pos++; const inner = parseOr();
      assertX(peek()?.t === ")", "unclosed '(' in SPDX expression");
      pos++; depth--; return inner;
    }
    assertX(tok?.t === "ID", "expected SPDX identifier or '('");
    pos++;
    let exception = null;
    if (peek()?.t === "WITH") { pos++; assertX(peek()?.t === "ID", "expected exception after WITH"); exception = peek().v; pos++; }
    return { k: "SIMPLE", license: tok.v, exception };
  }
  const ast = parseOr();
  assertX(pos === tokens.length, "trailing tokens in SPDX expression");
  return ast;
}

const isDenied = (id) => { const low = id.toLowerCase(); return DENIED_EXACT.has(low) || DENIED_PREFIXES.some((p) => low.startsWith(p)); };

function evalCandidates(node, allowset, category) {
  if (node.k === "SIMPLE") {
    if (isDenied(node.license) || !allowset.has(node.license)) return [];
    const leaves = new Set([node.license]);
    if (node.exception !== null) {
      if (category === "first_party" || !ALLOWED_WITH.has(`${node.license}|${node.exception}`)) return [];
      return [[`${node.license} WITH ${node.exception}`, leaves]];
    }
    return [[node.license, leaves]];
  }
  if (node.k === "AND") {
    const lc = evalCandidates(node.l, allowset, category);
    const rc = evalCandidates(node.r, allowset, category);
    const out = [];
    outer: for (const [ls, ll] of lc) {
      for (const [rs, rl] of rc) {
        if (out.length >= 64) break outer;
        out.push([`(${ls} AND ${rs})`, new Set([...ll, ...rl])]);
      }
    }
    return out;
  }
  return [...evalCandidates(node.l, allowset, category), ...evalCandidates(node.r, allowset, category)].slice(0, 64);
}

function assertAstAllLeavesAllowed(node, allowset, category, out) {
  if (node.k === "SIMPLE") {
    assertX(!isDenied(node.license), `SPDX expression contains hard-denied license leaf '${node.license}'`);
    assertX(allowset.has(node.license), `SPDX leaf '${node.license}' is outside permissive ${category} allowlist`);
    if (node.exception !== null) {
      assertX(
        category !== "first_party" && ALLOWED_WITH.has(`${node.license}|${node.exception}`),
        `SPDX WITH pair '${node.license} WITH ${node.exception}' is not allowed for ${category}`,
      );
    }
    out.add(node.license);
    return;
  }
  assertAstAllLeavesAllowed(node.l, allowset, category, out);
  assertAstAllLeavesAllowed(node.r, allowset, category, out);
}

function checkProvenance(leaves, category, prov) {
  const pd = [...leaves].filter((l) => PUBLIC_DOMAIN_SPDX.has(l));
  if (category !== "dataset_and_base_weights") return prov == null ? null : "provenance only valid for datasets";
  if (pd.length === 0) return prov == null ? null : "provenance supplied for non-PD chosen branch";
  if (prov == null) return "public_domain_provenance required for PD branch";
  if (!PUBLIC_DOMAIN_PROVENANCE.has(prov)) return "invalid public_domain_provenance";
  if (pd.includes("CC0-1.0") && prov === "pdm_1_0") return "CC0-1.0 incompatible with pdm_1_0";
  if (pd.includes("PDM-1.0") && prov === "cc0_dedication") return "PDM-1.0 incompatible with cc0_dedication";
  return null;
}

export function evaluateSpdxWithLeaves(expr, category = "third_party_code", publicDomainProvenance = null) {
  const allowset = ALLOWLISTS[category];
  assertX(Boolean(allowset), `unknown permissive license category '${category}'`);
  if (publicDomainProvenance != null) {
    assertX(category === "dataset_and_base_weights" && PUBLIC_DOMAIN_PROVENANCE.has(publicDomainProvenance), "invalid public_domain_provenance or category");
  }
  const cands = evalCandidates(parseSpdx(tokenize(expr)), allowset, category);
  assertX(cands.length > 0, "no branch satisfied permissive allowlist");
  let lastErr = "no branch satisfied provenance rules";
  for (const [chosen, leaves] of cands) {
    const err = checkProvenance(leaves, category, publicDomainProvenance);
    if (err === null) return { chosen, leaves };
    lastErr = err;
  }
  throw new SpdxError(lastErr);
}

export function evaluateSpdxNoDeniedLeaves(expr, category = "third_party_code", publicDomainProvenance = null) {
  const allowset = ALLOWLISTS[category];
  assertX(Boolean(allowset), `unknown permissive license category '${category}'`);
  if (publicDomainProvenance != null) {
    assertX(category === "dataset_and_base_weights" && PUBLIC_DOMAIN_PROVENANCE.has(publicDomainProvenance), "invalid public_domain_provenance or category");
  }
  const ast = parseSpdx(tokenize(expr));
  const leaves = new Set();
  assertAstAllLeavesAllowed(ast, allowset, category, leaves);
  const { chosen } = evaluateSpdxWithLeaves(expr, category, publicDomainProvenance);
  return { chosen, leaves };
}

export function evaluateSpdx(expr, category = "third_party_code", publicDomainProvenance = null) {
  return evaluateSpdxWithLeaves(expr, category, publicDomainProvenance).chosen;
}

const evalDsSummary = (expr) => {
  try { return evaluateSpdxNoDeniedLeaves(expr, "dataset_and_base_weights", null).chosen; }
  catch { return evaluateSpdxNoDeniedLeaves(expr, "dataset_and_base_weights", "us_gov_work").chosen; }
};
export function evaluateCatalogLicense(expr) { assertX(typeof expr === "string", "catalog_license must be a string"); return evalDsSummary(expr); }
const checkList = (arr, label, fn) => { assertX(Array.isArray(arr) && arr.length > 0, `missing or empty SPDX list '${label}'`); for (const x of arr) fn(x); };

function checkClosure(cl) {
  assertX(cl && typeof cl === "object" && !Array.isArray(cl), "missing transitive_license_closure");
  evaluateSpdxNoDeniedLeaves(cl.first_party_spdx, "first_party", null);
  checkList(cl.third_party_code_spdx_set, "third_party_code_spdx_set", (x) => evaluateSpdxNoDeniedLeaves(x, "third_party_code", null));
  checkList(cl.dataset_and_base_weights_spdx_set, "dataset_and_base_weights_spdx_set", evalDsSummary);
}

function validateAttestationSemantics(rec) {
  const checks = rec.checks, ct = checks?.continuation_test;
  assertX(checks && typeof checks === "object" && !Array.isArray(checks), "ReproductionAttestation missing checks");
  assertX(ct && typeof ct === "object" && !Array.isArray(ct), "ReproductionAttestation missing continuation_test");
  assertX(!(ct.passed === true && ct.executed !== true), "ReproductionAttestation continuation_test cannot pass when executed is false");
  if (rec.verdict === "pass") {
    assertX(Array.isArray(rec.failure_reasons) && rec.failure_reasons.length === 0, "passing ReproductionAttestation must have empty failure_reasons");
    for (const k of ["publisher_authorized", "spdx_transitive_clean", "sbom_verified", "zero_pickle_verified", "bundle_hashes_verified", "state_roles_complete"]) {
      assertX(checks[k] === true, `passing ReproductionAttestation requires checks.${k} === true`);
    }
    const locs = Array.isArray(checks.locators_verified) ? checks.locators_verified : [];
    const has = (sch) => locs.some((l) => l?.scheme === sch && l?.reachable === true && Number.isInteger(l?.bytes_verified) && l.bytes_verified >= 1);
    assertX(has("btih-v2") && has("https"), "passing ReproductionAttestation requires reachable btih-v2 and https locators");
    assertX(ct.executed === true && ct.passed === true && Number.isInteger(ct.resumed_steps) && ct.resumed_steps >= 1, "passing ReproductionAttestation requires executed passing continuation_test");
    if (ct.test_profile === "launch_gate") assertX(ct.resumed_steps >= 20, "launch_gate ReproductionAttestation requires resumed_steps >= 20");
  } else if (rec.verdict === "warn" || rec.verdict === "hard_fail") {
    assertX(Array.isArray(rec.failure_reasons) && rec.failure_reasons.length > 0, `${rec.verdict} ReproductionAttestation requires non-empty failure_reasons`);
  } else throw new SpdxError(`invalid ReproductionAttestation verdict '${rec.verdict}'`);
}

export function validateRecordSpdx(rec) {
  assertX(rec && typeof rec === "object" && !Array.isArray(rec), "record must be an object");
  switch (rec.schema_version) {
    case "common-knowledge.project.v1": {
      evaluateSpdxNoDeniedLeaves(rec.code_repository?.first_party_license_spdx, "first_party", null);
      const pol = rec.license_policy;
      assertX(pol && typeof pol === "object" && !Array.isArray(pol), "ProjectRecord missing license_policy");
      assertX(pol.allow_non_commercial === false && pol.allow_pickle === false && pol.ring3_accel_plugin_isolated === true, "ProjectRecord license_policy violates permissive boolean gates");
      evaluateSpdxNoDeniedLeaves(pol.first_party_code_and_weights_spdx, "first_party", null);
      checkList(pol.third_party_code_spdx, "license_policy.third_party_code_spdx", (x) => evaluateSpdxNoDeniedLeaves(x, "third_party_code", null));
      checkList(pol.dataset_and_base_weights_spdx, "license_policy.dataset_and_base_weights_spdx", evalDsSummary);
      return;
    }
    case "common-knowledge.experiment.v1":
      evaluateSpdxNoDeniedLeaves(rec.license_spdx, "first_party", null);
      evaluateSpdxNoDeniedLeaves(rec.code_pin?.first_party_license_spdx, "first_party", null);
      evalDsSummary(rec.model_architecture?.base_model_license_spdx);
      return;
    case "common-knowledge.dataset.v1":
      assertX(rec.allow_non_commercial === false, "DatasetManifest allow_non_commercial must be false");
      evalDsSummary(rec.aggregate_license_spdx);
      evalDsSummary(rec.tokenizer?.license_spdx);
      assertX(Array.isArray(rec.shards) && rec.shards.length > 0, "DatasetManifest shards must be non-empty");
      for (const sh of rec.shards) {
        const pv = sh?.provenance;
        assertX(pv && typeof pv === "object", "DatasetManifest shard missing provenance");
        const expr = pv.license_expression ?? null;
        const leaves = pv.license_spdx_leaves ?? null;
        const pd = pv.public_domain_provenance ?? null;
        if (expr != null || leaves != null) {
          assertX(typeof expr === "string" && Array.isArray(leaves) && leaves.length > 0 && leaves.every((x) => typeof x === "string"), "DatasetManifest shard requires both license_expression and non-empty string license_spdx_leaves");
          for (let i = 1; i < leaves.length; i++) assertX(leaves[i - 1] < leaves[i], "DatasetManifest shard license_spdx_leaves must be strictly sorted with no duplicates");
          assertX(expr === leaves.join(" AND ") && leaves.includes(pv.license_spdx), "DatasetManifest shard license_expression must equal canonical sorted AND join of license_spdx_leaves containing license_spdx");
          const { leaves: parsed } = evaluateSpdxNoDeniedLeaves(expr, "dataset_and_base_weights", pd);
          assertX(parsed.size === leaves.length && leaves.every((x) => parsed.has(x)), "DatasetManifest shard license_spdx_leaves inconsistent with parsed expression");
          const needsAttr = leaves.some((x) => x === "CC-BY-3.0" || x === "CC-BY-4.0" || x === "ODC-By-1.0");
          const needsPd = leaves.some((x) => PUBLIC_DOMAIN_SPDX.has(x));
          if (needsAttr) assertX(typeof pv.attribution_file_path === "string" && typeof pv.copyright_notice === "string", "DatasetManifest conjunctive attribution shard missing attribution fields");
          if (needsPd) assertX(pd != null, "DatasetManifest conjunctive PD shard missing public_domain_provenance");
        } else {
          evaluateSpdxNoDeniedLeaves(pv.license_spdx, "dataset_and_base_weights", pd);
        }
      }
      return;
    case "common-knowledge.checkpoint.v1":
      evaluateSpdxNoDeniedLeaves(rec.license_spdx, "first_party", null);
      checkClosure(rec.transitive_license_closure);
      assertX(Array.isArray(rec.files) && rec.files.length > 0, "CheckpointManifest files must be non-empty");
      for (const f of rec.files) evalDsSummary(f?.license_spdx);
      return;
    case "common-knowledge.release.v1":
      evaluateSpdxNoDeniedLeaves(rec.license_spdx, "first_party", null);
      assertX(Array.isArray(rec.artifacts) && rec.artifacts.length > 0, "ReleaseRecord artifacts must be non-empty");
      for (const a of rec.artifacts) evalDsSummary(a?.license_spdx);
      if (rec.transitive_license_closure != null) checkClosure(rec.transitive_license_closure);
      return;
    case "common-knowledge.contribution.v1":
    case "common-knowledge.fork.v1":
      evaluateSpdxNoDeniedLeaves(rec.license_spdx, "first_party", null);
      return;
    case "common-knowledge.attestation.v1":
      validateAttestationSemantics(rec);
      return;
    case "common-knowledge.key-rotation.v1.1":
    case "common-knowledge.key-delegation.v1.1":
      return;
    default: throw new SpdxError(`unsupported schema_version '${rec.schema_version}' for permissive SPDX check`);
  }
}
