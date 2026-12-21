// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SITE_ROOT = process.env.CK_SPDX_SITE_ROOT ? path.resolve(process.env.CK_SPDX_SITE_ROOT) : DEFAULT_SITE_ROOT;
const REPO_ROOT = process.env.CK_SPDX_REPO_ROOT ? path.resolve(process.env.CK_SPDX_REPO_ROOT) : path.resolve(DEFAULT_SITE_ROOT, "..", "..");

// Strict OL9 third_party_code_spdx 12-item allowlist.
const ALLOWLIST = new Set([
  "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
  "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
]);
const FIRST_PARTY_EXT = new Set([".ts", ".tsx", ".mjs", ".js", ".css", ".html"]);
const SKIP_DIRS = new Set(["node_modules", "dist", "test-results", "playwright-report"]);
const NON_REG_RE = /(?:\bfile:|\blink:|\bworkspace:|\bportal:|\bpatch:|\bgit\+|\bgit:|\bgithub:|\bgitlab:|\bbitbucket:|\bhttps?:|\.(?:tgz|tar\.gz|tar)\b|\btarball\s*:|\bdirectory\s*:|\bcommit\s*:)/i;
const PKG_LINE_RE = /^\s{2}(?![\s#])(.+?):\s*(?:\{\}\s*)?$/;
const REG_KEY_RE = /^\/?(@?[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)?)[@/]([0-9][A-Za-z0-9.+_-]*)(?:\(.*\))?$/;

function tokenizeSpdx(expr) {
  const tokens = [];
  const regex = /\(|\)|\bAND\b|\bOR\b|\bWITH\b|[A-Za-z0-9.+-]+/g;
  let last = 0;
  let match;
  while ((match = regex.exec(expr)) !== null) {
    if (expr.slice(last, match.index).trim()) throw new Error(`Invalid SPDX token in "${expr}"`);
    tokens.push(match[0]);
    last = regex.lastIndex;
  }
  if (expr.slice(last).trim()) throw new Error(`Trailing SPDX text in "${expr}"`);
  return tokens;
}

function isSpdxExpressionAllowed(rawExpr) {
  if (typeof rawExpr !== "string" || !rawExpr.trim()) {
    return { allowed: false, reason: "missing or empty license field" };
  }
  let tokens;
  try {
    tokens = tokenizeSpdx(rawExpr.trim());
  } catch (err) {
    return { allowed: false, reason: err.message };
  }
  if (!tokens.length) return { allowed: false, reason: "empty SPDX expression" };

  let i = 0;
  // Require every operand in compound OR/AND expressions to belong to the OL9 allowlist.
  const parseOr = () => {
    let val = parseAnd();
    while (tokens[i] === "OR") { i += 1; const rhs = parseAnd(); val = val && rhs; }
    return val;
  };
  const parseAnd = () => {
    let val = parsePrimary();
    while (tokens[i] === "AND") { i += 1; const rhs = parsePrimary(); val = val && rhs; }
    return val;
  };
  const parsePrimary = () => {
    const tok = tokens[i];
    if (!tok || tok === "AND" || tok === "OR" || tok === "WITH" || tok === ")") {
      throw new Error(`Malformed SPDX expression "${rawExpr}"`);
    }
    if (tok === "(") {
      i += 1;
      const val = parseOr();
      if (tokens[i] !== ")") throw new Error(`Unclosed "(" in "${rawExpr}"`);
      i += 1;
      return val;
    }
    i += 1;
    if (tokens[i] === "WITH") {
      i += 1;
      const exc = tokens[i++];
      if (!exc) throw new Error(`Missing exception after WITH in "${rawExpr}"`);
      return ALLOWLIST.has(`${tok} WITH ${exc}`);
    }
    return ALLOWLIST.has(tok);
  };

  try {
    const ok = parseOr();
    if (i !== tokens.length) return { allowed: false, reason: `unparsed tokens in "${rawExpr}"` };
    return ok ? { allowed: true } : { allowed: false, reason: `"${rawExpr}" is outside the OL9 allowlist` };
  } catch (err) {
    return { allowed: false, reason: err.message };
  }
}

function readLicenseField(pkg) {
  if (typeof pkg.license === "string") return pkg.license;
  if (pkg.license && typeof pkg.license.type === "string") return pkg.license.type;
  if (Array.isArray(pkg.licenses) && pkg.licenses.length) {
    return pkg.licenses.map((e) => (typeof e === "string" ? e : e?.type ?? "")).filter(Boolean).join(" AND ");
  }
  return "";
}

function collectInstalledPackages() {
  const installed = new Map();
  const failures = [];
  const scanNodeModules = (nmDir) => {
    for (const entry of fs.readdirSync(nmDir, { withFileTypes: true })) {
      if (entry.name.startsWith(".")) continue;
      const full = path.join(nmDir, entry.name);
      if (entry.isSymbolicLink() || !entry.isDirectory()) continue;
      if (entry.name.startsWith("@")) { scanNodeModules(full); continue; }
      const pkgFile = path.join(full, "package.json");
      if (fs.existsSync(pkgFile) && !fs.lstatSync(pkgFile).isSymbolicLink()) {
        const pkg = JSON.parse(fs.readFileSync(pkgFile, "utf8"));
        const key = `${pkg.name ?? entry.name}@${pkg.version ?? "unknown"}`;
        if (!installed.has(key)) {
          const lic = readLicenseField(pkg);
          installed.set(key, lic);
          const verdict = isSpdxExpressionAllowed(lic);
          if (!verdict.allowed) failures.push(`installed:${key}: ${verdict.reason}`);
        }
      }
      const nested = path.join(full, "node_modules");
      if (fs.existsSync(nested) && !fs.lstatSync(nested).isSymbolicLink()) scanNodeModules(nested);
    }
  };

  const pnpmStore = path.join(REPO_ROOT, "node_modules", ".pnpm");
  if (fs.existsSync(pnpmStore)) {
    for (const entry of fs.readdirSync(pnpmStore, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.isSymbolicLink()) continue;
      const innerNm = path.join(pnpmStore, entry.name, "node_modules");
      if (fs.existsSync(innerNm) && !fs.lstatSync(innerNm).isSymbolicLink()) scanNodeModules(innerNm);
    }
  }
  for (const dir of [path.join(REPO_ROOT, "node_modules"), path.join(SITE_ROOT, "node_modules")]) {
    if (fs.existsSync(dir)) scanNodeModules(dir);
  }
  if (!installed.size) failures.push("Missing node_modules (run pnpm install first)");
  return { installed, failures };
}

function auditLockfile(installed) {
  const lockPath = path.join(REPO_ROOT, "pnpm-lock.yaml");
  const crossPath = path.join(SITE_ROOT, "cross-os-optional-spdx.json");
  if (!fs.existsSync(lockPath)) return { checked: 0, failures: ["Missing root pnpm-lock.yaml"] };
  if (!fs.existsSync(crossPath)) return { checked: 0, failures: ["Missing apps/site/cross-os-optional-spdx.json"] };

  const crossMap = JSON.parse(fs.readFileSync(crossPath, "utf8")).packages ?? {};
  const lines = fs.readFileSync(lockPath, "utf8").split("\n");
  const failures = [];
  const pkgs = new Map();
  let section = "";
  let curKey = null;

  lines.forEach((line, idx) => {
    const ln = idx + 1;
    if (/^[A-Za-z]/.test(line)) {
      curKey = null;
      section = line.startsWith("packages:") ? "packages" : line.startsWith("importers:") ? "importers" : line.startsWith("snapshots:") ? "snapshots" : "";
    } else if (section === "importers") {
      if (NON_REG_RE.test(line)) failures.push(`pnpm-lock.yaml:${ln}: non-registry source disallowed`);
    } else if (section === "packages") {
      const mAny = PKG_LINE_RE.exec(line);
      if (mAny) {
        const rawKey = mAny[1].trim().replace(/^['"]|['"]$/g, "");
        if (NON_REG_RE.test(rawKey)) {
          failures.push(`pnpm-lock.yaml:${ln}: non-registry package key "${rawKey}"`);
          curKey = null;
        } else {
          const mReg = REG_KEY_RE.exec(rawKey);
          if (!mReg) {
            failures.push(`pnpm-lock.yaml:${ln}: malformed or non-registry key "${rawKey}"`);
            curKey = null;
          } else {
            curKey = `${mReg[1]}@${mReg[2]}`;
            pkgs.set(curKey, { integrity: "" });
          }
        }
      } else if (curKey) {
        if (NON_REG_RE.test(line)) failures.push(`pnpm-lock.yaml:${ln}: non-registry resolution for ${curKey}`);
        const im = /integrity:\s*['"]?(sha(?:256|512)-[A-Za-z0-9+/=]+)['"]?/.exec(line);
        if (im) pkgs.get(curKey).integrity = im[1];
      } else if (NON_REG_RE.test(line)) {
        failures.push(`pnpm-lock.yaml:${ln}: non-registry resolution disallowed`);
      }
    } else if (section === "snapshots") {
      const mAny = PKG_LINE_RE.exec(line);
      if (mAny) {
        const rawKey = mAny[1].trim().replace(/^['"]|['"]$/g, "");
        if (NON_REG_RE.test(rawKey)) {
          failures.push(`pnpm-lock.yaml:${ln}: non-registry snapshot key "${rawKey}"`);
        } else if (!REG_KEY_RE.test(rawKey)) {
          failures.push(`pnpm-lock.yaml:${ln}: malformed or non-registry snapshot key "${rawKey}"`);
        }
      } else if (NON_REG_RE.test(line)) {
        failures.push(`pnpm-lock.yaml:${ln}: non-registry specifier disallowed in snapshots`);
      }
    }
  });

  for (const [key, meta] of pkgs.entries()) {
    if (!meta.integrity) {
      failures.push(`pnpm-lock.yaml:${key}: missing sha256/sha512 resolution.integrity`);
      continue;
    }
    if (installed.has(key)) continue;
    const cov = crossMap[key];
    if (!cov) {
      failures.push(`pnpm-lock.yaml:${key}: uninstalled package missing from apps/site/cross-os-optional-spdx.json`);
      continue;
    }
    if (cov.integrity !== meta.integrity) {
      failures.push(`pnpm-lock.yaml:${key}: integrity mismatch against cross-os-optional-spdx.json`);
      continue;
    }
    const verdict = isSpdxExpressionAllowed(cov.spdx);
    if (!verdict.allowed) failures.push(`cross-os-optional-spdx.json:${key}: ${verdict.reason}`);
  }
  return { checked: pkgs.size, failures };
}

function auditFirstParty() {
  const failures = [];
  let checked = 0;
  const pkg = JSON.parse(fs.readFileSync(path.join(SITE_ROOT, "package.json"), "utf8"));
  if (pkg.license !== "Apache-2.0") failures.push('apps/site/package.json must declare "license": "Apache-2.0"');
  const licPath = path.join(SITE_ROOT, "LICENSE");
  if (!fs.existsSync(licPath) || !fs.readFileSync(licPath, "utf8").includes("Apache License")) {
    failures.push("apps/site/LICENSE must contain Apache-2.0 text");
  }
  const walk = (dir) => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      if (SKIP_DIRS.has(entry.name) || entry.name.startsWith(".")) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) { walk(full); continue; }
      if (!FIRST_PARTY_EXT.has(path.extname(entry.name))) continue;
      checked += 1;
      const head = fs.readFileSync(full, "utf8").split("\n").slice(0, 4).join("\n");
      if (!head.includes("SPDX-License-Identifier: Apache-2.0")) {
        failures.push(`first-party:${path.relative(SITE_ROOT, full)}: missing SPDX-License-Identifier: Apache-2.0`);
      }
    }
  };
  walk(SITE_ROOT);
  return { checked, failures };
}

function runSelfTest() {
  const allowed = [
    "Apache-2.0", "MIT", "(MIT OR Apache-2.0)", "(BSD-2-Clause OR MIT OR Apache-2.0)",
    "(BSD-3-Clause AND MIT)", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
    "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
  ];
  const rejected = [
    "MPL-2.0", "(MPL-2.0 AND MIT)", "(MPL-2.0 OR MIT)", "GPL-3.0-only",
    "(GPL-3.0-only OR MIT)", "LGPL-2.1-only", "(LGPL-2.1-only OR Apache-2.0)",
    "AGPL-3.0-only", "BUSL-1.1", "CC-BY-NC-4.0", "CC-BY-4.0",
    "Apache-2.0 WITH LLVM-exception", "Unlicense", "UNLICENSED", "SEE LICENSE IN LICENSE.md", "",
  ];
  for (const expr of allowed) {
    if (!isSpdxExpressionAllowed(expr).allowed) throw new Error(`Expected allow for "${expr}"`);
  }
  for (const expr of rejected) {
    if (isSpdxExpressionAllowed(expr).allowed) throw new Error(`Expected reject for "${expr}"`);
  }
  const badSpecs = [
    "file:../evil", "link:../evil", "workspace:*", "portal:../p", "patch:pkg@1.0.0",
    "git+https://x/y.git", "git://x/y.git", "github:a/b", "gitlab:a/b", "bitbucket:a/b",
    "http://x/y", "https://x/y.tgz", "foo.tgz", "foo.tar.gz", "foo.tar",
  ];
  for (const bad of badSpecs) {
    if (!NON_REG_RE.test(bad)) throw new Error(`Expected non-registry guard to reject "${bad}"`);
  }
  console.log(`OL9 SPDX Self-Test PASSED: verified ${allowed.length} allowed, ${rejected.length} rejected, and ${badSpecs.length} non-registry rejections.`);
}

if (process.argv.includes("--self-test")) runSelfTest();

const fp = auditFirstParty();
const { installed, failures: instFails } = collectInstalledPackages();
const lf = auditLockfile(installed);
const violations = [...fp.failures, ...instFails, ...lf.failures];

console.log(`OL9 SPDX Gate: checked ${fp.checked} first-party files, ${lf.checked} lockfile entries, and ${installed.size} installed npm packages.`);
if (violations.length) {
  console.error(`OL9 SPDX Gate FAILED (${violations.length} violations):`);
  for (const v of violations) console.error(`  - ${v}`);
  process.exit(1);
}
console.log(`OL9 SPDX Gate PASSED: 100% Ring 1 Apache-2.0 and Ring 2 OL9 allowlist (${ALLOWLIST.size} approved SPDX identifiers).`);
