// SPDX-License-Identifier: Apache-2.0
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DEFAULT_SITE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SITE_ROOT = process.env.CK_SPDX_SITE_ROOT ? path.resolve(process.env.CK_SPDX_SITE_ROOT) : DEFAULT_SITE_ROOT;
const REPO_ROOT = process.env.CK_SPDX_REPO_ROOT ? path.resolve(process.env.CK_SPDX_REPO_ROOT) : path.resolve(DEFAULT_SITE_ROOT, "..", "..");

// Strict OL9 third_party_code_spdx 16-item allowlist and banned package parity with ci/check_purity.py.
const MAX_SPDX_BYTES = 4096;
const MAX_SPDX_TOKENS = 256;
const MAX_SPDX_DEPTH = 32;
const ALLOWLIST = new Set([
  "Apache-2.0", "MIT", "MIT-0", "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
  "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
  "CC0-1.0", "Unlicense",
]);
const ALLOWED_WITH_PAIRS = new Set(["Apache-2.0 WITH LLVM-exception"]);
const BANNED_EXACT = new Set([
  "tqdm", "certifi", "pynvml", "nvidia-ml-py", "mkl", "mkl-service", "intel-openmp",
  "forgather", "mergekit", "torf", "mktorrent", "crowdgpt", "hypercore", "hyperswarm",
  "hyperdrive", "hyperblobs", "hyperbee", "hyperdb", "autobase", "corestore", "hyperdht",
  "bare", "pear", "rocksdb-native", "udx-native", "sodium-native", "zeroconf",
  "anthro" + "pic", "open" + "ai",
]);
const BANNED_PREFIXES = ["nvidia-", "cupy-", "@qvac/", "qvac", "intel-mkl", "mkl-"];
const FIRST_PARTY_EXT = new Set([".ts", ".tsx", ".mjs", ".js", ".css", ".html"]);
const SKIP_DIRS = new Set(["node_modules", "dist", "test-results", "playwright-report"]);
const TOP_SECTIONS = new Set(["lockfileVersion", "settings", "importers", "packages", "snapshots"]);
const PKG_SUBKEYS = new Set(["resolution", "engines", "cpu", "os", "libc", "hasBin", "peerDependencies", "peerDependenciesMeta", "optional", "dev", "deprecated"]);
const SNAP_SUBKEYS = new Set(["optional", "dependencies", "optionalDependencies", "transitivePeerDependencies"]);
const NON_REG_RE = /(?:\bfile:|\blink:|\bworkspace:|\bportal:|\bpatch:|\bgit\+|\bgit:|\bgithub:|\bgitlab:|\bbitbucket:|\bssh:|\bftp:|\bnpm:(?!\s)|\bjsr:(?!\s)|\bcatalog:(?!\s)|\bexec:(?!\s)|\bhttps?:|\.(?:tgz|tar\.gz|tar\.xz|tar\.bz2|tar|zip)\b|\btarball\s*:|\bdirectory\s*:|\bcommit\s*:)/i;
const SEMVER_HEAD_RE = /^([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)/;
const NPM_NAME_RE = /^@?[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)?$/;
const YAML_ALIAS_RE = /(?<!')\*[A-Za-z0-9_-]/;
const RES_FLOW_RE = /^resolution:\s*\{\s*integrity:\s*['"]?(sha(?:256|512)-[A-Za-z0-9+/=]+)['"]?\s*\}\s*$/;
const ENG_FLOW_RE = /^engines:\s*\{[A-Za-z0-9_.,:\s'"><=|^~+-]+\}\s*$/;
const PLAT_FLOW_RE = /^(os|cpu|libc):\s*\[([A-Za-z0-9_.,\s'-]+)\]\s*$/;

const isBannedPkg = (n) => {
  const norm = n.toLowerCase().replace(/[_.-]+/g, "-");
  return BANNED_EXACT.has(norm) || BANNED_PREFIXES.some((p) => norm.startsWith(p));
};
const unquote = (s) => {
  const t = s.trim();
  return t.length >= 2 && t[0] === t[t.length - 1] && (t[0] === "'" || t[0] === '"') ? t.slice(1, -1) : t;
};
function isPlatformMismatch(osVals, cpuVals, libcVals) {
  if (!osVals.length && !cpuVals.length && !libcVals.length) return false;
  if (osVals.length && !osVals.includes(process.platform)) return true;
  if (cpuVals.length && !cpuVals.includes(process.arch)) return true;
  const hostLibc = process.platform === "linux" && process.report?.getReport?.()?.header?.glibcVersionRuntime ? "glibc" : "";
  if (libcVals.length && hostLibc && !libcVals.includes(hostLibc)) return true;
  return false;
}

function isValidSemverWithPeers(val, depth = 0) {
  if (depth > 8 || !val || NON_REG_RE.test(val)) return false;
  const m = SEMVER_HEAD_RE.exec(val);
  if (!m) return false;
  let pos = m[0].length;
  while (pos < val.length) {
    if (val[pos] !== "(") return false;
    let lvl = 0, end = -1;
    for (let i = pos; i < val.length; i++) {
      if (val[i] === "(") lvl += 1;
      else if (val[i] === ")" && --lvl === 0) { end = i; break; }
    }
    if (end < 0) return false;
    const inner = val.slice(pos + 1, end);
    const at = inner.startsWith("@") ? inner.indexOf("@", 1) : inner.indexOf("@");
    if (at <= 0) return false;
    if (!NPM_NAME_RE.test(inner.slice(0, at)) || !isValidSemverWithPeers(inner.slice(at + 1), depth + 1)) return false;
    pos = end + 1;
  }
  return true;
}

function parseEntryKey(raw, allowPeers) {
  const s = raw.startsWith("/") ? raw.slice(1) : raw;
  const at = s.startsWith("@") ? s.indexOf("@", 1) : s.indexOf("@");
  if (at <= 0) return null;
  const name = s.slice(0, at), rest = s.slice(at + 1);
  if (!NPM_NAME_RE.test(name)) return null;
  if (allowPeers) return isValidSemverWithPeers(rest) ? [name, rest.split("(", 1)[0]] : null;
  const m = SEMVER_HEAD_RE.exec(rest);
  return m && m[0].length === rest.length ? [name, rest] : null;
}

function isSpdxExpressionAllowed(rawExpr) {
  if (typeof rawExpr !== "string" || !rawExpr.trim()) return { allowed: false, reason: "missing or empty license field" };
  if (Buffer.byteLength(rawExpr, "utf8") > MAX_SPDX_BYTES) {
    return { allowed: false, reason: `SPDX expression exceeds ${MAX_SPDX_BYTES}-byte cap` };
  }
  const trimmed = rawExpr.trim();
  const tokens = [];
  const rx = /\(|\)|\bAND\b|\bOR\b|\bWITH\b|[A-Za-z0-9.+-]+/g;
  let last = 0, m;
  while ((m = rx.exec(trimmed)) !== null) {
    if (trimmed.slice(last, m.index).trim()) return { allowed: false, reason: `Invalid SPDX token in "${rawExpr}"` };
    if (tokens.length >= MAX_SPDX_TOKENS) {
      return { allowed: false, reason: `SPDX expression exceeds ${MAX_SPDX_TOKENS}-token cap` };
    }
    tokens.push(m[0]);
    last = rx.lastIndex;
  }
  if (!tokens.length || trimmed.slice(last).trim()) return { allowed: false, reason: `Malformed SPDX "${rawExpr}"` };
  let i = 0, depth = 0;
  const parseOr = () => { let v = parseAnd(); while (tokens[i] === "OR") { i++; const r = parseAnd(); v = v && r; } return v; };
  const parseAnd = () => { let v = parsePrimary(); while (tokens[i] === "AND") { i++; const r = parsePrimary(); v = v && r; } return v; };
  const parsePrimary = () => {
    const t = tokens[i];
    if (!t || t === "AND" || t === "OR" || t === "WITH" || t === ")") throw new Error(`Malformed SPDX "${rawExpr}"`);
    if (t === "(") {
      depth += 1;
      if (depth > MAX_SPDX_DEPTH) throw new Error(`SPDX parenthesis depth exceeds ${MAX_SPDX_DEPTH}`);
      i++;
      const v = parseOr();
      if (tokens[i] !== ")") throw new Error(`Unclosed "("`);
      i++;
      depth -= 1;
      return v;
    }
    i++;
    if (tokens[i] === "WITH") {
      i++;
      const exc = tokens[i++];
      if (!exc || exc === "AND" || exc === "OR" || exc === "WITH" || exc === "(" || exc === ")") {
        throw new Error("Missing WITH exception");
      }
      return ALLOWED_WITH_PAIRS.has(`${t} WITH ${exc}`);
    }
    return ALLOWLIST.has(t);
  };
  try {
    const ok = parseOr();
    if (i !== tokens.length) return { allowed: false, reason: `unparsed tokens in "${rawExpr}"` };
    return ok ? { allowed: true } : { allowed: false, reason: `"${rawExpr}" is outside the permissive SPDX allowlist` };
  } catch (err) {
    return { allowed: false, reason: err.message };
  }
}

const readLicenseField = (pkg) =>
  typeof pkg.license === "string" ? pkg.license
  : pkg.license?.type ? pkg.license.type
  : Array.isArray(pkg.licenses) ? pkg.licenses.map((e) => (typeof e === "string" ? e : e?.type ?? "")).filter(Boolean).join(" AND ") : "";

function collectInstalledPackages() {
  const installed = new Map(), failures = [];
  const scanNm = (nmDir) => {
    for (const e of fs.readdirSync(nmDir, { withFileTypes: true })) {
      if (e.name.startsWith(".") || e.isSymbolicLink() || !e.isDirectory()) continue;
      const full = path.join(nmDir, e.name);
      if (e.name.startsWith("@")) { scanNm(full); continue; }
      const pj = path.join(full, "package.json");
      if (fs.existsSync(pj) && !fs.lstatSync(pj).isSymbolicLink()) {
        const pkg = JSON.parse(fs.readFileSync(pj, "utf8"));
        const name = pkg.name ?? e.name, key = `${name}@${pkg.version ?? "unknown"}`;
        if (!installed.has(key)) {
          if (isBannedPkg(name)) failures.push(`installed:${key}: banned package`);
          const lic = readLicenseField(pkg);
          installed.set(key, lic);
          const v = isSpdxExpressionAllowed(lic);
          if (!v.allowed) failures.push(`installed:${key}: ${v.reason}`);
        }
      }
      const nested = path.join(full, "node_modules");
      if (fs.existsSync(nested) && !fs.lstatSync(nested).isSymbolicLink()) scanNm(nested);
    }
  };
  const pnpmStore = path.join(REPO_ROOT, "node_modules", ".pnpm");
  if (fs.existsSync(pnpmStore)) {
    for (const e of fs.readdirSync(pnpmStore, { withFileTypes: true })) {
      if (!e.isDirectory() || e.isSymbolicLink()) continue;
      const inner = path.join(pnpmStore, e.name, "node_modules");
      if (fs.existsSync(inner) && !fs.lstatSync(inner).isSymbolicLink()) scanNm(inner);
    }
  }
  for (const d of [path.join(REPO_ROOT, "node_modules"), path.join(SITE_ROOT, "node_modules")]) {
    if (fs.existsSync(d)) scanNm(d);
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
  const failures = [], pkgs = new Map(), optSnaps = new Set();
  let section = "", snapSub = "", impOpen = false, impGrp = "", impDep = "", curKey = null;

  lines.forEach((line, idx) => {
    const ln = idx + 1;
    if (!line.trim() || line.trimStart().startsWith("#")) return;
    if (/[\t\\#&!]/.test(line) || YAML_ALIAS_RE.test(line)) {
      failures.push(`pnpm-lock.yaml:${ln}: disallowed YAML syntax`);
      curKey = null;
      return;
    }
    const stripped = line.replace(/^ +/, ""), indent = line.length - stripped.length;
    if (stripped === "---" || stripped === "..." || indent % 2 !== 0 || indent > 8) {
      failures.push(`pnpm-lock.yaml:${ln}: disallowed YAML doc marker or indent ${indent}`);
      curKey = null;
      return;
    }
    if (indent === 0) {
      curKey = null; snapSub = ""; impOpen = false; impGrp = ""; impDep = "";
      const tm = /^([A-Za-z][A-Za-z0-9_-]*):(?:\s*(.*))?$/.exec(stripped);
      if (!tm || !TOP_SECTIONS.has(tm[1])) { failures.push(`pnpm-lock.yaml:${ln}: disallowed top-level key "${stripped}"`); section = "__invalid__"; return; }
      section = tm[1];
      if (section !== "lockfileVersion" && (tm[2] ?? "").trim()) failures.push(`pnpm-lock.yaml:${ln}: inline flow disallowed on ${section}`);
      return;
    }
    if (section === "__invalid__") return;
    if (/[{}\[\]]/.test(stripped)) {
      const okFlow =
        (indent === 2 && (section === "importers" || section === "snapshots") && /^[^:{}[\]]+:\s*\{\}\s*$/.test(stripped)) ||
        (indent === 4 && section === "packages" && (RES_FLOW_RE.test(stripped) || ENG_FLOW_RE.test(stripped) || PLAT_FLOW_RE.test(stripped)));
      if (!okFlow) {
        failures.push(`pnpm-lock.yaml:${ln}: disallowed YAML flow collection in ${section}`);
        if (indent === 2) curKey = null;
        return;
      }
    }
    if (NON_REG_RE.test(stripped)) failures.push(`pnpm-lock.yaml:${ln}: non-registry specifier disallowed in ${section}`);
    if (section === "settings") {
      if (indent !== 2) failures.push(`pnpm-lock.yaml:${ln}: invalid settings entry`);
    } else if (section === "importers") {
      if (indent === 2) {
        impGrp = ""; impDep = "";
        if (/^[^:{}[\]]+:\s*\{\}\s*$/.test(stripped)) impOpen = false;
        else if (/^[^:{}[\]]+:\s*$/.test(stripped)) impOpen = true;
        else { impOpen = false; failures.push(`pnpm-lock.yaml:${ln}: invalid importer header`); }
      } else if (indent === 4) {
        impDep = "";
        if (impOpen && (stripped === "dependencies:" || stripped === "devDependencies:" || stripped === "optionalDependencies:")) impGrp = stripped.slice(0, -1);
        else { impGrp = ""; failures.push(`pnpm-lock.yaml:${ln}: invalid importer dep group`); }
      } else if (indent === 6) {
        if (impGrp && /^[^:{}[\]]+:\s*$/.test(stripped)) {
          impDep = unquote(stripped.slice(0, -1));
          if (isBannedPkg(impDep)) failures.push(`pnpm-lock.yaml:${ln}: banned importer dependency "${impDep}"`);
        } else { impDep = ""; failures.push(`pnpm-lock.yaml:${ln}: invalid importer dependency header`); }
      } else if (indent === 8 && impDep) {
        const vm = /^version:\s*(.+)$/.exec(stripped);
        const sm = /^specifier:\s*(.+)$/.exec(stripped);
        if (vm) { if (!isValidSemverWithPeers(unquote(vm[1]))) failures.push(`pnpm-lock.yaml:${ln}: non-registry importer version`); }
        else if (sm) { if (/[/:]/.test(unquote(sm[1]))) failures.push(`pnpm-lock.yaml:${ln}: non-registry importer specifier`); }
        else failures.push(`pnpm-lock.yaml:${ln}: unexpected importer dep field`);
      } else failures.push(`pnpm-lock.yaml:${ln}: orphan importer line`);
    } else if (section === "packages") {
      if (indent === 2) {
        curKey = null;
        const hm = /^(.+?):\s*(?:\{\}\s*)?$/.exec(stripped);
        const parsed = hm ? parseEntryKey(unquote(hm[1]), false) : null;
        if (!parsed) failures.push(`pnpm-lock.yaml:${ln}: invalid or flow-mapped package header "${stripped}"`);
        else { curKey = `${parsed[0]}@${parsed[1]}`; pkgs.set(curKey, { name: parsed[0], integrity: "", optional: false, os: [], cpu: [], libc: [] }); }
      } else if (!curKey) {
        failures.push(`pnpm-lock.yaml:${ln}: orphan indented line in packages`);
      } else if (indent === 4) {
        const subk = stripped.split(":", 1)[0].trim();
        const pm = PLAT_FLOW_RE.exec(stripped);
        if (!PKG_SUBKEYS.has(subk)) failures.push(`pnpm-lock.yaml:${ln}: unexpected packages subkey "${subk}"`);
        else if (subk === "resolution") {
          const rm = RES_FLOW_RE.exec(stripped);
          if (rm) pkgs.get(curKey).integrity = rm[1];
          else if (stripped !== "resolution:") failures.push(`pnpm-lock.yaml:${ln}: invalid resolution format`);
        } else if (pm) pkgs.get(curKey)[pm[1]] = pm[2].split(",").map(unquote).filter(Boolean);
        else if (/^optional:\s*true\b/.test(stripped)) pkgs.get(curKey).optional = true;
      } else {
        const im = /^integrity:\s*['"]?(sha(?:256|512)-[A-Za-z0-9+/=]+)['"]?\s*$/.exec(stripped);
        if (im) pkgs.get(curKey).integrity = im[1];
      }
    } else if (section === "snapshots") {
      if (indent === 2) {
        curKey = null; snapSub = "";
        const hm = /^(.+?):\s*(?:\{\}\s*)?$/.exec(stripped);
        const parsed = hm ? parseEntryKey(unquote(hm[1]), true) : null;
        if (!parsed) failures.push(`pnpm-lock.yaml:${ln}: invalid snapshot header "${stripped}"`);
        else curKey = `${parsed[0]}@${parsed[1]}`;
      } else if (!curKey || indent > 6) {
        failures.push(`pnpm-lock.yaml:${ln}: invalid indent ${indent} in snapshots`);
      } else if (indent === 4) {
        if (stripped === "dependencies:" || stripped === "optionalDependencies:" || stripped === "transitivePeerDependencies:") snapSub = stripped.slice(0, -1);
        else if (/^optional:\s*(?:true|false)\s*$/.test(stripped)) { snapSub = "optional"; if (stripped.endsWith("true")) optSnaps.add(curKey); }
        else { snapSub = ""; failures.push(`pnpm-lock.yaml:${ln}: invalid snapshots subheader "${stripped}"`); }
      } else if (indent === 6 && (snapSub === "dependencies" || snapSub === "optionalDependencies")) {
        const dm = /^(.+?):\s*(.+)$/.exec(stripped);
        if (!dm) failures.push(`pnpm-lock.yaml:${ln}: malformed snapshots dependency`);
        else {
          const dn = unquote(dm[1]), dv = unquote(dm[2]);
          if (isBannedPkg(dn)) failures.push(`pnpm-lock.yaml:${ln}: banned package "${dn}" in snapshots`);
          if (!isValidSemverWithPeers(dv)) failures.push(`pnpm-lock.yaml:${ln}: non-registry snapshots dep version "${dv}"`);
        }
      } else if (indent === 6 && snapSub === "transitivePeerDependencies") {
        if (!/^-\s+[@A-Za-z0-9_./'-]+\s*$/.test(stripped)) failures.push(`pnpm-lock.yaml:${ln}: invalid transitivePeerDependencies item`);
      } else {
        failures.push(`pnpm-lock.yaml:${ln}: unexpected line under snapshots.${snapSub || "none"}`);
      }
    }
  });

  for (const [key, meta] of pkgs.entries()) {
    if (isBannedPkg(meta.name)) { failures.push(`pnpm-lock.yaml:${key}: banned package`); continue; }
    if (!meta.integrity) { failures.push(`pnpm-lock.yaml:${key}: missing sha256/sha512 resolution.integrity`); continue; }
    if (installed.has(key)) continue;
    const isOpt = meta.optional || optSnaps.has(key);
    if (!isOpt || !isPlatformMismatch(meta.os, meta.cpu, meta.libc)) { failures.push(`pnpm-lock.yaml:${key}: uninstalled non-optional or host-matching package`); continue; }
    const cov = crossMap[key];
    if (!cov) { failures.push(`pnpm-lock.yaml:${key}: missing from apps/site/cross-os-optional-spdx.json`); continue; }
    if (cov.integrity !== meta.integrity) { failures.push(`pnpm-lock.yaml:${key}: integrity mismatch against cross-os-optional-spdx.json`); continue; }
    const v = isSpdxExpressionAllowed(cov.spdx);
    if (!v.allowed) failures.push(`cross-os-optional-spdx.json:${key}: ${v.reason}`);
  }
  return { checked: pkgs.size, failures };
}

function auditFirstParty() {
  const failures = [];
  let checked = 0;
  const pkg = JSON.parse(fs.readFileSync(path.join(SITE_ROOT, "package.json"), "utf8"));
  if (pkg.license !== "Apache-2.0") failures.push('apps/site/package.json must declare "license": "Apache-2.0"');
  const licPath = path.join(SITE_ROOT, "LICENSE");
  if (!fs.existsSync(licPath) || !fs.readFileSync(licPath, "utf8").includes("Apache License")) failures.push("apps/site/LICENSE must contain Apache-2.0 text");
  const walk = (dir) => {
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      if (SKIP_DIRS.has(e.name) || e.name.startsWith(".")) continue;
      const full = path.join(dir, e.name);
      if (e.isDirectory()) { walk(full); continue; }
      if (!FIRST_PARTY_EXT.has(path.extname(e.name))) continue;
      checked += 1;
      if (!fs.readFileSync(full, "utf8").split("\n").slice(0, 4).join("\n").includes("SPDX-License-Identifier: Apache-2.0")) {
        failures.push(`first-party:${path.relative(SITE_ROOT, full)}: missing SPDX-License-Identifier: Apache-2.0`);
      }
    }
  };
  walk(SITE_ROOT);
  return { checked, failures };
}

function runSelfTest() {
  const allowed = ["Apache-2.0", "MIT", "MIT-0", "BSD-1-Clause", "(MIT OR Apache-2.0)", "(CC0-1.0 OR MIT-0 OR Apache-2.0)", "(MIT OR Apache-2.0 OR BSD-1-Clause)", "(BSD-2-Clause OR MIT OR Apache-2.0)", "(BSD-3-Clause AND MIT)", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD", "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl", "CC0-1.0", "Unlicense", "(BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0)", "Apache-2.0 WITH LLVM-exception", "(MIT OR Apache-2.0 WITH LLVM-exception)"];
  const rejected = ["MPL-2.0", "(MPL-2.0 AND MIT)", "(MPL-2.0 OR MIT)", "(BSD-3-Clause OR MPL-2.0)", "GPL-3.0-only", "(GPL-3.0-only OR MIT)", "LGPL-2.1-only", "(LGPL-2.1-only OR Apache-2.0)", "AGPL-3.0-only", "BUSL-1.1", "CC-BY-NC-4.0", "CC-BY-4.0", "(MIT OR CC-BY-4.0)", "(MIT OR DocumentRef-Evil)", "(MIT OR Apache-2.0+)", "CC0-1.0 WITH LLVM-exception", "(MIT OR Apache-2.0 WITH LicenseRef-Evil)", "(MIT OR Apache-2.0 WITH GPL-3.0-only)", "PDM-1.0", "UNLICENSED", "SEE LICENSE IN LICENSE.md", "", "(".repeat(33) + "MIT" + ")".repeat(33), "MIT" + " OR MIT".repeat(130), "A".repeat(MAX_SPDX_BYTES + 1)];
  const badSpecs = ["file:../evil", "link:../evil", "workspace:*", "portal:../p", "patch:pkg@1.0.0", "git+https://x/y.git", "git://x/y.git", "github:a/b", "gitlab:a/b", "bitbucket:a/b", "ssh://git@x/y", "npm:gpl@1.0.0", "jsr:@a/b", "http://x/y", "https://x/y.tgz", "foo.tgz", "foo.tar.gz", "foo.tar"];
  for (const e of allowed) if (!isSpdxExpressionAllowed(e).allowed) throw new Error(`Expected allow for "${e}"`);
  for (const e of rejected) if (isSpdxExpressionAllowed(e).allowed) throw new Error(`Expected reject for "${e}"`);
  for (const b of badSpecs) if (!NON_REG_RE.test(b)) throw new Error(`Expected non-registry reject for "${b}"`);
  if (!isValidSemverWithPeers("6.4.6(@types/node@26.6.12)") || isValidSemverWithPeers("evilorg/evilrepo#main") || isValidSemverWithPeers("1.2.3(evil@ssh://git@x/y)")) {
    throw new Error("Semver/peer grammar self-test failed");
  }
  if (!isPlatformMismatch(["aix"], [], []) || isPlatformMismatch([process.platform], [process.arch], [])) {
    throw new Error("Platform mismatch parity self-test failed");
  }
  console.log(`SPDX License Self-Test PASSED: verified ${allowed.length} allowed, ${rejected.length} rejected, and ${badSpecs.length} non-registry rejections.`);
}

const selfTestOnly = process.argv.includes("--self-test-only");
if (selfTestOnly || process.argv.includes("--self-test")) runSelfTest();
if (selfTestOnly) process.exit(0);

const fp = auditFirstParty();
const { installed, failures: instFails } = collectInstalledPackages();
const lf = auditLockfile(installed);
const violations = [...fp.failures, ...instFails, ...lf.failures];

console.log(`SPDX License Gate: checked ${fp.checked} first-party files, ${lf.checked} lockfile entries, and ${installed.size} installed npm packages.`);
if (violations.length) {
  console.error(`SPDX License Gate FAILED (${violations.length} violations):`);
  for (const v of violations) console.error(`  - ${v}`);
  process.exit(1);
}
console.log(`SPDX License Gate PASSED: 100% first-party Apache-2.0 and permissive third-party allowlist (${ALLOWLIST.size} approved SPDX identifiers).`);
