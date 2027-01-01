// SPDX-License-Identifier: Apache-2.0
// Strict RFC 7493 I-JSON, RFC 8785 JCS, z32/Crockford codecs, strict RFC 8032 Ed25519,
// canonical routing, dataset ID/URN & bundle Merkle, mirror challenge, and publisher authorization.

import { createHash, createPublicKey, verify as cryptoVerify } from "node:crypto";
import { blake3, blake3Hex } from "./blake3.mjs";

const ENC = new TextEncoder();
export const PUB_NAMESPACE = "/pub/common-knowledge/v1/";
export const RECORD_SIG_DOMAIN = ENC.encode("common-knowledge-record-v1\0");
export const DELEGATION_SIG_DOMAIN = ENC.encode("common-knowledge-delegation-v1\0");
export const MIRROR_CHALLENGE_SIG_DOMAIN = ENC.encode("common-knowledge-mirror-challenge-v1\0");
export const METADATA_TORRENT_SIG_DOMAIN = ENC.encode("common-knowledge-metadata-torrent-v1\0");
export const DATASET_ID_DOMAIN = ENC.encode("common-knowledge-dataset-id-v1\0");
export const KEY_ROTATION_NEW_KEY_DOMAIN = ENC.encode("common-knowledge-key-rotation-new-key-v1.1\0");
export const KEY_DELEGATION_COUNTERSIG_DOMAIN = ENC.encode("common-knowledge-key-delegation-v1.1\0");
export const MAX_KEY_DELEGATION_TTL_MICROS = 90 * 86_400 * 1_000_000;
export const ALLOWED_DELEGATED_RECORD_TYPES = Object.freeze(["ContributionRecord", "ReproductionAttestation"]);
export const DATASET_ROLES = Object.freeze(["training_corpus", "eval_oracle_suite", "documentation_bundle", "selection_report"]);
export const MAX_STORAGE_PATH_BYTES = 964, MAX_URI_CODEPOINTS = 1024;
export const MIN_TIMESTAMP_MICROS = 1_727_740_800_000_000, MAX_FUTURE_SKEW_MICROS = 7_200_000_000;
export const MAX_MIRROR_CHALLENGE_WINDOW_MICROS = 3_600_000_000;

const Z32 = "ybndrfg8ejkmcpqxot1uwisza345h769", CROCK = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const CANONICAL_SIG_LAST = "AEIMQUYcgkosw048";
const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");
const ED25519_P = (1n << 255n) - 19n;
const ED25519_L = (1n << 252n) + 27742317777372353535851937790883648493n;
const ED25519_TORSION_HEX = new Set([
  "0100000000000000000000000000000000000000000000000000000000000000",
  "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
  "0000000000000000000000000000000000000000000000000000000000000000",
  "0000000000000000000000000000000000000000000000000000000000000080",
  "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
  "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
  "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
  "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
]);

const PUBKY_ID_RE = /^[ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo]$/;
const TIMESTAMP_ID_RE = /^[0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY]$/;
const HASH_ID_RE = /^[0-9A-HJKMNP-TV-Z]{25}[048CGMRW]$/;
const SLUG_ID_RE = /^[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?$/;
const STEP_BUCKET_RE = /^s[0-9]{12}$/, DAY_BUCKET_RE = /^d[0-9]{8}$/;
const HEX64_RE = /^[0-9a-f]{64}$/, REL_SEG_RE = /^[A-Za-z0-9._-]+$/;

const SIG_KEYS = Object.freeze(["alg", "signer", "canonicalization", "canonical_storage_path", "payload_blake3", "sig"]);
const COMPACT_SIG_KEYS = Object.freeze(["alg", "signer", "canonicalization", "sig"]);
const DELEGATION_KEYS = Object.freeze([
  "schema_version", "delegation_id", "project_uri", "project_record_blake3",
  "experiment_uri", "experiment_record_blake3", "coordinator_pubkey", "delegate_pubkey",
  "allowed_roles", "not_before", "expires_at", "coordinator_signature",
]);
export const BANNED_ARTIFACT_EXTENSIONS = Object.freeze([
  ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".mar", ".joblib", ".dill",
  ".cloudpickle", ".npy", ".npz", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst",
  ".whl", ".so", ".pyd", ".dll", ".dylib", ".exe",
]);
export const BANNED_LOCATOR_SCHEMES = new Set(["http", "file", "data", "ftp", "javascript", "vbscript", "hf", "ssh", "blob"]);
const WIN_RESERVED = new Set([
  "CON", "PRN", "AUX", "NUL",
  "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
  "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
]);

export class CryptoError extends Error {
  constructor(message) { super(message); this.name = "CryptoError"; }
}

const assertC = (ok, msg) => { if (!ok) throw new CryptoError(msg); };
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const hasExactKeys = (obj, req) => isObj(obj) && Object.keys(obj).length === req.length && req.every((k) => Object.hasOwn(obj, k));

const FLOAT_SYNTAX_KEYS = new WeakMap(), FLOAT_SYNTAX_INDICES = new WeakMap();
const PROTOCOL_INT_KEYS = new Set("allowance_end_after_pause_sec allowance_end_deadline_unix_ms allowance_expires_at auto_fork_quorum_score base_step bep52_piece_length block_byte_length block_index byte_length byte_offset bytes_verified checkpoint_cadence_sec checkpoint_cadence_steps checkpoint_seq chunk_index context_length created_at effective_at expires_at file_count global_batch_tokens global_step global_tokens_consumed grace_window_sec healthy_since_unix_ms inner_steps_completed inner_steps_h issued_at length lifetime_sats_cap local_checkpoint_seq local_step logical_worker_slots max_executions_per_period max_manifest_staleness_sec max_per_payment_sats max_position_embeddings max_total_sats_per_period max_upload_kbps max_verifier_hops microbatches_assigned min_independent_mirrors_k min_mirrors_k_floor min_wot_attestations_m min_wot_attestations_m_floor nonce_write_counter nonzero_elements not_before observed_mirror_count observed_peer_count offset outer_round parameter_count parent_global_step pause_started_unix_ms permutation_seed piece_length quarantined_conflict_count record_count resumed_steps revoked_from seed_base seq sequence_length shard_index slot_index state_seq target_step task_count tensor_count token_count token_offset tokens_consumed tokens_processed total_bytes total_bytes_hosted total_shards total_steps total_tokens updated_at verified_at vocab_size warning_deadline_unix_ms worker_slot".split(" "));
export const hasFloatSyntaxKey = (obj, key) => FLOAT_SYNTAX_KEYS.get(obj)?.has(key) ?? false;
export const hasFloatSyntaxIndex = (arr, idx) => FLOAT_SYNTAX_INDICES.get(arr)?.has(idx) ?? false;
function assertNoLoneSurrogates(str) {
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff) {
      assertC(i + 1 < str.length && str.charCodeAt(i + 1) >= 0xdc00 && str.charCodeAt(i + 1) <= 0xdfff, "unpaired high surrogate");
      i++;
    } else assertC(c < 0xdc00 || c > 0xdfff, "unpaired low surrogate");
  }
}
function assertIjsonSafeIntegers(value) {
  if (typeof value === "string") assertNoLoneSurrogates(value);
  if (typeof value === "bigint" || (typeof value === "number" && (!Number.isFinite(value) || Math.abs(value) > 9007199254740991))) {
    throw new CryptoError("integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]");
  }
  if (Array.isArray(value)) for (const item of value) assertIjsonSafeIntegers(item);
  else if (isObj(value)) for (const [key, item] of Object.entries(value)) { assertNoLoneSurrogates(key); assertIjsonSafeIntegers(item); }
}
function isStrictSafeIntField(obj, key) {
  const v = obj[key];
  return typeof v === "number" && Number.isSafeInteger(v) && !Object.is(v, -0) && !hasFloatSyntaxKey(obj, key);
}

export function resolveNowUnixUs(nowUnixUs) {
  if (nowUnixUs === undefined || nowUnixUs === null) return Date.now() * 1000;
  assertC(typeof nowUnixUs === "number" && Number.isSafeInteger(nowUnixUs) && nowUnixUs >= 0, "nowUnixUs must be a non-negative safe integer");
  return nowUnixUs;
}

function assertNotBannedExt(name, label) {
  const low = name.toLowerCase();
  for (const ext of BANNED_ARTIFACT_EXTENSIONS) assertC(!low.endsWith(ext), `banned artifact extension '${ext}' in '${label}'`);
}

export function validateRelativeSafePath(rel, enforceBannedExt = true) {
  assertC(typeof rel === "string" && rel.length > 0 && Buffer.byteLength(rel, "utf8") <= 512, `invalid RelativeSafePath '${rel}'`);
  assertC(!rel.startsWith("/") && !rel.endsWith("/") && !rel.includes("\\") && !rel.includes("//"), `unsafe path separators in '${rel}'`);
  const segs = rel.split("/");
  for (const seg of segs) {
    assertC(
      seg.length > 0 && seg.length <= 255 && seg !== "." && seg !== ".."
      && !seg.endsWith(".") && !seg.endsWith(" ") && REL_SEG_RE.test(seg),
      `invalid path segment '${seg}' in '${rel}'`,
    );
    assertC(!WIN_RESERVED.has((seg.split(".")[0] || "").toUpperCase()), `Windows reserved path segment '${seg}'`);
  }
  if (enforceBannedExt) assertNotBannedExt(segs[segs.length - 1], rel);
  return rel;
}

function checkHttpsUrl(url, label) {
  assertC(typeof url === "string" && url.startsWith("https://") && !/[\u0000-\u0020\u007f#@]/.test(url), `disallowed URL scheme or syntax in ${label}`);
  let pathname;
  try {
    const p = new URL(url);
    assertC(p.protocol === "https:" && !p.username && !p.password, `invalid https URL in ${label}`);
    pathname = p.pathname;
  } catch (err) {
    if (err instanceof CryptoError) throw err;
    throw new CryptoError(`malformed https URL in ${label}`);
  }
  assertNotBannedExt(pathname, label);
}

function validateLocatorSet(locators, label) {
  assertC(Array.isArray(locators) && locators.length >= 2, `${label} must contain canonical btih-v2 + https locators`);
  for (const loc of locators) {
    assertC(isObj(loc) && typeof loc.scheme === "string", `invalid locator entry in ${label}`);
    const scheme = loc.scheme.toLowerCase();
    assertC(!BANNED_LOCATOR_SCHEMES.has(scheme), `banned locator scheme '${loc.scheme}' in ${label}`);
    if (scheme === "https") checkHttpsUrl(loc.url, `${label}.url`);
    else if (scheme === "btih-v2") {
      if (typeof loc.torrent_name === "string") assertNotBannedExt(loc.torrent_name, `${label}.torrent_name`);
      if (loc.torrent_manifest_uri !== undefined) checkHttpsUrl(loc.torrent_manifest_uri, `${label}.torrent_manifest_uri`);
      for (const ws of loc.web_seeds ?? []) checkHttpsUrl(ws, `${label}.web_seeds`);
    } else if (typeof loc.url === "string") checkHttpsUrl(loc.url, `${label}.url`);
  }
}

function checkBundlePathCollisions(paths, safeOnly = true) {
  assertC(Array.isArray(paths) && paths.length > 0, "bundle path list must be non-empty");
  const exact = new Set(), fold = new Set(), nfc = new Set(), nfd = new Set();
  for (const p of paths) {
    validateRelativeSafePath(p, safeOnly);
    const fl = p.toLowerCase(), fc = p.normalize("NFC"), fd = p.normalize("NFD");
    assertC(!exact.has(p) && !fold.has(fl) && !nfc.has(fc) && !nfd.has(fd), `bundle relative_path collision on '${p}'`);
    exact.add(p); fold.add(fl); nfc.add(fc); nfd.add(fd);
  }
}

export function validateRecordArtifacts(rec) {
  assertC(isObj(rec), "record must be an object");
  switch (rec.schema_version) {
    case "common-knowledge.experiment.v1":
      validateLocatorSet(rec.code_pin?.source_bundle_locators, "code_pin.source_bundle_locators");
      validateLocatorSet(rec.dataset_manifest_ref?.locators, "dataset_manifest_ref.locators");
      return;
    case "common-knowledge.dataset.v1":
      validateRelativeSafePath(rec.attribution_notice_file?.relative_path, true);
      if (rec.selection_report_file !== undefined) {
        validateRelativeSafePath(rec.selection_report_file?.relative_path, true);
        validateLocatorSet(rec.selection_report_file?.locators, "selection_report_file.locators");
      }
      validateLocatorSet(rec.tokenizer?.locators, "tokenizer.locators");
      checkBundlePathCollisions((rec.shards ?? []).map((s) => s?.relative_path), true);
      for (const sh of rec.shards ?? []) {
        if (sh?.provenance?.attribution_file_path !== undefined) validateRelativeSafePath(sh.provenance.attribution_file_path, true);
        validateLocatorSet(sh?.locators, "shards[].locators");
      }
      return;
    case "common-knowledge.checkpoint.v1":
      validateRelativeSafePath(rec.rng_state_summary?.file_path, true);
      validateLocatorSet(rec.bundle_locators, "bundle_locators");
      checkBundlePathCollisions((rec.files ?? []).map((f) => f?.relative_path), true);
      for (const f of rec.files ?? []) if (f?.locators !== undefined) validateLocatorSet(f.locators, "files[].locators");
      return;
    case "common-knowledge.release.v1":
      validateLocatorSet(rec.bundle_locators, "bundle_locators");
      checkBundlePathCollisions((rec.artifacts ?? []).map((a) => a?.relative_path), true);
      for (const a of rec.artifacts ?? []) if (a?.locators !== undefined) validateLocatorSet(a.locators, "artifacts[].locators");
      return;
    case "common-knowledge.contribution.v1":
      if (rec.artifact !== undefined) {
        validateRelativeSafePath(rec.artifact?.relative_path, true);
        validateLocatorSet(rec.artifact?.locators, "artifact.locators");
      }
      if (rec.served_locators !== undefined) validateLocatorSet(rec.served_locators, "served_locators");
      if (rec.bep52_challenge_proof !== undefined) {
        validateRelativeSafePath(rec.bep52_challenge_proof?.challenged_file_path, true);
        checkHttpsUrl(rec.bep52_challenge_proof?.endpoint_uri, "bep52_challenge_proof.endpoint_uri");
      }
      return;
    case "common-knowledge.fork.v1":
      validateLocatorSet(rec.inherited_checkpoint_locators, "inherited_checkpoint_locators");
      return;
    default: return;
  }
}

export const isValidPubkyId = (s) => typeof s === "string" && PUBKY_ID_RE.test(s);
export const isValidTimestampId = (s) => typeof s === "string" && TIMESTAMP_ID_RE.test(s);
export const isValidHashId = (s) => typeof s === "string" && HASH_ID_RE.test(s);
export const isValidSlugId = (s) => typeof s === "string" && SLUG_ID_RE.test(s);

export function stepBucket(step) {
  assertC(Number.isInteger(step) && step >= 0 && step <= 999_999_999_999, "step out of 12-digit bucket range");
  return `s${String(Math.floor(step / 500) * 500).padStart(12, "0")}`;
}

export function dayBucket(unixMicros) {
  const d = new Date(Math.floor(unixMicros / 1000));
  return `d${String(d.getUTCFullYear()).padStart(4, "0")}${String(d.getUTCMonth() + 1).padStart(2, "0")}${String(d.getUTCDate()).padStart(2, "0")}`;
}

export function parseCanonicalStoragePath(path) {
  assertC(typeof path === "string" && Buffer.byteLength(path, "utf8") <= MAX_STORAGE_PATH_BYTES && path.startsWith(PUB_NAMESPACE) && path.endsWith(".json"), `invalid canonical storage path '${path}'`);
  const segs = path.slice(PUB_NAMESPACE.length, -5).split("/"), [col, a, b, c, d] = segs;
  if (segs.length === 2 && col === "projects" && isValidSlugId(a)) return { schemaVersion: "common-knowledge.project.v1", collection: "projects", params: { project_slug: a } };
  if (segs.length === 3 && col === "experiments" && isValidSlugId(a) && isValidTimestampId(b)) return { schemaVersion: "common-knowledge.experiment.v1", collection: "experiments", params: { project_slug: a, experiment_id: b } };
  if (segs.length === 3 && col === "datasets" && isValidSlugId(a) && isValidHashId(b)) return { schemaVersion: "common-knowledge.dataset.v1", collection: "datasets", params: { project_slug: a, dataset_id: b } };
  if (segs.length === 5 && col === "checkpoints" && isValidSlugId(a) && isValidTimestampId(b) && STEP_BUCKET_RE.test(c) && isValidTimestampId(d)) return { schemaVersion: "common-knowledge.checkpoint.v1", collection: "checkpoints", params: { project_slug: a, experiment_id: b, step_bucket: c, checkpoint_id: d } };
  if (segs.length === 5 && col === "contributions" && isValidSlugId(a) && isValidTimestampId(b) && STEP_BUCKET_RE.test(c) && isValidTimestampId(d)) return { schemaVersion: "common-knowledge.contribution.v1", collection: "contributions", params: { project_slug: a, experiment_id: b, step_bucket: c, timestamp_id: d } };
  if (segs.length === 4 && col === "attestations" && isValidSlugId(a) && DAY_BUCKET_RE.test(b) && isValidTimestampId(c)) return { schemaVersion: "common-knowledge.attestation.v1", collection: "attestations", params: { project_slug: a, day_bucket: b, timestamp_id: c } };
  if (segs.length === 3 && col === "releases" && isValidSlugId(a) && isValidSlugId(b)) return { schemaVersion: "common-knowledge.release.v1", collection: "releases", params: { project_slug: a, release_id: b } };
  if (segs.length === 3 && col === "forks" && isValidSlugId(a) && isValidTimestampId(b)) return { schemaVersion: "common-knowledge.fork.v1", collection: "forks", params: { parent_project_slug: a, timestamp_id: b } };
  if (segs.length === 3 && col === "keys" && a === "rotations" && isValidTimestampId(b)) return { schemaVersion: "common-knowledge.key-rotation.v1.1", collection: "keys", params: { rotation_id: b } };
  if (segs.length === 3 && col === "keys" && a === "delegations" && isValidTimestampId(b)) return { schemaVersion: "common-knowledge.key-delegation.v1.1", collection: "keys", params: { delegation_id: b } };
  throw new CryptoError(`unrecognized canonical storage path '${path}'`);
}

export function parseStrictIJson(raw, opts = undefined) {
  const rejectUnsafeInts = opts?.rejectUnsafeInts ?? true;
  let text;
  if (typeof raw === "string") {
    assertC(raw.charCodeAt(0) !== 0xfeff, "UTF-8 BOM forbidden");
    text = raw;
  } else {
    const b = new Uint8Array(raw);
    assertC(!(b.length >= 3 && b[0] === 0xef && b[1] === 0xbb && b[2] === 0xbf), "UTF-8 BOM forbidden");
    text = new TextDecoder("utf-8", { fatal: true }).decode(b);
  }
  let i = 0; const n = text.length;
  let lastNumWasFloatSyntax = false;
  const skipWs = () => { while (i < n && " \t\n\r".includes(text[i])) i++; };
  const escMap = { '"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f", n: "\n", r: "\r", t: "\t" };

  function parseString() {
    assertC(text[i++] === '"', "expected '\"'");
    let out = "";
    while (i < n) {
      const ch = text[i++];
      if (ch === '"') return out;
      assertC(ch.charCodeAt(0) >= 0x20, "unescaped control char");
      if (ch === "\\") {
        assertC(i < n, "truncated escape");
        const esc = text[i++];
        if (Object.hasOwn(escMap, esc)) { out += escMap[esc]; continue; }
        assertC(esc === "u", `invalid escape \\${esc}`);
        const hex = text.slice(i, i + 4);
        assertC(/^[0-9a-fA-F]{4}$/.test(hex), "invalid \\u escape");
        i += 4;
        const code = parseInt(hex, 16);
        if (code >= 0xd800 && code <= 0xdbff) {
          const hex2 = text.slice(i + 2, i + 6);
          assertC(text.slice(i, i + 2) === "\\u" && /^[0-9a-fA-F]{4}$/.test(hex2), "unpaired high surrogate");
          const low = parseInt(hex2, 16);
          assertC(low >= 0xdc00 && low <= 0xdfff, "unpaired high surrogate");
          i += 6; out += String.fromCharCode(code, low);
        } else {
          assertC(!(code >= 0xdc00 && code <= 0xdfff), "unpaired low surrogate");
          out += String.fromCharCode(code);
        }
      } else {
        const code = ch.charCodeAt(0);
        if (code >= 0xd800 && code <= 0xdbff) {
          const next = text.charCodeAt(i);
          assertC(next >= 0xdc00 && next <= 0xdfff, "unpaired surrogate");
          out += ch + text[i++];
        } else { assertC(!(code >= 0xdc00 && code <= 0xdfff), "unpaired surrogate"); out += ch; }
      }
    }
    throw new CryptoError("unterminated string");
  }

  function parseNumber() {
    const start = i;
    let isFloat = false;
    if (text[i] === "-") i++;
    if (text[i] === "0") i++;
    else { assertC(text[i] >= "1" && text[i] <= "9", "invalid number"); while (text[i] >= "0" && text[i] <= "9") i++; }
    if (text[i] === ".") { isFloat = true; i++; assertC(text[i] >= "0" && text[i] <= "9", "invalid fraction"); while (text[i] >= "0" && text[i] <= "9") i++; }
    if (text[i] === "e" || text[i] === "E") {
      isFloat = true;
      i++; if (text[i] === "+" || text[i] === "-") i++;
      assertC(text[i] >= "0" && text[i] <= "9", "invalid exponent"); while (text[i] >= "0" && text[i] <= "9") i++;
    }
    const tok = text.slice(start, i);
    if (rejectUnsafeInts && !isFloat) {
      const digits = tok[0] === "-" ? tok.slice(1) : tok;
      assertC(digits.length <= 16, "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]");
      const bi = BigInt(tok);
      assertC(bi >= -9007199254740991n && bi <= 9007199254740991n, "integer outside RFC 7493 safe range [-(2^53-1), 2^53-1]");
    }
    const num = Number(tok);
    assertC(Number.isFinite(num), "non-finite JSON number forbidden");
    if (rejectUnsafeInts) assertC(Math.abs(num) <= 9007199254740991, "number outside RFC 7493 safe range [-(2^53-1), 2^53-1]");
    lastNumWasFloatSyntax = isFloat;
    return (!isFloat && Object.is(num, -0)) ? 0 : num;
  }

  function parseValue(depth) {
    lastNumWasFloatSyntax = false;
    assertC(depth <= 64, "JSON nesting depth exceeded");
    skipWs(); assertC(i < n, "unexpected EOF");
    const ch = text[i];
    if (ch === "{") {
      i++; skipWs();
      const obj = Object.create(null), seen = new Set();
      if (text[i] === "}") { i++; return obj; }
      while (true) {
        skipWs(); const k = parseString();
        assertC(!seen.has(k), `duplicate JSON key '${k}'`); seen.add(k);
        skipWs(); assertC(text[i++] === ":", "expected ':'");
        const val = parseValue(depth + 1);
        if (typeof val === "number" && lastNumWasFloatSyntax) {
          if (rejectUnsafeInts && PROTOCOL_INT_KEYS.has(k)) {
            throw new CryptoError(`integer field '${k}' forbids float token syntax`);
          }
          if (!FLOAT_SYNTAX_KEYS.has(obj)) FLOAT_SYNTAX_KEYS.set(obj, new Set());
          FLOAT_SYNTAX_KEYS.get(obj).add(k);
        }
        obj[k] = val;
        skipWs();
        if (text[i] === "}") { i++; return obj; }
        assertC(text[i++] === ",", "expected ',' or '}'");
      }
    }
    if (ch === "[") {
      i++; skipWs();
      const arr = [];
      if (text[i] === "]") { i++; return arr; }
      while (true) {
        const val = parseValue(depth + 1);
        if (typeof val === "number" && lastNumWasFloatSyntax) {
          if (!FLOAT_SYNTAX_INDICES.has(arr)) FLOAT_SYNTAX_INDICES.set(arr, new Set());
          FLOAT_SYNTAX_INDICES.get(arr).add(arr.length);
        }
        arr.push(val);
        skipWs();
        if (text[i] === "]") { i++; return arr; }
        assertC(text[i++] === ",", "expected ',' or ']'");
      }
    }
    if (ch === '"') return parseString();
    if (ch === "t" && text.slice(i, i + 4) === "true") { i += 4; return true; }
    if (ch === "f" && text.slice(i, i + 5) === "false") { i += 5; return false; }
    if (ch === "n" && text.slice(i, i + 4) === "null") { i += 4; return null; }
    if (ch === "-" || (ch >= "0" && ch <= "9")) return parseNumber();
    throw new CryptoError(`unexpected token '${ch}'`);
  }

  const val = parseValue(0);
  skipWs(); assertC(i === n, "trailing tokens after JSON value");
  return val;
}

export function canonicalizeJcs(value) {
  function write(v) {
    if (v === null) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") { assertC(Number.isFinite(v), "non-finite float in JCS"); return Object.is(v, -0) ? "0" : JSON.stringify(v); }
    if (typeof v === "string") { assertNoLoneSurrogates(v); return JSON.stringify(v); }
    if (Array.isArray(v)) return `[${v.map(write).join(",")}]`;
    if (typeof v === "object") return `{${Object.keys(v).sort().map((k) => { assertNoLoneSurrogates(k); return `${JSON.stringify(k)}:${write(v[k])}`; }).join(",")}}`;
    throw new CryptoError("unsupported value type in JCS");
  }
  return ENC.encode(write(value));
}

export function z32Decode(text, expectedBytes = 32) {
  assertC(typeof text === "string" && text.length === Math.ceil((expectedBytes * 8) / 5), "invalid z32 length");
  const out = new Uint8Array(expectedBytes);
  let buf = 0, bits = 0, pos = 0;
  for (let i = 0; i < text.length; i++) {
    const idx = Z32.indexOf(text[i]);
    assertC(idx >= 0, "invalid z32 char");
    buf = (buf << 5) | idx; bits += 5;
    if (bits >= 8) { bits -= 8; out[pos++] = (buf >>> bits) & 0xff; }
  }
  assertC((bits === 0 || (buf & ((1 << bits) - 1)) === 0) && pos === expectedBytes, "invalid z32 trailing bits");
  return out;
}

export function crockfordEncodeHashId(digest16) {
  assertC(digest16.length === 16, "expected 16 bytes for HashId");
  let out = "", buf = 0, bits = 0;
  for (const b of digest16) {
    buf = (buf << 8) | b; bits += 8;
    while (bits >= 5) { bits -= 5; out += CROCK[(buf >>> bits) & 0x1f]; }
  }
  if (bits > 0) out += CROCK[(buf << (5 - bits)) & 0x1f];
  return out;
}

export function crockfordDecodeTimestampId(tsId) {
  assertC(isValidTimestampId(tsId), "invalid TimestampId");
  let val = 0n;
  for (let i = 0; i < tsId.length; i++) {
    const idx = CROCK.indexOf(tsId[i]);
    assertC(idx >= 0, "invalid Crockford char");
    val = (val << 5n) | BigInt(idx);
  }
  assertC((val & 1n) === 0n, "non-zero TimestampId dangling bit");
  const micros = val >> 1n;
  assertC(micros <= BigInt(Number.MAX_SAFE_INTEGER), "TimestampId exceeds Number.MAX_SAFE_INTEGER");
  return Number(micros);
}

export function decodeCanonicalEd25519Sig(sigStr) {
  assertC(typeof sigStr === "string" && sigStr.length === 86 && CANONICAL_SIG_LAST.includes(sigStr[85]), "non-canonical 86-char Base64url signature");
  const raw = Buffer.from(sigStr, "base64url");
  assertC(raw.length === 64 && raw.toString("base64url") === sigStr, "Base64url signature failed canonical round-trip");
  return new Uint8Array(raw);
}

function bytesLeToBigInt(bytes, maskTopBit = false) {
  let acc = 0n;
  for (let i = bytes.length - 1; i >= 0; i--) acc = (acc << 8n) | BigInt(i === bytes.length - 1 && maskTopBit ? bytes[i] & 0x7f : bytes[i]);
  return acc;
}

export function ed25519VerifyStrict(pk32, sig64, msg) {
  assertC(pk32.length === 32 && sig64.length === 64, "bad Ed25519 key or sig size");
  const r32 = sig64.subarray(0, 32), s32 = sig64.subarray(32, 64);
  assertC(bytesLeToBigInt(pk32, true) < ED25519_P && bytesLeToBigInt(r32, true) < ED25519_P, "non-canonical Ed25519 point y >= p");
  assertC(!ED25519_TORSION_HEX.has(Buffer.from(pk32).toString("hex")) && !ED25519_TORSION_HEX.has(Buffer.from(r32).toString("hex")), "rejected small-order Ed25519 torsion point");
  assertC(bytesLeToBigInt(s32, false) < ED25519_L, "non-canonical Ed25519 scalar S >= L");
  const keyObj = createPublicKey({ key: Buffer.concat([ED25519_SPKI_PREFIX, Buffer.from(pk32)]), format: "der", type: "spki" });
  assertC(cryptoVerify(null, Buffer.from(msg), keyObj, Buffer.from(sig64)), "Ed25519 signature verification failed");
}

export const recordCanonicalBlake3 = (record) => blake3Hex(canonicalizeJcs(record));

export function computeBundleMerkleBlake3(entries) {
  assertC(Array.isArray(entries) && entries.length > 0, "bundle entries must be non-empty");
  checkBundlePathCollisions(entries.map((e) => e?.relative_path), false);
  const sorted = [...entries].sort((a, b) => Buffer.compare(Buffer.from(a.relative_path, "utf8"), Buffer.from(b.relative_path, "utf8")));
  let lines = "";
  for (const e of sorted) {
    assertC(Number.isSafeInteger(e.byte_length) && e.byte_length >= 0 && HEX64_RE.test(e.sha256) && HEX64_RE.test(e.blake3), `invalid bundle entry digests for '${e.relative_path}'`);
    lines += `${e.relative_path}\t${e.byte_length}\t${e.sha256}\t${e.blake3}\n`;
  }
  return blake3Hex(lines);
}

export function computeDatasetId(authorPubkey, projectSlug, shardsMerkleHex) {
  assertC(isValidPubkyId(authorPubkey) && isValidSlugId(projectSlug) && typeof shardsMerkleHex === "string" && HEX64_RE.test(shardsMerkleHex), "invalid author_pubkey, project_slug, or shards_merkle_blake3");
  const pre = Buffer.concat([
    Buffer.from(DATASET_ID_DOMAIN), Buffer.from(authorPubkey, "utf8"), Buffer.from([0]),
    Buffer.from(projectSlug, "utf8"), Buffer.from([0]), Buffer.from(shardsMerkleHex, "hex"),
  ]);
  return crockfordEncodeHashId(blake3(pre).subarray(0, 16));
}

export function computeDatasetUrn(authorPubkey, projectSlug, datasetId) {
  assertC(isValidPubkyId(authorPubkey) && isValidSlugId(projectSlug) && isValidHashId(datasetId), "invalid DatasetUrn components");
  return `urn:common-knowledge:dataset:${authorPubkey}/${projectSlug}/${datasetId}`;
}

export function verifyDatasetRoleProfile(rec) {
  assertC(isObj(rec) && rec.schema_version === "common-knowledge.dataset.v1", "expected DatasetManifest for role validation"); const role = rec.dataset_role ?? "training_corpus", oracle = rec.eval_oracle_suite;
  assertC(typeof role === "string" && DATASET_ROLES.includes(role) && Array.isArray(rec.shards) && rec.shards.length > 0, `invalid dataset_role '${role}' or empty shards`);
  if (role === "eval_oracle_suite") { const req = ["suite_id", "task_count", "oracle_manifest_sha256", "oracle_manifest_blake3", "sealed_pool_digest_sha256", "allow_network"]; checkClosedKeys(oracle, req, new Set([...req, "retrieval_index_sha256"]), "eval_oracle_suite"); assertC(isValidSlugId(oracle.suite_id) && oracle.allow_network === false && Number.isInteger(oracle.task_count) && oracle.task_count >= 1 && oracle.task_count <= 1_000_000 && ["oracle_manifest_sha256", "oracle_manifest_blake3", "sealed_pool_digest_sha256"].every((k) => typeof oracle[k] === "string" && HEX64_RE.test(oracle[k])) && (oracle.retrieval_index_sha256 === undefined || (typeof oracle.retrieval_index_sha256 === "string" && HEX64_RE.test(oracle.retrieval_index_sha256))), "invalid eval_oracle_suite"); }
  else assertC(oracle === undefined, "eval_oracle_suite metadata forbidden unless dataset_role === 'eval_oracle_suite'");
  if (role === "documentation_bundle") assertC(rec.shards.some((s) => typeof s?.relative_path === "string" && [".md", ".txt", ".rst", ".html", ".json", ".jsonl"].some((e) => s.relative_path.toLowerCase().endsWith(e))), "documentation_bundle requires a documentation shard");
  if (role === "selection_report") assertC(isObj(rec.selection_report_file), "selection_report requires selection_report_file");
}

export function verifyDatasetIdentity(rec) {
  assertC(isObj(rec) && rec.schema_version === "common-knowledge.dataset.v1", "expected DatasetManifest for dataset identity verification");
  const expectedMerkle = computeBundleMerkleBlake3(rec.shards);
  assertC(rec.shards_merkle_blake3 === expectedMerkle, "DatasetManifest shards_merkle_blake3 mismatch");
  const expectedId = computeDatasetId(rec.author_pubkey, rec.project_slug, expectedMerkle);
  assertC(rec.dataset_id === expectedId, `DatasetManifest dataset_id mismatch: expected '${expectedId}', got '${rec.dataset_id}'`);
  const expectedUrn = computeDatasetUrn(rec.author_pubkey, rec.project_slug, expectedId);
  assertC(rec.dataset_urn === expectedUrn, `DatasetManifest dataset_urn mismatch: expected '${expectedUrn}', got '${rec.dataset_urn}'`);
  verifyDatasetRoleProfile(rec);
}

function verifyCompactSig(sigObj, expectedSigner, domain, bodyObj, label) {
  assertC(hasExactKeys(sigObj, COMPACT_SIG_KEYS) && sigObj.alg === "Ed25519" && sigObj.canonicalization === "JCS-RFC8785" && sigObj.signer === expectedSigner, `${label} metadata or signer mismatch`);
  const jcs = canonicalizeJcs(bodyObj), pre = new Uint8Array(domain.length + jcs.length);
  pre.set(domain, 0); pre.set(jcs, domain.length);
  ed25519VerifyStrict(z32Decode(expectedSigner, 32), decodeCanonicalEd25519Sig(sigObj.sig), pre);
}

export function verifyMirrorChallengeProof(rec) {
  assertIjsonSafeIntegers(rec);
  assertC(isObj(rec) && rec.schema_version === "common-knowledge.contribution.v1" && rec.kind === "mirror_receipt", "record is not a mirror_receipt ContributionRecord");
  const proof = rec.bep52_challenge_proof;
  assertC(isObj(proof), "missing bep52_challenge_proof");
  const ch = proof.challenger_pubkey;
  assertC(isValidPubkyId(ch), "invalid challenger_pubkey");
  assertC(ch !== rec.author_pubkey && ch !== rec.mirror_operator, "self-challenged mirror_receipt forbidden");
  assertC(typeof proof.target_record_blake3 === "string" && proof.target_record_blake3 === rec.target_record_blake3, "mirror_receipt challenge target_record_blake3 mismatch");
  const { issued_at: iss, expires_at: exp, verified_at: ver } = proof, cre = rec.created_at;
  assertC(isStrictSafeIntField(proof, "issued_at") && isStrictSafeIntField(proof, "expires_at") && isStrictSafeIntField(rec, "created_at"), "mirror_receipt challenge timestamps must be integers");
  assertC(exp > iss && exp - iss <= MAX_MIRROR_CHALLENGE_WINDOW_MICROS && cre >= iss && cre <= exp, "mirror_receipt outside challenge validity window");
  if (ver !== undefined) assertC(isStrictSafeIntField(proof, "verified_at") && ver >= iss && ver <= exp, "mirror_receipt verified_at outside challenge validity window");
  assertC(typeof proof.challenge_nonce === "string" && HEX64_RE.test(proof.challenge_nonce) && typeof proof.endpoint_uri === "string", "invalid mirror_receipt challenge_nonce or endpoint_uri");
  verifyCompactSig(proof.challenger_signature, ch, MIRROR_CHALLENGE_SIG_DOMAIN, {
    challenger_pubkey: ch, challenge_nonce: proof.challenge_nonce, target_record_blake3: proof.target_record_blake3,
    endpoint_uri: proof.endpoint_uri, issued_at: iss, expires_at: exp,
  }, "challenger_signature");
}

export function verifyPublicRecordObject(rec, fetchedUri = null, nowUnixUs = undefined) {
  assertIjsonSafeIntegers(rec);
  assertC(isObj(rec), "record must be a JSON object");
  const effectiveNow = resolveNowUnixUs(nowUnixUs), sig = rec.signature;
  assertC(hasExactKeys(sig, SIG_KEYS) && sig.alg === "Ed25519" && sig.canonicalization === "JCS-RFC8785", "signature envelope failed closed-world 6-key schema check");
  const author = rec.author_pubkey, signer = sig.signer, path = sig.canonical_storage_path;
  assertC(isValidPubkyId(author) && signer === author, "signature.signer != author_pubkey");
  const expectedUri = `pubky://${author}${path}`;
  assertC(fetchedUri === null || fetchedUri === expectedUri, `fetched_uri mismatch: got '${fetchedUri}', expected '${expectedUri}'`);
  const parsed = parseCanonicalStoragePath(path);
  assertC(rec.schema_version === parsed.schemaVersion, "schema_version does not match canonical_storage_path");
  for (const [k, v] of Object.entries(parsed.params)) assertC(rec[k] === v, `path param '${k}' disagrees with record body`);
  const created = rec.created_at;
  assertC(isStrictSafeIntField(rec, "created_at") && created >= MIN_TIMESTAMP_MICROS, "created_at below minimum");
  if (rec.updated_at !== undefined && rec.updated_at !== null) assertC(isStrictSafeIntField(rec, "updated_at") && rec.updated_at >= created, "updated_at < created_at");
  assertC(created <= effectiveNow + MAX_FUTURE_SKEW_MICROS, "created_at exceeds now + 2h");
  if (parsed.params.step_bucket) {
    const stepKey = rec.global_step !== undefined ? "global_step" : "target_step";
    assertC(isStrictSafeIntField(rec, stepKey) && stepBucket(rec[stepKey]) === parsed.params.step_bucket, "step_bucket mismatch");
  }
  if (parsed.params.day_bucket) assertC(dayBucket(created) === parsed.params.day_bucket, "day_bucket mismatch");
  const tidKey = {
    "common-knowledge.experiment.v1": "experiment_id", "common-knowledge.checkpoint.v1": "checkpoint_id",
    "common-knowledge.contribution.v1": "timestamp_id", "common-knowledge.attestation.v1": "timestamp_id", "common-knowledge.fork.v1": "timestamp_id",
    "common-knowledge.key-rotation.v1.1": "rotation_id", "common-knowledge.key-delegation.v1.1": "delegation_id",
  }[parsed.schemaVersion];
  if (tidKey) assertC(crockfordDecodeTimestampId(rec[tidKey]) === created, "TimestampId != created_at");

  const body = Object.create(null);
  for (const [k, v] of Object.entries(rec)) if (k !== "signature") body[k] = v;
  const jcsBytes = canonicalizeJcs(body);
  assertC(blake3Hex(jcsBytes) === sig.payload_blake3, "payload_blake3 mismatch");
  const pathBytes = ENC.encode(path), pre = new Uint8Array(RECORD_SIG_DOMAIN.length + pathBytes.length + 1 + jcsBytes.length);
  pre.set(RECORD_SIG_DOMAIN, 0); pre.set(pathBytes, RECORD_SIG_DOMAIN.length);
  pre[RECORD_SIG_DOMAIN.length + pathBytes.length] = 0; pre.set(jcsBytes, RECORD_SIG_DOMAIN.length + pathBytes.length + 1);
  ed25519VerifyStrict(z32Decode(signer, 32), decodeCanonicalEd25519Sig(sig.sig), pre);
  if (parsed.schemaVersion === "common-knowledge.dataset.v1") verifyDatasetIdentity(rec);
  if (parsed.schemaVersion === "common-knowledge.contribution.v1" && rec.kind === "mirror_receipt") verifyMirrorChallengeProof(rec);
  if (parsed.schemaVersion === "common-knowledge.key-rotation.v1.1") verifyKeyRotationRecordSemantics(rec);
  if (parsed.schemaVersion === "common-knowledge.key-delegation.v1.1") verifyKeyDelegationRecordSemantics(rec);
  return { record: rec, parsedPath: parsed, recordUri: expectedUri, recordBlake3: recordCanonicalBlake3(rec) };
}

export function verifyFetchedPublicRecord(rawBytes, fetchedUri, nowUnixUs = undefined) {
  assertC(typeof fetchedUri === "string" && fetchedUri.length > 0 && [...fetchedUri].length <= MAX_URI_CODEPOINTS, "fetched_uri is required and must be <= 1,024 code points");
  const { record, parsedPath, recordBlake3 } = verifyPublicRecordObject(parseStrictIJson(rawBytes), fetchedUri, nowUnixUs);
  return { record, parsedPath, recordBlake3 };
}

function extractOptStringField(obj, field) {
  const val = obj?.[field];
  if (val === undefined || val === null) return null;
  assertC(typeof val === "string" && val.length > 0, `${field} must be a non-empty string or null`);
  return val;
}

export function verifyPublisherDelegation(del, expectedCoord, record, requiredRole, revokedIds = null) {
  assertIjsonSafeIntegers(del);
  assertIjsonSafeIntegers(record);
  assertC(hasExactKeys(del, DELEGATION_KEYS) && del.schema_version === "common-knowledge.delegation.v1" && isValidTimestampId(del.delegation_id), "PublisherDelegation failed closed-world schema check");
  assertC(!(revokedIds && revokedIds.has(del.delegation_id)), `PublisherDelegation '${del.delegation_id}' is revoked`);
  const delExpUri = extractOptStringField(del, "experiment_uri");
  const delExpB3 = extractOptStringField(del, "experiment_record_blake3");
  const recExpUri = extractOptStringField(record, "experiment_uri");
  const recExpB3 = extractOptStringField(record, "experiment_record_blake3");
  assertC((delExpUri === null) === (delExpB3 === null) && (recExpUri === null) === (recExpB3 === null), "PublisherDelegation experiment_uri/experiment_record_blake3 mismatch");
  assertC(
    del.coordinator_pubkey === expectedCoord && del.delegate_pubkey === record.author_pubkey
    && del.project_uri === record.project_uri && del.project_record_blake3 === record.project_record_blake3
    && delExpUri === recExpUri && delExpB3 === recExpB3,
    "PublisherDelegation binding mismatch",
  );
  assertC(Array.isArray(del.allowed_roles) && del.allowed_roles.length > 0, "PublisherDelegation missing allowed_roles");
  const rset = new Set();
  for (const r of del.allowed_roles) { assertC((r === "checkpoint" || r === "release") && !rset.has(r), "invalid allowed_roles in PublisherDelegation"); rset.add(r); }
  assertC(rset.has(requiredRole), "PublisherDelegation missing required role");
  const { created_at: created } = record, { not_before: nb, expires_at: exp } = del;
  assertC(isStrictSafeIntField(record, "created_at") && isStrictSafeIntField(del, "not_before") && isStrictSafeIntField(del, "expires_at") && nb <= exp && created >= nb && created <= exp, "record created_at outside PublisherDelegation validity window");
  const body = Object.create(null);
  for (const [k, v] of Object.entries(del)) if (k !== "coordinator_signature") body[k] = v;
  verifyCompactSig(del.coordinator_signature, expectedCoord, DELEGATION_SIG_DOMAIN, body, "PublisherDelegation coordinator_signature");
}

export function verifyMetadataTorrentDescriptor(desc, authorizedPublishers) {
  assertC(isObj(desc), "MTD must be object");
  assertIjsonSafeIntegers(desc);
  const publisher = desc.publisher_pubkey, records = desc.records;
  assertC(typeof publisher === "string" && authorizedPublishers?.has(publisher), "unauthorized MTD publisher");
  assertC(typeof desc.project_uri === "string" && isStrictSafeIntField(desc, "created_at") && isStrictSafeIntField(desc, "piece_length"), "invalid MTD fields");
  assertC(Array.isArray(records) && records.length > 0, "empty MTD");
  let prev = null;
  for (const entry of records) {
    assertC(isObj(entry), "invalid MTD record");
    const path = entry.canonical_storage_path;
    assertC(typeof path === "string" && isStrictSafeIntField(entry, "byte_length"), "invalid MTD record");
    const cur = Buffer.from(path, "utf8");
    assertC(prev === null || Buffer.compare(prev, cur) < 0, "MTD paths not ascending unique");
    prev = cur;
  }
  const topic = createHash("sha256").update(Buffer.from("common-knowledge-project-dht-v1\0", "utf8")).update(desc.project_uri, "utf8").digest("hex").slice(0, 40);
  assertC(desc.project_dht_topic_hex === topic, "MTD topic mismatch");
  const body = Object.create(null);
  for (const [k, v] of Object.entries(desc)) if (k !== "publisher_signature") body[k] = v;
  verifyCompactSig(desc.publisher_signature, publisher, METADATA_TORRENT_SIG_DOMAIN, body, "MetadataTorrentDescriptor");
}

function verifyProjBinding(rec, proj, nowUnixUs) {
  assertC(proj && proj.schema_version === "common-knowledge.project.v1", "verified ProjectRecord required for publisher authorization");
  const { recordUri: uri, recordBlake3: b3 } = verifyPublicRecordObject(proj, null, nowUnixUs);
  assertC(rec.project_uri === uri && rec.project_record_blake3 === b3, "project_uri/project_record_blake3 binding mismatch");
  return { uri, b3, author: proj.author_pubkey };
}

function isDirectOrRotatedPrincipal(rec, principal, keyGraph) {
  if (!keyGraph) return rec.author_pubkey === principal;
  try {
    const m = keyGraph.resolveRecordAuthority(rec, principal).mode;
    return m === "direct" || m === "rotated";
  } catch {
    return false;
  }
}

function verifyExpBinding(rec, projUri, projB3, projAuthor, exp, nowUnixUs, keyGraph = null) {
  assertC(exp && exp.schema_version === "common-knowledge.experiment.v1", "verified ExperimentRecord required for publisher authorization");
  const { recordUri: euri, recordBlake3: eb3 } = verifyPublicRecordObject(exp, null, nowUnixUs);
  assertC(
    isDirectOrRotatedPrincipal(exp, projAuthor, keyGraph)
    && exp.project_uri === projUri && exp.project_record_blake3 === projB3
    && rec.experiment_uri === euri && rec.experiment_record_blake3 === eb3,
    "ExperimentRecord binding mismatch",
  );
  return exp.coordinator_pubkey;
}

function verifyCkptSigner(ckpt, coord, explicitDel, revokedIds, keyGraph = null) {
  const emb = ckpt.publisher_delegation ?? null;
  if (explicitDel != null && emb != null) assertC(JSON.stringify(explicitDel) === JSON.stringify(emb), "explicit delegation disagrees with embedded publisher_delegation");
  const del = explicitDel ?? emb;
  if (isDirectOrRotatedPrincipal(ckpt, coord, keyGraph) && del == null) return;
  if (del != null) { verifyPublisherDelegation(del, coord, ckpt, "checkpoint", revokedIds); return; }
  throw new CryptoError("unauthorized CheckpointManifest publisher");
}

export function verifyPublisherAuthorization(rec, ctx = {}, depth = 0, visited = new Set()) {
  assertC(depth <= 8, "parent_release lineage depth exceeded");
  const resolveRec = typeof ctx.resolveRecord === "function" ? (u) => (typeof u === "string" ? ctx.resolveRecord(u) ?? null : null) : () => null;
  const effectiveNow = resolveNowUnixUs(ctx.nowUnixUs);
  const { recordUri: recUri } = verifyPublicRecordObject(rec, null, effectiveNow);
  assertC(!visited.has(recUri), "parent_release lineage cycle detected");
  const nextVisited = new Set(visited); nextVisited.add(recUri);

  const project = ctx.project ?? resolveRec(rec.project_uri);
  const experiment = ctx.experiment ?? resolveRec(rec.experiment_uri);
  const parentCheckpoint = ctx.parentCheckpoint ?? resolveRec(rec.parent_checkpoint_uri);
  const parentRelease = ctx.parentRelease ?? resolveRec(rec.parent_release_uri);
  const revokedDelegationIds = ctx.revokedDelegationIds ?? null;
  const keyGraph = ctx.keyGraph ?? null;
  const p = verifyProjBinding(rec, project, effectiveNow);
  const del = rec.publisher_delegation ?? null;

  if (rec.schema_version === "common-knowledge.checkpoint.v1") {
    const coord = verifyExpBinding(rec, p.uri, p.b3, p.author, experiment, effectiveNow, keyGraph);
    verifyCkptSigner(rec, coord, null, revokedDelegationIds, keyGraph);
    const { checkpoint_seq: seq, global_step: step } = rec;
    assertC(isStrictSafeIntField(rec, "checkpoint_seq") && isStrictSafeIntField(rec, "global_step") && seq >= 0 && step >= 0, "invalid checkpoint_seq or global_step");
    const pu = rec.parent_checkpoint_uri ?? null, pb = rec.parent_checkpoint_blake3 ?? null, pm = rec.parent_bundle_merkle_blake3 ?? null;
    if (seq === 0) {
      assertC(step === 0 && pu === null && pb === null && pm === null && parentCheckpoint === null, "invalid genesis CheckpointManifest");
      return;
    }
    assertC(parentCheckpoint && parentCheckpoint.schema_version === "common-knowledge.checkpoint.v1", "verified parent CheckpointManifest required");
    const parInfo = verifyPublicRecordObject(parentCheckpoint, null, effectiveNow);
    assertC(pu === parInfo.recordUri && pb === parInfo.recordBlake3 && pm === parentCheckpoint.bundle_merkle_blake3, "parent CheckpointManifest URI/hash mismatch");
    if (parentCheckpoint.project_uri === rec.project_uri && parentCheckpoint.experiment_uri === rec.experiment_uri) {
      const pp = verifyProjBinding(parentCheckpoint, project, effectiveNow);
      verifyCkptSigner(parentCheckpoint, verifyExpBinding(parentCheckpoint, pp.uri, pp.b3, pp.author, experiment, effectiveNow, keyGraph), null, revokedDelegationIds, keyGraph);
      assertC(isStrictSafeIntField(parentCheckpoint, "checkpoint_seq") && isStrictSafeIntField(parentCheckpoint, "global_step") && parentCheckpoint.checkpoint_seq + 1 === seq && step > parentCheckpoint.global_step, "non-monotonic CheckpointManifest seq/step");
      return;
    }
    assertC(ctx.allowForkAnchor, "parent CheckpointManifest belongs to different project/experiment");
    assertC(parentCheckpoint.project_uri !== rec.project_uri, "fork anchor must cross projects");
    const pp = verifyProjBinding(parentCheckpoint, ctx.parentProject ?? resolveRec(parentCheckpoint.project_uri), effectiveNow);
    verifyCkptSigner(parentCheckpoint, verifyExpBinding(parentCheckpoint, pp.uri, pp.b3, pp.author, ctx.parentExperiment ?? resolveRec(parentCheckpoint.experiment_uri), effectiveNow, keyGraph), null, revokedDelegationIds, keyGraph);
    assertC(seq === 1 && step >= parentCheckpoint.global_step, "invalid fork anchor lineage");
    return;
  }

  if (rec.schema_version === "common-knowledge.release.v1") {
    const pru = rec.parent_release_uri ?? null, prb = rec.parent_release_blake3 ?? null, prs = rec.parent_artifact_sha256 ?? null;
    if (pru !== null) {
      assertC(parentRelease && parentRelease.schema_version === "common-knowledge.release.v1", "verified parent ReleaseRecord required");
      const prInfo = verifyPublicRecordObject(parentRelease, null, effectiveNow), arts = parentRelease.artifacts;
      const hasSha = Array.isArray(arts) && arts.every((a) => typeof a?.sha256 === "string") && arts.some((a) => a.sha256 === prs);
      assertC(pru === prInfo.recordUri && prb === prInfo.recordBlake3 && hasSha, "parent ReleaseRecord binding mismatch");
      const prProj = (depth === 0 ? ctx.parentReleaseProject : null) ?? (parentRelease.project_uri === p.uri ? project : resolveRec(parentRelease.project_uri));
      const prExp = (depth === 0 ? ctx.parentReleaseExperiment : null)
        ?? (experiment && verifyPublicRecordObject(experiment, null, effectiveNow).recordUri === parentRelease.experiment_uri ? experiment : resolveRec(parentRelease.experiment_uri));
      verifyPublisherAuthorization(parentRelease, {
        project: prProj, experiment: prExp,
        parentCheckpoint: depth === 0 ? ctx.parentReleaseCheckpoint : resolveRec(parentRelease.source_checkpoint_uri),
        parentRelease: resolveRec(parentRelease.parent_release_uri),
        resolveRecord: ctx.resolveRecord, nowUnixUs: effectiveNow, revokedDelegationIds, keyGraph,
      }, depth + 1, nextVisited);
    } else assertC(prb === null && prs === null && parentRelease === null, "orphaned parent_release fields");
    if (rec.experiment_uri != null) {
      const coord = verifyExpBinding(rec, p.uri, p.b3, p.author, experiment, effectiveNow, keyGraph);
      if ((isDirectOrRotatedPrincipal(rec, p.author, keyGraph) || isDirectOrRotatedPrincipal(rec, coord, keyGraph)) && del == null) return;
      if (del != null) { verifyPublisherDelegation(del, coord, rec, "release", revokedDelegationIds); return; }
      throw new CryptoError("unauthorized trained ReleaseRecord publisher");
    }
    assertC(rec.experiment_record_blake3 == null, "untrained ReleaseRecord cannot carry experiment_record_blake3");
    if (isDirectOrRotatedPrincipal(rec, p.author, keyGraph) && del == null) return;
    if (del != null) { verifyPublisherDelegation(del, p.author, rec, "release", revokedDelegationIds); return; }
    throw new CryptoError("unauthorized untrained ReleaseRecord publisher");
  }
  throw new CryptoError(`unsupported schema '${rec.schema_version}' for publisher authorization`);
}

export function computeSocialTagId(uri, label) {
  const norm = typeof label === "string" ? label.normalize("NFC").trim().toLowerCase() : "";
  return crockfordEncodeHashId(blake3(`${uri}:${norm}`).subarray(0, 16));
}

const ROT_REQ = "schema_version rotation_id seq prev_rotation_blake3 mode created_at author_pubkey old_pubkey new_pubkey effective_at revoked_from recovery_pubkey revoked_delegation_id new_key_signature signature".split(" "), ROT_ALL = new Set([...ROT_REQ, "reason", "ext"]), DEL_REQ = "schema_version delegation_id created_at author_pubkey issuer_pubkey delegate_pubkey allowed_record_types not_before expires_at project_uri experiment_uri delegate_signature signature".split(" "), DEL_ALL = new Set([...DEL_REQ, "ext"]);
export const SCHEMA_TO_RECORD_TYPE = Object.freeze({ "common-knowledge.project.v1": "ProjectRecord", "common-knowledge.experiment.v1": "ExperimentRecord", "common-knowledge.dataset.v1": "DatasetManifest", "common-knowledge.checkpoint.v1": "CheckpointManifest", "common-knowledge.contribution.v1": "ContributionRecord", "common-knowledge.attestation.v1": "ReproductionAttestation", "common-knowledge.release.v1": "ReleaseRecord", "common-knowledge.fork.v1": "ForkRecord", "common-knowledge.key-rotation.v1.1": "KeyRotationRecord", "common-knowledge.key-delegation.v1.1": "KeyDelegationRecord" }), MAX_AUTHORITY_GRAPH_ROTATIONS = 4096, MAX_AUTHORITY_GRAPH_DELEGATIONS = 4096, MAX_ROTATION_CHAIN_DEPTH = 64;
const isUnixUs = (v) => typeof v === "number" && Number.isSafeInteger(v) && v >= MIN_TIMESTAMP_MICROS, isUnixUsField = (o, k) => isStrictSafeIntField(o, k) && o[k] >= MIN_TIMESTAMP_MICROS, checkClosedKeys = (o, req, all, lbl) => assertC(isObj(o) && req.every((k) => Object.hasOwn(o, k)) && Object.keys(o).every((k) => all.has(k)), `${lbl} keys mismatch`);
function verifyKeyRotationRecordSemantics(rec) {
  checkClosedKeys(rec, ROT_REQ, ROT_ALL, "KeyRotationRecord"); const { seq, mode, created_at: cAt, author_pubkey: author, old_pubkey: oldPk, new_pubkey: newPk } = rec;
  assertC(rec.schema_version === "common-knowledge.key-rotation.v1.1" && isUnixUsField(rec, "created_at") && isStrictSafeIntField(rec, "seq") && seq >= 1 && seq <= 1_000_000 && isValidPubkyId(oldPk) && ((seq === 1 && rec.prev_rotation_blake3 === null) || (seq > 1 && typeof rec.prev_rotation_blake3 === "string" && HEX64_RE.test(rec.prev_rotation_blake3))) && (rec.reason === undefined || (typeof rec.reason === "string" && [...rec.reason].length >= 1 && [...rec.reason].length <= 512)) && (rec.ext === undefined || isObj(rec.ext)), "invalid KeyRotationRecord");
  if (mode === "rotate") { assertC(author === oldPk && isValidPubkyId(newPk) && newPk !== oldPk && isUnixUsField(rec, "effective_at") && rec.effective_at >= cAt && rec.revoked_from === null && rec.revoked_delegation_id === null && (rec.recovery_pubkey === null || (isValidPubkyId(rec.recovery_pubkey) && rec.recovery_pubkey !== oldPk && rec.recovery_pubkey !== newPk)), "invalid rotate"); verifyCompactSig(rec.new_key_signature, newPk, KEY_ROTATION_NEW_KEY_DOMAIN, { schema_version: "common-knowledge.key-rotation.v1.1", rotation_id: rec.rotation_id, seq, old_pubkey: oldPk, new_pubkey: newPk, effective_at: rec.effective_at }, "new_key_signature"); }
  else if (mode === "revoke") assertC(newPk === null && rec.effective_at === null && rec.recovery_pubkey === null && rec.revoked_delegation_id === null && rec.new_key_signature === null && isUnixUsField(rec, "revoked_from") && typeof rec.reason === "string" && rec.reason.length > 0, "invalid revoke");
  else if (mode === "revoke_delegation") { assertC(author === oldPk && newPk === null && rec.effective_at === null && rec.recovery_pubkey === null && rec.new_key_signature === null && isValidTimestampId(rec.revoked_delegation_id) && isUnixUsField(rec, "revoked_from") && typeof rec.reason === "string" && rec.reason.length > 0, "invalid revoke_delegation"); if (isObj(rec.ext) && rec.ext.revoked_delegation_uri != null) { const ru = rec.ext.revoked_delegation_uri; assertC(typeof ru === "string" && ru.startsWith("pubky://") && isValidPubkyId(ru.slice(8, 60)), "bad revoked_delegation_uri"); const dp = parseCanonicalStoragePath(ru.slice(60)); assertC(dp.schemaVersion === "common-knowledge.key-delegation.v1.1" && dp.params.delegation_id === rec.revoked_delegation_id, "revoked_delegation_uri mismatch"); } if (isObj(rec.ext)) { for (const k of ["revoked_delegation_blake3", "revocation_target_blake3"]) if (rec.ext[k] != null) assertC(typeof rec.ext[k] === "string" && HEX64_RE.test(rec.ext[k]), `bad ${k}`); } }
  else throw new CryptoError(`unsupported mode '${mode}'`);
}
function verifyKeyDelegationRecordSemantics(rec) {
  checkClosedKeys(rec, DEL_REQ, DEL_ALL, "KeyDelegationRecord"); const { author_pubkey: author, issuer_pubkey: issuer, delegate_pubkey: delegate, created_at: cAt, not_before: nb, expires_at: exp, allowed_record_types: arts } = rec; let pSlug = null;
  assertC(rec.schema_version === "common-knowledge.key-delegation.v1.1" && isUnixUsField(rec, "created_at") && author === issuer && isValidPubkyId(issuer) && isValidPubkyId(delegate) && issuer !== delegate && Array.isArray(arts) && arts.length >= 1 && arts.length <= 2 && new Set(arts).size === arts.length && arts.every((rt) => typeof rt === "string" && ALLOWED_DELEGATED_RECORD_TYPES.includes(rt)) && isUnixUsField(rec, "not_before") && isUnixUsField(rec, "expires_at") && nb <= exp && (exp - nb) <= MAX_KEY_DELEGATION_TTL_MICROS && cAt <= exp && (rec.ext === undefined || isObj(rec.ext)), "invalid KeyDelegationRecord");
  if (rec.project_uri !== null) { assertC(typeof rec.project_uri === "string" && rec.project_uri.startsWith("pubky://") && isValidPubkyId(rec.project_uri.slice(8, 60)), "bad project_uri"); const pp = parseCanonicalStoragePath(rec.project_uri.slice(60)); assertC(pp.schemaVersion === "common-knowledge.project.v1", "bad project_uri"); pSlug = pp.params.project_slug; }
  if (rec.experiment_uri !== null) { assertC(rec.project_uri !== null && typeof rec.experiment_uri === "string" && rec.experiment_uri.startsWith("pubky://") && isValidPubkyId(rec.experiment_uri.slice(8, 60)), "bad experiment_uri"); const ep = parseCanonicalStoragePath(rec.experiment_uri.slice(60)); assertC(ep.schemaVersion === "common-knowledge.experiment.v1" && ep.params.project_slug === pSlug, "experiment_uri mismatch"); }
  verifyCompactSig(rec.delegate_signature, delegate, KEY_DELEGATION_COUNTERSIG_DOMAIN, { schema_version: "common-knowledge.key-delegation.v1.1", delegation_id: rec.delegation_id, issuer_pubkey: issuer, delegate_pubkey: delegate, allowed_record_types: arts, not_before: nb, expires_at: exp, project_uri: rec.project_uri, experiment_uri: rec.experiment_uri }, "delegate_signature");
}
export const verifyKeyRotationRecord = (rec, fetchedUri = null, nowUnixUs = undefined) => verifyPublicRecordObject(rec, fetchedUri, nowUnixUs).recordBlake3, verifyKeyDelegationRecord = (rec, fetchedUri = null, nowUnixUs = undefined) => verifyPublicRecordObject(rec, fetchedUri, nowUnixUs).recordBlake3;
export function buildKeyAuthorityGraphWithCache({ rotations = [], delegations = [], recoveryKeys = null, preCompromiseAnchors = null, nowUnixUs = undefined, preverified = null } = {}) {
  assertC(rotations.length <= MAX_AUTHORITY_GRAPH_ROTATIONS && delegations.length <= MAX_AUTHORITY_GRAPH_DELEGATIONS, "authority graph record budget exceeded");
  const rootOfKey = new Map(), successorOf = new Map(), effectiveFromKey = new Map(), revokedFromKey = new Map(), rootCompromiseCutoff = new Map(), recKeys = new Map(), anchors = new Set(preCompromiseAnchors ?? []), delegationsById = new Map(), delegationsByUri = new Map(), delegationsByDelegate = new Map(), revokedDelegations = new Map(), verifiedRotations = new Map(), rootOf = (pk) => rootOfKey.get(pk) ?? pk;
  for (const [k, v] of (recoveryKeys instanceof Map ? recoveryKeys.entries() : Object.entries(recoveryKeys ?? {}))) { assertC(isValidPubkyId(k) && isValidPubkyId(v) && k !== v, "bad recoveryKeys"); recKeys.set(k, v); }
  const verifiedRots = new Map(rotations.map((r) => [preverified?.get(r) ?? verifyKeyRotationRecord(r, null, nowUnixUs), r])), seenRS = new Set(), seenS1 = new Set(), usedKeys = new Set(), meta = new Map(), rotCat = new Map(), depthOf = new Map(), pendRd = [], authRd = new Set();
  for (const [b3, rot] of [...verifiedRots.entries()].sort((a, b) => ((a[1].mode !== "rotate") - (b[1].mode !== "rotate")) || (a[1].seq - b[1].seq) || (a[1].created_at - b[1].created_at) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))) {
    const { seq, mode, old_pubkey: oldPk, author_pubkey: author } = rot; let root = rootOf(oldPk), prevEff = null, prevMode = null;
    if (seq > 1) { const pr = verifiedRots.get(rot.prev_rotation_blake3), pm = meta.get(rot.prev_rotation_blake3); assertC(Boolean(pr && pm) && pr.seq + 1 === seq && (mode === "rotate" ? pm.mode === "rotate" : pm.mode !== "revoke") && oldPk === (pm.mode === "rotate" ? pr.new_pubkey : pr.old_pubkey) && !seenRS.has(`${pm.root}:${seq}`), "bad rotation chain"); root = pm.root; prevEff = pm.effAt; prevMode = pm.mode; seenRS.add(`${root}:${seq}`); }
    if (mode === "rotate") { const { new_pubkey: newPk, effective_at: effAt } = rot, dNew = (depthOf.get(root) ?? 0) + 1; assertC(dNew <= MAX_ROTATION_CHAIN_DEPTH && (seq > 1 || !seenS1.has(`${root}:r`)) && !successorOf.has(oldPk) && !usedKeys.has(newPk) && !rootOfKey.has(newPk) && (prevEff === null || effAt >= prevEff), "rotation fork/cycle/depth/eff"); if (seq === 1) seenS1.add(`${root}:r`); depthOf.set(root, dNew); rootOfKey.set(oldPk, root); rootOfKey.set(newPk, root); successorOf.set(oldPk, { newPk, effAt, seq, rotB3: b3 }); effectiveFromKey.set(newPk, { effAt, seq }); rotCat.set(oldPk, rot.created_at); usedKeys.add(oldPk); usedKeys.add(newPk); if (rot.recovery_pubkey !== null) recKeys.set(newPk, rot.recovery_pubkey); meta.set(b3, { root, effAt, mode: "rotate" }); }
    else { const rf = rot.revoked_from; if (!rootOfKey.has(oldPk)) rootOfKey.set(oldPk, root); if (mode === "revoke") { assertC((seq > 1 || !seenS1.has(`${root}:k:${oldPk}`)) && (author === oldPk || recKeys.get(oldPk) === author), "bad revoke"); if (seq === 1) seenS1.add(`${root}:k:${oldPk}`); revokedFromKey.set(oldPk, revokedFromKey.has(oldPk) ? Math.min(revokedFromKey.get(oldPk), rf) : rf); } else { const did = rot.revoked_delegation_id, ru = isObj(rot.ext) && typeof rot.ext.revoked_delegation_uri === "string" ? rot.ext.revoked_delegation_uri : null, rb = isObj(rot.ext) ? (typeof rot.ext.revoked_delegation_blake3 === "string" ? rot.ext.revoked_delegation_blake3 : (typeof rot.ext.revocation_target_blake3 === "string" ? rot.ext.revocation_target_blake3 : null)) : null, s1k = `${root}:d:${did}:${ru ?? ""}:${rb ?? ""}`; assertC(seq > 1 || !seenS1.has(s1k), "dup revoke_delegation"); if (seq === 1) seenS1.add(s1k); if (ru !== null) assertC(rootOf(ru.slice(8, 60)) === root, "cross-root revoked_delegation_uri"); pendRd.push({ b3, root, author, cAt: rot.created_at, did, rf, ru, rb, prd: prevMode === "revoke_delegation" ? rot.prev_rotation_blake3 : null }); } meta.set(b3, { root, effAt: prevEff, mode }); }
    verifiedRotations.set(b3, { root, mode, seq });
  }
  const q = [...revokedFromKey.entries()];
  for (let qi = 0; qi < q.length; qi++) { const [oldPk, rt] = q[qi], s = successorOf.get(oldPk); if (s && ((rotCat.get(oldPk) ?? s.effAt) >= rt || s.effAt >= rt || !anchors.has(s.rotB3))) { const pt = Math.min(rt, s.effAt); if (!revokedFromKey.has(s.newPk) || pt < revokedFromKey.get(s.newPk)) { revokedFromKey.set(s.newPk, pt); q.push([s.newPk, pt]); } } }
  for (const [pk, rt] of revokedFromKey.entries()) { const r = rootOf(pk); if (!rootCompromiseCutoff.has(r) || rt < rootCompromiseCutoff.get(r)) rootCompromiseCutoff.set(r, rt); }
  const checkActive = (pk, cAt, b3) => { if (revokedFromKey.has(pk)) assertC(cAt < revokedFromKey.get(pk) && anchors.has(b3), `signer ${pk} revoked`); if (successorOf.has(pk)) assertC(cAt < successorOf.get(pk).effAt, `signer ${pk} superseded`); if (effectiveFromKey.has(pk)) { const e = effectiveFromKey.get(pk); assertC(cAt >= e.effAt, `successor ${pk} premature`); return e.seq; } return 0; };
  for (const p of pendRd) { if (rootOf(p.author) !== p.root || (p.prd !== null && !authRd.has(p.prd))) continue; try { checkActive(p.author, p.cAt, p.b3); } catch { continue; } authRd.add(p.b3); const dk = `${p.root}:${p.did}`; (revokedDelegations.get(dk) ?? revokedDelegations.set(dk, []).get(dk)).push({ rf: p.rf, ru: p.ru, rb: p.rb }); }
  const dKeys = new Set(), vDels = delegations.map((d) => { const db3 = preverified?.get(d) ?? verifyKeyDelegationRecord(d, null, nowUnixUs); dKeys.add(d.delegate_pubkey); return [`pubky://${d.author_pubkey}${d.signature.canonical_storage_path}`, d, db3]; });
  for (const [uri, d, db3] of vDels) { assertC(!dKeys.has(d.issuer_pubkey), "transitive delegation"); const dk = `${rootOf(d.issuer_pubkey)}:${d.delegation_id}`; assertC(!delegationsById.has(dk) || delegationsById.get(dk).db3 === db3, "dup delegation_id"); delegationsById.set(dk, { d, db3 }); delegationsByUri.set(uri, { d, db3, uri }); (delegationsByDelegate.get(d.delegate_pubkey) ?? delegationsByDelegate.set(d.delegate_pubkey, []).get(d.delegate_pubkey)).push({ d, db3, uri }); }
  const checkDel = ({ d, db3, uri }, rec, rt, b3, expRoot) => { assertC(ALLOWED_DELEGATED_RECORD_TYPES.includes(rt), `KeyDelegationRecord cannot authorize ${rt}`); const author = rec.author_pubkey, cAt = rec.created_at, iRoot = rootOf(d.issuer_pubkey), rvs = revokedDelegations.get(`${iRoot}:${d.delegation_id}`); assertC(d.delegate_pubkey === author && (expRoot === null || iRoot === expRoot) && d.allowed_record_types.includes(rt) && cAt >= d.not_before && cAt <= d.expires_at && (d.project_uri === null || rec.project_uri === d.project_uri) && (d.experiment_uri === null || rec.experiment_uri === d.experiment_uri), "delegation mismatch"); if (rvs) { let mrf = null; for (const rv of rvs) if ((rv.ru === null || rv.ru === uri) && (rv.rb === null || rv.rb === db3) && (mrf === null || rv.rf < mrf)) mrf = rv.rf; if (mrf !== null) assertC(cAt < mrf && mrf > d.not_before && anchors.has(b3), "delegation revoked"); } checkActive(d.issuer_pubkey, d.created_at, db3); checkActive(author, cAt, b3); if (rootCompromiseCutoff.has(iRoot)) assertC(cAt < rootCompromiseCutoff.get(iRoot) && anchors.has(b3), "lineage compromised"); return { mode: "delegated", principalPubkey: iRoot, signerPubkey: author, delegationId: d.delegation_id, rotationSeq: 0 }; };
  const tryDels = (author, rec, rt, b3, expRoot) => { assertC(ALLOWED_DELEGATED_RECORD_TYPES.includes(rt), `KeyDelegationRecord cannot authorize ${rt}`); let last = null; for (const item of delegationsByDelegate.get(author) ?? []) { try { return checkDel(item, rec, rt, b3, expRoot); } catch (e) { last = e; } } throw last ?? new CryptoError("no matching delegation"); };
  const resolveRecordAuthority = (rec, expectedPrincipal = null) => {
    const rt = SCHEMA_TO_RECORD_TYPE[rec?.schema_version]; assertC(Boolean(rt), "bad schema_version"); const author = rec.author_pubkey, cAt = rec.created_at, b3 = recordCanonicalBlake3(rec), expRoot = expectedPrincipal !== null ? rootOf(expectedPrincipal) : null;
    if (rt === "KeyRotationRecord" && verifiedRotations.has(b3)) { const vm = verifiedRotations.get(b3); assertC(expRoot === null || vm.root === expRoot, "rotation principal mismatch"); if (vm.mode === "rotate" && revokedFromKey.has(author)) assertC(cAt < revokedFromKey.get(author) && anchors.has(b3), "revoked rotation signer"); else if (vm.mode === "revoke_delegation") { checkActive(author, cAt, b3); assertC(authRd.has(b3), "unauthorized revoke_delegation"); } return { mode: author === vm.root ? "direct" : "rotated", principalPubkey: vm.root, signerPubkey: author, delegationId: null, rotationSeq: vm.seq }; }
    if (isObj(rec.ext) && rec.ext.key_delegation_uri != null) { assertC(ALLOWED_DELEGATED_RECORD_TYPES.includes(rt), `KeyDelegationRecord cannot authorize ${rt}`); const item = typeof rec.ext.key_delegation_uri === "string" ? delegationsByUri.get(rec.ext.key_delegation_uri) : null; assertC(Boolean(item), "key_delegation_uri not found"); return checkDel(item, rec, rt, b3, expRoot); }
    const aRoot = rootOf(author); if (expRoot !== null) return aRoot === expRoot ? { mode: author === expectedPrincipal ? "direct" : "rotated", principalPubkey: expRoot, signerPubkey: author, delegationId: null, rotationSeq: checkActive(author, cAt, b3) } : tryDels(author, rec, rt, b3, expRoot);
    if (delegationsByDelegate.has(author) && ALLOWED_DELEGATED_RECORD_TYPES.includes(rt)) { try { return tryDels(author, rec, rt, b3, null); } catch {} }
    return { mode: author === aRoot ? "direct" : "rotated", principalPubkey: aRoot, signerPubkey: author, delegationId: null, rotationSeq: checkActive(author, cAt, b3) };
  };
  return { rootOf, rootOfKey, successorOf, effectiveFromKey, revokedFromKey, rootCompromiseCutoff, recoveryKeys: recKeys, delegationsById, delegationsByUri, delegationsByDelegate, revokedDelegations, verifiedRotations, preCompromiseAnchors: anchors, resolveRecordAuthority };
}
export const buildKeyAuthorityGraph = (opts = {}) => buildKeyAuthorityGraphWithCache({ ...opts, preverified: null }), resolveRecordAuthority = (graph, record, expectedPrincipal = null) => graph.resolveRecordAuthority(record, expectedPrincipal);
