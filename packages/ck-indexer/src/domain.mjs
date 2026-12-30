// SPDX-License-Identifier: Apache-2.0
// CommonKnowledgeDomain for @synonymdev/pubky-indexer 0.3.0: exact 3-stage hard-drop ingestion,
// Draft 2020-12 schema conformance, publisher authorization, sharded pagination, social collections/mutes,
// cursor rollback snapshots, validated DEL, and untrusted accelerator boundary.

import { blake3, blake3Base64 } from "./blake3.mjs";
import {
  ALLOWED_DELEGATED_RECORD_TYPES, buildKeyAuthorityGraphWithCache, computeBundleMerkleBlake3,
  computeSocialTagId, crockfordDecodeTimestampId, crockfordEncodeHashId, DATASET_ROLES,
  isValidHashId, isValidPubkyId, isValidSlugId, isValidTimestampId, MAX_FUTURE_SKEW_MICROS,
  MAX_URI_CODEPOINTS, MIN_TIMESTAMP_MICROS, parseCanonicalStoragePath, parseStrictIJson,
  recordCanonicalBlake3, resolveNowUnixUs, SCHEMA_TO_RECORD_TYPE, validateRecordArtifacts, verifyDatasetIdentity,
  verifyFetchedPublicRecord, verifyMirrorChallengeProof, verifyPublicRecordObject, verifyPublisherAuthorization,
} from "./crypto.mjs";
import { validateRecordSchema } from "./schema.mjs";
import { evaluateCatalogLicense, validateRecordSpdx } from "./spdx.mjs";

export const MAX_EVENT_STREAM_USERS = 50, MAX_EVENT_STREAM_PATHS = 5, DEFAULT_LIST_LIMIT = 1000;
export const MAX_BIGINT_CURSOR = 9_223_372_036_854_775_807n;
export const COMPACT_RECORD_MAX_BYTES = 65_536, MANIFEST_RECORD_MAX_BYTES = 524_288;
export const DEFAULT_MAX_HISTORY_SNAPSHOTS = 128, DEFAULT_CHECKPOINT_STRIDE = 16, DEFAULT_MAX_CHECKPOINT_SNAPSHOTS = 32;
export const DEFAULT_MAX_PENDING_RECORDS = 256, DEFAULT_MAX_PENDING_PER_AUTHOR = 16, DEFAULT_MAX_PENDING_PER_HOMESERVER = 64;
export const DEFAULT_PENDING_TTL_US = 3_600_000_000;
const MAX_COLLECTION_ITEMS = 100;
const MANIFEST_SCHEMAS = new Set(["common-knowledge.dataset.v1", "common-knowledge.checkpoint.v1", "common-knowledge.release.v1"]);

export const COMMON_KNOWLEDGE_PATH_GROUPS = Object.freeze([
  Object.freeze({ id: "ck_projects", paths: ["/pub/common-knowledge/v1/projects/"], history: "full", needsBody: "render" }),
  Object.freeze({ id: "ck_experiments", paths: ["/pub/common-knowledge/v1/experiments/"], history: "full", needsBody: "render" }),
  Object.freeze({ id: "ck_datasets", paths: ["/pub/common-knowledge/v1/datasets/"], history: "full", needsBody: "later" }),
  Object.freeze({ id: "ck_checkpoints", paths: ["/pub/common-knowledge/v1/checkpoints/"], history: "window", needsBody: "render" }),
  Object.freeze({ id: "ck_contributions", paths: ["/pub/common-knowledge/v1/contributions/"], history: "window", needsBody: "later" }),
  Object.freeze({ id: "ck_attestations", paths: ["/pub/common-knowledge/v1/attestations/"], history: "window", needsBody: "later" }),
  Object.freeze({ id: "ck_releases_forks", paths: ["/pub/common-knowledge/v1/releases/", "/pub/common-knowledge/v1/forks/"], history: "full", needsBody: "render" }),
  Object.freeze({ id: "ck_keys", paths: ["/pub/common-knowledge/v1/keys/rotations/", "/pub/common-knowledge/v1/keys/delegations/"], history: "full", needsBody: "render" }),
]);
export const PUBLIC_WOT_STREAM_PATHS = Object.freeze(["/pub/common-knowledge/v1/", "/pub/social/v1/follows/", "/pub/social/v1/tags/", "/pub/social/v1/posts/"]);
export const PRIVATE_OWNER_STREAM_PATHS = Object.freeze(["/priv/social/v1/mutes/", "/priv/common-knowledge/v1/state/"]);

const QUOTED_ETAG_RE = /^"([A-Za-z0-9+/]{43}=)"$/, UNQUOTED_B3_RE = /^([A-Za-z0-9+/]{43}=)$/;
const DECIMAL_BIGINT_RE = /^(?:0|[1-9][0-9]*)$/;
const SOCIAL_TAG_PATH_RE = /^\/pub\/social\/v1\/tags\/([0-9A-HJKMNP-TV-Z]{25}[048CGMRW])\.json$/;
const SOCIAL_FOLLOW_PATH_RE = /^\/pub\/social\/v1\/follows\/([ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo])\.json$/;
const LEGACY_FOLLOW_PATH_RE = /^\/pub\/pubky\.app\/follows\/([ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo])(?:\.json)?$/;
const SOCIAL_COL_PATH_RE = /^\/pub\/social\/v1\/collections\/([A-Za-z0-9_-]{1,64})\.json$/;
const SOCIAL_POST_PATH_RE = /^\/pub\/social\/v1\/posts\/([0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\/([0-9A-HJKMNP-TV-Z]{12}[02468ACEGJMPRTWY])\.json$/;
const SOCIAL_MUTE_PATH_RE = /^\/priv\/social\/v1\/mutes\/([ybndrfg8ejkmcpqxot1uwisza345h769]{51}[yo])\.json$/;
const FROZEN_WS = "\\u0009-\\u000d\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const FORBIDDEN_URI_RE = new RegExp(`[\\u0000-\\u001f\\u007f${FROZEN_WS}\\\\%?#]`);
const FORBIDDEN_TAG_LABEL_RE = new RegExp(`[\\u0000-\\u001f\\u007f${FROZEN_WS},:]`);
const RAW_CYPHER_RE = /\b(?:MATCH|CREATE|MERGE|DELETE|DETACH|CALL|LOAD\s+CSV|APOC\.|RETURN|UNION|WITH|SET|REMOVE|DROP|FOREACH|OPTIONAL|UNWIND)\b|[;]|\/\/|\/\*/i;
const RELEASE_KIND_RE = /^[a-z0-9_-]{1,32}$/, SPDX_FILTER_RE = /^[A-Za-z0-9.+-]{1,128}$/;
const COLLECTION_KEYS = new Set(["kind", "title", "content", "items", "created_at", "updated_at", "author_pubkey"]);
const CONTENT_OBJ_KEYS = new Set(["items", "title", "description", "body"]);
const MUTE_KEYS = new Set(["created_at", "mutee", "muted_pubkey", "reason"]);

export class IndexerError extends Error {
  constructor(message, opts = {}) {
    super(message); this.name = "IndexerError";
    if (opts.code) this.code = opts.code;
    if (opts.rolledBack !== undefined) this.rolledBack = opts.rolledBack;
    if (opts.restoredCursor !== undefined) this.restoredCursor = opts.restoredCursor;
    if (opts.hsKey !== undefined) this.hsKey = opts.hsKey;
    if (opts.requiresReseed !== undefined) this.requiresReseed = opts.requiresReseed;
    if (opts.oldestRetainedCursor !== undefined) this.oldestRetainedCursor = opts.oldestRetainedCursor;
    if (opts.incomingCursor !== undefined) this.incomingCursor = opts.incomingCursor;
    if (opts.lastCursor !== undefined) this.lastCursor = opts.lastCursor;
  }
}

const assertI = (ok, msg, opts) => { if (!ok) throw new IndexerError(msg, opts); };
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const toBytes = (raw) => (typeof raw === "string" ? new TextEncoder().encode(raw) : new Uint8Array(raw));
export const computeBlake3Etag = (bytes) => `"${blake3Base64(bytes)}"`;

export function matchesBlake3Hash(bytes, expectedHash) {
  if (typeof expectedHash !== "string" || expectedHash.length === 0) return false;
  const raw = toBytes(bytes);
  const qm = QUOTED_ETAG_RE.exec(expectedHash);
  if (qm) return blake3Base64(raw) === qm[1];
  const um = UNQUOTED_B3_RE.exec(expectedHash);
  if (um) return blake3Base64(raw) === um[1];
  return isValidHashId(expectedHash) && crockfordEncodeHashId(blake3(raw).subarray(0, 16)) === expectedHash;
}

export function parseNumericCursor(raw) {
  if (typeof raw === "number") {
    assertI(Number.isSafeInteger(raw) && raw >= 0, "unsafe or non-integer JS number cursor rejected (pass decimal string or BigInt)");
    return BigInt(raw);
  }
  const s = typeof raw === "bigint" ? raw.toString() : (typeof raw === "string" ? raw.trim() : "");
  assertI(DECIMAL_BIGINT_RE.test(s), `invalid non-decimal /events-stream cursor '${s}' (legacy Base32 rejected)`);
  const n = BigInt(s);
  assertI(n >= 0n && n <= MAX_BIGINT_CURSOR, `cursor '${s}' outside 0..=i64::MAX`);
  return n;
}

export function buildEventsStreamQuery({ users, cursor = null, paths = PUBLIC_WOT_STREAM_PATHS, limit = 1000, live = false, reverse = false }) {
  assertI(Array.isArray(users) && users.length >= 1 && users.length <= MAX_EVENT_STREAM_USERS, `users must contain 1..=${MAX_EVENT_STREAM_USERS} z32 pubkeys`);
  assertI(Array.isArray(paths) && paths.length >= 1 && paths.length <= MAX_EVENT_STREAM_PATHS, `paths must contain 1..=${MAX_EVENT_STREAM_PATHS} prefixes`);
  assertI(!(live && reverse), "combining live=true and reverse=true returns HTTP 400");
  assertI(Number.isInteger(limit) && limit >= 1 && limit <= 1000, "limit must be 1..=1000");

  let hasPriv = false;
  for (const p of paths) {
    assertI(typeof p === "string" && p.startsWith("/"), `invalid path prefix '${p}'`);
    if (p.startsWith("/priv/")) hasPriv = true;
  }
  assertI(!hasPriv || users.length === 1, "/priv/ event streams require exactly 1 owner user");

  const params = new URLSearchParams();
  let hasPerUserCursor = false;
  for (const u of users) {
    assertI(typeof u === "string", "user entry must be string");
    const parts = u.split(":");
    assertI(parts.length <= 2, `malformed user:cursor specifier '${u}'`);
    const [pk, perCur] = parts;
    assertI(!pk.startsWith("pubky") && isValidPubkyId(pk), `invalid z32 user '${pk}' (pubky-prefixed keys rejected)`);
    if (perCur !== undefined) {
      assertI(perCur.length > 0, `empty per-user cursor in '${u}'`);
      hasPerUserCursor = true;
      params.append("user", `${pk}:${parseNumericCursor(perCur)}`);
    } else params.append("user", pk);
  }
  if (cursor !== null) { assertI(!hasPerUserCursor, "global cursor cannot be combined with per-user :cursor"); params.set("cursor", parseNumericCursor(cursor).toString()); }
  for (const p of paths) params.append("path", p);
  params.set("limit", String(limit));
  if (live) params.set("live", "true");
  if (reverse) params.set("reverse", "true");
  return `/events-stream?${params.toString()}`;
}

export function buildListQuery({ path, limit = DEFAULT_LIST_LIMIT, cursor = null, shallow = false, reverse = false }) {
  assertI(typeof path === "string" && path.startsWith("/") && path.endsWith("/"), "list path must start and end with '/'");
  assertI(Number.isInteger(limit) && limit >= 1 && limit <= DEFAULT_LIST_LIMIT, `list limit must be 1..=${DEFAULT_LIST_LIMIT}`);
  const params = new URLSearchParams();
  if (shallow) params.set("shallow", "true");
  if (reverse) params.set("reverse", "true");
  params.set("limit", String(limit));
  if (cursor !== null && cursor !== undefined) { assertI(typeof cursor === "string" && cursor.length > 0, "invalid list cursor"); params.set("cursor", cursor); }
  return `${path}?${params.toString()}`;
}

function normalizeListPage(res) {
  if (res === null || res === undefined) return { notFound: true, entries: [] };
  if (Array.isArray(res)) return { notFound: false, entries: res };
  if (isObj(res)) {
    if (res.status === 404) return { notFound: true, entries: [] };
    if (Array.isArray(res.entries)) return { notFound: false, entries: res.entries };
    if (typeof res.body === "string") return { notFound: false, entries: res.body.split(/\r?\n/).map((l) => l.trim()).filter(Boolean) };
  }
  throw new IndexerError("invalid homeserver list page response");
}

export async function paginateHomeserverList({ dirPath, fetchPage, limit = DEFAULT_LIST_LIMIT, reverse = false, shallow = false, startCursor = null, maxPages = 1000 }) {
  assertI(typeof dirPath === "string" && dirPath.startsWith("/") && dirPath.endsWith("/"), "dirPath must start and end with '/'");
  assertI(typeof fetchPage === "function", "fetchPage callback is required");
  assertI(Number.isInteger(limit) && limit >= 1 && limit <= DEFAULT_LIST_LIMIT, `limit must be 1..=${DEFAULT_LIST_LIMIT}`);
  const entries = [], seen = new Set();
  let cursor = startCursor, pages = 0;
  while (pages < maxPages) {
    const query = buildListQuery({ path: dirPath, limit, cursor, shallow, reverse });
    const { notFound, entries: page } = normalizeListPage(await fetchPage({ path: dirPath, query, limit, reverse, shallow, cursor }));
    pages++;
    if (notFound || page.length === 0) break;
    let added = 0;
    for (const item of page) {
      assertI(typeof item === "string" && item.length > 0, "invalid listing entry");
      assertI(cursor === null || item !== cursor, "non-advancing exclusive list cursor repeated prior boundary");
      if (!seen.has(item)) { seen.add(item); entries.push(item); added++; }
    }
    const nextCursor = page[page.length - 1];
    assertI(cursor === null || (nextCursor !== cursor && added > 0), "non-advancing homeserver list cursor");
    cursor = nextCursor;
    if (page.length < limit) break;
  }
  return { entries, pages, lastCursor: cursor };
}

function normalizeShardDir(rawShard, collectionPath, pinnedPubkey) {
  assertI(typeof rawShard === "string" && rawShard.length > 0 && !FORBIDDEN_URI_RE.test(rawShard), `invalid shard listing entry '${rawShard}'`);
  assertI(!rawShard.endsWith("//"), `malformed trailing slash in shard entry '${rawShard}'`);
  const stripped = rawShard.endsWith("/") ? rawShard.slice(0, -1) : rawShard;
  assertI(stripped.length > 0, "empty shard listing entry");
  let fullDir, author = pinnedPubkey;
  if (stripped.startsWith("pubky://")) {
    const origin = parseAndBindOrigin(stripped, undefined);
    if (author !== null) assertI(origin.author === author, `cross-origin shard pubkey '${origin.author}' != '${author}'`);
    else author = origin.author;
    fullDir = `${origin.path}/`;
  } else {
    assertI(!stripped.includes("://") && !stripped.includes("//"), `invalid shard path '${rawShard}'`);
    const segs = (stripped.startsWith("/") ? stripped.slice(1) : stripped).split("/");
    for (const seg of segs) assertI(seg.length > 0 && seg !== "." && seg !== "..", `traversal or empty segment in shard '${rawShard}'`);
    fullDir = stripped.startsWith("/") ? `${stripped}/` : `${collectionPath}${stripped}/`;
  }
  assertI(fullDir.startsWith(collectionPath) && fullDir !== collectionPath, `shard '${fullDir}' escapes collection '${collectionPath}'`);
  return { fullDir, author };
}

export async function crawlShardedListing({ collectionPath, fetchPage, expectedPubkey = null, shardLimit = 10, pageLimit = DEFAULT_LIST_LIMIT, maxShards = 100, reverseShards = true, reverseEntries = false }) {
  assertI(typeof collectionPath === "string" && collectionPath.startsWith("/pub/common-knowledge/v1/") && collectionPath.endsWith("/") && !FORBIDDEN_URI_RE.test(collectionPath) && !collectionPath.includes("//"), "collectionPath must be a canonical /pub/common-knowledge/v1/.../ directory");
  for (const seg of collectionPath.slice(1, -1).split("/")) assertI(seg.length > 0 && seg !== "." && seg !== "..", "collectionPath contains traversal segment");
  if (expectedPubkey !== null && expectedPubkey !== undefined) assertI(isValidPubkyId(expectedPubkey), "invalid expectedPubkey");
  const disc = await paginateHomeserverList({ dirPath: collectionPath, fetchPage, limit: shardLimit, reverse: reverseShards, shallow: true, maxPages: Math.max(1, Math.ceil(maxShards / shardLimit)) });
  const shards = disc.entries.slice(0, maxShards), entries = [];
  let pinnedPubkey = expectedPubkey ?? null;
  for (const rawShard of shards) {
    const norm = normalizeShardDir(rawShard, collectionPath, pinnedPubkey);
    pinnedPubkey = norm.author;
    const out = await paginateHomeserverList({ dirPath: norm.fullDir, fetchPage, limit: pageLimit, reverse: reverseEntries, shallow: false });
    entries.push(...out.entries);
  }
  return { shards, entries };
}

export function parseEventsStreamFrame(frameText) {
  let type = null, uri = null, cursor = null, contentHash = null, eventTime = null;
  for (const rawLine of frameText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) type = line.slice(6).trim();
    else if (line.startsWith("data:")) {
      const p = line.slice(5).trim();
      if (p.startsWith("cursor:")) cursor = parseNumericCursor(p.slice(7).trim());
      else if (p.startsWith("content_hash:")) contentHash = p.slice(13).trim();
      else if (p.startsWith("event_time:")) eventTime = p.slice(11).trim();
      else if (p.startsWith("pubky://")) uri = p;
    }
  }
  assertI((type === "PUT" || type === "DEL") && uri && cursor !== null, "malformed /events-stream SSE frame");
  if (type === "PUT") assertI(contentHash && UNQUOTED_B3_RE.test(contentHash), "PUT event missing valid 44-char BLAKE3 content_hash");
  const rest = uri.slice("pubky://".length), slash = rest.indexOf("/");
  assertI(slash === 52 && isValidPubkyId(rest.slice(0, 52)), `invalid pubky:// URI in event '${uri}'`);
  return { type, uri, author: rest.slice(0, 52), path: rest.slice(52), cursor, contentHash, eventTime };
}

function normalizeRollbackConfig(opts = {}) {
  const maxHistorySnapshots = opts.maxHistorySnapshots ?? DEFAULT_MAX_HISTORY_SNAPSHOTS;
  const checkpointStride = opts.checkpointStride ?? DEFAULT_CHECKPOINT_STRIDE;
  const maxCheckpointSnapshots = opts.maxCheckpointSnapshots ?? DEFAULT_MAX_CHECKPOINT_SNAPSHOTS;
  assertI(Number.isInteger(maxHistorySnapshots) && maxHistorySnapshots >= 1 && maxHistorySnapshots <= 4096, "maxHistorySnapshots must be 1..=4096");
  assertI(Number.isInteger(checkpointStride) && checkpointStride >= 1 && checkpointStride <= 256, "checkpointStride must be 1..=256");
  assertI(Number.isInteger(maxCheckpointSnapshots) && maxCheckpointSnapshots >= 0 && maxCheckpointSnapshots <= 512, "maxCheckpointSnapshots must be 0..=512");
  return { maxHistorySnapshots, checkpointStride, maxCheckpointSnapshots };
}

function listRetainedEntries(rec) {
  if (!rec) return [];
  const byCursor = new Map();
  for (const cp of rec.checkpoints) byCursor.set(cp.cursor, cp);
  for (const r of rec.recent) byCursor.set(r.cursor, r);
  return [...byCursor.values()].sort((a, b) => (a.cursor < b.cursor ? -1 : (a.cursor > b.cursor ? 1 : 0)));
}

function pushHistoryWindow(rec, entry, cfg, recentCap, cloneEntry = (x) => x) {
  rec.eventCount += 1;
  rec.recent.push(entry);
  if (cfg.maxCheckpointSnapshots > 0 && rec.eventCount % cfg.checkpointStride === 0) {
    rec.checkpoints.push(cloneEntry(entry));
    if (rec.checkpoints.length > cfg.maxCheckpointSnapshots) { rec.checkpoints.shift(); rec.evicted = true; }
  }
  if (rec.recent.length > recentCap) { rec.recent.shift(); rec.evicted = true; }
}

function throwIfReseedPending(reseedMap, hsKey) {
  const existing = reseedMap.get(hsKey);
  if (existing) {
    throw new IndexerError(`homeserver '${hsKey}' requires explicit cursor reseed before ingesting further events`, {
      code: "CURSOR_RESEED_REQUIRED", requiresReseed: true, rolledBack: false, hsKey, ...existing,
    });
  }
}

function resolveRollbackTarget(rec, cursor, prevCursor, hsKey, reseedMap, fallbackFirst) {
  const retained = listRetainedEntries(rec);
  let target = null;
  for (const m of retained) if (m.cursor <= cursor) target = m;
  if (!target && rec?.evicted) {
    const oldestRetainedCursor = retained.length ? retained[0].cursor : prevCursor;
    const info = { oldestRetainedCursor, incomingCursor: cursor, lastCursor: prevCursor };
    reseedMap.set(hsKey, info);
    throw new IndexerError(
      `homeserver log rollback to cursor ${cursor} falls before oldest retained checkpoint ${oldestRetainedCursor}; explicit cursor reseed required`,
      { code: "CURSOR_RESEED_REQUIRED", requiresReseed: true, rolledBack: false, hsKey, ...info },
    );
  }
  if (!target && fallbackFirst && retained.length) target = retained[0];
  if (target && rec) {
    rec.recent = rec.recent.filter((m) => m.cursor <= target.cursor);
    rec.checkpoints = rec.checkpoints.filter((m) => m.cursor <= target.cursor);
  }
  return target;
}

export class EventStreamCursorTracker {
  constructor(opts = {}) {
    this.config = normalizeRollbackConfig(opts);
    this.marks = new Map();
    this.history = new Map();
    this.reseedRequired = new Map();
  }
  advance(homeserverKey, evt, onRollback = null) {
    throwIfReseedPending(this.reseedRequired, homeserverKey);
    const cursor = parseNumericCursor(evt.cursor), prev = this.marks.get(homeserverKey);
    if (prev) {
      if (cursor < prev.cursor) {
        const rec = this.history.get(homeserverKey);
        const restored = resolveRollbackTarget(rec, cursor, prev.cursor, homeserverKey, this.reseedRequired, false);
        if (restored) this.marks.set(homeserverKey, restored);
        else { this.marks.delete(homeserverKey); this.history.delete(homeserverKey); }
        if (typeof onRollback === "function") onRollback(restored ? restored.cursor : 0n, prev.cursor);
        throw new IndexerError(`homeserver log rollback detected: cursor ${cursor} < ${prev.cursor}`, {
          code: "CURSOR_ROLLBACK", rolledBack: true, restoredCursor: restored ? restored.cursor : 0n, hsKey: homeserverKey,
        });
      }
      assertI(cursor !== prev.cursor || (prev.uri === evt.uri && prev.type === evt.type && prev.contentHash === evt.contentHash), `homeserver high-water mark conflict at cursor ${cursor}`);
    }
    const mark = { cursor, author: evt.author, type: evt.type, path: evt.path, uri: evt.uri, contentHash: evt.contentHash ?? null };
    this.marks.set(homeserverKey, mark);
    let rec = this.history.get(homeserverKey);
    if (!rec) { rec = { recent: [], checkpoints: [], eventCount: 0, evicted: false }; this.history.set(homeserverKey, rec); }
    pushHistoryWindow(rec, mark, this.config, this.config.maxHistorySnapshots);
    return mark;
  }
  acknowledgeReseed(homeserverKey) {
    this.reseedRequired.delete(homeserverKey);
    this.marks.delete(homeserverKey);
    this.history.delete(homeserverKey);
  }
  cursorOf(homeserverKey) { return this.marks.get(homeserverKey)?.cursor ?? 0n; }
}

function parseAndBindOrigin(fetchedUri, eventPath) {
  assertI(typeof fetchedUri === "string" && fetchedUri.length > 0 && [...fetchedUri].length <= MAX_URI_CODEPOINTS, "fetched_uri is required and must be <= 1,024 code points");
  assertI(fetchedUri.startsWith("pubky://") && !FORBIDDEN_URI_RE.test(fetchedUri), "fetched_uri must use exact canonical pubky://<z32><path>");
  const rest = fetchedUri.slice("pubky://".length), slash = rest.indexOf("/");
  assertI(slash === 52 && isValidPubkyId(rest.slice(0, 52)), "fetched_uri MUST contain valid 52-char z32 host");
  const author = rest.slice(0, 52), uriPath = rest.slice(52);
  assertI(!uriPath.includes("//"), "fetched_uri path contains empty segment");
  for (const seg of uriPath.slice(1).split("/")) assertI(seg.length > 0 && seg !== "." && seg !== "..", "fetched_uri contains traversal segment");
  if (eventPath !== undefined && eventPath !== null) assertI(typeof eventPath === "string" && eventPath === uriPath, `event.path '${eventPath}' disagrees with fetched_uri path '${uriPath}'`);
  return { author, path: uriPath, uri: fetchedUri };
}

function validateCanonicalPubTargetUri(uri) {
  const { path } = parseAndBindOrigin(uri, undefined);
  assertI(path.startsWith("/pub/"), "social target URI MUST strictly target /pub/ URIs (never /priv/)");
}

function validateCreatedTimestamp(ts, nowUnixUs, label) {
  const effectiveNow = resolveNowUnixUs(nowUnixUs);
  assertI(Number.isSafeInteger(ts) && ts >= MIN_TIMESTAMP_MICROS, `invalid ${label} created_at`);
  assertI(ts <= effectiveNow + MAX_FUTURE_SKEW_MICROS, `${label} created_at exceeds now + 2h`);
}

export function validateSocialTagRecord(storagePath, rawBytes, fetchedUri, nowUnixUs = undefined) {
  const m = SOCIAL_TAG_PATH_RE.exec(storagePath);
  assertI(Boolean(m), "invalid /pub/social/v1/tags/ path");
  const { author } = parseAndBindOrigin(fetchedUri, storagePath);
  const bytes = toBytes(rawBytes);
  assertI(bytes.byteLength > 0 && bytes.byteLength <= COMPACT_RECORD_MAX_BYTES, `social tag exceeds ${COMPACT_RECORD_MAX_BYTES}-byte ceiling or is empty`);
  const tag = parseStrictIJson(bytes);
  assertI(isObj(tag), "social tag must be JSON object");
  const { uri, label, created_at: createdAt } = tag;
  validateCanonicalPubTargetUri(uri);
  assertI(typeof label === "string", "missing tag label");
  const sanitized = label.normalize("NFC").trim().toLowerCase(), cpLen = [...sanitized].length;
  assertI(cpLen >= 1 && cpLen <= 20 && !FORBIDDEN_TAG_LABEL_RE.test(sanitized), `invalid pubky-social-specs v1.0.0 tag label '${label}'`);
  validateCreatedTimestamp(createdAt, nowUnixUs, "social tag");
  const expectedTagId = m[1], computedId = computeSocialTagId(uri, sanitized);
  assertI(computedId === expectedTagId, `tag HashId mismatch: expected ${computedId}, path had ${expectedTagId}`);
  return Object.freeze({
    tagId: expectedTagId, author, targetUri: uri, label: sanitized, createdAt,
    authority: "discovery_only", canAuthorizeExecution: false, canEstablishCheckpointTrust: false, canTriggerHardViolation: false,
  });
}

export function validateSocialFollowRecord(storagePath, rawBytes, fetchedUri, nowUnixUs = undefined) {
  const sm = SOCIAL_FOLLOW_PATH_RE.exec(storagePath), lm = sm ? null : LEGACY_FOLLOW_PATH_RE.exec(storagePath);
  const m = sm ?? lm;
  assertI(Boolean(m), "invalid social follow storage path");
  const { author } = parseAndBindOrigin(fetchedUri, storagePath);
  const bytes = toBytes(rawBytes);
  assertI(bytes.byteLength > 0 && bytes.byteLength <= COMPACT_RECORD_MAX_BYTES, `social follow exceeds ${COMPACT_RECORD_MAX_BYTES}-byte ceiling or is empty`);
  const follow = parseStrictIJson(bytes);
  assertI(isObj(follow), "social follow must be JSON object");
  const followee = m[1];
  if (follow.followee !== undefined) assertI(follow.followee === followee, "social follow body followee disagrees with storage path");
  if (follow.followed_pubkey !== undefined) assertI(follow.followed_pubkey === followee, "social follow body followed_pubkey disagrees with storage path");
  let createdAt = follow.created_at;
  if (lm && Number.isSafeInteger(createdAt) && createdAt >= 1_000_000_000_000 && createdAt < MIN_TIMESTAMP_MICROS) {
    createdAt *= 1000;
  }
  validateCreatedTimestamp(createdAt, nowUnixUs, "social follow");
  return Object.freeze({
    follower: author, followee, path: storagePath, namespace: lm ? "pubky_app" : "social_v1", createdAt,
    authority: "discovery_only", canAuthorizeExecution: false, canEstablishCheckpointTrust: false, canTriggerHardViolation: false,
  });
}

function validateContentObj(obj, title) {
  for (const k of Object.keys(obj)) assertI(CONTENT_OBJ_KEYS.has(k), `disallowed content property '${k}'`);
  assertI(JSON.stringify(obj).length <= 40_000, "social collection content exceeds 40,000 chars");
  if (obj.title !== undefined) { assertI(typeof obj.title === "string" && [...obj.title].length <= 256, "invalid social collection content.title"); title = title ?? obj.title; }
  for (const tk of ["description", "body"]) if (obj[tk] !== undefined) assertI(typeof obj[tk] === "string" && [...obj[tk]].length <= 40_000, `invalid social collection content.${tk}`);
  return { rawItems: obj.items, title };
}

function extractCollectionItems(col) {
  let rawItems = col.items, title = col.title ?? null;
  if (col.content !== undefined) {
    if (isObj(col.content)) {
      assertI(rawItems === undefined, "ambiguous dual items in social collection");
      ({ rawItems, title } = validateContentObj(col.content, title));
    } else if (typeof col.content === "string") {
      assertI([...col.content].length <= 40_000, "invalid social collection content");
      if (col.content.trim().startsWith("{")) {
        let parsed = null;
        try { parsed = parseStrictIJson(col.content); } catch { assertI(rawItems !== undefined, "malformed JSON collection content"); }
        if (isObj(parsed) && Object.hasOwn(parsed, "items")) {
          assertI(rawItems === undefined, "ambiguous dual items in social collection");
          ({ rawItems, title } = validateContentObj(parsed, title));
        }
      }
    } else throw new IndexerError("invalid social collection content");
  }
  assertI(Array.isArray(rawItems) && rawItems.length <= MAX_COLLECTION_ITEMS, `social collection items must be array of 0..=${MAX_COLLECTION_ITEMS}`);
  return { rawItems, title };
}

export function validateSocialCollectionRecord(storagePath, rawBytes, fetchedUri, nowUnixUs = undefined) {
  const cm = SOCIAL_COL_PATH_RE.exec(storagePath), pm = SOCIAL_POST_PATH_RE.exec(storagePath);
  assertI(Boolean(cm || pm), "invalid social collection storage path");
  const id = cm ? cm[1] : `${pm[1]}/${pm[2]}`;
  if (cm) assertI(isValidSlugId(id) || isValidHashId(id) || isValidTimestampId(id), `invalid collection identifier '${id}'`);
  const { author } = parseAndBindOrigin(fetchedUri, storagePath);
  const maxBytes = pm ? MANIFEST_RECORD_MAX_BYTES : COMPACT_RECORD_MAX_BYTES, bytes = toBytes(rawBytes);
  assertI(bytes.byteLength > 0 && bytes.byteLength <= maxBytes, `social collection exceeds ${maxBytes}-byte ceiling or is empty`);
  const col = parseStrictIJson(bytes);
  assertI(isObj(col), "social collection must be JSON object");
  for (const k of Object.keys(col)) assertI(COLLECTION_KEYS.has(k), `disallowed property '${k}' in social collection`);
  if (pm) assertI(col.kind === "collection", "social post collection requires kind === 'collection'");
  if (col.kind !== undefined) assertI(col.kind === "collection", "invalid social collection kind");
  if (col.author_pubkey !== undefined) assertI(col.author_pubkey === author, "social collection author_pubkey disagrees with fetched_uri host");
  if (col.title !== undefined) assertI(typeof col.title === "string" && [...col.title].length <= 256, "invalid social collection title");
  const { rawItems, title } = extractCollectionItems(col);
  const items = rawItems.map((it) => {
    assertI(isObj(it), "collection item must be object");
    for (const k of Object.keys(it)) assertI(k === "uri" || k === "note", `disallowed collection item property '${k}'`);
    validateCanonicalPubTargetUri(it.uri);
    if (it.note !== undefined) assertI(typeof it.note === "string" && [...it.note].length <= 1024, "invalid collection item note");
    return Object.freeze({ uri: it.uri, note: it.note ?? null });
  });
  validateCreatedTimestamp(col.created_at, nowUnixUs, "social collection");
  if (col.updated_at !== undefined && col.updated_at !== null) assertI(Number.isSafeInteger(col.updated_at) && col.updated_at >= col.created_at, "social collection updated_at < created_at");
  return Object.freeze({
    id, author, path: storagePath, title, items: Object.freeze(items), createdAt: col.created_at,
    authority: "discovery_only", canAuthorizeExecution: false, canEstablishCheckpointTrust: false, canTriggerHardViolation: false,
  });
}

export function validateSocialMuteRecord(storagePath, rawBytes, fetchedUri, nowUnixUs = undefined) {
  const m = SOCIAL_MUTE_PATH_RE.exec(storagePath);
  assertI(Boolean(m), "invalid /priv/social/v1/mutes/ path");
  const pathMutee = m[1], { author } = parseAndBindOrigin(fetchedUri, storagePath), bytes = toBytes(rawBytes);
  assertI(bytes.byteLength > 0 && bytes.byteLength <= COMPACT_RECORD_MAX_BYTES, `social mute exceeds ${COMPACT_RECORD_MAX_BYTES}-byte ceiling or is empty`);
  const mute = parseStrictIJson(bytes);
  assertI(isObj(mute), "social mute must be JSON object");
  for (const k of Object.keys(mute)) assertI(MUTE_KEYS.has(k), `disallowed property '${k}' in social mute`);
  if (mute.mutee !== undefined) assertI(mute.mutee === pathMutee, "mute body mutee disagrees with path");
  if (mute.muted_pubkey !== undefined) assertI(mute.muted_pubkey === pathMutee, "mute body muted_pubkey disagrees with path");
  if (mute.reason !== undefined) assertI(typeof mute.reason === "string" && [...mute.reason].length <= 512, "invalid social mute reason");
  validateCreatedTimestamp(mute.created_at, nowUnixUs, "social mute");
  return Object.freeze({ owner: author, mutee: pathMutee, path: storagePath, createdAt: mute.created_at, reason: mute.reason ?? null });
}

const ALLOWED_AST_COLLECTIONS = new Set(["projects", "experiments", "datasets", "checkpoints", "contributions", "attestations", "releases", "forks", "keys"]);
const ALLOWED_AST_FIELDS = new Set(["project_slug", "author_pubkey", "license_spdx", "release_kind", "dataset_role", "label", "min_step"]);
const ALLOWED_AST_OPS = new Set(["eq", "in", "gte"]);

function validateAstScalar(field, v) {
  if (field === "min_step") { assertI(typeof v === "number" && Number.isSafeInteger(v) && v >= 0 && v <= 999_999_999_999, "min_step filter value must be safe integer 0..=999999999999"); return v; }
  assertI(typeof v === "string" && v.length > 0, `invalid Perspective AST value for '${field}'`);
  assertI(!RAW_CYPHER_RE.test(v), `raw Cypher injection rejected in Perspective AST filter '${field}'`);
  if (field === "project_slug") assertI(isValidSlugId(v), "invalid project_slug filter");
  if (field === "author_pubkey") assertI(isValidPubkyId(v), "invalid author_pubkey filter");
  if (field === "license_spdx") assertI(SPDX_FILTER_RE.test(v), "invalid license_spdx filter");
  if (field === "release_kind") assertI(RELEASE_KIND_RE.test(v), "invalid release_kind filter");
  if (field === "dataset_role") assertI(DATASET_ROLES.includes(v), "invalid dataset_role filter");
  if (field === "label") assertI([...v].length <= 20 && !FORBIDDEN_TAG_LABEL_RE.test(v), "invalid label filter");
  return v;
}

export function compilePerspectiveQuery(ast) {
  assertI(isObj(ast), "Perspective AST must be an object");
  assertI(!Object.keys(ast).some((k) => !["kind", "collection", "filters", "limit"].includes(k)), "Perspective AST contains disallowed fields (raw Cypher/query forbidden)");
  assertI(ast.kind === "perspective_ast_v1" && ALLOWED_AST_COLLECTIONS.has(ast.collection), "invalid Perspective AST kind or collection");
  const limit = ast.limit ?? 50;
  assertI(Number.isInteger(limit) && limit >= 1 && limit <= 200, "Perspective AST limit must be 1..=200");
  assertI(ast.filters === undefined || Array.isArray(ast.filters), "Perspective AST filters must be an array");
  const rawFilters = ast.filters ?? [];
  assertI(rawFilters.length <= 16, "Perspective AST exceeds 16 filters");
  const filters = rawFilters.map((f) => {
    assertI(isObj(f) && Object.keys(f).length === 3 && ALLOWED_AST_FIELDS.has(f.field) && ALLOWED_AST_OPS.has(f.op), "invalid Perspective AST filter");
    assertI(f.field !== "min_step" || f.op === "gte", "min_step filter only supports 'gte'");
    assertI(f.field === "min_step" || f.op !== "gte", `filter '${f.field}' does not support 'gte'`);
    if (f.op === "in") {
      assertI(Array.isArray(f.value) && f.value.length >= 1 && f.value.length <= 50, "'in' filter requires flat non-empty array of 1..=50 scalars");
      return Object.freeze({ field: f.field, op: f.op, value: Object.freeze(f.value.map((x) => validateAstScalar(f.field, x))) });
    }
    assertI(!Array.isArray(f.value), `'${f.op}' filter requires scalar value`);
    return Object.freeze({ field: f.field, op: f.op, value: validateAstScalar(f.field, f.value) });
  });
  return Object.freeze({ kind: "perspective_ast_v1", collection: ast.collection, filters: Object.freeze(filters), limit });
}

function recordMatchesAstFilters(entry, filters) {
  const rec = entry.record;
  for (const f of filters) {
    const actual = f.field === "min_step" ? (rec.global_step ?? rec.target_step)
      : f.field === "project_slug" ? (rec.project_slug ?? rec.parent_project_slug)
        : f.field === "license_spdx" ? (rec.license_spdx ?? rec.aggregate_license_spdx ?? rec.license_policy?.first_party_code_and_weights_spdx)
          : f.field === "dataset_role" ? (rec.schema_version === "common-knowledge.dataset.v1" ? (rec.dataset_role ?? "training_corpus") : rec.dataset_role)
            : rec[f.field];
    if (f.op === "eq" && actual !== f.value) return false;
    if (f.op === "in" && !f.value.includes(actual)) return false;
    if (f.op === "gte" && (typeof actual !== "number" || actual < f.value)) return false;
  }
  return true;
}

const BUCKETS = ["records", "tags", "collections", "mutes", "follows"];
const ABSENT = Symbol("ABSENT"), DIRECT_SRC = Symbol("DIRECT");
const emptyOwn = () => ({ records: new Map(), tags: new Map(), collections: new Map(), mutes: new Map(), follows: new Map() });
const cloneSources = (src) => Object.fromEntries(BUCKETS.map((b) => [b, new Map([...src[b]].map(([u, m]) => [u, new Map(m)]))]));
const srcKeyStr = (k) => (k === DIRECT_SRC ? "" : String(k));
const clonePendingItem = (it) => ({
  ...it,
  missingParents: [...it.missingParents],
  revokedDelegationIds: it.revokedDelegationIds ? new Set(it.revokedDelegationIds) : null,
});
const clonePendingRec = (r) => ({ item: clonePendingItem(r.item), ingestSeq: r.ingestSeq });
const clonePendingSources = (ps) => new Map([...ps].map(([u, m]) => [u, new Map([...m].map(([k, r]) => [k, clonePendingRec(r)]))]));
const cloneUndoOp = (op) => (op.kind === "pending" ? { ...op, prevRec: op.prevRec === ABSENT ? ABSENT : clonePendingRec(op.prevRec) } : { ...op });
const cloneDeltaEntry = (d) => ({ ...d, ops: d.ops.map(cloneUndoOp) });
const cloneCoarseEntry = (cp) => ({ ...cp, ops: new Map([...cp.ops].map(([k, v]) => [k, cloneUndoOp(v)])) });
const cloneHistRec = (rec) => ({
  deltas: rec.deltas.map(cloneDeltaEntry),
  checkpoints: rec.checkpoints.map(cloneCoarseEntry),
  eventCount: rec.eventCount,
  evicted: rec.evicted,
  lastMark: rec.lastMark,
  lastIsCheckpoint: rec.lastIsCheckpoint,
});

function unindexPendingUri(state, uri) {
  const prevParents = state._pendingUriParents.get(uri);
  if (!prevParents) return;
  for (const parentUri of prevParents) {
    const set = state._pendingByParent.get(parentUri);
    if (!set) continue;
    set.delete(uri);
    if (set.size === 0) state._pendingByParent.delete(parentUri);
  }
  state._pendingUriParents.delete(uri);
}

function materializePendingUri(state, uri, activeKeyGraph = undefined) {
  unindexPendingUri(state, uri);
  const m = state._pendingSources.get(uri);
  if (!m || m.size === 0) { state.pending.delete(uri); return; }
  const kg = activeKeyGraph !== undefined ? activeKeyGraph : (hasKeyLifecycleSources(state) ? buildStateAuthorityGraph(state, null, null, resolveNowUnixUs(state._lastEffectiveNow ?? undefined)) : null);
  let winK = null, winE = null; const parentSet = new Set();
  for (const [k, rec] of m) {
    const r = rec.item.entry.record;
    if (kg && r.schema_version !== "common-knowledge.key-rotation.v1.1" && !(isObj(r.ext) && typeof r.ext.key_delegation_uri === "string" && !state.records.has(r.ext.key_delegation_uri))) {
      try { kg.resolveRecordAuthority(r, null); } catch { continue; }
    }
    if (!winE || rec.ingestSeq > winE.ingestSeq || (rec.ingestSeq === winE.ingestSeq && srcKeyStr(k) > srcKeyStr(winK))) { winK = k; winE = rec; }
    for (const p of rec.item.missingParents) parentSet.add(p);
  }
  if (!winE) { state.pending.delete(uri); return; }
  state.pending.set(uri, winE.item);
  if (parentSet.size > 0) {
    state._pendingUriParents.set(uri, parentSet);
    for (const parentUri of parentSet) { let set = state._pendingByParent.get(parentUri); if (!set) { set = new Set(); state._pendingByParent.set(parentUri, set); } set.add(uri); }
  }
}

function setPendingSourceEntry(state, uri, srcKey, rec) {
  let m = state._pendingSources.get(uri);
  if (rec === ABSENT) {
    if (m) {
      m.delete(srcKey);
      if (m.size === 0) state._pendingSources.delete(uri);
    }
  } else {
    if (!m) { m = new Map(); state._pendingSources.set(uri, m); }
    m.set(srcKey, rec);
  }
  materializePendingUri(state, uri);
}

function countAllPendingEntries(state) {
  let n = 0;
  for (const m of state._pendingSources.values()) n += m.size;
  return n;
}

function allPendingEntriesOldestFirst(state) {
  const out = [];
  for (const [uri, m] of state._pendingSources) {
    for (const [srcKey, rec] of m) out.push({ uri, srcKey, rec });
  }
  out.sort((a, b) => a.rec.ingestSeq - b.rec.ingestSeq);
  return out;
}

function rebuildPendingIndex(state, activeKeyGraph = undefined) {
  state.pending.clear();
  state._pendingByParent.clear();
  state._pendingUriParents.clear();
  for (const uri of state._pendingSources.keys()) materializePendingUri(state, uri, activeKeyGraph);
}

const snapshotState = (s) => ({
  records: new Map(s.records), tags: new Map(s.tags), collections: new Map(s.collections),
  mutes: new Map(s.mutes), follows: new Map(s.follows), cursors: new Map(s.cursors),
  pending: new Map([...s.pending].map(([k, v]) => [k, clonePendingItem(v)])),
  pendingStats: { ...s.pendingStats }, reseedRequired: new Map(s.reseedRequired),
  revokedDelegationIds: new Set(s.revokedDelegationIds ?? []),
  recoveryKeys: new Map(s.recoveryKeys ?? []),
  preCompromiseAnchors: new Set(s.preCompromiseAnchors ?? []),
  rejected: [...s.rejected], _sources: cloneSources(s._sources),
  _pendingSources: clonePendingSources(s._pendingSources),
  _history: new Map([...s._history].map(([k, v]) => [k, cloneHistRec(v)])),
  _ingestSeq: s._ingestSeq, _lastEffectiveNow: s._lastEffectiveNow ?? null, _graphRotations: [...(s._graphRotations ?? [])],
});

function restoreState(s, snap) {
  for (const key of [...BUCKETS, "cursors", "reseedRequired", "recoveryKeys"]) { s[key]?.clear(); if (snap[key]) for (const [k, v] of snap[key]) s[key].set(k, v); }
  for (const key of ["revokedDelegationIds", "preCompromiseAnchors"]) { s[key]?.clear(); if (snap[key]) for (const v of snap[key]) s[key].add(v); }
  if (snap.pendingStats) Object.assign(s.pendingStats, snap.pendingStats);
  if (snap._sources) for (const b of BUCKETS) { s._sources[b].clear(); for (const [u, m] of snap._sources[b]) s._sources[b].set(u, new Map(m)); }
  if (snap._history) { s._history.clear(); for (const [k, v] of snap._history) s._history.set(k, cloneHistRec(v)); }
  if (typeof snap._ingestSeq === "number") s._ingestSeq = snap._ingestSeq;
  if ("_lastEffectiveNow" in snap) s._lastEffectiveNow = snap._lastEffectiveNow;
  s._graphRotations = [...(snap._graphRotations ?? [])]; s._keyGraphCache = null; s._pendingSources.clear();
  if (snap._pendingSources) for (const [u, m] of snap._pendingSources) s._pendingSources.set(u, new Map([...m].map(([k, r]) => [k, clonePendingRec(r)])));
  rebuildPendingIndex(s);
  s.rejected.length = 0; s.rejected.push(...snap.rejected);
}
const withTx = (state, active, fn) => { const snap = active ? snapshotState(state) : null; try { return fn(); } catch (err) { if (snap) restoreState(state, snap); throw err; } };

const isKeyLifecycleUri = (u) => typeof u === "string" && (u.includes("/keys/rotations/") || u.includes("/keys/delegations/"));
const hasKeyLifecycleSources = (s) => { for (const u of s._sources.records.keys()) if (isKeyLifecycleUri(u)) return true; return false; };

function setSourceEntry(state, bucket, uri, srcKey, rec) {
  let m = state._sources[bucket].get(uri);
  if (rec === ABSENT) {
    if (m) { m.delete(srcKey); if (m.size === 0) state._sources[bucket].delete(uri); }
  } else {
    if (!m) { m = new Map(); state._sources[bucket].set(uri, m); }
    m.set(srcKey, rec);
  }
  const cur = state._sources[bucket].get(uri);
  if (!cur || cur.size === 0) state[bucket].delete(uri);
  else {
    let winK = null, winE = null;
    for (const [k, e] of cur) {
      if (!winE || e.ingestSeq > winE.ingestSeq || (e.ingestSeq === winE.ingestSeq && srcKeyStr(k) > srcKeyStr(winK))) { winK = k; winE = e; }
    }
    state[bucket].set(uri, winE.value);
  }
  if (bucket === "records" && isKeyLifecycleUri(uri)) state._keyGraphCache = null;
}

const undoOpKey = (op) => (op.kind === "bucket"
  ? `b:${op.bucket}:${srcKeyStr(op.srcKey)}:${op.uri}`
  : `p:${srcKeyStr(op.srcKey)}:${op.uri}`);

function coalesceUndoOps(targetMap, ops) {
  for (const op of ops) {
    const k = undoOpKey(op);
    if (!targetMap.has(k)) targetMap.set(k, op);
  }
}

function applyUndoOps(state, hsKey, ops) {
  for (let i = ops.length - 1; i >= 0; i--) {
    const op = ops[i];
    if (op.kind === "bucket") {
      setSourceEntry(state, op.bucket, op.uri, op.srcKey, op.prevRec);
    } else if (op.kind === "pending" && (op.srcKey === hsKey || op.srcKey === DIRECT_SRC)) {
      setPendingSourceEntry(
        state,
        op.uri,
        op.srcKey,
        op.prevRec === ABSENT ? ABSENT : clonePendingRec(op.prevRec),
      );
    }
  }
}

function countRetainedCheckpoints(rec) {
  let n = 0;
  for (const cp of rec.checkpoints) if (cp.startsAtCheckpoint) n += 1;
  if (rec.checkpoints.length > 0 && rec.checkpoints[rec.checkpoints.length - 1].endedAtCheckpoint) n += 1;
  for (const d of rec.deltas) if (d.isCheckpoint) n += 1;
  return n;
}

function ensureHsHistory(state, hsKey) {
  let rec = state._history.get(hsKey);
  if (!rec) {
    rec = { deltas: [], checkpoints: [], eventCount: 0, evicted: false, lastMark: null, lastIsCheckpoint: false };
    state._history.set(hsKey, rec);
  }
  return rec;
}

function appendUndoOpToHsLatest(state, hsKey, op) {
  const rec = state._history.get(hsKey);
  if (!rec || !op) return;
  if (rec.deltas.length > 0) rec.deltas[rec.deltas.length - 1].ops.push(op);
  else if (rec.checkpoints.length > 0) coalesceUndoOps(rec.checkpoints[rec.checkpoints.length - 1].ops, [op]);
}

function rollbackHsDeltaHistory(state, hsKey, incomingCursor, prevCursor) {
  const rec = state._history.get(hsKey);
  const targets = [];
  if (rec) {
    for (let i = 0; i < rec.checkpoints.length; i++) {
      const cp = rec.checkpoints[i];
      targets.push({ cursor: cp.startCursor, mark: cp.startMark, isCheckpoint: cp.startsAtCheckpoint, kind: "cp", index: i });
    }
    for (let i = 0; i < rec.deltas.length; i++) {
      const d = rec.deltas[i];
      targets.push({ cursor: d.prevCursor, mark: d.prevMark, isCheckpoint: d.prevIsCheckpoint, kind: "delta", index: i });
    }
  }
  let target = null;
  for (const t of targets) if (t.cursor <= incomingCursor) target = t;
  if (!target && rec?.evicted) {
    const oldestRetainedCursor = targets.length ? targets[0].cursor : prevCursor;
    const info = { oldestRetainedCursor, incomingCursor, lastCursor: prevCursor };
    state.reseedRequired.set(hsKey, info);
    throw new IndexerError(
      `homeserver log rollback to cursor ${incomingCursor} falls before oldest retained checkpoint ${oldestRetainedCursor}; explicit cursor reseed required`,
      { code: "CURSOR_RESEED_REQUIRED", requiresReseed: true, rolledBack: false, hsKey, ...info },
    );
  }
  if (!rec || targets.length === 0) {
    state.cursors.delete(hsKey);
    return 0n;
  }
  if (!target) target = targets[0];
  let keyTouched = false;
  const hadKeyBefore = hasKeyLifecycleSources(state);
  const applyAndTrack = (undoList) => {
    for (const o of undoList) if (o.kind === "bucket" && o.bucket === "records" && isKeyLifecycleUri(o.uri)) keyTouched = true;
    applyUndoOps(state, hsKey, undoList);
  };
  if (target.kind === "delta") {
    while (rec.deltas.length > target.index) applyAndTrack(rec.deltas.pop().ops);
  } else {
    while (rec.deltas.length > 0) applyAndTrack(rec.deltas.pop().ops);
    while (rec.checkpoints.length > target.index) applyAndTrack([...rec.checkpoints.pop().ops.values()]);
  }
  if (keyTouched || hadKeyBefore || hasKeyLifecycleSources(state)) {
    syncAuthorizedProjection(state, resolveNowUnixUs(state._lastEffectiveNow ?? undefined));
  }
  if (target.mark) state.cursors.set(hsKey, target.mark);
  else state.cursors.delete(hsKey);
  rec.lastMark = target.mark;
  rec.lastIsCheckpoint = target.isCheckpoint;
  if (rec.deltas.length === 0 && rec.checkpoints.length === 0 && !target.mark) {
    rec.eventCount = 0;
  }
  return target.cursor;
}

function classifyPath(path) {
  if (path.startsWith("/pub/social/v1/tags/")) return "tags";
  if (SOCIAL_FOLLOW_PATH_RE.test(path) || LEGACY_FOLLOW_PATH_RE.test(path) || path.startsWith("/pub/social/v1/follows/")) return "follows";
  if (path.startsWith("/pub/social/v1/collections/")) return "collections";
  if (path.startsWith("/pub/social/v1/posts/")) return "posts";
  if (path.startsWith("/pub/pubky.app/posts/")) return "legacy_posts";
  if (path.startsWith("/priv/social/v1/mutes/")) return "mutes";
  if (path.startsWith("/pub/pubky.app/") || path.startsWith("/pub/social/v1/")) return "skip_social";
  parseCanonicalStoragePath(path);
  return "records";
}

function routePathBucket(path) {
  const kind = classifyPath(path);
  if (kind === "posts") return "collections";
  if (kind === "legacy_posts" || kind === "skip_social") return null;
  return kind;
}

function prepareCursorGuard(state, event, origin, requireCursor) {
  if (event.cursor === undefined || event.cursor === null) {
    assertI(!requireCursor, "DEL event requires monotonic numeric cursor");
    return null;
  }
  const hsKey = event.homeserverKey ?? origin.author;
  throwIfReseedPending(state.reseedRequired, hsKey);
  const cursor = parseNumericCursor(event.cursor), prev = state.cursors.get(hsKey);
  if (prev) {
    if (cursor < prev.cursor) {
      const restoredCursor = rollbackHsDeltaHistory(state, hsKey, cursor, prev.cursor);
      throw new IndexerError(`homeserver log rollback detected: cursor ${cursor} < ${prev.cursor}`, {
        code: "CURSOR_ROLLBACK", rolledBack: true, restoredCursor, hsKey,
      });
    }
    assertI(cursor !== prev.cursor || (prev.uri === origin.uri && prev.type === event.type && prev.contentHash === (event.contentHash ?? null)), `homeserver high-water mark conflict at cursor ${cursor}`);
  }
  return { hsKey, cursor, mark: { cursor, author: origin.author, type: event.type, path: origin.path, uri: origin.uri, contentHash: event.contentHash ?? null } };
}

function recordBucketMutation(state, guard, bucket, uri, nextVal, clearDirect = false) {
  const srcKey = guard ? guard.hsKey : DIRECT_SRC;
  const m = state._sources[bucket].get(uri);
  const preOwn = m && m.has(srcKey) ? m.get(srcKey) : ABSENT;
  const preDirect = clearDirect && m && m.has(DIRECT_SRC) ? m.get(DIRECT_SRC) : ABSENT;
  const ops = [];
  if (nextVal === ABSENT) {
    if (preOwn !== ABSENT) {
      setSourceEntry(state, bucket, uri, srcKey, ABSENT);
      ops.push({ kind: "bucket", bucket, uri, srcKey, prevRec: preOwn });
    }
    if (clearDirect && preDirect !== ABSENT) {
      setSourceEntry(state, bucket, uri, DIRECT_SRC, ABSENT);
      ops.push({ kind: "bucket", bucket, uri, srcKey: DIRECT_SRC, prevRec: preDirect });
    }
    return ops;
  }
  const nextRec = { value: nextVal, ingestSeq: ++state._ingestSeq };
  setSourceEntry(state, bucket, uri, srcKey, nextRec);
  ops.push({ kind: "bucket", bucket, uri, srcKey, prevRec: preOwn });
  if (clearDirect && preDirect !== ABSENT) {
    setSourceEntry(state, bucket, uri, DIRECT_SRC, ABSENT);
    ops.push({ kind: "bucket", bucket, uri, srcKey: DIRECT_SRC, prevRec: preDirect });
  }
  return ops;
}

function commitCursorSnapshot(state, guard, ops, rollbackCfg) {
  if (!guard) return;
  const rec = ensureHsHistory(state, guard.hsKey);
  const prevMark = state.cursors.get(guard.hsKey) ?? null;
  const prevCursor = prevMark ? prevMark.cursor : 0n;
  rec.eventCount += 1;
  const isCheckpoint = rollbackCfg.maxCheckpointSnapshots > 0 && (rec.eventCount % rollbackCfg.checkpointStride === 0);
  const delta = {
    cursor: guard.cursor,
    mark: guard.mark,
    prevCursor,
    prevMark,
    prevIsCheckpoint: rec.lastIsCheckpoint,
    isCheckpoint,
    ops,
  };
  rec.lastMark = guard.mark;
  rec.lastIsCheckpoint = isCheckpoint;
  state.cursors.set(guard.hsKey, guard.mark);
  rec.deltas.push(delta);
  if (rec.deltas.length > rollbackCfg.maxHistorySnapshots) {
    const shifted = rec.deltas.shift();
    if (rollbackCfg.maxCheckpointSnapshots === 0) {
      rec.evicted = true;
    } else {
      const lastCp = rec.checkpoints[rec.checkpoints.length - 1];
      if (!lastCp || lastCp.endedAtCheckpoint) {
        const cp = {
          startCursor: shifted.prevCursor,
          startMark: shifted.prevMark,
          endCursor: shifted.cursor,
          endMark: shifted.mark,
          startsAtCheckpoint: shifted.prevIsCheckpoint,
          endedAtCheckpoint: shifted.isCheckpoint,
          ops: new Map(),
        };
        coalesceUndoOps(cp.ops, shifted.ops);
        rec.checkpoints.push(cp);
      } else {
        coalesceUndoOps(lastCp.ops, shifted.ops);
        lastCp.endCursor = shifted.cursor;
        lastCp.endMark = shifted.mark;
        lastCp.endedAtCheckpoint = shifted.isCheckpoint;
      }
      while (rec.checkpoints.length > 0 && countRetainedCheckpoints(rec) > rollbackCfg.maxCheckpointSnapshots) {
        while (rec.checkpoints.length > 0 && !rec.checkpoints[0].startsAtCheckpoint) {
          rec.checkpoints.shift();
          rec.evicted = true;
        }
        if (rec.checkpoints.length > 0 && countRetainedCheckpoints(rec) > rollbackCfg.maxCheckpointSnapshots) {
          rec.checkpoints.shift();
          rec.evicted = true;
        }
      }
    }
  }
}

function applyMutation(state, guard, bucket, uri, nextVal, rollbackCfg, clearDirect = false) {
  const ops = recordBucketMutation(state, guard, bucket, uri, nextVal, clearDirect);
  commitCursorSnapshot(state, guard, ops, rollbackCfg);
}

function mutedSetForViewer(state, viewerPubkey) {
  if (viewerPubkey === undefined || viewerPubkey === null) return new Set();
  assertI(isValidPubkyId(viewerPubkey), `invalid viewerPubkey '${viewerPubkey}'`);
  const muted = new Set();
  for (const m of state.mutes.values()) if (m.owner === viewerPubkey) muted.add(m.mutee);
  return muted;
}

const uriHost = (u) => (typeof u === "string" && u.startsWith("pubky://") && u.length >= 60 ? u.slice(8, 60) : null);

function isRecordMuted(rec, uri, muted) {
  if (muted.size === 0) return false;
  const ids = [
    uriHost(uri), rec?.author_pubkey, rec?.signature?.signer, rec?.coordinator_pubkey,
    rec?.mirror_operator, rec?.publisher_delegation?.coordinator_pubkey, rec?.publisher_delegation?.delegate_pubkey,
  ];
  return ids.some((id) => typeof id === "string" && muted.has(id));
}

export function queryDiscoveryState(state, { ast = null, viewerPubkey = undefined } = {}) {
  const muted = mutedSetForViewer(state, viewerPubkey);
  const compiled = ast ? compilePerspectiveQuery(ast) : null;
  const records = [], tags = [], collections = [], follows = [];
  for (const entry of state.records.values()) {
    if (isRecordMuted(entry.record, entry.uri, muted)) continue;
    if (compiled) {
      if (parseCanonicalStoragePath(entry.path).collection !== compiled.collection) continue;
      if (!recordMatchesAstFilters(entry, compiled.filters)) continue;
    }
    records.push(entry);
    if (compiled && records.length >= compiled.limit) break;
  }
  for (const tag of state.tags.values()) {
    if (!muted.has(tag.author) && !muted.has(uriHost(tag.targetUri))) tags.push(tag);
  }
  for (const col of state.collections.values()) {
    if (muted.has(col.author)) continue;
    const items = col.items.filter((it) => !muted.has(uriHost(it.uri)));
    collections.push(items.length === col.items.length ? col : Object.freeze({ ...col, items: Object.freeze(items) }));
  }
  for (const fl of (state.follows?.values() ?? [])) {
    if (!muted.has(fl.follower) && !muted.has(fl.followee)) follows.push(fl);
  }
  return { records, tags, collections, follows };
}

function getMissingParents(state, record, authContext) {
  const hasRec = (uri, override) => Boolean(override) || (typeof uri === "string" && state.records.has(uri));
  const missing = [];
  const need = (uri, override) => { if (typeof uri === "string" && !hasRec(uri, override)) missing.push(uri); };
  const rtype = SCHEMA_TO_RECORD_TYPE[record.schema_version];
  if (ALLOWED_DELEGATED_RECORD_TYPES.includes(rtype) && isObj(record.ext) && typeof record.ext.key_delegation_uri === "string") {
    const ctxDel = (authContext?.keyDelegations ?? []).find((d) => `pubky://${d.author_pubkey}${d.signature?.canonical_storage_path}` === record.ext.key_delegation_uri);
    need(record.ext.key_delegation_uri, ctxDel ?? null);
  }
  switch (record.schema_version) {
    case "common-knowledge.experiment.v1":
      need(record.project_uri, authContext?.project);
      break;
    case "common-knowledge.checkpoint.v1": {
      need(record.project_uri, authContext?.project);
      need(record.experiment_uri, authContext?.experiment);
      if (record.checkpoint_seq > 0) {
        need(record.parent_checkpoint_uri, authContext?.parentCheckpoint);
        const pc = authContext?.parentCheckpoint ?? state.records.get(record.parent_checkpoint_uri)?.record ?? null;
        if (pc && pc.project_uri !== record.project_uri) {
          need(pc.project_uri, authContext?.parentProject);
          need(pc.experiment_uri, authContext?.parentExperiment);
        }
      }
      break;
    }
    case "common-knowledge.release.v1": {
      need(record.project_uri, authContext?.project);
      if (record.experiment_uri != null) need(record.experiment_uri, authContext?.experiment);
      if (record.source_checkpoint_uri != null) {
        need(record.source_checkpoint_uri, authContext?.sourceCheckpoint ?? authContext?.parentCheckpoint);
      }
      if (record.parent_release_uri != null) need(record.parent_release_uri, authContext?.parentRelease);
      break;
    }
    case "common-knowledge.contribution.v1": {
      need(record.project_uri, authContext?.project);
      need(record.experiment_uri, authContext?.experiment);
      if (record.kind === "gradient_step") need(record.parent_checkpoint_uri, authContext?.parentCheckpoint);
      else if (record.kind === "eval_result" || record.kind === "mirror_receipt") need(record.target_uri, authContext?.target);
      break;
    }
    case "common-knowledge.attestation.v1":
      need(record.project_uri, authContext?.project);
      need(record.target_uri, authContext?.target);
      break;
    case "common-knowledge.fork.v1":
      need(record.parent_project_uri, authContext?.parentProject);
      need(record.parent_experiment_uri, authContext?.parentExperiment);
      need(record.parent_checkpoint_uri, authContext?.parentCheckpoint);
      need(record.new_project_uri, authContext?.newProject);
      need(record.new_experiment_uri, authContext?.newExperiment);
      need(record.new_checkpoint_uri, authContext?.newCheckpoint);
      break;
    default:
      break;
  }
  return [...new Set(missing)];
}

function mergeRevokedIds(...sets) {
  let out = null;
  for (const s of sets) {
    if (!s) continue;
    for (const id of s) { if (!out) out = new Set(); out.add(id); }
  }
  return out;
}

const keyGraphStamp = (s) => `${[...(s.recoveryKeys ?? []).entries()].map(([k, v]) => `${k}=${v}`).sort().join(",")}|${[...(s.preCompromiseAnchors ?? [])].sort().join(",")}`;
function buildStateAuthorityGraph(state, authContext, candidateKeyRecord, effectiveNow) {
  const hasExt = Boolean(authContext?.keyRotations || authContext?.keyDelegations || authContext?.recoveryKeys || authContext?.preCompromiseAnchors || candidateKeyRecord), stamp = hasExt ? null : keyGraphStamp(state);
  if (!hasExt && state._keyGraphCache?.stamp === stamp) return state._keyGraphCache.graph;
  const rotMap = new Map(), rotations = [], delegations = [], preverified = new Map(), recoveryKeys = new Map(state.recoveryKeys ?? []), preCompromiseAnchors = new Set(state.preCompromiseAnchors ?? []);
  for (const e of state._graphRotations ?? []) rotMap.set(e.uri, e);
  for (const e of state.records.values()) { if (e.schemaVersion === "common-knowledge.key-rotation.v1.1") rotMap.set(e.uri, e); else if (e.schemaVersion === "common-knowledge.key-delegation.v1.1") { delegations.push(e.record); preverified.set(e.record, e.recordBlake3); } }
  for (const e of rotMap.values()) { rotations.push(e.record); preverified.set(e.record, e.recordBlake3); }
  if (authContext?.keyRotations) rotations.push(...authContext.keyRotations); if (authContext?.keyDelegations) delegations.push(...authContext.keyDelegations);
  if (candidateKeyRecord?.schema_version === "common-knowledge.key-rotation.v1.1") rotations.push(candidateKeyRecord); else if (candidateKeyRecord?.schema_version === "common-knowledge.key-delegation.v1.1") delegations.push(candidateKeyRecord);
  if (authContext?.recoveryKeys) for (const [k, v] of (authContext.recoveryKeys instanceof Map ? authContext.recoveryKeys.entries() : Object.entries(authContext.recoveryKeys))) recoveryKeys.set(k, v);
  if (authContext?.preCompromiseAnchors) for (const b3 of authContext.preCompromiseAnchors) preCompromiseAnchors.add(b3);
  const graph = buildKeyAuthorityGraphWithCache({ rotations, delegations, recoveryKeys, preCompromiseAnchors, nowUnixUs: effectiveNow, preverified });
  if (!hasExt) state._keyGraphCache = { stamp, graph }; return graph;
}
const sourceWinner = (m) => { let wk = null, we = null; for (const [k, e] of m) if (!we || e.ingestSeq > we.ingestSeq || (e.ingestSeq === we.ingestSeq && srcKeyStr(k) > srcKeyStr(wk))) { wk = k; we = e; } return we?.value ?? null; };
const rotSortCmp = (a, b) => ((a.record.mode !== "rotate") - (b.record.mode !== "rotate")) || (a.record.seq - b.record.seq) || (a.record.created_at - b.record.created_at) || (a.recordBlake3 < b.recordBlake3 ? -1 : a.recordBlake3 > b.recordBlake3 ? 1 : 0);
function syncAuthorizedProjection(state, effectiveNow, excludeUri = null) {
  const beforeUris = new Set(state.records.keys()), keyRots = [], keyDels = [], contentEntries = [];
  for (const m of state._sources.records.values()) { const e = sourceWinner(m); if (!e) continue; (e.schemaVersion === "common-knowledge.key-rotation.v1.1" ? keyRots : e.schemaVersion === "common-knowledge.key-delegation.v1.1" ? keyDels : contentEntries).push(e); }
  const prunePrev = (list) => { for (let cur = list;;) { const bs = new Set(cur.map((e) => e.recordBlake3)), nxt = cur.filter((e) => e.record.seq === 1 || bs.has(e.record.prev_rotation_blake3)); if (nxt.length === cur.length) return cur; cur = nxt; } };
  const buildTry = (rots, dels) => { const pre = new Map(); for (const e of rots) pre.set(e.record, e.recordBlake3); for (const e of dels) pre.set(e.record, e.recordBlake3); return buildKeyAuthorityGraphWithCache({ rotations: rots.map((e) => e.record), delegations: dels.map((e) => e.record), recoveryKeys: state.recoveryKeys, preCompromiseAnchors: state.preCompromiseAnchors, nowUnixUs: effectiveNow, preverified: pre }); };
  const checkGraphRotOk = (kg, r) => { if (r.mode !== "rotate") kg.resolveRecordAuthority(r, null); };
  const checkRotOk = (kg, r) => { kg.resolveRecordAuthority(r, null); if (r.mode === "rotate") { const rt = kg.revokedFromKey.get(r.old_pubkey); if (rt !== undefined) assertI(r.created_at < rt && r.effective_at < rt && kg.preCompromiseAnchors.has(recordCanonicalBlake3(r)), "rotation signer revoked"); } };
  const candRots = prunePrev(keyRots.sort(rotSortCmp)); let graphRots = [];
  try { const kg0 = buildTry(candRots, []); for (const e of candRots) checkGraphRotOk(kg0, e.record); graphRots = candRots; } catch {
    const admB3 = new Set();
    for (const e of candRots) { if (e.record.seq > 1 && !admB3.has(e.record.prev_rotation_blake3)) continue; try { const kt = buildTry([...graphRots, e], []); checkGraphRotOk(kt, e.record); graphRots.push(e); admB3.add(e.recordBlake3); } catch {} }
    for (;;) { const ck = buildTry(graphRots, []), kept = prunePrev(graphRots.filter((e) => { try { checkGraphRotOk(ck, e.record); return true; } catch { return false; } })); if (kept.length === graphRots.length) break; graphRots = kept; }
  }
  keyDels.sort((a, b) => (a.record.created_at - b.record.created_at) || (a.recordBlake3 < b.recordBlake3 ? -1 : a.recordBlake3 > b.recordBlake3 ? 1 : 0));
  let acceptedDels = [], finalKg = null;
  try { const kg1 = buildTry(graphRots, keyDels); for (const e of keyDels) kg1.resolveRecordAuthority(e.record, null); acceptedDels = keyDels; finalKg = kg1; } catch {
    for (const e of keyDels) { try { const kt = buildTry(graphRots, [...acceptedDels, e]); kt.resolveRecordAuthority(e.record, null); acceptedDels.push(e); finalKg = kt; } catch {} }
    if (!finalKg) finalKg = buildTry(graphRots, acceptedDels);
  }
  const visibleRots = graphRots.filter((e) => { try { checkRotOk(finalKg, e.record); return true; } catch { return false; } });
  state._graphRotations = graphRots; state.records.clear(); for (const e of visibleRots) state.records.set(e.uri, e); for (const e of acceptedDels) state.records.set(e.uri, e);
  state._keyGraphCache = { stamp: keyGraphStamp(state), graph: finalKg };
  const rem = new Map(contentEntries.map((e) => [e.uri, e]));
  for (let prog = true; prog;) { prog = false; for (const [u, e] of [...rem.entries()]) { if (getMissingParents(state, e.record, null).length > 0) continue; try { verifyStage2ParentAuthorization(state, e.record, null, effectiveNow, finalKg); state.records.set(u, e); rem.delete(u); prog = true; } catch {} } }
  rebuildPendingIndex(state, finalKg);
  return [...beforeUris].filter((u) => !state.records.has(u) && u !== excludeUri);
}
function verifyStage2ParentAuthorization(state, record, authContext, effectiveNow, cachedGraph = null) {
  const isKey = record.schema_version === "common-knowledge.key-rotation.v1.1" || record.schema_version === "common-knowledge.key-delegation.v1.1", keyGraph = cachedGraph ?? buildStateAuthorityGraph(state, authContext, isKey ? record : null, effectiveNow);
  if (record.schema_version === "common-knowledge.key-rotation.v1.1") { keyGraph.resolveRecordAuthority(record, null); const rt = record.mode === "rotate" ? keyGraph.revokedFromKey.get(record.old_pubkey) : undefined; if (rt !== undefined) assertI(record.created_at < rt && record.effective_at < rt && keyGraph.preCompromiseAnchors.has(recordCanonicalBlake3(record)), `rotation signer revoked`); return; }
  keyGraph.resolveRecordAuthority(record, null); if (record.schema_version === "common-knowledge.key-delegation.v1.1") return;
  const assertDirectOrRotated = (c, p, lbl) => { if (c.author_pubkey === p) return; let res = null; try { res = keyGraph.resolveRecordAuthority(c, p); } catch (e) { throw new IndexerError(`unauthorized ${lbl}: author_pubkey must match project.author_pubkey (${e.message})`); } assertI(res.mode === "rotated", `unauthorized ${lbl}: author_pubkey must match project.author_pubkey`); };

  const lookupEntry = (u) => (typeof u === "string" ? state.records.get(u) ?? null : null);
  const lookup = (u) => lookupEntry(u)?.record ?? null;
  const effectiveRevoked = mergeRevokedIds(state.revokedDelegationIds, authContext?.revokedDelegationIds);
  const authorizedOverrides = new Map();
  const resolveRec = (u) => authorizedOverrides.get(u) ?? (authContext?.resolveRecord ? authContext.resolveRecord(u) : lookup(u));

  const entryOrCtx = (u, ctxRec) => {
    if (ctxRec) {
      if (typeof ctxRec === "string" || ctxRec instanceof Uint8Array) {
        const verified = verifyFetchedPublicRecord(ctxRec, u, effectiveNow);
        validateRecordSchema(verified.record);
        return { uri: u, record: verified.record, recordBlake3: verified.recordBlake3, fromOverride: true };
      }
      const verified = verifyPublicRecordObject(ctxRec, u, effectiveNow);
      validateRecordSchema(ctxRec);
      return { uri: u, record: ctxRec, recordBlake3: verified.recordBlake3, fromOverride: true };
    }
    const existing = lookupEntry(u);
    return existing ? { uri: existing.uri, record: existing.record, recordBlake3: existing.recordBlake3, fromOverride: false } : null;
  };

  const resolveAuthorizedProject = (u, ctxRec, label) => {
    const pe = entryOrCtx(u, ctxRec);
    assertI(pe && pe.record.schema_version === "common-knowledge.project.v1", `verified parent ProjectRecord required for ${label}`);
    if (pe.fromOverride) authorizedOverrides.set(pe.uri, pe.record);
    return pe;
  };

  const resolveAuthorizedExperiment = (u, ctxRec, pe, label) => {
    const ee = entryOrCtx(u, ctxRec);
    assertI(ee && ee.record.schema_version === "common-knowledge.experiment.v1", `verified parent ExperimentRecord required for ${label}`);
    assertDirectOrRotated(ee.record, pe.record.author_pubkey, `ExperimentRecord for ${label}`);
    assertI(ee.record.project_uri === pe.uri, `ExperimentRecord project_uri disagrees with parent ProjectRecord for ${label}`);
    assertI(ee.record.project_slug === pe.record.project_slug, `ExperimentRecord project_slug disagrees with parent ProjectRecord for ${label}`);
    assertI(ee.record.project_record_blake3 === pe.recordBlake3, `ExperimentRecord project_record_blake3 mismatch for ${label}`);
    if (ee.fromOverride) authorizedOverrides.set(ee.uri, ee.record);
    return ee;
  };

  const recUri = (r) => (r && typeof r.author_pubkey === "string" && typeof r.signature?.canonical_storage_path === "string"
    ? `pubky://${r.author_pubkey}${r.signature.canonical_storage_path}` : null);

  const TRAINED_RELEASE_KINDS = new Set(["base_model", "fine_tuned_model", "lora_adapter", "quantized_gguf"]);

  const verifyReleaseSourceCheckpoint = (relRec, projEntry, expEntry, ckptOverride, label) => {
    const isTrained = relRec.experiment_uri != null || TRAINED_RELEASE_KINDS.has(relRec.release_kind);
    if (!isTrained) {
      assertI(
        relRec.source_checkpoint_uri == null && relRec.source_checkpoint_blake3 == null && relRec.source_bundle_merkle_blake3 == null,
        `untrained ReleaseRecord cannot carry source_checkpoint fields for ${label}`,
      );
      return null;
    }
    assertI(expEntry !== null, `trained ReleaseRecord requires verified ExperimentRecord for ${label}`);
    assertI(
      typeof relRec.source_checkpoint_uri === "string" && relRec.source_checkpoint_uri.length > 0,
      `trained ReleaseRecord requires source_checkpoint_uri for ${label}`,
    );
    const ckpt = resolveAuthorizedTarget(relRec.source_checkpoint_uri, ckptOverride, projEntry, expEntry, "checkpoint", label);
    assertI(
      ckpt.record.project_uri === relRec.project_uri
        && ckpt.record.experiment_uri === relRec.experiment_uri
        && ckpt.record.experiment_record_blake3 === expEntry.recordBlake3,
      `ReleaseRecord source_checkpoint lineage disagrees with project/experiment for ${label}`,
    );
    assertI(
      relRec.source_checkpoint_blake3 === ckpt.recordBlake3
        && relRec.source_bundle_merkle_blake3 === ckpt.record.bundle_merkle_blake3,
      `ReleaseRecord source_checkpoint hash mismatch for ${label}`,
    );
    return ckpt;
  };

  const authorizeOverridePublisher = (targetEntry, projEntry, expEntry, visited = new Set()) => {
    if (!targetEntry.fromOverride || visited.has(targetEntry.uri)) return;
    visited.add(targetEntry.uri);
    const tRec = targetEntry.record;
    const tExp = expEntry ?? (tRec.experiment_uri != null
      ? resolveAuthorizedExperiment(tRec.experiment_uri, tRec.experiment_uri === recUri(authContext?.experiment) ? authContext.experiment : null, projEntry, tRec.schema_version)
      : null);
    if (tRec.schema_version === "common-knowledge.release.v1") {
      const ckptOv = tRec.source_checkpoint_uri === recUri(authContext?.sourceCheckpoint)
        ? authContext.sourceCheckpoint
        : (tRec.source_checkpoint_uri === recUri(authContext?.parentReleaseCheckpoint) ? authContext.parentReleaseCheckpoint : null);
      verifyReleaseSourceCheckpoint(tRec, projEntry, tExp, ckptOv, `${tRec.schema_version} override`);
    }
    const tParentCkpt = tRec.parent_checkpoint_uri != null ? resolveRec(tRec.parent_checkpoint_uri) : null;
    const tParentRel = tRec.parent_release_uri != null ? resolveRec(tRec.parent_release_uri) : null;
    verifyPublisherAuthorization(tRec, {
      project: projEntry.record,
      experiment: tExp?.record ?? null,
      parentCheckpoint: tParentCkpt,
      parentProject: tParentCkpt ? (tParentCkpt.project_uri === projEntry.uri ? projEntry.record : resolveRec(tParentCkpt.project_uri)) : null,
      parentExperiment: tParentCkpt ? (tParentCkpt.experiment_uri === tExp?.uri ? tExp.record : resolveRec(tParentCkpt.experiment_uri)) : null,
      parentRelease: tParentRel,
      parentReleaseProject: tParentRel ? resolveRec(tParentRel.project_uri) : null,
      parentReleaseExperiment: tParentRel && tParentRel.experiment_uri != null ? resolveRec(tParentRel.experiment_uri) : null,
      parentReleaseCheckpoint: tParentRel && tParentRel.source_checkpoint_uri != null ? resolveRec(tParentRel.source_checkpoint_uri) : null,
      allowForkAnchor: Boolean(tParentCkpt && tParentCkpt.project_uri !== tRec.project_uri),
      nowUnixUs: effectiveNow,
      revokedDelegationIds: effectiveRevoked,
      resolveRecord: resolveRec,
      keyGraph,
    });
  };

  const resolveAuthorizedTarget = (u, ctxRec, projEntry, expEntry, allowedKind, label) => {
    const te = entryOrCtx(u, ctxRec);
    const okSchema = allowedKind === "checkpoint"
      ? te?.record.schema_version === "common-knowledge.checkpoint.v1"
      : (te?.record.schema_version === "common-knowledge.checkpoint.v1" || te?.record.schema_version === "common-knowledge.release.v1");
    assertI(Boolean(te && okSchema), `verified target ${allowedKind} required for ${label}`);
    if (te.fromOverride) {
      authorizeOverridePublisher(te, projEntry, expEntry);
      authorizedOverrides.set(te.uri, te.record);
    }
    return te;
  };

  if (record.schema_version === "common-knowledge.experiment.v1") {
    const pe = resolveAuthorizedProject(record.project_uri, authContext?.project, "ExperimentRecord");
    assertDirectOrRotated(record, pe.record.author_pubkey, "ExperimentRecord");
    assertI(record.project_slug === pe.record.project_slug, "ExperimentRecord project_slug disagrees with parent ProjectRecord");
    assertI(record.project_record_blake3 === pe.recordBlake3, "ExperimentRecord project_record_blake3 mismatch");
    return;
  }
  if (record.schema_version === "common-knowledge.checkpoint.v1" || record.schema_version === "common-knowledge.release.v1") {
    const pe = resolveAuthorizedProject(record.project_uri, authContext?.project, record.schema_version);
    const ee = record.experiment_uri != null
      ? resolveAuthorizedExperiment(record.experiment_uri, authContext?.experiment, pe, record.schema_version)
      : null;
    let parentCheckpointEntry = null;
    let parentProjEntry = null;
    let parentExpEntry = null;
    if (record.parent_checkpoint_uri != null) {
      parentCheckpointEntry = entryOrCtx(record.parent_checkpoint_uri, authContext?.parentCheckpoint);
      assertI(parentCheckpointEntry?.record.schema_version === "common-knowledge.checkpoint.v1", "verified parent CheckpointManifest required");
      const pRec = parentCheckpointEntry.record;
      parentProjEntry = pRec.project_uri === pe.uri ? pe : resolveAuthorizedProject(pRec.project_uri, authContext?.parentProject, "parentCheckpoint");
      parentExpEntry = pRec.experiment_uri === ee?.uri ? ee : resolveAuthorizedExperiment(pRec.experiment_uri, authContext?.parentExperiment, parentProjEntry, "parentCheckpoint");
      if (parentCheckpointEntry.fromOverride) authorizeOverridePublisher(parentCheckpointEntry, parentProjEntry, parentExpEntry);
    }
    let parentReleaseEntry = null;
    let parentRelProjEntry = null;
    let parentRelExpEntry = null;
    let parentRelCkptEntry = null;
    if (record.schema_version === "common-knowledge.release.v1") {
      verifyReleaseSourceCheckpoint(
        record,
        pe,
        ee,
        authContext?.sourceCheckpoint ?? authContext?.parentCheckpoint,
        "ReleaseRecord",
      );
    }
    if (record.parent_release_uri != null) {
      parentReleaseEntry = entryOrCtx(record.parent_release_uri, authContext?.parentRelease);
      assertI(parentReleaseEntry?.record.schema_version === "common-knowledge.release.v1", "verified parent ReleaseRecord required");
      const rRec = parentReleaseEntry.record;
      parentRelProjEntry = rRec.project_uri === pe.uri ? pe : resolveAuthorizedProject(rRec.project_uri, authContext?.parentReleaseProject, "parentRelease");
      parentRelExpEntry = rRec.experiment_uri != null
        ? (rRec.experiment_uri === ee?.uri ? ee : resolveAuthorizedExperiment(rRec.experiment_uri, authContext?.parentReleaseExperiment, parentRelProjEntry, "parentRelease"))
        : null;
      parentRelCkptEntry = verifyReleaseSourceCheckpoint(
        rRec,
        parentRelProjEntry,
        parentRelExpEntry,
        authContext?.parentReleaseCheckpoint,
        "parentRelease",
      );
      if (parentReleaseEntry.fromOverride) authorizeOverridePublisher(parentReleaseEntry, parentRelProjEntry, parentRelExpEntry);
    }
    const parentCheckpoint = parentCheckpointEntry?.record ?? null;
    const parentRelease = parentReleaseEntry?.record ?? null;
    verifyPublisherAuthorization(record, {
      project: pe.record,
      experiment: ee?.record ?? null,
      parentCheckpoint,
      parentProject: parentProjEntry?.record ?? null,
      parentExperiment: parentExpEntry?.record ?? null,
      parentRelease,
      parentReleaseProject: parentRelProjEntry?.record ?? null,
      parentReleaseExperiment: parentRelExpEntry?.record ?? null,
      parentReleaseCheckpoint: parentRelCkptEntry?.record ?? null,
      allowForkAnchor: authContext?.allowForkAnchor ?? Boolean(parentCheckpoint && parentCheckpoint.project_uri !== record.project_uri),
      nowUnixUs: effectiveNow,
      revokedDelegationIds: effectiveRevoked,
      resolveRecord: resolveRec,
      keyGraph,
    });
    return;
  }
  if (record.schema_version === "common-knowledge.contribution.v1") {
    const pe = resolveAuthorizedProject(record.project_uri, authContext?.project, "ContributionRecord");
    const ee = resolveAuthorizedExperiment(record.experiment_uri, authContext?.experiment, pe, "ContributionRecord");
    assertI(record.project_slug === pe.record.project_slug && record.experiment_id === ee.record.experiment_id, "ContributionRecord parent project/experiment mismatch");
    if (record.kind === "gradient_step") {
      const ce = resolveAuthorizedTarget(record.parent_checkpoint_uri, authContext?.parentCheckpoint, pe, ee, "checkpoint", "gradient_step");
      assertI(
        ce.record.project_uri === record.project_uri && ce.record.experiment_uri === record.experiment_uri && ce.record.experiment_record_blake3 === ee.recordBlake3,
        "gradient_step parent checkpoint lineage disagrees with project/experiment",
      );
      assertI(record.parent_checkpoint_blake3 === ce.recordBlake3 && record.parent_bundle_merkle_blake3 === ce.record.bundle_merkle_blake3, "gradient_step parent checkpoint hash mismatch");
    } else if (record.kind === "eval_result" || record.kind === "mirror_receipt") {
      const te = resolveAuthorizedTarget(record.target_uri, authContext?.target, pe, ee, "checkpoint_or_release", "ContributionRecord");
      assertI(te.record.project_uri === record.project_uri, "ContributionRecord target project_uri mismatch");
      if (te.record.experiment_uri != null) {
        assertI(te.record.experiment_uri === record.experiment_uri && te.record.experiment_record_blake3 === ee.recordBlake3, "ContributionRecord target experiment lineage mismatch");
      }
      assertI(record.target_record_blake3 === te.recordBlake3 && record.target_bundle_merkle_blake3 === te.record.bundle_merkle_blake3, "ContributionRecord target hash mismatch");
    }
    return;
  }
  if (record.schema_version === "common-knowledge.attestation.v1") {
    const pe = resolveAuthorizedProject(record.project_uri, authContext?.project, "AttestationRecord");
    const te = resolveAuthorizedTarget(record.target_uri, authContext?.target, pe, null, "checkpoint_or_release", "AttestationRecord");
    assertI(te.record.project_uri === record.project_uri, "AttestationRecord target project_uri mismatch");
    assertI(record.project_slug === pe.record.project_slug && record.target_record_blake3 === te.recordBlake3 && record.target_bundle_merkle_blake3 === te.record.bundle_merkle_blake3, "AttestationRecord parent/target hash mismatch");
    return;
  }
  if (record.schema_version === "common-knowledge.fork.v1") {
    const pp = resolveAuthorizedProject(record.parent_project_uri, authContext?.parentProject, "ForkRecord parent_project");
    const pe = resolveAuthorizedExperiment(record.parent_experiment_uri, authContext?.parentExperiment, pp, "ForkRecord parent_experiment");
    const pc = resolveAuthorizedTarget(record.parent_checkpoint_uri, authContext?.parentCheckpoint, pp, pe, "checkpoint", "ForkRecord parent_checkpoint");
    const np = resolveAuthorizedProject(record.new_project_uri, authContext?.newProject, "ForkRecord new_project");
    const ne = resolveAuthorizedExperiment(record.new_experiment_uri, authContext?.newExperiment, np, "ForkRecord new_experiment");
    const nc = resolveAuthorizedTarget(record.new_checkpoint_uri, authContext?.newCheckpoint, np, ne, "checkpoint", "ForkRecord new_checkpoint");
    assertI(record.parent_project_uri !== record.new_project_uri, "ForkRecord new_project_uri must differ from parent_project_uri");
    assertI(record.parent_project_slug === pp.record.project_slug, "ForkRecord parent_project_slug mismatch");
    assertDirectOrRotated(record, np.record.author_pubkey, "ForkRecord");
    assertI(
      pc.record.project_uri === record.parent_project_uri && pc.record.experiment_uri === record.parent_experiment_uri && pc.record.experiment_record_blake3 === pe.recordBlake3,
      "ForkRecord parent_checkpoint lineage mismatch",
    );
    assertI(
      nc.record.project_uri === record.new_project_uri && nc.record.experiment_uri === record.new_experiment_uri && nc.record.experiment_record_blake3 === ne.recordBlake3,
      "ForkRecord new_checkpoint lineage mismatch",
    );
    assertI(
      nc.record.parent_checkpoint_uri === record.parent_checkpoint_uri && nc.record.parent_checkpoint_blake3 === pc.recordBlake3,
      "ForkRecord new_checkpoint must anchor to parent_checkpoint",
    );
    assertI(record.parent_project_blake3 === pp.recordBlake3, "ForkRecord parent_project mismatch");
    assertI(record.parent_experiment_blake3 === pe.recordBlake3, "ForkRecord parent_experiment mismatch");
    assertI(record.parent_checkpoint_blake3 === pc.recordBlake3 && record.parent_bundle_merkle_blake3 === pc.record.bundle_merkle_blake3, "ForkRecord parent_checkpoint mismatch");
    assertI(record.new_project_blake3 === np.recordBlake3, "ForkRecord new_project mismatch");
    assertI(record.new_experiment_blake3 === ne.recordBlake3, "ForkRecord new_experiment mismatch");
    assertI(record.new_checkpoint_blake3 === nc.recordBlake3, "ForkRecord new_checkpoint mismatch");
  }
}

function runStage3Validation(record) {
  validateRecordSchema(record);
  validateRecordSpdx(record);
  validateRecordArtifacts(record);
  if (record.schema_version === "common-knowledge.dataset.v1") verifyDatasetIdentity(record);
  if (record.schema_version === "common-knowledge.checkpoint.v1") assertI(computeBundleMerkleBlake3(record.files) === record.bundle_merkle_blake3, "CheckpointManifest bundle_merkle_blake3 mismatch");
  if (record.schema_version === "common-knowledge.release.v1") assertI(computeBundleMerkleBlake3(record.artifacts) === record.bundle_merkle_blake3, "ReleaseRecord bundle_merkle_blake3 mismatch");
  if (record.schema_version === "common-knowledge.contribution.v1" && record.kind === "mirror_receipt") verifyMirrorChallengeProof(record);
}

function pruneExpiredPending(state, effectiveNow, pendingTtlUs) {
  for (const [uri, m] of [...state._pendingSources.entries()]) {
    for (const [srcKey, rec] of [...m.entries()]) {
      if (effectiveNow - rec.item.enqueuedAtUs > pendingTtlUs) {
        setPendingSourceEntry(state, uri, srcKey, ABSENT);
        state.pendingStats.evictedExpired += 1;
      }
    }
  }
}

function enqueuePendingChild(state, item, srcKey, limits) {
  const { maxPendingRecords, maxPendingPerAuthor, maxPendingPerHomeserver } = limits;
  const ops = [];
  const prevOwn = state._pendingSources.get(item.uri)?.get(srcKey) ?? ABSENT;
  if (prevOwn !== ABSENT) setPendingSourceEntry(state, item.uri, srcKey, ABSENT);

  const evictEntry = (victim) => {
    setPendingSourceEntry(state, victim.uri, victim.srcKey, ABSENT);
    state.pendingStats.evictedCapacity += 1;
    if (victim.srcKey !== DIRECT_SRC) {
      const undo = { kind: "pending", uri: victim.uri, srcKey: victim.srcKey, prevRec: victim.rec };
      if (victim.srcKey === srcKey && item.hsKey !== null) ops.push(undo);
      else appendUndoOpToHsLatest(state, victim.srcKey, undo);
    }
  };

  // Per-author quota: evict ONLY this author's oldest pending record (preferring same owner first).
  const pickAuthorVictim = () => {
    const all = allPendingEntriesOldestFirst(state);
    return all.find((e) => e.rec.item.author === item.author && e.srcKey === srcKey)
      ?? all.find((e) => e.rec.item.author === item.author)
      ?? null;
  };
  let authorCount = 0;
  for (const m of state._pendingSources.values()) {
    for (const rec of m.values()) if (rec.item.author === item.author) authorCount += 1;
  }
  while (authorCount >= maxPendingPerAuthor) {
    const victim = pickAuthorVictim();
    if (!victim) break;
    evictEntry(victim);
    authorCount -= 1;
  }

  // Per-homeserver quota: evict ONLY this homeserver's oldest pending record.
  if (item.hsKey !== null) {
    let hsCount = 0;
    for (const m of state._pendingSources.values()) if (m.has(item.hsKey)) hsCount += 1;
    while (hsCount >= maxPendingPerHomeserver) {
      const victim = allPendingEntriesOldestFirst(state).find((e) => e.srcKey === item.hsKey) ?? null;
      if (!victim) break;
      evictEntry(victim);
      hsCount -= 1;
    }
  }

  // Global quota: NEVER evict other compliant authors; only self-evict from incoming author or homeserver.
  while (countAllPendingEntries(state) >= maxPendingRecords) {
    const victim = pickAuthorVictim()
      ?? (item.hsKey !== null ? (allPendingEntriesOldestFirst(state).find((e) => e.srcKey === item.hsKey) ?? null) : null);
    if (!victim) {
      state.pendingStats.evictedCapacity += 1;
      return { admitted: false, ops };
    }
    evictEntry(victim);
  }

  setPendingSourceEntry(state, item.uri, srcKey, { item, ingestSeq: ++state._ingestSeq });
  if (item.hsKey !== null) {
    ops.push({ kind: "pending", uri: item.uri, srcKey, prevRec: prevOwn });
  }
  return { admitted: true, ops };
}

export function createCommonKnowledgeDomain(opts = {}) {
  const rollbackCfg = normalizeRollbackConfig(opts);
  const maxPendingRecords = opts.maxPendingRecords ?? DEFAULT_MAX_PENDING_RECORDS;
  const maxPendingPerAuthor = opts.maxPendingPerAuthor ?? Math.min(DEFAULT_MAX_PENDING_PER_AUTHOR, maxPendingRecords);
  const maxPendingPerHomeserver = opts.maxPendingPerHomeserver ?? Math.min(DEFAULT_MAX_PENDING_PER_HOMESERVER, maxPendingRecords);
  const pendingTtlUs = opts.pendingTtlUs ?? DEFAULT_PENDING_TTL_US;
  assertI(Number.isInteger(maxPendingRecords) && maxPendingRecords >= 1 && maxPendingRecords <= 10_000, "maxPendingRecords must be 1..=10000");
  assertI(Number.isInteger(maxPendingPerAuthor) && maxPendingPerAuthor >= 1 && maxPendingPerAuthor <= maxPendingRecords, "maxPendingPerAuthor must be 1..=maxPendingRecords");
  assertI(Number.isInteger(maxPendingPerHomeserver) && maxPendingPerHomeserver >= 1 && maxPendingPerHomeserver <= maxPendingRecords, "maxPendingPerHomeserver must be 1..=maxPendingRecords");
  assertI(Number.isSafeInteger(pendingTtlUs) && pendingTtlUs >= 1, "pendingTtlUs must be a positive integer");
  const pendingLimits = { maxPendingRecords, maxPendingPerAuthor, maxPendingPerHomeserver };

  return {
    name: "common-knowledge",
    groups: COMMON_KNOWLEDGE_PATH_GROUPS,
    publicStreamPaths: PUBLIC_WOT_STREAM_PATHS,
    privateStreamPaths: PRIVATE_OWNER_STREAM_PATHS,
    config: Object.freeze({ ...rollbackCfg, ...pendingLimits, pendingTtlUs }),
    createEmptyState: () => ({
      records: new Map(), tags: new Map(), collections: new Map(), mutes: new Map(), follows: new Map(),
      pending: new Map(), pendingStats: { evictedCapacity: 0, evictedExpired: 0, replayedAccepted: 0, replayedRejected: 0 },
      reseedRequired: new Map(), revokedDelegationIds: new Set(),
      recoveryKeys: new Map(), preCompromiseAnchors: new Set(),
      rejected: [], cursors: new Map(), _history: new Map(), _sources: emptyOwn(),
      _pendingSources: new Map(), _pendingByParent: new Map(), _pendingUriParents: new Map(), _ingestSeq: 0,
      _keyGraphCache: null, _lastEffectiveNow: null, _graphRotations: [],
    }),
    snapshotState, restoreState, queryState: queryDiscoveryState, paginateHomeserverList, crawlShardedListing, matchesHash: matchesBlake3Hash,

    acknowledgeCursorReseed(state, homeserverKey) {
      assertI(typeof homeserverKey === "string" && homeserverKey.length > 0, "homeserverKey is required");
      state.reseedRequired.delete(homeserverKey);
      state.cursors.delete(homeserverKey);
      state._history.delete(homeserverKey);
      let keyChanged = false;
      const hadKeyBefore = hasKeyLifecycleSources(state);
      for (const b of BUCKETS) {
        for (const uri of [...state._sources[b].keys()]) {
          if (state._sources[b].get(uri)?.has(homeserverKey)) {
            if (b === "records" && isKeyLifecycleUri(uri)) keyChanged = true;
            setSourceEntry(state, b, uri, homeserverKey, ABSENT);
          }
        }
      }
      for (const uri of [...state._pendingSources.keys()]) {
        if (state._pendingSources.get(uri)?.has(homeserverKey)) setPendingSourceEntry(state, uri, homeserverKey, ABSENT);
      }
      if (keyChanged || hadKeyBefore || hasKeyLifecycleSources(state)) {
        syncAuthorizedProjection(state, resolveNowUnixUs(state._lastEffectiveNow ?? undefined));
      }
    },

    scopeGroup(path) {
      const { collection } = parseCanonicalStoragePath(path);
      return collection === "releases" || collection === "forks" ? "ck_releases_forks" : `ck_${collection}`;
    },
    needsBody(path) { return COMMON_KNOWLEDGE_PATH_GROUPS.find((g) => g.id === this.scopeGroup(path)).needsBody; },
    timeOfPath(path) {
      const { params } = parseCanonicalStoragePath(path);
      const tid = params.checkpoint_id ?? params.timestamp_id ?? params.experiment_id ?? params.rotation_id ?? params.delegation_id;
      if (tid) return crockfordDecodeTimestampId(tid);
      if (params.day_bucket) return Date.UTC(Number(params.day_bucket.slice(1, 5)), Number(params.day_bucket.slice(5, 7)) - 1, Number(params.day_bucket.slice(7, 9))) * 1000;
      return null;
    },

    linksOf(record) {
      if (!isObj(record)) return [];
      const found = new Set(), add = (u) => { if (typeof u === "string" && u.startsWith("pubky://")) found.add(u); };
      for (const k of [
        "project_uri", "experiment_uri", "dataset_uri", "parent_checkpoint_uri", "checkpoint_uri",
        "source_checkpoint_uri", "parent_release_uri", "parent_fork_uri", "parent_project_uri",
        "parent_experiment_uri", "new_project_uri", "new_experiment_uri", "new_checkpoint_uri",
        "delegation_uri", "target_uri", "challenge_uri", "uri",
      ]) add(record[k]);
      add(record.ext?.key_delegation_uri);
      add(record.model_architecture?.base_model_uri);
      add(record.dataset_manifest_ref?.manifest_uri);
      add(record.publisher_delegation?.project_uri);
      add(record.publisher_delegation?.experiment_uri);
      for (const c of record.included_contributions ?? []) add(c?.contribution_uri);
      for (const a of record.supporting_attestations ?? []) add(a?.attestation_uri);
      for (const f of record.fork_lineage ?? []) add(f?.fork_uri);
      for (const it of record.items ?? []) add(it?.uri);
      if (isObj(record.content)) for (const it of record.content.items ?? []) add(it?.uri);
      else if (typeof record.content === "string" && record.content.trim().startsWith("{")) {
        try { const p = parseStrictIJson(record.content); if (isObj(p)) for (const it of p.items ?? []) add(it?.uri); } catch {}
      }
      return [...found];
    },

    reviveData(serialized) {
      const state = this.createEmptyState();
      if (!isObj(serialized)) return state;
      for (const bucket of BUCKETS) {
        for (const [uri, val] of Object.entries(serialized[bucket] ?? {})) {
          if (uri !== "__proto__" && uri !== "constructor" && uri !== "prototype") setSourceEntry(state, bucket, uri, DIRECT_SRC, { value: val, ingestSeq: ++state._ingestSeq });
        }
      }
      return state;
    },

    reduce(state, event) {
      const { type, fetchedUri, path, rawBytes, etag = null, contentHash = null, nowUnixUs = undefined, authContext = null, allowPending = true } = event;
      const origin = parseAndBindOrigin(fetchedUri, path), effectivePath = origin.path;

      if (type === "DEL") {
        assertI(typeof path === "string" && path.length > 0, "DEL event requires explicit path");
        const bucket = routePathBucket(effectivePath);
        const guard = prepareCursorGuard(state, event, origin, true);
        if (bucket === null) {
          commitCursorSnapshot(state, guard, [], rollbackCfg);
          return { accepted: true, action: "skipped_unrelated_social", uri: fetchedUri };
        }
        const needsSync = bucket === "records" && (isKeyLifecycleUri(fetchedUri) || hasKeyLifecycleSources(state));
        return withTx(state, needsSync, () => {
          const ops = [];
          if (bucket === "records") {
            const srcKey = guard ? guard.hsKey : DIRECT_SRC, pm = state._pendingSources.get(fetchedUri);
            for (const sk of srcKey !== DIRECT_SRC ? [srcKey, DIRECT_SRC] : [srcKey]) {
              const pre = pm && pm.has(sk) ? pm.get(sk) : ABSENT;
              if (pre !== ABSENT) { setPendingSourceEntry(state, fetchedUri, sk, ABSENT); if (guard) ops.push({ kind: "pending", uri: fetchedUri, srcKey: sk, prevRec: pre }); }
            }
          }
          for (const op of recordBucketMutation(state, guard, bucket, fetchedUri, ABSENT, true)) ops.push(op);
          const evictedRecords = needsSync ? syncAuthorizedProjection(state, resolveNowUnixUs(nowUnixUs ?? state._lastEffectiveNow ?? undefined), fetchedUri) : [];
          commitCursorSnapshot(state, guard, ops, rollbackCfg);
          return evictedRecords.length ? { accepted: true, action: "deleted", uri: fetchedUri, evictedRecords } : { accepted: true, action: "deleted", uri: fetchedUri };
        });
      }
      assertI(type === "PUT" && Boolean(rawBytes), "PUT event requires rawBytes");

      const guard = prepareCursorGuard(state, event, origin, false);
      const bytes = toBytes(rawBytes);
      assertI(etag === null || matchesBlake3Hash(bytes, etag), "BLAKE3 ETag mismatch on fetched body");
      assertI(contentHash === null || matchesBlake3Hash(bytes, contentHash), "BLAKE3 /events-stream content_hash mismatch");

      const kind = classifyPath(effectivePath);
      if (kind === "tags") {
        const tag = validateSocialTagRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "tags", fetchedUri, tag, rollbackCfg);
        return { accepted: true, action: "indexed_discovery_tag", uri: fetchedUri, tag };
      }
      if (kind === "follows") {
        const follow = validateSocialFollowRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "follows", fetchedUri, follow, rollbackCfg);
        return { accepted: true, action: "indexed_social_follow", uri: fetchedUri, follow };
      }
      if (kind === "collections") {
        const collection = validateSocialCollectionRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "collections", fetchedUri, collection, rollbackCfg);
        return { accepted: true, action: "indexed_social_collection", uri: fetchedUri, collection };
      }
      if (kind === "posts") {
        assertI(bytes.byteLength > 0 && bytes.byteLength <= MANIFEST_RECORD_MAX_BYTES, `social post exceeds ${MANIFEST_RECORD_MAX_BYTES}-byte ceiling or is empty`);
        let parsed = null;
        try { parsed = parseStrictIJson(bytes); } catch {
          commitCursorSnapshot(state, guard, [], rollbackCfg);
          return { accepted: true, action: "skipped_non_collection_post", uri: fetchedUri };
        }
        if (isObj(parsed) && parsed.kind === "collection") {
          const collection = validateSocialCollectionRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
          applyMutation(state, guard, "collections", fetchedUri, collection, rollbackCfg);
          return { accepted: true, action: "indexed_social_collection", uri: fetchedUri, collection };
        }
        commitCursorSnapshot(state, guard, [], rollbackCfg);
        return { accepted: true, action: "skipped_non_collection_post", uri: fetchedUri };
      }
      if (kind === "legacy_posts") {
        assertI(bytes.byteLength <= MANIFEST_RECORD_MAX_BYTES, `legacy social post exceeds ${MANIFEST_RECORD_MAX_BYTES}-byte ceiling`);
        commitCursorSnapshot(state, guard, [], rollbackCfg);
        return { accepted: true, action: "skipped_non_collection_post", uri: fetchedUri };
      }
      if (kind === "skip_social") {
        assertI(bytes.byteLength <= MANIFEST_RECORD_MAX_BYTES, `unrelated social record exceeds ${MANIFEST_RECORD_MAX_BYTES}-byte ceiling`);
        commitCursorSnapshot(state, guard, [], rollbackCfg);
        return { accepted: true, action: "skipped_unrelated_social", uri: fetchedUri };
      }
      if (kind === "mutes") {
        const mute = validateSocialMuteRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "mutes", fetchedUri, mute, rollbackCfg);
        return { accepted: true, action: "indexed_social_mute", uri: fetchedUri, mute };
      }

      // Stage 1: byte ceiling + strict I-JSON + path/URI binding + strict Ed25519 + mandatory future-skew
      const parsedPath = parseCanonicalStoragePath(effectivePath);
      const maxBytes = MANIFEST_SCHEMAS.has(parsedPath.schemaVersion) ? MANIFEST_RECORD_MAX_BYTES : COMPACT_RECORD_MAX_BYTES;
      assertI(bytes.byteLength <= maxBytes, `record exceeds ${maxBytes}-byte client ceiling`);
      const effectiveNow = resolveNowUnixUs(nowUnixUs ?? authContext?.nowUnixUs);
      state._lastEffectiveNow = effectiveNow;
      const effectiveRevoked = mergeRevokedIds(state.revokedDelegationIds, authContext?.revokedDelegationIds);
      if (allowPending) pruneExpiredPending(state, effectiveNow, pendingTtlUs);
      const { record, recordBlake3 } = verifyFetchedPublicRecord(bytes, fetchedUri, effectiveNow);
      assertI(record.signature.canonical_storage_path === effectivePath, "event.path disagrees with signed canonical_storage_path");
      if (record.ext?.key_delegation_uri != null) {
        const rtype = SCHEMA_TO_RECORD_TYPE[record.schema_version];
        assertI(ALLOWED_DELEGATED_RECORD_TYPES.includes(rtype), `KeyDelegationRecord cannot authorize ${rtype}`);
      }

      const entry = { uri: fetchedUri, path: effectivePath, group: this.scopeGroup(effectivePath), schemaVersion: parsedPath.schemaVersion, recordBlake3, etag: computeBlake3Etag(bytes), links: this.linksOf(record), record };
      const missingParents = getMissingParents(state, record, authContext);
      if (missingParents.length > 0) {
        // Validate Stage 3 before buffering so malformed/unsigned/SPDX-violating records never poison the queue.
        runStage3Validation(record);
        if (!allowPending) {
          return { accepted: false, action: "missing_parent", uri: fetchedUri, missingParents };
        }
        const srcKey = guard ? guard.hsKey : DIRECT_SRC;
        const { admitted, ops: pendingOps } = enqueuePendingChild(state, {
          uri: fetchedUri, entry, missingParents, enqueuedAtUs: effectiveNow,
          hsKey: guard?.hsKey ?? null, author: record.author_pubkey,
          revokedDelegationIds: effectiveRevoked ? new Set(effectiveRevoked) : null,
        }, srcKey, pendingLimits);
        commitCursorSnapshot(state, guard, pendingOps, rollbackCfg);
        if (!admitted) {
          return { accepted: false, action: "pending_capacity_full", uri: fetchedUri, missingParents };
        }
        return { accepted: true, action: "pending_parent", uri: fetchedUri, missingParents };
      }

      // Stage 2: Parent & publisher authorization BEFORE schema/SPDX/artifact rejection (common-knowledge-v1.md 123-134)
      verifyStage2ParentAuthorization(state, record, authContext, effectiveNow);

      // Stage 3: Draft 2020-12 schema + OL9 SPDX + artifact/locator safety + dataset ID/URN + Merkle + mirror challenge
      runStage3Validation(record);

      return withTx(state, isKeyLifecycleUri(fetchedUri) || hasKeyLifecycleSources(state), () => {
        const ops = [];
        if (allowPending) {
          const ownSrcKey = guard ? guard.hsKey : DIRECT_SRC, ownPend = state._pendingSources.get(fetchedUri)?.get(ownSrcKey) ?? ABSENT;
          if (ownPend !== ABSENT) { setPendingSourceEntry(state, fetchedUri, ownSrcKey, ABSENT); if (guard) ops.push({ kind: "pending", uri: fetchedUri, srcKey: ownSrcKey, prevRec: ownPend }); }
        }
        for (const op of recordBucketMutation(state, guard, "records", fetchedUri, entry)) ops.push(op);
        const evictedRecords = isKeyLifecycleUri(fetchedUri) ? syncAuthorizedProjection(state, effectiveNow, fetchedUri) : [];

        const replayedAccepted = [], replayedRejected = [];
        if (allowPending) {
          const replayedAcceptedSet = new Set(), worklist = [fetchedUri], maxCascadeSteps = Math.max(maxPendingRecords + 1, 64);
          let steps = 0;
          while (worklist.length > 0 && steps < maxCascadeSteps) {
            const arrivedUri = worklist.shift(); steps += 1;
            const dependents = state._pendingByParent.get(arrivedUri);
            if (!dependents || dependents.size === 0) continue;
            for (const childUri of [...dependents]) {
              const ownerMap = state._pendingSources.get(childUri);
              if (!ownerMap || ownerMap.size === 0) continue;
              for (const [childSrcKey, childRec] of [...ownerMap.entries()]) {
                const item = childRec.item, stillMissing = getMissingParents(state, item.entry.record, null);
                if (stillMissing.length > 0) { item.missingParents = stillMissing; materializePendingUri(state, childUri); continue; }
                setPendingSourceEntry(state, childUri, childSrcKey, ABSENT);
                const childRevoked = mergeRevokedIds(effectiveRevoked, item.revokedDelegationIds), childHsKey = childSrcKey === DIRECT_SRC ? null : childSrcKey;
                if (childHsKey !== null) {
                  const childPendingUndo = { kind: "pending", uri: childUri, srcKey: childSrcKey, prevRec: childRec };
                  if (guard && childHsKey === guard.hsKey) ops.push(childPendingUndo);
                  else appendUndoOpToHsLatest(state, childHsKey, childPendingUndo);
                }
                try {
                  verifyStage2ParentAuthorization(state, item.entry.record, childRevoked ? { revokedDelegationIds: childRevoked } : null, effectiveNow);
                  const childOps = recordBucketMutation(state, childHsKey !== null ? { hsKey: childHsKey } : null, "records", childUri, item.entry);
                  for (const op of childOps) {
                    if (guard && childHsKey === guard.hsKey) ops.push(op);
                    else if (childHsKey !== null) appendUndoOpToHsLatest(state, childHsKey, op);
                  }
                  state.pendingStats.replayedAccepted += 1;
                  if (!replayedAcceptedSet.has(childUri)) { replayedAcceptedSet.add(childUri); replayedAccepted.push(childUri); worklist.push(childUri); }
                } catch (replayErr) {
                  state.pendingStats.replayedRejected += 1; replayedRejected.push({ uri: childUri, reason: replayErr.message });
                }
              }
            }
          }
        }
        commitCursorSnapshot(state, guard, ops, rollbackCfg);
        const res = { accepted: true, action: "indexed_record", uri: fetchedUri, entry };
        if (evictedRecords.length) res.evictedRecords = evictedRecords;
        if (replayedAccepted.length || replayedRejected.length) { res.replayedAccepted = replayedAccepted; res.replayedRejected = replayedRejected; }
        return res;
      });
    },

    reduceBatch(state, events) {
      assertI(Array.isArray(events), "events must be an array");
      const preBatchSnap = snapshotState(state);
      const preBatchCursor = new Map();
      const results = [];
      for (const evt of events) {
        try {
          const origin = parseAndBindOrigin(evt.fetchedUri, evt.path);
          const hsKey = evt.cursor !== undefined && evt.cursor !== null ? (evt.homeserverKey ?? origin.author) : null;
          if (hsKey && !preBatchCursor.has(hsKey)) preBatchCursor.set(hsKey, state.cursors.get(hsKey)?.cursor ?? 0n);
          results.push(this.reduce(state, evt));
        } catch (err) {
          if (err?.code === "CURSOR_RESEED_REQUIRED") {
            const reseedInfo = err.hsKey ? state.reseedRequired.get(err.hsKey) : null;
            restoreState(state, preBatchSnap);
            if (err.hsKey && reseedInfo) state.reseedRequired.set(err.hsKey, reseedInfo);
            err.rolledBack = false;
            throw err;
          }
          const rbHs = err?.code === "CURSOR_ROLLBACK" ? err.hsKey : null;
          const preHsCursor = rbHs !== null ? (preBatchCursor.get(rbHs) ?? 0n) : 0n;
          const keepDeepRollback = rbHs !== null && err.restoredCursor < preHsCursor;
          restoreState(state, preBatchSnap);
          if (keepDeepRollback) {
            rollbackHsDeltaHistory(state, rbHs, err.restoredCursor, preHsCursor);
          }
          if (err && typeof err === "object") err.rolledBack = true;
          throw err;
        }
      }
      return results;
    },

    async resolveWithUntrustedAccelerator({ ast, acceleratorQuery, sovereignCrawl, fetchCanonicalUri, state, authContext = null, nowUnixUs = undefined, viewerPubkey = undefined }) {
      const compiled = compilePerspectiveQuery(ast);
      const muted = mutedSetForViewer(state, viewerPubkey);
      let candidates, usedSovereignFallback = false;
      try {
        candidates = await acceleratorQuery(compiled);
        assertI(Array.isArray(candidates), "accelerator returned non-array");
      } catch { usedSovereignFallback = true; candidates = await sovereignCrawl(compiled); }

      const verified = [], rejected = [];
      for (const cand of candidates) {
        if (verified.length >= compiled.limit) break;
        const uri = typeof cand === "string" ? cand : cand?.uri;
        const catalogLicense = isObj(cand) ? cand.catalog_license : undefined;
        if (catalogLicense !== undefined && catalogLicense !== null) {
          try { evaluateCatalogLicense(catalogLicense); }
          catch (err) { rejected.push({ uri: String(uri ?? ""), reason: `disallowed catalog_license (OL13): ${err.message}` }); continue; }
        }
        if (typeof uri !== "string" || !uri.startsWith("pubky://") || /^(?:hf:\/\/|https?:\/\/huggingface\.co)/i.test(uri)) {
          rejected.push({ uri: String(uri ?? ""), reason: "excluded non-canonical or repo-only HF identifier (OL13)" }); continue;
        }
        const rest = uri.slice("pubky://".length), slash = rest.indexOf("/");
        if (slash !== 52 || !isValidPubkyId(rest.slice(0, 52))) { rejected.push({ uri, reason: "invalid pubky:// host" }); continue; }
        const host = rest.slice(0, 52), path = rest.slice(52);
        if (muted.has(host)) { rejected.push({ uri, reason: "excluded muted identity for viewer" }); continue; }
        if (path.startsWith("/pub/social/v1/tags/")) { rejected.push({ uri, reason: "social-tag URI forbidden in record-only accelerator resolution" }); continue; }
        let parsedPath;
        try { parsedPath = parseCanonicalStoragePath(path); } catch (err) { rejected.push({ uri, reason: err.message }); continue; }
        if (parsedPath.collection !== compiled.collection) { rejected.push({ uri, reason: `collection '${parsedPath.collection}' != '${compiled.collection}'` }); continue; }
        try {
          const sm = state._sources.records.get(uri), prevDirect = sm && sm.has(DIRECT_SRC) ? sm.get(DIRECT_SRC) : ABSENT;
          const fetched = await fetchCanonicalUri(uri);
          const res = this.reduce(state, { type: "PUT", fetchedUri: uri, path, rawBytes: fetched.rawBytes, etag: fetched.etag ?? null, authContext, nowUnixUs, allowPending: false });
          if (!res.entry) {
            rejected.push({ uri, reason: (res.action === "missing_parent" || res.action === "pending_parent") ? "missing required parent record" : "record not indexed" }); continue;
          }
          if (isRecordMuted(res.entry.record, uri, muted)) {
            setSourceEntry(state, "records", uri, DIRECT_SRC, prevDirect);
            rejected.push({ uri, reason: "excluded muted identity for viewer" }); continue;
          }
          if (!recordMatchesAstFilters(res.entry, compiled.filters)) {
            setSourceEntry(state, "records", uri, DIRECT_SRC, prevDirect);
            rejected.push({ uri, reason: "record failed local Perspective AST filters" }); continue;
          }
          verified.push(res.entry);
        } catch (err) { rejected.push({ uri, reason: err.message }); }
      }
      return { verified, rejected, usedSovereignFallback };
    },
  };
}
