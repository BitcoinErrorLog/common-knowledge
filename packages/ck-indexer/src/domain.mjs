// SPDX-License-Identifier: Apache-2.0
// CommonKnowledgeDomain for @synonymdev/pubky-indexer 0.3.0: exact 3-stage hard-drop ingestion,
// Draft 2020-12 schema conformance, publisher authorization, sharded pagination, social collections/mutes,
// cursor rollback snapshots, validated DEL, and untrusted accelerator boundary.

import { blake3, blake3Base64 } from "./blake3.mjs";
import {
  computeBundleMerkleBlake3, computeSocialTagId, crockfordDecodeTimestampId, crockfordEncodeHashId,
  isValidHashId, isValidPubkyId, isValidSlugId, isValidTimestampId, MAX_FUTURE_SKEW_MICROS,
  MAX_URI_CODEPOINTS, MIN_TIMESTAMP_MICROS, parseCanonicalStoragePath, parseStrictIJson,
  resolveNowUnixUs, validateRecordArtifacts, verifyDatasetIdentity, verifyFetchedPublicRecord,
  verifyMirrorChallengeProof, verifyPublisherAuthorization,
} from "./crypto.mjs";
import { validateRecordSchema } from "./schema.mjs";
import { evaluateCatalogLicense, validateRecordSpdx } from "./spdx.mjs";

export const MAX_EVENT_STREAM_USERS = 50, MAX_EVENT_STREAM_PATHS = 5, DEFAULT_LIST_LIMIT = 1000;
export const MAX_BIGINT_CURSOR = 9_223_372_036_854_775_807n;
export const COMPACT_RECORD_MAX_BYTES = 65_536, MANIFEST_RECORD_MAX_BYTES = 524_288;
const MAX_COLLECTION_ITEMS = 100, MAX_HISTORY_SNAPSHOTS = 16;
const MANIFEST_SCHEMAS = new Set(["common-knowledge.dataset.v1", "common-knowledge.checkpoint.v1", "common-knowledge.release.v1"]);

export const COMMON_KNOWLEDGE_PATH_GROUPS = Object.freeze([
  Object.freeze({ id: "ck_projects", paths: ["/pub/common-knowledge/v1/projects/"], history: "full", needsBody: "render" }),
  Object.freeze({ id: "ck_experiments", paths: ["/pub/common-knowledge/v1/experiments/"], history: "full", needsBody: "render" }),
  Object.freeze({ id: "ck_datasets", paths: ["/pub/common-knowledge/v1/datasets/"], history: "full", needsBody: "later" }),
  Object.freeze({ id: "ck_checkpoints", paths: ["/pub/common-knowledge/v1/checkpoints/"], history: "window", needsBody: "render" }),
  Object.freeze({ id: "ck_contributions", paths: ["/pub/common-knowledge/v1/contributions/"], history: "window", needsBody: "later" }),
  Object.freeze({ id: "ck_attestations", paths: ["/pub/common-knowledge/v1/attestations/"], history: "window", needsBody: "later" }),
  Object.freeze({ id: "ck_releases_forks", paths: ["/pub/common-knowledge/v1/releases/", "/pub/common-knowledge/v1/forks/"], history: "full", needsBody: "render" }),
]);
export const PUBLIC_WOT_STREAM_PATHS = Object.freeze(["/pub/common-knowledge/v1/", "/pub/social/v1/follows/", "/pub/social/v1/tags/", "/pub/social/v1/posts/"]);
export const PRIVATE_OWNER_STREAM_PATHS = Object.freeze(["/priv/social/v1/mutes/", "/priv/common-knowledge/v1/state/"]);

const QUOTED_ETAG_RE = /^"([A-Za-z0-9+/]{43}=)"$/, UNQUOTED_B3_RE = /^([A-Za-z0-9+/]{43}=)$/;
const DECIMAL_BIGINT_RE = /^(?:0|[1-9][0-9]*)$/;
const SOCIAL_TAG_PATH_RE = /^\/pub\/social\/v1\/tags\/([0-9A-HJKMNP-TV-Z]{25}[048CGMRW])\.json$/;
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

export class EventStreamCursorTracker {
  constructor() { this.marks = new Map(); this.history = new Map(); }
  advance(homeserverKey, evt, onRollback = null) {
    const cursor = parseNumericCursor(evt.cursor), prev = this.marks.get(homeserverKey);
    if (prev) {
      if (cursor < prev.cursor) {
        const hist = this.history.get(homeserverKey) ?? [];
        const restored = [...hist].reverse().find((m) => m.cursor <= cursor) ?? null;
        if (restored) this.marks.set(homeserverKey, restored);
        else this.marks.delete(homeserverKey);
        if (typeof onRollback === "function") onRollback(restored ? restored.cursor : 0n, prev.cursor);
        throw new IndexerError(`homeserver log rollback detected: cursor ${cursor} < ${prev.cursor}`, {
          code: "CURSOR_ROLLBACK", rolledBack: true, restoredCursor: restored ? restored.cursor : 0n,
        });
      }
      assertI(cursor !== prev.cursor || (prev.uri === evt.uri && prev.type === evt.type && prev.contentHash === evt.contentHash), `homeserver high-water mark conflict at cursor ${cursor}`);
    }
    const mark = { cursor, author: evt.author, type: evt.type, path: evt.path, uri: evt.uri, contentHash: evt.contentHash ?? null };
    this.marks.set(homeserverKey, mark);
    const hist = this.history.get(homeserverKey) ?? [];
    hist.push(mark);
    if (hist.length > MAX_HISTORY_SNAPSHOTS) hist.shift();
    this.history.set(homeserverKey, hist);
    return mark;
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

const ALLOWED_AST_COLLECTIONS = new Set(["projects", "experiments", "datasets", "checkpoints", "contributions", "attestations", "releases", "forks"]);
const ALLOWED_AST_FIELDS = new Set(["project_slug", "author_pubkey", "license_spdx", "release_kind", "label", "min_step"]);
const ALLOWED_AST_OPS = new Set(["eq", "in", "gte"]);

function validateAstScalar(field, v) {
  if (field === "min_step") { assertI(typeof v === "number" && Number.isSafeInteger(v) && v >= 0 && v <= 999_999_999_999, "min_step filter value must be safe integer 0..=999999999999"); return v; }
  assertI(typeof v === "string" && v.length > 0, `invalid Perspective AST value for '${field}'`);
  assertI(!RAW_CYPHER_RE.test(v), `raw Cypher injection rejected in Perspective AST filter '${field}'`);
  if (field === "project_slug") assertI(isValidSlugId(v), "invalid project_slug filter");
  if (field === "author_pubkey") assertI(isValidPubkyId(v), "invalid author_pubkey filter");
  if (field === "license_spdx") assertI(SPDX_FILTER_RE.test(v), "invalid license_spdx filter");
  if (field === "release_kind") assertI(RELEASE_KIND_RE.test(v), "invalid release_kind filter");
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
          : rec[f.field];
    if (f.op === "eq" && actual !== f.value) return false;
    if (f.op === "in" && !f.value.includes(actual)) return false;
    if (f.op === "gte" && (typeof actual !== "number" || actual < f.value)) return false;
  }
  return true;
}

const BUCKETS = ["records", "tags", "collections", "mutes"];
const ABSENT = Symbol("ABSENT"), DIRECT_SRC = Symbol("DIRECT");
const emptyOwn = () => ({ records: new Map(), tags: new Map(), collections: new Map(), mutes: new Map() });
const cloneOwn = (o) => ({ records: new Map(o.records), tags: new Map(o.tags), collections: new Map(o.collections), mutes: new Map(o.mutes) });
const cloneSources = (src) => Object.fromEntries(BUCKETS.map((b) => [b, new Map([...src[b]].map(([u, m]) => [u, new Map(m)]))]));
const srcKeyStr = (k) => (k === DIRECT_SRC ? "" : String(k));

const snapshotState = (s) => ({
  records: new Map(s.records), tags: new Map(s.tags), collections: new Map(s.collections),
  mutes: new Map(s.mutes), cursors: new Map(s.cursors), rejected: [...s.rejected], _sources: cloneSources(s._sources), _ingestSeq: s._ingestSeq,
});

function restoreState(s, snap) {
  for (const key of [...BUCKETS, "cursors"]) { s[key].clear(); for (const [k, v] of snap[key]) s[key].set(k, v); }
  if (snap._sources) for (const b of BUCKETS) { s._sources[b].clear(); for (const [u, m] of snap._sources[b]) s._sources[b].set(u, new Map(m)); }
  if (typeof snap._ingestSeq === "number") s._ingestSeq = snap._ingestSeq;
  s.rejected.length = 0; s.rejected.push(...snap.rejected);
}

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
}

function restoreHsSnapshot(state, hsKey, target) {
  for (const b of BUCKETS) {
    for (const [u, v] of target.own[b]) {
      setSourceEntry(state, b, u, hsKey, v);
      if (target.direct[b].has(u)) setSourceEntry(state, b, u, DIRECT_SRC, target.direct[b].get(u));
    }
  }
  if (target.mark) state.cursors.set(hsKey, target.mark);
  else state.cursors.delete(hsKey);
}

function routePathKind(path) {
  if (SOCIAL_TAG_PATH_RE.test(path)) return "tags";
  const cm = SOCIAL_COL_PATH_RE.exec(path);
  if ((cm && (isValidSlugId(cm[1]) || isValidHashId(cm[1]) || isValidTimestampId(cm[1]))) || SOCIAL_POST_PATH_RE.test(path)) return "collections";
  if (SOCIAL_MUTE_PATH_RE.test(path)) return "mutes";
  parseCanonicalStoragePath(path);
  return "records";
}

function prepareCursorGuard(state, event, origin, requireCursor) {
  if (event.cursor === undefined || event.cursor === null) {
    assertI(!requireCursor, "DEL event requires monotonic numeric cursor");
    return null;
  }
  const hsKey = event.homeserverKey ?? origin.author, cursor = parseNumericCursor(event.cursor), prev = state.cursors.get(hsKey);
  if (prev) {
    if (cursor < prev.cursor) {
      const hist = state._history.get(hsKey) ?? [];
      let target = hist[0] ?? null;
      for (const h of hist) if (h.cursor <= cursor) target = h;
      if (target) {
        restoreHsSnapshot(state, hsKey, target);
        state._history.set(hsKey, hist.filter((h) => h.cursor <= target.cursor));
      }
      throw new IndexerError(`homeserver log rollback detected: cursor ${cursor} < ${prev.cursor}`, {
        code: "CURSOR_ROLLBACK", rolledBack: true, restoredCursor: target ? target.cursor : 0n, hsKey,
      });
    }
    assertI(cursor !== prev.cursor || (prev.uri === origin.uri && prev.type === event.type && prev.contentHash === (event.contentHash ?? null)), `homeserver high-water mark conflict at cursor ${cursor}`);
  }
  return { hsKey, cursor, mark: { cursor, author: origin.author, type: event.type, path: origin.path, uri: origin.uri, contentHash: event.contentHash ?? null } };
}

function applyMutation(state, guard, bucket, uri, nextVal, clearDirect = false) {
  const srcKey = guard ? guard.hsKey : DIRECT_SRC;
  const m = state._sources[bucket].get(uri);
  const preOwn = m && m.has(srcKey) ? m.get(srcKey) : ABSENT;
  const preDirect = clearDirect && m && m.has(DIRECT_SRC) ? m.get(DIRECT_SRC) : ABSENT;
  const nextRec = nextVal === ABSENT ? ABSENT : { value: nextVal, ingestSeq: ++state._ingestSeq };
  setSourceEntry(state, bucket, uri, srcKey, nextRec);
  if (clearDirect && preDirect !== ABSENT) setSourceEntry(state, bucket, uri, DIRECT_SRC, ABSENT);
  if (!guard) return;
  let hist = state._history.get(guard.hsKey);
  if (!hist) { hist = [{ cursor: 0n, mark: null, own: emptyOwn(), direct: emptyOwn() }]; state._history.set(guard.hsKey, hist); }
  for (const h of hist) {
    if (!h.own[bucket].has(uri)) h.own[bucket].set(uri, preOwn);
    if (clearDirect && preDirect !== ABSENT && !h.direct[bucket].has(uri)) h.direct[bucket].set(uri, preDirect);
  }
  const prevTop = hist[hist.length - 1];
  const nextOwn = cloneOwn(prevTop.own), nextDirect = cloneOwn(prevTop.direct);
  nextOwn[bucket].set(uri, nextRec);
  if (clearDirect && preDirect !== ABSENT) nextDirect[bucket].set(uri, ABSENT);
  state.cursors.set(guard.hsKey, guard.mark);
  hist.push({ cursor: guard.cursor, mark: guard.mark, own: nextOwn, direct: nextDirect });
  if (hist.length > MAX_HISTORY_SNAPSHOTS + 1) hist.splice(1, hist.length - (MAX_HISTORY_SNAPSHOTS + 1));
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
  const records = [], tags = [], collections = [];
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
  return { records, tags, collections };
}

export function createCommonKnowledgeDomain() {
  return {
    name: "common-knowledge",
    groups: COMMON_KNOWLEDGE_PATH_GROUPS,
    publicStreamPaths: PUBLIC_WOT_STREAM_PATHS,
    privateStreamPaths: PRIVATE_OWNER_STREAM_PATHS,
    createEmptyState: () => ({ records: new Map(), tags: new Map(), collections: new Map(), mutes: new Map(), rejected: [], cursors: new Map(), _history: new Map(), _sources: emptyOwn(), _ingestSeq: 0 }),
    snapshotState, restoreState, queryState: queryDiscoveryState, paginateHomeserverList, crawlShardedListing, matchesHash: matchesBlake3Hash,

    scopeGroup(path) {
      const { collection } = parseCanonicalStoragePath(path);
      return collection === "releases" || collection === "forks" ? "ck_releases_forks" : `ck_${collection}`;
    },
    needsBody(path) { return COMMON_KNOWLEDGE_PATH_GROUPS.find((g) => g.id === this.scopeGroup(path)).needsBody; },
    timeOfPath(path) {
      const { params } = parseCanonicalStoragePath(path);
      const tid = params.checkpoint_id ?? params.timestamp_id ?? params.experiment_id;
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
      const { type, fetchedUri, path, rawBytes, etag = null, contentHash = null, nowUnixUs = undefined, authContext = null } = event;
      const origin = parseAndBindOrigin(fetchedUri, path), effectivePath = origin.path;

      if (type === "DEL") {
        assertI(typeof path === "string" && path.length > 0, "DEL event requires explicit path");
        const bucket = routePathKind(effectivePath);
        const guard = prepareCursorGuard(state, event, origin, true);
        applyMutation(state, guard, bucket, fetchedUri, ABSENT, true);
        return { accepted: true, action: "deleted", uri: fetchedUri };
      }
      assertI(type === "PUT" && Boolean(rawBytes), "PUT event requires rawBytes");

      const guard = prepareCursorGuard(state, event, origin, false);
      const bytes = toBytes(rawBytes);
      assertI(etag === null || matchesBlake3Hash(bytes, etag), "BLAKE3 ETag mismatch on fetched body");
      assertI(contentHash === null || matchesBlake3Hash(bytes, contentHash), "BLAKE3 /events-stream content_hash mismatch");

      if (effectivePath.startsWith("/pub/social/v1/tags/")) {
        const tag = validateSocialTagRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "tags", fetchedUri, tag);
        return { accepted: true, action: "indexed_discovery_tag", uri: fetchedUri, tag };
      }
      if (effectivePath.startsWith("/pub/social/v1/collections/") || effectivePath.startsWith("/pub/social/v1/posts/")) {
        const collection = validateSocialCollectionRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "collections", fetchedUri, collection);
        return { accepted: true, action: "indexed_social_collection", uri: fetchedUri, collection };
      }
      if (effectivePath.startsWith("/priv/social/v1/mutes/")) {
        const mute = validateSocialMuteRecord(effectivePath, bytes, fetchedUri, nowUnixUs);
        applyMutation(state, guard, "mutes", fetchedUri, mute);
        return { accepted: true, action: "indexed_social_mute", uri: fetchedUri, mute };
      }

      // Stage 1: byte ceiling + strict I-JSON + path/URI binding + strict Ed25519 + mandatory future-skew
      const parsedPath = parseCanonicalStoragePath(effectivePath);
      const maxBytes = MANIFEST_SCHEMAS.has(parsedPath.schemaVersion) ? MANIFEST_RECORD_MAX_BYTES : COMPACT_RECORD_MAX_BYTES;
      assertI(bytes.byteLength <= maxBytes, `record exceeds ${maxBytes}-byte client ceiling`);
      const effectiveNow = resolveNowUnixUs(nowUnixUs ?? authContext?.nowUnixUs);
      const { record, recordBlake3 } = verifyFetchedPublicRecord(bytes, fetchedUri, effectiveNow);
      assertI(record.signature.canonical_storage_path === effectivePath, "event.path disagrees with signed canonical_storage_path");

      // Stage 2: Publisher authorization BEFORE schema/SPDX/artifact rejection (common-knowledge-v1.md 123-134)
      if (record.schema_version === "common-knowledge.checkpoint.v1" || record.schema_version === "common-knowledge.release.v1") {
        const lookup = (u) => (typeof u === "string" ? state.records.get(u)?.record ?? null : null);
        const parentCheckpoint = authContext?.parentCheckpoint ?? lookup(record.parent_checkpoint_uri);
        const parentRelease = authContext?.parentRelease ?? lookup(record.parent_release_uri);
        verifyPublisherAuthorization(record, {
          project: authContext?.project ?? lookup(record.project_uri),
          experiment: authContext?.experiment ?? lookup(record.experiment_uri),
          parentCheckpoint,
          parentProject: authContext?.parentProject ?? lookup(parentCheckpoint?.project_uri),
          parentExperiment: authContext?.parentExperiment ?? lookup(parentCheckpoint?.experiment_uri),
          parentRelease,
          parentReleaseProject: authContext?.parentReleaseProject ?? lookup(parentRelease?.project_uri),
          parentReleaseExperiment: authContext?.parentReleaseExperiment ?? lookup(parentRelease?.experiment_uri),
          parentReleaseCheckpoint: authContext?.parentReleaseCheckpoint ?? lookup(parentRelease?.source_checkpoint_uri),
          allowForkAnchor: authContext?.allowForkAnchor ?? Boolean(parentCheckpoint && parentCheckpoint.project_uri !== record.project_uri),
          nowUnixUs: effectiveNow,
          revokedDelegationIds: authContext?.revokedDelegationIds ?? null,
          resolveRecord: authContext?.resolveRecord ?? lookup,
        });
      }

      // Stage 3: Draft 2020-12 schema + OL9 SPDX + artifact/locator safety + dataset ID/URN + Merkle + mirror challenge
      validateRecordSchema(record);
      validateRecordSpdx(record);
      validateRecordArtifacts(record);
      if (record.schema_version === "common-knowledge.dataset.v1") verifyDatasetIdentity(record);
      if (record.schema_version === "common-knowledge.checkpoint.v1") assertI(computeBundleMerkleBlake3(record.files) === record.bundle_merkle_blake3, "CheckpointManifest bundle_merkle_blake3 mismatch");
      if (record.schema_version === "common-knowledge.release.v1") assertI(computeBundleMerkleBlake3(record.artifacts) === record.bundle_merkle_blake3, "ReleaseRecord bundle_merkle_blake3 mismatch");
      if (record.schema_version === "common-knowledge.contribution.v1" && record.kind === "mirror_receipt") verifyMirrorChallengeProof(record);

      const entry = { uri: fetchedUri, path: effectivePath, group: this.scopeGroup(effectivePath), schemaVersion: parsedPath.schemaVersion, recordBlake3, etag: computeBlake3Etag(bytes), links: this.linksOf(record), record };
      applyMutation(state, guard, "records", fetchedUri, entry);
      return { accepted: true, action: "indexed_record", uri: fetchedUri, entry };
    },

    reduceBatch(state, events) {
      assertI(Array.isArray(events), "events must be an array");
      const batchLog = [], results = [], preBatchCursor = new Map();
      for (const evt of events) {
        try {
          const origin = parseAndBindOrigin(evt.fetchedUri, evt.path);
          const bucket = routePathKind(origin.path);
          const hsKey = evt.cursor !== undefined && evt.cursor !== null ? (evt.homeserverKey ?? origin.author) : null;
          const srcKey = hsKey ?? DIRECT_SRC;
          if (hsKey && !preBatchCursor.has(hsKey)) preBatchCursor.set(hsKey, state.cursors.get(hsKey)?.cursor ?? 0n);
          const m = state._sources[bucket].get(origin.uri);
          const prevSrcVal = m && m.has(srcKey) ? m.get(srcKey) : ABSENT;
          const prevDirect = evt.type === "DEL" && m && m.has(DIRECT_SRC) ? m.get(DIRECT_SRC) : ABSENT;
          const prevCursor = hsKey ? (state.cursors.get(hsKey) ?? null) : null;
          const prevHist = hsKey ? (state._history.get(hsKey)?.map((h) => ({ ...h, own: cloneOwn(h.own), direct: cloneOwn(h.direct) })) ?? null) : null;
          results.push(this.reduce(state, evt));
          batchLog.push({ bucket, uri: origin.uri, srcKey, prevSrcVal, prevDirect, hsKey, prevCursor, prevHist });
        } catch (err) {
          const rbHs = err?.code === "CURSOR_ROLLBACK" ? err.hsKey : null;
          const keepDeepRollback = rbHs !== null && err.restoredCursor < (preBatchCursor.get(rbHs) ?? 0n);
          for (let i = batchLog.length - 1; i >= 0; i--) {
            const step = batchLog[i];
            if (keepDeepRollback && step.hsKey === rbHs) continue;
            setSourceEntry(state, step.bucket, step.uri, step.srcKey, step.prevSrcVal);
            if (step.prevDirect !== ABSENT) setSourceEntry(state, step.bucket, step.uri, DIRECT_SRC, step.prevDirect);
            if (step.hsKey) {
              if (step.prevCursor) state.cursors.set(step.hsKey, step.prevCursor); else state.cursors.delete(step.hsKey);
              if (step.prevHist) state._history.set(step.hsKey, step.prevHist); else state._history.delete(step.hsKey);
            }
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
          const res = this.reduce(state, { type: "PUT", fetchedUri: uri, path, rawBytes: fetched.rawBytes, etag: fetched.etag ?? null, authContext, nowUnixUs });
          if (!res.entry || isRecordMuted(res.entry.record, uri, muted)) {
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
