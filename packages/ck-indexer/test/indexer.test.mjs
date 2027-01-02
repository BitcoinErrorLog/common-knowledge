// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { createPrivateKey, createPublicKey, sign as cryptoSign } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  blake3Hex, buildEventsStreamQuery, buildKeyAuthorityGraph, canonicalizeJcs, COMMON_KNOWLEDGE_PATH_GROUPS,
  compilePerspectiveQuery, computeBlake3Etag, computeBundleMerkleBlake3, computeDatasetId,
  computeDatasetUrn, computeSocialTagId, crawlShardedListing, createCommonKnowledgeDomain,
  crockfordDecodeTimestampId, dayBucket, decodeCanonicalEd25519Sig, ed25519VerifyStrict,
  evaluateSpdx, EventStreamCursorTracker, KEY_DELEGATION_COUNTERSIG_DOMAIN, KEY_ROTATION_NEW_KEY_DOMAIN,
  matchesBlake3Hash, MAX_KEY_DELEGATION_TTL_MICROS, paginateHomeserverList,
  parseCanonicalStoragePath, parseEventsStreamFrame, parseNumericCursor, parseStrictIJson,
  queryDiscoveryState, recordCanonicalBlake3, stepBucket, validateRecordSchema, validateRecordSpdx, validateSchema,
  validateSocialFollowRecord, validateSocialTagRecord,
  verifyFetchedPublicRecord, verifyKeyDelegationRecord, verifyKeyRotationRecord,
  verifyMirrorChallengeProof, verifyPublicRecordObject, verifyPublisherAuthorization, verifyPublisherDelegation, z32Decode,
} from "../src/index.mjs";

const Z32_ALPHA = "ybndrfg8ejkmcpqxot1uwisza345h769";
const CROCK = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
const PKCS8_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");
const REC_SIG_DOM = new TextEncoder().encode("common-knowledge-record-v1\0");
const MIRROR_SIG_DOM = new TextEncoder().encode("common-knowledge-mirror-challenge-v1\0");
const GOLDEN_NOW_US = 1_797_800_000_000_000;

function z32Encode(bytes) {
  let out = "", buf = 0, bits = 0;
  for (const b of bytes) {
    buf = (buf << 8) | b; bits += 8;
    while (bits >= 5) { bits -= 5; out += Z32_ALPHA[(buf >>> bits) & 0x1f]; }
  }
  return bits > 0 ? out + Z32_ALPHA[(buf << (5 - bits)) & 0x1f] : out;
}

function encodeTimestampId(micros) {
  let v = BigInt(micros) << 1n, out = "";
  for (let shift = 60n; shift >= 0n; shift -= 5n) out += CROCK[Number((v >> shift) & 31n)];
  return out;
}

function keyFromSeed(seedByte) {
  const priv = createPrivateKey({ key: Buffer.concat([PKCS8_PREFIX, Buffer.alloc(32, seedByte)]), format: "der", type: "pkcs8" });
  const pk = z32Encode(createPublicKey(priv).export({ format: "der", type: "spki" }).subarray(-32));
  return { priv, pk };
}

function resignRecord(rec, seedByte, mutateFn, customPathFn = null) {
  const { priv, pk } = keyFromSeed(seedByte);
  const copy = JSON.parse(JSON.stringify(rec));
  let path = copy.signature.canonical_storage_path;
  delete copy.signature;
  copy.author_pubkey = pk;
  if (mutateFn) mutateFn(copy, pk);
  if (customPathFn) path = customPathFn(copy, path);
  const jcs = canonicalizeJcs(copy);
  const pre = Buffer.concat([Buffer.from(REC_SIG_DOM), Buffer.from(path, "utf8"), Buffer.from([0]), Buffer.from(jcs)]);
  copy.signature = {
    alg: "Ed25519", signer: pk, canonicalization: "JCS-RFC8785",
    canonical_storage_path: path, payload_blake3: blake3Hex(jcs),
    sig: cryptoSign(null, pre, priv).toString("base64url"),
  };
  return { rec: copy, raw: canonicalizeJcs(copy), uri: `pubky://${pk}${path}`, path };
}

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
const GOLDEN = parseStrictIJson(readFileSync(resolve(REPO_ROOT, "vectors/v1/golden-vectors.v1.json")));
const uriOf = (r) => `pubky://${r.author_pubkey}${r.signature.canonical_storage_path}`;
const putEvt = (x, extra = {}) => (x.raw ? { type: "PUT", fetchedUri: x.uri, path: x.path, rawBytes: x.raw, nowUnixUs: GOLDEN_NOW_US, ...extra } : { type: "PUT", fetchedUri: uriOf(x), path: x.signature.canonical_storage_path, rawBytes: canonicalizeJcs(x), nowUnixUs: GOLDEN_NOW_US, ...extra });

function seedBaseState(domain, records = GOLDEN.public_records.slice(0, 4)) {
  const st = domain.createEmptyState();
  for (const r of records) { const raw = canonicalizeJcs(r); domain.reduce(st, putEvt(r, { rawBytes: raw, etag: computeBlake3Etag(raw) })); }
  return st;
}

test("verifies all 16 golden signed public records across all 8 path types, ETags, schemas, and permissive SPDX", () => {
  const domain = createCommonKnowledgeDomain(), state = domain.createEmptyState();
  assert.equal(COMMON_KNOWLEDGE_PATH_GROUPS.length, 8);
  assert.ok(COMMON_KNOWLEDGE_PATH_GROUPS.some((g) => g.id === "ck_keys"));
  assert.equal(stepBucket(0), "s000000000000"); assert.equal(stepBucket(999), "s000000000500");
  assert.equal(dayBucket(1_797_773_400_000_000), "d20261220");

  const collectionsSeen = new Set();
  for (const rec of GOLDEN.public_records) {
    const path = rec.signature.canonical_storage_path, raw = canonicalizeJcs(rec), etag = computeBlake3Etag(raw);
    assert.match(etag, /^"[A-Za-z0-9+/]{43}="$/);
    assert.equal(domain.matchesHash(raw, etag), true); assert.equal(domain.matchesHash(raw, etag.slice(1, -1)), true);
    collectionsSeen.add(parseCanonicalStoragePath(path).collection);
    const res = domain.reduce(state, putEvt(rec, { rawBytes: raw, etag }));
    assert.equal(res.accepted, true); assert.equal(res.entry.etag, etag);
  }
  assert.equal(collectionsSeen.size, 8); assert.equal(state.records.size, 16);

  const firstUri = [...state.records.keys()][0];
  domain.reduce(state, { type: "DEL", fetchedUri: firstUri, path: state.records.get(firstUri).path, cursor: 1n });
  assert.equal(state.records.has(firstUri), false);
  const revived = domain.reviveData({ records: { __proto__: { hacked: true }, [firstUri]: { ok: true } }, collections: { constructor: {} }, mutes: { prototype: {} } });
  assert.equal(revived.records.has("__proto__"), false); assert.equal(revived.records.has(firstUri), true);
  assert.equal(revived.collections.size, 0); assert.equal(revived.mutes.size, 0);
});

test("rejects adversarial JCS, duplicate keys, non-canonical base64url, small-order Ed25519, spoofed fetched_uri, and bad SPDX", () => {
  const adv = GOLDEN.adversarial_vectors;
  const jcsBytes = canonicalizeJcs(parseStrictIJson('{"\\uE000":"bmp_private_use","\\uD800\\uDC00":"non_bmp_surrogate"}'));
  assert.equal(Buffer.from(jcsBytes).toString("hex"), adv.non_bmp_utf16_jcs.expected_rfc8785_jcs_hex);
  assert.equal(blake3Hex(jcsBytes), adv.non_bmp_utf16_jcs.expected_blake3);

  assert.throws(() => parseStrictIJson(adv.duplicate_json_key_rejection.raw_json), /duplicate JSON key/);
  assert.throws(() => parseStrictIJson(Buffer.from([0xef, 0xbb, 0xbf, 0x7b, 0x7d])), /BOM/);
  assert.throws(() => decodeCanonicalEd25519Sig(adv.non_canonical_base64url_pad_bits.mutated_non_canonical_sig));
  assert.throws(() => ed25519VerifyStrict(z32Decode(adv.small_order_ed25519_identity_point.pubkey_z32, 32), new Uint8Array(64), new Uint8Array([1])), /torsion/);

  const proj = GOLDEN.public_records[0], projRaw = canonicalizeJcs(proj);
  const spoofedUri = `pubky://${GOLDEN.test_seeds.fork_coordinator.pubkey_z32}${proj.signature.canonical_storage_path}`;
  assert.throws(() => verifyFetchedPublicRecord(projRaw, spoofedUri, GOLDEN_NOW_US), /fetched_uri mismatch/);

  const domain = createCommonKnowledgeDomain(), st = domain.createEmptyState();
  assert.throws(() => domain.reduce(st, putEvt(proj, { rawBytes: projRaw, etag: `"${"A".repeat(43)}="` })), /ETag mismatch/);
  assert.equal(evaluateSpdx("MIT OR CC0-1.0", "dataset_and_base_weights"), "MIT");
  assert.equal(evaluateSpdx("Apache-2.0 WITH LLVM-exception", "third_party_code"), "Apache-2.0 WITH LLVM-exception");
  assert.equal(evaluateSpdx("CC0-1.0", "third_party_code"), "CC0-1.0");
  assert.equal(evaluateSpdx("Unlicense", "third_party_code"), "Unlicense");
  assert.equal(evaluateSpdx("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", "third_party_code"), "((((BSD-3-Clause AND 0BSD) AND MIT) AND Zlib) AND CC0-1.0)");
  assert.throws(() => evaluateSpdx("CC0-1.0", "third_party_code", "cc0_dedication"));
  assert.throws(() => evaluateSpdx("CC0-1.0", "dataset_and_base_weights", null));
  for (const [e, c] of [["MPL-2.0", "third_party_code"], ["BSD-3-Clause AND MPL-2.0", "third_party_code"], ["BUSL-1.1", "third_party_code"], ["CC-BY-NC-4.0", "dataset_and_base_weights"]]) assert.throws(() => evaluateSpdx(e, c));
});

test("enforces RFC 7493 safe integers on raw and programmatic signed records", () => {
  for (const raw of ['{"n":9007199254740991}', '{"n":-9007199254740991}']) assert.equal(parseStrictIJson(raw).n, raw[5] === "-" ? -9007199254740991 : 9007199254740991);
  for (const raw of ['{"n":9007199254740992}', '{"n":9007199254740993}', '{"n":-9007199254740992}', '{"n":1e20}', '{"n":9007199254740992.0}', '{"n":9007199254740993e0}', '{"ext":{"n":999999999999999999999999999999}}']) {
    assert.throws(() => parseStrictIJson(raw), /safe range/);
    assert.doesNotThrow(() => parseStrictIJson(raw, { rejectUnsafeInts: false }));
  }
  assert.equal(parseStrictIJson('{"n":18014398509481984}', { rejectUnsafeInts: false }).n, 18014398509481984);
  const proj = GOLDEN.public_records[0], uri = uriOf(proj);
  const raw = Buffer.from(canonicalizeJcs(proj)).toString("utf8").replace(/}$/, ',"ext":{"n":9007199254740993}}');
  assert.throws(() => verifyFetchedPublicRecord(raw, uri, GOLDEN_NOW_US), /safe range/);
  for (const n of [Number.MAX_SAFE_INTEGER + 1, 9007199254740993n, 1e20]) {
    const bad = structuredClone(proj); bad.ext = { n };
    assert.throws(() => verifyPublicRecordObject(bad, uri, GOLDEN_NOW_US), /safe range/);
  }
  for (const token of [`${proj.created_at}.0`, `${proj.created_at}e0`, "-0.0"]) {
    const floatRaw = Buffer.from(canonicalizeJcs(proj)).toString("utf8").replace(`"created_at":${proj.created_at}`, `"created_at":${token}`);
    assert.throws(() => parseStrictIJson(floatRaw), /float token syntax|created_at/);
    assert.throws(() => verifyFetchedPublicRecord(floatRaw, uri, GOLDEN_NOW_US), /float token syntax|created_at/);
    assert.throws(() => { const p = parseStrictIJson(floatRaw); verifyPublicRecordObject({ ...p }, uri, GOLDEN_NOW_US); }, /float token syntax|created_at/);
    assert.throws(() => { const p = parseStrictIJson(floatRaw); verifyPublicRecordObject(structuredClone(p), uri, GOLDEN_NOW_US); }, /float token syntax|created_at/);
  }
  const intSchema = { type: "object", properties: { n: { type: "integer" } }, required: ["n"] };
  assert.equal(parseStrictIJson('{"n":-0}').n, 0);
  assert.ok(!Object.is(parseStrictIJson('{"n":-0}').n, -0));
  assert.doesNotThrow(() => validateSchema(parseStrictIJson('{"n":-0}'), intSchema));
  for (const raw of ['{"n":1e0}', '{"n":-0.0}', '{"n":1.0}']) assert.throws(() => validateSchema(parseStrictIJson(raw), intSchema), /integer token/);
  assert.doesNotThrow(() => validateSchema(parseStrictIJson('{"loss":0.0}'), { type: "object", properties: { loss: { type: "number" } } }));
  assert.throws(() => canonicalizeJcs("\ud800"), /surrogate/);
  assert.throws(() => canonicalizeJcs({ "\ud800": 1 }), /surrogate/);

  const ckpt = GOLDEN.public_records[5], del = structuredClone(ckpt.publisher_delegation), { priv, pk } = keyFromSeed(0x11);
  const ckptFloatCreated = Buffer.from(canonicalizeJcs(ckpt)).toString("utf8").replace(`"created_at":${ckpt.created_at}`, `"created_at":${ckpt.created_at}e0`);
  assert.throws(() => parseStrictIJson(ckptFloatCreated), /float token syntax/);
  const ckptRawNonStrict = parseStrictIJson(ckptFloatCreated, { rejectUnsafeInts: false });
  assert.throws(() => verifyPublisherDelegation(del, pk, ckptRawNonStrict, "checkpoint"), /validity window/);
  const ckpt0 = GOLDEN.public_records[3];
  const ckpt0FloatSeq = Buffer.from(canonicalizeJcs(ckpt0)).toString("utf8").replace(`"checkpoint_seq":${ckpt0.checkpoint_seq}`, `"checkpoint_seq":${ckpt0.checkpoint_seq}e0`);
  assert.throws(() => parseStrictIJson(ckpt0FloatSeq), /float token syntax/);
  const ckpt0NonStrict = parseStrictIJson(ckpt0FloatSeq, { rejectUnsafeInts: false });
  assert.throws(() => verifyPublisherAuthorization(ckpt0NonStrict, { project: GOLDEN.public_records[0], experiment: GOLDEN.public_records[2], nowUnixUs: GOLDEN_NOW_US }), /checkpoint_seq/);
  const ckpt0FloatOuter = Buffer.from(canonicalizeJcs(ckpt0)).toString("utf8").replace(`"outer_round":${ckpt0.outer_round}`, `"outer_round":${ckpt0.outer_round}.0`);
  assert.throws(() => parseStrictIJson(ckpt0FloatOuter), /float token syntax/);
  assert.throws(() => { const p = parseStrictIJson(ckpt0FloatOuter); verifyPublicRecordObject({ ...p }, uriOf(ckpt0), GOLDEN_NOW_US); }, /float token syntax/);
  assert.throws(() => { const p = parseStrictIJson(ckpt0FloatOuter); verifyPublicRecordObject(structuredClone(p), uriOf(ckpt0), GOLDEN_NOW_US); }, /float token syntax/);
  for (const k of ["outer_round", "tokens_consumed", "seed_base", "permutation_seed", "global_tokens_consumed", "byte_offset", "token_offset", "bytes_verified", "block_index", "quarantined_conflict_count", "allowance_end_deadline_unix_ms", "healthy_since_unix_ms", "local_checkpoint_seq", "pause_started_unix_ms", "warning_deadline_unix_ms"]) {
    assert.throws(() => parseStrictIJson(`{"${k}":0.0}`), /float token syntax/);
    assert.throws(() => parseStrictIJson(`{"${k}":1e0}`), /float token syntax/);
    assert.throws(() => parseStrictIJson(`{"${k}":-0.0}`), /float token syntax/);
  }

  del.not_before = 9007199254740993;
  delete del.coordinator_signature;
  const pre = Buffer.concat([Buffer.from("common-knowledge-delegation-v1\0", "utf8"), Buffer.from(canonicalizeJcs(del))]);
  del.coordinator_signature = { alg: "Ed25519", signer: pk, canonicalization: "JCS-RFC8785", sig: cryptoSign(null, pre, priv).toString("base64url") };
  assert.throws(() => verifyPublisherDelegation(del, pk, ckpt, "checkpoint"), /safe range/);
});

test("enforces Draft 2020-12 JSON Schema, semantic attestation checks, and singular/plural artifact & locator bans", () => {
  const domain = createCommonKnowledgeDomain();
  const [proj, ds, exp, , contribGrad, ckpt1, , , att, rel0] = GOLDEN.public_records;
  const st = seedBaseState(domain);

  for (const [rec, seed, fn, re] of [
    [proj, 0x11, (c) => { delete c.name; }, /missing required property 'name'/],
    [proj, 0x11, (c) => { c.unexpected_extra = 42; }, /additional property 'unexpected_extra'/],
    [proj, 0x11, (c) => { c.code_repository.first_party_license_spdx = "Apache-2.0 OR MIT"; }, /enum/],
    [att, 0x44, (c) => { c.checks.sbom_verified = false; }, /./],
    [att, 0x44, (c) => { c.checks.continuation_test.passed = false; }, /./],
    [contribGrad, 0x33, (c) => { c.artifact.relative_path = "delta.pkl"; }, /banned artifact extension/],
    [ds, 0x11, (c) => { c.attribution_notice_file.relative_path = "meta/attr.zip"; }, /banned artifact extension/],
    [contribGrad, 0x33, (c) => { c.artifact.locators[1].url = "https://mirror.example.org/evil.pkl"; }, /banned artifact extension/],
  ]) assert.throws(() => domain.reduce(st, putEvt(resignRecord(rec, seed, fn))), re);

  assert.throws(() => validateSchema(1.5, { type: "integer" }), /expected type integer/);
  assert.throws(() => validateSchema({ x_1: "bad" }, { type: "object", patternProperties: { "^x_": { type: "integer" } } }), /expected type integer/);
  assert.throws(() => validateSchema([1, 1], { type: "array", uniqueItems: true }), /uniqueItems/);
  assert.throws(() => validateSchema({ a: 1 }, { if: { properties: { a: { const: 1 } } }, then: { required: ["b"] } }), /missing required property 'b'/);
  assert.throws(() => validateSchema("banned", { not: { const: "banned" } }), /forbidden 'not'/);

  for (const [src, mutate, re] of [
    [att, (x) => { x.checks.publisher_authorized = false; }, /publisher_authorized/],
    [proj, (x) => { x.license_policy.allow_non_commercial = true; }, /./],
    [exp, (x) => { x.model_architecture.base_model_license_spdx = "CC-BY-NC-4.0"; }, /./],
    [ds, (x) => { x.aggregate_license_spdx = "CC-BY-NC-4.0"; }, /./],
    [ds, (x) => { delete x.shards[0].provenance.public_domain_provenance; }, /./],
    [ckpt1, (x) => { x.transitive_license_closure.third_party_code_spdx_set = ["GPL-3.0-only"]; }, /./],
    [ckpt1, (x) => { x.files[0].license_spdx = "MPL-2.0"; }, /./],
    [rel0, (x) => { x.artifacts[0].license_spdx = "GPL-3.0-only"; }, /./],
  ]) { const c = structuredClone(src); mutate(c); assert.throws(() => validateRecordSpdx(c), re); }
});

test("enforces exact hard-drop order (auth before schema/artifact), event.path binding, and multi-gen parent_release", () => {
  const domain = createCommonKnowledgeDomain();
  const [proj, ds, exp, ckpt0, , ckpt1, , , , rel0, , rel1] = GOLDEN.public_records;
  const st = seedBaseState(domain, [proj, ds, exp, ckpt0, ckpt1, rel0, rel1]);

  const unauthPkl = resignRecord(ckpt0, 0x33, (c) => { delete c.publisher_delegation; c.files[0].relative_path = "model/evil.pkl"; });
  assert.throws(() => domain.reduce(st, putEvt(unauthPkl)), /unauthorized CheckpointManifest publisher/);

  const authPkl = resignRecord(ckpt0, 0x11, (c) => { delete c.publisher_delegation; c.files[0].relative_path = "model/evil.pkl"; c.bundle_merkle_blake3 = computeBundleMerkleBlake3(c.files); });
  assert.throws(() => domain.reduce(st, putEvt(authPkl)), /banned artifact extension/);

  assert.throws(() => domain.reduce(st, putEvt(proj, { path: ds.signature.canonical_storage_path })), /disagrees with fetched_uri path/);

  const rel1Uri = uriOf(rel1), rel1B3 = recordCanonicalBlake3(rel1);
  const rel2 = resignRecord(rel1, 0x11, (c) => {
    delete c.publisher_delegation; c.release_id = "v0-1-0-olmicro-150m-q4-0-gen3";
    c.parent_release_uri = rel1Uri; c.parent_release_blake3 = rel1B3; c.parent_artifact_sha256 = rel1.artifacts[0].sha256;
  }, (c) => `/pub/common-knowledge/v1/releases/${c.project_slug}/${c.release_id}.json`);
  assert.equal(domain.reduce(st, putEvt(rel2)).accepted, true);

  const stMissingRoot = seedBaseState(domain, [proj, ds, exp, ckpt0, ckpt1]);
  stMissingRoot.records.set(rel1Uri, st.records.get(rel1Uri));
  assert.throws(() => domain.reduce(stMissingRoot, putEvt(rel2)), /verified parent ReleaseRecord required/);
});

test("recomputes dataset_id/dataset_urn and verifies mirror_receipt challenger Ed25519 signature", () => {
  const domain = createCommonKnowledgeDomain(), st = seedBaseState(domain);
  const ds = GOLDEN.public_records[1], mr = GOLDEN.public_records[7], sm = computeBundleMerkleBlake3(ds.shards);
  assert.equal(sm, ds.shards_merkle_blake3);
  assert.equal(computeDatasetId(ds.author_pubkey, ds.project_slug, sm), ds.dataset_id);
  assert.equal(computeDatasetUrn(ds.author_pubkey, ds.project_slug, ds.dataset_id), ds.dataset_urn);

  const fakeId = "00000000000000000000000000";
  const badDsId = resignRecord(ds, 0x11, (c, pk) => { c.dataset_id = fakeId; c.dataset_urn = `urn:common-knowledge:dataset:${pk}/${c.project_slug}/${fakeId}`; }, (c) => `/pub/common-knowledge/v1/datasets/${c.project_slug}/${fakeId}.json`);
  assert.throws(() => domain.reduce(st, putEvt(badDsId)), /dataset_id mismatch/);
  const badDsUrn = resignRecord(ds, 0x11, (c) => { c.dataset_urn = `urn:common-knowledge:dataset:${GOLDEN.test_seeds.fork_coordinator.pubkey_z32}/${c.project_slug}/${c.dataset_id}`; });
  assert.throws(() => domain.reduce(st, putEvt(badDsUrn)), /dataset_urn mismatch/);

  verifyMirrorChallengeProof(mr);
  const forgedMr = resignRecord(mr, 0x44, (c) => { const s = c.bep52_challenge_proof.challenger_signature.sig; c.bep52_challenge_proof.challenger_signature.sig = (s[0] === "A" ? "B" : "A") + s.slice(1); });
  assert.throws(() => domain.reduce(st, putEvt(forgedMr)), /Ed25519/);
  const selfMr = resignRecord(mr, 0x33, (c, pk) => { c.mirror_operator = pk; c.bep52_challenge_proof.challenger_pubkey = pk; c.bep52_challenge_proof.challenger_signature.signer = pk; });
  assert.throws(() => domain.reduce(st, putEvt(selfMr)), /self-challenged/);

  const { priv: chPriv, pk: chPk } = keyFromSeed(0x33);
  const expiredMr = resignRecord(mr, 0x44, (c) => {
    c.bep52_challenge_proof.expires_at = c.bep52_challenge_proof.issued_at + 3_700_000_000;
    const chObj = { challenger_pubkey: chPk, challenge_nonce: c.bep52_challenge_proof.challenge_nonce, target_record_blake3: c.bep52_challenge_proof.target_record_blake3, endpoint_uri: c.bep52_challenge_proof.endpoint_uri, issued_at: c.bep52_challenge_proof.issued_at, expires_at: c.bep52_challenge_proof.expires_at };
    c.bep52_challenge_proof.challenger_signature.sig = cryptoSign(null, Buffer.concat([Buffer.from(MIRROR_SIG_DOM), Buffer.from(canonicalizeJcs(chObj))]), chPriv).toString("base64url");
  });
  assert.throws(() => domain.reduce(st, putEvt(expiredMr)), /challenge validity window/);
});

test("enforces mandatory tag fetchedUri, byte ceiling, NFC/lowercase labels, collections, mutes, and mandatory future-skew", () => {
  const domain = createCommonKnowledgeDomain(), st = domain.createEmptyState();
  const ckpt = GOLDEN.public_records[5], ckptUri = uriOf(ckpt);
  const author = GOLDEN.test_seeds.independent_verifier.pubkey_z32;
  const tagId = computeSocialTagId(ckptUri, "ck-verified");
  assert.equal(tagId, "S5Z5XCR95V8A4KJ16Q5FWVV5ER");

  // Missing fetchedUri MUST fail closed; oversized >64 KiB tag MUST fail closed!
  const tagPath = `/pub/social/v1/tags/${tagId}.json`, tagUri = `pubky://${author}${tagPath}`;
  const tagPayload = JSON.stringify({ uri: ckptUri, label: "ck-verified", created_at: 1_797_773_400_000_000, exec: "rm -rf /" });
  assert.throws(() => validateSocialTagRecord(tagPath, tagPayload, undefined, GOLDEN_NOW_US), /fetched_uri/);
  assert.throws(() => validateSocialTagRecord(tagPath, JSON.stringify({ uri: ckptUri, label: "ck-verified", created_at: 1_797_773_400_000_000, pad: "x".repeat(70_000) }), tagUri, GOLDEN_NOW_US), /ceiling/);

  // Valid tag strips RCE fields and enforces Unicode NFC + lowercase canonicalization!
  const vtag = validateSocialTagRecord(tagPath, tagPayload, tagUri, GOLDEN_NOW_US);
  assert.equal(vtag.authority, "discovery_only");
  assert.equal(vtag.canAuthorizeExecution, false);
  assert.equal("exec" in vtag, false);

  const nfdLabel = "Cafe\u0301", nfcLabel = "caf\u00e9";
  const nfcTagId = computeSocialTagId(ckptUri, nfdLabel);
  assert.equal(nfcTagId, computeSocialTagId(ckptUri, nfcLabel));
  const nfcPath = `/pub/social/v1/tags/${nfcTagId}.json`;
  const nfcTag = validateSocialTagRecord(nfcPath, JSON.stringify({ uri: ckptUri, label: nfdLabel, created_at: 1_797_773_400_000_000 }), `pubky://${author}${nfcPath}`, GOLDEN_NOW_US);
  assert.equal(nfcTag.label, nfcLabel);

  // /priv/ target, traversal, and evil:// fetchedUri MUST fail!
  const pk = GOLDEN.test_seeds.coordinator.pubkey_z32;
  for (const badTarget of [
    `pubky://${pk}/priv/common-knowledge/v1/state/a/b.json.enc`,
    `pubky://${pk}/pub/../priv/a.enc`, `pubky://${pk}//priv/a.enc`,
    `PUBKY://${pk}/pub/a.json`, "javascript:alert(1)", `pubky://${pk}/pub/%2e%2e/priv/a.enc`,
  ]) {
    const tid = computeSocialTagId(badTarget, "ck-verified"), tp = `/pub/social/v1/tags/${tid}.json`;
    assert.throws(() => validateSocialTagRecord(tp, JSON.stringify({ uri: badTarget, label: "ck-verified", created_at: 1_797_773_400_000_000 }), `pubky://${author}${tp}`, GOLDEN_NOW_US));
  }
  assert.throws(() => validateSocialTagRecord(tagPath, tagPayload, `evil://attacker${tagPath}`, GOLDEN_NOW_US), /fetched_uri/);

  // Social collections (/pub/social/v1/collections/ & collection posts) + private mutes (/priv/social/v1/mutes/) PUT & DEL!
  const colPath = "/pub/social/v1/collections/curated-open-models.json", colUri = `pubky://${author}${colPath}`;
  const colRaw = JSON.stringify({ title: "Open Models", items: [{ uri: ckptUri, note: "verified" }], created_at: 1_797_773_400_000_000 });
  const colRes = domain.reduce(st, { type: "PUT", fetchedUri: colUri, path: colPath, rawBytes: colRaw, cursor: 1n, nowUnixUs: GOLDEN_NOW_US });
  assert.equal(colRes.action, "indexed_social_collection");
  assert.equal(st.collections.get(colUri).authority, "discovery_only");
  const postColPath = `/pub/social/v1/posts/${encodeTimestampId(1_797_773_400_000_000)}/${encodeTimestampId(1_797_773_400_000_000)}.json`;
  const postColUri = `pubky://${author}${postColPath}`;
  assert.equal(domain.reduce(st, { type: "PUT", fetchedUri: postColUri, path: postColPath, rawBytes: JSON.stringify({ kind: "collection", items: [{ uri: ckptUri }], created_at: 1_797_773_400_000_000 }), cursor: 2n, nowUnixUs: GOLDEN_NOW_US }).action, "indexed_social_collection");
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: colUri, path: colPath, rawBytes: JSON.stringify({ items: [{ uri: `pubky://${pk}/priv/secret.json` }], created_at: 1_797_773_400_000_000 }), nowUnixUs: GOLDEN_NOW_US }), /\/pub\//);

  const mutee = GOLDEN.test_seeds.fork_coordinator.pubkey_z32;
  const mutePath = `/priv/social/v1/mutes/${mutee}.json`, muteUri = `pubky://${author}${mutePath}`;
  const muteRes = domain.reduce(st, { type: "PUT", fetchedUri: muteUri, path: mutePath, rawBytes: JSON.stringify({ mutee, created_at: 1_797_773_400_000_000 }), cursor: 3n, nowUnixUs: GOLDEN_NOW_US });
  assert.equal(muteRes.action, "indexed_social_mute");
  assert.equal(st.mutes.get(muteUri).mutee, mutee);
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: muteUri, path: mutePath, rawBytes: JSON.stringify({ mutee: pk, created_at: 1_797_773_400_000_000 }), nowUnixUs: GOLDEN_NOW_US }), /disagrees/);

  domain.reduce(st, { type: "DEL", fetchedUri: colUri, path: colPath, cursor: 4n });
  domain.reduce(st, { type: "DEL", fetchedUri: postColUri, path: postColPath, cursor: 5n });
  domain.reduce(st, { type: "DEL", fetchedUri: muteUri, path: mutePath, cursor: 6n });
  assert.equal(st.collections.has(colUri), false);
  assert.equal(st.collections.has(postColUri), false);
  assert.equal(st.mutes.has(muteUri), false);

  // Mandatory future-timestamp skew check: omitting nowUnixUs OR passing null MUST still reject > now + 2h!
  const futureUs = Date.now() * 1000 + 8_000_000_000;
  const futureProj = resignRecord(GOLDEN.public_records[0], 0x11, (c) => { c.created_at = futureUs; c.updated_at = futureUs; });
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: futureProj.uri, path: futureProj.path, rawBytes: futureProj.raw }), /exceeds now \+ 2h/);
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: futureProj.uri, path: futureProj.path, rawBytes: futureProj.raw, nowUnixUs: null }), /exceeds now \+ 2h/);
  const okFuture = domain.reduce(st, { type: "PUT", fetchedUri: futureProj.uri, path: futureProj.path, rawBytes: futureProj.raw, nowUnixUs: futureUs });
  assert.equal(okFuture.accepted, true);
});

test("enforces sharded-list pagination, complete linksOf(), cursor rollback snapshots, and validated DEL", async () => {
  const domain = createCommonKnowledgeDomain();
  const [proj, , exp, ckpt0, , ckpt1, , mr, att, rel0, , rel1, , , , fork] = GOLDEN.public_records;

  // Sharded-list reverse discovery + limit=1000 exclusive cursor pagination over 2,500 entries + 404 stop!
  const s500 = Array.from({ length: 2500 }, (_, i) => `/pub/common-knowledge/v1/contributions/p/e/s000000000500/f${String(i).padStart(4, "0")}.json`);
  const s000 = ["/pub/common-knowledge/v1/contributions/p/e/s000000000000/f0000.json"];
  const calls = [];
  const fetchPage = async ({ path, limit, reverse, shallow, cursor }) => {
    calls.push({ path, limit, reverse, shallow, cursor });
    if (shallow) {
      const shards = ["s000000000000/", "s000000000500/", "s000000001000/"];
      const ordered = reverse ? [...shards].reverse() : shards;
      const start = cursor ? ordered.indexOf(cursor) + 1 : 0;
      return ordered.slice(start, start + limit);
    }
    if (path.includes("s000000001000")) return { status: 404 };
    const list = path.includes("s000000000500") ? s500 : s000;
    const start = cursor ? list.indexOf(cursor) + 1 : 0;
    return { body: list.slice(start, start + limit).join("\n") };
  };
  const crawled = await crawlShardedListing({ collectionPath: "/pub/common-knowledge/v1/contributions/p/e/", fetchPage });
  assert.deepEqual(crawled.shards, ["s000000001000/", "s000000000500/", "s000000000000/"]);
  assert.equal(crawled.entries.length, 2501);
  assert.equal(calls.some((c) => c.shallow && c.reverse), true);
  assert.equal(calls.filter((c) => c.path.includes("s000000000500") && c.limit === 1000).length, 3);
  await assert.rejects(() => paginateHomeserverList({ dirPath: "/pub/a/", limit: 1, fetchPage: async () => ["same"] }), /non-advancing/);

  // Complete linksOf() across all lineage/reference URIs on Experiment, Checkpoint, Contribution, Attestation, Release, Fork!
  assert.ok(domain.linksOf(exp).includes(exp.dataset_manifest_ref.manifest_uri));
  assert.ok(domain.linksOf(ckpt1).includes(ckpt1.included_contributions[0].contribution_uri));
  assert.ok(domain.linksOf(mr).includes(mr.target_uri));
  assert.ok(domain.linksOf(att).includes(att.target_uri));
  assert.ok(domain.linksOf(rel0).includes(rel0.source_checkpoint_uri));
  assert.ok(domain.linksOf(rel0).includes(rel0.supporting_attestations[0].attestation_uri));
  assert.ok(domain.linksOf(rel1).includes(rel1.parent_release_uri));
  assert.ok(domain.linksOf(fork).includes(fork.parent_project_uri) && domain.linksOf(fork).includes(fork.parent_experiment_uri));

  // State rollback on decreasing cursor (standalone reduce AND reduceBatch)!
  const st = domain.createEmptyState();
  const p0 = { type: "PUT", fetchedUri: uriOf(proj), path: proj.signature.canonical_storage_path, rawBytes: canonicalizeJcs(proj), homeserverKey: "hs1", cursor: 10n, nowUnixUs: GOLDEN_NOW_US };
  const p1 = { type: "PUT", fetchedUri: uriOf(exp), path: exp.signature.canonical_storage_path, rawBytes: canonicalizeJcs(exp), homeserverKey: "hs1", cursor: 20n, nowUnixUs: GOLDEN_NOW_US };
  const p2 = { type: "PUT", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, rawBytes: canonicalizeJcs(ckpt0), homeserverKey: "hs1", cursor: 15n, nowUnixUs: GOLDEN_NOW_US };
  domain.reduce(st, p0);
  domain.reduce(st, p1);
  assert.equal(st.records.size, 2);
  assert.throws(() => domain.reduce(st, p2), (err) => err.code === "CURSOR_ROLLBACK" && err.rolledBack === true && err.restoredCursor === 10n);
  assert.equal(st.records.size, 1);
  assert.equal(st.records.has(uriOf(proj)), true);
  assert.equal(st.records.has(uriOf(exp)), false);
  assert.equal(st.cursors.get("hs1").cursor, 10n);

  // Batch rollback restores pre-batch snapshot atomically!
  assert.throws(() => domain.reduceBatch(st, [p1, p2]), (err) => err.rolledBack === true);
  assert.equal(st.records.size, 1);
  assert.equal(st.cursors.get("hs1").cursor, 10n);

  // Validated DEL rejects missing cursor, decreasing cursor, mismatched path, and bad fetchedUri without mutating state!
  assert.throws(() => domain.reduce(st, { type: "DEL", fetchedUri: uriOf(proj), path: proj.signature.canonical_storage_path }), /cursor/);
  assert.throws(() => domain.reduce(st, { type: "DEL", fetchedUri: uriOf(proj), path: proj.signature.canonical_storage_path, homeserverKey: "hs1", cursor: 5n }), /rollback/);
  domain.reduce(st, p0);
  assert.throws(() => domain.reduce(st, { type: "DEL", fetchedUri: uriOf(proj), path: exp.signature.canonical_storage_path, homeserverKey: "hs1", cursor: 11n }), /disagrees/);
  assert.throws(() => domain.reduce(st, { type: "DEL", fetchedUri: "evil://x/pub/a.json", path: "/pub/a.json", cursor: 12n }), /fetched_uri/);
  assert.equal(st.records.has(uriOf(proj)), true);
  domain.reduce(st, { type: "DEL", fetchedUri: uriOf(proj), path: proj.signature.canonical_storage_path, homeserverKey: "hs1", cursor: 12n });
  assert.equal(st.records.has(uriOf(proj)), false);
});

test("enforces /events-stream numeric BIGINT cursors, hard query caps, and untrusted pubky-nexus accelerator boundary", async () => {
  const pk = GOLDEN.test_seeds.coordinator.pubkey_z32;
  const q = buildEventsStreamQuery({ users: [pk], cursor: "42", limit: 100, live: true });
  assert.ok(q.includes(`user=${pk}`) && q.includes("cursor=42") && q.includes("live=true"));
  assert.throws(() => parseNumericCursor("003663WYSAB00"), /non-decimal/);
  assert.throws(() => parseNumericCursor(Number.MAX_SAFE_INTEGER + 1), /unsafe/);
  assert.throws(() => crockfordDecodeTimestampId("ZZZZZZZZZZZZY"), /MAX_SAFE_INTEGER/);
  assert.throws(() => buildEventsStreamQuery({ users: [`pubky${pk}`] }), /pubky-prefixed/);
  assert.throws(() => buildEventsStreamQuery({ users: [`${pk}:1:2`] }), /malformed/);
  assert.throws(() => buildEventsStreamQuery({ users: [pk], live: true, reverse: true }), /400/);
  assert.throws(() => buildEventsStreamQuery({ users: Array(51).fill(pk) }), /1\.\.=50/);
  assert.throws(() => buildEventsStreamQuery({ users: [pk], paths: ["/a/", "/b/", "/c/", "/d/", "/e/", "/f/"] }), /1\.\.=5/);
  assert.throws(() => buildEventsStreamQuery({ users: [pk, GOLDEN.test_seeds.fork_coordinator.pubkey_z32], paths: ["/priv/common-knowledge/v1/state/"] }), /1 owner user/);

  const proj = GOLDEN.public_records[0], projRaw = canonicalizeJcs(proj), projUri = uriOf(proj);
  const frame = ["event: PUT", `data: ${projUri}`, "data: cursor: 9007199254740993", `data: content_hash: ${computeBlake3Etag(projRaw).slice(1, -1)}`, "data: event_time: 2026-12-20T12:00:00Z", ""].join("\n");
  const evt = parseEventsStreamFrame(frame);
  assert.equal(evt.cursor, 9007199254740993n);
  assert.equal(matchesBlake3Hash(projRaw, evt.contentHash), true);
  const tracker = new EventStreamCursorTracker();
  tracker.advance("hs1", evt);
  assert.equal(tracker.cursorOf("hs1"), 9007199254740993n);
  assert.throws(() => tracker.advance("hs1", { ...evt, cursor: 9007199254740992n }), /rollback/);

  // Malleated signature envelope rejected (closed-world 6-key)!
  const malleated = structuredClone(proj); malleated.signature.evil_extra = "malleate";
  assert.throws(() => verifyFetchedPublicRecord(canonicalizeJcs(malleated), projUri, GOLDEN_NOW_US), /closed-world 6-key/);

  // Typed Perspective AST + untrusted accelerator + sovereign fallback!
  for (const badAst of [
    { kind: "perspective_ast_v1", collection: "projects", cypher: "MATCH (n) RETURN n" },
    { kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "project_slug", op: "eq", value: "x MATCH (n) DELETE n" }] },
    { kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "project_slug", op: "in", value: [["nested"]] }] },
    { kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "label", op: "eq", value: "UNION" }] },
    { kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "min_step", op: "eq", value: 10 }] },
  ]) assert.throws(() => compilePerspectiveQuery(badAst));

  const compiled = compilePerspectiveQuery({ kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "project_slug", op: "in", value: ["olmicro-150m-diloco"] }], limit: 1 });
  assert.equal(Object.isFrozen(compiled.filters[0].value), true);

  const domain = createCommonKnowledgeDomain(), stAcc = domain.createEmptyState();
  const proj2 = GOLDEN.public_records[12], proj2Uri = uriOf(proj2), expUri = uriOf(GOLDEN.public_records[2]);
  const rawMap = new Map([[projUri, projRaw], [proj2Uri, canonicalizeJcs(proj2)], [expUri, canonicalizeJcs(GOLDEN.public_records[2])]]);
  const resAcc = await domain.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "projects", filters: [{ field: "project_slug", op: "eq", value: "olmicro-150m-diloco" }], limit: 1 },
    acceleratorQuery: async () => [
      { uri: "hf://org/model" }, { uri: projUri, catalog_license: "Apache-2.0 AND ODbL-1.0" },
      { uri: projUri, catalog_license: "CC0-1.0 OR AGPL-3.0-only" },
      { uri: projUri, catalog_license: "MIT OR Apache-2.0 WITH LicenseRef-Evil" },
      { uri: `pubky://${GOLDEN.test_seeds.fork_coordinator.pubkey_z32}${proj.signature.canonical_storage_path}` },
      { uri: expUri }, { uri: proj2Uri }, { uri: projUri },
    ],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async (u) => ({ rawBytes: rawMap.get(u) ?? projRaw, etag: computeBlake3Etag(rawMap.get(u) ?? projRaw) }),
    state: stAcc, nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(resAcc.usedSovereignFallback, false);
  assert.equal(resAcc.verified.length, 1);
  assert.equal(resAcc.rejected.length, 7);

  const resFb = await domain.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "projects" },
    acceleratorQuery: async () => { throw new Error("nexus offline"); },
    sovereignCrawl: async () => [projUri],
    fetchCanonicalUri: async () => ({ rawBytes: projRaw, etag: computeBlake3Etag(projRaw) }),
    state: domain.createEmptyState(), nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(resFb.usedSovereignFallback, true);
  assert.equal(resFb.verified.length, 1);
});

test("P1-IDX-R1 & P1-IDX-R2: per-homeserver scoped rollback and pubky:// sharded listing containment", async () => {
  const domain = createCommonKnowledgeDomain(), st = domain.createEmptyState();
  const [projA, , expA, , , , , , , , , , projB, expB] = GOLDEN.public_records;
  const ownerB = projB.author_pubkey, mutee = projA.author_pubkey;
  const tagIdB = computeSocialTagId(uriOf(projB), "ck-verified");
  const tagPathB = `/pub/social/v1/tags/${tagIdB}.json`, tagUriB = `pubky://${ownerB}${tagPathB}`;
  const colPathB = "/pub/social/v1/collections/hsb-curated.json", colUriB = `pubky://${ownerB}${colPathB}`;
  const mutePathB = `/priv/social/v1/mutes/${mutee}.json`, muteUriB = `pubky://${ownerB}${mutePathB}`;

  // P1-IDX-R1: hsA puts cursor=1 (projA), hsB puts cursor=1..4 (projB, tagB, colB, muteB), hsA puts cursor=2 (expA), then hsA regresses to cursor=1!
  domain.reduce(st, { type: "PUT", fetchedUri: uriOf(projA), path: projA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(projA), homeserverKey: "hsA", cursor: 1n, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(st, { type: "PUT", fetchedUri: uriOf(projB), path: projB.signature.canonical_storage_path, rawBytes: canonicalizeJcs(projB), homeserverKey: "hsB", cursor: 1n, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(st, { type: "PUT", fetchedUri: tagUriB, path: tagPathB, rawBytes: JSON.stringify({ uri: uriOf(projB), label: "ck-verified", created_at: 1_797_773_400_000_000 }), homeserverKey: "hsB", cursor: 2n, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(st, { type: "PUT", fetchedUri: colUriB, path: colPathB, rawBytes: JSON.stringify({ items: [{ uri: uriOf(projB) }], created_at: 1_797_773_400_000_000 }), homeserverKey: "hsB", cursor: 3n, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(st, { type: "PUT", fetchedUri: muteUriB, path: mutePathB, rawBytes: JSON.stringify({ mutee, created_at: 1_797_773_400_000_000 }), homeserverKey: "hsB", cursor: 4n, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(st, { type: "PUT", fetchedUri: uriOf(expA), path: expA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expA), homeserverKey: "hsA", cursor: 2n, nowUnixUs: GOLDEN_NOW_US });

  const assertHsBIntact = () => {
    assert.equal(st.records.has(uriOf(projB)), true);
    assert.equal(st.tags.has(tagUriB), true);
    assert.equal(st.collections.has(colUriB), true);
    assert.equal(st.mutes.has(muteUriB), true);
    assert.equal(st.cursors.get("hsB")?.cursor, 4n);
  };

  assert.throws(
    () => domain.reduce(st, { type: "PUT", fetchedUri: uriOf(expA), path: expA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expA), homeserverKey: "hsA", cursor: 1n, nowUnixUs: GOLDEN_NOW_US }),
    (err) => err.code === "CURSOR_ROLLBACK" && err.restoredCursor === 1n && err.hsKey === "hsA",
  );
  assert.equal(st.records.has(uriOf(projA)), true);
  assert.equal(st.records.has(uriOf(expA)), false);
  assert.equal(st.cursors.get("hsA")?.cursor, 1n);
  assertHsBIntact();

  // DEL on hsA at cursor=2 followed by hsA rollback to cursor=1 restores hsA's deleted projA without touching hsB!
  domain.reduce(st, { type: "DEL", fetchedUri: uriOf(projA), path: projA.signature.canonical_storage_path, homeserverKey: "hsA", cursor: 2n });
  assert.equal(st.records.has(uriOf(projA)), false);
  assert.throws(
    () => domain.reduce(st, { type: "PUT", fetchedUri: uriOf(expA), path: expA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expA), homeserverKey: "hsA", cursor: 1n, nowUnixUs: GOLDEN_NOW_US }),
    (err) => err.code === "CURSOR_ROLLBACK" && err.restoredCursor === 1n,
  );
  assert.equal(st.records.has(uriOf(projA)), true);
  assert.equal(st.cursors.get("hsA")?.cursor, 1n);
  assertHsBIntact();

  // Mixed reduceBatch: hsB uncommitted event undone, hsB pre-batch state untouched, hsA deep rollback to 0n preserved!
  const hsBEvt = { type: "PUT", fetchedUri: uriOf(expB), path: expB.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expB), homeserverKey: "hsB", cursor: 5n, nowUnixUs: GOLDEN_NOW_US };
  const hsAE2 = { type: "PUT", fetchedUri: uriOf(expA), path: expA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expA), homeserverKey: "hsA", cursor: 2n, nowUnixUs: GOLDEN_NOW_US };
  const hsAE0 = { type: "PUT", fetchedUri: uriOf(expA), path: expA.signature.canonical_storage_path, rawBytes: canonicalizeJcs(expA), homeserverKey: "hsA", cursor: 0n, nowUnixUs: GOLDEN_NOW_US };
  assert.throws(() => domain.reduceBatch(st, [hsBEvt, hsAE2, hsAE0]), (err) => err.code === "CURSOR_ROLLBACK" && err.rolledBack === true);
  assert.equal(st.records.has(uriOf(expB)), false);
  assert.equal(st.records.has(uriOf(projA)), false);
  assert.equal(st.cursors.has("hsA"), false);
  assertHsBIntact();

  // P1-IDX-R2: crawlShardedListing normalizes canonical pubky://<z32>/pub/... lines and enforces collectionPath containment & pubkey binding!
  const colDir = "/pub/common-knowledge/v1/contributions/p/e/";
  const ownerA = projA.author_pubkey;
  const queried = [];
  const resPubky = await crawlShardedListing({
    collectionPath: colDir,
    expectedPubkey: ownerA,
    fetchPage: async ({ path, shallow }) => {
      queried.push(path);
      if (shallow) return [`pubky://${ownerA}${colDir}s000000000500/`, `${colDir}s000000000000/`];
      return [`pubky://${ownerA}${path}0036642HKBT00.json`];
    },
  });
  assert.deepEqual(queried, [colDir, `${colDir}s000000000500/`, `${colDir}s000000000000/`]);
  assert.equal(resPubky.entries.length, 2);

  for (const [badShards, expPk, errRe] of [
    [[`pubky://${ownerB}${colDir}s000000000500/`], ownerA, /cross-origin/],
    [[`pubky://${ownerA}${colDir}s000000000500/`, `pubky://${ownerB}${colDir}s000000000000/`], null, /cross-origin/],
    [[`pubky://${ownerA}/pub/common-knowledge/v1/projects/other/`], ownerA, /escapes collection/],
    [[`pubky://${ownerA}${colDir}`], ownerA, /escapes collection/],
    [["/pub/common-knowledge/v1/other/s000000000500/"], null, /escapes collection/],
    [[`pubky://${ownerA}${colDir}../evil/`], ownerA, /traversal/],
    [["../evil/"], null, /traversal/],
    [["https://evil.example/s000000000500/"], null, /invalid shard path/],
  ]) {
    await assert.rejects(() => crawlShardedListing({ collectionPath: colDir, expectedPubkey: expPk, fetchPage: async ({ shallow }) => (shallow ? badShards : []) }), errRe);
  }
});

test("P1-IDX-R3-1..3: shared-URI rollback, viewer private mutes, and canonical PubkySocialCollectionContent", async () => {
  const domain = createCommonKnowledgeDomain();
  const [proj, , , , , ckpt1, , , , , , , proj2] = GOLDEN.public_records;
  const projUri = uriOf(proj), projRaw = canonicalizeJcs(proj), proj2Uri = uriOf(proj2), proj2Raw = canonicalizeJcs(proj2);

  // P1-IDX-R3-1: hsA & hsB both ingest shared projUri; hsA rollback preserves hsB's live record; rolling back both removes it!
  const stSh = domain.createEmptyState();
  const mkShared = (hs, c) => ({ type: "PUT", fetchedUri: projUri, path: proj.signature.canonical_storage_path, rawBytes: projRaw, homeserverKey: hs, cursor: c, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(stSh, mkShared("hsA", 1n));
  domain.reduce(stSh, mkShared("hsB", 1n));
  assert.throws(() => domain.reduce(stSh, mkShared("hsA", 0n)), (e) => e.code === "CURSOR_ROLLBACK" && e.hsKey === "hsA");
  assert.equal(stSh.records.has(projUri), true);
  assert.equal(stSh.cursors.get("hsB")?.cursor, 1n);
  assert.equal(domain.queryState(stSh).records.length, 1);
  assert.throws(() => domain.reduce(stSh, mkShared("hsB", 0n)), (e) => e.code === "CURSOR_ROLLBACK" && e.hsKey === "hsB");
  assert.equal(stSh.records.has(projUri), false);
  assert.equal(domain.queryState(stSh).records.length, 0);

  // Distinct-payload shared-URI rollback: hsA:t0 -> hsB:tB -> hsA:t2 -> rollback(hsA to cursor 1) MUST materialize hsB:tB!
  const stSeq = domain.createEmptyState();
  const tagAuthor = GOLDEN.test_seeds.independent_verifier.pubkey_z32, tagId = computeSocialTagId(projUri, "ck-verified");
  const tagPath = `/pub/social/v1/tags/${tagId}.json`, tagUri = `pubky://${tagAuthor}${tagPath}`;
  const mkTag = (hs, c, ts) => ({ type: "PUT", fetchedUri: tagUri, path: tagPath, rawBytes: JSON.stringify({ uri: projUri, label: "ck-verified", created_at: ts }), homeserverKey: hs, cursor: c, nowUnixUs: GOLDEN_NOW_US });
  const t0 = 1_797_773_400_000_000, tB = 1_797_773_500_000_000, t2 = 1_797_773_600_000_000;
  domain.reduce(stSeq, mkTag("hsA", 1n, t0));
  domain.reduce(stSeq, mkTag("hsB", 1n, tB));
  assert.equal(stSeq.tags.get(tagUri).createdAt, tB);
  domain.reduce(stSeq, mkTag("hsA", 2n, t2));
  assert.equal(stSeq.tags.get(tagUri).createdAt, t2);
  assert.throws(() => domain.reduce(stSeq, mkTag("hsA", 1n, t0)), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 1n);
  assert.equal(stSeq.tags.get(tagUri).createdAt, tB);
  assert.throws(() => domain.reduce(stSeq, mkTag("hsB", 0n, tB)), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 0n);
  assert.equal(stSeq.tags.get(tagUri).createdAt, t0);

  // P1-IDX-R3-2: unscoped queries apply 0 mutes (1 or 2+ mute owners); explicit viewerPubkey enforces only that viewer's mutes!
  const stM = domain.createEmptyState();
  const viewerA = GOLDEN.test_seeds.independent_verifier.pubkey_z32, viewerB = GOLDEN.test_seeds.volunteer_contributor.pubkey_z32;
  const mutedPk = proj.author_pubkey, mutePath = `/priv/social/v1/mutes/${mutedPk}.json`, muteUri = `pubky://${viewerA}${mutePath}`;
  const mutedPk2 = proj2.author_pubkey, mutePath2 = `/priv/social/v1/mutes/${mutedPk2}.json`, muteUriB = `pubky://${viewerB}${mutePath2}`;
  domain.reduce(stM, { type: "PUT", fetchedUri: projUri, path: proj.signature.canonical_storage_path, rawBytes: projRaw, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(stM, { type: "PUT", fetchedUri: proj2Uri, path: proj2.signature.canonical_storage_path, rawBytes: proj2Raw, nowUnixUs: GOLDEN_NOW_US });
  domain.reduce(stM, { type: "PUT", fetchedUri: muteUri, path: mutePath, rawBytes: JSON.stringify({ mutee: mutedPk, created_at: 1_797_773_400_000_000 }), cursor: 1n, nowUnixUs: GOLDEN_NOW_US });

  const fetchMap = new Map([[projUri, projRaw], [proj2Uri, proj2Raw]]);
  const runAcc = (viewerPubkey, offline = false) => domain.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "projects" },
    acceleratorQuery: async () => { if (offline) throw new Error("down"); return [projUri, proj2Uri]; },
    sovereignCrawl: async () => [projUri, proj2Uri],
    fetchCanonicalUri: async (u) => ({ rawBytes: fetchMap.get(u), etag: computeBlake3Etag(fetchMap.get(u)) }),
    state: stM, nowUnixUs: GOLDEN_NOW_US, viewerPubkey,
  });
  // (a) Unscoped query with 1 mute owner in state.mutes returns unmuted results
  assert.deepEqual(domain.queryState(stM).records.map((e) => e.uri), [projUri, proj2Uri]);
  assert.deepEqual((await runAcc(undefined, false)).verified.map((e) => e.uri), [projUri, proj2Uri]);
  // (b) Unscoped query with 2+ mute owners succeeds without throwing and returns unmuted results
  domain.reduce(stM, { type: "PUT", fetchedUri: muteUriB, path: mutePath2, rawBytes: JSON.stringify({ mutee: mutedPk2, created_at: 1_797_773_400_000_000 }), cursor: 1n, nowUnixUs: GOLDEN_NOW_US });
  assert.deepEqual(domain.queryState(stM).records.map((e) => e.uri), [projUri, proj2Uri]);
  assert.deepEqual((await runAcc(undefined, false)).verified.map((e) => e.uri), [projUri, proj2Uri]);
  assert.deepEqual((await runAcc(null, false)).verified.map((e) => e.uri), [projUri, proj2Uri]);
  // (c) Scoped query with viewerPubkey enforces ONLY that viewer's mutes
  const resA = await runAcc(viewerA, false);
  assert.deepEqual(resA.verified.map((e) => e.uri), [proj2Uri]);
  assert.equal(resA.rejected.some((r) => r.uri === projUri && /muted/.test(r.reason)), true);
  assert.deepEqual((await runAcc(viewerA, true)).verified.map((e) => e.uri), [proj2Uri]);
  assert.deepEqual((await runAcc(viewerB, false)).verified.map((e) => e.uri), [projUri]);
  assert.equal(stM.records.has(projUri), true);
  assert.deepEqual(domain.queryState(stM, { viewerPubkey: viewerA }).records.map((e) => e.uri), [proj2Uri]);
  assert.deepEqual(domain.queryState(stM, { viewerPubkey: viewerB }).records.map((e) => e.uri), [projUri]);
  await assert.rejects(() => runAcc("bad-z32-key", false), /invalid viewerPubkey/);
  domain.reduce(stM, { type: "DEL", fetchedUri: muteUri, path: mutePath, cursor: 2n });
  assert.deepEqual((await runAcc(viewerA, false)).verified.map((e) => e.uri), [projUri, proj2Uri]);

  // P1-IDX-R3-3: canonical PubkySocialCollectionContent (`content: { items: [...] }` & JSON string) PUT, linksOf(), and DEL!
  const stC = domain.createEmptyState();
  const postPath = `/pub/social/v1/posts/${encodeTimestampId(1_797_773_400_000_000)}/${encodeTimestampId(1_797_773_400_000_000)}.json`;
  const postUri = `pubky://${viewerA}${postPath}`, ckptUri = uriOf(ckpt1);
  const canonObj = { kind: "collection", content: { title: "Curated", items: [{ uri: projUri, note: "p1" }, { uri: ckptUri }] }, created_at: 1_797_773_400_000_000 };
  assert.deepEqual(domain.linksOf(canonObj), [projUri, ckptUri]);
  const cRes = domain.reduce(stC, { type: "PUT", fetchedUri: postUri, path: postPath, rawBytes: JSON.stringify(canonObj), cursor: 1n, nowUnixUs: GOLDEN_NOW_US });
  assert.equal(cRes.action, "indexed_social_collection");
  assert.equal(cRes.collection.title, "Curated");
  assert.deepEqual(domain.linksOf(cRes.collection), [projUri, ckptUri]);
  const strCol = { kind: "collection", content: JSON.stringify({ items: [{ uri: projUri }] }), created_at: 1_797_773_400_000_000 };
  assert.deepEqual(domain.linksOf(strCol), [projUri]);
  assert.equal(domain.reduce(stC, { type: "PUT", fetchedUri: postUri, path: postPath, rawBytes: JSON.stringify(strCol), cursor: 2n, nowUnixUs: GOLDEN_NOW_US }).collection.items.length, 1);
  assert.throws(() => domain.reduce(stC, { type: "PUT", fetchedUri: postUri, path: postPath, rawBytes: JSON.stringify({ kind: "collection", items: [{ uri: projUri }], content: { items: [{ uri: ckptUri }] }, created_at: 1_797_773_400_000_000 }), nowUnixUs: GOLDEN_NOW_US }), /dual items/);
  assert.throws(() => domain.reduce(stC, { type: "PUT", fetchedUri: postUri, path: postPath, rawBytes: `{"kind":"collection","content":{"__proto__":{"p":1},"items":[{"uri":"${projUri}"}]},"created_at":1797773400000000}`, nowUnixUs: GOLDEN_NOW_US }), /disallowed content property/);
  domain.reduce(stC, { type: "DEL", fetchedUri: postUri, path: postPath, cursor: 3n });
  assert.equal(stC.collections.has(postUri), false);

  // Canonical conjunctive shard provenance passes schema+SPDX; OR/WITH/parens/unsorted/duplicates/missing PD fail!
  const dsBase = GOLDEN.public_records[1];
  const mkDs = (lic, expr, leaves, withPd) => {
    const d = structuredClone(dsBase), p = d.shards[0].provenance;
    p.license_spdx = lic; p.license_expression = expr; p.license_spdx_leaves = leaves;
    p.attribution_file_path = "meta/ATTRIBUTIONS.jsonl"; p.copyright_notice = "Copyright (c) Example";
    if (withPd) p.public_domain_provenance = "cc0_dedication"; else delete p.public_domain_provenance;
    return d;
  };
  assert.equal(validateRecordSchema(mkDs("CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0", "CC0-1.0"], true)), undefined);
  assert.equal(validateRecordSpdx(mkDs("CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0", "CC0-1.0"], true)), undefined);
  assert.throws(() => validateRecordSchema(mkDs("CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0", "CC0-1.0"], false)), /public_domain_provenance/);
  for (const [lic, ex, lvs, pd] of [
    ["CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0"], true], ["CC-BY-4.0", "CC-BY-4.0 AND CC0-1.0", ["CC-BY-4.0", "CC0-1.0"], false],
    ["MIT", "MIT OR GPL-3.0-only", ["MIT"], false], ["Apache-2.0", "Apache-2.0 WITH LLVM-exception", ["Apache-2.0"], false],
    ["MIT", "((MIT))", ["MIT"], false], ["MIT", "MIT AND Apache-2.0", ["Apache-2.0", "MIT"], false], ["MIT", "MIT AND MIT", ["MIT", "MIT"], false],
  ]) assert.throws(() => validateRecordSpdx(mkDs(lic, ex, lvs, pd)));
});

test("C2-1: handles live multi-app Pubky Social follows, non-collection posts, and unrelated social records without crashing", () => {
  const domain = createCommonKnowledgeDomain();
  const st = domain.createEmptyState();
  const [proj] = GOLDEN.public_records;
  const alice = keyFromSeed(0x41).pk, bob = keyFromSeed(0x42).pk, carol = keyFromSeed(0x43).pk;
  const v1FollowPath = `/pub/social/v1/follows/${bob}.json`;
  const v1FollowUri = `pubky://${alice}${v1FollowPath}`;
  const legacyFollowPath = `/pub/pubky.app/follows/${carol}`;
  const legacyFollowUri = `pubky://${alice}${legacyFollowPath}`;
  const v1PostPath = `/pub/social/v1/posts/${encodeTimestampId(1_797_773_400_000_000)}/${encodeTimestampId(1_797_773_401_000_000)}.json`;
  const v1PostUri = `pubky://${alice}${v1PostPath}`;
  const legacyPostPath = "/pub/pubky.app/posts/0032A7B8C9D00";
  const legacyPostUri = `pubky://${alice}${legacyPostPath}`;
  const legacyProfilePath = "/pub/pubky.app/profile.json";
  const legacyProfileUri = `pubky://${alice}${legacyProfilePath}`;
  const v1ProfilePath = "/pub/social/v1/profile.json";
  const v1ProfileUri = `pubky://${alice}${v1ProfilePath}`;

  // Batch mixing multi-app Pubky Social traffic + a CK ProjectRecord must succeed without rollback
  const batchRes = domain.reduceBatch(st, [
    { type: "PUT", fetchedUri: v1FollowUri, path: v1FollowPath, rawBytes: JSON.stringify({ created_at: 1_797_773_400_000_000 }), cursor: 1n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    { type: "PUT", fetchedUri: legacyFollowUri, path: legacyFollowPath, rawBytes: JSON.stringify({ created_at: 1_797_773_400_000 }), cursor: 2n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    { type: "PUT", fetchedUri: v1PostUri, path: v1PostPath, rawBytes: JSON.stringify({ kind: "short", content: "Hello from Pubky Social!", created_at: 1_797_773_400_000_000 }), cursor: 3n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    { type: "PUT", fetchedUri: legacyPostUri, path: legacyPostPath, rawBytes: JSON.stringify({ content: "Legacy pubky.app post", kind: "short", attachments: [] }), cursor: 4n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    { type: "PUT", fetchedUri: legacyProfileUri, path: legacyProfilePath, rawBytes: JSON.stringify({ name: "Alice", bio: "researcher" }), cursor: 5n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    { type: "PUT", fetchedUri: v1ProfileUri, path: v1ProfilePath, rawBytes: JSON.stringify({ name: "Alice v1" }), cursor: 6n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US },
    putEvt(proj, { cursor: 7n, homeserverKey: "hs-multi" }),
  ]);
  assert.deepEqual(batchRes.map((r) => r.action), [
    "indexed_social_follow", "indexed_social_follow", "skipped_non_collection_post",
    "skipped_non_collection_post", "skipped_unrelated_social", "skipped_unrelated_social", "indexed_record",
  ]);
  assert.equal(st.cursors.get("hs-multi").cursor, 7n);
  assert.equal(st.follows.size, 2);
  assert.equal(st.follows.get(v1FollowUri).authority, "discovery_only");
  assert.equal(st.follows.get(v1FollowUri).canAuthorizeExecution, false);
  assert.equal(st.follows.get(legacyFollowUri).namespace, "pubky_app");
  assert.equal(st.follows.get(legacyFollowUri).followee, carol);
  assert.equal(st.records.has(uriOf(proj)), true);

  // Viewer mute filters follows in queryState; DEL removes follow and advances cursor cleanly
  const mutePath = `/priv/social/v1/mutes/${bob}.json`, muteUri = `pubky://${alice}${mutePath}`;
  domain.reduce(st, { type: "PUT", fetchedUri: muteUri, path: mutePath, rawBytes: JSON.stringify({ mutee: bob, created_at: 1_797_773_400_000_000 }), cursor: 8n, homeserverKey: "hs-multi", nowUnixUs: GOLDEN_NOW_US });
  assert.deepEqual(domain.queryState(st, { viewerPubkey: alice }).follows.map((f) => f.followee), [carol]);
  domain.reduce(st, { type: "DEL", fetchedUri: legacyFollowUri, path: legacyFollowPath, cursor: 9n, homeserverKey: "hs-multi" });
  assert.equal(st.follows.has(legacyFollowUri), false);
  domain.reduce(st, { type: "DEL", fetchedUri: legacyPostUri, path: legacyPostPath, cursor: 10n, homeserverKey: "hs-multi" });
  assert.equal(st.cursors.get("hs-multi").cursor, 10n);

  // Malformed follow and malformed collection post MUST still fail closed
  assert.throws(() => validateSocialFollowRecord(v1FollowPath, JSON.stringify({ followee: carol, created_at: 1_797_773_400_000_000 }), v1FollowUri, GOLDEN_NOW_US), /disagrees/);
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: v1PostUri, path: v1PostPath, rawBytes: JSON.stringify({ kind: "collection", items: [{ uri: `pubky://${alice}/priv/secret.json` }], created_at: 1_797_773_400_000_000 }), nowUnixUs: GOLDEN_NOW_US }), /\/pub\//);
});

test("C2-2 & C2-3: enforces ExperimentRecord.author_pubkey == project.author_pubkey and reconciles bounded out-of-order pending buffer", () => {
  const domain = createCommonKnowledgeDomain({ maxPendingRecords: 16, pendingTtlUs: 10_000_000 });
  const [proj, ds, exp, ckpt0, contribGrad, ckpt1, contribEval, mr, att, , , , proj2, exp2, ckpt2, fork] = GOLDEN.public_records;

  // 1. Direct unauthorized third-party ExperimentRecord claiming Alice's project_uri MUST throw
  const stAuth = domain.createEmptyState();
  domain.reduce(stAuth, putEvt(proj));
  const rogueExp = resignRecord(exp, 0x99, (r) => {
    r.project_uri = uriOf(proj);
    r.project_record_blake3 = recordCanonicalBlake3(proj);
  });
  assert.throws(() => domain.reduce(stAuth, putEvt(rogueExp)), /unauthorized ExperimentRecord: author_pubkey must match project\.author_pubkey/);
  assert.equal(stAuth.records.has(rogueExp.uri), false);

  // Direct verifyPublisherAuthorization also rejects CheckpointManifest whose ExperimentRecord author != ProjectRecord author
  const rogueCkpt = resignRecord(ckpt0, 0x99, (r, pk) => {
    r.project_uri = uriOf(proj);
    r.project_record_blake3 = recordCanonicalBlake3(proj);
    r.experiment_uri = rogueExp.uri;
    r.experiment_record_blake3 = recordCanonicalBlake3(rogueExp.rec);
    r.author_pubkey = pk;
  });
  assert.throws(() => verifyPublisherAuthorization(rogueCkpt.rec, { project: proj, experiment: rogueExp.rec, nowUnixUs: GOLDEN_NOW_US }), /ExperimentRecord binding mismatch/);

  // 2. Full scrambled out-of-order ingestion: children arrive BEFORE parents, then reconcile deterministically
  const stOoo = domain.createEmptyState();
  const outOfOrderChildren = [fork, att, mr, contribEval, ckpt1, contribGrad, ckpt0, exp, ckpt2, exp2];
  let cur = 1n;
  for (const child of outOfOrderChildren) {
    const res = domain.reduce(stOoo, putEvt(child, { cursor: cur++, homeserverKey: "hs-ooo" }));
    assert.equal(res.action, "pending_parent");
    assert.equal(res.missingParents.length > 0, true);
    assert.equal(stOoo.records.has(uriOf(child)), false);
  }
  assert.equal(stOoo.pending.size, outOfOrderChildren.length);

  // Also inject rogue third-party ExperimentRecord into pending BEFORE proj arrives: must NOT block proj!
  const rogueRes = domain.reduce(stOoo, putEvt(rogueExp, { cursor: cur++, homeserverKey: "hs-ooo" }));
  assert.equal(rogueRes.action, "pending_parent");

  // Arrive proj -> transitively reconciles exp, ckpt0, contribGrad, ckpt1, contribEval, mr, att AND evicts rogueExp!
  const projRes = domain.reduce(stOoo, putEvt(proj, { cursor: cur++, homeserverKey: "hs-ooo" }));
  assert.equal(projRes.action, "indexed_record");
  assert.equal(stOoo.records.has(uriOf(proj)), true);
  assert.equal(stOoo.records.has(rogueExp.uri), false);
  assert.equal(projRes.replayedRejected.some((r) => r.uri === rogueExp.uri && /author_pubkey/.test(r.reason)), true);
  for (const r of [exp, ckpt0, contribGrad, ckpt1, contribEval, mr, att]) {
    assert.equal(stOoo.records.has(uriOf(r)), true, `expected ${r.schema_version} reconciled`);
  }
  // Fork still waiting on proj2 (which owns exp2 -> ckpt2 -> fork)
  assert.equal(stOoo.records.has(uriOf(fork)), false);
  const proj2Res = domain.reduce(stOoo, putEvt(proj2, { cursor: cur++, homeserverKey: "hs-ooo" }));
  assert.equal(proj2Res.action, "indexed_record");
  for (const r of [proj2, exp2, ckpt2, fork]) {
    assert.equal(stOoo.records.has(uriOf(r)), true, `expected ${r.schema_version} reconciled after proj2`);
  }
  assert.equal(stOoo.pending.size, 0);

  // 3. Bounded capacity self-eviction (FIFO within same author) and TTL expiry and DEL of pending child
  const smallDomain = createCommonKnowledgeDomain({ maxPendingRecords: 2, pendingTtlUs: 5_000_000 });
  const stCap = smallDomain.createEmptyState();
  const expSameAuthor = resignRecord(exp, 0x11, (r) => {
    r.experiment_id = encodeTimestampId(1_797_770_999_000_000);
    r.created_at = 1_797_770_999_000_000;
  }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  smallDomain.reduce(stCap, putEvt(exp, { nowUnixUs: GOLDEN_NOW_US }));
  smallDomain.reduce(stCap, putEvt(ckpt0, { nowUnixUs: GOLDEN_NOW_US }));
  smallDomain.reduce(stCap, putEvt(expSameAuthor, { nowUnixUs: GOLDEN_NOW_US }));
  assert.equal(stCap.pending.size, 2);
  assert.equal(stCap.pending.has(uriOf(exp)), false); // oldest of same author evicted
  assert.equal(stCap.pendingStats.evictedCapacity, 1);

  // DEL clears pending entry so it cannot resurrect
  smallDomain.reduce(stCap, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 1n, homeserverKey: "hs-del" });
  assert.equal(stCap.pending.has(uriOf(ckpt0)), false);

  // TTL expiry prunes stale entry when time advances beyond pendingTtlUs
  smallDomain.reduce(stCap, putEvt(ds, { nowUnixUs: GOLDEN_NOW_US + 6_000_000 }));
  assert.equal(stCap.pending.size, 0);
  assert.equal(stCap.pendingStats.evictedExpired, 1);
});

test("C2-4: configurable multi-checkpoint rollback window replaces 16-event cliff and fails closed with CURSOR_RESEED_REQUIRED", () => {
  const [proj] = GOLDEN.public_records;
  // 1. Default window handles > 16 events (no 16-event cliff!)
  const defaultDomain = createCommonKnowledgeDomain();
  const stDefault = defaultDomain.createEmptyState();
  const alice = keyFromSeed(0x51).pk;
  for (let i = 1; i <= 25; i++) {
    const p = `/pub/pubky.app/posts/post-${i}`;
    defaultDomain.reduce(stDefault, { type: "PUT", fetchedUri: `pubky://${alice}${p}`, path: p, rawBytes: JSON.stringify({ content: `m${i}` }), cursor: BigInt(i * 10), homeserverKey: "hs-big", nowUnixUs: GOLDEN_NOW_US });
  }
  assert.throws(() => defaultDomain.reduce(stDefault, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/post-rb`, path: "/pub/pubky.app/posts/post-rb", rawBytes: JSON.stringify({ content: "rb" }), cursor: 55n, homeserverKey: "hs-big", nowUnixUs: GOLDEN_NOW_US }), (err) => {
    assert.equal(err.code, "CURSOR_ROLLBACK");
    assert.equal(err.restoredCursor, 50n);
    return true;
  });

  // 2. Bounded multi-checkpoint window + explicit CURSOR_RESEED_REQUIRED fail-closed beyond window
  const bounded = createCommonKnowledgeDomain({ maxHistorySnapshots: 3, checkpointStride: 4, maxCheckpointSnapshots: 2 });
  const st = bounded.createEmptyState();
  bounded.reduce(st, putEvt(proj, { cursor: 10n, homeserverKey: "hs-win" }));
  for (let i = 2; i <= 12; i++) {
    const p = `/pub/pubky.app/posts/p-${i}`;
    bounded.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}${p}`, path: p, rawBytes: JSON.stringify({ content: `x${i}` }), cursor: BigInt(i * 10), homeserverKey: "hs-win", nowUnixUs: GOLDEN_NOW_US });
  }
  // Fine rollback inside recent window (recent covers 90..120, checkpoints cover 80, 120 -> oldest retained = 80)
  assert.throws(() => bounded.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/rb1`, path: "/pub/pubky.app/posts/rb1", rawBytes: "{}", cursor: 105n, homeserverKey: "hs-win", nowUnixUs: GOLDEN_NOW_US }), (err) => {
    assert.equal(err.code, "CURSOR_ROLLBACK");
    assert.equal(err.restoredCursor, 100n);
    return true;
  });
  // Coarse rollback older than fine window (90) but inside sparse checkpoint window (80)
  assert.throws(() => bounded.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/rb2`, path: "/pub/pubky.app/posts/rb2", rawBytes: "{}", cursor: 85n, homeserverKey: "hs-win", nowUnixUs: GOLDEN_NOW_US }), (err) => {
    assert.equal(err.code, "CURSOR_ROLLBACK");
    assert.equal(err.restoredCursor, 80n);
    return true;
  });
  // Rollback strictly before oldest retained checkpoint (80) MUST fail closed with CURSOR_RESEED_REQUIRED (NOT wipe state!)
  assert.throws(() => bounded.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/rb3`, path: "/pub/pubky.app/posts/rb3", rawBytes: "{}", cursor: 25n, homeserverKey: "hs-win", nowUnixUs: GOLDEN_NOW_US }), (err) => {
    assert.equal(err.code, "CURSOR_RESEED_REQUIRED");
    assert.equal(err.requiresReseed, true);
    assert.equal(err.rolledBack, false);
    assert.equal(err.oldestRetainedCursor, 80n);
    return true;
  });
  assert.equal(st.reseedRequired.has("hs-win"), true);
  assert.equal(st.records.has(uriOf(proj)), true); // existing state preserved, not silently corrupted

  // Subsequent events on hs-win stay blocked until explicit acknowledgeCursorReseed
  assert.throws(() => bounded.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/after`, path: "/pub/pubky.app/posts/after", rawBytes: "{}", cursor: 81n, homeserverKey: "hs-win", nowUnixUs: GOLDEN_NOW_US }), /CURSOR_RESEED_REQUIRED|explicit cursor reseed/);
  bounded.acknowledgeCursorReseed(st, "hs-win");
  assert.equal(st.reseedRequired.has("hs-win"), false);
  assert.equal(st.records.has(uriOf(proj)), false);
  const resync = bounded.reduce(st, putEvt(proj, { cursor: 1n, homeserverKey: "hs-win" }));
  assert.equal(resync.action, "indexed_record");

  // EventStreamCursorTracker enforces the exact same multi-checkpoint + CURSOR_RESEED_REQUIRED contract
  const tracker = new EventStreamCursorTracker({ maxHistorySnapshots: 2, checkpointStride: 3, maxCheckpointSnapshots: 2 });
  for (let i = 1; i <= 8; i++) {
    tracker.advance("hs-t", { type: "PUT", uri: `pubky://${alice}/pub/pubky.app/posts/t-${i}`, author: alice, path: `/pub/pubky.app/posts/t-${i}`, cursor: BigInt(i * 10), contentHash: null });
  }
  assert.throws(() => tracker.advance("hs-t", { type: "PUT", uri: `pubky://${alice}/pub/pubky.app/posts/t-deep`, author: alice, path: "/pub/pubky.app/posts/t-deep", cursor: 15n, contentHash: null }), (err) => {
    assert.equal(err.code, "CURSOR_RESEED_REQUIRED");
    assert.equal(err.requiresReseed, true);
    return true;
  });
  tracker.acknowledgeReseed("hs-t");
  assert.equal(tracker.cursorOf("hs-t"), 0n);
});

test("R2-1 & R2-6: per-homeserver pending rollback isolation, replayed child ownership attribution, and zero-tombstone nonexistent DEL", () => {
  const [proj, , exp, ckpt0] = GOLDEN.public_records;
  const domain = createCommonKnowledgeDomain();
  const st = domain.createEmptyState();

  // hsA puts a dummy social post at cursor 10, then proj at cursor 20; hsB buffers ckpt0 at cursor 10
  const alice = keyFromSeed(0x61).pk;
  domain.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/p1`, path: "/pub/pubky.app/posts/p1", rawBytes: "{}", cursor: 10n, homeserverKey: "hsA", nowUnixUs: GOLDEN_NOW_US });
  const rPend = domain.reduce(st, putEvt(ckpt0, { cursor: 10n, homeserverKey: "hsB" }));
  assert.equal(rPend.action, "pending_parent");
  assert.equal(st.pending.get(uriOf(ckpt0))?.hsKey, "hsB");

  // hsA puts an extra event at cursor 20 then rolls back to cursor 10: MUST NOT touch hsB's pending child!
  domain.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/p2`, path: "/pub/pubky.app/posts/p2", rawBytes: "{}", cursor: 20n, homeserverKey: "hsA", nowUnixUs: GOLDEN_NOW_US });
  assert.throws(() => domain.reduce(st, { type: "PUT", fetchedUri: `pubky://${alice}/pub/pubky.app/posts/rb`, path: "/pub/pubky.app/posts/rb", rawBytes: "{}", cursor: 15n, homeserverKey: "hsA", nowUnixUs: GOLDEN_NOW_US }), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 10n);
  assert.equal(st.pending.has(uriOf(ckpt0)), true, "hsA rollback must never drop hsB pending child");
  assert.equal(st.pending.get(uriOf(ckpt0))?.hsKey, "hsB");

  // Now hsA delivers proj + exp, triggering replay of hsB's buffered ckpt0
  domain.reduce(st, putEvt(proj, { cursor: 20n, homeserverKey: "hsA" }));
  const rExp = domain.reduce(st, putEvt(exp, { cursor: 30n, homeserverKey: "hsA" }));
  assert.equal(rExp.action, "indexed_record");
  assert.deepEqual(rExp.replayedAccepted, [uriOf(ckpt0)]);
  assert.equal(st.records.has(uriOf(ckpt0)), true);

  // Replayed ckpt0 MUST be owned by hsB (NOT hsA!), so a later DEL from hsB removes it cleanly
  const rDel = domain.reduce(st, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 20n, homeserverKey: "hsB", nowUnixUs: GOLDEN_NOW_US });
  assert.equal(rDel.action, "deleted");
  assert.equal(st.records.has(uriOf(ckpt0)), false, "DEL from hsB must delete hsB's replayed child");

  // DEL of a nonexistent URI MUST advance cursor with 0 undo ops / 0 tombstones in delta journal
  const ghostPath = "/pub/common-knowledge/v1/projects/nonexistent-ghost.json";
  const ghostUri = `pubky://${alice}${ghostPath}`;
  domain.reduce(st, { type: "DEL", fetchedUri: ghostUri, path: ghostPath, cursor: 30n, homeserverKey: "hsB", nowUnixUs: GOLDEN_NOW_US });
  const hsBHist = st._history.get("hsB");
  const lastDelta = hsBHist.deltas[hsBHist.deltas.length - 1];
  assert.equal(lastDelta.cursor, 30n);
  assert.equal(lastDelta.ops.length, 0, "nonexistent DEL must record zero undo ops / zero tombstones");
  assert.equal(st._sources.records.has(ghostUri), false);
});

test("R2-2: revokedDelegationIds is enforced during out-of-order pending replay", () => {
  const [proj, , exp, ckpt0, , ckpt1] = GOLDEN.public_records;
  // ckpt1 is published by delegate with publisher_delegation.delegation_id
  const delId = ckpt1.publisher_delegation.delegation_id;
  assert.ok(delId);

  const domain = createCommonKnowledgeDomain();
  const st = domain.createEmptyState();
  // Buffer delegated ckpt1 BEFORE parents arrive
  const rPend = domain.reduce(st, putEvt(ckpt1, { cursor: 1n, homeserverKey: "hs-del" }));
  assert.equal(rPend.action, "pending_parent");

  // Parents arrive with delId revoked in authContext -> replayed ckpt1 MUST be rejected!
  domain.reduce(st, putEvt(proj, { cursor: 2n, homeserverKey: "hs-del" }));
  domain.reduce(st, putEvt(exp, { cursor: 3n, homeserverKey: "hs-del" }));
  const r0 = domain.reduce(st, putEvt(ckpt0, {
    cursor: 4n, homeserverKey: "hs-del",
    authContext: { revokedDelegationIds: new Set([delId]) },
  }));
  assert.equal(st.records.has(uriOf(ckpt0)), true);
  assert.equal(st.records.has(uriOf(ckpt1)), false, "revoked delegated checkpoint must not be indexed during out-of-order replay");
  assert.equal(r0.replayedRejected?.length, 1);
  assert.match(r0.replayedRejected[0].reason, /revoked/i);
});

test("R2-3: full Stage 2 lineage and authContext parent override verification", () => {
  const [proj, , exp, ckpt0, grad, ckpt1, , , att, , , , proj2, exp2, ckpt2, fork] = GOLDEN.public_records;
  const domain = createCommonKnowledgeDomain();

  // 1. Forged ExperimentRecord (wrong author_pubkey) passed via authContext.experiment MUST be rejected
  const rogueExp = resignRecord(exp, 0x91, (r) => {
    r.project_uri = uriOf(proj);
    r.project_record_blake3 = recordCanonicalBlake3(proj);
  });
  const rogueCkpt = resignRecord(ckpt0, 0x91, (r) => {
    r.project_uri = uriOf(proj);
    r.experiment_uri = rogueExp.uri;
    r.experiment_record_blake3 = recordCanonicalBlake3(rogueExp.rec);
  }, (r) => `/pub/common-knowledge/v1/checkpoints/${r.project_slug}/${r.experiment_id}/${stepBucket(r.global_step)}/${r.checkpoint_id}.json`);
  const st1 = domain.createEmptyState();
  assert.throws(() => domain.reduce(st1, putEvt(rogueCkpt, { authContext: { project: proj, experiment: rogueExp.rec } })), /unauthorized ExperimentRecord|author_pubkey/);

  // 2. Unauthorized CheckpointManifest passed via authContext.parentCheckpoint for ContributionRecord MUST be rejected
  const unauthCkpt = resignRecord(ckpt0, 0x92, (r) => {
    r.project_uri = uriOf(proj);
    r.experiment_uri = uriOf(exp);
    r.experiment_record_blake3 = recordCanonicalBlake3(exp);
  });
  const badGrad = resignRecord(grad, 0x93, (r) => {
    r.project_uri = uriOf(proj);
    r.experiment_uri = uriOf(exp);
    r.parent_checkpoint_uri = unauthCkpt.uri;
    r.parent_checkpoint_blake3 = recordCanonicalBlake3(unauthCkpt.rec);
    r.parent_bundle_merkle_blake3 = unauthCkpt.rec.bundle_merkle_blake3;
  });
  const st2 = domain.createEmptyState();
  assert.throws(() => domain.reduce(st2, putEvt(badGrad, { authContext: { project: proj, experiment: exp, parentCheckpoint: unauthCkpt.rec } })), /unauthorized|coordinator|delegate/i);

  // 3. Cross-project ContributionRecord pointing at ckpt2 from another project/experiment MUST be rejected
  const st3 = seedBaseState(domain, [proj, exp, ckpt0, ckpt1, proj2, exp2, ckpt2]);
  const crossGrad = resignRecord(grad, 0x94, (r) => {
    r.project_uri = uriOf(proj);
    r.experiment_uri = uriOf(exp);
    r.parent_checkpoint_uri = uriOf(ckpt2);
    r.parent_checkpoint_blake3 = recordCanonicalBlake3(ckpt2);
    r.parent_bundle_merkle_blake3 = ckpt2.bundle_merkle_blake3;
  });
  assert.throws(() => domain.reduce(st3, putEvt(crossGrad)), /lineage disagrees/);

  // 4. Cross-project AttestationRecord (target belongs to proj2 while attestation declares proj) MUST be rejected
  const crossAtt = resignRecord(att, 0x95, (r) => {
    r.project_uri = uriOf(proj);
    r.project_slug = proj.project_slug;
    r.target_uri = uriOf(ckpt2);
    r.target_record_blake3 = recordCanonicalBlake3(ckpt2);
    r.target_bundle_merkle_blake3 = ckpt2.bundle_merkle_blake3;
  });
  assert.throws(() => domain.reduce(st3, putEvt(crossAtt)), /target project_uri mismatch/);

  // 5. ForkRecord whose new_checkpoint does NOT anchor to parent_checkpoint MUST be rejected
  const badFork = resignRecord(fork, 0x96, (r) => {
    r.parent_project_uri = uriOf(proj);
    r.parent_project_blake3 = recordCanonicalBlake3(proj);
    r.parent_experiment_uri = uriOf(exp);
    r.parent_experiment_blake3 = recordCanonicalBlake3(exp);
    r.parent_checkpoint_uri = uriOf(ckpt0);
    r.parent_checkpoint_blake3 = recordCanonicalBlake3(ckpt0);
    r.parent_bundle_merkle_blake3 = ckpt0.bundle_merkle_blake3;
    r.new_project_uri = uriOf(proj2);
    r.new_project_blake3 = recordCanonicalBlake3(proj2);
    r.new_experiment_uri = uriOf(exp2);
    r.new_experiment_blake3 = recordCanonicalBlake3(exp2);
    r.new_checkpoint_uri = uriOf(ckpt2);
    r.new_checkpoint_blake3 = recordCanonicalBlake3(ckpt2);
  });
  assert.throws(() => domain.reduce(st3, putEvt(badFork)), /author_pubkey|anchor to parent_checkpoint/);
});

test("R2-4: 40-checkpoint out-of-order linear chain reconciles completely without stranding past 32 items", () => {
  const [proj, , exp, ckpt0] = GOLDEN.public_records;
  const projOwnerSeed = 0x71;
  const p = resignRecord(proj, projOwnerSeed, (r) => { r.project_slug = "chain-40-proj"; }, () => "/pub/common-knowledge/v1/projects/chain-40-proj.json");
  const e = resignRecord(exp, projOwnerSeed, (r, pk) => {
    r.project_slug = "chain-40-proj";
    r.project_uri = p.uri;
    r.project_record_blake3 = recordCanonicalBlake3(p.rec);
    r.coordinator_pubkey = pk;
  }, (r) => `/pub/common-knowledge/v1/experiments/chain-40-proj/${r.experiment_id}.json`);

  const chain = [];
  for (let i = 0; i < 40; i++) {
    const ts = 1_797_770_000_000_000 + i * 1_000_000;
    const cid = encodeTimestampId(ts);
    const prev = i > 0 ? chain[i - 1] : null;
    const c = resignRecord(ckpt0, projOwnerSeed, (r) => {
      r.project_slug = "chain-40-proj";
      r.project_uri = p.uri;
      r.project_record_blake3 = recordCanonicalBlake3(p.rec);
      r.experiment_id = e.rec.experiment_id;
      r.experiment_uri = e.uri;
      r.experiment_record_blake3 = recordCanonicalBlake3(e.rec);
      r.checkpoint_id = cid;
      r.created_at = ts;
      r.checkpoint_seq = i;
      r.global_step = i * 500;
      r.step_bucket = stepBucket(r.global_step);
      r.parent_checkpoint_uri = prev ? prev.uri : null;
      r.parent_checkpoint_blake3 = prev ? recordCanonicalBlake3(prev.rec) : null;
      r.parent_bundle_merkle_blake3 = prev ? prev.rec.bundle_merkle_blake3 : null;
      delete r.publisher_delegation;
    }, (r) => `/pub/common-knowledge/v1/checkpoints/chain-40-proj/${r.experiment_id}/${stepBucket(r.global_step)}/${r.checkpoint_id}.json`);
    chain.push(c);
  }

  const domain = createCommonKnowledgeDomain({ maxPendingRecords: 256, maxPendingPerAuthor: 64, maxPendingPerHomeserver: 64 });
  const st = domain.createEmptyState();
  // Buffer all 40 checkpoints in reverse order BEFORE project & experiment arrive
  for (let i = 39; i >= 0; i--) {
    const r = domain.reduce(st, putEvt(chain[i]));
    assert.equal(r.action, "pending_parent");
  }
  assert.equal(st.pending.size, 40);

  domain.reduce(st, putEvt(p));
  const resExp = domain.reduce(st, putEvt(e));
  assert.equal(resExp.replayedAccepted?.length, 40, "all 40 chained checkpoints must reconcile in one cascade");
  assert.equal(st.pending.size, 0, "zero checkpoints should remain stranded");
  for (const c of chain) assert.equal(st.records.has(c.uri), true);
});

test("R2-5: per-author and per-homeserver pending quotas prevent orphan flood from evicting other authors", () => {
  const [proj, , exp] = GOLDEN.public_records;
  const domain = createCommonKnowledgeDomain({ maxPendingRecords: 32, maxPendingPerAuthor: 4, maxPendingPerHomeserver: 8 });
  const st = domain.createEmptyState();

  // Legitimate author Bob buffers 2 pending experiments on hsB
  const bobExp1 = resignRecord(exp, 0x81, (r) => { r.experiment_id = encodeTimestampId(1_797_771_000_000_000); r.created_at = 1_797_771_000_000_000; }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  const bobExp2 = resignRecord(exp, 0x81, (r) => { r.experiment_id = encodeTimestampId(1_797_771_001_000_000); r.created_at = 1_797_771_001_000_000; }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  domain.reduce(st, putEvt(bobExp1, { cursor: 1n, homeserverKey: "hsB" }));
  domain.reduce(st, putEvt(bobExp2, { cursor: 2n, homeserverKey: "hsB" }));

  // Attacker Mallory floods 40 orphan experiments on hsM
  for (let i = 0; i < 40; i++) {
    const ts = 1_797_772_000_000_000 + i * 1_000_000;
    const mal = resignRecord(exp, 0x82, (r) => { r.experiment_id = encodeTimestampId(ts); r.created_at = ts; }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
    domain.reduce(st, putEvt(mal, { cursor: BigInt(i + 1), homeserverKey: "hsM" }));
  }

  // Bob's 2 pending entries MUST survive intact; Mallory capped strictly at maxPendingPerAuthor = 4!
  assert.equal(st.pending.has(bobExp1.uri), true, "flooding attacker must not evict Bob's pending entry 1");
  assert.equal(st.pending.has(bobExp2.uri), true, "flooding attacker must not evict Bob's pending entry 2");
  let malCount = 0;
  for (const v of st.pending.values()) if (v.hsKey === "hsM") malCount += 1;
  assert.equal(malCount, 4);
  assert.equal(st.pending.size, 6);
  assert.ok(st.pendingStats.evictedCapacity >= 36);
  void proj;
});

test("R2-6b & R3-8: runtime index.mjs and TypeScript index.d.ts export surface and signature parity", async () => {
  const mod = await import("../src/index.mjs");
  const dts = readFileSync(resolve(REPO_ROOT, "packages/ck-indexer/src/index.d.ts"), "utf8");
  const missing = [];
  for (const name of Object.keys(mod)) {
    const re = new RegExp(`\\bexport\\s+(?:const|function|class|type|interface)\\s+${name}\\b`);
    if (!re.test(dts)) missing.push(name);
  }
  assert.deepEqual(missing, [], `missing index.d.ts declarations: ${missing.join(", ")}`);

  // Verify container types match runtime (frozen arrays vs Sets).
  for (const arrName of ["BANNED_ARTIFACT_EXTENSIONS", "FIRST_PARTY_SPDX", "THIRD_PARTY_CODE_SPDX", "DATASET_AND_BASE_WEIGHTS_SPDX"]) {
    assert.equal(Array.isArray(mod[arrName]), true, `${arrName} must be an array at runtime`);
    assert.match(dts, new RegExp(`export const ${arrName}: readonly string\\[\\];`));
  }
  assert.equal(mod.THIRD_PARTY_CODE_SPDX.length, 16);
  assert.equal(mod.THIRD_PARTY_CODE_SPDX.includes("CC0-1.0"), true);
  assert.equal(mod.THIRD_PARTY_CODE_SPDX.includes("Unlicense"), true);
  assert.equal(mod.THIRD_PARTY_CODE_SPDX.includes("MIT-0"), true);
  assert.equal(mod.THIRD_PARTY_CODE_SPDX.includes("BSD-1-Clause"), true);
  for (const setName of ["BANNED_LOCATOR_SCHEMES", "PUBLIC_DOMAIN_SPDX", "PUBLIC_DOMAIN_PROVENANCE"]) {
    assert.equal(mod[setName] instanceof Set, true, `${setName} must be a Set at runtime`);
    assert.match(dts, new RegExp(`export const ${setName}: ReadonlySet<string>;`));
  }
  assert.match(dts, /export function z32Decode\(s: string, expectedBytes\?: number\): Uint8Array;/);
  assert.match(dts, /export function ed25519VerifyStrict\(pubKeyBytes: Uint8Array, sigBytes: Uint8Array, msgBytes: Uint8Array\): void;/);
  assert.match(dts, /export function evaluateSpdxWithLeaves\([^)]+\): \{ chosen: string; leaves: Set<string> \};/);
  assert.match(dts, /export function evaluateSpdxNoDeniedLeaves\([^)]+\): \{ chosen: string; leaves: Set<string> \};/);
  assert.match(dts, /\bsourceCheckpoint\?: Record<string, unknown> \| null;/);
  assert.match(dts, /\bevictedRecords\?: string\[\];/);
  assert.equal("buildKeyAuthorityGraphWithCache" in mod, false);

  // Runtime behavior parity for z32Decode, ed25519VerifyStrict, evaluateSpdxWithLeaves.
  const [proj] = GOLDEN.public_records;
  const { sign } = await import("node:crypto");
  const kp = keyFromSeed(0x11);
  const pk32 = mod.z32Decode(proj.author_pubkey, 32);
  assert.equal(pk32.length, 32);
  const msg = new TextEncoder().encode("ed25519-parity-check");
  const sig64 = new Uint8Array(sign(null, msg, kp.priv));
  assert.equal(mod.ed25519VerifyStrict(pk32, sig64, msg), undefined);
  assert.throws(() => mod.ed25519VerifyStrict(pk32, sig64, new Uint8Array([0])), /Ed25519/);
  const evalRes = mod.evaluateSpdxWithLeaves("Apache-2.0 OR MIT", "first_party");
  assert.equal(evalRes.chosen, "Apache-2.0");
  assert.equal(evalRes.leaves instanceof Set, true);
});

test("R3-1: composite (ownerKey, uri) pending isolation, non-evicting global cap, and accelerator isolation", async () => {
  const [proj, , exp, ckpt0] = GOLDEN.public_records;
  const domain = createCommonKnowledgeDomain();
  const st = domain.createEmptyState();

  // 1. Exact cross-homeserver same-URI rollback & DEL counterexample:
  // hsB buffers ckpt0 at cursors 1 and 2; hsA buffers same ckpt0 at cursor 1; hsB rolls back to cursor 1.
  domain.reduce(st, putEvt(ckpt0, { cursor: 1n, homeserverKey: "hsB" }));
  domain.reduce(st, putEvt(ckpt0, { cursor: 2n, homeserverKey: "hsB" }));
  domain.reduce(st, putEvt(ckpt0, { cursor: 1n, homeserverKey: "hsA" }));
  assert.equal(st.pending.get(uriOf(ckpt0))?.hsKey, "hsA");

  assert.throws(
    () => domain.reduce(st, putEvt(exp, { cursor: 1n, homeserverKey: "hsB" })),
    (err) => err.code === "CURSOR_ROLLBACK" && err.restoredCursor === 1n,
  );
  // hsB rollback MUST NOT overwrite hsA's live pending ownership!
  assert.equal(st.pending.get(uriOf(ckpt0))?.hsKey, "hsA");
  // hsA DEL removes ONLY hsA's slot, cleanly revealing hsB's surviving pending slot!
  domain.reduce(st, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 2n, homeserverKey: "hsA" });
  assert.equal(st.pending.get(uriOf(ckpt0))?.hsKey, "hsB");
  // hsB DEL removes hsB's slot so pending is now empty.
  domain.reduce(st, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 2n, homeserverKey: "hsB" });
  assert.equal(st.pending.has(uriOf(ckpt0)), false);

  // 2. Same-URI two-homeserver replay preserves BOTH owners in _sources.records.
  const st2 = domain.createEmptyState();
  domain.reduce(st2, putEvt(ckpt0, { cursor: 1n, homeserverKey: "hsB" }));
  domain.reduce(st2, putEvt(ckpt0, { cursor: 1n, homeserverKey: "hsA" }));
  domain.reduce(st2, putEvt(proj, { cursor: 1n, homeserverKey: "hsC" }));
  domain.reduce(st2, putEvt(exp, { cursor: 2n, homeserverKey: "hsC" }));
  assert.equal(st2.records.has(uriOf(ckpt0)), true);
  assert.equal(st2.pending.size, 0);
  domain.reduce(st2, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 2n, homeserverKey: "hsA" });
  assert.equal(st2.records.has(uriOf(ckpt0)), true, "hsB owner must survive hsA DEL");
  domain.reduce(st2, { type: "DEL", fetchedUri: uriOf(ckpt0), path: ckpt0.signature.canonical_storage_path, cursor: 2n, homeserverKey: "hsB" });
  assert.equal(st2.records.has(uriOf(ckpt0)), false, "both owners deleted -> record removed");

  // 3. Global cap non-eviction: Sybil authors CANNOT evict compliant authors holding per-author max!
  const capDom = createCommonKnowledgeDomain({ maxPendingRecords: 4, maxPendingPerAuthor: 2, maxPendingPerHomeserver: 4 });
  const stCap = capDom.createEmptyState();
  const makeOrphan = (seed, ts) => resignRecord(exp, seed, (r) => {
    r.experiment_id = encodeTimestampId(ts);
    r.created_at = ts;
  }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  const a1 = makeOrphan(0xa1, 1_797_773_000_000_000);
  const a2 = makeOrphan(0xa1, 1_797_773_001_000_000);
  const b1 = makeOrphan(0xa2, 1_797_773_002_000_000);
  const b2 = makeOrphan(0xa2, 1_797_773_003_000_000);
  for (const [rec, hs, cur] of [[a1, "hsA", 1n], [a2, "hsA", 2n], [b1, "hsB", 1n], [b2, "hsB", 2n]]) {
    assert.equal(capDom.reduce(stCap, putEvt(rec, { cursor: cur, homeserverKey: hs })).action, "pending_parent");
  }
  assert.equal(stCap.pending.size, 4);
  for (let i = 0; i < 4; i++) {
    const sybil = makeOrphan(0xb0 + i, 1_797_773_010_000_000 + i * 1_000_000);
    const res = capDom.reduce(stCap, putEvt(sybil, { cursor: 1n, homeserverKey: `hsS${i}` }));
    assert.equal(res.accepted, false);
    assert.equal(res.action, "pending_capacity_full");
  }
  for (const legit of [a1, a2, b1, b2]) {
    assert.equal(stCap.pending.has(legit.uri), true, "Sybil flood must never evict compliant pending entries");
  }
  assert.equal(stCap.pending.size, 4);

  // 4. resolveWithUntrustedAccelerator MUST NOT overwrite, delete, or evict live homeserver pending entries!
  const stAcc = capDom.createEmptyState();
  capDom.reduce(stAcc, putEvt(ckpt0, { cursor: 1n, homeserverKey: "hsB" }));
  const preEvicts = stAcc.pendingStats.evictedCapacity;
  const ckptBytes = new TextEncoder().encode(JSON.stringify(ckpt0));
  const accOut = await capDom.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "checkpoints", limit: 10 },
    acceleratorQuery: async () => [uriOf(ckpt0)],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async () => ({ rawBytes: ckptBytes }),
    state: stAcc,
    nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(accOut.verified.length, 0);
  assert.equal(accOut.rejected.length, 1);
  assert.equal(stAcc.pending.get(uriOf(ckpt0))?.hsKey, "hsB", "accelerator must not clobber hsB pending entry");
  assert.equal(stAcc.pendingStats.evictedCapacity, preEvicts);

  // 5. allowPending=false read-only isolation: (a) parent lookup does NOT replay pending child,
  // (b) later-timestamp lookup does NOT prune/expire pending entries, (c) matching-URI lookup does NOT delete pending entry!
  const ttlDom = createCommonKnowledgeDomain({ pendingTtlUs: 5_000_000 });
  const stRo = ttlDom.createEmptyState();
  // (a) exp buffered pending on proj; read-only accelerator fetches proj -> exp stays pending, zero replay!
  ttlDom.reduce(stRo, putEvt(exp, { cursor: 1n, homeserverKey: "hsRo", nowUnixUs: GOLDEN_NOW_US }));
  assert.equal(stRo.pending.has(uriOf(exp)), true);
  const projBytes = new TextEncoder().encode(JSON.stringify(proj));
  const expBytes = new TextEncoder().encode(JSON.stringify(exp));
  const roParent = await ttlDom.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "projects", limit: 10 },
    acceleratorQuery: async () => [uriOf(proj)],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async () => ({ rawBytes: projBytes }),
    state: stRo,
    nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(roParent.verified.length, 1);
  assert.equal(stRo.records.has(uriOf(proj)), true);
  assert.equal(stRo.pending.has(uriOf(exp)), true, "read-only parent lookup must not replay/drain pending child");
  assert.equal(stRo.records.has(uriOf(exp)), false);
  assert.equal(stRo.pendingStats.replayedAccepted, 0);

  // (b) read-only lookup at timestamp past pendingTtlUs does NOT prune/expire pending entries!
  const roLate = await ttlDom.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "projects", limit: 10 },
    acceleratorQuery: async () => [uriOf(proj)],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async () => ({ rawBytes: projBytes }),
    state: stRo,
    nowUnixUs: GOLDEN_NOW_US + 10_000_000,
  });
  assert.equal(roLate.verified.length, 1);
  assert.equal(stRo.pending.has(uriOf(exp)), true, "read-only lookup at later timestamp must not expire pending entries");
  assert.equal(stRo.pendingStats.evictedExpired, 0);

  // (c) read-only lookup for URI that already has a direct pending entry (with parent now present) does NOT delete pending entry!
  ttlDom.reduce(stRo, putEvt(ckpt0, { nowUnixUs: GOLDEN_NOW_US }));
  assert.equal(stRo.pending.has(uriOf(ckpt0)), true);
  const roSameUri = await ttlDom.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "experiments", limit: 10 },
    acceleratorQuery: async () => [uriOf(exp)],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async () => ({ rawBytes: expBytes }),
    state: stRo,
    nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(roSameUri.verified.length, 1);
  const ckpt0Bytes = new TextEncoder().encode(JSON.stringify(ckpt0));
  const roSameDirect = await ttlDom.resolveWithUntrustedAccelerator({
    ast: { kind: "perspective_ast_v1", collection: "checkpoints", limit: 10 },
    acceleratorQuery: async () => [uriOf(ckpt0)],
    sovereignCrawl: async () => [],
    fetchCanonicalUri: async () => ({ rawBytes: ckpt0Bytes }),
    state: stRo,
    nowUnixUs: GOLDEN_NOW_US,
  });
  assert.equal(roSameDirect.verified.length, 1);
  assert.equal(stRo.pending.has(uriOf(exp)), true, "matching-URI read-only lookup must not delete HS pending entry");
  assert.equal(stRo.pending.has(uriOf(ckpt0)), true, "matching-URI read-only lookup must not delete direct pending entry");
  assert.deepEqual(stRo.pendingStats, { evictedCapacity: 0, evictedExpired: 0, replayedAccepted: 0, replayedRejected: 0 });
});

test("R3-2: trained ReleaseRecord requires and verifies source_checkpoint lineage and hashes", () => {
  const [proj, , exp, ckpt0, , ckpt1, , , , rel0, relDoc, rel1] = GOLDEN.public_records;
  const domain = createCommonKnowledgeDomain();

  // 1. Trained release with ONLY project + experiment overrides (no sourceCheckpoint) MUST buffer, NOT index!
  const stEmpty = domain.createEmptyState();
  const missRes = domain.reduce(stEmpty, putEvt(rel0, { authContext: { project: proj, experiment: exp } }));
  assert.equal(missRes.action, "pending_parent");
  assert.equal(missRes.missingParents.includes(rel0.source_checkpoint_uri), true);
  assert.equal(stEmpty.records.has(uriOf(rel0)), false);

  // 2. Trained release with allowPending=false and missing sourceCheckpoint is rejected.
  const stNoPend = domain.createEmptyState();
  assert.equal(
    domain.reduce(stNoPend, putEvt(rel0, { authContext: { project: proj, experiment: exp }, allowPending: false })).action,
    "missing_parent",
  );

  // 3. Trained release with valid sourceCheckpoint override (and its parent checkpoint resolvable) succeeds!
  const stOk = seedBaseState(domain, [proj, exp, ckpt0]);
  const okRes = domain.reduce(stOk, putEvt(rel0, { authContext: { project: proj, experiment: exp, sourceCheckpoint: ckpt1 } }));
  assert.equal(okRes.action, "indexed_record");

  // 4. Trained release with tampered source_checkpoint_blake3 MUST fail Stage 2!
  const stBase = seedBaseState(domain, [proj, exp, ckpt0, ckpt1]);
  const badHashRel = resignRecord(rel0, 0x11, (r) => {
    delete r.publisher_delegation;
    r.release_id = "v0-1-0-bad-src-hash";
    r.source_checkpoint_blake3 = "0".repeat(64);
  }, (r) => `/pub/common-knowledge/v1/releases/${r.project_slug}/${r.release_id}.json`);
  assert.throws(() => domain.reduce(stBase, putEvt(badHashRel)), /source_checkpoint hash mismatch/);

  // 5. Trained release pointing at wrong experiment's checkpoint MUST fail Stage 2!
  const expOther = resignRecord(exp, 0x11, (r) => {
    r.experiment_id = encodeTimestampId(1_797_774_000_000_000);
    r.created_at = 1_797_774_000_000_000;
  }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  domain.reduce(stBase, putEvt(expOther));
  const wrongExpRel = resignRecord(rel0, 0x11, (r) => {
    delete r.publisher_delegation;
    r.release_id = "v0-1-0-wrong-exp";
    r.experiment_id = expOther.rec.experiment_id;
    r.experiment_uri = expOther.uri;
    r.experiment_record_blake3 = recordCanonicalBlake3(expOther.rec);
  }, (r) => `/pub/common-knowledge/v1/releases/${r.project_slug}/${r.release_id}.json`);
  assert.throws(() => domain.reduce(stBase, putEvt(wrongExpRel)), /source_checkpoint lineage disagrees/);

  // 6. Untrained documentation_bundle release passes with null source_checkpoint_* and rejects orphaned source_checkpoint_uri!
  assert.equal(domain.reduce(stBase, putEvt(relDoc)).action, "indexed_record");
  const badDocRel = resignRecord(relDoc, 0x11, (r) => {
    delete r.publisher_delegation;
    r.release_id = "v0-1-0-docs-bad-src";
    r.source_checkpoint_uri = uriOf(ckpt1);
    r.source_checkpoint_blake3 = recordCanonicalBlake3(ckpt1);
    r.source_bundle_merkle_blake3 = ckpt1.bundle_merkle_blake3;
  }, (r) => `/pub/common-knowledge/v1/releases/${r.project_slug}/${r.release_id}.json`);
  assert.throws(() => domain.reduce(stBase, putEvt(badDocRel)), /untrained ReleaseRecord cannot carry source_checkpoint/);

  // 7. parentRelease with tampered source_checkpoint_blake3 MUST fail Stage 2!
  const badParentRel = resignRecord(rel0, 0x11, (r) => {
    delete r.publisher_delegation;
    r.release_id = "v0-1-0-bad-parent-rel";
    r.source_checkpoint_blake3 = "f".repeat(64);
  }, (r) => `/pub/common-knowledge/v1/releases/${r.project_slug}/${r.release_id}.json`);
  const childOfBadParent = resignRecord(rel1, 0x11, (r) => {
    delete r.publisher_delegation;
    r.release_id = "v0-1-0-child-of-bad-parent";
    r.parent_release_uri = badParentRel.uri;
    r.parent_release_blake3 = recordCanonicalBlake3(badParentRel.rec);
    r.parent_artifact_sha256 = badParentRel.rec.artifacts[0].sha256;
  }, (r) => `/pub/common-knowledge/v1/releases/${r.project_slug}/${r.release_id}.json`);
  assert.throws(
    () => domain.reduce(stBase, putEvt(childOfBadParent, { authContext: { parentRelease: badParentRel.rec, parentReleaseCheckpoint: ckpt1 } })),
    /source_checkpoint hash mismatch/,
  );
});

test("C6-1: v1.1 key rotation, revocation, scoped delegation, out-of-order replay, rollback, and ExperimentRecord authority", () => {
  const [proj, , exp, , , , contrib] = GOLDEN.public_records, domain = createCommonKnowledgeDomain(), st = domain.createEmptyState(), [k1, k2, k3, kRec, kDel] = [0x11, 0x22, 0x33, 0x44, 0x55].map(keyFromSeed), t0 = GOLDEN_NOW_US - 500_000, teff = GOLDEN_NOW_US - 200_000, trev = GOLDEN_NOW_US - 100_000;
  const signRaw = (seed, body, path) => { const { priv, pk } = keyFromSeed(seed), jcs = canonicalizeJcs(body), sig = cryptoSign(null, Buffer.concat([Buffer.from(REC_SIG_DOM), Buffer.from(path, "utf8"), Buffer.from([0]), Buffer.from(jcs)]), priv).toString("base64url"), rec = { ...body, signature: { alg: "Ed25519", signer: pk, canonicalization: "JCS-RFC8785", canonical_storage_path: path, payload_blake3: blake3Hex(jcs), sig } }; return { rec, raw: canonicalizeJcs(rec), uri: `pubky://${pk}${path}`, path }; };
  const csig = (seed, dom, bind) => { const { priv, pk } = keyFromSeed(seed); return { alg: "Ed25519", signer: pk, canonicalization: "JCS-RFC8785", sig: cryptoSign(null, Buffer.concat([Buffer.from(dom), Buffer.from(canonicalizeJcs(bind))]), priv).toString("base64url") }; };
  const mkRot = (rid, seq, prev, mode, signer, oldPk, newSeed, eff, rev, recPk, rdid, reason, ext) => { const id = encodeTimestampId(rid), np = newSeed ? keyFromSeed(newSeed).pk : null; return signRaw(signer, { schema_version: "common-knowledge.key-rotation.v1.1", rotation_id: id, seq, prev_rotation_blake3: prev, mode, created_at: rid, author_pubkey: keyFromSeed(signer).pk, old_pubkey: oldPk, new_pubkey: np, effective_at: eff, revoked_from: rev, recovery_pubkey: recPk, revoked_delegation_id: rdid, new_key_signature: newSeed ? csig(newSeed, KEY_ROTATION_NEW_KEY_DOMAIN, { schema_version: "common-knowledge.key-rotation.v1.1", rotation_id: id, seq, old_pubkey: oldPk, new_pubkey: np, effective_at: eff }) : null, ...(reason ? { reason } : {}), ...(ext ? { ext } : {}) }, `/pub/common-knowledge/v1/keys/rotations/${id}.json`); };
  const mkDel = (did, iss, del, types, nb, expAt, puri) => { const id = encodeTimestampId(did), iPk = keyFromSeed(iss).pk, dPk = keyFromSeed(del).pk; return signRaw(iss, { schema_version: "common-knowledge.key-delegation.v1.1", delegation_id: id, created_at: did, author_pubkey: iPk, issuer_pubkey: iPk, delegate_pubkey: dPk, allowed_record_types: types, not_before: nb, expires_at: expAt, project_uri: puri, experiment_uri: null, delegate_signature: csig(del, KEY_DELEGATION_COUNTERSIG_DOMAIN, { schema_version: "common-knowledge.key-delegation.v1.1", delegation_id: id, issuer_pubkey: iPk, delegate_pubkey: dPk, allowed_record_types: types, not_before: nb, expires_at: expAt, project_uri: puri, experiment_uri: null }) }, `/pub/common-knowledge/v1/keys/delegations/${id}.json`); };
  const p1 = resignRecord(proj, 0x11, (r) => { r.created_at = t0; r.updated_at = t0; }), eid = encodeTimestampId(teff), mkExp = (s, ts, id = eid) => resignRecord(exp, s, (r, pk) => { r.experiment_id = id; r.created_at = ts; r.project_uri = p1.uri; r.project_record_blake3 = recordCanonicalBlake3(p1.rec); r.coordinator_pubkey = pk; }, (r) => `/pub/common-knowledge/v1/experiments/${r.project_slug}/${r.experiment_id}.json`);
  const rot1 = mkRot(t0 + 1, 1, null, "rotate", 0x11, k1.pk, 0x22, teff, null, kRec.pk, null, null), eRot = mkExp(0x22, teff), ckpt0 = resignRecord(GOLDEN.public_records[3], 0x22, (r) => { delete r.publisher_delegation; r.checkpoint_id = encodeTimestampId(teff + 1); r.created_at = teff + 1; r.experiment_id = eid; r.project_uri = p1.uri; r.project_record_blake3 = recordCanonicalBlake3(p1.rec); r.experiment_uri = eRot.uri; r.experiment_record_blake3 = recordCanonicalBlake3(eRot.rec); }, (r) => `/pub/common-knowledge/v1/checkpoints/${r.project_slug}/${r.experiment_id}/${r.step_bucket}/${r.checkpoint_id}.json`), del1 = mkDel(t0 + 10, 0x11, 0x55, ["ContributionRecord"], t0 + 10, GOLDEN_NOW_US, p1.uri), cDel = resignRecord(contrib, 0x55, (r) => { r.timestamp_id = encodeTimestampId(t0 + 20); r.created_at = t0 + 20; r.experiment_id = eid; r.project_uri = p1.uri; r.experiment_uri = eRot.uri; r.target_uri = ckpt0.uri; r.target_record_blake3 = recordCanonicalBlake3(ckpt0.rec); r.target_bundle_merkle_blake3 = ckpt0.rec.bundle_merkle_blake3; r.ext = { key_delegation_uri: del1.uri }; }, (r) => `/pub/common-knowledge/v1/contributions/${r.project_slug}/${r.experiment_id}/${stepBucket(r.target_step)}/${r.timestamp_id}.json`);
  assert.equal(domain.reduce(st, putEvt(p1, { cursor: 1n, homeserverKey: "hs1" })).action, "indexed_record"); assert.throws(() => domain.reduce(st, putEvt(mkExp(0x33, teff))), /unauthorized ExperimentRecord/); assert.deepEqual([rot1, eRot, ckpt0, cDel, del1].map((x, i) => domain.reduce(st, putEvt(x, { cursor: BigInt(i + 2), homeserverKey: "hs1" })).action), ["indexed_record", "indexed_record", "indexed_record", "pending_parent", "indexed_record"]); assert.equal(st.records.has(cDel.uri), true);
  assert.throws(() => domain.reduce(st, putEvt(resignRecord(GOLDEN.public_records[10], 0x55, (r) => { delete r.publisher_delegation; r.created_at = t0 + 20; r.project_uri = p1.uri; r.project_record_blake3 = recordCanonicalBlake3(p1.rec); r.ext = { key_delegation_uri: del1.uri }; }))), /cannot authorize ReleaseRecord/); assert.throws(() => verifyKeyDelegationRecord(mkDel(t0 + 11, 0x11, 0x55, ["ContributionRecord"], t0 + 11, t0 + 11 + MAX_KEY_DELEGATION_TTL_MICROS + 1, null).rec, null, GOLDEN_NOW_US));
  const revK2 = mkRot(trev, 2, recordCanonicalBlake3(rot1.rec), "revoke", 0x44, k2.pk, null, null, trev, null, null, "key compromised"), eAfterRev = mkExp(0x22, trev, encodeTimestampId(trev));
  assert.equal(domain.reduce(st, putEvt(revK2, { cursor: 7n, homeserverKey: "hs1" })).action, "indexed_record"); assert.deepEqual([eRot.uri, ckpt0.uri, cDel.uri].map((u) => st.records.has(u)), [false, false, false]); assert.throws(() => domain.reduce(st, putEvt(eAfterRev)), /revoked/);
  assert.throws(() => domain.reduce(st, putEvt(del1, { cursor: 6n, homeserverKey: "hs1" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 6n); assert.deepEqual([revK2.uri, eRot.uri, ckpt0.uri, cDel.uri].map((u) => st.records.has(u)), [false, true, true, true]); assert.equal(domain.reduce(st, putEvt(eAfterRev)).action, "indexed_record");
  assert.equal(domain.reduce(st, putEvt(mkRot(t0 + 14, 1, null, "revoke_delegation", 0x33, k3.pk, null, null, t0 + 14, null, del1.rec.delegation_id, "atk"), { cursor: 8n, homeserverKey: "hs1" })).action, "indexed_record"); assert.equal(st.records.has(cDel.uri), true);
  assert.equal(domain.reduce(st, putEvt(mkRot(t0 + 15, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "lost"), { cursor: 9n, homeserverKey: "hs1" })).action, "indexed_record"); assert.equal(st.records.has(cDel.uri), false);
  assert.equal(domain.reduce(st, { type: "DEL", fetchedUri: rot1.uri, path: rot1.path, cursor: 10n, homeserverKey: "hs1", nowUnixUs: GOLDEN_NOW_US }).action, "deleted"); assert.deepEqual([eRot.uri, ckpt0.uri].map((u) => st.records.has(u)), [false, false]);
  const gDsup = buildKeyAuthorityGraph({ rotations: [mkRot(t0 + 12, 1, null, "rotate", 0x55, kDel.pk, 0x66, t0 + 25, null, null, null, null).rec], delegations: [del1.rec], nowUnixUs: GOLDEN_NOW_US }); assert.equal(gDsup.resolveRecordAuthority(cDel.rec, k1.pk).mode, "delegated"); assert.throws(() => gDsup.resolveRecordAuthority(resignRecord(cDel.rec, 0x55, (r) => { r.timestamp_id = encodeTimestampId(t0 + 25); r.created_at = t0 + 25; }, (r) => `/pub/common-knowledge/v1/contributions/${r.project_slug}/${r.experiment_id}/${stepBucket(r.target_step)}/${r.timestamp_id}.json`).rec, k1.pk), /superseded/);
  assert.throws(() => buildKeyAuthorityGraph({ rotations: new Array(4097).fill({}), nowUnixUs: GOLDEN_NOW_US }), /budget/); assert.equal(buildKeyAuthorityGraph({ rotations: [rot1.rec, revK2.rec], preCompromiseAnchors: [recordCanonicalBlake3(eRot.rec)], nowUnixUs: GOLDEN_NOW_US }).resolveRecordAuthority(eRot.rec, k1.pk).mode, "rotated"); assert.throws(() => verifyKeyRotationRecord({ ...rot1.rec, new_key_signature: { ...rot1.rec.new_key_signature, sig: "A".repeat(86) } }, null, GOLDEN_NOW_US)); assert.throws(() => buildKeyAuthorityGraph({ rotations: [{ ...rot1.rec, new_key_signature: { ...rot1.rec.new_key_signature, sig: "A".repeat(86) } }], nowUnixUs: GOLDEN_NOW_US, preverified: new Map([[rot1.rec, "0".repeat(64)]]) }));
  const stR3 = domain.createEmptyState(); for (const [i, rec] of [p1, rot1, eRot, ckpt0, del1, cDel].entries()) domain.reduce(stR3, putEvt(rec, { cursor: BigInt(i + 1), homeserverKey: "hs1" }));
  assert.throws(() => domain.reduce(stR3, putEvt(mkRot(teff, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "retired"), { cursor: 7n, homeserverKey: "hs1" })), /superseded/); assert.throws(() => domain.reduce(stR3, putEvt(mkRot(teff - 1, 1, null, "revoke_delegation", 0x22, k2.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "early"), { cursor: 7n, homeserverKey: "hs1" })), /premature/);
  for (const [rs, brd, anc] of [[[rot1.rec], mkRot(teff, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "retired").rec, []], [[rot1.rec], mkRot(teff - 1, 1, null, "revoke_delegation", 0x22, k2.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "early").rec, []], [[rot1.rec, revK2.rec], mkRot(trev, 1, null, "revoke_delegation", 0x22, k2.pk, null, null, t0 + 15, null, del1.rec.delegation_id, "rev").rec, [recordCanonicalBlake3(cDel.rec)]]]) { const gb = buildKeyAuthorityGraph({ rotations: [...rs, brd], delegations: [del1.rec], preCompromiseAnchors: anc, nowUnixUs: GOLDEN_NOW_US }); assert.throws(() => gb.resolveRecordAuthority(brd, k1.pk)); assert.equal(gb.resolveRecordAuthority(cDel.rec, k1.pk).mode, "delegated"); }
  assert.equal(domain.reduce(stR3, putEvt(mkRot(t0 + 12, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 12, null, del1.rec.delegation_id, "miss", { revoked_delegation_blake3: "0".repeat(64) }), { cursor: 7n, homeserverKey: "hs1" })).action, "indexed_record"); assert.equal(stR3.records.has(cDel.uri), true);
  assert.equal(buildKeyAuthorityGraph({ rotations: [mkRot(t0 + 12, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 12, null, del1.rec.delegation_id, "alias-miss", { revocation_target_blake3: "0".repeat(64) }).rec], delegations: [del1.rec], nowUnixUs: GOLDEN_NOW_US }).resolveRecordAuthority(cDel.rec, k1.pk).mode, "delegated");
  assert.throws(() => buildKeyAuthorityGraph({ rotations: [mkRot(t0 + 12, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 12, null, del1.rec.delegation_id, "alias-hit", { revocation_target_blake3: recordCanonicalBlake3(del1.rec) }).rec], delegations: [del1.rec], nowUnixUs: GOLDEN_NOW_US }).resolveRecordAuthority(cDel.rec, k1.pk), /revoked/);
  assert.equal(domain.reduce(stR3, putEvt(mkRot(t0 + 18, 1, null, "revoke_delegation", 0x11, k1.pk, null, null, t0 + 18, null, del1.rec.delegation_id, "broad"), { cursor: 8n, homeserverKey: "hs1" })).action, "indexed_record"); assert.equal(stR3.records.has(cDel.uri), false);
  const stCh = domain.createEmptyState(), chain = []; let prevB3 = null; for (let i = 0; i < 20; i++) { const r = mkRot(t0 + i + 1, i + 1, prevB3, "rotate", 0x80 + i, keyFromSeed(0x80 + i).pk, 0x81 + i, t0 + 100 + i, null, i === 19 ? kRec.pk : null, null, null); chain.push(r); prevB3 = recordCanonicalBlake3(r.rec); domain.reduce(stCh, putEvt(r, { cursor: BigInt(i + 1), homeserverKey: "hsA" })); }
  const orphRev = mkRot(t0 + 200, 1, null, "revoke", 0x44, keyFromSeed(0x94).pk, null, null, t0 + 200, null, null, "rec"); domain.reduce(stCh, putEvt(orphRev, { cursor: 21n, homeserverKey: "hsA" })); const delCh = domain.reduce(stCh, { type: "DEL", fetchedUri: chain[0].uri, path: chain[0].path, cursor: 22n, homeserverKey: "hsA", nowUnixUs: GOLDEN_NOW_US }); assert.equal(delCh.action, "deleted"); assert.equal(delCh.evictedRecords?.length, 20); assert.equal(stCh.records.size, 0);
  assert.throws(() => domain.reduce(stCh, putEvt(orphRev, { cursor: 21n, homeserverKey: "hsA" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 21n); assert.equal(stCh.records.size, 21);
  const stX = domain.createEmptyState(), pB = resignRecord(proj, 0x22, (r) => { r.created_at = t0 + 5; r.updated_at = t0 + 5; r.project_slug = "hsb-proj"; }, () => "/pub/common-knowledge/v1/projects/hsb-proj.json"), revB = mkRot(t0 + 6, 1, null, "revoke", 0x22, k2.pk, null, null, t0 + 6, null, null, "compromised"), pOther = resignRecord(proj, 0x33, (r) => { r.created_at = t0 + 7; r.updated_at = t0 + 7; r.project_slug = "hsb-other"; }, () => "/pub/common-knowledge/v1/projects/hsb-other.json");
  domain.reduce(stX, putEvt(pB, { cursor: 1n, homeserverKey: "hsB" })); assert.deepEqual(domain.reduce(stX, putEvt(revB, { cursor: 1n, homeserverKey: "hsA" })).evictedRecords, [pB.uri]); assert.equal(stX.records.has(pB.uri), false);
  domain.reduce(stX, putEvt(pOther, { cursor: 2n, homeserverKey: "hsB" })); assert.throws(() => domain.reduce(stX, putEvt(pB, { cursor: 1n, homeserverKey: "hsB" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 1n); assert.equal(stX.records.has(pB.uri), false);
  assert.throws(() => domain.reduce(stX, putEvt(revB, { cursor: 0n, homeserverKey: "hsA" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 0n); assert.equal(stX.records.has(pB.uri), true);
  domain.reduce(stX, putEvt(revB, { cursor: 1n, homeserverKey: "hsA" })); domain.reduce(stX, { type: "DEL", fetchedUri: pB.uri, path: pB.path, cursor: 2n, homeserverKey: "hsB", nowUnixUs: GOLDEN_NOW_US }); assert.throws(() => domain.reduce(stX, putEvt(revB, { cursor: 0n, homeserverKey: "hsA" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 0n); assert.equal(stX.records.has(pB.uri), false);
  const stK2 = domain.createEmptyState(), revK1 = mkRot(trev, 1, null, "revoke", 0x11, k1.pk, null, null, trev, null, null, "k1-comp"), pK2a = resignRecord(proj, 0x22, (r) => { r.created_at = teff; r.updated_at = teff; r.project_slug = "k2-a"; }, () => "/pub/common-knowledge/v1/projects/k2-a.json"), pK2b = resignRecord(proj, 0x22, (r) => { r.created_at = teff + 5; r.updated_at = teff + 5; r.project_slug = "k2-b"; }, () => "/pub/common-knowledge/v1/projects/k2-b.json");
  assert.deepEqual([rot1, pK2a, revK1].map((x, i) => domain.reduce(stK2, putEvt(x, { cursor: BigInt(i + 1), homeserverKey: "hs1" })).action), ["indexed_record", "indexed_record", "indexed_record"]); assert.deepEqual([rot1.uri, pK2a.uri, revK1.uri].map((u) => stK2.records.has(u)), [false, false, true]);
  assert.throws(() => domain.reduce(stK2, putEvt(pK2b)), /revoked/); domain.restoreState(stK2, domain.snapshotState(stK2)); assert.throws(() => domain.reduce(stK2, putEvt(pK2b)), /revoked/);
  assert.throws(() => domain.reduce(stK2, putEvt(pK2a, { cursor: 2n, homeserverKey: "hs1" })), (e) => e.code === "CURSOR_ROLLBACK" && e.restoredCursor === 2n); assert.deepEqual([rot1.uri, pK2a.uri, revK1.uri].map((u) => stK2.records.has(u)), [true, true, false]); assert.equal(domain.reduce(stK2, putEvt(pK2b)).action, "indexed_record");
});
test("C6-2: DatasetManifest v1.1 dataset_role, eval_oracle_suite, and Perspective AST filter", () => {
  const ds = GOLDEN.public_records.find((r) => r.schema_version === "common-knowledge.dataset.v1"), domain = createCommonKnowledgeDomain(), st = domain.createEmptyState(), suite = { suite_id: "coding-bench-v1", task_count: 50, oracle_manifest_sha256: "a".repeat(64), oracle_manifest_blake3: "b".repeat(64), sealed_pool_digest_sha256: "c".repeat(64), allow_network: false };
  const mkDs = (seed, slug, mut) => resignRecord(ds, seed, (r, pk) => { r.project_slug = slug; mut(r); r.shards_merkle_blake3 = computeBundleMerkleBlake3(r.shards); r.dataset_id = computeDatasetId(pk, slug, r.shards_merkle_blake3); r.dataset_urn = computeDatasetUrn(pk, slug, r.dataset_id); }, (r) => `/pub/common-knowledge/v1/datasets/${r.project_slug}/${r.dataset_id}.json`);
  const dOra = mkDs(0x11, "ora-proj", (r) => { r.dataset_role = "eval_oracle_suite"; r.eval_oracle_suite = suite; }), dDoc = mkDs(0x11, "doc-proj", (r) => { r.dataset_role = "documentation_bundle"; r.shards = [{ ...r.shards[0], relative_path: "docs/readme.md" }]; r.total_shards = 1; }), dDef = mkDs(0x11, "def-proj", () => {});
  for (const d of [dOra, dDoc, dDef]) assert.equal(domain.reduce(st, putEvt(d)).action, "indexed_record");
  assert.throws(() => domain.reduce(st, putEvt(mkDs(0x11, "bad-net", (r) => { r.dataset_role = "eval_oracle_suite"; r.eval_oracle_suite = { ...suite, allow_network: true }; })))); assert.throws(() => domain.reduce(st, putEvt(mkDs(0x11, "bad-doc", (r) => { r.dataset_role = "documentation_bundle"; r.shards = [{ ...r.shards[0], relative_path: "shards/s0.tok16" }]; }))));
  assert.deepEqual(queryDiscoveryState(st, { ast: { kind: "perspective_ast_v1", collection: "datasets", filters: [{ field: "dataset_role", op: "eq", value: "eval_oracle_suite" }], limit: 10 } }).records.map((e) => e.uri), [dOra.uri]); assert.deepEqual(new Set(queryDiscoveryState(st, { ast: { kind: "perspective_ast_v1", collection: "datasets", filters: [{ field: "dataset_role", op: "in", value: ["eval_oracle_suite", "documentation_bundle"] }], limit: 10 } }).records.map((e) => e.uri)), new Set([dOra.uri, dDoc.uri]));
});

test("SPDX evalCandidates right-nested AND of 7-way OR completes in bounded time (< 2000 ms)", async () => {
  const spdxMod = await import("../src/spdx.mjs");
  const chunk = "(MIT OR Apache-2.0 OR BSD-2-Clause OR BSD-3-Clause OR 0BSD OR CC0-1.0 OR Unlicense)";
  let expr = chunk;
  for (let i = 0; i < 13; i += 1) expr = `(${chunk} AND ${expr})`;
  const t0 = performance.now();
  const chosen = spdxMod.evaluateSpdx(expr, "third_party_code");
  const strictRes = spdxMod.evaluateSpdxNoDeniedLeaves(expr, "third_party_code");
  const elapsedMs = performance.now() - t0;
  assert.ok(typeof chosen === "string" && chosen.includes("MIT"));
  assert.equal(strictRes.chosen, chosen);
  assert.ok(elapsedMs < 2000, `right-nested SPDX DoS regression: took ${elapsedMs.toFixed(1)} ms (expected < 2000 ms)`);
});

test("Strict all-leaf / WITH-pair / category SPDX enforcement across evaluateSpdxNoDeniedLeaves, evaluateCatalogLicense, and GGUF", async () => {
  const spdxMod = await import("../src/spdx.mjs");
  const valMod = await import("../src/validators.mjs");

  // Positive Ring 2A cases (including MIT-0, BSD-1-Clause, and LLVM-exception).
  assert.equal(spdxMod.evaluateSpdxNoDeniedLeaves("CC0-1.0 OR MIT-0 OR Apache-2.0", "third_party_code").leaves.has("MIT-0"), true);
  assert.equal(spdxMod.evaluateSpdxNoDeniedLeaves("MIT OR Apache-2.0 OR BSD-1-Clause", "third_party_code").leaves.has("BSD-1-Clause"), true);
  assert.equal(spdxMod.evaluateSpdxNoDeniedLeaves("CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception", "third_party_code").chosen, "CC0-1.0");
  assert.equal(spdxMod.evaluateCatalogLicense("CC0-1.0"), "CC0-1.0");
  assert.equal(spdxMod.evaluateCatalogLicense("Apache-2.0"), "Apache-2.0");

  // Ring 1 & Ring 2 strict all-leaf rejections.
  for (const [badExpr, cat] of [
    ["CC0-1.0 OR Apache-2.0", "first_party"],
    ["Unlicense OR Apache-2.0", "first_party"],
    ["Apache-2.0 OR Apache-2.0 WITH LicenseRef-Evil", "first_party"],
    ["Apache-2.0 WITH LLVM-exception", "first_party"],
    ["MIT OR GPL-3.0-only", "third_party_code"],
    ["MIT OR MPL-2.0", "third_party_code"],
    ["MIT OR CC-BY-4.0", "third_party_code"],
    ["MIT OR DocumentRef-Evil", "third_party_code"],
    ["MIT OR Apache-2.0+", "third_party_code"],
    ["MIT OR Apache-2.0 WITH LicenseRef-Evil", "third_party_code"],
    ["MIT OR Apache-2.0 WITH GPL-3.0-only", "third_party_code"],
    ["MIT OR CC0-1.0 WITH LLVM-exception", "third_party_code"],
    ["CC0-1.0 OR AGPL-3.0-only", "third_party_code"],
  ]) {
    assert.throws(() => spdxMod.evaluateSpdxNoDeniedLeaves(badExpr, cat), `must reject ${badExpr} in ${cat}`);
  }

  // Minimal GGUF v3 header builder + evaluateCatalogLicense strict rejections.
  const mkGguf = (lic) => {
    const parts = [];
    const pushU32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v, 0); parts.push(b); };
    const pushU64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); parts.push(b); };
    const pushStr = (s) => { const sb = Buffer.from(s, "utf8"); pushU64(sb.length); parts.push(sb); };
    parts.push(Buffer.from("GGUF", "ascii"));
    pushU32(3); pushU64(0); pushU64(3);
    pushStr("general.architecture"); pushU32(8); pushStr("qwen3");
    pushStr("general.file_type"); pushU32(4); pushU32(0);
    pushStr("general.license"); pushU32(8); pushStr(lic);
    const hdr = Buffer.concat(parts);
    const pad = (32 - (hdr.length % 32)) % 32;
    return Buffer.concat([hdr, Buffer.alloc(pad)]);
  };

  assert.equal(valMod.validateGgufBytes(mkGguf("Apache-2.0")).version, 3);
  for (const badLic of [
    "MIT OR GPL-3.0-only",
    "MIT OR MPL-2.0",
    "MIT OR Apache-2.0 WITH LicenseRef-Evil",
    "MIT OR Apache-2.0 WITH GPL-3.0-only",
    "MIT OR DocumentRef-Evil",
    "MIT OR Apache-2.0+",
    "CC0-1.0 OR AGPL-3.0-only",
    "MIT OR ISC",
  ]) {
    assert.throws(() => spdxMod.evaluateCatalogLicense(badLic), `evaluateCatalogLicense must reject ${badLic}`);
    assert.throws(() => valMod.validateGgufBytes(mkGguf(badLic)), `validateGgufBytes must reject ${badLic}`);
  }
});
