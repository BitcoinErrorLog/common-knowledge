// SPDX-License-Identifier: Apache-2.0
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { blake3Hex, canonicalizeJcs, createCommonKnowledgeDomain, dayBucket, decodeCanonicalEd25519Sig, ed25519VerifyStrict, evaluateSpdx, parseCanonicalStoragePath, recordCanonicalBlake3, stepBucket, validateRecordArtifacts, validateRecordSchema, validateRecordSpdx, verifyFetchedPublicRecord, verifyPublisherAuthorization, z32Decode } from "../src/index.mjs";
import { MAX_SOURCE_FILE_BYTES, validateGgufBytes, validateJinjaTemplateBytes, validateSafetensorsBytes, validateTok16Bytes } from "../src/validators.mjs";
const PACK_PATH = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../tests/conformance/v1_conformance_pack.json");
const RECORD_SIG_DOMAIN = Buffer.from("common-knowledge-record-v1\0", "utf8");
const loadPack = () => JSON.parse(fs.readFileSync(PACK_PATH, "utf8"));
test("shared conformance pack: all 8 v1 positive records match JCS, Ed25519, schema, paths, and SPDX", () => {
  const pack = loadPack(), nowUs = pack.now_unix_us, byKind = new Map();
  assert.equal(pack.positive_records.length, 8);
  for (const e of pack.positive_records) {
    const rec = e.record, uri = `pubky://${e.author_pubkey}${e.canonical_path}`, raw = Buffer.from(JSON.stringify(rec), "utf8");
    byKind.set(e.kind, rec); parseCanonicalStoragePath(e.canonical_path); validateRecordSchema(rec); validateRecordSpdx(rec); validateRecordArtifacts(rec);
    const body = { ...rec }; delete body.signature;
    const jcs = canonicalizeJcs(body), pre = Buffer.concat([RECORD_SIG_DOMAIN, Buffer.from(e.canonical_path, "utf8"), Buffer.from([0]), jcs]);
    assert.equal(blake3Hex(jcs), e.expected_payload_blake3, e.id);
    assert.equal(crypto.createHash("sha256").update(pre).digest("hex"), e.expected_preimage_sha256, e.id);
    assert.equal(verifyFetchedPublicRecord(raw, uri, nowUs).recordBlake3, e.expected_record_blake3);
    assert.equal(recordCanonicalBlake3(rec), e.expected_record_blake3);
    ed25519VerifyStrict(z32Decode(e.author_pubkey), decodeCanonicalEd25519Sig(rec.signature.sig), pre);
  }
  for (const k of ["project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork"]) assert.ok(byKind.has(k));
  for (const k of ["checkpoint", "release"]) verifyPublisherAuthorization(byKind.get(k), { project: byKind.get("project"), experiment: byKind.get("experiment"), nowUnixUs: nowUs });
});
test("shared conformance pack: path buckets and permissive SPDX matrix", () => {
  const pack = loadPack();
  for (const sb of pack.path_bucket_vectors.step_buckets) assert.equal(stepBucket(sb.step), sb.expected);
  for (const db of pack.path_bucket_vectors.day_buckets) assert.equal(dayBucket(db.unix_us), db.expected);
  for (const v of pack.spdx_vectors.valid) evaluateSpdx(v.expr, v.category, v.provenance ?? null);
  for (const v of pack.spdx_vectors.invalid) assert.throws(() => evaluateSpdx(v.expr, v.category, null), v.id);
});
test("shared conformance pack: adversarial records and binary artifacts fail closed identically", () => {
  const pack = loadPack(), nowUs = pack.now_unix_us, pe = pack.positive_records.find((e) => e.kind === "project"), posProj = pe.record, posUri = `pubky://${posProj.author_pubkey}${pe.canonical_path}`;
  for (const v of pack.adversarial_record_vectors) {
    const rec = v.record, uri = `pubky://${rec.author_pubkey}${v.canonical_path}`, raw = Buffer.from(JSON.stringify(rec), "utf8");
    if (v.failure_class === "signature_preimage_path_mismatch") assert.throws(() => verifyFetchedPublicRecord(raw, uri, nowUs), v.id);
    else if (v.failure_class === "ed25519_non_canonical_s" || v.failure_class === "ed25519_small_order_point") {
      const body = { ...rec }; delete body.signature;
      const pre = Buffer.concat([RECORD_SIG_DOMAIN, Buffer.from(v.canonical_path, "utf8"), Buffer.from([0]), canonicalizeJcs(body)]);
      assert.throws(() => ed25519VerifyStrict(z32Decode(rec.author_pubkey), decodeCanonicalEd25519Sig(rec.signature.sig), pre), v.id);
      assert.throws(() => verifyFetchedPublicRecord(raw, uri, nowUs), v.id);
    } else if (v.failure_class === "ol9_forbidden_spdx" || v.failure_class === "attestation_semantics") assert.throws(() => validateRecordSpdx(rec), v.id);
    else if (v.failure_class === "schema_invalid") assert.throws(() => validateRecordSchema(rec), v.id);
    else if (v.failure_class === "publisher_authorization_mismatch") {
      assert.notEqual(rec.author_pubkey, posProj.author_pubkey);
      assert.throws(() => verifyPublisherAuthorization(v.parent_context.bound_checkpoint, { project: posProj, experiment: rec, nowUnixUs: nowUs }), v.id);
      const dom = createCommonKnowledgeDomain(), st = dom.createEmptyState();
      assert.equal(dom.reduce(st, { type: "PUT", fetchedUri: posUri, path: pe.canonical_path, rawBytes: Buffer.from(JSON.stringify(posProj), "utf8"), nowUnixUs: nowUs }).accepted, true);
      let rej = false; try { rej = dom.reduce(st, { type: "PUT", fetchedUri: uri, path: v.canonical_path, rawBytes: raw, nowUnixUs: nowUs }).accepted === false; } catch { rej = true; }
      assert.equal(rej, true, v.id);
    } else if (v.failure_class === "banned_artifact_extension") assert.throws(() => validateRecordArtifacts(rec), v.id);
    else assert.fail(`unhandled ${v.failure_class}`);
  }
  for (const bv of pack.binary_artifact_vectors) {
    const raw = Buffer.from(bv.payload_b64, "base64");
    const run = () => bv.format === "safetensors" ? validateSafetensorsBytes(raw) : bv.format === "gguf" ? validateGgufBytes(raw, { requireV3: true, pureTrainingProfile: false }) : bv.format === "tok16" ? validateTok16Bytes(raw, bv.vocab_size) : bv.format === "jinja" ? validateJinjaTemplateBytes(raw) : assert.fail(bv.format);
    if (bv.expect_valid) assert.doesNotThrow(run, bv.id); else assert.throws(run, bv.id);
  }
  assert.throws(() => validateJinjaTemplateBytes(Buffer.alloc(MAX_SOURCE_FILE_BYTES + 1, 0x61)), "oversized_jinja");
  const mkSt = (h, body) => { const hb = Buffer.from(h, "utf8"), lb = Buffer.alloc(8); lb.writeBigUInt64LE(BigInt(hb.length), 0); return Buffer.concat([lb, hb, body]); };
  for (const h of ['{"w":{"dtype":"U8","shape":[1.0],"data_offsets":[0,1]}}', '{"w":{"dtype":"U8","shape":[1],"data_offsets":[0.0,1.0]}}', '{"w":{"dtype":"U8","shape":[1e0],"data_offsets":[0,1]}}', '{"w":{"dtype":"U8","shape":[0,9007199254740993],"data_offsets":[0,0]}}']) assert.throws(() => validateSafetensorsBytes(mkSt(h, Buffer.from([1]))), h);
  assert.doesNotThrow(() => validateSafetensorsBytes(mkSt('{"__metadata__":{"lr":"1.0e-4"},"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}', Buffer.from([7]))));
});
