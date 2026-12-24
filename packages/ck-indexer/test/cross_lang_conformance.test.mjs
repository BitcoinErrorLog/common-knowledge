// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  blake3Hex, canonicalizeJcs, createCommonKnowledgeDomain, dayBucket, decodeCanonicalEd25519Sig,
  ed25519VerifyStrict, evaluateSpdx, parseCanonicalStoragePath, parseStrictIJson, recordCanonicalBlake3,
  stepBucket, validateRecordArtifacts, validateRecordSchema, validateRecordSpdx,
  verifyFetchedPublicRecord, verifyPublisherAuthorization, z32Decode,
} from "../src/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PACK_PATH = path.resolve(__dirname, "../../../tests/conformance/v1_conformance_pack.json");
const RECORD_SIG_DOMAIN = Buffer.from("common-knowledge-record-v1\0", "utf8");
const BINARY_PICKLE_MAGICS = [0x02, 0x03, 0x04, 0x05].map((v) => Buffer.from([0x80, v]));
const loadPack = () => JSON.parse(fs.readFileSync(PACK_PATH, "utf8"));

function hasPickleMagicOrAscii(buf) {
  if (BINARY_PICKLE_MAGICS.some((m) => buf.length >= m.length && buf.subarray(0, m.length).equals(m))) return true;
  return /^(?:[ci][A-Za-z0-9_.]+\n[A-Za-z0-9_.]+\n)/.test(buf.subarray(0, Math.min(buf.length, 256)).toString("latin1"));
}

function validateSafetensorsHeaderNode(buf) {
  if (hasPickleMagicOrAscii(buf) || buf.length < 10) throw new Error("invalid safetensors / pickle smuggling");
  const headerLen = Number(buf.readBigUInt64LE(0));
  if (!Number.isSafeInteger(headerLen) || headerLen < 2 || 8 + headerLen > buf.length) throw new Error("header_len out of bounds");
  const header = parseStrictIJson(buf.subarray(8, 8 + headerLen));
  if (!header || typeof header !== "object" || Array.isArray(header)) throw new Error("header must be object");
  if ("__metadata__" in header) {
    const meta = header.__metadata__;
    if (!meta || typeof meta !== "object" || Array.isArray(meta)) throw new Error("__metadata__ must be flat string map");
    for (const [k, v] of Object.entries(meta)) {
      if (typeof k !== "string" || typeof v !== "string") throw new Error("__metadata__ non-string value rejected");
    }
  }
}

function validateGgufLicenseNode(buf) {
  if (hasPickleMagicOrAscii(buf) || buf.length < 24 || buf.subarray(0, 4).toString("ascii") !== "GGUF") throw new Error("invalid GGUF");
  if (buf.readUInt32LE(4) !== 3) throw new Error("GGUF v3 required");
  const kvCount = Number(buf.readBigUInt64LE(16));
  let off = 24;
  const readStr = () => { const n = Number(buf.readBigUInt64LE(off)); off += 8; const s = buf.subarray(off, off + n).toString("utf8"); off += n; return s; };
  for (let i = 0; i < kvCount; i += 1) {
    const k = readStr(), vt = buf.readUInt32LE(off);
    off += 4;
    if (vt === 8) { const val = readStr(); if (k === "general.license") evaluateSpdx(val, "dataset_and_base_weights", null); }
    else if (vt === 4) off += 4;
    else if (vt === 10) off += 8;
    else throw new Error(`unsupported test GGUF KV type ${vt}`);
  }
}

function validateTok16Node(buf, vocabSize) {
  if (hasPickleMagicOrAscii(buf) || buf.length === 0 || buf.length % 2 !== 0) throw new Error("invalid .tok16");
  for (let i = 0; i < buf.length; i += 2) if (buf.readUInt16LE(i) >= vocabSize) throw new Error(".tok16 token >= vocab");
}

test("shared conformance pack: all 8 v1 positive records match JCS, Ed25519, schema, paths, and SPDX", () => {
  const pack = loadPack(), nowUs = pack.now_unix_us;
  assert.equal(pack.positive_records.length, 8);
  const byKind = new Map();
  for (const entry of pack.positive_records) {
    const rec = entry.record, uri = `pubky://${entry.author_pubkey}${entry.canonical_path}`;
    const rawBytes = Buffer.from(JSON.stringify(rec), "utf8");
    byKind.set(entry.kind, rec);
    parseCanonicalStoragePath(entry.canonical_path);
    validateRecordSchema(rec);
    validateRecordSpdx(rec);
    validateRecordArtifacts(rec);

    const body = { ...rec }; delete body.signature;
    const jcsBytes = canonicalizeJcs(body);
    assert.equal(blake3Hex(jcsBytes), entry.expected_payload_blake3, `${entry.id} payload_blake3`);
    const preimage = Buffer.concat([RECORD_SIG_DOMAIN, Buffer.from(entry.canonical_path, "utf8"), Buffer.from([0]), jcsBytes]);
    assert.equal(crypto.createHash("sha256").update(preimage).digest("hex"), entry.expected_preimage_sha256, `${entry.id} preimage sha256`);
    assert.equal(verifyFetchedPublicRecord(rawBytes, uri, nowUs).recordBlake3, entry.expected_record_blake3);
    assert.equal(recordCanonicalBlake3(rec), entry.expected_record_blake3);
    ed25519VerifyStrict(z32Decode(entry.author_pubkey), decodeCanonicalEd25519Sig(rec.signature.sig), preimage);
  }
  for (const req of ["project", "experiment", "dataset", "contribution", "checkpoint", "attestation", "release", "fork"]) assert.ok(byKind.has(req));
  verifyPublisherAuthorization(byKind.get("checkpoint"), { project: byKind.get("project"), experiment: byKind.get("experiment"), nowUnixUs: nowUs });
  verifyPublisherAuthorization(byKind.get("release"), { project: byKind.get("project"), experiment: byKind.get("experiment"), nowUnixUs: nowUs });
});

test("shared conformance pack: path buckets and OL9 SPDX matrix", () => {
  const pack = loadPack();
  for (const sb of pack.path_bucket_vectors.step_buckets) assert.equal(stepBucket(sb.step), sb.expected);
  for (const db of pack.path_bucket_vectors.day_buckets) assert.equal(dayBucket(db.unix_us), db.expected);
  for (const v of pack.spdx_vectors.valid) evaluateSpdx(v.expr, v.category, v.provenance ?? null);
  for (const v of pack.spdx_vectors.invalid) assert.throws(() => evaluateSpdx(v.expr, v.category, null), `${v.id} must fail`);
});

test("shared conformance pack: adversarial records and binary artifacts fail closed identically", () => {
  const pack = loadPack(), nowUs = pack.now_unix_us;
  const posProjectEntry = pack.positive_records.find((e) => e.kind === "project");
  const posProject = posProjectEntry.record;
  const posProjectUri = `pubky://${posProject.author_pubkey}${posProjectEntry.canonical_path}`;

  for (const v of pack.adversarial_record_vectors) {
    const rec = v.record, uri = `pubky://${rec.author_pubkey}${v.canonical_path}`;
    const rawBytes = Buffer.from(JSON.stringify(rec), "utf8");
    if (v.failure_class === "signature_preimage_path_mismatch") {
      assert.throws(() => verifyFetchedPublicRecord(rawBytes, uri, nowUs), v.id);
    } else if (v.failure_class === "ed25519_non_canonical_s" || v.failure_class === "ed25519_small_order_point") {
      const body = { ...rec }; delete body.signature;
      const pre = Buffer.concat([RECORD_SIG_DOMAIN, Buffer.from(v.canonical_path, "utf8"), Buffer.from([0]), canonicalizeJcs(body)]);
      assert.throws(() => ed25519VerifyStrict(z32Decode(rec.author_pubkey), decodeCanonicalEd25519Sig(rec.signature.sig), pre), v.id);
      assert.throws(() => verifyFetchedPublicRecord(rawBytes, uri, nowUs), v.id);
    } else if (v.failure_class === "ol9_forbidden_spdx") {
      assert.throws(() => validateRecordSpdx(rec), v.id);
    } else if (v.failure_class === "publisher_authorization_mismatch") {
      assert.notEqual(rec.author_pubkey, posProject.author_pubkey);
      assert.throws(() => verifyPublisherAuthorization(v.parent_context.bound_checkpoint, { project: posProject, experiment: rec, nowUnixUs: nowUs }), `${v.id} validator`);
      const domain = createCommonKnowledgeDomain(), state = domain.createEmptyState();
      assert.equal(domain.reduce(state, { type: "PUT", fetchedUri: posProjectUri, path: posProjectEntry.canonical_path, rawBytes: Buffer.from(JSON.stringify(posProject), "utf8"), nowUnixUs: nowUs }).accepted, true);
      let rejected = false;
      try { rejected = domain.reduce(state, { type: "PUT", fetchedUri: uri, path: v.canonical_path, rawBytes, nowUnixUs: nowUs }).accepted === false; } catch { rejected = true; }
      assert.equal(rejected, true, `${v.id} indexer must reject author mismatch`);
    } else if (v.failure_class === "banned_artifact_extension") {
      assert.throws(() => validateRecordArtifacts(rec), v.id);
    } else {
      assert.fail(`unhandled failure_class ${v.failure_class}`);
    }
  }

  for (const bv of pack.binary_artifact_vectors) {
    const raw = Buffer.from(bv.payload_b64, "base64");
    const run = () => {
      if (bv.format === "safetensors") validateSafetensorsHeaderNode(raw);
      else if (bv.format === "gguf") validateGgufLicenseNode(raw);
      else if (bv.format === "tok16") validateTok16Node(raw, bv.vocab_size);
      else throw new Error(`unknown format ${bv.format}`);
    };
    if (bv.expect_valid) assert.doesNotThrow(run, bv.id);
    else assert.throws(run, bv.id);
  }
});
