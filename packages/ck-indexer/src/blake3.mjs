// SPDX-License-Identifier: Apache-2.0
// Clean-room Apache-2.0 BLAKE3 256-bit (32-byte) hash function matching BLAKE3 spec & Pubky ETags.

const IV = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
const MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const CHUNK_START = 1, CHUNK_END = 2, PARENT = 4, ROOT = 8, BLOCK_LEN = 64, CHUNK_LEN = 1024;
const rotr32 = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;

function g(s, a, b, c, d, mx, my) {
  s[a] = (s[a] + s[b] + mx) >>> 0; s[d] = rotr32(s[d] ^ s[a], 16);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotr32(s[b] ^ s[c], 12);
  s[a] = (s[a] + s[b] + my) >>> 0; s[d] = rotr32(s[d] ^ s[a], 8);
  s[c] = (s[c] + s[d]) >>> 0; s[b] = rotr32(s[b] ^ s[c], 7);
}

function round(s, m) {
  g(s, 0, 4, 8, 12, m[0], m[1]); g(s, 1, 5, 9, 13, m[2], m[3]);
  g(s, 2, 6, 10, 14, m[4], m[5]); g(s, 3, 7, 11, 15, m[6], m[7]);
  g(s, 0, 5, 10, 15, m[8], m[9]); g(s, 1, 6, 11, 12, m[10], m[11]);
  g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15]);
}

function compress(cv, blockWords, counter, blockLen, flags) {
  const s = new Uint32Array([
    cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
    IV[0], IV[1], IV[2], IV[3], counter >>> 0, Math.floor(counter / 0x100000000) >>> 0, blockLen >>> 0, flags >>> 0,
  ]);
  const m = new Uint32Array(blockWords), next = new Uint32Array(16);
  for (let r = 0; r < 7; r++) {
    round(s, m);
    if (r < 6) { for (let i = 0; i < 16; i++) next[i] = m[MSG_PERM[i]]; m.set(next); }
  }
  for (let i = 0; i < 8; i++) { s[i] = (s[i] ^ s[i + 8]) >>> 0; s[i + 8] = (s[i + 8] ^ cv[i]) >>> 0; }
  return s;
}

function readWords(buf, off, len) {
  const out = new Uint32Array(16), padded = new Uint8Array(64);
  padded.set(buf.subarray(off, off + len));
  const dv = new DataView(padded.buffer);
  for (let i = 0; i < 16; i++) out[i] = dv.getUint32(i * 4, true);
  return out;
}

function parentOutput(leftCv, rightCv) {
  const words = new Uint32Array(16);
  words.set(leftCv, 0); words.set(rightCv, 8);
  return { cv: IV, words, counter: 0, blockLen: BLOCK_LEN, flags: PARENT };
}

const outputCv = (o) => compress(o.cv, o.words, o.counter, o.blockLen, o.flags).subarray(0, 8);

function outputRootBytes(o) {
  const words = compress(o.cv, o.words, 0, o.blockLen, o.flags | ROOT);
  const res = new Uint8Array(32), dv = new DataView(res.buffer);
  for (let i = 0; i < 8; i++) dv.setUint32(i * 4, words[i], true);
  return res;
}

function chunkOutput(input, start, len, chunkCounter) {
  let cv = new Uint32Array(IV), pos = 0, blocks = 0;
  while (len - pos > BLOCK_LEN) {
    cv = compress(cv, readWords(input, start + pos, BLOCK_LEN), chunkCounter, BLOCK_LEN, blocks === 0 ? CHUNK_START : 0).subarray(0, 8);
    pos += BLOCK_LEN; blocks++;
  }
  const rem = len - pos;
  return { cv, words: readWords(input, start + pos, rem), counter: chunkCounter, blockLen: rem, flags: (blocks === 0 ? CHUNK_START : 0) | CHUNK_END };
}

export function blake3(input) {
  const data = typeof input === "string" ? new TextEncoder().encode(input) : new Uint8Array(input);
  if (data.length <= CHUNK_LEN) return outputRootBytes(chunkOutput(data, 0, data.length, 0));
  const cvStack = [];
  let offset = 0, chunkIndex = 0;
  while (data.length - offset > CHUNK_LEN) {
    let cv = outputCv(chunkOutput(data, offset, CHUNK_LEN, chunkIndex));
    offset += CHUNK_LEN; chunkIndex++;
    for (let total = chunkIndex; (total & 1) === 0; total >>>= 1) cv = outputCv(parentOutput(cvStack.pop(), cv));
    cvStack.push(cv);
  }
  let out = chunkOutput(data, offset, data.length - offset, chunkIndex);
  while (cvStack.length > 0) out = parentOutput(cvStack.pop(), outputCv(out));
  return outputRootBytes(out);
}

export const blake3Hex = (input) => Buffer.from(blake3(input)).toString("hex");
export const blake3Base64 = (input) => Buffer.from(blake3(input)).toString("base64");
