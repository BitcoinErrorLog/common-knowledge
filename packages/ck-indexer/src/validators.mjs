// SPDX-License-Identifier: Apache-2.0
// Production zero-pickle structural validators for safetensors, GGUF, and .tok16 (parity with Python & Rust ck-core).
import { parseStrictIJson } from "./crypto.mjs";
import { evaluateSpdxNoDeniedLeaves } from "./spdx.mjs";

export const SAFETENSORS_HEADER_HARD_CAP = 67_108_864;
export const MAX_GGUF_METADATA_BYTES = 67_108_864;
export const MAX_SOURCE_FILE_BYTES = 1_048_576;
const MAX_TENSOR_NUMEL = 1n << 62n, UTF8_STRICT = new TextDecoder("utf-8", { fatal: true });
export class ArtifactValidationError extends Error { constructor(m) { super(m); this.name = "ArtifactValidationError"; } }
const fail = (m) => { throw new ArtifactValidationError(m); };
const ensure = (c, m) => { if (!c) fail(m); };
const toBytes = (x) => (x instanceof Uint8Array ? x : ArrayBuffer.isView(x) ? new Uint8Array(x.buffer, x.byteOffset, x.byteLength) : x instanceof ArrayBuffer ? new Uint8Array(x) : fail("binary input required"));

const BANNED_PREFIXES = [
  [[0x50,0x4b,0x03,0x04],"ZIP"],[[0x50,0x4b,0x05,0x06],"ZIP-empty"],[[0x50,0x4b,0x07,0x08],"ZIP-spanned"],
  [[0x80,0x02],"p2"],[[0x80,0x03],"p3"],[[0x80,0x04],"p4"],[[0x80,0x05],"p5"],[[0x28,0x64,0x70,0x30],"p0"],
  [[0x63,0x63,0x6f,0x70,0x79,0x5f,0x72,0x65,0x67],"copy_reg"],[[0x63,0x70,0x6f,0x73,0x69,0x78],"posix"],[[0x63,0x6f,0x73,0x0a],"os"],[[0x63,0x6e,0x74,0x0a],"nt"],
  [[0x7f,0x45,0x4c,0x46],"ELF"],[[0xfe,0xed,0xfa,0xce],"MachO"],[[0xce,0xfa,0xed,0xfe],"MachO"],[[0xfe,0xed,0xfa,0xcf],"MachO64"],
  [[0xcf,0xfa,0xed,0xfe],"MachO64"],[[0xca,0xfe,0xba,0xbe],"MachO-fat"],[[0x4d,0x5a],"PE"],[[0x00,0x61,0x73,0x6d],"WASM"],[[0x1f,0x8b],"GZIP"],[[0x28,0xb5,0x2f,0xfd],"ZSTD"],
];
const ZERO_ARG = new Set([..."()012NQR]abdelostu}"].map((c) => c.charCodeAt(0)).concat([0x81,0x85,0x86,0x87,0x88,0x89,0x8f,0x90,0x91,0x92,0x94,0x97,0x98]));
const NL_OPS = new Set([..."ILFgpP"].map((c) => c.charCodeAt(0))), ONE_ARG = new Set([0x4b,0x68,0x71,0x80]), FOUR_ARG = new Set([0x4a,0x6a,0x72]);
const isIdent = (b, s, e) => e > s && ((b[s]>=65&&b[s]<=90)||(b[s]>=97&&b[s]<=122)||b[s]===95) && (() => { for (let i=s;i<e;i++){const c=b[i];if(!((c>=65&&c<=90)||(c>=97&&c<=122)||(c>=48&&c<=57)||c===95||c===46))return false;} return true; })();

function isExecutableAsciiPickle(data) {
  const lim = Math.min(data.length, 65_536), dv = new DataView(data.buffer, data.byteOffset, lim);
  let pos = 0, ops = 0, sp = 0, ex = false;
  const rnl = () => { const i = data.indexOf(0x0a, pos); if (i < 0 || i >= lim) return null; const r = [pos, i]; pos = i + 1; return r; };
  const sn = (n) => (n >= 0 && pos + n <= lim ? ((pos += n), true) : false);
  const slp = (w, sg) => { if (pos + w > lim) return false; const n = w===1 ? data[pos] : w===4 ? (sg ? dv.getInt32(pos, true) : dv.getUint32(pos, true)) : (() => { const bn = dv.getBigUint64(pos, true); return bn > 65_536n ? -1 : Number(bn); })(); return n >= 0 && sn(w + n); };
  while (pos < lim) {
    if (++ops > 512) return true;
    const op = data[pos++];
    if (op === 0x2e) return ex;
    if (op === 0x63 || op === 0x69) { const m = rnl(), n = m ? rnl() : null; if (!m || !n) return false; if (isIdent(data, m[0], m[1]) && isIdent(data, n[0], n[1])) ex = true; }
    else if (op === 0x93) { if (sp >= 2) ex = true; }
    else if (op >= 0x82 && op <= 0x84) { if (!sn(1 << (op - 0x82))) return false; ex = true; }
    else if (op === 0x53 || op === 0x56) { if (!rnl()) return false; sp++; }
    else if (op === 0x55 || op === 0x8c) { if (!slp(1, false)) return false; sp++; }
    else if (op === 0x54 || op === 0x58) { if (!slp(4, op === 0x54)) return false; sp++; }
    else if (op === 0x8d) { if (!slp(8, false)) return false; sp++; }
    else if (op === 0x43 || op === 0x8a) { if (!slp(1, false)) return false; }
    else if (op === 0x42 || op === 0x8b) { if (!slp(4, op === 0x8b)) return false; }
    else if (op === 0x8e || op === 0x96) { if (!slp(8, false)) return false; }
    else if (ZERO_ARG.has(op)) {}
    else if (NL_OPS.has(op)) { if (!rnl()) return false; }
    else if (ONE_ARG.has(op)) { if (!sn(1)) return false; }
    else if (op === 0x4d) { if (!sn(2)) return false; }
    else if (FOUR_ARG.has(op)) { if (!sn(4)) return false; }
    else if (op === 0x47 || op === 0x95) { if (!sn(8)) return false; }
    else return false;
  }
  return data.length > 65_536;
}

export function rejectBannedMagicAndPolyglots(input) {
  const data = toBytes(input);
  for (const [m, lbl] of BANNED_PREFIXES) if (data.length >= m.length && m.every((b, i) => data[i] === b)) fail(`banned magic (${lbl})`);
  ensure(!isExecutableAsciiPickle(data), "rejected executable pickle stream");
  ensure(!(data.length >= 262 && data[257]===0x75 && data[258]===0x73 && data[259]===0x74 && data[260]===0x61 && data[261]===0x72), "rejected TAR archive");
  for (let i = Math.max(0, data.length - 65_557); i + 4 <= data.length; i++) if (data[i]===0x50&&data[i+1]===0x4b&&data[i+2]===0x05&&data[i+3]===0x06) fail("trailing ZIP EOCD");
}

const ST_DTYPE = { BOOL:1,U8:1,I8:1,F8_E5M2:1,F8_E4M3:1,I16:2,U16:2,F16:2,BF16:2,I32:4,U32:4,F32:4,I64:8,U64:8,F64:8 };
const maxDepth = (root, lim = 4) => { const st = [[root, 0]]; let best = 0; while (st.length) { const [c, d] = st.pop(); if (c && typeof c === "object") { const nd = d + 1; if (nd > lim) return nd; if (nd > best) best = nd; for (const v of (Array.isArray(c) ? c : Object.values(c))) st.push([v, nd]); } } return best; };
function checkFiniteFloats(dt, data, s, e) {
  const dv = new DataView(data.buffer, data.byteOffset + s, e - s);
  if (dt === "F32") { for (let i = 0; i < dv.byteLength; i += 4) ensure(Number.isFinite(dv.getFloat32(i, true)), "non-finite F32"); }
  else if (dt === "F64") { for (let i = 0; i < dv.byteLength; i += 8) ensure(Number.isFinite(dv.getFloat64(i, true)), "non-finite F64"); }
  else if (dt === "F16" || dt === "BF16") { const m = dt === "F16" ? 0x7c00 : 0x7f80; for (let i = 0; i < dv.byteLength; i += 2) ensure((dv.getUint16(i, true) & m) !== m, `non-finite ${dt}`); }
  else if (dt === "F8_E5M2" || dt === "F8_E4M3") { const m = dt === "F8_E5M2" ? 0x7c : 0x7f; for (let i = s; i < e; i++) ensure((data[i] & m) !== m, `non-finite ${dt}`); }
}

function assertExactIntHeaderTokens(src) {
  for (let i = 0; i < src.length; ) {
    const c = src.charCodeAt(i);
    if (c === 34) { i++; while (i < src.length) { const q = src.charCodeAt(i++); if (q === 92) i++; else if (q === 34) break; } }
    else if ((c >= 48 && c <= 57) || c === 45) {
      const s = i; while (i < src.length && /[0-9eE.+\-]/.test(src[i])) i++;
      const tok = src.slice(s, i);
      ensure(/^(?:0|[1-9][0-9]*)$/.test(tok) && BigInt(tok) <= 9007199254740991n, `non-integer safetensors token '${tok}'`);
    } else i++;
  }
}

export function validateSafetensorsBytes(input, maxHeaderBytes = SAFETENSORS_HEADER_HARD_CAP) {
  const data = toBytes(input); rejectBannedMagicAndPolyglots(data); ensure(data.length >= 10, "safetensors too short");
  const hlenBig = new DataView(data.buffer, data.byteOffset, data.byteLength).getBigUint64(0, true);
  const cap = BigInt(Math.min(maxHeaderBytes, SAFETENSORS_HEADER_HARD_CAP));
  ensure(hlenBig >= 2n && hlenBig <= cap && 8n + hlenBig <= BigInt(data.length), "invalid safetensors header_len");
  const headerLen = Number(hlenBig), headerSlice = data.subarray(8, 8 + headerLen);
  let header; try { header = parseStrictIJson(headerSlice); } catch (e) { fail(`invalid header: ${e.message}`); }
  assertExactIntHeaderTokens(UTF8_STRICT.decode(headerSlice));
  ensure(header && typeof header === "object" && !Array.isArray(header) && maxDepth(header, 4) <= 4, "invalid header obj/depth");
  const dataBase = 8 + headerLen, dataLen = data.length - dataBase, intervals = []; let tensorCount = 0;
  for (const [k, v] of Object.entries(header)) {
    if (k === "__metadata__") { ensure(v && typeof v === "object" && !Array.isArray(v) && Object.values(v).every((x) => typeof x === "string") && Buffer.byteLength(JSON.stringify(v), "utf8") <= 65_536, "bad __metadata__"); continue; }
    ensure(++tensorCount <= 65_536 && v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 3 && Object.hasOwn(v, "dtype") && Object.hasOwn(v, "shape") && Object.hasOwn(v, "data_offsets"), `bad descriptor '${k}'`);
    const { dtype, shape, data_offsets: offs } = v;
    ensure(typeof dtype === "string" && Object.hasOwn(ST_DTYPE, dtype) && Array.isArray(shape) && shape.every((d) => Number.isSafeInteger(d) && d >= 0), `bad dtype/shape '${k}'`);
    ensure(Array.isArray(offs) && offs.length === 2 && offs.every((o) => Number.isSafeInteger(o) && o >= 0) && offs[0] <= offs[1] && offs[1] <= dataLen, `bad offsets '${k}'`);
    let numel = 1n; for (const d of shape) { numel *= BigInt(d); ensure(numel <= MAX_TENSOR_NUMEL, `numel overflow '${k}'`); }
    ensure(BigInt(offs[1] - offs[0]) === numel * BigInt(ST_DTYPE[dtype]), `length mismatch '${k}'`);
    intervals.push([offs[0], offs[1], dtype, k]);
  }
  intervals.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1])); let cur = 0;
  for (const [s, e, dt, nm] of intervals) { ensure(s === cur, `overlap/gap '${nm}'`); checkFiniteFloats(dt, data, dataBase + s, dataBase + e); cur = e; }
  ensure(cur === dataLen, "trailing unreferenced bytes");
  return { tensorCount, headerBytes: headerLen, dataBytes: dataLen };
}

const GGML = { 0:["F32",1,4],1:["F16",1,2],2:["Q4_0",32,18],3:["Q4_1",32,20],6:["Q5_0",32,22],7:["Q5_1",32,24],8:["Q8_0",32,34],9:["Q8_1",32,36],10:["Q2_K",256,84],11:["Q3_K",256,110],12:["Q4_K",256,144],13:["Q5_K",256,176],14:["Q6_K",256,210],15:["Q8_K",256,292],24:["I8",1,1],25:["I16",1,2],26:["I32",1,4],27:["I64",1,8],28:["F64",1,8],30:["BF16",1,2],34:["TQ1_0",256,54],35:["TQ2_0",256,66] };
const GGUF_PROF = { 0:[0,[0]],1:[1,[0,1]],2:[2,[0,1,2,30]],3:[3,[0,1,3,30]],7:[8,[0,1,8,30]],8:[6,[0,1,6,30]],9:[7,[0,1,7,30]],10:[10,[0,1,10,11,14,30]],11:[11,[0,1,11,12,14,30]],12:[11,[0,1,11,12,14,30]],13:[11,[0,1,11,12,13,14,30]],14:[12,[0,1,12,13,14,30]],15:[12,[0,1,12,13,14,30]],16:[13,[0,1,13,14,30]],17:[13,[0,1,13,14,30]],18:[14,[0,1,14,30]],32:[30,[0,30]],36:[34,[0,1,30,34]],37:[35,[0,1,30,35]] };
const GGUF_SC = { 0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8 }, UNQUANT = new Set([0,1,30]), PURE_TR = new Set([0,1,2,8,30,34,35]);
const UTIL_SFX = [".norm.weight","_norm.weight","output_norm.weight",".bias","rope_freqs.weight","ffn_gate_inp.weight","pos_embd.weight"];
const FB_ROLES = new Set(["token_embd","output","attn_v","attn_output","ffn_down","ffn_down_exps","ssm_out"]);

export function validateGgufBytes(input, { requireV3 = true, pureTrainingProfile = false } = {}) {
  const data = toBytes(input); rejectBannedMagicAndPolyglots(data); ensure(data.length >= 24, "GGUF too short");
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength); let pos = 0, bound = data.length;
  const take = (n) => { ensure(n >= 0 && pos + n <= bound, "GGUF EOF/budget"); const s = pos; pos += n; return s; };
  const u32 = () => dv.getUint32(take(4), true), u64 = () => dv.getBigUint64(take(8), true);
  const str = () => { const l = u64(); ensure(l <= 1_048_576n, "GGUF str cap"); const s = take(Number(l)); try { return UTF8_STRICT.decode(data.subarray(s, s + Number(l))); } catch { fail("bad UTF-8"); } };
  const rval = (vt, d = 0) => {
    ensure(d <= 4, "GGUF array depth");
    if (vt === 8) return str();
    if (vt === 9) {
      const el = u32(), cnt = u64(); ensure(cnt <= 1_048_576n, "GGUF array cap");
      if (Object.hasOwn(GGUF_SC, el)) { const s = take(Number(cnt) * GGUF_SC[el]); if (el === 7) for (let i = 0; i < Number(cnt); i++) ensure(data[s + i] <= 1, "GGUF bool"); return null; }
      if (el === 8 || el === 9) { for (let i = 0; i < Number(cnt); i++) rval(el, d + 1); return null; }
      fail(`unknown GGUF array elem ${el}`);
    }
    ensure(Object.hasOwn(GGUF_SC, vt), `unknown GGUF vt ${vt}`); const s = take(GGUF_SC[vt]);
    if (vt === 4) return dv.getUint32(s, true); if (vt === 5) return dv.getInt32(s, true); if (vt === 10) return dv.getBigUint64(s, true);
    if (vt === 7) { ensure(data[s] <= 1, "GGUF bool"); return data[s] === 1; }
    return null;
  };
  const m0 = take(4); ensure(data[m0]===0x47&&data[m0+1]===0x47&&data[m0+2]===0x55&&data[m0+3]===0x46, "bad GGUF magic");
  const ver = u32(); ensure(ver === 3 || (!requireV3 && ver === 2), `bad GGUF ver ${ver}`);
  const tCnt = u64(), kvCnt = u64(); ensure(tCnt <= 65_536n && kvCnt <= 65_536n, "GGUF count cap");
  bound = Math.min(data.length, pos + MAX_GGUF_METADATA_BYTES);
  const kv = new Map(); for (let i = 0; i < Number(kvCnt); i++) { const k = str(); ensure(!kv.has(k), `dup key '${k}'`); kv.set(k, rval(u32(), 0)); }
  bound = data.length;
  const arch = kv.get("general.architecture"); ensure(typeof arch === "string" && arch.length > 0, "missing arch");
  const ftRaw = kv.get("general.file_type"), ft = typeof ftRaw === "bigint" ? Number(ftRaw) : ftRaw;
  ensure(Number.isSafeInteger(ft) && Object.hasOwn(GGUF_PROF, ft), "bad file_type");
  const [prim, allowArr] = GGUF_PROF[ft], allow = new Set(allowArr);
  if (kv.has("general.license")) { const lic = kv.get("general.license"); ensure(typeof lic === "string", "license str"); try { evaluateSpdxNoDeniedLeaves(lic, "dataset_and_base_weights"); } catch (e) { fail(`GGUF license: ${e.message}`); } }
  const aRaw = kv.has("general.alignment") ? kv.get("general.alignment") : 32, align = typeof aRaw === "bigint" ? Number(aRaw) : aRaw;
  ensure(Number.isSafeInteger(align) && align >= 32 && align <= 4096 && (align & (align - 1)) === 0, "bad alignment");
  const seen = new Set(), descs = [], isMixed = ft >= 10 && ft <= 17; let wTot = 0, wPrim = 0;
  for (let i = 0; i < Number(tCnt); i++) {
    const nm = str(); ensure(nm.length > 0 && !seen.has(nm), `bad tensor '${nm}'`); seen.add(nm);
    const nd = u32(); ensure(nd >= 1 && nd <= 4, "bad n_dims");
    const dims = []; let numel = 1n;
    for (let d = 0; d < nd; d++) { const dm = u64(); ensure(dm > 0n, "zero dim"); numel *= dm; ensure(numel <= MAX_TENSOR_NUMEL, "numel cap"); dims.push(dm); }
    const gt = u32(); ensure(Object.hasOwn(GGML, gt) && allow.has(gt) && (!pureTrainingProfile || PURE_TR.has(gt)), `bad ggml_type ${gt}`);
    const low = nm.toLowerCase(), segs = low.split("."), isUtil = UNQUANT.has(gt) && (nd === 1 || UTIL_SFX.some((s) => (s[0]==="."||s[0]==="_" ? low.endsWith(s) : low===s||low.endsWith("."+s))));
    if (!isUtil) { wTot++; if (gt === prim) wPrim++; else if (isMixed) ensure(segs.some((s) => FB_ROLES.has(s)), `fallback '${nm}'`); else ensure(!pureTrainingProfile && UNQUANT.has(gt) && segs.some((s) => s==="token_embd"||s==="output"), "pure profile"); }
    const off = u64(); ensure(off % BigInt(align) === 0n, "unaligned tensor");
    const [tnm, be, bb] = GGML[gt]; ensure(dims[0] % BigInt(be) === 0n, "dim0 block");
    let rows = 1n; for (let d = 1; d < dims.length; d++) rows *= dims[d];
    const end = off + (dims[0] / BigInt(be)) * BigInt(bb) * rows; ensure(end <= BigInt(data.length), "tensor EOF");
    descs.push([Number(off), Number(end), tnm, nm]);
  }
  ensure(!isMixed || wTot === 0 || wPrim * 2 >= wTot, "mixed K-quant ratio");
  if ((wTot > 0 || (Number(tCnt) > 0 && !UNQUANT.has(prim))) && wPrim === 0) fail("missing primary weight");
  const dStart = Math.ceil(pos / align) * align; ensure(dStart <= data.length, "GGUF pad EOF");
  for (let i = pos; i < dStart; i++) ensure(data[i] === 0, "non-zero header pad");
  const dLen = data.length - dStart; descs.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1])); let cur = 0;
  for (const [s, e, tnm, nm] of descs) { ensure(s >= cur && e <= dLen, `overlap/EOF '${nm}'`); for (let i = cur; i < s; i++) ensure(data[dStart + i] === 0, "non-zero pad"); if (tnm === "F16" || tnm === "BF16" || tnm === "F32" || tnm === "F64") checkFiniteFloats(tnm, data, dStart + s, dStart + e); cur = e; }
  const aEnd = Math.ceil(cur / align) * align; ensure(dLen === cur || dLen === aEnd, "trailing alignment");
  for (let i = cur; i < dLen; i++) ensure(data[dStart + i] === 0, "non-zero trailing");
  return { version: ver, architecture: arch, fileType: ft, alignment: align, kvCount: Number(kvCnt), tensorCount: Number(tCnt) };
}

export function validateTok16Bytes(input, vocabSize, expectedTokenCount = null) {
  const data = toBytes(input); rejectBannedMagicAndPolyglots(data);
  ensure(Number.isSafeInteger(vocabSize) && vocabSize >= 1 && vocabSize <= 65_536 && data.length > 0 && data.length % 2 === 0, "invalid .tok16");
  const tokenCount = data.length / 2; ensure(expectedTokenCount === null || tokenCount === expectedTokenCount, "token_count mismatch");
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength); let maxTokenId = -1;
  for (let i = 0; i < data.length; i += 2) { const t = dv.getUint16(i, true); ensure(t < vocabSize, "tok16 out of range"); if (t > maxTokenId) maxTokenId = t; }
  return { byteLength: data.length, tokenCount, maxTokenId };
}

export function validateJinjaTemplateBytes(input, maxBytes = MAX_SOURCE_FILE_BYTES) {
  const data = toBytes(input);
  ensure(data.length <= Math.min(maxBytes, MAX_SOURCE_FILE_BYTES), "jinja template > 1 MiB");
  rejectBannedMagicAndPolyglots(data); ensure(!data.includes(0), "jinja template NUL");
  try { UTF8_STRICT.decode(data); } catch { fail("jinja template invalid UTF-8"); }
  return { byteLength: data.length };
}
