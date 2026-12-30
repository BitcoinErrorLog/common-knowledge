// SPDX-License-Identifier: Apache-2.0
// Zero-dependency Draft 2020-12 JSON Schema validator over canonical repository `schemas/v1/*.schema.json`.

import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { canonicalizeJcs, hasFloatSyntaxIndex, hasFloatSyntaxKey, parseStrictIJson, validateRelativeSafePath } from "./crypto.mjs";

const SCHEMAS_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "../../../schemas/v1");
const SCHEMAS_V1_1_DIR = resolve(dirname(fileURLToPath(import.meta.url)), "../../../schemas/v1.1");
const REGEX_CACHE = new Map();
let SCHEMA_REGISTRY = null;

export class SchemaValidationError extends Error {
  constructor(message) { super(message); this.name = "SchemaValidationError"; }
}

const assertS = (ok, msg) => { if (!ok) throw new SchemaValidationError(msg); };
const isObj = (v) => v !== null && typeof v === "object" && !Array.isArray(v);
const getRegex = (p) => { let r = REGEX_CACHE.get(p); if (!r) { r = new RegExp(p, "u"); REGEX_CACHE.set(p, r); } return r; };

function jsonEqual(a, b) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== typeof b) return false;
  if (Array.isArray(a)) return Array.isArray(b) && a.length === b.length && a.every((v, i) => jsonEqual(v, b[i]));
  if (Array.isArray(b) || typeof a !== "object") return false;
  const ka = Object.keys(a), kb = Object.keys(b);
  return ka.length === kb.length && ka.every((k) => Object.hasOwn(b, k) && jsonEqual(a[k], b[k]));
}

function checkType(val, t) {
  if (t === "null") return val === null;
  if (t === "boolean") return typeof val === "boolean";
  if (t === "string") return typeof val === "string";
  if (t === "number") return typeof val === "number" && Number.isFinite(val);
  if (t === "integer") return typeof val === "number" && Number.isInteger(val);
  if (t === "array") return Array.isArray(val);
  if (t === "object") return isObj(val);
  return false;
}

export function loadSchemaRegistry(schemasDir = SCHEMAS_DIR) {
  if (schemasDir === SCHEMAS_DIR && SCHEMA_REGISTRY) return SCHEMA_REGISTRY;
  const reg = new Map();
  const dirs = [schemasDir];
  if (schemasDir === SCHEMAS_DIR && existsSync(SCHEMAS_V1_1_DIR)) dirs.push(SCHEMAS_V1_1_DIR);
  for (const dir of dirs) {
    for (const fname of readdirSync(dir)) {
      if (!fname.endsWith(".schema.json")) continue;
      const doc = parseStrictIJson(readFileSync(resolve(dir, fname)));
      if (typeof doc.$id === "string") reg.set(doc.$id, doc);
      reg.set(fname, doc);
      reg.set(fname.slice(0, -".schema.json".length), doc);
    }
  }
  if (schemasDir === SCHEMAS_DIR) SCHEMA_REGISTRY = reg;
  return reg;
}

function resolveRef(ref, currentDoc, registry) {
  const hashIdx = ref.indexOf("#");
  const docPart = hashIdx >= 0 ? ref.slice(0, hashIdx) : ref;
  const ptr = hashIdx >= 0 ? ref.slice(hashIdx + 1) : "";
  let targetDoc = currentDoc;
  if (docPart.length > 0) {
    targetDoc = registry.get(docPart)
      ?? (typeof currentDoc?.$id === "string" ? registry.get(new URL(docPart, currentDoc.$id).href) : null)
      ?? registry.get(docPart.split("/").pop());
    assertS(Boolean(targetDoc), `unresolved $ref '${ref}'`);
  }
  if (!ptr || ptr === "/") return { schema: targetDoc, doc: targetDoc };
  assertS(ptr.startsWith("/"), `unsupported JSON Pointer '${ptr}' in $ref '${ref}'`);
  let cur = targetDoc;
  for (const rawSeg of ptr.slice(1).split("/")) {
    const seg = rawSeg.replace(/~1/g, "/").replace(/~0/g, "~");
    assertS(cur && typeof cur === "object" && Object.hasOwn(cur, seg), `dangling $ref pointer '${ref}'`);
    cur = cur[seg];
  }
  return { schema: cur, doc: targetDoc };
}

function validateNode(val, schema, rootDoc, registry, path, depth, floatSyntax = false) {
  const loc = path || "/";
  assertS(depth <= 64, `schema validation depth exceeded at '${loc}'`);
  if (schema === true) return;
  assertS(schema !== false && isObj(schema), `schema rejected value at '${loc}'`);

  if (typeof schema.$ref === "string") {
    if (schema.$ref.endsWith("/RelativeSafePath") && typeof val === "string") validateRelativeSafePath(val, true);
    const t = resolveRef(schema.$ref, rootDoc, registry);
    validateNode(val, t.schema, t.doc, registry, path, depth + 1, floatSyntax);
  }
  if (schema.type !== undefined) {
    const types = Array.isArray(schema.type) ? schema.type : [schema.type];
    assertS(types.some((t) => checkType(val, t)), `expected type ${types.join("|")} at '${loc}'`);
    if (types.includes("integer") && !types.includes("number") && typeof val === "number") assertS(!floatSyntax && !Object.is(val, -0), `expected integer token at '${loc}'`);
  }
  if (Object.hasOwn(schema, "const")) assertS(jsonEqual(val, schema.const), `value does not match const at '${loc}'`);
  if (Array.isArray(schema.enum)) assertS(schema.enum.some((e) => jsonEqual(val, e)), `value not in enum at '${loc}'`);

  if (typeof val === "string") {
    const cpLen = [...val].length;
    if (schema.minLength !== undefined) assertS(cpLen >= schema.minLength, `string shorter than minLength ${schema.minLength} at '${loc}'`);
    if (schema.maxLength !== undefined) assertS(cpLen <= schema.maxLength, `string exceeds maxLength ${schema.maxLength} at '${loc}'`);
    if (typeof schema.pattern === "string") assertS(getRegex(schema.pattern).test(val), `string failed pattern at '${loc}'`);
  }

  if (typeof val === "number") {
    assertS(Number.isFinite(val), `non-finite number at '${loc}'`);
    if (schema.minimum !== undefined) assertS(val >= schema.minimum, `number < minimum at '${loc}'`);
    if (schema.maximum !== undefined) assertS(val <= schema.maximum, `number > maximum at '${loc}'`);
    if (schema.exclusiveMinimum !== undefined) assertS(val > schema.exclusiveMinimum, `number <= exclusiveMinimum at '${loc}'`);
    if (schema.exclusiveMaximum !== undefined) assertS(val < schema.exclusiveMaximum, `number >= exclusiveMaximum at '${loc}'`);
  }

  if (Array.isArray(val)) {
    if (schema.minItems !== undefined) assertS(val.length >= schema.minItems, `array shorter than minItems at '${loc}'`);
    if (schema.maxItems !== undefined) assertS(val.length <= schema.maxItems, `array exceeds maxItems at '${loc}'`);
    if (schema.uniqueItems === true) {
      const seen = new Set();
      for (const item of val) {
        const key = Buffer.from(canonicalizeJcs(item)).toString("utf8");
        assertS(!seen.has(key), `duplicate array item violates uniqueItems at '${loc}'`);
        seen.add(key);
      }
    }
    if (schema.items !== undefined) for (let i = 0; i < val.length; i++) validateNode(val[i], schema.items, rootDoc, registry, `${path}/${i}`, depth + 1, hasFloatSyntaxIndex(val, i));
    if (schema.contains !== undefined) {
      let hits = 0;
      for (let i = 0; i < val.length; i++) { try { validateNode(val[i], schema.contains, rootDoc, registry, `${path}/${i}`, depth + 1, hasFloatSyntaxIndex(val, i)); hits++; } catch {} }
      assertS(hits >= (schema.minContains ?? 1) && (schema.maxContains === undefined || hits <= schema.maxContains), `array failed contains constraint at '${loc}'`);
    }
  }

  if (isObj(val)) {
    const keys = Object.keys(val);
    if (schema.minProperties !== undefined) assertS(keys.length >= schema.minProperties, `object violates minProperties at '${loc}'`);
    if (schema.maxProperties !== undefined) assertS(keys.length <= schema.maxProperties, `object violates maxProperties at '${loc}'`);
    for (const rk of schema.required ?? []) assertS(Object.hasOwn(val, rk), `missing required property '${rk}' at '${loc}'`);
    if (isObj(schema.dependentRequired)) {
      for (const [k, deps] of Object.entries(schema.dependentRequired)) {
        if (Object.hasOwn(val, k)) for (const d of deps) assertS(Object.hasOwn(val, d), `property '${k}' requires '${d}' at '${loc}'`);
      }
    }
    if (schema.propertyNames !== undefined) for (const k of keys) validateNode(k, schema.propertyNames, rootDoc, registry, `${path}/${k}`, depth + 1);
    for (const k of keys) {
      let matched = false;
      if (isObj(schema.properties) && Object.hasOwn(schema.properties, k)) { matched = true; validateNode(val[k], schema.properties[k], rootDoc, registry, `${path}/${k}`, depth + 1, hasFloatSyntaxKey(val, k)); }
      if (isObj(schema.patternProperties)) {
        for (const [pat, sub] of Object.entries(schema.patternProperties)) {
          if (getRegex(pat).test(k)) { matched = true; validateNode(val[k], sub, rootDoc, registry, `${path}/${k}`, depth + 1, hasFloatSyntaxKey(val, k)); }
        }
      }
      if (!matched && schema.additionalProperties !== undefined) {
        assertS(schema.additionalProperties !== false, `additional property '${k}' not allowed at '${loc}'`);
        validateNode(val[k], schema.additionalProperties, rootDoc, registry, `${path}/${k}`, depth + 1, hasFloatSyntaxKey(val, k));
      }
    }
  }

  for (const sub of schema.allOf ?? []) validateNode(val, sub, rootDoc, registry, path, depth + 1, floatSyntax);
  if (Array.isArray(schema.anyOf)) {
    let ok = false, lastErr = null;
    for (const sub of schema.anyOf) { try { validateNode(val, sub, rootDoc, registry, path, depth + 1, floatSyntax); ok = true; break; } catch (e) { lastErr = e; } }
    if (!ok) throw lastErr ?? new SchemaValidationError(`value failed anyOf at '${loc}'`);
  }
  if (Array.isArray(schema.oneOf)) {
    let matches = 0, bannedErr = null, lastErr = null;
    for (const sub of schema.oneOf) {
      try { validateNode(val, sub, rootDoc, registry, path, depth + 1, floatSyntax); matches++; }
      catch (e) { if (e?.message?.includes("banned artifact extension")) bannedErr = e; lastErr = e; }
    }
    if (matches !== 1) {
      if (matches === 0 && bannedErr) throw bannedErr;
      throw new SchemaValidationError(`value matched ${matches} of oneOf at '${loc}'${lastErr ? `: ${lastErr.message}` : ""}`);
    }
  }
  if (schema.not !== undefined) {
    let matched = false;
    try { validateNode(val, schema.not, rootDoc, registry, path, depth + 1, floatSyntax); matched = true; } catch {}
    assertS(!matched, `value matched forbidden 'not' schema at '${loc}'`);
  }
  if (schema.if !== undefined) {
    let cond = false;
    try { validateNode(val, schema.if, rootDoc, registry, path, depth + 1, floatSyntax); cond = true; } catch {}
    if (cond && schema.then !== undefined) validateNode(val, schema.then, rootDoc, registry, path, depth + 1, floatSyntax);
    else if (!cond && schema.else !== undefined) validateNode(val, schema.else, rootDoc, registry, path, depth + 1, floatSyntax);
  }
}

export const validateSchema = (instance, schema, registry = loadSchemaRegistry()) => validateNode(instance, schema, schema, registry, "", 0);

export function validateRecordSchema(record, registry = loadSchemaRegistry()) {
  assertS(isObj(record) && typeof record.schema_version === "string", "record missing string schema_version");
  const schema = registry.get(record.schema_version);
  assertS(Boolean(schema), `unknown schema_version '${record.schema_version}'`);
  validateNode(record, schema, schema, registry, "", 0);
}
