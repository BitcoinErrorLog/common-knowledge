// SPDX-License-Identifier: Apache-2.0
export const SAFETENSORS_HEADER_HARD_CAP: number;
export const MAX_GGUF_METADATA_BYTES: number;
export const MAX_SOURCE_FILE_BYTES: number;
export class ArtifactValidationError extends Error {}
export function rejectBannedMagicAndPolyglots(input: Uint8Array | ArrayBufferView | ArrayBuffer): void;
export function validateSafetensorsBytes(
  input: Uint8Array | ArrayBufferView | ArrayBuffer,
  maxHeaderBytes?: number,
): { tensorCount: number; headerBytes: number; dataBytes: number };
export function validateGgufBytes(
  input: Uint8Array | ArrayBufferView | ArrayBuffer,
  opts?: { requireV3?: boolean; pureTrainingProfile?: boolean },
): { version: number; architecture: string; fileType: number; alignment: number; kvCount: number; tensorCount: number };
export function validateTok16Bytes(
  input: Uint8Array | ArrayBufferView | ArrayBuffer,
  vocabSize: number,
  expectedTokenCount?: number | null,
): { byteLength: number; tokenCount: number; maxTokenId: number };
export function validateJinjaTemplateBytes(
  input: Uint8Array | ArrayBufferView | ArrayBuffer,
  maxBytes?: number,
): { byteLength: number };
