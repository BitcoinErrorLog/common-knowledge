// SPDX-License-Identifier: Apache-2.0

export type LicenseCategory = "first_party" | "third_party_code" | "dataset_and_base_weights";
export interface PathGroup { readonly id: string; readonly paths: readonly string[]; readonly history: "full" | "window"; readonly needsBody: "render" | "later"; }
export interface ParsedCanonicalPath { schemaVersion: string; collection: string; params: Record<string, string>; }
export interface VerifiedPublicRecord { record: Record<string, unknown>; parsedPath: ParsedCanonicalPath; recordBlake3: string; }
export interface EventsStreamFrame { type: "PUT" | "DEL"; uri: string; author: string; path: string; cursor: bigint; contentHash: string | null; eventTime: string | null; }
export interface DiscoveryOnlySocialTag {
  readonly tagId: string; readonly author: string; readonly targetUri: string; readonly label: string; readonly createdAt: number;
  readonly authority: "discovery_only"; readonly canAuthorizeExecution: false; readonly canEstablishCheckpointTrust: false; readonly canTriggerHardViolation: false;
}
export interface DiscoveryOnlySocialCollection {
  readonly id: string; readonly author: string; readonly path: string; readonly title: string | null;
  readonly items: ReadonlyArray<Readonly<{ uri: string; note: string | null }>>; readonly createdAt: number;
  readonly authority: "discovery_only"; readonly canAuthorizeExecution: false; readonly canEstablishCheckpointTrust: false; readonly canTriggerHardViolation: false;
}
export interface DiscoveryOnlySocialFollow {
  readonly follower: string; readonly followee: string; readonly path: string; readonly namespace: "social_v1" | "pubky_app"; readonly createdAt: number;
  readonly authority: "discovery_only"; readonly canAuthorizeExecution: false; readonly canEstablishCheckpointTrust: false; readonly canTriggerHardViolation: false;
}
export interface SocialMuteEntry { readonly owner: string; readonly mutee: string; readonly path: string; readonly createdAt: number; readonly reason: string | null; }
export interface CursorReseedInfo { oldestRetainedCursor: bigint; incomingCursor: bigint; lastCursor: bigint; }
export interface PendingChildRecord {
  uri: string; entry: IndexedRecordEntry; missingParents: string[]; enqueuedAtUs: number;
  hsKey: string | null; author: string; revokedDelegationIds: Set<string> | null;
}
export interface DomainConfigOptions {
  maxHistorySnapshots?: number; checkpointStride?: number; maxCheckpointSnapshots?: number;
  maxPendingRecords?: number; maxPendingPerAuthor?: number; maxPendingPerHomeserver?: number;
  pendingTtlUs?: number;
}
export interface PublisherAuthContext {
  project?: Record<string, unknown> | null; experiment?: Record<string, unknown> | null;
  target?: Record<string, unknown> | null;
  sourceCheckpoint?: Record<string, unknown> | null;
  parentCheckpoint?: Record<string, unknown> | null; parentProject?: Record<string, unknown> | null; parentExperiment?: Record<string, unknown> | null;
  newProject?: Record<string, unknown> | null; newExperiment?: Record<string, unknown> | null; newCheckpoint?: Record<string, unknown> | null;
  parentRelease?: Record<string, unknown> | null; parentReleaseProject?: Record<string, unknown> | null;
  parentReleaseExperiment?: Record<string, unknown> | null; parentReleaseCheckpoint?: Record<string, unknown> | null;
  allowForkAnchor?: boolean; nowUnixUs?: number; revokedDelegationIds?: Set<string> | null;
  keyRotations?: ReadonlyArray<Record<string, unknown>>; keyDelegations?: ReadonlyArray<Record<string, unknown>>;
  recoveryKeys?: Map<string, string> | Record<string, string> | null; preCompromiseAnchors?: Iterable<string> | null;
  keyGraph?: KeyAuthorityGraph | null;
  resolveRecord?: (uri: string) => Record<string, unknown> | null;
}
export interface AuthorityResolution { mode: "direct" | "rotated" | "delegated"; principalPubkey: string; signerPubkey: string; delegationId: string | null; rotationSeq: number; }
export interface KeyAuthorityGraph { rootOf(pubkey: string): string; resolveRecordAuthority(record: Record<string, unknown>, expectedPrincipal?: string | null): AuthorityResolution; }
export interface PerspectiveAst { kind: "perspective_ast_v1"; collection: "projects" | "experiments" | "datasets" | "checkpoints" | "contributions" | "attestations" | "releases" | "forks" | "keys"; filters?: ReadonlyArray<{ field: string; op: "eq" | "in" | "gte"; value: string | number | string[] }>; limit?: number; }
export interface IndexedRecordEntry { uri: string; path: string; group: string; schemaVersion: string; recordBlake3: string; etag: string; links: string[]; record: Record<string, unknown>; }
export interface CursorMark { cursor: bigint; author: string; type: string; path: string; uri: string; contentHash: string | null; }
export interface DomainState {
  records: Map<string, IndexedRecordEntry>; tags: Map<string, DiscoveryOnlySocialTag>;
  collections: Map<string, DiscoveryOnlySocialCollection>; mutes: Map<string, SocialMuteEntry>;
  follows: Map<string, DiscoveryOnlySocialFollow>;
  pending: Map<string, PendingChildRecord>;
  pendingStats: { evictedCapacity: number; evictedExpired: number; replayedAccepted: number; replayedRejected: number };
  reseedRequired: Map<string, CursorReseedInfo>;
  revokedDelegationIds: Set<string>;
  recoveryKeys: Map<string, string>;
  preCompromiseAnchors: Set<string>;
  rejected: Array<{ uri: string; reason: string }>; cursors: Map<string, CursorMark>;
}
export interface ReduceEvent {
  type: "PUT" | "DEL"; fetchedUri: string; path?: string; rawBytes?: Uint8Array | string; etag?: string | null;
  contentHash?: string | null; nowUnixUs?: number; authContext?: PublisherAuthContext | null;
  cursor?: string | bigint | number; homeserverKey?: string; allowPending?: boolean;
}
export interface ReduceResult {
  accepted: boolean; action: string; uri: string;
  entry?: IndexedRecordEntry; tag?: DiscoveryOnlySocialTag; collection?: DiscoveryOnlySocialCollection;
  mute?: SocialMuteEntry; follow?: DiscoveryOnlySocialFollow;
  missingParents?: string[]; replayedAccepted?: string[]; replayedRejected?: Array<{ uri: string; reason: string }>;
  evictedRecords?: string[];
}
export type ListPageFetcher = (req: { path: string; query: string; limit: number; reverse: boolean; shallow: boolean; cursor: string | null }) =>
  Promise<string[] | null | { status?: number; entries?: string[]; body?: string }>;
export interface CommonKnowledgeDomain {
  readonly name: string; readonly groups: readonly PathGroup[]; readonly publicStreamPaths: readonly string[]; readonly privateStreamPaths: readonly string[];
  readonly config: Readonly<Required<DomainConfigOptions>>;
  createEmptyState(): DomainState;
  snapshotState(state: DomainState): Record<string, unknown>;
  restoreState(state: DomainState, snapshot: Record<string, unknown>): void;
  acknowledgeCursorReseed(state: DomainState, homeserverKey: string): void;
  queryState(state: DomainState, opts?: { ast?: PerspectiveAst | null; viewerPubkey?: string }): { records: IndexedRecordEntry[]; tags: DiscoveryOnlySocialTag[]; collections: DiscoveryOnlySocialCollection[]; follows: DiscoveryOnlySocialFollow[] };
  paginateHomeserverList: typeof paginateHomeserverList;
  crawlShardedListing: typeof crawlShardedListing;
  scopeGroup(path: string): string; needsBody(path: string): "render" | "later"; timeOfPath(path: string): number | null;
  matchesHash(bytes: Uint8Array | string, expectedHash: string): boolean; linksOf(record: Record<string, unknown>): string[];
  reviveData(serialized: { records?: Record<string, IndexedRecordEntry>; tags?: Record<string, DiscoveryOnlySocialTag>; collections?: Record<string, DiscoveryOnlySocialCollection>; mutes?: Record<string, SocialMuteEntry>; follows?: Record<string, DiscoveryOnlySocialFollow> }): DomainState;
  reduce(state: DomainState, event: ReduceEvent): ReduceResult;
  reduceBatch(state: DomainState, events: readonly ReduceEvent[]): ReduceResult[];
  resolveWithUntrustedAccelerator(opts: {
    ast: PerspectiveAst;
    acceleratorQuery: (compiled: Readonly<PerspectiveAst>) => Promise<Array<string | { uri: string; catalog_license?: string }>>;
    sovereignCrawl: (compiled: Readonly<PerspectiveAst>) => Promise<Array<string | { uri: string }>>;
    fetchCanonicalUri: (uri: string) => Promise<{ rawBytes: Uint8Array | string; etag?: string | null }>;
    state: DomainState; authContext?: PublisherAuthContext | null; nowUnixUs?: number; viewerPubkey?: string;
  }): Promise<{ verified: IndexedRecordEntry[]; rejected: Array<{ uri: string; reason: string }>; usedSovereignFallback: boolean }>;
}

export const ALLOWED_DELEGATED_RECORD_TYPES: readonly string[];
export const BANNED_ARTIFACT_EXTENSIONS: readonly string[];
export const BANNED_LOCATOR_SCHEMES: ReadonlySet<string>;
export const COMMON_KNOWLEDGE_PATH_GROUPS: readonly PathGroup[];
export const COMPACT_RECORD_MAX_BYTES: number;
export const DATASET_AND_BASE_WEIGHTS_SPDX: readonly string[];
export const DATASET_ROLES: readonly string[];
export const KEY_DELEGATION_COUNTERSIG_DOMAIN: Uint8Array;
export const KEY_ROTATION_NEW_KEY_DOMAIN: Uint8Array;
export const MAX_KEY_DELEGATION_TTL_MICROS: number;
export const SCHEMA_TO_RECORD_TYPE: Readonly<Record<string, string>>;
export const DEFAULT_CHECKPOINT_STRIDE: number;
export const DEFAULT_LIST_LIMIT: number;
export const DEFAULT_MAX_CHECKPOINT_SNAPSHOTS: number;
export const DEFAULT_MAX_HISTORY_SNAPSHOTS: number;
export const DEFAULT_MAX_PENDING_PER_AUTHOR: number;
export const DEFAULT_MAX_PENDING_PER_HOMESERVER: number;
export const DEFAULT_MAX_PENDING_RECORDS: number;
export const DEFAULT_PENDING_TTL_US: number;
export const FIRST_PARTY_SPDX: readonly string[];
export const MANIFEST_RECORD_MAX_BYTES: number;
export const MAX_BIGINT_CURSOR: bigint;
export const MAX_EVENT_STREAM_PATHS: number;
export const MAX_EVENT_STREAM_USERS: number;
export const PRIVATE_OWNER_STREAM_PATHS: readonly string[];
export const PUBLIC_DOMAIN_PROVENANCE: ReadonlySet<string>;
export const PUBLIC_DOMAIN_SPDX: ReadonlySet<string>;
export const PUBLIC_WOT_STREAM_PATHS: readonly string[];
export const THIRD_PARTY_CODE_SPDX: readonly string[];

export function blake3(input: Uint8Array | string): Uint8Array;
export function blake3Hex(input: Uint8Array | string): string;
export function blake3Base64(input: Uint8Array | string): string;
export function parseStrictIJson(raw: Uint8Array | string, opts?: { rejectUnsafeInts?: boolean }): unknown;
export function canonicalizeJcs(value: unknown): Uint8Array;
export function parseCanonicalStoragePath(path: string): ParsedCanonicalPath;
export function stepBucket(step: number): string;
export function dayBucket(unixMicros: number): string;
export function resolveNowUnixUs(nowUnixUs?: number | null): number;
export function z32Decode(s: string, expectedBytes?: number): Uint8Array;
export function isValidPubkyId(s: unknown): s is string;
export function isValidSlugId(s: unknown): s is string;
export function isValidTimestampId(s: unknown): s is string;
export function isValidHashId(s: unknown): s is string;
export function crockfordDecodeTimestampId(id: string): number;
export function crockfordEncodeHashId(hashBytes: Uint8Array): string;
export function decodeCanonicalEd25519Sig(sigB64u: string): Uint8Array;
export function ed25519VerifyStrict(pubKeyBytes: Uint8Array, sigBytes: Uint8Array, msgBytes: Uint8Array): void;
export function recordCanonicalBlake3(record: Record<string, unknown>): string;
export function computeBundleMerkleBlake3(entries: ReadonlyArray<Record<string, unknown>>): string;
export function computeDatasetId(authorPubkey: string, projectSlug: string, shardsMerkleHex: string): string;
export function computeDatasetUrn(authorPubkey: string, projectSlug: string, datasetId: string): string;
export function verifyDatasetIdentity(rec: Record<string, unknown>): void;
export function verifyDatasetRoleProfile(rec: Record<string, unknown>): void;
export function verifyKeyRotationRecord(rec: Record<string, unknown>, fetchedUri?: string | null, nowUnixUs?: number): string;
export function verifyKeyDelegationRecord(rec: Record<string, unknown>, fetchedUri?: string | null, nowUnixUs?: number): string;
export function buildKeyAuthorityGraph(opts?: { rotations?: ReadonlyArray<Record<string, unknown>>; delegations?: ReadonlyArray<Record<string, unknown>>; recoveryKeys?: Map<string, string> | Record<string, string> | null; preCompromiseAnchors?: Iterable<string> | null; nowUnixUs?: number }): KeyAuthorityGraph;
export function resolveRecordAuthority(graph: KeyAuthorityGraph, record: Record<string, unknown>, expectedPrincipal?: string | null): AuthorityResolution;
export function verifyMirrorChallengeProof(rec: Record<string, unknown>): void;
export function verifyFetchedPublicRecord(rawBytes: Uint8Array | string, fetchedUri: string, nowUnixUs?: number): VerifiedPublicRecord;
export function verifyPublicRecordObject(rec: Record<string, unknown>, fetchedUri?: string | null, nowUnixUs?: number): VerifiedPublicRecord & { recordUri: string };
export function verifyPublisherDelegation(del: Record<string, unknown>, expectedCoord: string, record: Record<string, unknown>, requiredRole: "checkpoint" | "release", revokedIds?: Set<string> | null): void;
export function verifyPublisherAuthorization(rec: Record<string, unknown>, ctx?: PublisherAuthContext): void;
export function validateRelativeSafePath(rel: string, enforceBannedExt?: boolean): string;
export function validateRecordArtifacts(rec: Record<string, unknown>): void;
export function loadSchemaRegistry(schemasDir?: string): Map<string, Record<string, unknown>>;
export function validateSchema(instance: unknown, schema: Record<string, unknown>, registry?: Map<string, Record<string, unknown>>): void;
export function validateRecordSchema(record: Record<string, unknown>, registry?: Map<string, Record<string, unknown>>): void;
export function evaluateSpdx(expr: string, category?: LicenseCategory, publicDomainProvenance?: string | null): string;
export function evaluateSpdxWithLeaves(expr: string, category?: LicenseCategory, publicDomainProvenance?: string | null): { chosen: string; leaves: Set<string> };
export function evaluateSpdxNoDeniedLeaves(expr: string, category?: LicenseCategory, publicDomainProvenance?: string | null): { chosen: string; leaves: Set<string> };
export function evaluateCatalogLicense(expr: string): string;
export function validateRecordSpdx(record: Record<string, unknown>): void;
export function computeBlake3Etag(bytes: Uint8Array | string): string;
export function matchesBlake3Hash(bytes: Uint8Array | string, expectedHash: string): boolean;
export function parseNumericCursor(raw: string | bigint | number): bigint;
export function buildEventsStreamQuery(opts: { users: string[]; cursor?: string | bigint | number | null; paths?: readonly string[]; limit?: number; live?: boolean; reverse?: boolean }): string;
export function buildListQuery(opts: { path: string; limit?: number; cursor?: string | null; shallow?: boolean; reverse?: boolean }): string;
export function paginateHomeserverList(opts: { dirPath: string; fetchPage: ListPageFetcher; limit?: number; reverse?: boolean; shallow?: boolean; startCursor?: string | null; maxPages?: number }): Promise<{ entries: string[]; pages: number; lastCursor: string | null }>;
export function crawlShardedListing(opts: { collectionPath: string; fetchPage: ListPageFetcher; expectedPubkey?: string | null; shardLimit?: number; pageLimit?: number; maxShards?: number; reverseShards?: boolean; reverseEntries?: boolean }): Promise<{ shards: string[]; entries: string[] }>;
export function parseEventsStreamFrame(frameText: string): EventsStreamFrame;
export class EventStreamCursorTracker {
  constructor(opts?: Pick<DomainConfigOptions, "maxHistorySnapshots" | "checkpointStride" | "maxCheckpointSnapshots">);
  reseedRequired: Map<string, CursorReseedInfo>;
  advance(homeserverKey: string, evt: EventsStreamFrame, onRollback?: (restoredCursor: bigint, previousCursor: bigint) => void): CursorMark;
  acknowledgeReseed(homeserverKey: string): void;
  cursorOf(homeserverKey: string): bigint;
}
export function computeSocialTagId(uri: string, label: string): string;
export function validateSocialTagRecord(storagePath: string, rawBytes: Uint8Array | string, fetchedUri: string, nowUnixUs?: number): DiscoveryOnlySocialTag;
export function validateSocialFollowRecord(storagePath: string, rawBytes: Uint8Array | string, fetchedUri: string, nowUnixUs?: number): DiscoveryOnlySocialFollow;
export function validateSocialCollectionRecord(storagePath: string, rawBytes: Uint8Array | string, fetchedUri: string, nowUnixUs?: number): DiscoveryOnlySocialCollection;
export function validateSocialMuteRecord(storagePath: string, rawBytes: Uint8Array | string, fetchedUri: string, nowUnixUs?: number): SocialMuteEntry;
export function queryDiscoveryState(state: DomainState, opts?: { ast?: PerspectiveAst | null; viewerPubkey?: string }): { records: IndexedRecordEntry[]; tags: DiscoveryOnlySocialTag[]; collections: DiscoveryOnlySocialCollection[]; follows: DiscoveryOnlySocialFollow[] };
export function compilePerspectiveQuery(ast: PerspectiveAst): Readonly<PerspectiveAst>;
export function createCommonKnowledgeDomain(opts?: DomainConfigOptions): CommonKnowledgeDomain;
export class CryptoError extends Error {}
export class SchemaValidationError extends Error {}
export class SpdxError extends Error {}
export class IndexerError extends Error {
  code?: string; rolledBack?: boolean; restoredCursor?: bigint; hsKey?: string;
  requiresReseed?: boolean; oldestRetainedCursor?: bigint; incomingCursor?: bigint; lastCursor?: bigint;
}
