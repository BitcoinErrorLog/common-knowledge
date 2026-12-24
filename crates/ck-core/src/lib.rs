// SPDX-License-Identifier: Apache-2.0

//! Common Knowledge v1 Ring 1 core protocol constants, OL9 SPDX policy, RFC 8785 JCS,
//! strict RFC 8032 Ed25519 verification, canonical paths, and zero-pickle validators.

#![forbid(unsafe_code)]

pub mod crypto;
pub mod jcs;
pub mod key_lifecycle;
pub mod paths;
pub mod spdx;
pub mod validators;

/// Pubky public namespace root for all 8 canonical `common-knowledge.*.v1` records.
pub const PUB_NAMESPACE: &str = "/pub/common-knowledge/v1/";

/// Pubky private namespace root for `:rwe` client-encrypted node policy and state.
pub const PRIV_NAMESPACE: &str = "/priv/common-knowledge/v1/";

/// Domain-separated signing preimage prefix for public Common Knowledge v1 records.
pub const RECORD_SIG_DOMAIN: &[u8] = b"common-knowledge-record-v1\0";

/// Domain-separated signing preimage prefix for `PublisherDelegation` certificates.
pub const DELEGATION_SIG_DOMAIN: &[u8] = b"common-knowledge-delegation-v1\0";

/// Domain-separated signing preimage prefix for `MetadataTorrentDescriptor` records.
pub const METADATA_TORRENT_SIG_DOMAIN: &[u8] = b"common-knowledge-metadata-torrent-v1\0";

/// Domain-separated signing preimage prefix for external `mirror_receipt` challenges.
pub const MIRROR_CHALLENGE_SIG_DOMAIN: &[u8] = b"common-knowledge-mirror-challenge-v1\0";

/// Additive v1.1 key lifecycle domains, TTL/graph bounds, delegation allowlist, and dataset roles.
pub const KEY_ROTATION_NEW_KEY_DOMAIN: &[u8] = b"common-knowledge-key-rotation-new-key-v1.1\0";
pub const KEY_DELEGATION_COUNTERSIG_DOMAIN: &[u8] = b"common-knowledge-key-delegation-v1.1\0";
pub const MAX_KEY_DELEGATION_TTL_MICROS: u64 = 90 * 86_400 * 1_000_000;
pub const MAX_AUTHORITY_GRAPH_ROTATIONS: usize = 4096;
pub const MAX_AUTHORITY_GRAPH_DELEGATIONS: usize = 4096;
pub const MAX_ROTATION_CHAIN_DEPTH: usize = 64;
pub const ALLOWED_DELEGATED_RECORD_TYPES: &[&str] =
    &["ContributionRecord", "ReproductionAttestation"];
pub const DATASET_ROLES: &[&str] = &[
    "training_corpus",
    "eval_oracle_suite",
    "documentation_bundle",
    "selection_report",
];

/// Maximum UTF-8 byte length of a canonical Common Knowledge storage path.
pub const MAX_STORAGE_PATH_BYTES: usize = 964;

/// Maximum UTF-8 code-point length of a canonical `pubky://` URI.
pub const MAX_URI_CODEPOINTS: usize = 1024;

/// Client-side record size ceiling for compact public records (64 KiB).
pub const COMPACT_RECORD_MAX_BYTES: usize = 65_536;

/// Client-side record size ceiling for manifest public records (512 KiB).
pub const MANIFEST_RECORD_MAX_BYTES: usize = 524_288;

/// Hard ceiling on `safetensors` JSON header bytes (100 MiB).
pub const SAFETENSORS_HEADER_HARD_CAP: usize = 104_857_600;
