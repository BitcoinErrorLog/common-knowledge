# SPDX-License-Identifier: Apache-2.0
"""Ring 1 Apache-2.0 Wave 1D modules: ck spdx-gate, ck diloco, and ck parity."""

from __future__ import annotations

from ck_diloco.checkpoint import (
    CheckpointError, MmapSafetensorsDict, derive_transitive_license_closure,
    load_and_verify_checkpoint, recover_checkpoint_journal,
    save_four_slot_checkpoint, validate_cyclonedx_sbom_bytes,
)
from ck_diloco.codec import (
    CANONICAL_1D_TENSOR_COUNT, CANONICAL_2D_BLOCK_COUNT, CANONICAL_2D_TENSOR_COUNT, CANONICAL_150M_ARCH,
    CANONICAL_HEADER_BYTES, CANONICAL_HEADER_JSON_BYTES, CANONICAL_PARAM_COUNT, CANONICAL_TENSOR_COUNT,
    DENSE_BF16_WIRE_BYTES, SPARSELOCO_WIRE_BYTES, CodecValidationError, ModelArchSpec, OuterEFState, SparseLoCoCodec,
)
from ck_diloco.parity import (
    DEFAULT_MIN_TRANSFER_DEADLINE_SEC, DEFAULT_MIN_TRANSFER_MBPS, DEFAULT_TRANSFER_STARTUP_GRACE_SEC,
    PARITY_PROFILES, ParityError, compute_transfer_deadline_sec, verify_checkpoint_parity,
)
from ck_diloco.records import (
    APACHE_LICENSE_SHA256, bencode, build_bep52_v2_info_dict, create_dataset_revision_record,
    is_rfc2606_placeholder_host, read_apache_license_bytes, resolve_schemas_dir,
    validate_non_placeholder_https_url, verify_dataset_manifest_authority,
    verify_dataset_revision_record, verify_public_record_strict,
)
from ck_diloco.runner import (
    EF_WARMUP_STEPS, GLOBAL_BATCH_TOKENS, TOTAL_MICROBATCHES_PER_STEP, CanaryCommitReveal, ChurnSchedule, DiLoCoConfig, DiLoCoRunner,
    NumericalFaultHygieneGate, allocate_microbatches, arch_forward_and_grad, feistel_permute_bijective, init_arch_weights, is_sparseloco_active,
)
from ck_diloco.spdx_gate import CKBpeTokenizer, SpdxGateError, build_permissive_dataset, evaluate_common_pile_document, scrub_pii_and_secrets
from ck_diloco.transport import HivemindTransportAdapter, OuterTransport, SafetensorsHTTPClient, SafetensorsHTTPTransport, TransportError

__all__ = [
    "APACHE_LICENSE_SHA256", "CANONICAL_150M_ARCH", "CANONICAL_1D_TENSOR_COUNT", "CANONICAL_2D_BLOCK_COUNT", "CANONICAL_2D_TENSOR_COUNT",
    "CANONICAL_HEADER_BYTES", "CANONICAL_HEADER_JSON_BYTES", "CANONICAL_PARAM_COUNT", "CANONICAL_TENSOR_COUNT", "CKBpeTokenizer",
    "CanaryCommitReveal", "CheckpointError", "ChurnSchedule", "CodecValidationError", "CoordinatorDaemon",
    "DEFAULT_MIN_TRANSFER_DEADLINE_SEC", "DEFAULT_MIN_TRANSFER_MBPS", "DEFAULT_TRANSFER_STARTUP_GRACE_SEC",
    "DENSE_BF16_WIRE_BYTES",
    "DiLoCoConfig", "DiLoCoRunner", "EF_WARMUP_STEPS", "GLOBAL_BATCH_TOKENS", "HivemindTransportAdapter", "ModelArchSpec",
    "NumericalFaultHygieneGate", "OuterEFState", "OuterTransport", "PARITY_PROFILES", "ParityError", "SPARSELOCO_WIRE_BYTES",
    "SafetensorsHTTPClient", "SafetensorsHTTPTransport", "SparseLoCoCodec", "SpdxGateError", "TOTAL_MICROBATCHES_PER_STEP",
    "TransportError", "WorkerDaemon", "allocate_microbatches", "arch_forward_and_grad", "bencode", "build_bep52_v2_info_dict",
    "build_permissive_dataset", "compute_transfer_deadline_sec", "create_dataset_revision_record",
    "derive_transitive_license_closure", "evaluate_common_pile_document",
    "feistel_permute_bijective", "init_arch_weights", "is_rfc2606_placeholder_host", "is_sparseloco_active",
    "load_and_verify_checkpoint", "read_apache_license_bytes",
    "recover_checkpoint_journal", "resolve_schemas_dir", "save_four_slot_checkpoint", "scrub_pii_and_secrets",
    "validate_cyclonedx_sbom_bytes", "validate_non_placeholder_https_url", "verify_checkpoint_parity",
    "verify_dataset_manifest_authority", "verify_dataset_revision_record",
    "verify_public_record_strict",
]


def __getattr__(name: str) -> object:
    if name == "CoordinatorDaemon":
        from ck_diloco.daemon import CoordinatorDaemon
        return CoordinatorDaemon
    if name == "WorkerDaemon":
        from ck_diloco.daemon import WorkerDaemon
        return WorkerDaemon
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
