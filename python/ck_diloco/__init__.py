# SPDX-License-Identifier: Apache-2.0
"""Ring 1 Apache-2.0 Wave 1D modules: ck spdx-gate, DatasetRevisionRecord, OuterEF, and SparseLoCo codec."""

from __future__ import annotations

from ck_diloco.codec import (
    CANONICAL_1D_TENSOR_COUNT, CANONICAL_2D_BLOCK_COUNT, CANONICAL_2D_TENSOR_COUNT, CANONICAL_150M_ARCH,
    CANONICAL_HEADER_BYTES, CANONICAL_HEADER_JSON_BYTES, CANONICAL_PARAM_COUNT, CANONICAL_TENSOR_COUNT,
    DENSE_BF16_WIRE_BYTES, SPARSELOCO_WIRE_BYTES, CodecValidationError, ModelArchSpec, OuterEFState, SparseLoCoCodec,
)
from ck_diloco.records import (
    APACHE_LICENSE_SHA256, bencode, build_bep52_v2_info_dict, create_dataset_revision_record,
    read_apache_license_bytes, resolve_schemas_dir, verify_dataset_manifest_authority,
    verify_dataset_revision_record, verify_public_record_strict,
)
from ck_diloco.spdx_gate import (
    CKBpeTokenizer, SpdxGateError, build_permissive_dataset, evaluate_common_pile_document, scrub_pii_and_secrets,
)

__all__ = [
    "APACHE_LICENSE_SHA256", "CANONICAL_150M_ARCH", "CANONICAL_1D_TENSOR_COUNT", "CANONICAL_2D_BLOCK_COUNT",
    "CANONICAL_2D_TENSOR_COUNT", "CANONICAL_HEADER_BYTES", "CANONICAL_HEADER_JSON_BYTES", "CANONICAL_PARAM_COUNT",
    "CANONICAL_TENSOR_COUNT", "CKBpeTokenizer", "CodecValidationError", "DENSE_BF16_WIRE_BYTES", "ModelArchSpec",
    "OuterEFState", "SPARSELOCO_WIRE_BYTES", "SparseLoCoCodec", "SpdxGateError", "bencode",
    "build_bep52_v2_info_dict", "build_permissive_dataset", "create_dataset_revision_record",
    "evaluate_common_pile_document", "read_apache_license_bytes", "resolve_schemas_dir", "scrub_pii_and_secrets",
    "verify_dataset_manifest_authority", "verify_dataset_revision_record", "verify_public_record_strict",
]
