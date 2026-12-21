# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge Ring 1 core package."""

from ck_core.constants import (
    DATASET_AND_BASE_WEIGHTS_SPDX,
    FIRST_PARTY_SPDX,
    PRIV_NAMESPACE,
    PUB_NAMESPACE,
    PUBLIC_DOMAIN_PROVENANCE,
    PUBLIC_DOMAIN_SPDX,
    THIRD_PARTY_CODE_SPDX,
)
from ck_core.spdx import (
    SpdxError,
    canonicalize_pep503,
    evaluate_spdx,
    validate_spdx_expression,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FIRST_PARTY_SPDX",
    "THIRD_PARTY_CODE_SPDX",
    "DATASET_AND_BASE_WEIGHTS_SPDX",
    "PUBLIC_DOMAIN_SPDX",
    "PUBLIC_DOMAIN_PROVENANCE",
    "PUB_NAMESPACE",
    "PRIV_NAMESPACE",
    "SpdxError",
    "canonicalize_pep503",
    "evaluate_spdx",
    "validate_spdx_expression",
]
