# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge runtime, hardware preflight, LoRA, merge, scrub, serve, and BM25 modules."""

from __future__ import annotations

import os
import sys

SINGLE_THREAD_BLAS_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)
_PREIMPORT_BLAS_MODULES: tuple[str, ...] = tuple(m for m in ("numpy", "scipy") if m in sys.modules)
_NUMPY_IMPORTED_BEFORE_CK_RUNTIME: bool = bool(_PREIMPORT_BLAS_MODULES)
_PREIMPORT_BLAS_ENV: dict[str, str | None] = {k: os.environ.get(k) for k in SINGLE_THREAD_BLAS_ENV_VARS}
for _k in SINGLE_THREAD_BLAS_ENV_VARS:
    os.environ[_k] = "1"

__all__ = ["chat_template", "tensor_io", "fit", "lora", "merge", "scrub", "serve", "bm25", "cli"]
