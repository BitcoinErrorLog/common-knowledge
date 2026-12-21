# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge runtime, hardware preflight, LoRA, merge, scrub, serve, and BM25 modules."""

from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

__all__ = ["tensor_io", "fit", "lora", "merge", "scrub", "serve", "bm25", "cli"]
