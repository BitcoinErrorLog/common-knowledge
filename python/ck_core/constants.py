# SPDX-License-Identifier: Apache-2.0
"""Authoritative OL9 three-ring license, namespace, and security constants."""

from __future__ import annotations

PUB_NAMESPACE = "/pub/common-knowledge/v1/"
PRIV_NAMESPACE = "/priv/common-knowledge/v1/"
RECORD_SIG_DOMAIN = b"common-knowledge-record-v1\x00"
DELEGATION_SIG_DOMAIN = b"common-knowledge-delegation-v1\x00"
METADATA_TORRENT_SIG_DOMAIN = b"common-knowledge-metadata-torrent-v1\x00"
MIRROR_CHALLENGE_SIG_DOMAIN = b"common-knowledge-mirror-challenge-v1\x00"
KEY_ROTATION_NEW_KEY_DOMAIN = b"common-knowledge-key-rotation-new-key-v1.1\x00"
KEY_DELEGATION_COUNTERSIG_DOMAIN = b"common-knowledge-key-delegation-v1.1\x00"
MAX_KEY_DELEGATION_TTL_MICROS = 90 * 86_400 * 1_000_000
MAX_AUTHORITY_GRAPH_ROTATIONS, MAX_AUTHORITY_GRAPH_DELEGATIONS, MAX_ROTATION_CHAIN_DEPTH = 4096, 4096, 64
ALLOWED_DELEGATED_RECORD_TYPES: tuple[str, ...] = ("ContributionRecord", "ReproductionAttestation")
DATASET_ROLES: tuple[str, ...] = ("training_corpus", "eval_oracle_suite", "documentation_bundle", "selection_report")

MAX_STORAGE_PATH_BYTES, MAX_URI_CODEPOINTS = 964, 1024
COMPACT_RECORD_MAX_BYTES, MANIFEST_RECORD_MAX_BYTES = 65_536, 524_288
SAFETENSORS_HEADER_HARD_CAP = 104_857_600
A_V4_NEG_MIN_SHIFT: float = 1e-2

FIRST_PARTY_SPDX: tuple[str, ...] = ("Apache-2.0",)
THIRD_PARTY_CODE_SPDX: tuple[str, ...] = (
    "Apache-2.0", "MIT", "MIT-0", "BSD-1-Clause", "BSD-2-Clause", "BSD-3-Clause", "ISC", "0BSD",
    "Zlib", "Unicode-3.0", "BSL-1.0", "PostgreSQL", "PSF-2.0", "curl",
    "CC0-1.0", "Unlicense",
)
DATASET_AND_BASE_WEIGHTS_SPDX: tuple[str, ...] = (
    "Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Unlicense",
    "CC0-1.0", "PDM-1.0", "CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0", "CDLA-Permissive-2.0",
)
PUBLIC_DOMAIN_SPDX: frozenset[str] = frozenset({"CC0-1.0", "PDM-1.0", "Unlicense"})
PUBLIC_DOMAIN_PROVENANCE: tuple[str, ...] = ("us_gov_work", "copyright_expired", "cc0_dedication", "pdm_1_0")
ALLOWED_SPDX_WITH_PAIRS: frozenset[tuple[str, str]] = frozenset({("Apache-2.0", "LLVM-exception")})
HARD_DENIED_SPDX_PREFIXES: tuple[str, ...] = (
    "MPL-", "GPL-", "LGPL-", "AGPL-", "SSPL-", "EPL-", "CDDL-", "BUSL-",
    "CC-BY-NC-", "CC-BY-SA-", "CC-BY-ND-", "ODbL-", "GFDL-", "OpenRAIL",
    "RAIL-", "Llama-", "Gemma-", "Meta-", "LicenseRef-",
)
HARD_DENIED_SPDX_EXACT: frozenset[str] = frozenset({"UNLICENSED", "PROPRIETARY", "NOASSERTION", "NONE", "PUBLIC-DOMAIN"})
BANNED_PACKAGE_EXACT: frozenset[str] = frozenset({
    "tqdm", "certifi", "pynvml", "nvidia-ml-py", "mkl", "mkl-service",
    "intel-openmp", "forgather", "mergekit", "torf", "mktorrent", "crowdgpt",
    "hypercore", "hyperswarm", "hyperdrive", "hyperblobs", "hyperbee",
    "hyperdb", "autobase", "corestore", "hyperdht", "bare", "pear",
    "rocksdb-native", "udx-native", "sodium-native", "zeroconf", "anthropic", "openai",
})
BANNED_PACKAGE_PREFIXES: tuple[str, ...] = ("nvidia-", "cupy-", "@qvac/", "qvac", "intel-mkl", "mkl-")
BANNED_NATIVE_LIBRARY_PREFIXES: tuple[str, ...] = (
    "libcuda", "libcudart", "libnvidia-ml", "libcublas", "libcudnn", "libmkl", "mkl_rt",
    "libiomp5", "libnccl", "nccl", "amdhip64", "nvml.dll", "nvcuda.dll", "cudart",
    "cublas", "cudnn", "libcrypto.so.1", "libssl.so.1", "libcrypto.1.1", "libssl.1.1",
)
BANNED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({
    ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".bin", ".mar", ".joblib", ".dill",
    ".cloudpickle", ".npy", ".npz", ".zip", ".tar", ".gz", ".bz2", ".xz", ".zst",
    ".whl", ".so", ".pyd", ".dll", ".dylib", ".exe",
})
