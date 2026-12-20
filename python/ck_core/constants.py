# SPDX-License-Identifier: Apache-2.0
"""Authoritative OL9 three-ring license, namespace, and security constants."""

from __future__ import annotations

PUB_NAMESPACE = "/pub/common-knowledge/v1/"
PRIV_NAMESPACE = "/priv/common-knowledge/v1/"

RECORD_SIG_DOMAIN = b"common-knowledge-record-v1\x00"
DELEGATION_SIG_DOMAIN = b"common-knowledge-delegation-v1\x00"
METADATA_TORRENT_SIG_DOMAIN = b"common-knowledge-metadata-torrent-v1\x00"
MIRROR_CHALLENGE_SIG_DOMAIN = b"common-knowledge-mirror-challenge-v1\x00"

MAX_STORAGE_PATH_BYTES = 964
MAX_URI_CODEPOINTS = 1024
COMPACT_RECORD_MAX_BYTES = 65_536
MANIFEST_RECORD_MAX_BYTES = 524_288
SAFETENSORS_HEADER_HARD_CAP = 104_857_600

# Ring 1: First-party code and trained weights in BitcoinErrorLog/common-knowledge.
FIRST_PARTY_SPDX: tuple[str, ...] = ("Apache-2.0",)

# Ring 2A: Exact 12-item third_party_code_spdx allowlist (OL9).
THIRD_PARTY_CODE_SPDX: tuple[str, ...] = (
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "Zlib",
    "Unicode-3.0",
    "BSL-1.0",
    "PostgreSQL",
    "PSF-2.0",
    "curl",
)

# Ring 2B: Exact 12-item dataset_and_base_weights_spdx allowlist (OL9).
DATASET_AND_BASE_WEIGHTS_SPDX: tuple[str, ...] = (
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "0BSD",
    "Unlicense",
    "CC0-1.0",
    "PDM-1.0",
    "CC-BY-3.0",
    "CC-BY-4.0",
    "ODC-By-1.0",
    "CDLA-Permissive-2.0",
)

# Public-domain provenance codes (separate from SPDX license identifiers).
PUBLIC_DOMAIN_PROVENANCE: tuple[str, ...] = (
    "us_gov_work",
    "copyright_expired",
    "cc0_dedication",
    "pdm_1_0",
)

ALLOWED_SPDX_EXCEPTIONS: frozenset[str] = frozenset({"LLVM-exception"})

# Hard-denied SPDX prefixes (note: BUSL- is banned while Boost BSL-1.0 is permitted).
HARD_DENIED_SPDX_PREFIXES: tuple[str, ...] = (
    "MPL-",
    "GPL-",
    "LGPL-",
    "AGPL-",
    "SSPL-",
    "EPL-",
    "CDDL-",
    "BUSL-",
    "CC-BY-NC-",
    "CC-BY-SA-",
    "CC-BY-ND-",
    "ODbL-",
    "GFDL-",
    "OpenRAIL",
    "RAIL-",
    "Llama-",
    "Gemma-",
    "Meta-",
    "LicenseRef-",
)

HARD_DENIED_SPDX_EXACT: frozenset[str] = frozenset(
    {
        "UNLICENSED",
        "PROPRIETARY",
        "NOASSERTION",
        "NONE",
        "PUBLIC-DOMAIN",
    }
)

# Explicitly banned packages in Ring 1/2 lockfiles (OL0, OL4, OL5, OL9).
BANNED_PACKAGE_EXACT: frozenset[str] = frozenset(
    {
        "tqdm",
        "certifi",
        "pynvml",
        "nvidia-ml-py",
        "mkl",
        "mkl-service",
        "intel-openmp",
        "forgather",
        "mergekit",
        "torf",
        "mktorrent",
        "crowdgpt",
        "hyperswarm",
        "hyperdrive",
        "hyperblobs",
        "corestore",
        "hyperdht",
        "rocksdb-native",
        "udx-native",
        "sodium-native",
        "zeroconf",
        "anthropic",
        "openai",
    }
)

BANNED_PACKAGE_PREFIXES: tuple[str, ...] = (
    "nvidia-",
    "cupy-",
    "@qvac/",
    "intel-mkl",
    "mkl-",
)

# Banned native libraries inside Ring 1/2 ELF DT_NEEDED, dlopen, and /proc/self/maps.
BANNED_NATIVE_LIBRARY_PREFIXES: tuple[str, ...] = (
    "libcuda",
    "libcudart",
    "libnvidia-ml",
    "libcublas",
    "libcudnn",
    "libmkl",
    "libnccl",
    "nccl",
    "libcrypto.so.1",
    "libssl.so.1",
)

# Hard-banned file extensions in repository and release artifact bundles.
BANNED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".joblib",
        ".dill",
        ".cloudpickle",
        ".npz",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".zst",
        ".whl",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
    }
)
