# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge Wave 1E evaluation harness and rootless two-container sandbox package."""

from __future__ import annotations

from ck_eval.benchmark import (
    EvalGateError, SuiteManifestError, bencode, build_signed_documentation_bundle_release,
    build_signed_reproduction_attestation, compute_bep52_v2_infohash, compute_pool_seal_hash,
    evaluate_ol10_gate, resolve_schemas_dir, sign_pool_seal_envelope, validate_benchmark_suite,
    verify_pool_seal_envelope,
)
from ck_eval.mcnemar import (
    BootstrapCI, McNemarResult, PowerPoint, cluster_bootstrap_ci,
    exact_mcnemar_fraction, exact_mcnemar_test, pool_c_regression_rejection_prob, trinomial_mcnemar_power,
)
from ck_eval.sandbox import (
    OracleManifest, SandboxCommandPlan, SandboxConfig, SandboxExecutionReceipt, SandboxSecurityError,
    build_sandbox_plan, compute_verdict_hmac, evaluate_synthetic_batch, execute_sandbox_plan,
    inspect_image_digest, open_regular_nofollow, scrub_patch_4view, sign_sandbox_receipt,
    snapshot_oracle_digests, validate_verifier_security_config, verify_authenticated_verdict,
    verify_oracle_integrity, verify_sandbox_receipt, write_regular_nofollow,
)

__all__ = [
    "BootstrapCI", "EvalGateError", "McNemarResult", "OracleManifest", "PowerPoint",
    "SandboxCommandPlan", "SandboxConfig", "SandboxExecutionReceipt", "SandboxSecurityError",
    "SuiteManifestError", "bencode", "build_sandbox_plan", "build_signed_documentation_bundle_release",
    "build_signed_reproduction_attestation", "cluster_bootstrap_ci", "compute_bep52_v2_infohash",
    "compute_pool_seal_hash", "compute_verdict_hmac", "evaluate_ol10_gate", "evaluate_synthetic_batch",
    "exact_mcnemar_fraction", "exact_mcnemar_test", "execute_sandbox_plan", "inspect_image_digest",
    "open_regular_nofollow", "pool_c_regression_rejection_prob", "resolve_schemas_dir",
    "scrub_patch_4view", "sign_pool_seal_envelope", "sign_sandbox_receipt", "snapshot_oracle_digests",
    "trinomial_mcnemar_power", "validate_benchmark_suite", "validate_verifier_security_config",
    "verify_authenticated_verdict", "verify_oracle_integrity", "verify_pool_seal_envelope",
    "verify_sandbox_receipt", "write_regular_nofollow",
]
