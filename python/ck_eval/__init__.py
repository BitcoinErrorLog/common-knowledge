# SPDX-License-Identifier: Apache-2.0
"""Common Knowledge Wave 1E evaluation, sandbox, decontamination, and Track C drill package."""

from __future__ import annotations

from ck_eval.benchmark import (
    EvalGateError, SuiteManifestError, bencode, build_signed_documentation_bundle_release,
    build_signed_reproduction_attestation, compute_bep52_v2_infohash, compute_latency_metrics,
    compute_pool_seal_hash, evaluate_ol10_gate, resolve_schemas_dir, sign_pool_seal_envelope,
    validate_benchmark_suite, verify_pool_seal_envelope,
)
from ck_eval.decontaminate import (
    Budget, DecontaminationIndex, ScrubFinding, check_decontamination, compute_unicode16_tables_blake3,
    get_bip39_word_to_idx, normalize_code_tokens, preview_scrub, scan_file_safe, scrub_text, winnow_fingerprints,
)
from ck_eval.drill import (
    DEFAULT_MAX_DRILL_AGE_SECONDS, DrillConfig, DrillContractError, DrillScorecard, bind_drill_receipts, build_signed_fork_record,
    build_signed_host_isolation_attestation, build_signed_operator_fork_approval,
    compute_c01_receipt_blake3, compute_c07_task_receipts_blake3, compute_host_isolation_attestation_blake3, generate_dnsmasq_config, generate_nftables_ruleset,
    generate_step0_script, parse_nft_blocked_sets, parse_nft_json_counters, verify_cold_cache_attestation,
    verify_drill_receipts, verify_drill_report, verify_fork_record_and_observer_approval,
    verify_host_isolation_attestation, verify_nft_drop_deltas,
)
from ck_eval.mcnemar import (
    BootstrapCI, McNemarResult, PowerPoint, cluster_bootstrap_ci,
    exact_mcnemar_fraction, exact_mcnemar_test, pool_c_regression_rejection_prob, trinomial_mcnemar_power,
)
from ck_eval.sandbox import (
    OracleManifest, SandboxCommandPlan, SandboxConfig, SandboxExecutionReceipt, SandboxSecurityError,
    build_sandbox_plan, compute_verdict_hmac, derive_sandbox_receipt_outcome, evaluate_pure_cpu_host_oracle, evaluate_synthetic_batch,
    execute_sandbox_plan, inspect_image_digest, open_regular_nofollow, read_verdict_file_nofollow,
    scrub_patch_4view, sign_sandbox_receipt, snapshot_oracle_digests, validate_verifier_security_config,
    verify_authenticated_verdict, verify_oracle_integrity, verify_sandbox_receipt,
    write_regular_nofollow, write_verdict_atomic_nofollow,
)

__all__ = [
    "BootstrapCI", "Budget", "DEFAULT_MAX_DRILL_AGE_SECONDS", "DecontaminationIndex", "DrillConfig", "DrillContractError",
    "DrillScorecard", "EvalGateError", "McNemarResult", "OracleManifest", "PowerPoint",
    "SandboxCommandPlan", "SandboxConfig", "SandboxExecutionReceipt", "SandboxSecurityError",
    "ScrubFinding", "SuiteManifestError", "bencode", "bind_drill_receipts", "build_sandbox_plan",
    "build_signed_documentation_bundle_release", "build_signed_fork_record",
    "build_signed_host_isolation_attestation", "build_signed_operator_fork_approval",
    "build_signed_reproduction_attestation", "check_decontamination", "cluster_bootstrap_ci",
    "compute_bep52_v2_infohash", "compute_c01_receipt_blake3", "compute_c07_task_receipts_blake3", "compute_host_isolation_attestation_blake3", "compute_latency_metrics", "compute_pool_seal_hash",
    "compute_unicode16_tables_blake3", "compute_verdict_hmac", "derive_sandbox_receipt_outcome", "evaluate_ol10_gate",
    "evaluate_pure_cpu_host_oracle", "evaluate_synthetic_batch", "exact_mcnemar_fraction",
    "exact_mcnemar_test", "execute_sandbox_plan", "generate_dnsmasq_config",
    "generate_nftables_ruleset", "generate_step0_script", "get_bip39_word_to_idx",
    "inspect_image_digest", "normalize_code_tokens", "open_regular_nofollow",
    "parse_nft_blocked_sets", "parse_nft_json_counters", "pool_c_regression_rejection_prob",
    "preview_scrub", "read_verdict_file_nofollow", "resolve_schemas_dir", "scan_file_safe",
    "scrub_patch_4view", "scrub_text", "sign_pool_seal_envelope", "sign_sandbox_receipt",
    "snapshot_oracle_digests", "trinomial_mcnemar_power", "validate_benchmark_suite",
    "validate_verifier_security_config", "verify_authenticated_verdict", "verify_cold_cache_attestation",
    "verify_drill_receipts", "verify_drill_report", "verify_fork_record_and_observer_approval",
    "verify_host_isolation_attestation", "verify_nft_drop_deltas", "verify_oracle_integrity",
    "verify_pool_seal_envelope", "verify_sandbox_receipt", "winnow_fingerprints",
    "write_regular_nofollow", "write_verdict_atomic_nofollow",
]
