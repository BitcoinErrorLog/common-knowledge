# SPDX-License-Identifier: Apache-2.0
"""Track C Credible-Exit Step 0 emitter, signed HostIsolationAttestation/ForkRecord/OperatorForkApproval, and C-01..C-07 verifier."""

from __future__ import annotations

import copy, hmac, ipaddress, math, re, secrets, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.constants import A_V4_NEG_MIN_SHIFT, RECORD_SIG_DOMAIN
from ck_core.contract_gen import EXPECTED_SCHEMA_FILENAMES, build_schema_registry, make_ecma_validator
from ck_core.crypto import (
    MIN_TIMESTAMP_MICROS, CryptoContractError, b64url_encode_nopad, decode_canonical_ed25519_sig,
    ed25519_pubkey_from_seed, ed25519_sign, ed25519_verify_strict, record_canonical_blake3,
    verify_public_record_signature, verify_publisher_authorization, z32_decode, z32_encode,
)
from ck_core.jcs import JsonContractError, assert_ijson_safe_integers, canonicalize_jcs, loads_strict_ijson
from ck_core.paths import CROCKFORD_ALPHABET, build_common_knowledge_uri, build_fork_path
from ck_eval.benchmark import resolve_schemas_dir
from ck_eval.sandbox import SandboxSecurityError, derive_sandbox_receipt_outcome, verify_sandbox_receipt

OPERATOR_APPROVAL_SIG_DOMAIN = b"common-knowledge-fork-approval-v1\x00"
HOST_ISOLATION_SIG_DOMAIN = b"common-knowledge-host-isolation-v1\x00"
DRILL_GATE_RECEIPT_SIG_DOMAIN = b"common-knowledge-drill-gate-receipt-v1\x00"
DRILL_BUNDLE_SIG_DOMAIN = b"common-knowledge-drill-bundle-v1\x00"

SYNONYM_DOMAINS: tuple[str, ...] = (
    "homeserver.pubky.app", "nexus.pubky.app", "nexus-scout.pubky.app",
    "pkarr.pubky.app", "pkarr.pubky.org", "relay.pkarr.org",
    "pubky.app", "pubky.org", "pkarr.org", "synonym.to",
    "staging.pubky.app", "dispatch.staging.pubky.app",
)
HUGGINGFACE_DOMAINS: tuple[str, ...] = ("huggingface.co", "hf.co", "cdn-lfs.huggingface.co", "cdn-lfs-us-1.huggingface.co", "cdn-lfs.hf.co")
TETHER_QVAC_DOMAINS: tuple[str, ...] = ("tether.io", "qv.ac", "www.qv.ac", "qvac.tether.io", "registry.qvac.tether.io")
EXTERNAL_CATALOG_DOMAINS: tuple[str, ...] = ("pypi.org", "files.pythonhosted.org", "crates.io", "index.crates.io", "static.crates.io", "registry.npmjs.org")
SINKHOLE_ROOT_DOMAINS: tuple[str, ...] = (
    "homeserver.pubky.app", "nexus.pubky.app", "pkarr.pubky.app", "pkarr.pubky.org", "relay.pkarr.org",
    "pubky.app", "pubky.org", "pkarr.org", "synonym.to", "huggingface.co", "hf.co",
    "tether.io", "qv.ac", "pypi.org", "files.pythonhosted.org", "crates.io", "index.crates.io",
    "static.crates.io", "registry.npmjs.org",
)
ALL_BLOCKED_DOMAINS: tuple[str, ...] = tuple(dict.fromkeys((*SYNONYM_DOMAINS, *HUGGINGFACE_DOMAINS, *TETHER_QVAC_DOMAINS, *EXTERNAL_CATALOG_DOMAINS)))
REQUIRED_BLOCKED_PORTS: tuple[int, ...] = (53, 853, 80, 443, 3128, 8080, 1080)
REQUIRED_COLD_CACHE_DIRS: tuple[str, ...] = ("~/.cache/huggingface", "~/.cache/pip", "~/.cargo/registry", "~/.npm", "$CK_HOME/store")
REQUIRED_GATES: tuple[str, ...] = ("C-01", "C-02", "C-03", "C-04", "C-05", "C-06", "C-07")
ALLOWED_FORK_REASON_CODES: frozenset[str] = frozenset({"infrastructure_outage", "credible_exit_drill"})
LOCKED_PARITY_LIMITS: dict[str, dict[str, float]] = {
    "same_arch_deterministic": {"step1_rel": 1e-5, "step1_abs": 5e-5, "mean_rel": 1e-4, "mean_abs": 5e-4, "max_rel": 5e-4, "max_abs": 2e-3},
    "heterogeneous_accel": {"step1_rel": 2e-3, "step1_abs": 1e-2, "mean_rel": 5e-3, "mean_abs": 2e-2, "max_rel": 1e-2, "max_abs": 4e-2},
}
_HOST_ISO_KEYS: frozenset[str] = frozenset({
    "schema_version", "captured_at", "signer_pubkey", "step0_dns_snapshot", "snapshot_blake3",
    "sysctl_disable_ipv6", "nft_drop_proof", "cold_cache_attestation", "sig",
})
_OBS_APPROVAL_KEYS: frozenset[str] = frozenset({
    "schema_version", "observer_pubkey", "approved_at", "observer_state_before", "observer_state_after",
    "explicit_operator_approval", "approved_fork_uri", "approved_fork_blake3",
    "pkarr_resolved_independently", "synonym_relays_used", "silent_paykit_transfer", "signature",
})
_SIG_ENVELOPE_KEYS: frozenset[str] = frozenset({"alg", "signer", "canonicalization", "canonical_storage_path", "payload_blake3", "sig"})
_CHAIN_SCHEMA_MAP: dict[str, str] = {
    "parent_project": "common-knowledge.project.v1.schema.json",
    "parent_experiment": "common-knowledge.experiment.v1.schema.json",
    "parent_checkpoint": "common-knowledge.checkpoint.v1.schema.json",
    "new_project": "common-knowledge.project.v1.schema.json",
    "new_experiment": "common-knowledge.experiment.v1.schema.json",
    "new_checkpoint": "common-knowledge.checkpoint.v1.schema.json",
    "new_attestation": "common-knowledge.attestation.v1.schema.json",
    "new_release": "common-knowledge.release.v1.schema.json",
    "new_dataset": "common-knowledge.dataset.v1.schema.json",
}
_DOMAIN_RE, _DIGEST_RE = re.compile(r"\A[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+\Z"), re.compile(r"\Asha256:[0-9a-f]{64}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_DRILL_NONCE_RE = re.compile(r"\A[0-9a-f]{32,128}\Z")
_GATE_SIG_KEYS: frozenset[str] = frozenset({"alg", "signer", "canonicalization", "sig"})
_BUNDLE_SIG_KEYS: frozenset[str] = frozenset({
    "schema_version", "c01_attestation_blake3", "drill_run_nonce", "signed_at",
    "gate_digests", "alg", "signer", "canonicalization", "sig",
})
_BOUND_GATES: tuple[str, ...] = ("C-02", "C-03", "C-04", "C-05", "C-06", "C-07")
MAX_FUTURE_SKEW_MICROS: int = 60 * 1_000_000
DEFAULT_MAX_DRILL_AGE_SECONDS: int = 86_400


class DrillContractError(ValueError):
    """Raised when Track C drill config, ruleset, HostIsolationAttestation, ForkRecord, or approval fails."""


def _assert_safe_signed(value: Mapping[str, Any]) -> None:
    try:
        assert_ijson_safe_integers(value)
    except JsonContractError as exc:
        raise DrillContractError(str(exc)) from exc


@dataclass(frozen=True)
class DrillConfig:
    orig_coordinator_ipv4: str
    orig_homeserver_ipv4s: tuple[str, ...]
    allowed_mirror_ipv4s: tuple[str, ...]
    orig_coordinator_ipv6: str | None = None
    orig_homeserver_ipv6s: tuple[str, ...] = ()
    allowed_mirror_ipv6s: tuple[str, ...] = ()
    orig_coordinator_domain: str | None = None
    allowed_mirror_domains: tuple[str, ...] = ()
    blocked_ipv4_extras: tuple[str, ...] = ()
    blocked_ipv6_extras: tuple[str, ...] = ()
    upstream_resolver_ipv4: str = "127.0.0.53"
    disable_ipv6: bool = False
    probe_v6_subnet: str = "fd00:c006::/64"

    def all_blocked_v4(self) -> tuple[str, ...]:
        return tuple(sorted({str(ipaddress.IPv4Address(ip)) for ip in (self.orig_coordinator_ipv4, *self.orig_homeserver_ipv4s, *self.blocked_ipv4_extras)}))

    def all_blocked_v6(self) -> tuple[str, ...]:
        raw = [*([] if self.orig_coordinator_ipv6 is None else [self.orig_coordinator_ipv6]), *self.orig_homeserver_ipv6s, *self.blocked_ipv6_extras]
        return tuple(sorted({str(ipaddress.IPv6Address(ip)) for ip in raw}))

    def all_allowed_v4(self) -> tuple[str, ...]:
        return tuple(sorted({str(ipaddress.IPv4Address(ip)) for ip in self.allowed_mirror_ipv4s}))

    def all_allowed_v6(self) -> tuple[str, ...]:
        return tuple(sorted({str(ipaddress.IPv6Address(ip)) for ip in self.allowed_mirror_ipv6s}))

    def required_sinkhole_domains(self) -> tuple[str, ...]:
        doms = list(SINKHOLE_ROOT_DOMAINS)
        if self.orig_coordinator_domain and (d := _validate_domain(self.orig_coordinator_domain, "orig_coordinator_domain")) not in doms:
            doms.append(d)
        return tuple(doms)


@dataclass(frozen=True)
class DrillScorecard:
    passed: bool
    gates: dict[str, bool]
    errors: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "gates": dict(self.gates), "errors": {k: list(v) for k, v in self.errors.items()}}


def _validate_domain(dom: str, label: str) -> str:
    norm = dom.strip().lower().rstrip(".")
    if not _DOMAIN_RE.match(norm):
        raise DrillContractError(f"invalid {label} domain: {dom!r}")
    return norm


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_drill_config(config: DrillConfig) -> None:
    if not isinstance(config.disable_ipv6, bool):
        raise DrillContractError("DrillConfig.disable_ipv6 must be a boolean")
    try:
        ipaddress.IPv4Address(config.upstream_resolver_ipv4)
        bv4, av4, bv6, av6 = set(config.all_blocked_v4()), set(config.all_allowed_v4()), set(config.all_blocked_v6()), set(config.all_allowed_v6())
        ipaddress.IPv6Network(config.probe_v6_subnet, strict=True)
    except ValueError as exc:
        raise DrillContractError(f"invalid IP/subnet in DrillConfig: {exc}") from exc
    if not bv4 or not av4:
        raise DrillContractError("blocked_v4 and allowed_mirror_ipv4s must be non-empty")
    if bv4 & av4 or bv6 & av6:
        raise DrillContractError("allowed mirror IPs overlap blocked IPs")
    if not config.disable_ipv6 and not bv6:
        raise DrillContractError("IPv6 enabled (disable_ipv6=False) but blocked_v6 is empty")
    roots = list(config.required_sinkhole_domains())
    for ad in config.allowed_mirror_domains:
        norm = _validate_domain(ad, "allowed_mirror_domain")
        if any(norm == r or norm.endswith("." + r) for r in roots):
            raise DrillContractError(f"allowed_mirror_domain {norm!r} matches sinkholed domain")


def generate_dnsmasq_config(config: DrillConfig) -> str:
    validate_drill_config(config)
    lines = [
        "# SPDX-License-Identifier: Apache-2.0", "no-resolv", "no-poll", "listen-address=127.0.0.1", "bind-interfaces",
        *(f"address=/{dom}/" for dom in config.required_sinkhole_domains()),
        *(f"server=/{_validate_domain(ad, 'allowed_mirror_domain')}/{config.upstream_resolver_ipv4}" for ad in config.allowed_mirror_domains),
    ]
    return "\n".join(lines) + "\n"


def generate_nftables_ruleset(config: DrillConfig) -> str:
    validate_drill_config(config)
    bv4, bv6, av4, av6 = ", ".join(config.all_blocked_v4()), ", ".join(config.all_blocked_v6()), ", ".join(config.all_allowed_v4()), ", ".join(config.all_allowed_v6())

    def _chain(ch: str) -> list[str]:
        rules = [
            '        oifname "lo" accept',
            f'        ip daddr @blocked_v4 counter drop comment "ck_{ch}_blocked_v4"',
            f'        ip6 daddr @blocked_v6 counter drop comment "ck_{ch}_blocked_v6"',
        ]
        if config.disable_ipv6:
            rules.append(f'        meta nfproto ipv6 counter drop comment "ck_{ch}_drop_all_v6"')
        rules.extend([
            f'        ip daddr != 127.0.0.1 udp dport {{ 53, 853 }} counter drop comment "ck_{ch}_block_ext_dns_udp"',
            f'        ip daddr != 127.0.0.1 tcp dport {{ 53, 853 }} counter drop comment "ck_{ch}_block_ext_dns_tcp"',
            f'        meta nfproto ipv6 udp dport {{ 53, 853 }} counter drop comment "ck_{ch}_block_ext_dns_v6_udp"',
            f'        meta nfproto ipv6 tcp dport {{ 53, 853 }} counter drop comment "ck_{ch}_block_ext_dns_v6_tcp"',
            "        ip daddr @allowed_https_v4 tcp dport { 80, 443 } accept",
            "        ip6 daddr @allowed_https_v6 tcp dport { 80, 443 } accept",
            f'        tcp dport {{ 80, 443, 3128, 8080, 1080 }} counter drop comment "ck_{ch}_drop_http_proxy_tcp"',
            f'        udp dport {{ 80, 443, 3128, 8080, 1080 }} counter drop comment "ck_{ch}_drop_http_proxy_udp"',
        ])
        return rules

    return "\n".join([
        "#!/usr/sbin/nft -f", "# SPDX-License-Identifier: Apache-2.0", "table inet ck_drill {",
        f"    set blocked_v4 {{ type ipv4_addr; flags interval; elements = {{ {bv4} }} }}",
        f"    set blocked_v6 {{ type ipv6_addr; flags interval; {('elements = { ' + bv6 + ' }') if bv6 else ''} }}",
        f"    set allowed_https_v4 {{ type ipv4_addr; flags interval; elements = {{ {av4} }} }}",
        f"    set allowed_https_v6 {{ type ipv6_addr; flags interval; {('elements = { ' + av6 + ' }') if av6 else ''} }}",
        "    chain output {", "        type filter hook output priority 0; policy accept;", *_chain("output"), "    }",
        "    chain forward {", "        type filter hook forward priority 0; policy accept;", *_chain("forward"), "    }",
        "}",
    ]) + "\n"


def generate_step0_script(config: DrillConfig) -> str:
    """Emit executable Step 0 script resolving all blocked domains, probing sinkhole, and using --pull=never probes."""
    dnsmasq_conf, nft_ruleset = generate_dnsmasq_config(config), generate_nftables_ruleset(config)
    all_doms = list(ALL_BLOCKED_DOMAINS)
    if config.orig_coordinator_domain and (d := _validate_domain(config.orig_coordinator_domain, "orig_coordinator_domain")) not in all_doms:
        all_doms.append(d)
    dom_arr = " ".join(f'"{d}"' for d in all_doms)
    bv4_arr = " ".join(f'"{ip}"' for ip in config.all_blocked_v4())
    bv6_arr = " ".join(f'"{ip}"' for ip in config.all_blocked_v6())

    return "\n".join([
        "#!/usr/bin/env bash", "# SPDX-License-Identifier: Apache-2.0", "set -euo pipefail",
        "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY",
        'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 DO_NOT_TRACK=1 CK_PKARR_RELAYS="none"',
        f'UPSTREAM_RESOLVER="{config.upstream_resolver_ipv4}"',
        f'DISABLE_IPV6="{"1" if config.disable_ipv6 else "0"}"',
        f"BLOCKED_DOMAINS=({dom_arr})", f"RESOLVED_V4=({bv4_arr})", f"RESOLVED_V6=({bv6_arr})",
        "nft delete table inet ck_drill 2>/dev/null || true",
        'for d in "${BLOCKED_DOMAINS[@]}"; do',
        '  for ip4 in $(dig +short A "${d}" @"${UPSTREAM_RESOLVER}" 2>/dev/null | grep -E "^[0-9]+\\." || true); do RESOLVED_V4+=("${ip4}"); done',
        '  for ip6 in $(dig +short AAAA "${d}" @"${UPSTREAM_RESOLVER}" 2>/dev/null | grep ":" || true); do RESOLVED_V6+=("${ip6}"); done',
        "done",
        "cat > /etc/dnsmasq.d/ck-drill.conf <<'EOF'", dnsmasq_conf.rstrip("\n"), "EOF",
        "systemctl restart dnsmasq",
        "printf 'nameserver 127.0.0.1\\noptions edns0\\n' > /etc/resolv.conf",
        'for d in "${BLOCKED_DOMAINS[@]}"; do',
        '  ans4="$(dig +short @127.0.0.1 A "${d}" | grep -vE "^(0\\.0\\.0\\.0)?$" || true)"',
        '  ans6="$(dig +short @127.0.0.1 AAAA "${d}" | grep -vE "^(::)?$" || true)"',
        '  [ -z "${ans4}" ] && [ -z "${ans6}" ] || { echo "FAIL: dnsmasq sinkhole leaked ${d}" >&2; exit 1; }',
        "done",
        "nft delete table inet ck_drill 2>/dev/null || true",
        "nft -f - <<'EOF'", nft_ruleset.rstrip("\n"), "EOF",
        'mapfile -t UNIQUE_V4 < <(printf "%s\\n" "${RESOLVED_V4[@]}" | sort -u)',
        'for ip4 in "${UNIQUE_V4[@]}"; do nft add element inet ck_drill blocked_v4 "{ ${ip4} }" 2>/dev/null || true; done',
        'mapfile -t UNIQUE_V6 < <(printf "%s\\n" "${RESOLVED_V6[@]}" | sort -u)',
        'for ip6 in "${UNIQUE_V6[@]}"; do [ -n "${ip6}" ] && nft add element inet ck_drill blocked_v6 "{ ${ip6} }" 2>/dev/null || true; done',
        'if [ "${DISABLE_IPV6}" = "1" ]; then sysctl -w net.ipv6.conf.all.disable_ipv6=1 >/dev/null; sysctl -w net.ipv6.conf.default.disable_ipv6=1 >/dev/null; fi',
        'get_drops() { nft -j list table inet ck_drill | python3 -c "import sys,json; d=json.load(sys.stdin); print(sum(e[\'counter\'][\'packets\'] for it in d[\'nftables\'] if \'rule\' in it and it[\'rule\'].get(\'comment\')==sys.argv[1] for e in it[\'rule\'][\'expr\'] if \'counter\' in e))" "$1"; }',
        'for ip4 in "${UNIQUE_V4[@]}"; do',
        '  b="$(get_drops ck_output_blocked_v4)"; nc -4 -z -w 1 "${ip4}" 443 2>/dev/null && exit 1; a="$(get_drops ck_output_blocked_v4)"; [ "${a}" -gt "${b}" ] || exit 1',
        '  fb="$(get_drops ck_forward_blocked_v4)"; podman run --rm --pull=never --network bridge alpine:3.21 sh -c \'nc -n -z -w 1 "$1" 443; rc=$?; [ "$rc" -ne 0 ]\' sh "${ip4}"; fa="$(get_drops ck_forward_blocked_v4)"; [ "${fa}" -gt "${fb}" ] || exit 1',
        "done",
        'if [ "$(sysctl -n net.ipv6.conf.all.disable_ipv6)" != "1" ]; then',
        '  [ "${#UNIQUE_V6[@]}" -gt 0 ] || exit 1',
        "  cleanup_v6_net() { podman network rm -f ck-probe-v6 >/dev/null 2>&1 || true; }",
        "  trap cleanup_v6_net EXIT",
        f"  podman network exists ck-probe-v6 || podman network create --ipv6 --subnet {config.probe_v6_subnet} ck-probe-v6 >/dev/null",
        '  for ip6 in "${UNIQUE_V6[@]}"; do',
        '    [ -n "${ip6}" ] || continue',
        '    b6="$(get_drops ck_output_blocked_v6)"; nc -6 -z -w 1 "${ip6}" 443 2>/dev/null && exit 1; a6="$(get_drops ck_output_blocked_v6)"; [ "${a6}" -gt "${b6}" ] || exit 1',
        '    fb6="$(get_drops ck_forward_blocked_v6)"; podman run --rm --pull=never --network ck-probe-v6 alpine:3.21 sh -c \'nc -n -z -w 1 "$1" 443; rc=$?; [ "$rc" -ne 0 ]\' sh "${ip6}"; fa6="$(get_drops ck_forward_blocked_v6)"; [ "${fa6}" -gt "${fb6}" ] || exit 1',
        "  done",
        "  cleanup_v6_net; trap - EXIT",
        "fi",
        'echo "PASS: Track C Step 0 IPv4 + IPv6 (output + forward) + dnsmasq sinkhole verified"', "",
    ])


def _has_exact_daddr_match(exprs: Sequence[Any], proto: str, set_ref: str) -> bool:
    for e in exprs:
        if not isinstance(e, Mapping) or not isinstance(e.get("match"), Mapping):
            continue
        m = e["match"]
        left = m.get("left")
        payload = left.get("payload") if isinstance(left, Mapping) else None
        if (
            m.get("op") == "==" and m.get("right") == set_ref and isinstance(payload, Mapping)
            and payload.get("protocol") == proto and payload.get("field") == "daddr"
        ):
            return True
    return False


def parse_nft_json_counters(nft_json: Mapping[str, Any]) -> dict[str, int]:
    """Extract packet counters strictly from verified `inet ck_drill` daddr-matched DROP rules."""
    if not isinstance(nft_json, Mapping) or not isinstance(nft_json.get("nftables"), list):
        raise DrillContractError("nftables JSON must contain a 'nftables' array")
    counters: dict[str, int] = {}
    for entry in nft_json["nftables"]:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("rule"), Mapping):
            continue
        rule = entry["rule"]
        if rule.get("family") != "inet" or rule.get("table") != "ck_drill":
            continue
        chain, comment, exprs = rule.get("chain"), rule.get("comment"), rule.get("expr")
        if chain not in {"output", "forward"} or not isinstance(comment, str) or not isinstance(exprs, list):
            continue
        if not comment.startswith(f"ck_{chain}_") or not any(isinstance(e, Mapping) and "drop" in e for e in exprs):
            continue
        if comment.endswith("_blocked_v4") and not _has_exact_daddr_match(exprs, "ip", "@blocked_v4"):
            continue
        if comment.endswith("_blocked_v6") and not _has_exact_daddr_match(exprs, "ip6", "@blocked_v6"):
            continue
        for expr in exprs:
            if isinstance(expr, Mapping) and isinstance(expr.get("counter"), Mapping) and _is_int(expr["counter"].get("packets")) and expr["counter"]["packets"] >= 0:
                counters[comment] = counters.get(comment, 0) + expr["counter"]["packets"]
    return counters


def parse_nft_blocked_sets(nft_json: Mapping[str, Any]) -> dict[str, set[str]]:
    """Extract normalized IPv4/IPv6 members of `inet ck_drill` sets `blocked_v4` and `blocked_v6`."""
    if not isinstance(nft_json, Mapping) or not isinstance(nft_json.get("nftables"), list):
        raise DrillContractError("nftables JSON must contain a 'nftables' array")
    sets: dict[str, set[str]] = {"blocked_v4": set(), "blocked_v6": set()}
    for entry in nft_json["nftables"]:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("set"), Mapping):
            continue
        st = entry["set"]
        if st.get("family") != "inet" or st.get("table") != "ck_drill" or st.get("name") not in sets:
            continue
        name = str(st["name"])
        cls = ipaddress.IPv4Address if name == "blocked_v4" else ipaddress.IPv6Address
        for el in (st.get("elem") or []):
            if isinstance(el, str):
                try: sets[name].add(str(cls(el)))
                except ValueError: pass
    return sets


def _verify_family_probes(
    probes: Any, *, family: str, expected_ips: Sequence[str], errors: list[str],
) -> None:
    if not isinstance(probes, list) or not probes:
        errors.append(f"missing non-empty {family}_probes")
        return
    cls = ipaddress.IPv4Address if family == "ipv4" else ipaddress.IPv6Address
    sfx, set_name = ("v4", "blocked_v4") if family == "ipv4" else ("v6", "blocked_v6")
    out_cmt, fwd_cmt = f"ck_output_blocked_{sfx}", f"ck_forward_blocked_{sfx}"
    probed: set[str] = set()
    prev_out = prev_fwd = -1
    exp_norm = {str(cls(ip)) for ip in expected_ips}

    for p in probes:
        if not isinstance(p, Mapping) or not isinstance(p.get("ip"), str):
            errors.append(f"malformed {family} probe"); continue
        try: ip_str = str(cls(p["ip"]))
        except ValueError: errors.append(f"invalid {family} address {p.get('ip')!r}"); continue
        probed.add(ip_str)
        for label, key, cmt, prev in (("output", "output", out_cmt, prev_out), ("forward", "forward", fwd_cmt, prev_fwd)):
            sub = p.get(key)
            if not isinstance(sub, Mapping) or sub.get("connect_succeeded") is not False:
                errors.append(f"{family} {label} probe missing connect_succeeded=false for {ip_str}"); continue
            if "before_nft_json" not in sub or "after_nft_json" not in sub:
                errors.append(f"{family} {label} missing before/after nft JSON for {ip_str}"); continue
            try:
                bc, ac = parse_nft_json_counters(sub["before_nft_json"]), parse_nft_json_counters(sub["after_nft_json"])
                b_sets, a_sets = parse_nft_blocked_sets(sub["before_nft_json"]), parse_nft_blocked_sets(sub["after_nft_json"])
            except DrillContractError as exc:
                errors.append(f"{family} {label} invalid nft JSON: {exc}"); continue
            if not exp_norm.issubset(b_sets[set_name]) or not exp_norm.issubset(a_sets[set_name]):
                errors.append(f"{family} {label} nft set @{set_name} missing canonical/dynamic blocked IPs for {ip_str}")
            if cmt not in bc or cmt not in ac or ac[cmt] <= bc[cmt] or bc[cmt] < prev:
                errors.append(f"{cmt} non-monotonic or <=0 daddr-matched DROP delta for {ip_str}")
            elif label == "output":
                prev_out = ac[cmt]
            else:
                prev_fwd = ac[cmt]
    for missing in sorted(exp_norm - probed):
        errors.append(f"missing {family} DROP proof for blocked endpoint {missing}")


def verify_nft_drop_deltas(
    proof: Mapping[str, Any], *, expected_blocked_v4: Sequence[str], expected_blocked_v6: Sequence[str] = (),
    required_sinkhole_domains: Sequence[str] = SINKHOLE_ROOT_DOMAINS, expected_ipv6_disabled: bool | None = None,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(proof, Mapping) or not expected_blocked_v4:
        return False, ["nft_drop_proof must be a mapping and expected_blocked_v4 must be non-empty"]
    ipv6_dis = proof.get("ipv6_disabled")
    if not isinstance(ipv6_dis, bool):
        return False, ["nft_drop_proof.ipv6_disabled must be a boolean"]
    if expected_ipv6_disabled is not None and ipv6_dis is not expected_ipv6_disabled:
        errors.append(f"nft_drop_proof.ipv6_disabled ({ipv6_dis}) != config.disable_ipv6 ({expected_ipv6_disabled})")

    sink_q = proof.get("sinkhole_queries")
    if not isinstance(sink_q, Mapping):
        errors.append("nft_drop_proof missing sinkhole_queries")
    else:
        for dom in required_sinkhole_domains:
            rec = sink_q.get(dom)
            if not isinstance(rec, Mapping) or rec.get("sinkholed") is not True:
                errors.append(f"dnsmasq sinkhole query missing/failed for {dom!r}")
                continue
            ips = rec.get("resolved_ips", [])
            if not isinstance(ips, list) or any(str(ip) not in {"0.0.0.0", "::"} for ip in ips):
                errors.append(f"dnsmasq sinkhole leaked routable IP(s) {ips!r} for {dom!r}")

    _verify_family_probes(proof.get("ipv4_probes"), family="ipv4", expected_ips=expected_blocked_v4, errors=errors)
    if not ipv6_dis:
        if not expected_blocked_v6:
            errors.append("IPv6 enabled but expected_blocked_v6 is empty")
        if proof.get("ck_probe_v6_cleaned_up") is not True:
            errors.append("ck-probe-v6 podman network cleanup not verified")
        if expected_blocked_v6:
            _verify_family_probes(proof.get("ipv6_probes"), family="ipv6", expected_ips=expected_blocked_v6, errors=errors)
    return (not errors), errors


def verify_cold_cache_attestation(attestation: Mapping[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(attestation, Mapping):
        return False, ["cold_cache_attestation must be an object"]
    cdirs = attestation.get("cache_dirs")
    if not isinstance(cdirs, Mapping):
        errors.append("cold_cache_attestation missing cache_dirs")
    else:
        for d in REQUIRED_COLD_CACHE_DIRS:
            info = cdirs.get(d)
            if not isinstance(info, Mapping) or info.get("empty") is not True or info.get("file_count") != 0:
                errors.append(f"cold-cache dir {d!r} not verified empty (file_count=0)")
    for flag, exp, msg in (
        ("baked_weights_present", False, "container images contain baked model weights"),
        ("baked_eval_fixtures_present", False, "container images contain baked eval fixtures"),
        ("synonym_tokens_present", False, "Synonym auth tokens present"),
        ("hf_tokens_present", False, "Hugging Face auth tokens present"),
        ("proxy_env_cleared", True, "proxy env vars not cleared"),
    ):
        if attestation.get(flag) is not exp:
            errors.append(msg)
    digests = attestation.get("container_image_digests")
    if not isinstance(digests, list) or not digests or not all(isinstance(d, str) and _DIGEST_RE.match(d) for d in digests):
        errors.append("cold_cache_attestation requires pinned sha256:<64-hex> container_image_digests")
    return (not errors), errors


def build_signed_host_isolation_attestation(
    *, runner_seed_hex: str, captured_at: int, step0_dns_snapshot: Mapping[str, Mapping[str, Sequence[str]]],
    sysctl_disable_ipv6: int, nft_drop_proof: Mapping[str, Any], cold_cache_attestation: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit a closed-world Ed25519-signed HostIsolationAttestation binding Step-0 DNS, sysctl, nft drops, and cold-cache."""
    seed = bytes.fromhex(runner_seed_hex)
    signer = z32_encode(ed25519_pubkey_from_seed(seed))
    snap = {str(d): {"a": list(v.get("a") or ()), "aaaa": list(v.get("aaaa") or ())} for d, v in step0_dns_snapshot.items()}
    unsigned = {
        "schema_version": "common-knowledge.host-isolation-attestation.v1",
        "captured_at": captured_at, "signer_pubkey": signer,
        "step0_dns_snapshot": snap, "snapshot_blake3": blake3.blake3(canonicalize_jcs(snap)).hexdigest(),
        "sysctl_disable_ipv6": sysctl_disable_ipv6, "nft_drop_proof": dict(nft_drop_proof),
        "cold_cache_attestation": dict(cold_cache_attestation),
    }
    _assert_safe_signed(unsigned)
    sig = b64url_encode_nopad(ed25519_sign(seed, HOST_ISOLATION_SIG_DOMAIN + canonicalize_jcs(unsigned)))
    return {**unsigned, "sig": sig}


def verify_host_isolation_attestation(
    attestation: Mapping[str, Any], *, config: DrillConfig, trusted_drill_runner_pubkeys: frozenset[str] | set[str],
) -> tuple[bool, list[str]]:
    """Verify signed HostIsolationAttestation, sysctl parity, dynamic DNS merge, nft daddr/set drops, and cold cache."""
    if not trusted_drill_runner_pubkeys:
        return False, ["trusted_drill_runner_pubkeys must be non-empty (fail-closed)"]
    if not isinstance(attestation, Mapping) or set(attestation.keys()) != _HOST_ISO_KEYS:
        return False, ["HostIsolationAttestation failed closed-world schema key check"]
    errors: list[str] = []
    if attestation["schema_version"] != "common-knowledge.host-isolation-attestation.v1":
        errors.append("invalid HostIsolationAttestation schema_version")
    if not _is_int(attestation["captured_at"]) or attestation["captured_at"] < MIN_TIMESTAMP_MICROS:
        errors.append("invalid HostIsolationAttestation captured_at")
    signer = attestation["signer_pubkey"]
    if not isinstance(signer, str) or signer not in trusted_drill_runner_pubkeys:
        errors.append(f"untrusted drill runner signer_pubkey: {signer!r}")
    else:
        try:
            unsigned = {k: v for k, v in attestation.items() if k != "sig"}
            _assert_safe_signed(unsigned)
            ed25519_verify_strict(z32_decode(signer, 32), decode_canonical_ed25519_sig(str(attestation["sig"])), HOST_ISOLATION_SIG_DOMAIN + canonicalize_jcs(unsigned))
        except Exception as exc:
            errors.append(f"HostIsolationAttestation Ed25519 signature failed: {exc}")

    expected_sysctl = 1 if config.disable_ipv6 else 0
    if not _is_int(attestation["sysctl_disable_ipv6"]) or attestation["sysctl_disable_ipv6"] != expected_sysctl:
        errors.append(f"sysctl_disable_ipv6 ({attestation['sysctl_disable_ipv6']!r}) != expected ({expected_sysctl})")

    snap = attestation["step0_dns_snapshot"]
    dyn_v4, dyn_v6 = set(config.all_blocked_v4()), set(config.all_blocked_v6())
    if not isinstance(snap, Mapping):
        errors.append("step0_dns_snapshot must be an object")
    else:
        if attestation["snapshot_blake3"] != blake3.blake3(canonicalize_jcs(dict(snap))).hexdigest():
            errors.append("step0_dns_snapshot snapshot_blake3 mismatch")
        req_doms = set(config.required_sinkhole_domains()) | set(ALL_BLOCKED_DOMAINS)
        if missing_doms := sorted(req_doms - set(snap.keys())):
            errors.append(f"step0_dns_snapshot missing required blocked domain(s): {missing_doms[:5]}")
        for dom, rec in snap.items():
            if not isinstance(rec, Mapping):
                errors.append(f"malformed step0_dns_snapshot entry for {dom!r}"); continue
            for ip4 in (rec.get("a") or ()):
                try: dyn_v4.add(str(ipaddress.IPv4Address(ip4)))
                except ValueError: errors.append(f"invalid dynamic IPv4 {ip4!r} for {dom!r}")
            for ip6 in (rec.get("aaaa") or ()):
                try: dyn_v6.add(str(ipaddress.IPv6Address(ip6)))
                except ValueError: errors.append(f"invalid dynamic IPv6 {ip6!r} for {dom!r}")

    ok_nft, nft_e = verify_nft_drop_deltas(
        attestation["nft_drop_proof"], expected_blocked_v4=sorted(dyn_v4), expected_blocked_v6=sorted(dyn_v6),
        required_sinkhole_domains=config.required_sinkhole_domains(), expected_ipv6_disabled=config.disable_ipv6,
    )
    if not ok_nft:
        errors.extend(nft_e)
    ok_cc, cc_e = verify_cold_cache_attestation(attestation["cold_cache_attestation"])
    if not ok_cc:
        errors.extend(cc_e)
    return (not errors), errors


def crockford_encode_timestamp_id(unix_micros: int) -> str:
    if not _is_int(unix_micros) or unix_micros < 0:
        raise DrillContractError(f"invalid unix_micros: {unix_micros!r}")
    val = unix_micros << 1
    return "".join(CROCKFORD_ALPHABET[(val >> shift) & 0x1F] for shift in range(60, -1, -5))


def _load_schema_pack(schemas_dir: Path | None = None) -> tuple[dict[str, dict[str, Any]], Any]:
    sdir = resolve_schemas_dir(schemas_dir)
    schemas = {f: loads_strict_ijson((sdir / f).read_text(encoding="utf-8")) for f in EXPECTED_SCHEMA_FILENAMES}
    return schemas, build_schema_registry(schemas)


def build_signed_fork_record(
    *, signing_seed_hex: str, created_at: int, parent_project_slug: str,
    parent_project_uri: str, parent_project_blake3: str, parent_experiment_uri: str, parent_experiment_blake3: str,
    parent_checkpoint_uri: str, parent_checkpoint_blake3: str, parent_bundle_merkle_blake3: str, parent_global_step: int,
    new_project_uri: str, new_project_blake3: str, new_experiment_uri: str, new_experiment_blake3: str,
    new_checkpoint_uri: str, new_checkpoint_blake3: str, reason_code: str, rationale: str,
    inherited_checkpoint_locators: Sequence[Mapping[str, Any]], fork_lineage: Sequence[Mapping[str, Any]] = (),
    sponsorship: Mapping[str, Any] | None = None, schemas_dir: Path | None = None,
) -> dict[str, Any]:
    if reason_code not in ALLOWED_FORK_REASON_CODES:
        raise DrillContractError(f"Track C ForkRecord reason_code must be in {sorted(ALLOWED_FORK_REASON_CODES)}")
    seed = bytes.fromhex(signing_seed_hex)
    author_pk, ts_id = z32_encode(ed25519_pubkey_from_seed(seed)), crockford_encode_timestamp_id(created_at)
    spath = build_fork_path(parent_project_slug, ts_id)
    unsigned: dict[str, Any] = {
        "schema_version": "common-knowledge.fork.v1", "timestamp_id": ts_id, "created_at": created_at, "author_pubkey": author_pk,
        "parent_project_slug": parent_project_slug, "parent_project_uri": parent_project_uri, "parent_project_blake3": parent_project_blake3,
        "parent_experiment_uri": parent_experiment_uri, "parent_experiment_blake3": parent_experiment_blake3,
        "parent_checkpoint_uri": parent_checkpoint_uri, "parent_checkpoint_blake3": parent_checkpoint_blake3,
        "parent_bundle_merkle_blake3": parent_bundle_merkle_blake3, "parent_global_step": parent_global_step,
        "fork_lineage": [dict(x) for x in fork_lineage],
        "new_project_uri": new_project_uri, "new_project_blake3": new_project_blake3,
        "new_experiment_uri": new_experiment_uri, "new_experiment_blake3": new_experiment_blake3,
        "new_checkpoint_uri": new_checkpoint_uri, "new_checkpoint_blake3": new_checkpoint_blake3,
        "reason_code": reason_code, "rationale": rationale,
        "inherited_checkpoint_locators": [dict(loc) for loc in inherited_checkpoint_locators], "license_spdx": "Apache-2.0",
    }
    if sponsorship is not None:
        unsigned["sponsorship"] = dict(sponsorship)
    jcs_b = canonicalize_jcs(unsigned)
    signed = {
        **unsigned,
        "signature": {
            "alg": "Ed25519", "signer": author_pk, "canonicalization": "JCS-RFC8785",
            "canonical_storage_path": spath, "payload_blake3": blake3.blake3(jcs_b).hexdigest(),
            "sig": b64url_encode_nopad(ed25519_sign(seed, RECORD_SIG_DOMAIN + spath.encode("utf-8") + b"\x00" + jcs_b)),
        },
    }
    schemas, reg = _load_schema_pack(schemas_dir)
    make_ecma_validator(schemas["common-knowledge.fork.v1.schema.json"], reg).validate(signed)
    verify_public_record_signature(signed)
    return signed


def build_signed_operator_fork_approval(
    *, observer_seed_hex: str, fork_record: Mapping[str, Any], approved_at: int,
    observer_state_before: str = "PAUSED", observer_state_after: str = "FORKED",
    explicit_operator_approval: bool = True, pkarr_resolved_independently: bool = True,
    synonym_relays_used: bool = False, silent_paykit_transfer: bool = False,
) -> dict[str, Any]:
    seed = bytes.fromhex(observer_seed_hex)
    obs_pk = z32_encode(ed25519_pubkey_from_seed(seed))
    fork_uri = build_common_knowledge_uri(str(fork_record["author_pubkey"]), str(fork_record["signature"]["canonical_storage_path"]))
    unsigned = {
        "schema_version": "common-knowledge.fork-approval.v1", "observer_pubkey": obs_pk, "approved_at": approved_at,
        "observer_state_before": observer_state_before, "observer_state_after": observer_state_after,
        "explicit_operator_approval": explicit_operator_approval, "approved_fork_uri": fork_uri,
        "approved_fork_blake3": record_canonical_blake3(fork_record),
        "pkarr_resolved_independently": pkarr_resolved_independently,
        "synonym_relays_used": synonym_relays_used, "silent_paykit_transfer": silent_paykit_transfer,
    }
    _assert_safe_signed(unsigned)
    sig = b64url_encode_nopad(ed25519_sign(seed, OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(unsigned)))
    return {**unsigned, "signature": {"alg": "Ed25519", "signer": obs_pk, "canonicalization": "JCS-RFC8785", "sig": sig}}


def _rec_uri(rec: Mapping[str, Any]) -> str:
    return build_common_knowledge_uri(str(rec["author_pubkey"]), str(rec["signature"]["canonical_storage_path"]))


def verify_fork_record_and_observer_approval(
    fork_record: Mapping[str, Any], observer_approval: Mapping[str, Any], *,
    authorized_observer_pubkeys: frozenset[str] | set[str],
    record_chain: Mapping[str, Mapping[str, Any]], schemas_dir: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify ForkRecord, full 8-record C-06 chain (Draft 2020-12 schemas + auth + release + launch_gate attestation), and signed OperatorForkApproval."""
    if not authorized_observer_pubkeys:
        return False, ["authorized_observer_pubkeys must be non-empty"]
    if not (isinstance(fork_record, Mapping) and isinstance(observer_approval, Mapping) and isinstance(record_chain, Mapping)):
        return False, ["fork_record, observer_approval, and record_chain must be objects"]

    errors: list[str] = []
    schemas, reg = _load_schema_pack(schemas_dir)

    def _verify_schema_and_sig(rec: Mapping[str, Any], sfile: str, label: str) -> tuple[str, str] | None:
        try:
            make_ecma_validator(schemas[sfile], reg).validate(dict(rec))
            sig = rec.get("signature")
            if not isinstance(sig, Mapping) or set(sig.keys()) != _SIG_ENVELOPE_KEYS:
                raise CryptoContractError("signature failed closed-world 6-key envelope check")
            rb3 = verify_public_record_signature(rec)
            return _rec_uri(rec), rb3
        except Exception as exc:
            errors.append(f"{label} schema/signature failed: {exc}")
            return None

    fork_res = _verify_schema_and_sig(fork_record, "common-knowledge.fork.v1.schema.json", "ForkRecord")
    fork_uri, fork_b3 = fork_res if fork_res else (None, None)
    if fork_record.get("reason_code") not in ALLOWED_FORK_REASON_CODES:
        errors.append(f"ForkRecord reason_code must be in {sorted(ALLOWED_FORK_REASON_CODES)}")
    if fork_record.get("parent_project_uri") == fork_record.get("new_project_uri"):
        errors.append("ForkRecord parent_project_uri must differ from new_project_uri")

    # Walk fork_lineage resolving every referenced ForkRecord URI from lineage_records,
    # validating Draft 2020-12 schema + strict Ed25519 signature, recomputing canonical BLAKE3, and rejecting cycles!
    raw_lin_store = record_chain.get("lineage_records") or {}
    lin_store: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw_lin_store, Mapping):
        lin_store = {str(k): v for k, v in raw_lin_store.items() if isinstance(v, Mapping)}
    elif isinstance(raw_lin_store, list):
        for item in raw_lin_store:
            if isinstance(item, Mapping) and isinstance(item.get("author_pubkey"), str) and isinstance((item.get("signature") or {}).get("canonical_storage_path"), str):
                lin_store[_rec_uri(item)] = item

    seen_u, seen_h = set(), set()
    walk_q: list[tuple[str, str]] = [
        (str(e.get("fork_uri", "")), str(e.get("fork_record_blake3", "")))
        for e in (fork_record.get("fork_lineage") if isinstance(fork_record.get("fork_lineage"), list) else ())
        if isinstance(e, Mapping)
    ]
    while walk_q:
        u, h = walk_q.pop(0)
        if not u or not h or u in seen_u or h in seen_h or u == fork_uri or h == fork_b3:
            errors.append(f"cycle or duplicate in fork_lineage: ({u!r}, {h!r})"); continue
        seen_u.add(u); seen_h.add(h)
        anc = lin_store.get(u)
        if anc is None:
            errors.append(f"fork_lineage referenced ForkRecord URI unresolvable in lineage_records: {u!r}"); continue
        anc_res = _verify_schema_and_sig(anc, "common-knowledge.fork.v1.schema.json", f"fork_lineage[{u!r}]")
        if anc_res is None:
            continue
        anc_uri, anc_b3 = anc_res
        if anc_uri != u or anc_b3 != h or record_canonical_blake3(anc) != h:
            errors.append(f"fork_lineage digest/URI mismatch for {u!r}: expected {h}, got {anc_b3}")
        for parent_e in (anc.get("fork_lineage") if isinstance(anc.get("fork_lineage"), list) else ()):
            if isinstance(parent_e, Mapping):
                pu, ph = str(parent_e.get("fork_uri", "")), str(parent_e.get("fork_record_blake3", ""))
                if pu == fork_uri or ph == fork_b3 or pu == u or ph == h:
                    errors.append(f"cycle detected in ancestor fork_lineage: {pu!r}")
                elif pu not in seen_u:
                    walk_q.append((pu, ph))

    # Verify complete 8-record chain (+ optional new_dataset) against Draft 2020-12 schemas and publisher authority!
    req_keys = ("parent_project", "parent_experiment", "parent_checkpoint", "new_project", "new_experiment", "new_checkpoint", "new_attestation", "new_release")
    verified: dict[str, tuple[Mapping[str, Any], str, str]] = {}
    for k in req_keys:
        rec = record_chain.get(k)
        if not isinstance(rec, Mapping):
            errors.append(f"C-06 record_chain missing required record {k!r}"); continue
        if (vr := _verify_schema_and_sig(rec, _CHAIN_SCHEMA_MAP[k], f"record_chain[{k!r}]")) is not None:
            verified[k] = (rec, vr[0], vr[1])
    if isinstance(record_chain.get("new_dataset"), Mapping):
        _verify_schema_and_sig(record_chain["new_dataset"], _CHAIN_SCHEMA_MAP["new_dataset"], "record_chain['new_dataset']")

    if len(verified) == len(req_keys):
        p_proj, p_proj_u, p_proj_b3 = verified["parent_project"]
        p_exp, p_exp_u, p_exp_b3 = verified["parent_experiment"]
        p_ckpt, p_ckpt_u, p_ckpt_b3 = verified["parent_checkpoint"]
        n_proj, n_proj_u, n_proj_b3 = verified["new_project"]
        n_exp, n_exp_u, n_exp_b3 = verified["new_experiment"]
        n_ckpt, n_ckpt_u, n_ckpt_b3 = verified["new_checkpoint"]
        n_att, _, _ = verified["new_attestation"]
        n_rel, _, _ = verified["new_release"]

        try:
            verify_publisher_authorization(n_ckpt, n_proj, n_exp, parent_checkpoint=p_ckpt, allow_cross_project_fork_anchor=True, parent_project=p_proj, parent_experiment=p_exp)
        except CryptoContractError as exc:
            errors.append(f"new_checkpoint publisher/fork-anchor authorization failed: {exc}")
        try:
            verify_publisher_authorization(n_rel, n_proj, n_exp)
        except CryptoContractError as exc:
            errors.append(f"new_release publisher authorization failed: {exc}")

        if fork_record.get("author_pubkey") not in {n_proj.get("author_pubkey"), n_exp.get("coordinator_pubkey")}:
            errors.append("ForkRecord author_pubkey not authorized by new_project/new_experiment")

        for fn, exp in (
            ("parent_project_uri", p_proj_u), ("parent_project_blake3", p_proj_b3),
            ("parent_experiment_uri", p_exp_u), ("parent_experiment_blake3", p_exp_b3),
            ("parent_checkpoint_uri", p_ckpt_u), ("parent_checkpoint_blake3", p_ckpt_b3),
            ("parent_bundle_merkle_blake3", p_ckpt.get("bundle_merkle_blake3")), ("parent_global_step", p_ckpt.get("global_step")),
            ("new_project_uri", n_proj_u), ("new_project_blake3", n_proj_b3),
            ("new_experiment_uri", n_exp_u), ("new_experiment_blake3", n_exp_b3),
            ("new_checkpoint_uri", n_ckpt_u), ("new_checkpoint_blake3", n_ckpt_b3),
        ):
            if fork_record.get(fn) != exp:
                errors.append(f"ForkRecord.{fn} disagrees with verified record_chain")

        for fn, exp in (
            ("project_uri", n_proj_u), ("project_record_blake3", n_proj_b3),
            ("experiment_uri", n_exp_u), ("experiment_record_blake3", n_exp_b3),
            ("source_checkpoint_uri", n_ckpt_u), ("source_checkpoint_blake3", n_ckpt_b3),
            ("source_bundle_merkle_blake3", n_ckpt.get("bundle_merkle_blake3")),
        ):
            if n_rel.get(fn) != exp:
                errors.append(f"new_release.{fn} disagrees with verified fork chain")

        ct = (n_att.get("checks") or {}).get("continuation_test") if isinstance(n_att.get("checks"), Mapping) else None
        if (
            n_att.get("verdict") != "pass" or n_att.get("target_uri") != n_ckpt_u
            or n_att.get("target_record_blake3") != n_ckpt_b3
            or n_att.get("target_bundle_merkle_blake3") != n_ckpt.get("bundle_merkle_blake3")
            or n_att.get("author_pubkey") == n_ckpt.get("author_pubkey")
            or not isinstance(ct, Mapping) or ct.get("executed") is not True or ct.get("passed") is not True
            or ct.get("test_profile") != "launch_gate" or not (_is_int(ct.get("resumed_steps")) and ct["resumed_steps"] >= 20)
        ):
            errors.append("new_attestation failed non-self, target_bundle_merkle_blake3, or launch_gate resumed_steps>=20 check")

    # Closed-world signed Ed25519 OperatorForkApproval check + approved_at >= fork_record.created_at.
    if set(observer_approval.keys()) != _OBS_APPROVAL_KEYS:
        errors.append("observer_approval failed closed-world schema key check")
    obs_pk = observer_approval.get("observer_pubkey")
    if not isinstance(obs_pk, str) or obs_pk not in authorized_observer_pubkeys:
        errors.append(f"observer_pubkey {obs_pk!r} not authorized")
    elif obs_pk == fork_record.get("author_pubkey"):
        errors.append("observer_pubkey must differ from ForkRecord author_pubkey")
    if not (_is_int(observer_approval.get("approved_at")) and _is_int(fork_record.get("created_at")) and observer_approval["approved_at"] >= fork_record["created_at"]):
        errors.append("observer_approval.approved_at must be integer >= fork_record.created_at")

    sig_obj = observer_approval.get("signature")
    if not isinstance(sig_obj, Mapping) or set(sig_obj.keys()) != {"alg", "signer", "canonicalization", "sig"} or sig_obj.get("alg") != "Ed25519" or sig_obj.get("canonicalization") != "JCS-RFC8785" or sig_obj.get("signer") != obs_pk:
        errors.append("observer_approval missing closed-world Ed25519 signature envelope")
    else:
        try:
            unsigned_app = {k: v for k, v in observer_approval.items() if k != "signature"}
            _assert_safe_signed(unsigned_app)
            ed25519_verify_strict(z32_decode(str(obs_pk), 32), decode_canonical_ed25519_sig(str(sig_obj["sig"])), OPERATOR_APPROVAL_SIG_DOMAIN + canonicalize_jcs(unsigned_app))
        except Exception as exc:
            errors.append(f"observer_approval Ed25519 signature failed: {exc}")

    for k, exp_v, msg in (
        ("schema_version", "common-knowledge.fork-approval.v1", "invalid observer_approval schema_version"),
        ("observer_state_before", "PAUSED", "observer must transition from PAUSED"),
        ("observer_state_after", "FORKED", "observer must transition to FORKED"),
        ("explicit_operator_approval", True, "explicit operator approval mandatory"),
        ("silent_paykit_transfer", False, "silent Paykit transfer forbidden"),
        ("pkarr_resolved_independently", True, "independent ck-dht PKARR required"),
        ("synonym_relays_used", False, "Synonym PKARR relays forbidden"),
    ):
        if observer_approval.get(k) != exp_v:
            errors.append(msg)
    if fork_uri is not None and observer_approval.get("approved_fork_uri") != fork_uri:
        errors.append("observer approved_fork_uri mismatch")
    if fork_b3 is not None and observer_approval.get("approved_fork_blake3") != fork_b3:
        errors.append("observer approved_fork_blake3 mismatch")
    return (not errors), errors


def compute_host_isolation_attestation_blake3(attestation: Mapping[str, Any]) -> str:
    """Compute canonical BLAKE3 digest over a closed-world signed HostIsolationAttestation."""
    if not isinstance(attestation, Mapping) or set(attestation.keys()) != _HOST_ISO_KEYS:
        raise DrillContractError("HostIsolationAttestation failed closed-world schema key check")
    return blake3.blake3(canonicalize_jcs(dict(attestation))).hexdigest()


def _sign_gate_receipt(gid: str, gate_body: Mapping[str, Any], runner_seed_hex: str) -> dict[str, Any]:
    seed = bytes.fromhex(runner_seed_hex)
    signer = z32_encode(ed25519_pubkey_from_seed(seed))
    unsigned = {k: v for k, v in gate_body.items() if k != "gate_signature"}
    _assert_safe_signed(unsigned)
    sig = b64url_encode_nopad(
        ed25519_sign(seed, DRILL_GATE_RECEIPT_SIG_DOMAIN + gid.encode("ascii") + b"\x00" + canonicalize_jcs(unsigned))
    )
    return {"alg": "Ed25519", "signer": signer, "canonicalization": "JCS-RFC8785", "sig": sig}


def _verify_gate_signature(
    gid: str,
    gate_body: Mapping[str, Any],
    trusted_drill_runner_pubkeys: frozenset[str] | set[str],
) -> tuple[bool, str | None]:
    sig_obj = gate_body.get("gate_signature")
    if not isinstance(sig_obj, Mapping) or set(sig_obj.keys()) != _GATE_SIG_KEYS:
        return False, f"{gid}: malformed gate_signature envelope"
    signer = sig_obj.get("signer")
    if (
        sig_obj.get("alg") != "Ed25519"
        or sig_obj.get("canonicalization") != "JCS-RFC8785"
        or not isinstance(signer, str)
        or signer not in trusted_drill_runner_pubkeys
    ):
        return False, f"{gid}: untrusted or invalid gate_signature signer/alg"
    try:
        unsigned = {k: v for k, v in gate_body.items() if k != "gate_signature"}
        _assert_safe_signed(unsigned)
        ed25519_verify_strict(
            z32_decode(signer, 32),
            decode_canonical_ed25519_sig(str(sig_obj["sig"])),
            DRILL_GATE_RECEIPT_SIG_DOMAIN + gid.encode("ascii") + b"\x00" + canonicalize_jcs(unsigned),
        )
    except Exception as exc:
        return False, f"{gid}: gate_signature Ed25519 verification failed: {exc}"
    return True, None


def compute_c01_receipt_blake3(c1_receipt: Mapping[str, Any]) -> str:
    """Compute canonical BLAKE3 digest over the full signed C-01 receipt (outer claims + signature)."""
    if not isinstance(c1_receipt, Mapping) or "gate_signature" not in c1_receipt:
        raise DrillContractError("C-01 receipt must be a mapping containing gate_signature")
    return blake3.blake3(canonicalize_jcs(dict(c1_receipt))).hexdigest()


def _flatten_c07_task_receipts(raw_receipts: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(raw_receipts, Mapping):
        c4096, cmulti = raw_receipts.get("ctx_4096"), raw_receipts.get("multi_ctx")
        if not isinstance(c4096, Sequence) or isinstance(c4096, (str, bytes)) or not isinstance(cmulti, Sequence) or isinstance(cmulti, (str, bytes)):
            raise DrillContractError("c07_task_receipts mapping must provide ctx_4096 and multi_ctx lists")
        flat: list[Mapping[str, Any]] = [*c4096, *cmulti]
    elif isinstance(raw_receipts, Sequence) and not isinstance(raw_receipts, (str, bytes)):
        flat = list(raw_receipts)
    else:
        raise DrillContractError("c07_task_receipts must be a sequence or {ctx_4096, multi_ctx} mapping")
    if not flat or len(flat) > 256:
        raise DrillContractError(f"c07_task_receipts count {len(flat)} out of bounds [1, 256]")
    return flat


def compute_c07_task_receipts_blake3(raw_receipts: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical order-independent BLAKE3 over sorted [task_id, context_length, receipt_canonical_blake3]."""
    entries: list[list[Any]] = []
    seen: set[tuple[str, int]] = set()
    for idx, item in enumerate(_flatten_c07_task_receipts(raw_receipts)):
        if not isinstance(item, Mapping):
            raise DrillContractError(f"c07_task_receipts[{idx}] must be an object")
        tid, ctx = item.get("task_id"), item.get("context_length")
        if not isinstance(tid, str) or not tid or not _is_int(ctx) or ctx <= 0:
            raise DrillContractError(f"c07_task_receipts[{idx}] missing valid task_id/context_length")
        key = (tid, ctx)
        if key in seen:
            raise DrillContractError(f"duplicate C-07 task receipt for {key!r}")
        seen.add(key)
        entries.append([tid, ctx, blake3.blake3(canonicalize_jcs(dict(item))).hexdigest()])
    entries.sort(key=lambda row: (row[0], row[1]))
    return blake3.blake3(canonicalize_jcs(entries)).hexdigest()


def bind_drill_receipts(
    receipts: Mapping[str, Any],
    *,
    runner_seed_hex: str | None = None,
    drill_run_nonce: str | None = None,
    gate_timestamps: Mapping[str, int] | None = None,
    signed_at: int | None = None,
    c07_task_receipts: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Cryptographically bind and sign Track C C-01..C-07 receipts + mandatory bundle_signature."""
    if not isinstance(receipts, Mapping) or not isinstance(receipts.get("C-01"), Mapping):
        raise DrillContractError("receipts must be a mapping containing C-01")
    out: dict[str, Any] = copy.deepcopy(dict(receipts))
    c1 = out["C-01"]
    host_iso_b3 = compute_host_isolation_attestation_blake3(c1.get("host_isolation_attestation") or {})
    base_ts = c1["host_isolation_attestation"].get("captured_at")
    if not _is_int(base_ts) or base_ts < MIN_TIMESTAMP_MICROS:
        raise DrillContractError("C-01 host_isolation_attestation.captured_at must be valid Unix micros")

    nonce = secrets.token_hex(32) if drill_run_nonce is None else drill_run_nonce
    if not isinstance(nonce, str) or not _DRILL_NONCE_RE.match(nonce):
        raise DrillContractError("drill_run_nonce must be 32..128 lowercase hex characters")

    ts_map = dict(gate_timestamps or {})
    c1_ts = ts_map.get("C-01", base_ts)
    if not _is_int(c1_ts) or c1_ts < base_ts:
        raise DrillContractError("C-01 recorded_at must be integer >= host_isolation_attestation.captured_at")
    c1.setdefault("rehearsal_mode", False)
    c1["host_isolation_attestation_blake3"] = host_iso_b3
    c1["drill_run_nonce"] = nonce
    c1["recorded_at"] = c1_ts
    c1.pop("gate_signature", None)
    if runner_seed_hex is not None:
        c1["gate_signature"] = _sign_gate_receipt("C-01", c1, runner_seed_hex)
    c01_signed_b3 = blake3.blake3(canonicalize_jcs(dict(c1))).hexdigest()
    prev_ts = c1_ts

    c07_tr_b3 = compute_c07_task_receipts_blake3(c07_task_receipts) if c07_task_receipts is not None else None
    for gid in _BOUND_GATES:
        sec = out.get(gid)
        if not isinstance(sec, dict):
            raise DrillContractError(f"receipts missing gate object {gid}")
        gts = ts_map.get(gid, prev_ts + 1_000_000)
        if not _is_int(gts) or gts < prev_ts:
            raise DrillContractError(f"{gid} recorded_at ({gts!r}) must be monotonically >= {prev_ts}")
        sec.setdefault("rehearsal_mode", False)
        sec["host_isolation_attestation_blake3"] = host_iso_b3
        sec["c01_attestation_blake3"] = c01_signed_b3
        sec["drill_run_nonce"] = nonce
        sec["recorded_at"] = gts
        if gid == "C-07" and c07_tr_b3 is not None:
            sec["c07_task_receipts_blake3"] = c07_tr_b3
        sec.pop("gate_signature", None)
        prev_ts = gts
        if runner_seed_hex is not None:
            sec["gate_signature"] = _sign_gate_receipt(gid, sec, runner_seed_hex)

    if runner_seed_hex is not None:
        seed = bytes.fromhex(runner_seed_hex)
        signer = z32_encode(ed25519_pubkey_from_seed(seed))
        bundle_ts = prev_ts if signed_at is None else signed_at
        if not _is_int(bundle_ts) or bundle_ts < prev_ts:
            raise DrillContractError(f"bundle signed_at ({bundle_ts!r}) must be integer >= {prev_ts}")
        gate_digests = {gid: blake3.blake3(canonicalize_jcs(out[gid])).hexdigest() for gid in REQUIRED_GATES}
        unsigned_bundle = {
            "schema_version": "common-knowledge.drill-bundle-sig.v1",
            "c01_attestation_blake3": c01_signed_b3,
            "drill_run_nonce": nonce,
            "signed_at": bundle_ts,
            "gate_digests": gate_digests,
            "alg": "Ed25519",
            "signer": signer,
            "canonicalization": "JCS-RFC8785",
        }
        _assert_safe_signed(unsigned_bundle)
        sig = b64url_encode_nopad(ed25519_sign(seed, DRILL_BUNDLE_SIG_DOMAIN + canonicalize_jcs(unsigned_bundle)))
        out["bundle_signature"] = {**unsigned_bundle, "sig": sig}
    return out


def _check_bools(section: Mapping[str, Any], keys: Sequence[str], errs: list[str], prefix: str) -> None:
    for k in keys:
        if section.get(k) is not True:
            errs.append(f"{prefix}: required check {k!r} is not true")


def _is_nonzero_hex64(v: Any) -> bool: return isinstance(v, str) and bool(_HEX64_RE.match(v)) and v != "0" * 64
def _is_nonzero_img_digest(v: Any) -> bool: return isinstance(v, str) and bool(_DIGEST_RE.match(v)) and v != "sha256:" + "0" * 64


def _verify_c07_task_receipts(
    c7: Mapping[str, Any], raw_receipts: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]],
    trusted_verifier_pubkeys: frozenset[str] | set[str] | None, e: list[str], *,
    c01_nonce: str | None, allow_historical_replay: bool, expected_c07_task_receipts_blake3: str | None = None,
) -> None:
    if not trusted_verifier_pubkeys: e.append("C-07: trusted_verifier_pubkeys required when c07_task_receipts are supplied"); return
    try: flat = _flatten_c07_task_receipts(raw_receipts); actual_b3 = compute_c07_task_receipts_blake3(flat)
    except DrillContractError as exc: e.append(f"C-07: {exc}"); return

    verified: list[tuple[dict[str, Any], bool]] = []
    seen_keys, uniform_fields, oracle_by_task, all_have_nonce = set(), {}, {}, True
    for idx, item in enumerate(flat):
        try: rec = verify_sandbox_receipt(item, trusted_verifier_pubkeys); derived_passed = derive_sandbox_receipt_outcome(rec)
        except (SandboxSecurityError, TypeError, ValueError) as exc: e.append(f"C-07: task_receipt[{idx}] failed verification: {exc}"); return
        if rec["verifier_exit_code"] != 0 or rec["assertions_run"] < 1: e.append(f"C-07: task_receipt[{idx}] requires verifier_exit_code==0 and assertions_run>=1"); return
        tid, ctx = rec.get("task_id"), rec.get("context_length")
        if not isinstance(tid, str) or not tid or not _is_int(ctx) or ctx <= 0: e.append(f"C-07: task_receipt[{idx}] invalid task_id or context_length"); return
        if (tid, ctx) in seen_keys: e.append(f"C-07: duplicate task receipt for {(tid, ctx)!r}"); return
        seen_keys.add((tid, ctx))
        if (
            rec["candidate_image_digest"] != c7.get("candidate_image_digest") or rec["base_model_sha256"] != c7.get("gguf_sha256")
            or (rec["verifier_image_digest"] != "none" and rec["verifier_image_digest"] != c7.get("verifier_image_digest"))
            or any(ck in c7 and rec[rk] != c7.get(ck) for ck, rk in (("model_digest", "base_model_sha256"), ("suite_id", "suite_id"), ("suite_seal_sha256", "suite_seal_sha256"), ("verifier_pubkey", "signer_pubkey"), ("oracle_pubkey", "signer_pubkey")))
        ): e.append(f"C-07: task_receipt[{idx}] image/model/suite/signer binding mismatch"); return
        for uf in ("suite_id", "suite_seal_sha256", "arm", "base_model_sha256", "adapter_sha256", "retrieval_pack_sha256", "decoding_config_sha256", "signer_pubkey"):
            uval = rec.get(uf)
            if not isinstance(uval, str) or not uval or uniform_fields.setdefault(uf, uval) != uval: e.append(f"C-07: task_receipt[{idx}] missing or inconsistent {uf}"); return
        if oracle_by_task.setdefault(tid, rec["oracle_manifest_sha256"]) != rec["oracle_manifest_sha256"]: e.append(f"C-07: task_receipt[{idx}] oracle_manifest_sha256 mismatch for {tid!r}"); return
        r_nonce = rec.get("drill_run_nonce")
        if r_nonce is not None:
            if c01_nonce is None or not hmac.compare_digest(r_nonce, c01_nonce): e.append(f"C-07: task_receipt[{idx}] drill_run_nonce mismatch vs C-01 (replay rejected)"); return
        else: all_have_nonce = False
        verified.append((rec, derived_passed))

    c7_b3 = c7.get("c07_task_receipts_blake3")
    if c7_b3 is not None and (not _is_nonzero_hex64(c7_b3) or not hmac.compare_digest(actual_b3, c7_b3)): e.append("C-07: c07_task_receipts_blake3 mismatch against supplied task receipts"); return
    if expected_c07_task_receipts_blake3 is not None and (not _is_nonzero_hex64(expected_c07_task_receipts_blake3) or not hmac.compare_digest(actual_b3, expected_c07_task_receipts_blake3)): e.append("C-07: supplied task receipts do not match expected_c07_task_receipts_blake3"); return
    if not allow_historical_replay:
        if not all_have_nonce or c7_b3 is None: e.append("C-07: live verification requires signed drill_run_nonce on every task receipt and c07_task_receipts_blake3 in C-07"); return
    elif not (all_have_nonce and c7_b3 is not None) and expected_c07_task_receipts_blake3 is None:
        e.append("C-07: historical C-07 task receipts lacking drill_run_nonce/c07_task_receipts_blake3 require expected_c07_task_receipts_blake3"); return

    by_4096 = {r["task_id"]: (r, dp) for r, dp in verified if r["context_length"] == 4096}
    pts = c7.get("per_task_summary_4096") if isinstance(c7.get("per_task_summary_4096"), list) else []
    pts_ids = [row.get("task_id") for row in pts if isinstance(row, Mapping) and isinstance(row.get("task_id"), str)]
    if len(by_4096) != 20 or len(pts) != 20 or len(set(pts_ids)) != 20 or set(by_4096.keys()) != set(pts_ids):
        e.append(f"C-07: 4096 task receipt set does not exactly match 20 unique per_task_summary_4096 entries (got {len(by_4096)})"); return
    for row in pts:
        r, dp = by_4096[row["task_id"]]
        if dp is not row.get("passed") or any(r[k] != row.get(k) for k in ("verifier_exit_code", "candidate_exit_code", "assertions_run", "candidate_patch_sha256")):
            e.append(f"C-07: task receipt mismatch for 4096 task {row['task_id']!r}"); return
    if sum(1 for _, dp in by_4096.values() if dp) != c7.get("smoke_pass_count"): e.append("C-07: verified 4096 task receipt pass count disagrees with smoke_pass_count")

    by_mc = {(r["task_id"], r["context_length"]): (r, dp) for r, dp in verified if r["context_length"] != 4096}
    mcs = c7.get("multi_ctx_results") if isinstance(c7.get("multi_ctx_results"), list) else []
    mc_keys = [(row.get("task_id"), row.get("ctx")) for row in mcs if isinstance(row, Mapping) and isinstance(row.get("task_id"), str) and _is_int(row.get("ctx"))]
    if not {ctx for _, ctx in by_mc}.issuperset({2048, 8192}) or len(mc_keys) != len(mcs) or len(set(mc_keys)) != len(mcs) or set(by_mc.keys()) != set(mc_keys):
        e.append("C-07: verified multi-context task receipt set does not exactly match multi_ctx_results covering {2048, 8192}"); return
    for row in mcs:
        r, dp = by_mc[(row["task_id"], row["ctx"])]
        if dp is not row.get("passed") or any(k in row and r[k] != row[k] for k in ("verifier_exit_code", "candidate_exit_code", "assertions_run", "candidate_patch_sha256")):
            e.append(f"C-07: multi-context task receipt mismatch for {row!r}"); return
    if len(verified) != len(by_4096) + len(by_mc): e.append("C-07: unexpected extra task receipts outside verified 4096 and multi-context sets")


def verify_drill_receipts(
    receipts: Mapping[str, Any], *, config: DrillConfig,
    trusted_drill_runner_pubkeys: frozenset[str] | set[str],
    authorized_observer_pubkeys: frozenset[str] | set[str],
    schemas_dir: Path | None = None,
    expected_drill_run_nonce: str | None = None,
    max_age_seconds: int | None = None,
    now_micros: int | None = None,
    allow_historical_replay: bool = False,
    allow_rehearsal: bool = False,
    c07_task_receipts: Mapping[str, Sequence[Mapping[str, Any]]] | Sequence[Mapping[str, Any]] | None = None,
    trusted_verifier_pubkeys: frozenset[str] | set[str] | None = None,
    expected_c07_task_receipts_blake3: str | None = None,
) -> DrillScorecard:
    """Fail-closed Track C C-01..C-07 verifier enforcing signed C-01 outer claims, mandatory bundle_signature, live nonce/freshness by default, and per-gate Ed25519 signatures."""
    if not isinstance(receipts, Mapping):
        return DrillScorecard(False, {g: False for g in REQUIRED_GATES}, {"root": ["receipts must be an object"]})
    if not isinstance(allow_rehearsal, bool):
        return DrillScorecard(False, {g: False for g in REQUIRED_GATES}, {"config": ["allow_rehearsal must be a boolean"]})
    try:
        validate_drill_config(config)
    except DrillContractError as exc:
        return DrillScorecard(False, {g: False for g in REQUIRED_GATES}, {"config": [str(exc)]})

    gate_pass: dict[str, bool] = {}
    gate_errs: dict[str, list[str]] = {}
    c1_state: dict[str, Any] = {"c01_b3": None, "host_iso_b3": None, "nonce": None, "captured_at": None, "prev_ts": None, "c1_recorded_at": None}
    bundle_errs: list[str] = []
    freshness_errs: list[str] = []
    bundle_verified = False
    bundle_signed_at: int | None = None

    def _check_rehearsal(gid: str, sec: Mapping[str, Any], e: list[str]) -> None:
        reh = sec.get("rehearsal_mode")
        if not isinstance(reh, bool): e.append(f"{gid}: missing or non-boolean rehearsal_mode")
        elif reh is True and not allow_rehearsal: e.append(f"{gid}: rehearsal_mode=true rejected unless allow_rehearsal=True")

    def _run_gate(gid: str, fn: Any) -> None:
        errs: list[str] = []
        try:
            sec = receipts.get(gid)
            if not isinstance(sec, Mapping): errs.append(f"missing {gid} receipt")
            else: fn(sec, errs)
        except Exception as exc: errs.append(f"{gid}: malformed receipt ({type(exc).__name__}: {exc})")
        gate_pass[gid], gate_errs[gid] = (not errs), errs

    def _c1(c1: Mapping[str, Any], e: list[str]) -> None:
        _check_rehearsal("C-01", c1, e)
        _check_bools(c1, ("dnsmasq_sinkhole_verified",), e, "C-01")
        ports = set(c1["blocked_ports_enforced"]) if isinstance(c1.get("blocked_ports_enforced"), list) else set()
        if missing := sorted(set(REQUIRED_BLOCKED_PORTS) - ports): e.append(f"C-01: missing default-drop ports {missing}")
        att = c1.get("host_isolation_attestation") or {}
        ok_iso, iso_e = verify_host_isolation_attestation(att, config=config, trusted_drill_runner_pubkeys=trusted_drill_runner_pubkeys)
        cap_at: int | None = None
        if not ok_iso: e.extend(f"C-01: {m}" for m in iso_e)
        else:
            host_iso_b3, cap_at = compute_host_isolation_attestation_blake3(att), int(att["captured_at"])
            c1_state["captured_at"], decl_b3 = cap_at, c1.get("host_isolation_attestation_blake3")
            if not _is_nonzero_hex64(decl_b3) or not hmac.compare_digest(decl_b3, host_iso_b3): e.append("C-01: missing, zeroed, or mismatched host_isolation_attestation_blake3")
            else: c1_state["host_iso_b3"] = host_iso_b3

        rec_ts = c1.get("recorded_at")
        if not _is_int(rec_ts) or rec_ts < MIN_TIMESTAMP_MICROS:
            e.append("C-01: missing or invalid integer recorded_at timestamp")
        elif cap_at is not None and rec_ts < cap_at:
            e.append("C-01: recorded_at must be integer >= host_isolation_attestation.captured_at")
        else:
            c1_state["prev_ts"] = rec_ts
            c1_state["c1_recorded_at"] = rec_ts

        nonce = c1.get("drill_run_nonce")
        if not isinstance(nonce, str) or not _DRILL_NONCE_RE.match(nonce):
            e.append("C-01: missing or malformed drill_run_nonce (requires 32..128 lowercase hex)")
        else:
            c1_state["nonce"] = nonce

        if "gate_signature" not in c1:
            e.append("C-01: missing mandatory Ed25519 gate_signature over full C-01 outer claims")
        else:
            ok_gs, gs_err = _verify_gate_signature("C-01", c1, trusted_drill_runner_pubkeys)
            if not ok_gs:
                e.append(gs_err or "C-01: invalid gate_signature")
            elif ok_iso:
                c1_state["c01_b3"] = blake3.blake3(canonicalize_jcs(dict(c1))).hexdigest()

    def _verify_bundle_sig() -> None:
        nonlocal bundle_verified, bundle_signed_at
        bsig = receipts.get("bundle_signature")
        if bsig is None:
            bundle_errs.append("bundle_signature: missing mandatory top-level Ed25519 bundle_signature")
            return
        if not isinstance(bsig, Mapping) or set(bsig.keys()) != _BUNDLE_SIG_KEYS:
            bundle_errs.append("bundle_signature: failed closed-world schema key check")
            return
        if bsig.get("schema_version") != "common-knowledge.drill-bundle-sig.v1" or bsig.get("alg") != "Ed25519" or bsig.get("canonicalization") != "JCS-RFC8785":
            bundle_errs.append("bundle_signature: invalid schema_version, alg, or canonicalization")
            return
        signer = bsig.get("signer")
        if not isinstance(signer, str) or signer not in trusted_drill_runner_pubkeys:
            bundle_errs.append(f"bundle_signature: untrusted signer {signer!r}")
            return
        exp_b3, exp_nonce, cap_at = c1_state["c01_b3"], c1_state["nonce"], c1_state["captured_at"]
        if exp_b3 is None or not isinstance(bsig.get("c01_attestation_blake3"), str) or not hmac.compare_digest(bsig["c01_attestation_blake3"], exp_b3):
            bundle_errs.append("bundle_signature: c01_attestation_blake3 mismatch")
            return
        if exp_nonce is None or not isinstance(bsig.get("drill_run_nonce"), str) or not hmac.compare_digest(bsig["drill_run_nonce"], exp_nonce):
            bundle_errs.append("bundle_signature: drill_run_nonce mismatch")
            return
        s_at = bsig.get("signed_at")
        c1_rec = c1_state["c1_recorded_at"]
        if not _is_int(s_at) or cap_at is None or s_at < cap_at or (c1_rec is not None and s_at < c1_rec):
            bundle_errs.append("bundle_signature: signed_at must be integer >= C-01 captured_at and recorded_at")
            return
        gdigs = bsig.get("gate_digests")
        if not isinstance(gdigs, Mapping) or set(gdigs.keys()) != set(REQUIRED_GATES):
            bundle_errs.append("bundle_signature: gate_digests must cover exact gates C-01..C-07")
            return
        for gid in REQUIRED_GATES:
            sec = receipts.get(gid)
            if not isinstance(sec, Mapping):
                bundle_errs.append(f"bundle_signature: missing gate {gid} for digest binding")
                return
            actual_d = blake3.blake3(canonicalize_jcs(dict(sec))).hexdigest()
            exp_d = gdigs.get(gid)
            if not isinstance(exp_d, str) or not _HEX64_RE.match(exp_d) or not hmac.compare_digest(actual_d, exp_d):
                bundle_errs.append(f"bundle_signature: tampered gate digest mismatch for {gid}")
                return
        try:
            unsigned_bundle = {k: v for k, v in bsig.items() if k != "sig"}
            _assert_safe_signed(unsigned_bundle)
            ed25519_verify_strict(
                z32_decode(signer, 32),
                decode_canonical_ed25519_sig(str(bsig["sig"])),
                DRILL_BUNDLE_SIG_DOMAIN + canonicalize_jcs(unsigned_bundle),
            )
        except Exception as exc:
            bundle_errs.append(f"bundle_signature: Ed25519 verification failed: {exc}")
            return
        bundle_verified = True
        bundle_signed_at = s_at

    def _verify_bound_gate_header(gid: str, sec: Mapping[str, Any], e: list[str]) -> None:
        _check_rehearsal(gid, sec, e)
        exp_b3, exp_iso, exp_nonce, cap_at, prev_ts = c1_state["c01_b3"], c1_state["host_iso_b3"], c1_state["nonce"], c1_state["captured_at"], c1_state["prev_ts"]
        got_b3, got_iso, got_nonce = sec.get("c01_attestation_blake3"), sec.get("host_isolation_attestation_blake3"), sec.get("drill_run_nonce")
        if exp_b3 is None: e.append(f"{gid}: cannot bind c01_attestation_blake3 because signed C-01 verification failed")
        elif not _is_nonzero_hex64(got_b3) or not hmac.compare_digest(got_b3, exp_b3): e.append(f"{gid}: missing or mismatched c01_attestation_blake3")
        if exp_iso is None: e.append(f"{gid}: cannot bind host_isolation_attestation_blake3 because C-01 isolation verification failed")
        elif not _is_nonzero_hex64(got_iso) or not hmac.compare_digest(got_iso, exp_iso): e.append(f"{gid}: missing, zeroed, or mismatched host_isolation_attestation_blake3")
        if exp_nonce is None or not isinstance(got_nonce, str) or not _DRILL_NONCE_RE.match(got_nonce) or not hmac.compare_digest(got_nonce, exp_nonce): e.append(f"{gid}: missing or mismatched drill_run_nonce")

        rec_ts = sec.get("recorded_at")
        if not _is_int(rec_ts) or rec_ts < MIN_TIMESTAMP_MICROS:
            e.append(f"{gid}: missing or invalid integer recorded_at timestamp")
        else:
            if cap_at is not None and rec_ts < cap_at:
                e.append(f"{gid}: recorded_at ({rec_ts}) precedes C-01 captured_at ({cap_at})")
            if prev_ts is not None and rec_ts < prev_ts:
                e.append(f"{gid}: non-monotonic recorded_at ({rec_ts} < {prev_ts})")
            else:
                c1_state["prev_ts"] = rec_ts
            if bundle_signed_at is not None and rec_ts > bundle_signed_at:
                e.append(f"{gid}: recorded_at ({rec_ts}) exceeds bundle_signature.signed_at ({bundle_signed_at})")

        if "gate_signature" not in sec:
            e.append(f"{gid}: missing mandatory Ed25519 gate_signature")
        else:
            ok_gs, gs_err = _verify_gate_signature(gid, sec, trusted_drill_runner_pubkeys)
            if not ok_gs:
                e.append(gs_err or f"{gid}: invalid gate_signature")
        if not bundle_verified:
            e.append(f"{gid}: mandatory top-level bundle_signature missing or invalid")

    def _c2(c2: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-02", c2, e)
        _check_bools(c2, ("indexer_crawl_verified", "cold_start_manifest_verified", "strict_ed25519_jcs_verified"), e, "C-02")
        if c2.get("libtorrent_enable_dht") is not False: e.append("C-02: libtorrent enable_dht must be false")
        if not (_is_int(c2.get("hermetic_dht_seeder_count")) and c2["hermetic_dht_seeder_count"] >= 2): e.append("C-02: hermetic_dht_seeder_count >= 2 required")
        if not (_is_int(c2.get("public_mainline_seeder_count")) and c2["public_mainline_seeder_count"] >= 2): e.append("C-02: public_mainline_seeder_count >= 2 required")
        if c2.get("synonym_relays_contacted") != 0: e.append("C-02: synonym_relays_contacted must be 0")
        dht_ev = c2.get("dht_evidence")
        if not isinstance(dht_ev, Mapping) or not dht_ev or any(not isinstance(v, Mapping) or not _is_nonzero_hex64(v.get("btih_v2")) or not isinstance(v.get("hermetic_peers"), list) or len(v["hermetic_peers"]) < 2 or not isinstance(v.get("public_peers"), list) or len(v["public_peers"]) < 2 for v in dht_ev.values()):
            e.append("C-02: substantive dht_evidence with valid btih_v2 and >=2 hermetic/public peers required")
        idx_recs = c2.get("indexer_verified_records")
        if not isinstance(idx_recs, list) or not idx_recs or any(not isinstance(r, Mapping) or not isinstance(r.get("path"), str) or not r["path"] or not isinstance(r.get("schema"), str) or not r["schema"] or not _is_nonzero_hex64(r.get("blake3")) for r in idx_recs):
            e.append("C-02: non-empty indexer_verified_records with path, schema, and non-zero blake3 required")

    def _c3(c3: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-03", c3, e)
        _check_bools(c3, ("bt_v2_retrieved", "https_bep19_mirror_retrieved", "bt_https_byte_identical", "one_byte_corruption_rejected", "exp1_bundle_complete", "exp2_bundle_complete"), e, "C-03")
        timings = c3.get("retrieval_timings")
        if not isinstance(timings, Mapping) or not timings or any(not isinstance(v, Mapping) or not _is_finite_num(v.get("bt_sec")) or float(v["bt_sec"]) <= 0.0 or not _is_finite_num(v.get("https_sec")) or float(v["https_sec"]) <= 0.0 for v in timings.values()):
            e.append("C-03: non-empty retrieval_timings with positive bt_sec and https_sec required")
        if not (_is_int(c3.get("corrupt_piece_negative_control_rc")) and c3["corrupt_piece_negative_control_rc"] != 0):
            e.append("C-03: non-zero integer corrupt_piece_negative_control_rc required")

    def _c4(c4: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-04", c4, e)
        _check_bools(c4, ("pieces_root_verified", "sha256_blake3_verified", "bundle_merkle_verified", "zero_pickle_verified", "sbom_verified"), e, "C-04")
        if c4.get("banned_extensions_count") != 0 or c4.get("ol9_spdx_violations") != 0:
            e.append("C-04: banned_extensions_count and ol9_spdx_violations must be 0")
        mc = c4.get("merkle_checks")
        if not isinstance(mc, Mapping) or not mc or any(not isinstance(v, Mapping) or not _is_nonzero_hex64(v.get("bundle_merkle_blake3")) or not _is_int(v.get("files")) or v["files"] < 1 or not _is_int(v.get("total_bytes")) or v["total_bytes"] < 1 for v in mc.values()):
            e.append("C-04: non-empty merkle_checks with bundle_merkle_blake3, files >= 1, and total_bytes >= 1 required")
        pr = c4.get("purity_results")
        if not isinstance(pr, Mapping) or not pr or any(not ((isinstance(v, str) and v.startswith("PASS") and "sbom_errors=0" in v and "banned_artifact_errors=0" in v) or (isinstance(v, Mapping) and v.get("passed") is True)) for v in pr.values()):
            e.append("C-04: non-empty passing purity_results required")

    def _c5(c5: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-05", c5, e)
        _check_bools(c5, ("a_v3_passed", "a_v4_passed"), e, "C-05")
        if not (_is_finite_num(c5.get("a_v4_neg_prev_shift")) and float(c5["a_v4_neg_prev_shift"]) >= A_V4_NEG_MIN_SHIFT): e.append(f"C-05: A-V4-NEG (s-1) >= {A_V4_NEG_MIN_SHIFT} required")
        if not (_is_finite_num(c5.get("a_v4_neg_next_shift")) and float(c5["a_v4_neg_next_shift"]) >= A_V4_NEG_MIN_SHIFT): e.append(f"C-05: A-V4-NEG (s+1) >= {A_V4_NEG_MIN_SHIFT} required")
        if not (_is_int(c5.get("resumed_steps")) and c5["resumed_steps"] >= 20): e.append("C-05: resumed_steps >= 20 required")
        if not (_is_finite_num(c5.get("lr_rel_diff")) and 0.0 <= float(c5["lr_rel_diff"]) <= 1e-6): e.append("C-05: lr_rel_diff outside [0, 1e-6]")
        if not (_is_finite_num(c5.get("max_loss_spike")) and 0.0 <= float(c5["max_loss_spike"]) <= 0.05): e.append("C-05: max_loss_spike outside [0, 0.05]")
        if c5.get("nan_or_inf_count") != 0: e.append("C-05: nan_or_inf_count must be 0")
        prof = c5.get("hardware_parity_profile")
        if prof not in LOCKED_PARITY_LIMITS:
            e.append(f"C-05: unknown hardware_parity_profile {prof!r}")
        else:
            for mk, lim in LOCKED_PARITY_LIMITS[prof].items():
                if not (_is_finite_num(c5.get(mk)) and 0.0 <= float(c5[mk]) <= lim):
                    e.append(f"C-05: {prof} {mk} outside [0, {lim}]")
        tsnc = c5.get("tampered_slot_negative_control")
        if not isinstance(tsnc, Mapping) or tsnc.get("passed") is not False or tsnc.get("verdict") != "hard_fail" or not isinstance(tsnc.get("failure_reasons"), list) or not tsnc["failure_reasons"]:
            e.append("C-05: tampered_slot_negative_control with passed=false, verdict='hard_fail', and failure_reasons required")
        if not isinstance(c5.get("live_bep19_mirror"), str) or not c5["live_bep19_mirror"].startswith("https://") or not isinstance(c5.get("live_bep52_peer"), str) or ":" not in c5["live_bep52_peer"]:
            e.append("C-05: live_bep19_mirror (https://) and live_bep52_peer (host:port) required")
        mb = c5.get("fortification1_150m_live_microbatch")
        if not isinstance(mb, Mapping) or mb.get("finite_loss") is not True or not _is_finite_num(mb.get("forward_loss")) or float(mb["forward_loss"]) <= 0.0 or not _is_nonzero_hex64(mb.get("checkpoint_dir_bundle_merkle_blake3")) or not _is_int(mb.get("safetensors_files_verified")) or mb["safetensors_files_verified"] < 1:
            e.append("C-05: fortification1_150m_live_microbatch evidence required")

    def _c6(c6: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-06", c6, e)
        _check_bools(c6, ("open_reg_signup_without_synonym", "pkarr_published_via_ck_dht", "zero_invite_signup", "pause_only_default_respected"), e, "C-06")
        if c6.get("silent_fork_attempted") is not False: e.append("C-06: silent_fork_attempted must be false")
        if not _is_nonzero_hex64(c6.get("observer_host_isolation_attestation_blake3")):
            e.append("C-06: non-zero observer_host_isolation_attestation_blake3 required")
        oir = c6.get("observer_indexer_result")
        if not isinstance(oir, Mapping) or not _is_int(oir.get("records_indexed")) or oir["records_indexed"] < 1 or oir.get("rejected_count") != 0 or oir.get("pending_count") != 0:
            e.append("C-06: observer_indexer_result with records_indexed >= 1 and 0 rejected/pending required")
        rwe = c6.get("observer_rwe_seal")
        if not isinstance(rwe, Mapping) or rwe.get("opened_state") != "FORKED" or rwe.get("paused_rc") != 0 or not _is_int(rwe.get("rollback_rejected_rc")) or rwe["rollback_rejected_rc"] == 0:
            e.append("C-06: observer_rwe_seal with FORKED, paused_rc=0, and non-zero rollback_rejected_rc required")
        pkf = c6.get("observer_pkarr_fork")
        if not isinstance(pkf, Mapping) or not isinstance(pkf.get("pubkey_z32"), str) or not pkf["pubkey_z32"] or not isinstance(pkf.get("homeserver_z32"), str) or not pkf["homeserver_z32"] or not _is_int(pkf.get("seq")) or pkf["seq"] <= 0 or not _is_int(pkf.get("encoded_dns_bytes")) or pkf["encoded_dns_bytes"] <= 0:
            e.append("C-06: observer_pkarr_fork evidence required")
        fsm_raw = c6.get("observer_rust_fsm_probe")
        try: fsm = loads_strict_ijson(fsm_raw) if isinstance(fsm_raw, str) else fsm_raw
        except Exception: fsm = None
        if not isinstance(fsm, Mapping) or fsm.get("ok") is not True or fsm.get("allowance_ended") is not True or fsm.get("auto_follow_quorum_bound_to_new_checkpoint_uri") is not True:
            e.append("C-06: observer_rust_fsm_probe with ok/allowance_ended/auto_follow_quorum_bound_to_new_checkpoint_uri required")
        ok_fk, fk_e = verify_fork_record_and_observer_approval(
            c6.get("fork_record") or {}, c6.get("observer_approval") or {},
            authorized_observer_pubkeys=authorized_observer_pubkeys,
            record_chain=c6.get("record_chain") or {}, schemas_dir=schemas_dir,
        )
        if not ok_fk: e.extend(f"C-06: {m}" for m in fk_e)

    def _c7(c7: Mapping[str, Any], e: list[str]) -> None:
        _verify_bound_gate_header("C-07", c7, e)
        _check_bools(c7, ("air_gapped_network_none", "internal_bridge_isolated", "zero_external_sockets", "zero_account_login_prompts", "bundled_bm25_prompt_reconstructed", "admin_port_6288_unreachable_from_candidate", "postgres_5432_unreachable_from_candidate"), e, "C-07")
        ctxs = set(c7["context_lengths_verified"]) if isinstance(c7.get("context_lengths_verified"), list) else set()
        if not {2048, 4096, 8192}.issubset(ctxs): e.append("C-07: must verify {2048, 4096, 8192}")
        total, sp, pp = c7.get("agent_skills_smoke_task_count"), c7.get("smoke_pass_count"), c7.get("published_pass_count")
        if total != 20 or not _is_int(sp) or not _is_int(pp) or not (0 <= sp <= 20) or not (0 <= pp <= 20):
            e.append("C-07: requires agent_skills_smoke_task_count==20 and pass counts in [0, 20]")
        elif abs(sp - pp) > 1:
            e.append(f"C-07: smoke_pass_count ({sp}) diverges from published_pass_count ({pp}) by > 1")
        if not _is_nonzero_hex64(c7.get("gguf_sha256")) or not _is_nonzero_hex64(c7.get("bm25_index_blake3")):
            e.append("C-07: non-zero gguf_sha256 and bm25_index_blake3 required")
        if not _is_nonzero_img_digest(c7.get("candidate_image_digest")) or not _is_nonzero_img_digest(c7.get("verifier_image_digest")):
            e.append("C-07: non-zero candidate_image_digest and verifier_image_digest required")
        ts_p, rs_p = c7.get("ts_pubky_testnet_pass_count"), c7.get("rust_pure_cpu_pass_count")
        if not _is_int(ts_p) or not _is_int(rs_p) or ts_p < 0 or rs_p < 0 or (_is_int(sp) and ts_p + rs_p != sp):
            e.append("C-07: ts_pubky_testnet_pass_count + rust_pure_cpu_pass_count must equal smoke_pass_count")
        pts = c7.get("per_task_summary_4096")
        if not isinstance(pts, list) or len(pts) != 20 or any(not isinstance(r, Mapping) or not isinstance(r.get("task_id"), str) or not r["task_id"] or not isinstance(r.get("passed"), bool) or r.get("verifier_exit_code") != 0 or not _is_int(r.get("assertions_run")) or r["assertions_run"] < 1 or not _is_nonzero_hex64(r.get("candidate_patch_sha256")) for r in pts) or (_is_int(sp) and sum(1 for r in pts if r["passed"]) != sp):
            e.append("C-07: per_task_summary_4096 with 20 valid tasks matching smoke_pass_count required")
        mcs = c7.get("multi_ctx_results")
        if not isinstance(mcs, list) or not mcs or any(not isinstance(r, Mapping) or not isinstance(r.get("task_id"), str) or not r["task_id"] or not _is_int(r.get("ctx")) or not isinstance(r.get("passed"), bool) for r in mcs) or not {2048, 8192}.issubset({r["ctx"] for r in mcs if isinstance(r, Mapping)}):
            e.append("C-07: multi_ctx_results covering {2048, 8192} required")
        gs = c7.get("generation_summary")
        if not isinstance(gs, Mapping) or any(not isinstance(gs.get(k), Mapping) or not _is_int(gs[k].get("task_count")) or gs[k]["task_count"] < 1 or gs[k].get("ifaces") != ["lo"] for k in ("2048", "4096", "8192")):
            e.append("C-07: generation_summary for 2048/4096/8192 with loopback-only ifaces required")
        inc = c7.get("isolation_and_negative_controls")
        nn = inc.get("network_none_probe") if isinstance(inc, Mapping) else None
        ib = inc.get("internal_bridge_probe") if isinstance(inc, Mapping) else None
        if not isinstance(inc, Mapping) or inc.get("neg_verdict_key_env_rejected") is not True or inc.get("neg_verdict_mount_rejected") is not True or not isinstance(nn, Mapping) or nn.get("ext_reachable") is not False or not isinstance(ib, Mapping) or ib.get("ext_1_1_1_1_443_reachable") is not False or ib.get("verifier_6288_admin_reachable") is not False or ib.get("verifier_5432_postgres_reachable") is not False:
            e.append("C-07: isolation_and_negative_controls evidence required")
        if "c07_task_receipts_blake3" in c7 and not _is_nonzero_hex64(c7.get("c07_task_receipts_blake3")):
            e.append("C-07: malformed or zeroed c07_task_receipts_blake3")
        if c07_task_receipts is not None:
            _verify_c07_task_receipts(
                c7, c07_task_receipts, trusted_verifier_pubkeys, e,
                c01_nonce=c1_state["nonce"],
                allow_historical_replay=(allow_historical_replay is True),
                expected_c07_task_receipts_blake3=expected_c07_task_receipts_blake3,
            )
        elif expected_c07_task_receipts_blake3 is not None:
            e.append("C-07: expected_c07_task_receipts_blake3 requires c07_task_receipts")

    _run_gate("C-01", _c1)
    _verify_bundle_sig()
    for gid, fn in (("C-02", _c2), ("C-03", _c3), ("C-04", _c4), ("C-05", _c5), ("C-06", _c6), ("C-07", _c7)):
        _run_gate(gid, fn)

    if not isinstance(allow_historical_replay, bool):
        freshness_errs.append("allow_historical_replay must be a boolean")
        hist_opt_in = False
    else:
        hist_opt_in = allow_historical_replay

    if expected_drill_run_nonce is None:
        if not hist_opt_in:
            freshness_errs.append(
                "missing expected_drill_run_nonce (pass expected_drill_run_nonce or explicit allow_historical_replay=True for static historical fixtures)"
            )
    elif not isinstance(expected_drill_run_nonce, str) or not _DRILL_NONCE_RE.match(expected_drill_run_nonce):
        freshness_errs.append("expected_drill_run_nonce must be 32..128 lowercase hex characters")
    elif c1_state["nonce"] is None or not hmac.compare_digest(c1_state["nonce"], expected_drill_run_nonce):
        freshness_errs.append("drill_run_nonce does not match expected_drill_run_nonce (replay rejected)")

    effective_max_age = (
        (DEFAULT_MAX_DRILL_AGE_SECONDS if max_age_seconds is None else max_age_seconds)
        if not hist_opt_in
        else max_age_seconds
    )
    if effective_max_age is not None:
        if not _is_int(effective_max_age) or effective_max_age < 0:
            freshness_errs.append("max_age_seconds must be a non-negative integer")
        else:
            ref_now = int(time.time() * 1_000_000) if now_micros is None else now_micros
            if not _is_int(ref_now) or ref_now < MIN_TIMESTAMP_MICROS:
                freshness_errs.append("now_micros must be a valid Unix microsecond timestamp")
            else:
                max_age_us = effective_max_age * 1_000_000
                cap_at = c1_state["captured_at"]
                if cap_at is None or (ref_now - cap_at) > max_age_us:
                    freshness_errs.append(f"C-01 captured_at exceeds max_age_seconds={effective_max_age} (stale bundle rejected)")
                elif cap_at > ref_now + MAX_FUTURE_SKEW_MICROS:
                    freshness_errs.append("C-01 captured_at exceeds future clock-skew tolerance (60s)")
                if bundle_signed_at is None or (ref_now - bundle_signed_at) > max_age_us:
                    freshness_errs.append(f"bundle_signature.signed_at exceeds max_age_seconds={effective_max_age} (stale bundle rejected)")
                elif bundle_signed_at > ref_now + MAX_FUTURE_SKEW_MICROS:
                    freshness_errs.append("bundle_signature.signed_at exceeds future clock-skew tolerance (60s)")

    all_errs = {k: v for k, v in gate_errs.items() if v}
    if bundle_errs:
        all_errs["bundle_signature"] = bundle_errs
    if freshness_errs:
        all_errs["freshness"] = freshness_errs
    return DrillScorecard(
        all(gate_pass.get(g, False) for g in REQUIRED_GATES) and not bundle_errs and not freshness_errs,
        gate_pass,
        all_errs,
    )


verify_drill_report = verify_drill_receipts
