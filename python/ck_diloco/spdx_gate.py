# SPDX-License-Identifier: Apache-2.0
"""Affirmative Common Pile v0.1 SPDX gate, cryptographic provenance verifier, Llama-3 BPE, and .tok16 builder."""

from __future__ import annotations

import hashlib, json, re, struct, unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit

import blake3

from ck_core.constants import PUBLIC_DOMAIN_SPDX
from ck_core.jcs import canonicalize_jcs, loads_strict_ijson
from ck_core.paths import build_dataset_path, compute_bundle_merkle_blake3, compute_dataset_id, compute_dataset_urn
from ck_core.spdx import SpdxError, evaluate_spdx, evaluate_spdx_with_leaves
from ck_core.validators import validate_tok16_bytes
from ck_diloco.records import (
    assert_no_symlink_components, build_bep52_v2_info_dict, build_canonical_locators, file_digests,
    pubkey_z32_from_seed, read_apache_license_bytes, sign_public_record,
    verify_dataset_manifest_authority, write_file_nofollow,
)

DEFAULT_VOCAB_SIZE, DEFAULT_SEQUENCE_LENGTH, DEFAULT_PERMUTATION_SEED = 32_768, 2_048, 34_521
DEFAULT_SHARD_TOKENS, DEFAULT_PIECE_LENGTH = 33_554_432, 262_144
SPECIAL_TOKENS: tuple[str, ...] = ("<|endoftext|>", "<|pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>")
EOS_TOKEN_ID, PAD_TOKEN_ID = 0, 1

TIER1_SOURCES: frozenset[str] = frozenset({
    "usgpo", "regulations", "caselaw_access_project", "uspto", "pre_1929_books", "project_gutenberg",
    "biodiversity_heritage_library", "library_of_congress", "arxiv_abstracts", "ubuntu_irc",
    "python_enhancement_proposals", "foodista", "youtube",
})
TIER2_SOURCES: frozenset[str] = frozenset({
    "peS2o", "pubmed", "arxiv_papers", "stackv2_edu", "stackv2_html", "github_archive", "cccc",
    "doab", "pressbooks", "oercommons", "libretexts", "news", "data_provenance_initiative",
})
TIER3_EXCLUDED_SOURCES: frozenset[str] = frozenset({"wikimedia", "stackexchange", "public_domain_review", "wikiteam", "uk_hansard"})
ALL_COMMON_PILE_SOURCES: frozenset[str] = TIER1_SOURCES | TIER2_SOURCES | TIER3_EXCLUDED_SOURCES

_US_GOV_SOURCES = frozenset({"usgpo", "regulations", "caselaw_access_project", "uspto"})
_EXPIRED_PD_SOURCES = frozenset({"pre_1929_books", "project_gutenberg", "biodiversity_heritage_library", "library_of_congress"})
_NEWS_DENYLIST = frozenset({"oxpeckers", "propastop", "the public record"})
_ATTRIBUTION_SPDX = frozenset({"CC-BY-3.0", "CC-BY-4.0", "ODC-By-1.0"})
_COMMIT_SHA40_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_HTTPS_URL_RE = re.compile(r"\Ahttps://[A-Za-z0-9.-]+(?::[1-9][0-9]{0,4})?(?:/[^\s#@]*)?\Z")
_ARXIV_OAI_RE = re.compile(r"\Aoai:arXiv\.org:(?:[a-z-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?\Z")

_CC_URL_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\Ahttps?://(?:www\.)?creativecommons\.org/licenses/by/4\.0(?:/(?:deed\.[a-z-]+|legalcode(?:\.[a-z-]+)?)?)?/?\Z", re.I), "CC-BY-4.0"),
    (re.compile(r"\Ahttps?://(?:www\.)?creativecommons\.org/licenses/by/3\.0(?:/(?:deed\.[a-z-]+|legalcode(?:\.[a-z-]+)?)?)?/?\Z", re.I), "CC-BY-3.0"),
    (re.compile(r"\Ahttps?://(?:www\.)?creativecommons\.org/publicdomain/zero/1\.0(?:/(?:deed\.[a-z-]+|legalcode(?:\.[a-z-]+)?)?)?/?\Z", re.I), "CC0-1.0"),
    (re.compile(r"\Ahttps?://(?:www\.)?creativecommons\.org/publicdomain/mark/1\.0(?:/(?:deed\.[a-z-]+|legalcode(?:\.[a-z-]+)?)?)?/?\Z", re.I), "PDM-1.0"),
)
_LICENSE_PRIORITY: tuple[str, ...] = (
    "CC-BY-4.0", "CC-BY-3.0", "ODC-By-1.0", "Apache-2.0", "CDLA-Permissive-2.0",
    "MIT", "BSD-3-Clause", "BSD-2-Clause", "0BSD", "CC0-1.0", "PDM-1.0", "Unlicense",
)
_SECRET_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("nsec_key", re.compile(r"\bnsec1[0-9a-z]{58}\b")),
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)")


class SpdxGateError(ValueError):
    """Raised when a document or corpus fails the OL9 dataset SPDX/provenance gate."""


@dataclass(frozen=True)
class GateDecision:
    accepted: bool; doc_hash: str; pool: str; reason: str
    license_spdx: str | None = None; public_domain_provenance: str | None = None
    scrubbed_text: str | None = None; pii_hits: tuple[str, ...] = (); provenance_evidence_sha256: str | None = None


def normalize_license_token(raw: str) -> str:
    s = raw.strip()
    for pat, spdx_id in _CC_URL_MAP:
        if pat.match(s):
            return spdx_id
    return s


def assign_pool(source: str, doc_id: str) -> str:
    h = int(blake3.blake3(f"{source}:{doc_id}".encode("utf-8")).hexdigest()[:16], 16) % 1000
    return "pool1" if h < 960 else ("pool2" if h < 980 else "pool3")


def scrub_pii_and_secrets(text: str) -> tuple[str, list[str], str | None]:
    for label, pat in _SECRET_RES:
        if pat.search(text):
            return "", [], label
    hits: list[str] = []

    def _sub_email(m: re.Match[str]) -> str:
        if m.group(1).lower() in {"example.com", "example.org", "example.net"}:
            return m.group(0)
        hits.append("email")
        return "[REDACTED_EMAIL]"

    out = _EMAIL_RE.sub(_sub_email, text)
    if _SSN_RE.search(out):
        hits.append("ssn")
        out = _SSN_RE.sub("[REDACTED_SSN]", out)
    if _PHONE_RE.search(out):
        hits.append("phone")
        out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    return out, hits, None


def _doc_hash(source: str, doc_id: str, text: str) -> str:
    return blake3.blake3(f"{source}\x00{doc_id}\x00{text}".encode("utf-8")).hexdigest()


def _select_leaf_license(leaves: frozenset[str]) -> str:
    for lic in _LICENSE_PRIORITY:
        if lic in leaves:
            return lic
    return sorted(leaves)[0]


def _is_us_gov_host(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host == "gov" or host.endswith(".gov") or host == "mil" or host.endswith(".mil")


_RESTRICTIVE_CC_RE = re.compile(r"(?:(?:cc[\s_/-]*)?by[\s_/-]*(?:nc|sa|nd)\b|non[\s_-]*commercial|share[\s_-]*alike|no[\s_-]*deriv(?:s|atives)?|standard\s+youtube\s+license|\b(?:a?gpl|lgpl|mpl|busl|sspl|odbl|gfdl|all\s+rights\s+reserved)\b)", re.I)
_CANON_TEXT_LIC_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\Acc[\s_-]*by[\s_-]*4\.0\Z", re.I), "CC-BY-4.0"),
    (re.compile(r"\Acc[\s_-]*by[\s_-]*3\.0\Z", re.I), "CC-BY-3.0"),
    (re.compile(r"\Acc0[\s_-]*1\.0\Z", re.I), "CC0-1.0"),
    (re.compile(r"\Apdm[\s_-]*1\.0\Z", re.I), "PDM-1.0"),
)


def _norm_ev_lic(raw: str) -> str:
    s = normalize_license_token(raw)
    for pat, spdx_id in _CANON_TEXT_LIC_MAP:
        if pat.match(s):
            return spdx_id
    return s


def _verify_provenance_evidence(
    doc: Mapping[str, Any], source: str, chosen_leaf: str, pd_prov: str | None, source_url: str,
) -> tuple[str | None, str | None]:
    """Cryptographically verify structured JSON provenance_evidence against SHA-256 and exact typed fields."""
    ev = doc.get("provenance_evidence")
    exp_sha_raw = doc.get("provenance_evidence_sha256")
    if source == "youtube" and not exp_sha_raw:
        exp_sha_raw = doc.get("video_license_snapshot_sha256")
    exp_sha = str(exp_sha_raw or "").strip().lower()
    fail_code = "youtube_unverified" if source == "youtube" else "provenance_evidence_mismatch"
    if ev is None or not _HEX64_RE.match(exp_sha):
        return None, fail_code
    if isinstance(ev, Mapping):
        if not ev:
            return None, fail_code
        ev_bytes = canonicalize_jcs(dict(ev))
        ev_obj: Mapping[str, Any] = ev
    elif isinstance(ev, str):
        if not ev.strip():
            return None, fail_code
        ev_bytes = ev.encode("utf-8")
        if hashlib.sha256(ev_bytes).hexdigest() != exp_sha:
            return None, fail_code
        try:
            parsed = loads_strict_ijson(ev_bytes)
        except Exception:
            return None, fail_code
        if not isinstance(parsed, dict) or not parsed:
            return None, fail_code
        ev_obj = parsed
    else:
        return None, fail_code

    if hashlib.sha256(ev_bytes).hexdigest() != exp_sha or _RESTRICTIVE_CC_RE.search(ev_bytes.decode("utf-8")):
        return None, fail_code

    raw_ev_lic = ev_obj.get("license") or ev_obj.get("license_url")
    if raw_ev_lic is None and isinstance(ev_obj.get("status"), Mapping):
        raw_ev_lic = ev_obj["status"].get("license")
    ev_lic = raw_ev_lic.strip() if isinstance(raw_ev_lic, str) and raw_ev_lic.strip() else None

    if source == "youtube":
        vid = str(doc.get("video_id") or "").strip()
        yt_sha = str(doc.get("video_license_snapshot_sha256") or "").strip().lower()
        ev_vid = ev_obj.get("video_id")
        lic_ok = ev_lic is not None and ((ev_lic == "creativeCommon" and chosen_leaf == "CC-BY-3.0") or _norm_ev_lic(ev_lic) == chosen_leaf)
        if (yt_sha and yt_sha != exp_sha) or not isinstance(ev_vid, str) or ev_vid.strip() != vid or not lic_ok:
            return None, "youtube_unverified"
    elif source in _US_GOV_SOURCES and pd_prov == "us_gov_work":
        ev_agency = ev_obj.get("agency") if isinstance(ev_obj.get("agency"), str) else ev_obj.get("gov_agency")
        exp_agency = str(doc.get("gov_agency") or source).strip().lower()
        if ev_obj.get("us_gov_work") is not True or not isinstance(ev_agency, str) or not ev_agency.strip() or ev_agency.strip().lower() != exp_agency:
            return None, "provenance_evidence_mismatch"
    elif source in _EXPIRED_PD_SOURCES:
        if pd_prov == "copyright_expired":
            ev_y = ev_obj.get("publication_year")
            if not isinstance(ev_y, int) or isinstance(ev_y, bool) or not (1400 <= ev_y <= 1928) or ev_y != doc.get("publication_year"):
                return None, "provenance_evidence_mismatch"
        elif pd_prov == "pdm_1_0":
            ev_cat, exp_cat = ev_obj.get("catalog_record_id"), str(doc.get("catalog_record_id") or "").strip()
            if not exp_cat or not isinstance(ev_cat, str) or ev_cat.strip() != exp_cat:
                return None, "provenance_evidence_mismatch"
    elif source == "arxiv_abstracts":
        oai, ev_oai = str(doc.get("oai_identifier") or "").strip(), ev_obj.get("oai_identifier")
        if not isinstance(ev_oai, str) or ev_oai.strip() != oai or ev_lic is None or _norm_ev_lic(ev_lic) != chosen_leaf:
            return None, "provenance_evidence_mismatch"
    else:
        if ev_lic is None or _norm_ev_lic(ev_lic) != chosen_leaf:
            return None, "provenance_evidence_mismatch"
        if isinstance(doc.get("oai_identifier"), str) and doc["oai_identifier"].strip():
            ev_oai = ev_obj.get("oai_identifier")
            if not isinstance(ev_oai, str) or ev_oai.strip() != doc["oai_identifier"].strip():
                return None, "provenance_evidence_mismatch"
        if isinstance(doc.get("detected_licenses"), list):
            ev_dets = ev_obj.get("detected_licenses")
            if not isinstance(ev_dets, list) or {_norm_ev_lic(str(x)) for x in ev_dets} != {_norm_ev_lic(str(x)) for x in doc["detected_licenses"]}:
                return None, "provenance_evidence_mismatch"
    return exp_sha, None


def evaluate_common_pile_document(
    doc: Mapping[str, Any], *, allow_custom_source: bool = False, scrub_pii: bool = True, require_evidence_proof: bool = True,
) -> GateDecision:
    """Affirmative per-document Common Pile v0.1 license, cryptographic evidence, and PII/secret gate."""
    source, doc_id, text = str(doc.get("source") or "").strip(), str(doc.get("doc_id") or "").strip(), doc.get("text")
    pool = assign_pool(source, doc_id) if (source and doc_id) else "pool1"
    dhash = _doc_hash(source, doc_id, text if isinstance(text, str) else "")

    if not source or not doc_id or not isinstance(text, str) or not text.strip():
        return GateDecision(False, dhash, pool, "missing_provenance")
    if doc.get("conflict_quarantine") is True:
        return GateDecision(False, dhash, pool, "case_c_conflict")
    if source in TIER3_EXCLUDED_SOURCES:
        return GateDecision(False, dhash, pool, "tier3_excluded")
    if not allow_custom_source and source not in (TIER1_SOURCES | TIER2_SOURCES):
        return GateDecision(False, dhash, pool, "unknown_source")

    commit_sha, source_url, snapshot_id = str(doc.get("source_commit_sha") or "").strip(), str(doc.get("source_url") or "").strip(), str(doc.get("snapshot_identifier") or "").strip()
    if not _COMMIT_SHA40_RE.match(commit_sha) or not _HTTPS_URL_RE.match(source_url) or not snapshot_id:
        return GateDecision(False, dhash, pool, "missing_provenance")

    raw_lic = doc.get("license")
    if not isinstance(raw_lic, str) or not raw_lic.strip():
        return GateDecision(False, dhash, pool, "spdx_reject")
    pd_raw = doc.get("public_domain_provenance")
    pd_prov = str(pd_raw).strip() if isinstance(pd_raw, str) and pd_raw.strip() else None

    try:
        _, leaves = evaluate_spdx_with_leaves(normalize_license_token(raw_lic), category="dataset_and_base_weights", public_domain_provenance=pd_prov)
    except SpdxError:
        return GateDecision(False, dhash, pool, "spdx_reject")

    chosen_leaf = _select_leaf_license(leaves)
    detected = doc.get("detected_licenses")
    if detected is not None:
        if not isinstance(detected, list) or not detected:
            return GateDecision(False, dhash, pool, "spdx_reject")
        for item in detected:
            if not isinstance(item, str) or not item.strip():
                return GateDecision(False, dhash, pool, "spdx_reject")
            item_norm = normalize_license_token(item)
            try:
                evaluate_spdx(item_norm, category="dataset_and_base_weights", public_domain_provenance=None)
            except SpdxError:
                try:
                    evaluate_spdx(item_norm, category="dataset_and_base_weights", public_domain_provenance=pd_prov)
                except SpdxError:
                    return GateDecision(False, dhash, pool, "spdx_reject")

    if source == "news":
        if str(doc.get("publisher") or doc.get("author") or "").strip().lower() in _NEWS_DENYLIST:
            return GateDecision(False, dhash, pool, "news_denylist")
    elif source == "github_archive":
        if str(doc.get("license_type") or "").strip().lower() != "permissive" or not detected or not str(doc.get("repo_name") or "").strip():
            return GateDecision(False, dhash, pool, "spdx_reject")
    elif source == "youtube":
        snap_sha = str(doc.get("video_license_snapshot_sha256") or "").strip().lower()
        if not str(doc.get("video_id") or "").strip() or doc.get("per_video_license_verified") is not True or not _HEX64_RE.match(snap_sha) or chosen_leaf not in {"CC-BY-3.0", "CC-BY-4.0"}:
            return GateDecision(False, dhash, pool, "youtube_unverified")
    elif source in _US_GOV_SOURCES:
        if pd_prov == "us_gov_work":
            if not (bool(str(doc.get("gov_agency") or "").strip()) or _is_us_gov_host(source_url)):
                return GateDecision(False, dhash, pool, "missing_provenance")
        elif chosen_leaf != "CC-BY-4.0":
            return GateDecision(False, dhash, pool, "missing_provenance")
    elif source in _EXPIRED_PD_SOURCES:
        pub_year = doc.get("publication_year")
        if pd_prov == "copyright_expired":
            if not isinstance(pub_year, int) or isinstance(pub_year, bool) or not (1400 <= pub_year <= 1928):
                return GateDecision(False, dhash, pool, "missing_provenance")
        elif pd_prov == "pdm_1_0":
            if not str(doc.get("catalog_record_id") or "").strip():
                return GateDecision(False, dhash, pool, "missing_provenance")
        else:
            return GateDecision(False, dhash, pool, "missing_provenance")
    elif source == "arxiv_abstracts":
        if chosen_leaf != "CC0-1.0" or pd_prov != "cc0_dedication" or not _ARXIV_OAI_RE.match(str(doc.get("oai_identifier") or "").strip()):
            return GateDecision(False, dhash, pool, "missing_provenance")
    elif source in {"ubuntu_irc", "python_enhancement_proposals"}:
        if pd_prov not in {"cc0_dedication", "pdm_1_0"}:
            return GateDecision(False, dhash, pool, "missing_provenance")
    elif source == "foodista":
        if chosen_leaf != "CC-BY-4.0":
            return GateDecision(False, dhash, pool, "spdx_reject")

    if chosen_leaf in _ATTRIBUTION_SPDX:
        notice = doc.get("copyright_notice")
        if not isinstance(notice, str) or not notice.strip() or len(notice.strip()) > 512:
            return GateDecision(False, dhash, pool, "missing_attribution")

    ev_sha: str | None = None
    if require_evidence_proof:
        ev_sha, ev_err = _verify_provenance_evidence(doc, source, chosen_leaf, pd_prov, source_url)
        if ev_err is not None:
            return GateDecision(False, dhash, pool, ev_err)

    out_text, pii_hits = text, ()
    if scrub_pii:
        cleaned, hits_list, secret_reason = scrub_pii_and_secrets(text)
        if secret_reason is not None:
            return GateDecision(False, dhash, pool, f"secret_detected:{secret_reason}")
        out_text, pii_hits = cleaned, tuple(hits_list)

    return GateDecision(
        True, dhash, pool, "accepted", chosen_leaf,
        pd_prov if chosen_leaf in PUBLIC_DOMAIN_SPDX else None, out_text, pii_hits, ev_sha,
    )


def _is_l(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_n(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def pretokenize_llama3(text: str) -> list[str]:
    """Exact linear O(n) stdlib Unicode Llama-3 pretokenizer with zero whole-text fallback."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "'":
            if text[i : i + 3].lower() in ("'re", "'ve", "'ll"):
                out.append(text[i : i + 3]); i += 3; continue
            if text[i : i + 2].lower() in ("'s", "'t", "'m", "'d"):
                out.append(text[i : i + 2]); i += 2; continue
        if _is_l(ch):
            j = i + 1
            while j < n and _is_l(text[j]):
                j += 1
            out.append(text[i:j]); i = j; continue
        if ch not in "\r\n" and not _is_n(ch) and i + 1 < n and _is_l(text[i + 1]):
            j = i + 2
            while j < n and _is_l(text[j]):
                j += 1
            out.append(text[i:j]); i = j; continue
        if _is_n(ch):
            j = i + 1
            while j < n and j < i + 3 and _is_n(text[j]):
                j += 1
            out.append(text[i:j]); i = j; continue
        k = i + 1 if (ch == " " and i + 1 < n and not text[i + 1].isspace() and not _is_l(text[i + 1]) and not _is_n(text[i + 1])) else i
        if not text[k].isspace() and not _is_l(text[k]) and not _is_n(text[k]):
            j = k + 1
            while j < n and not text[j].isspace() and not _is_l(text[j]) and not _is_n(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j]); i = j; continue
        j, last_nl = i, -1
        while j < n and text[j].isspace():
            if text[j] in "\r\n":
                last_nl = j
            j += 1
        if last_nl != -1:
            out.append(text[i : last_nl + 1]); i = last_nl + 1; continue
        if j < n and j - i > 1:
            out.append(text[i : j - 1]); i = j - 1; continue
        out.append(text[i:j]); i = j
    return out


class CKBpeTokenizer:
    """Deterministic Ring 1 Apache-2.0 Unicode Llama-3 Byte-Level BPE (`ck-bpe-32k-cp01`)."""

    def __init__(self, *, name: str = "ck-bpe-32k-cp01", vocab_size: int = DEFAULT_VOCAB_SIZE, merges: Sequence[tuple[int, int]] = ()) -> None:
        if vocab_size < len(SPECIAL_TOKENS) + 256 or vocab_size > 65_536:
            raise SpdxGateError(f"invalid vocab_size for uint16 .tok16 tokenizer: {vocab_size}")
        self.name, self.vocab_size = name, vocab_size
        self.special_tokens, self.byte_offset = list(SPECIAL_TOKENS), len(SPECIAL_TOKENS)
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self._merge_rank: dict[tuple[int, int], tuple[int, int]] = {}
        self._token_bytes: dict[int, bytes] = {self.byte_offset + b: bytes([b]) for b in range(256)}
        for idx, (a, b) in enumerate(self.merges):
            new_id = self.byte_offset + 256 + idx
            if new_id >= vocab_size:
                raise SpdxGateError("merge table exceeds declared vocab_size")
            self._merge_rank[(a, b)] = (idx, new_id)
            self._token_bytes[new_id] = self._token_bytes[a] + self._token_bytes[b]

    @staticmethod
    def pretokenize(text: str) -> list[str]:
        return pretokenize_llama3(text)

    @classmethod
    def train(cls, texts: Iterable[str], *, vocab_size: int = DEFAULT_VOCAB_SIZE, max_merges: int = 256, name: str = "ck-bpe-32k-cp01") -> CKBpeTokenizer:
        byte_off = len(SPECIAL_TOKENS)
        cap = min(max_merges, vocab_size - (byte_off + 256))
        word_freqs: Counter[tuple[int, ...]] = Counter()
        for t in texts:
            for chunk in pretokenize_llama3(t):
                word_freqs[tuple(byte_off + b for b in chunk.encode("utf-8"))] += 1
        merges: list[tuple[int, int]] = []
        for step in range(max(0, cap)):
            counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in word_freqs.items():
                for i in range(len(seq) - 1):
                    counts[(seq[i], seq[i + 1])] += freq
            if not counts:
                break
            best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < 2:
                break
            new_id, a, b = byte_off + 256 + step, best_pair[0], best_pair[1]
            merges.append(best_pair)
            nxt_freqs: Counter[tuple[int, ...]] = Counter()
            for seq, freq in word_freqs.items():
                out, i, n = [], 0, len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id); i += 2
                    else:
                        out.append(seq[i]); i += 1
                nxt_freqs[tuple(out)] += freq
            word_freqs = nxt_freqs
        return cls(name=name, vocab_size=vocab_size, merges=merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = [self.byte_offset + b for b in chunk.encode("utf-8")]
        while self._merge_rank and len(ids) >= 2:
            best_rank, best_pair, best_new = None, None, -1
            for i in range(len(ids) - 1):
                info = self._merge_rank.get((ids[i], ids[i + 1]))
                if info is not None and (best_rank is None or info[0] < best_rank):
                    best_rank, best_new, best_pair = info[0], info[1], (ids[i], ids[i + 1])
            if best_pair is None:
                break
            a, b = best_pair
            merged, i, n = [], 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(best_new); i += 2
                else:
                    merged.append(ids[i]); i += 1
            ids = merged
        return ids

    def encode(self, text: str, *, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        for chunk in pretokenize_llama3(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(EOS_TOKEN_ID)
        return ids

    def decode(self, token_ids: Sequence[int]) -> str:
        buf = bytearray()
        for tid in token_ids:
            if tid in self._token_bytes:
                buf.extend(self._token_bytes[tid])
        return buf.decode("utf-8", errors="strict")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "ck-bpe-32k-cp01.v1", "name": self.name, "license_spdx": "Apache-2.0",
            "pretokenizer": "llama3_unicode_byte_level_v1", "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens, "byte_offset": self.byte_offset, "merges": [[a, b] for a, b in self.merges],
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True).encode("utf-8") + b"\n"

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> CKBpeTokenizer:
        obj = loads_strict_ijson(raw)
        return cls(name=str(obj["name"]), vocab_size=int(obj["vocab_size"]), merges=[(int(a), int(b)) for a, b in obj.get("merges", [])])


def _write_tok16_bytes(token_ids: Sequence[int], vocab_size: int) -> bytes:
    if not token_ids:
        raise SpdxGateError("cannot write empty .tok16 shard")
    raw = struct.pack(f"<{len(token_ids)}H", *token_ids)
    validate_tok16_bytes(raw, vocab_size=vocab_size, expected_token_count=len(token_ids))
    return raw


def build_permissive_dataset(
    documents: Sequence[Mapping[str, Any]], *, output_dir: Path, project_slug: str, seed_32b: bytes,
    created_at_micros: int, dataset_name: str = "common-pile-v0.1-permissive",
    aggregate_license_spdx: str = "ODC-By-1.0", mirror_base_url: str = "https://mirror.example.org/ck/datasets/",
    tokenizer_vocab_size: int = DEFAULT_VOCAB_SIZE, tokenizer_max_merges: int = 128,
    shard_max_tokens: int = DEFAULT_SHARD_TOKENS, sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    permutation_seed: int = DEFAULT_PERMUTATION_SEED, include_selection_report: bool = True,
    review_hours: float = 0.0, allow_custom_source: bool = False, scrub_pii: bool = True,
    schemas_dir: Path | None = None, license_path: Path | None = None,
) -> dict[str, Any]:
    """Filter corpus via OL9 gate + evidence hashes, train Pool-1-only Llama-3 BPE, write 6-tuple homogeneous shards."""
    evaluate_spdx(aggregate_license_spdx, category="dataset_and_base_weights")
    lic_bytes = read_apache_license_bytes(license_path)
    author_pubkey = pubkey_z32_from_seed(seed_32b)
    out = Path(output_dir)
    assert_no_symlink_components(out)

    seen_hashes: set[str] = set()
    pool_docs: dict[str, list[tuple[Mapping[str, Any], GateDecision]]] = {"pool1": [], "pool2": [], "pool3": []}
    pool_hashes: dict[str, set[str]] = {"pool1": set(), "pool2": set(), "pool3": set()}
    selection_rows: list[dict[str, Any]] = []
    quarantined_conflicts = 0

    for doc in documents:
        dec = evaluate_common_pile_document(doc, allow_custom_source=allow_custom_source, scrub_pii=scrub_pii, require_evidence_proof=True)
        if dec.accepted and dec.doc_hash in seen_hashes:
            dec = GateDecision(False, dec.doc_hash, dec.pool, "duplicate")
        if dec.reason == "case_c_conflict":
            quarantined_conflicts += 1
        selection_rows.append({
            "doc_hash": dec.doc_hash, "source": str(doc.get("source") or ""), "doc_id": str(doc.get("doc_id") or ""),
            "pool": dec.pool, "accepted": dec.accepted, "reason": dec.reason,
            "license_spdx": dec.license_spdx, "public_domain_provenance": dec.public_domain_provenance,
            "provenance_evidence_sha256": dec.provenance_evidence_sha256,
        })
        if dec.accepted:
            seen_hashes.add(dec.doc_hash)
            pool_docs[dec.pool].append((doc, dec))
            pool_hashes[dec.pool].add(dec.doc_hash)

    if (pool_hashes["pool1"] & pool_hashes["pool2"]) or (pool_hashes["pool1"] & pool_hashes["pool3"]) or (pool_hashes["pool2"] & pool_hashes["pool3"]):
        raise SpdxGateError("three-pool document disjointness violated")
    if not pool_docs["pool1"]:
        raise SpdxGateError("Pool 1 is empty; refusing to train ck-bpe-32k-cp01 tokenizer on held-out Pool 2/3")

    tokenizer = CKBpeTokenizer.train([dec.scrubbed_text or "" for _, dec in pool_docs["pool1"]], vocab_size=tokenizer_vocab_size, max_merges=tokenizer_max_merges)
    tok_bytes = tokenizer.to_json_bytes()
    write_file_nofollow(out, "tokenizer.json", tok_bytes)
    tok_dig = file_digests(tok_bytes, piece_length=DEFAULT_PIECE_LENGTH)
    _, tok_infohash_v2 = build_bep52_v2_info_dict("tokenizer.json", [("tokenizer.json", tok_dig["byte_length"], tok_dig["pieces_root"])], DEFAULT_PIECE_LENGTH, is_multi_file=False)

    attributions, license_counts, source_counts = [], Counter(), Counter()
    for pool_name in ("pool1", "pool2", "pool3"):
        for doc, dec in pool_docs[pool_name]:
            assert dec.license_spdx is not None
            license_counts[dec.license_spdx] += 1
            source_counts[str(doc["source"])] += 1
            notice_val = str(doc["copyright_notice"]).strip() if isinstance(doc.get("copyright_notice"), str) and doc["copyright_notice"].strip() else None
            attributions.append({
                "doc_hash": dec.doc_hash, "source": str(doc["source"]), "source_commit_sha": str(doc["source_commit_sha"]),
                "title": str(doc.get("title") or doc["doc_id"]), "author": str(doc.get("author") or doc["source"]),
                "source_url": str(doc["source_url"]), "license_spdx": dec.license_spdx,
                "public_domain_provenance": dec.public_domain_provenance, "copyright_notice": notice_val,
                "provenance_evidence_sha256": dec.provenance_evidence_sha256,
                "modifications": "Scrubbed and tokenized to uint16_le .tok16 under OL9 affirmative SPDX gate",
            })
    attributions.sort(key=lambda row: row["doc_hash"])
    attr_bytes = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in attributions).encode("utf-8")
    write_file_nofollow(out, "meta/ATTRIBUTIONS.jsonl", attr_bytes)
    attr_dig = file_digests(attr_bytes, piece_length=DEFAULT_PIECE_LENGTH)

    write_file_nofollow(out, "LICENSE", lic_bytes)
    lic_dig = file_digests(lic_bytes, piece_length=DEFAULT_PIECE_LENGTH)

    notice_bytes = ("\n".join([
        f"Common Knowledge Dataset Bundle NOTICE: {dataset_name}", f"Aggregate SPDX: {aggregate_license_spdx}",
        "Bundle LICENSE: LICENSE", "Per-document attributions: meta/ATTRIBUTIONS.jsonl",
        "Included sources: " + ", ".join(f"{k}={v}" for k, v in sorted(source_counts.items())),
        "Included licenses: " + ", ".join(f"{k}={v}" for k, v in sorted(license_counts.items())),
    ]) + "\n").encode("utf-8")
    write_file_nofollow(out, "NOTICE", notice_bytes)
    notice_dig = file_digests(notice_bytes, piece_length=DEFAULT_PIECE_LENGTH)

    sel_dig: dict[str, Any] | None = None
    if include_selection_report:
        selection_rows.sort(key=lambda r: (r["pool"], r["doc_hash"]))
        sel_bytes = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in selection_rows).encode("utf-8")
        write_file_nofollow(out, "meta/selection_report.jsonl", sel_bytes)
        sel_dig = file_digests(sel_bytes, piece_length=DEFAULT_PIECE_LENGTH)

    # Group shards by exact 6-tuple (license, pd_prov, source, source_url, snapshot_id, commit_sha).
    pending_shards: list[dict[str, Any]] = []
    shard_idx, total_tokens, total_bytes = 0, 0, 0
    for pool_name in ("pool1", "pool2", "pool3"):
        grouped: dict[tuple[str, str | None, str, str, str, str], list[tuple[Mapping[str, Any], GateDecision]]] = {}
        for doc, dec in pool_docs[pool_name]:
            assert dec.license_spdx is not None
            key6 = (dec.license_spdx, dec.public_domain_provenance, str(doc["source"]), str(doc["source_url"]), str(doc["snapshot_identifier"]), str(doc["source_commit_sha"]))
            grouped.setdefault(key6, []).append((doc, dec))
        local_idx = 0
        for key6, group_docs in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2], kv[0][3], kv[0][4], kv[0][5])):
            shard_lic, shard_pd, shard_src, shard_url, shard_snap, shard_sha = key6
            buf_tokens, buf_docs = [], []

            def _flush() -> None:
                nonlocal shard_idx, local_idx, total_tokens, total_bytes
                raw = _write_tok16_bytes(buf_tokens, tokenizer.vocab_size)
                rel_path = f"shards/{pool_name}/shard_{local_idx:06d}.tok16"
                write_file_nofollow(out, rel_path, raw)
                dig = file_digests(raw, piece_length=DEFAULT_PIECE_LENGTH)
                prov_obj: dict[str, Any] = {
                    "source_name": f"{pool_name}-{shard_src}", "source_url": shard_url,
                    "snapshot_identifier": shard_snap, "license_spdx": shard_lic,
                    "filtering_pipeline_commit": shard_sha, "affirmative_per_doc_verified": True, "pii_scrubbed": bool(scrub_pii),
                }
                if shard_lic in PUBLIC_DOMAIN_SPDX:
                    assert shard_pd is not None
                    prov_obj["public_domain_provenance"] = shard_pd
                if shard_lic in _ATTRIBUTION_SPDX:
                    prov_obj["attribution_file_path"] = "meta/ATTRIBUTIONS.jsonl"
                    notices = sorted({str(d["copyright_notice"]).strip() for d, _ in buf_docs})
                    prov_obj["copyright_notice"] = notices[0] if len(notices) == 1 else f"Multiple distinct copyright notices ({len(notices)} across {len(buf_docs)} docs); see meta/ATTRIBUTIONS.jsonl"
                pending_shards.append({
                    "shard_index": shard_idx, "relative_path": rel_path, "format": "tok16",
                    "byte_length": dig["byte_length"], "record_count": len(buf_docs), "token_count": len(buf_tokens),
                    "sha256": dig["sha256"], "blake3": dig["blake3"], "pieces_root": dig["pieces_root"], "provenance": prov_obj,
                })
                total_tokens += len(buf_tokens); total_bytes += dig["byte_length"]; shard_idx += 1; local_idx += 1

            for doc, dec in group_docs:
                encoded = tokenizer.encode(dec.scrubbed_text or "", add_eos=True)
                if buf_tokens and len(buf_tokens) + len(encoded) > shard_max_tokens:
                    _flush(); buf_tokens, buf_docs = [], []
                buf_tokens.extend(encoded); buf_docs.append((doc, dec))
            if buf_tokens:
                _flush()

    torrent_name, base_url = f"ck-dataset-{project_slug}", mirror_base_url.rstrip("/") + "/"
    bundle_tree_files = [
        ("LICENSE", lic_dig["byte_length"], lic_dig["pieces_root"]),
        ("NOTICE", notice_dig["byte_length"], notice_dig["pieces_root"]),
        ("meta/ATTRIBUTIONS.jsonl", attr_dig["byte_length"], attr_dig["pieces_root"]),
        ("tokenizer.json", tok_dig["byte_length"], tok_dig["pieces_root"]),
        *([("meta/selection_report.jsonl", sel_dig["byte_length"], sel_dig["pieces_root"])] if sel_dig is not None else []),
        *((sh["relative_path"], sh["byte_length"], sh["pieces_root"]) for sh in pending_shards),
    ]
    _, bundle_infohash_v2 = build_bep52_v2_info_dict(torrent_name, bundle_tree_files, DEFAULT_PIECE_LENGTH, is_multi_file=True)
    shards_entries = [
        {**sh, "locators": build_canonical_locators(torrent_name=torrent_name, infohash_v2=bundle_infohash_v2, https_url=f"{base_url}{torrent_name}/{sh['relative_path']}", piece_length=DEFAULT_PIECE_LENGTH, is_multi_file=True, mirror_operator=author_pubkey, web_seed_base=base_url)}
        for sh in pending_shards
    ]
    shards_merkle = compute_bundle_merkle_blake3(shards_entries)
    dataset_id = compute_dataset_id(author_pubkey, project_slug, shards_merkle)
    dataset_urn = compute_dataset_urn(author_pubkey, project_slug, dataset_id)
    storage_path = build_dataset_path(project_slug, dataset_id)

    body: dict[str, Any] = {
        "schema_version": "common-knowledge.dataset.v1", "dataset_id": dataset_id, "project_slug": project_slug,
        "dataset_urn": dataset_urn, "name": dataset_name, "created_at": created_at_micros,
        "author_pubkey": author_pubkey, "aggregate_license_spdx": aggregate_license_spdx, "allow_non_commercial": False,
        "tokenizer": {
            "name": tokenizer.name, "format": "json", "vocab_size": tokenizer.vocab_size, "license_spdx": "Apache-2.0",
            "sha256": tok_dig["sha256"], "blake3": tok_dig["blake3"], "pieces_root": tok_dig["pieces_root"], "byte_length": tok_dig["byte_length"],
            "locators": build_canonical_locators(torrent_name="tokenizer.json", infohash_v2=tok_infohash_v2, https_url=f"{base_url}{torrent_name}/tokenizer.json", piece_length=DEFAULT_PIECE_LENGTH, is_multi_file=False, single_file_pieces_root=tok_dig["pieces_root"], mirror_operator=author_pubkey),
        },
        "deterministic_order": {"permutation_algorithm": "feistel_blake3_v1", "permutation_seed": permutation_seed, "packing_mode": "concat_eos", "sequence_length": sequence_length},
        "total_shards": len(shards_entries), "total_tokens": total_tokens, "total_bytes": total_bytes, "shards_merkle_blake3": shards_merkle,
        "attribution_notice_file": {"relative_path": "meta/ATTRIBUTIONS.jsonl", "format": "jsonl", "byte_length": attr_dig["byte_length"], "sha256": attr_dig["sha256"], "blake3": attr_dig["blake3"], "pieces_root": attr_dig["pieces_root"]},
        "shards": shards_entries,
        "ext": {"bundle_infohash_v2": bundle_infohash_v2, "legal_sidecars": {"license": {"relative_path": "LICENSE", **lic_dig}, "notice": {"relative_path": "NOTICE", **notice_dig}}},
    }
    if sel_dig is not None:
        body["selection_provenance"] = {"rule_summary": "Affirmative per-document Common Pile v0.1 OL9 SPDX + evidence + PII gate with 6-tuple homogeneous shards.", "quarantined_conflict_count": quarantined_conflicts, "review_hours": float(review_hours), "selection_report_sha256": sel_dig["sha256"]}
        body["selection_report_file"] = {
            "relative_path": "meta/selection_report.jsonl", "format": "jsonl", "byte_length": sel_dig["byte_length"], "sha256": sel_dig["sha256"], "blake3": sel_dig["blake3"], "pieces_root": sel_dig["pieces_root"],
            "locators": build_canonical_locators(torrent_name=torrent_name, infohash_v2=bundle_infohash_v2, https_url=f"{base_url}{torrent_name}/meta/selection_report.jsonl", piece_length=DEFAULT_PIECE_LENGTH, is_multi_file=True, mirror_operator=author_pubkey, web_seed_base=base_url),
        }

    manifest = sign_public_record(body, storage_path, seed_32b)
    manifest_b3 = verify_dataset_manifest_authority(manifest, expected_curator_pubkey=author_pubkey, schemas_dir=schemas_dir)
    write_file_nofollow(out, "dataset_manifest.json", canonicalize_jcs(manifest) + b"\n")
    return {
        "manifest": manifest, "manifest_blake3": manifest_b3, "bundle_infohash_v2": bundle_infohash_v2,
        "pool_counts": {p: len(pool_docs[p]) for p in ("pool1", "pool2", "pool3")},
        "accepted_docs": sum(len(v) for v in pool_docs.values()),
        "rejected_docs": len(documents) - sum(len(v) for v in pool_docs.values()),
        "quarantined_conflicts": quarantined_conflicts, "tokenizer_vocab_size": tokenizer.vocab_size, "total_tokens": total_tokens,
    }
