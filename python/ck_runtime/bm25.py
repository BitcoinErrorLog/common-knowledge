# SPDX-License-Identifier: Apache-2.0
"""Bundled deterministic offline BM25 documentation retrieval CLI (`ck bm25`, k1=1.5, b=0.75)."""

from __future__ import annotations

import json, math, re, unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence

import blake3

from ck_core.jcs import loads_strict_ijson
from ck_core.validators import ArtifactValidationError
from ck_runtime.merge import kbn_sum
from ck_runtime.tensor_io import atomic_write_bytes, read_regular_nofollow

DEFAULT_K1, DEFAULT_B = 1.5, 0.75
DEFAULT_TOP_K = 5
BPE_BYTES_PER_TOKEN_FLOOR = 3.5
_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+")


def tokenize_bm25(text: str) -> list[str]:
    """Deterministic ASCII and code-identifier tokenizer preserving full identifiers plus snake/camel parts."""
    norm = unicodedata.normalize("NFKC", text).encode("ascii", errors="ignore").decode("ascii")
    tokens: list[str] = []
    for raw in _IDENT_RE.findall(norm):
        low = raw.lower()
        tokens.append(low)
        sub_parts: list[str] = []
        if "_" in raw:
            for seg in raw.split("_"):
                if seg:
                    sub_parts.append(seg.lower())
                    sub_parts.extend(p.lower() for p in _CAMEL_RE.findall(seg))
        else:
            cparts = [p.lower() for p in _CAMEL_RE.findall(raw)]
            if len(cparts) > 1:
                sub_parts.extend(cparts)
        for sp in sub_parts:
            if sp and sp != low:
                tokens.append(sp)
    return tokens


def _index_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "index_blake3"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return blake3.blake3(canonical).hexdigest()


def build_bm25_index(
    docs: Sequence[Mapping[str, Any]],
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> dict[str, Any]:
    """Build a deterministic BM25 index (k1=1.5, b=0.75) from document records."""
    if not (math.isfinite(k1) and k1 >= 0.0 and math.isfinite(b) and 0.0 <= b <= 1.0):
        raise ValueError(f"invalid BM25 parameters k1={k1!r}, b={b!r}")
    if not docs:
        raise ValueError("cannot build BM25 index from empty corpus")

    seen_ids: set[str] = set()
    doc_entries: list[dict[str, Any]] = []
    inverted: dict[str, dict[str, int]] = {}
    lengths: list[int] = []

    for row in docs:
        doc_id = str(row.get("doc_id", "")).strip()
        text = str(row.get("text", ""))
        if not doc_id:
            raise ValueError("document missing non-empty 'doc_id'")
        if doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id rejected: {doc_id!r}")
        seen_ids.add(doc_id)
        title = str(row.get("title", ""))
        source = str(row.get("source", ""))
        toks = tokenize_bm25(f"{title}\n{text}" if title else text)
        dl = len(toks)
        lengths.append(dl)
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        for tok, cnt in tf.items():
            inverted.setdefault(tok, {})[doc_id] = cnt
        doc_entries.append({
            "doc_id": doc_id,
            "title": title,
            "source": source,
            "text": text,
            "doc_len": dl,
            "token_estimate": max(1, len(text.split())),
        })

    doc_entries.sort(key=lambda d: d["doc_id"])
    sorted_inv = {term: {did: postings[did] for did in sorted(postings.keys())} for term, postings in sorted(inverted.items())}
    avgdl = kbn_sum(float(x) for x in lengths) / float(len(lengths))

    index: dict[str, Any] = {
        "schema": "common-knowledge.bm25-index.v1",
        "k1": float(k1),
        "b": float(b),
        "doc_count": len(doc_entries),
        "avgdl": avgdl,
        "documents": doc_entries,
        "inverted_index": sorted_inv,
    }
    index["index_blake3"] = _index_digest(index)
    return index


def build_bm25_index_from_jsonl(
    jsonl_path: Path,
    out_path: Path,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> dict[str, Any]:
    """Read a JSONL corpus and persist a deterministic BM25 index JSON file."""
    try:
        raw_lines = read_regular_nofollow(jsonl_path, check_hardlink=True).decode("utf-8", errors="strict").splitlines()
    except (ArtifactValidationError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid or symlinked corpus path {jsonl_path}: {exc}") from exc
    docs: list[dict[str, Any]] = []
    for idx, line in enumerate(raw_lines, 1):
        if not line.strip():
            continue
        row = loads_strict_ijson(line)
        if not isinstance(row, dict):
            raise ValueError(f"corpus line {idx} must be a JSON object")
        docs.append(row)
    index = build_bm25_index(docs, k1=k1, b=b)
    try:
        atomic_write_bytes(out_path, (json.dumps(index, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8"))
    except ArtifactValidationError as exc:
        raise ValueError(f"refusing unsafe output path {out_path}: {exc}") from exc
    return index


def load_bm25_index(index_path: Path) -> dict[str, Any]:
    """Load and cryptographically verify a deterministic BM25 JSON index."""
    try:
        raw = read_regular_nofollow(index_path, check_hardlink=True)
    except ArtifactValidationError as exc:
        raise ValueError(f"invalid or symlinked index path {index_path}: {exc}") from exc
    data = loads_strict_ijson(raw)
    if not isinstance(data, dict) or data.get("schema") != "common-knowledge.bm25-index.v1":
        raise ValueError("invalid BM25 index schema")
    if data.get("index_blake3") != _index_digest(data):
        raise ValueError("BM25 index_blake3 integrity check failed")
    return data


def estimate_bpe_tokens(text: str) -> int:
    """Conservative offline BPE token estimate (ceil(utf8_bytes / 3.5) >= word count)."""
    utf8_len = len(text.encode("utf-8"))
    return max(1, len(text.split()), math.ceil(utf8_len / BPE_BYTES_PER_TOKEN_FLOOR))


def query_bm25_index(
    index: Mapping[str, Any],
    query: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    max_tokens: int | None = None,
    max_bpe_tokens: int | None = None,
) -> list[dict[str, Any]]:
    """Query a BM25 index deterministically with strict (score_desc, doc_id_asc) tie-breaking."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
    if max_bpe_tokens is not None and max_bpe_tokens < 1:
        raise ValueError(f"max_bpe_tokens must be >= 1, got {max_bpe_tokens}")

    q_tokens = tokenize_bm25(query)
    if not q_tokens:
        return []
    n_docs = int(index["doc_count"])
    avgdl = float(index["avgdl"])
    k1, b = float(index["k1"]), float(index["b"])
    inv: Mapping[str, Mapping[str, int]] = index["inverted_index"]
    docs_by_id = {str(d["doc_id"]): d for d in index["documents"]}

    # Deterministic query term order (sorted unique tokens with query multiplicity).
    q_tf: dict[str, int] = {}
    for t in q_tokens:
        q_tf[t] = q_tf.get(t, 0) + 1
    q_terms = sorted(q_tf.keys())

    # Precompute positive Robertson-Sparck Jones IDF per present query term.
    idfs: dict[str, float] = {}
    cand_ids: set[str] = set()
    for term in q_terms:
        postings = inv.get(term)
        if not postings:
            continue
        df = len(postings)
        idfs[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        cand_ids.update(postings.keys())

    scored: list[tuple[float, str]] = []
    for doc_id in sorted(cand_ids):
        dl = float(docs_by_id[doc_id]["doc_len"])
        norm_denom = k1 * (1.0 - b + b * (dl / avgdl)) if avgdl > 0.0 else k1
        parts: list[float] = []
        for term in q_terms:
            postings = inv.get(term)
            if not postings or doc_id not in postings:
                continue
            tf = float(postings[doc_id])
            term_score = idfs[term] * ((tf * (k1 + 1.0)) / (tf + norm_denom))
            parts.append(term_score * float(q_tf[term]))
        score = kbn_sum(parts)
        if score > 0.0:
            scored.append((score, doc_id))

    # Strict deterministic tie-breaking: score descending, then doc_id ascending.
    scored.sort(key=lambda pair: (-pair[0], pair[1]))

    results: list[dict[str, Any]] = []
    used_tokens = 0
    used_bpe_tokens = 0
    for score, doc_id in scored:
        if len(results) >= top_k:
            break
        doc = docs_by_id[doc_id]
        est = int(doc["token_estimate"])
        bpe_est = estimate_bpe_tokens(str(doc["text"]))
        if max_tokens is not None and used_tokens + est > max_tokens:
            continue
        if max_bpe_tokens is not None and used_bpe_tokens + bpe_est > max_bpe_tokens:
            continue
        used_tokens += est
        used_bpe_tokens += bpe_est
        results.append({
            "doc_id": doc_id,
            "score": round(score, 12),
            "title": doc["title"],
            "source": doc["source"],
            "text": doc["text"],
            "token_estimate": est,
            "bpe_token_estimate": bpe_est,
        })
    return results
