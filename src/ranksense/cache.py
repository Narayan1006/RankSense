"""Persistent per-pool BM25 sparse index and raw behavioral feature cache."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.config import RankingConfig
from ranksense.features import extract_all_features

CACHE_VERSION = "1"


@dataclass
class CachedPoolIndex:
    content_hash: str
    cache_version: str
    candidate_ids: list[str]
    bm25: BM25Retriever
    raw_features: np.ndarray  # shape (N, 11) float32


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_pool_index(
    candidates: list[dict[str, Any]],
    content_hash: str,
    config: RankingConfig | None = None,
) -> CachedPoolIndex:
    """Build BM25 sparse matrix and extract raw behavioral features once for a candidate pool."""
    corpus = [build_candidate_text(c) for c in candidates]
    bm25 = BM25Retriever().fit(corpus)
    raw_features, _ = extract_all_features(candidates, config=config)
    candidate_ids = [str(c.get("candidate_id", "")) for c in candidates]
    return CachedPoolIndex(
        content_hash=content_hash,
        cache_version=CACHE_VERSION,
        candidate_ids=candidate_ids,
        bm25=bm25,
        raw_features=raw_features,
    )


def save_pool_index(index: CachedPoolIndex, path: str | Path) -> Path:
    """Persist CachedPoolIndex safely as a compressed .npz archive (no pickle)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tf = index.bm25.tf_matrix
    assert tf is not None
    assert index.bm25.idf is not None
    assert index.bm25.doc_lengths is not None

    np.savez_compressed(
        out_path,
        tf_data=tf.data,
        tf_indices=tf.indices,
        tf_indptr=tf.indptr,
        tf_shape=np.array(tf.shape, dtype=np.int64),
        idf=index.bm25.idf,
        doc_lengths=index.bm25.doc_lengths,
        meta=np.array([
            index.content_hash,
            index.cache_version,
            str(index.bm25.avgdl),
            str(index.bm25.k1),
            str(index.bm25.b),
            json.dumps(index.bm25.vocab),
            json.dumps(index.candidate_ids),
        ]),
        raw_features=index.raw_features,
    )
    return out_path


def load_pool_index(path: str | Path, expected_hash: str | None = None) -> CachedPoolIndex | None:
    """Load CachedPoolIndex if present, version-matched, and content-hash matched."""
    p = Path(path)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as data:
        meta = data["meta"]
        content_hash = str(meta[0])
        cache_version = str(meta[1])
        if cache_version != CACHE_VERSION:
            return None
        if expected_hash is not None and content_hash != expected_hash:
            return None

        bm25 = BM25Retriever(k1=float(meta[3]), b=float(meta[4]))
        bm25.avgdl = float(meta[2])
        bm25.vocab = json.loads(str(meta[5]))
        tf_shape = tuple(int(x) for x in data["tf_shape"])
        bm25.tf_matrix = csr_matrix(
            (data["tf_data"], data["tf_indices"], data["tf_indptr"]),
            shape=tf_shape,
            dtype=np.float32,
        )
        bm25.idf = data["idf"].astype(np.float32)
        bm25.doc_lengths = data["doc_lengths"].astype(np.float32)
        candidate_ids = json.loads(str(meta[6]))
        raw_features = data["raw_features"].astype(np.float32)

    return CachedPoolIndex(
        content_hash=content_hash,
        cache_version=cache_version,
        candidate_ids=candidate_ids,
        bm25=bm25,
        raw_features=raw_features,
    )
