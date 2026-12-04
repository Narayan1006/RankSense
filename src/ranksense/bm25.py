"""Stage 1: Sparse Okapi BM25 retrieval over candidate career titles."""
from __future__ import annotations

import logging
import re
import time
from collections import Counter
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)

_STOP = frozenset({
    "the", "and", "for", "with", "in", "of", "to", "an", "is", "was", "are",
    "were", "be", "been", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "can", "on", "at", "by",
    "from", "as", "or", "but", "not", "so", "if", "this", "that", "it", "its",
    "we", "you", "he", "she", "they", "their", "also", "all", "into", "up",
    "out", "about", "how", "what", "which", "who", "when", "where", "very",
    "over", "other", "our", "my", "such", "than", "just", "some", "then",
    "there", "these", "those", "them", "own", "same",
})

_RE = re.compile(r"[a-z][a-z0-9]{1,}")


def _tokenize(text: str) -> list[str]:
    return [t for t in _RE.findall(text.lower()) if t not in _STOP and len(t) > 1]


def build_candidate_text(candidate: dict[str, Any]) -> str:
    """Build candidate retrieval document from titles, headline, and certifications."""
    parts: list[str] = []
    profile = candidate.get("profile") or {}
    if not isinstance(profile, dict):
        profile = {}

    ct = str(profile.get("current_title") or "")
    if ct:
        parts.extend([ct] * 4)

    hl = str(profile.get("headline") or "")
    if hl:
        parts.append(hl)

    career_history = candidate.get("career_history") or []
    if isinstance(career_history, list):
        for i, role in enumerate(career_history):
            if not isinstance(role, dict):
                continue
            w = max(1, 3 - i)
            title = str(role.get("title") or "")
            if title:
                parts.extend([title] * w)

    certifications = candidate.get("certifications") or []
    if isinstance(certifications, list):
        for cert in certifications:
            if not isinstance(cert, dict):
                continue
            name = str(cert.get("name") or "")
            if name:
                parts.append(name)

    return " ".join(parts)


class BM25Retriever:
    """Okapi BM25 retriever using COO -> CSR sparse matrix construction."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.tf_matrix: csr_matrix | None = None
        self.doc_lengths: np.ndarray | None = None
        self.avgdl: float = 1.0

    def fit(self, corpus: list[str]) -> BM25Retriever:
        n_docs = len(corpus)
        t0 = time.perf_counter()

        if n_docs == 0:
            self.vocab = {}
            self.idf = np.zeros(0, dtype=np.float32)
            self.tf_matrix = csr_matrix((0, 0), dtype=np.float32)
            self.doc_lengths = np.zeros(0, dtype=np.float32)
            self.avgdl = 1.0
            return self

        tokenized = [_tokenize(doc) for doc in corpus]

        vocab_set: set[str] = set()
        for toks in tokenized:
            vocab_set.update(toks)
        self.vocab = {w: i for i, w in enumerate(sorted(vocab_set))}
        n_vocab = len(self.vocab)

        self.doc_lengths = np.array([len(t) for t in tokenized], dtype=np.float32)
        mean_dl = float(self.doc_lengths.mean()) if n_docs else 1.0
        self.avgdl = mean_dl if mean_dl > 0.0 else 1.0

        row_l: list[int] = []
        col_l: list[int] = []
        val_l: list[float] = []
        df = np.zeros(n_vocab, dtype=np.float32)

        for i, toks in enumerate(tokenized):
            cnt = Counter(self.vocab[t] for t in toks if t in self.vocab)
            for ci, freq in cnt.items():
                row_l.append(i)
                col_l.append(ci)
                val_l.append(float(freq))
                df[ci] += 1.0

        self.tf_matrix = csr_matrix(
            (
                np.array(val_l, dtype=np.float32),
                (np.array(row_l, dtype=np.int32), np.array(col_l, dtype=np.int32)),
            ),
            shape=(n_docs, n_vocab),
            dtype=np.float32,
        )
        self.idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)
        logger.debug(
            "BM25 built: vocab=%d docs=%d in %.2fs", n_vocab, n_docs, time.perf_counter() - t0
        )
        return self

    def score_all(self, query: str) -> np.ndarray:
        if self.tf_matrix is None or self.idf is None or self.doc_lengths is None:
            raise RuntimeError("BM25Retriever must be fit() before calling score_all().")

        n_docs = self.tf_matrix.shape[0]
        if n_docs == 0:
            return np.zeros(0, dtype=np.float32)

        qidxs = list({self.vocab[t] for t in _tokenize(query) if t in self.vocab})
        if not qidxs:
            return np.zeros(n_docs, dtype=np.float32)

        # Sparse COO scoring avoids materializing a dense (N, len(qidxs)) matrix.
        tf_coo = self.tf_matrix[:, qidxs].tocoo()
        if tf_coo.nnz == 0:
            return np.zeros(n_docs, dtype=np.float32)

        idf_sub = self.idf[qidxs]
        dl_norm = 1.0 - self.b + self.b * self.doc_lengths / self.avgdl
        dl_entries = dl_norm[tf_coo.row]
        tf_vals = tf_coo.data
        weights = tf_vals * (self.k1 + 1.0) / (tf_vals + self.k1 * dl_entries) * idf_sub[tf_coo.col]
        return np.bincount(tf_coo.row, weights=weights, minlength=n_docs).astype(np.float32)

    def top_k(self, query: str, k: int = 1000) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score_all(query)
        n_docs = len(scores)
        if n_docs == 0 or k <= 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        k_eff = min(k, n_docs)
        idx = np.argpartition(scores, -k_eff)[-k_eff:]
        idx = idx[np.argsort(-scores[idx])]
        return idx, scores[idx]
