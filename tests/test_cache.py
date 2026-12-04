"""Unit tests for persistent pool index caching and zero-reindex ranking reuse."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.cache import (
    build_pool_index,
    compute_sha256_bytes,
    load_pool_index,
    save_pool_index,
)
from ranksense.config import RankingConfig
from ranksense.data import load_candidates
from ranksense.pipeline import rank_candidates


class TestPoolIndexCache(unittest.TestCase):
    def test_save_load_roundtrip_and_hash_verification(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:25]
        content_hash = compute_sha256_bytes(b"sample-bytes")
        idx = build_pool_index(cands, content_hash=content_hash)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = save_pool_index(idx, Path(tmp) / "pool_1.npz")
            loaded = load_pool_index(cache_path, expected_hash=content_hash)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.candidate_ids, idx.candidate_ids)
            self.assertEqual(loaded.raw_features.shape, idx.raw_features.shape)

            # Mismatched content hash must invalidate cache
            self.assertIsNone(load_pool_index(cache_path, expected_hash="wrong-hash"))

    def test_ranking_different_jds_reuses_cached_index_without_reindexing(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:30]
        idx = build_pool_index(cands, content_hash="abc123")

        with (
            patch("ranksense.pipeline.BM25Retriever.fit") as mock_fit,
            patch("ranksense.pipeline.extract_all_features") as mock_extract,
        ):
            r1 = rank_candidates(
                candidates=cands,
                jd_text="Senior Machine Learning Engineer ranking systems",
                model_path=None,
                config=RankingConfig(bm25_weight=0.60, top_n=10),
                cached_index=idx,
            )
            r2 = rank_candidates(
                candidates=cands,
                jd_text="Staff Backend Engineer distributed systems",
                model_path=None,
                config=RankingConfig(bm25_weight=0.75, top_n=10),
                cached_index=idx,
            )
            mock_fit.assert_not_called()
            mock_extract.assert_not_called()

        self.assertEqual(len(r1.ranked), 10)
        self.assertEqual(len(r2.ranked), 10)
        self.assertIsNotNone(r1.ranked[0].feature_breakdown)


if __name__ == "__main__":
    unittest.main()
