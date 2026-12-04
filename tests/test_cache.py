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

    def test_same_cached_pool_ranks_differently_for_custom_role_signals_and_penalty_firms(
        self,
    ) -> None:
        fixture = [
            {
                "candidate_id": "CAND_BACKEND",
                "profile": {"current_title": "Senior Backend Engineer", "years_of_experience": 7.0},
                "career_history": [
                    {
                        "title": "Senior Backend Engineer",
                        "company": "Acme",
                        "duration_months": 36,
                        "description": "Built APIs.",
                    }
                ],
                "redrob_signals": {"github_activity_score": 60, "recruiter_response_rate": 0.7},
            },
            {
                "candidate_id": "CAND_ML",
                "profile": {"current_title": "Senior ML Engineer", "years_of_experience": 7.0},
                "career_history": [
                    {
                        "title": "Senior ML Engineer",
                        "company": "CustomConsult",
                        "duration_months": 36,
                        "description": "Built models.",
                    }
                ],
                "redrob_signals": {"github_activity_score": 60, "recruiter_response_rate": 0.7},
            },
        ]
        idx = build_pool_index(fixture, content_hash="h1")
        neutral_jd = "Senior Engineer"

        cfg_ml = RankingConfig(
            bm25_weight=0.0,
            top_k=2,
            top_n=2,
            role_signals=frozenset({"ml engineer"}),
            penalty_firms=frozenset(),
        )
        cfg_backend = RankingConfig(
            bm25_weight=0.0,
            top_k=2,
            top_n=2,
            role_signals=frozenset({"backend engineer"}),
            penalty_firms=frozenset({"customconsult"}),
        )

        r_ml = rank_candidates(fixture, neutral_jd, config=cfg_ml, cached_index=idx)
        r_be = rank_candidates(fixture, neutral_jd, config=cfg_backend, cached_index=idx)
        self.assertEqual(r_ml.ranked[0].candidate_id, "CAND_ML")
        self.assertEqual(r_be.ranked[0].candidate_id, "CAND_BACKEND")

    def test_cached_and_fresh_paths_produce_identical_scores_and_ordering(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:30]
        jd = "Senior Backend Engineer distributed systems"
        cfg = RankingConfig(
            bm25_weight=0.55,
            top_k=20,
            top_n=15,
            yoe_min=2.0,
            yoe_max=6.0,
            yoe_peak=4.0,
            role_signals=frozenset({"software engineer", "data engineer"}),
            penalty_firms=frozenset({"wipro"}),
        )
        idx = build_pool_index(cands, content_hash="parity-hash")

        fresh = rank_candidates(cands, jd, config=cfg, cached_index=None)
        cached = rank_candidates(cands, jd, config=cfg, cached_index=idx)

        self.assertEqual(
            [(r.candidate_id, r.rank, r.score) for r in fresh.ranked],
            [(r.candidate_id, r.rank, r.score) for r in cached.ranked],
        )

    def test_role_signals_and_penalty_firms_use_plain_substring_not_regex(self) -> None:
        fixture = [
            {
                "candidate_id": "CAND_CPP",
                "profile": {"current_title": "C++ [Core] Engineer", "years_of_experience": 6.0},
                "career_history": [
                    {
                        "title": "C++ [Core] Engineer",
                        "company": "Firm.io?",
                        "duration_months": 24,
                        "description": "Low-latency systems.",
                    }
                ],
                "redrob_signals": {},
            },
            {
                "candidate_id": "CAND_OTHER",
                "profile": {"current_title": "Cxx Core Engineer", "years_of_experience": 6.0},
                "career_history": [
                    {
                        "title": "Cxx Core Engineer",
                        "company": "FirmXio",
                        "duration_months": 24,
                        "description": "Systems.",
                    }
                ],
                "redrob_signals": {},
            },
        ]
        cfg = RankingConfig(
            role_signals=frozenset({"c++ [core]"}),
            penalty_firms=frozenset({"firm.io?"}),
        )
        from ranksense.features import extract_all_features

        raw, _ = extract_all_features(fixture, config=cfg)
        self.assertGreater(raw[0, 8], 0.0)  # literal 'c++ [core]' matched
        self.assertEqual(raw[1, 8], 0.0)    # 'cxx core' must not match
        self.assertEqual(raw[0, 10], 1.0)   # literal 'firm.io?' matched
        self.assertEqual(raw[1, 10], 0.0)   # regex '.' / '?' must not match 'FirmXio'


if __name__ == "__main__":
    unittest.main()
