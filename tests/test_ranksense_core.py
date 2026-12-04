"""Unit and integration tests for the core ranksense package."""
from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import torch

    from ranksense.model import RankNet, load_model, pairwise_loss, predict_scores

    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.config import RankingConfig
from ranksense.data import parse_candidates_lines
from ranksense.features import (
    NUM_FEATURES,
    compute_composite,
    extract_all_features,
    extract_raw_features,
    percentile_normalize,
)
from ranksense.pipeline import (
    build_reasoning,
    rank_candidates,
    rescale_scores,
    validate_submission,
)


def _sample_candidate(
    cid: str = "CAND_1",
    title: str = "Senior Machine Learning Engineer",
    yoe: float = 7.0,
    github: float = 80.0,
    last_active: str = "2026-03-01",
    description: str = "Deployed production ranking pipeline serving million users.",
    company: str = "Acme AI",
    skills: list[str] | None = None,
) -> dict:
    return {
        "candidate_id": cid,
        "profile": {
            "current_title": title,
            "headline": f"{title} | Systems",
            "years_of_experience": yoe,
        },
        "career_history": [
            {
                "title": title,
                "company": company,
                "duration_months": 36,
                "description": description,
            }
        ],
        "skills": [{"name": s} for s in (skills or ["Python"])],
        "certifications": [],
        "redrob_signals": {
            "github_activity_score": github,
            "recruiter_response_rate": 0.85,
            "last_active_date": last_active,
            "interview_completion_rate": 0.90,
            "notice_period_days": 15,
            "open_to_work_flag": True,
            "willing_to_relocate": True,
        },
    }


class TestDataLoader(unittest.TestCase):
    def test_parse_candidates_lines_counts_malformed(self) -> None:
        lines = [
            '{"candidate_id": "C1"}\n',
            "not valid json\n",
            "\n",
            '["not", "a", "dict"]\n',
            '{"candidate_id": "C2"}\n',
        ]
        res = parse_candidates_lines(lines)
        self.assertEqual(len(res.candidates), 2)
        self.assertEqual(res.skipped_lines, 2)


class TestBM25Retriever(unittest.TestCase):
    def test_build_candidate_text_ignores_skills_and_descriptions(self) -> None:
        cand = _sample_candidate(
            title="Accountant",
            description="Built recommendation ranking retrieval systems",
            skills=["PyTorch", "RankNet", "FAISS"],
        )
        text = build_candidate_text(cand).lower()
        self.assertIn("accountant", text)
        self.assertNotIn("pytorch", text)
        self.assertNotIn("faiss", text)

    def test_sparse_score_all_matches_expected_ordering(self) -> None:
        corpus = [
            "Senior Machine Learning Engineer Ranking Retrieval",
            "Marketing Manager Brand Strategy",
            "Staff NLP Engineer Search",
        ]
        bm25 = BM25Retriever().fit(corpus)
        scores = bm25.score_all("Senior Machine Learning Engineer ranking retrieval")
        self.assertEqual(scores.shape, (3,))
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(float(scores[1]), 0.0)

    def test_empty_corpus_safe(self) -> None:
        bm25 = BM25Retriever().fit([])
        scores = bm25.score_all("Machine Learning")
        self.assertEqual(len(scores), 0)
        idx, top_sc = bm25.top_k("Machine Learning", k=5)
        self.assertEqual(len(idx), 0)
        self.assertEqual(len(top_sc), 0)


class TestFeatureExtractor(unittest.TestCase):
    def test_dynamic_reference_date_prevents_stale_recency(self) -> None:
        cand = _sample_candidate(last_active="2026-01-01")
        f_jan = extract_raw_features(cand, reference_ord=date(2026, 1, 2).toordinal())
        f_dec = extract_raw_features(cand, reference_ord=date(2026, 12, 31).toordinal())
        self.assertGreater(f_jan[2], f_dec[2])

    def test_custom_ranking_config_is_jd_agnostic(self) -> None:
        cand = _sample_candidate(title="Staff Backend Engineer", yoe=12.0)
        ml_cfg = RankingConfig(yoe_min=4.0, yoe_max=9.0, yoe_peak=7.0)
        backend_cfg = RankingConfig(
            yoe_min=8.0,
            yoe_max=15.0,
            yoe_peak=12.0,
            role_signals=frozenset({"backend engineer"}),
        )
        f_ml = extract_raw_features(cand, config=ml_cfg)
        f_be = extract_raw_features(cand, config=backend_cfg)
        self.assertGreater(f_be[7], f_ml[7])  # yoe_sweet_spot

    def test_malformed_fields_do_not_crash(self) -> None:
        bad = {
            "candidate_id": "BAD",
            "profile": {"years_of_experience": "not-a-number", "current_title": None},
            "redrob_signals": {"github_activity_score": "nan-str", "last_active_date": "bad"},
            "career_history": [{"duration_months": "invalid", "company": None}],
        }
        feats = extract_raw_features(bad)
        self.assertEqual(feats.shape, (NUM_FEATURES,))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_percentile_normalize_handles_single_and_empty(self) -> None:
        empty = np.zeros((0, NUM_FEATURES), dtype=np.float32)
        self.assertEqual(percentile_normalize(empty).shape, (0, NUM_FEATURES))
        one = np.ones((1, NUM_FEATURES), dtype=np.float32)
        self.assertTrue(np.all(percentile_normalize(one) == 0.0))

    def test_extract_all_features_and_composite(self) -> None:
        cands = [_sample_candidate(cid="C1", github=90), _sample_candidate(cid="C2", github=10)]
        raw, normed = extract_all_features(cands)
        self.assertEqual(raw.shape, (2, NUM_FEATURES))
        self.assertEqual(normed.shape, (2, NUM_FEATURES))
        comp = compute_composite(normed)
        self.assertGreater(comp[0], comp[1])


class TestModelAndPipeline(unittest.TestCase):
    @unittest.skipUnless(_TORCH_AVAILABLE, "torch unavailable in current environment")
    def test_ranknet_forward_and_pairwise_loss(self) -> None:
        model = RankNet(NUM_FEATURES)
        x_i = torch.ones((4, NUM_FEATURES), dtype=torch.float32)
        x_j = torch.zeros((4, NUM_FEATURES), dtype=torch.float32)
        loss = pairwise_loss(model(x_i), model(x_j), torch.ones(4))
        self.assertTrue(torch.isfinite(loss))
        preds = predict_scores(model, np.ones((4, NUM_FEATURES), dtype=np.float32))
        self.assertEqual(preds.shape, (4,))

    @unittest.skipUnless(_TORCH_AVAILABLE, "torch unavailable in current environment")
    def test_load_existing_pretrained_model(self) -> None:
        model_path = Path(__file__).resolve().parents[1] / "models" / "model.pt"
        if model_path.exists():
            model = load_model(model_path)
            preds = predict_scores(model, np.ones((2, NUM_FEATURES), dtype=np.float32))
            self.assertEqual(preds.shape, (2,))

    def test_build_reasoning_never_outputs_top_zero_percent(self) -> None:
        cand = _sample_candidate()
        reason = build_reasoning(cand, bm25_norm_score=1.0)
        self.assertIn("top 1%", reason)
        self.assertNotIn("top 0%", reason)

    def test_rank_candidates_end_to_end_and_validate_submission(self) -> None:
        cands = [
            _sample_candidate(cid="CAND_A", title="Staff Machine Learning Engineer", github=90),
            _sample_candidate(cid="CAND_B", title="Accountant", github=5, company="TCS"),
            _sample_candidate(cid="CAND_C", title="Senior NLP Engineer", github=70),
        ]
        cfg = RankingConfig(top_k=3, top_n=3, bm25_weight=0.60)
        res = rank_candidates(
            candidates=cands,
            jd_text="Looking for Senior Machine Learning Engineer with ranking experience",
            model_path=Path(__file__).resolve().parents[1] / "models" / "model.pt",
            config=cfg,
            rescale=True,
        )
        self.assertEqual(len(res.ranked), 3)
        self.assertEqual(res.ranked[0].rank, 1)
        self.assertNotEqual(res.ranked[0].candidate_id, "CAND_B")

        rows = [
            {"candidate_id": r.candidate_id, "rank": r.rank, "score": r.score}
            for r in res.ranked
        ]
        self.assertEqual(validate_submission(rows, expected_count=3), [])

    def test_rescale_scores_bounds(self) -> None:
        rescaled = rescale_scores([0.1, 0.5, 0.9], lo_target=0.20, hi_target=0.99)
        self.assertEqual(rescaled[0], 0.20)
        self.assertEqual(rescaled[-1], 0.99)

    def test_regression_locked_top5_order(self) -> None:
        """Lock exact top-5 ordering on a fixed fixture so refactors cannot silently drift."""
        fixture = [
            _sample_candidate(
                cid="CAND_01_STAFF_ML",
                title="Staff Machine Learning Engineer",
                yoe=7.0,
                github=92.0,
                last_active="2026-03-28",
                description=(
                    "Deployed production ranking and retrieval pipeline serving million users."
                ),
            ),
            _sample_candidate(
                cid="CAND_02_NLP_SR",
                title="Senior NLP Engineer",
                yoe=6.5,
                github=75.0,
                last_active="2026-03-10",
                description="Built semantic search embedding inference pipeline in production.",
            ),
            _sample_candidate(
                cid="CAND_03_ML_CONSULT",
                title="Machine Learning Engineer",
                yoe=6.0,
                github=40.0,
                last_active="2025-11-01",
                company="TCS",
                description="Worked on analytics.",
            ),
            _sample_candidate(
                cid="CAND_04_SEARCH",
                title="Search Engineer",
                yoe=5.5,
                github=85.0,
                last_active="2026-03-20",
                description="Shipped FAISS vector retrieval latency optimization.",
            ),
            _sample_candidate(
                cid="CAND_05_JR_ML",
                title="Junior ML Engineer",
                yoe=2.5,
                github=30.0,
                last_active="2026-02-01",
                description="Trained offline classifier.",
            ),
            _sample_candidate(
                cid="CAND_06_ACCT",
                title="Accountant",
                yoe=8.0,
                github=0.0,
                last_active="2025-06-01",
                company="Infosys",
                description="Managed quarterly financial audits.",
            ),
        ]
        cfg = RankingConfig(
            bm25_weight=0.60,
            top_k=6,
            top_n=5,
            reference_date=date(2026, 4, 1),
        )
        res = rank_candidates(
            candidates=fixture,
            jd_text=(
                "Senior Machine Learning Engineer for ranking, retrieval, "
                "and semantic search systems."
            ),
            model_path=None,
            config=cfg,
            rescale=True,
        )
        top5_ids = [r.candidate_id for r in res.ranked]
        self.assertEqual(
            top5_ids,
            [
                "CAND_01_STAFF_ML",
                "CAND_02_NLP_SR",
                "CAND_04_SEARCH",
                "CAND_03_ML_CONSULT",
                "CAND_05_JR_ML",
            ],
        )


if __name__ == "__main__":
    unittest.main()
