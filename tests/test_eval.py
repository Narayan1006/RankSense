"""Unit tests for offline evaluation harness."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import torch  # noqa: F401

    _TORCH_AVAILABLE = True
except (ImportError, OSError):
    _TORCH_AVAILABLE = False

from ranksense.config import get_config_for_jd
from ranksense.data import load_candidates
from ranksense.eval import (
    bootstrap_ndcg_ci,
    compute_mode_spearman,
    evaluate_baselines,
    generate_blind_worksheet,
    load_eval_labels,
    mrr,
    ndcg_at_k,
    precision_at_k,
    rank_with_mode,
)


class TestEvalMetrics(unittest.TestCase):
    def test_ndcg_at_10_perfect_vs_reversed(self) -> None:
        rel_map = {"A": 3, "B": 2, "C": 1, "D": 0}
        self.assertAlmostEqual(ndcg_at_k(["A", "B", "C", "D"], rel_map, k=10), 1.0)
        reversed_score = ndcg_at_k(["D", "C", "B", "A"], rel_map, k=10)
        self.assertGreater(1.0, reversed_score)
        self.assertGreater(reversed_score, 0.0)

    def test_ndcg_labeled_only_vs_full_corpus(self) -> None:
        rel_map = {"A": 3, "B": 2}
        ranked = ["UNLABELED_1", "A", "UNLABELED_2", "B"]
        full_score = ndcg_at_k(ranked, rel_map, k=10, labeled_only=False)
        labeled_score = ndcg_at_k(ranked, rel_map, k=10, labeled_only=True)
        self.assertAlmostEqual(labeled_score, 1.0)
        self.assertLess(full_score, labeled_score)

    def test_ndcg_zero_relevance_returns_zero(self) -> None:
        self.assertEqual(ndcg_at_k(["A", "B"], {"A": 0, "B": 0}, k=10), 0.0)
        self.assertEqual(ndcg_at_k([], {}, k=10), 0.0)

    def test_precision_at_k_and_mrr(self) -> None:
        rel_map = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 2}
        ranked = ["A", "B", "C", "D", "E"]
        self.assertAlmostEqual(mrr(ranked, rel_map, min_relevance=2), 1.0 / 3.0)
        self.assertAlmostEqual(precision_at_k(ranked, rel_map, k=5, min_relevance=2), 3.0 / 5.0)
        self.assertEqual(mrr(["A", "B"], rel_map, min_relevance=2), 0.0)

    def test_bootstrap_ndcg_ci_bounds(self) -> None:
        rel_map = {"A": 3, "B": 2, "C": 1, "D": 0, "E": 3}
        point, lo, hi = bootstrap_ndcg_ci(
            ["A", "E", "B", "C", "D"], rel_map, k=10, n_bootstrap=200, seed=42
        )
        self.assertLessEqual(lo, point)
        self.assertLessEqual(point, hi)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_load_eval_labels_validates_range(self) -> None:
        with tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write('{"jd_id": "jd1", "candidate_id": "C1", "relevance": 3}\n')
            tmp.write('{"jd_id": "jd2", "candidate_id": "C2", "relevance": 1}\n')
            tmp_path = Path(tmp.name)
        try:
            loaded = load_eval_labels(tmp_path, jd_id="jd1")
            self.assertEqual(loaded, {"C1": 3})
        finally:
            tmp_path.unlink(missing_ok=True)

        with tempfile.NamedTemporaryFile(
            "w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as bad:
            bad.write('{"jd_id": "jd1", "candidate_id": "C1", "relevance": 5}\n')
            bad_path = Path(bad.name)
        try:
            with self.assertRaises(ValueError):
                load_eval_labels(bad_path)
        finally:
            bad_path.unlink(missing_ok=True)


class TestBaselineEvaluationAndWorksheet(unittest.TestCase):
    def test_bm25_and_heuristic_baselines_on_sample_data(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates
        jd_text = (root / "data" / "job_description.txt").read_text(encoding="utf-8")
        labels = load_eval_labels(
            root / "data" / "eval_labels_draft.jsonl", jd_id="redrob_senior_ml"
        )

        results = evaluate_baselines(
            candidates=cands,
            jd_text=jd_text,
            relevance_map=labels,
            modes=("random", "bm25_only", "heuristic_composite"),
            n_bootstrap=200,
        )
        self.assertGreater(results["bm25_only"].ndcg_at_10, results["random"].ndcg_at_10)
        self.assertGreater(results["bm25_only"].ndcg_at_10, 0.5)
        self.assertGreater(results["heuristic_composite"].ndcg_at_10, 0.5)
        self.assertGreater(results["heuristic_composite"].precision_at_5, 0.5)

        rankings = {
            m: rank_with_mode(cands, jd_text, mode=m)
            for m in ("random", "bm25_only", "heuristic_composite")
        }
        corrs = compute_mode_spearman(rankings)
        self.assertAlmostEqual(corrs[("bm25_only", "bm25_only")], 1.0)
        self.assertLess(abs(corrs[("random", "bm25_only")]), 0.5)

    def test_generate_blind_worksheet_creates_shuffled_unattributed_csv(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:40]
        jds = [
            (
                "redrob_senior_ml",
                (root / "data" / "job_description.txt").read_text(encoding="utf-8"),
                get_config_for_jd("redrob_senior_ml"),
            ),
            (
                "backend_senior",
                (root / "data" / "job_description_backend.txt").read_text(encoding="utf-8"),
                get_config_for_jd("backend_senior"),
            ),
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            out_path = Path(tmp.name)
        try:
            if not _TORCH_AVAILABLE:
                with self.assertRaises(RuntimeError):
                    generate_blind_worksheet(
                        candidates=cands,
                        jds=jds,
                        out_csv=out_path,
                        model_path=root / "models" / "model.pt",
                        pool_top_n=10,
                        require_all_modes=True,
                    )

            total, _ = generate_blind_worksheet(
                candidates=cands,
                jds=jds,
                out_csv=out_path,
                model_path=root / "models" / "model.pt",
                pool_top_n=10,
                require_all_modes=False,
            )
            self.assertGreater(total, 0)
            with out_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), total)
            self.assertIn("relevance", rows[0])
            self.assertEqual(rows[0]["relevance"], "")
            self.assertNotIn("mode", rows[0])
            self.assertNotIn("score", rows[0])

            # Simulate user filling in one label, then re-running with merge_existing=True
            labeled_key = (rows[0]["jd_id"], rows[0]["candidate_id"])
            rows[0]["relevance"] = "3"
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            generate_blind_worksheet(
                candidates=cands,
                jds=jds,
                out_csv=out_path,
                model_path=root / "models" / "model.pt",
                pool_top_n=10,
                require_all_modes=False,
                merge_existing=True,
            )
            with out_path.open("r", encoding="utf-8") as f:
                merged = {
                    (r["jd_id"], r["candidate_id"]): r["relevance"]
                    for r in csv.DictReader(f)
                }
            self.assertEqual(merged[labeled_key], "3")
        finally:
            out_path.unlink(missing_ok=True)

    def test_ranknet_mode_refuses_silent_fallback_when_torch_blocked(self) -> None:
        if _TORCH_AVAILABLE:
            self.skipTest("torch is available in this environment")
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:5]
        with self.assertRaises(RuntimeError):
            rank_with_mode(
                candidates=cands,
                jd_text="Machine Learning Engineer",
                mode="ranknet",
                model_path=root / "models" / "model.pt",
            )

    @unittest.skipUnless(_TORCH_AVAILABLE, "torch unavailable in current environment")
    def test_ranknet_pool_scores_non_degenerate_std(self) -> None:
        """Fail if RankNet raw logits collapse to near-zero std across a pool."""
        import numpy as np
        import torch

        from ranksense.features import compute_composite, extract_all_features
        from ranksense.model import RankNet, pairwise_loss, predict_scores

        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:40]
        _, normed = extract_all_features(cands)
        comp = compute_composite(normed)

        model = RankNet()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        hi = np.argsort(-comp)[:15]
        lo = np.argsort(comp)[:15]
        xi = torch.tensor(normed[hi], dtype=torch.float32)
        xj = torch.tensor(normed[lo], dtype=torch.float32)
        lbl = torch.ones(len(hi), dtype=torch.float32)
        for _ in range(30):
            opt.zero_grad()
            loss = pairwise_loss(model(xi), model(xj), lbl)
            loss.backward()
            opt.step()

        model.eval()
        scores = predict_scores(model, normed)
        self.assertGreater(float(np.std(scores)), 0.05)

    @unittest.skipUnless(_TORCH_AVAILABLE, "torch unavailable in current environment")
    def test_ranknet_differs_from_bm25_only_when_behavioral_signals_diverge(self) -> None:
        """Fail if ranknet ordering is identical to bm25_only when behavioral signals diverge."""
        import torch

        from ranksense.config import RankingConfig
        from ranksense.features import extract_all_features
        from ranksense.model import RankNet, pairwise_loss

        fixture = [
            {
                "candidate_id": "CAND_BM25_HIGH",
                "profile": {
                    "current_title": "Senior Machine Learning Engineer Ranking Retrieval",
                    "years_of_experience": 20.0,
                },
                "career_history": [
                    {
                        "title": "Senior Machine Learning Engineer",
                        "company": "TCS",
                        "duration_months": 60,
                        "description": "Internal maintenance.",
                    }
                ],
                "redrob_signals": {
                    "github_activity_score": 0,
                    "recruiter_response_rate": 0.0,
                    "last_active_date": "2024-01-01",
                    "interview_completion_rate": 0.0,
                    "notice_period_days": 180,
                    "open_to_work_flag": False,
                    "willing_to_relocate": False,
                },
            },
            {
                "candidate_id": "CAND_BEHAV_HIGH",
                "profile": {
                    "current_title": "Machine Learning Engineer",
                    "years_of_experience": 7.0,
                },
                "career_history": [
                    {
                        "title": "Machine Learning Engineer",
                        "company": "Product AI",
                        "duration_months": 48,
                        "description": (
                            "Deployed production ranking pipeline serving million users."
                        ),
                    }
                ],
                "redrob_signals": {
                    "github_activity_score": 95,
                    "recruiter_response_rate": 0.95,
                    "last_active_date": "2026-03-30",
                    "interview_completion_rate": 0.95,
                    "notice_period_days": 15,
                    "open_to_work_flag": True,
                    "willing_to_relocate": True,
                },
            },
        ]
        _, normed = extract_all_features(fixture)
        model = RankNet()
        opt = torch.optim.Adam(model.parameters(), lr=2e-2)
        xi = torch.tensor(normed[1:2], dtype=torch.float32)
        xj = torch.tensor(normed[0:1], dtype=torch.float32)
        lbl = torch.ones(1, dtype=torch.float32)
        for _ in range(40):
            opt.zero_grad()
            loss = pairwise_loss(model(xi), model(xj), lbl)
            loss.backward()
            opt.step()

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            model_path = Path(tmp.name)
        try:
            torch.save(model.state_dict(), model_path)
            jd = "Senior Machine Learning Engineer Ranking Retrieval"
            cfg = RankingConfig(bm25_weight=0.50, top_k=2, top_n=2)
            bm25_order = rank_with_mode(fixture, jd, mode="bm25_only", config=cfg)
            rn_order = rank_with_mode(
                fixture, jd, mode="ranknet", model_path=model_path, config=cfg
            )
            self.assertEqual(bm25_order[0], "CAND_BM25_HIGH")
            self.assertEqual(rn_order[0], "CAND_BEHAV_HIGH")
            self.assertNotEqual(rn_order, bm25_order)
        finally:
            model_path.unlink(missing_ok=True)


class TestTrainingSplitAndWorksheetGuard(unittest.TestCase):
    def test_worksheet_guard_requires_10k_metadata_unless_overridden(self) -> None:
        from generate_worksheet import validate_model_for_worksheet
        from ranksense.metadata import save_model_metadata

        with tempfile.TemporaryDirectory() as tmp:
            pt_path = Path(tmp) / "small.pt"
            pt_path.write_bytes(b"stub")

            # Missing metadata -> raises
            with self.assertRaises(RuntimeError):
                validate_model_for_worksheet(pt_path, allow_small_model=False)

            # Small model (< 10,000) -> raises
            save_model_metadata(pt_path, {"training_candidates": 160})
            with self.assertRaises(RuntimeError):
                validate_model_for_worksheet(pt_path, allow_small_model=False)

            # Override allowed
            validate_model_for_worksheet(pt_path, allow_small_model=True)

            # >= 10,000 -> passes without override
            save_model_metadata(pt_path, {"training_candidates": 80_000})
            validate_model_for_worksheet(pt_path, allow_small_model=False)

    def test_split_candidates_by_id_deterministic_disjoint(self) -> None:
        from ranksense.data import load_candidates

        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:50]
        id_pairs = sorted((str(c["candidate_id"]), i) for i, c in enumerate(cands))
        import numpy as np

        perm = np.random.default_rng(42).permutation(len(cands))
        val_idx = {id_pairs[int(p)][1] for p in perm[:10]}
        train_idx = {id_pairs[int(p)][1] for p in perm[10:]}
        self.assertEqual(len(val_idx & train_idx), 0)
        self.assertEqual(len(val_idx) + len(train_idx), len(cands))

    def test_worksheet_excludes_ranknet_when_model_jd_config_mismatches(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:20]
        jds = [
            (
                "backend_senior",
                (root / "data" / "job_description_backend.txt").read_text(encoding="utf-8"),
                get_config_for_jd("backend_senior"),
            ),
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
            out_path = Path(tmp.name)
        try:
            total, warnings = generate_blind_worksheet(
                candidates=cands,
                jds=jds,
                out_csv=out_path,
                model_path=root / "models" / "model.pt",
                pool_top_n=5,
                require_all_modes=True,
                model_jd_config="redrob_senior_ml",
            )
            self.assertGreater(total, 0)
            self.assertTrue(any("not trained for this JD" in w for w in warnings))
        finally:
            out_path.unlink(missing_ok=True)


class TestWorksheetToLabelsAndProtection(unittest.TestCase):
    def test_generate_worksheet_refuses_to_overwrite_labeled_file(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cands = load_candidates(root / "data" / "sample_demo.jsonl").candidates[:10]
        jds = [
            (
                "backend_senior",
                (root / "data" / "job_description_backend.txt").read_text(encoding="utf-8"),
                get_config_for_jd("backend_senior"),
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            protected = Path(tmp) / "data_labeling_worksheet_labeled.csv"
            with self.assertRaises(ValueError):
                generate_blind_worksheet(
                    candidates=cands,
                    jds=jds,
                    out_csv=protected,
                    require_all_modes=False,
                )

    def test_worksheet_to_labels_validation_cases(self) -> None:
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from worksheet_to_labels import convert_worksheet_to_labels

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_jsonl = tmp_dir / "eval_labels.jsonl"

            # 1. Valid complete CSV
            valid_csv = tmp_dir / "valid.csv"
            valid_csv.write_text(
                "jd_id,candidate_id,title,relevance\n"
                "jd1,C1,ML Eng,3\n"
                "jd1,C2,Analyst,0\n",
                encoding="utf-8",
            )
            written, skipped = convert_worksheet_to_labels(valid_csv, out_jsonl)
            self.assertEqual((written, skipped), (2, 0))

            # 2. Blank rows rejected without allow_partial, accepted with allow_partial
            partial_csv = tmp_dir / "partial.csv"
            partial_csv.write_text(
                "jd_id,candidate_id,title,relevance\n"
                "jd1,C1,ML Eng,3\n"
                "jd1,C2,Analyst,\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_worksheet_to_labels(partial_csv, out_jsonl, allow_partial=False)
            written, skipped = convert_worksheet_to_labels(
                partial_csv, out_jsonl, allow_partial=True
            )
            self.assertEqual((written, skipped), (1, 1))

            # 3. Invalid relevance (4 or non-int)
            bad_rel_csv = tmp_dir / "bad_rel.csv"
            bad_rel_csv.write_text(
                "jd_id,candidate_id,title,relevance\njd1,C1,ML Eng,4\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_worksheet_to_labels(bad_rel_csv, out_jsonl)

            # 4. Duplicate (jd_id, candidate_id)
            dup_csv = tmp_dir / "dup.csv"
            dup_csv.write_text(
                "jd_id,candidate_id,title,relevance\n"
                "jd1,C1,ML Eng,3\n"
                "jd1,C1,ML Eng,2\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                convert_worksheet_to_labels(dup_csv, out_jsonl)


if __name__ == "__main__":
    unittest.main()
