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
            modes=("bm25_only", "heuristic_composite"),
            n_bootstrap=200,
        )
        self.assertGreater(results["bm25_only"].ndcg_at_10, 0.5)
        self.assertGreater(results["heuristic_composite"].ndcg_at_10, 0.5)
        self.assertGreater(results["heuristic_composite"].precision_at_5, 0.5)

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


if __name__ == "__main__":
    unittest.main()
