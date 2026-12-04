"""
Self-contained Google Colab evaluation script for RankSense.

Runs in Colab or a fresh Linux/Windows venv with PyTorch installed:
    !git clone <your-repo-url> RankSense
    %cd RankSense
    !python scripts/colab_eval.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _ensure_deps(repo_root: Path) -> None:
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        print("[colab_eval] Installing dependencies from pyproject.toml ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    _ensure_deps(repo_root)

    from ranksense.config import get_config_for_jd
    from ranksense.data import load_candidates
    from ranksense.eval import (
        RankingMode,
        compute_mode_spearman,
        evaluate_baselines,
        load_eval_labels,
        rank_with_mode,
    )
    from ranksense.metadata import load_model_metadata

    candidates_path = repo_root / "data" / "sample_demo.jsonl"
    jd_path = repo_root / "data" / "job_description.txt"
    labels_path = repo_root / "data" / "eval_labels_draft.jsonl"
    v2_path = repo_root / "models" / "ranknet_v2.pt"
    model_path = v2_path if v2_path.exists() else (repo_root / "models" / "model.pt")
    meta = load_model_metadata(model_path)
    print(f"[colab_eval] Model={model_path}  Metadata={meta or 'none (legacy checkpoint)'}")

    cands = load_candidates(candidates_path).candidates
    jd_text = jd_path.read_text(encoding="utf-8")
    labels = load_eval_labels(labels_path, jd_id="redrob_senior_ml")
    cfg = get_config_for_jd("redrob_senior_ml")
    modes: tuple[RankingMode, ...] = ("random", "bm25_only", "heuristic_composite", "ranknet")

    for labeled_only in (False, True):
        scope = "labeled_only" if labeled_only else "full_corpus (unlabeled=0)"
        print(f"\n=== RankSense Evaluation ({scope}, n_cands={len(cands)}, n_labels={len(labels)}) ===")
        print(f"{'Mode':<22} {'NDCG@10 (95% CI)':<24} {'MRR':>7} {'P@5':>7} {'Time(s)':>8}")
        print("-" * 72)
        results = evaluate_baselines(
            candidates=cands,
            jd_text=jd_text,
            relevance_map=labels,
            modes=modes,
            model_path=model_path,
            config=cfg,
            labeled_only=labeled_only,
        )
        for mode, res in results.items():
            ndcg_str = f"{res.ndcg_at_10:.4f} [{res.ndcg_ci_low:.3f}, {res.ndcg_ci_high:.3f}]"
            print(
                f"{mode:<22} {ndcg_str:<24} {res.mrr:>7.4f} {res.precision_at_5:>7.4f} "
                f"{res.latency_seconds:>8.3f}"
            )

    rankings = {
        m: rank_with_mode(cands, jd_text, mode=m, model_path=model_path, config=cfg)
        for m in modes
    }
    corrs = compute_mode_spearman(rankings)
    print("\nSpearman Rank Correlation Across Modes:")
    print(f"{'':<22}" + "".join(f"{m:>20}" for m in modes))
    for m1 in modes:
        print(f"{m1:<22}" + "".join(f"{corrs[(m1, m2)]:>20.4f}" for m2 in modes))


if __name__ == "__main__":
    main()
