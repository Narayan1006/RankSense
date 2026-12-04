"""Offline baseline comparison CLI: random vs BM25-only vs Heuristic Composite vs RankNet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate random vs BM25-only vs Heuristic Composite vs RankNet."
    )
    ap.add_argument("--candidates", default="data/sample_demo.jsonl")
    ap.add_argument("--jd", default="data/job_description.txt")
    ap.add_argument("--labels", default="data/eval_labels_draft.jsonl")
    ap.add_argument("--jd-id", default="redrob_senior_ml")
    ap.add_argument("--model", default="models/model.pt")
    ap.add_argument("--bm25-weight", type=float, default=0.60)
    ap.add_argument("--top-k", type=int, default=1000)
    ap.add_argument(
        "--labeled-only",
        action="store_true",
        help="Evaluate only on labeled candidates instead of treating unlabeled as relevance=0.",
    )
    args = ap.parse_args()

    loaded = load_candidates(args.candidates)
    jd_text = Path(args.jd).read_text(encoding="utf-8")
    labels = load_eval_labels(args.labels, jd_id=args.jd_id)

    if not labels:
        print(f"[evaluate] No labels found for jd_id='{args.jd_id}' in {args.labels}")
        sys.exit(1)

    base_cfg = get_config_for_jd(args.jd_id)
    cfg = type(base_cfg)(
        bm25_weight=args.bm25_weight,
        top_k=args.top_k,
        top_n=base_cfg.top_n,
        yoe_min=base_cfg.yoe_min,
        yoe_max=base_cfg.yoe_max,
        yoe_peak=base_cfg.yoe_peak,
        role_signals=base_cfg.role_signals,
        production_evidence=base_cfg.production_evidence,
        penalty_firms=base_cfg.penalty_firms,
    )

    mode_desc = "labeled_only" if args.labeled_only else "full_corpus (unlabeled=0)"
    meta = load_model_metadata(args.model)
    model_jd_config = meta.get("jd_config") if meta else None
    if meta:
        meta_str = (
            f"jd_config={model_jd_config or 'unknown'} "
            f"train_cands={meta.get('training_candidates')} "
            f"held_out_acc={meta.get('held_out_pairwise_accuracy')} "
            f"seed={meta.get('seed')} commit={meta.get('git_commit')} "
            f"trained_at={meta.get('trained_at')}"
        )
    else:
        meta_str = "no metadata sidecar (legacy checkpoint)"

    print(
        f"[evaluate] Candidates={len(loaded.candidates)}  "
        f"Labels={len(labels)} (jd_id={args.jd_id})  Scope={mode_desc}"
    )
    cand_id_set = {str(c.get("candidate_id", "")) for c in loaded.candidates}
    found_labels = sum(1 for cid in labels if cid in cand_id_set)
    coverage = (found_labels / len(labels)) if labels else 0.0
    print(
        f"[evaluate] Label coverage: {found_labels}/{len(labels)} "
        f"({coverage:.1%}) labeled candidate_ids found in {args.candidates}"
    )
    if coverage < 0.90:
        print(
            f"[evaluate] WARNING: Only {found_labels}/{len(labels)} ({coverage:.1%}) "
            "labeled candidate_ids found (< 90%) — missing IDs count as relevance=0 in full_corpus!"
        )
    print(f"[evaluate] Model={args.model}  Metadata=({meta_str})")
    if model_jd_config != args.jd_id:
        print(
            f"[evaluate] Note: model not trained for this JD "
            f"(model jd_config={model_jd_config or 'unknown'}, eval jd_id={args.jd_id})"
        )
    print()
    print(f"{'Mode':<22} {'NDCG@10 (95% CI)':<24} {'MRR':>7} {'P@5':>7} {'Time(s)':>8}  Top-3 IDs")
    print("-" * 100)

    all_modes: tuple[RankingMode, ...] = ("random", "bm25_only", "heuristic_composite", "ranknet")
    rankings: dict[RankingMode, list[str]] = {}

    for mode in all_modes:
        try:
            res = evaluate_baselines(
                candidates=loaded.candidates,
                jd_text=jd_text,
                relevance_map=labels,
                modes=(mode,),
                model_path=args.model,
                config=cfg,
                labeled_only=args.labeled_only,
            )[mode]
            rankings[mode] = rank_with_mode(
                candidates=loaded.candidates,
                jd_text=jd_text,
                mode=mode,
                model_path=args.model,
                config=cfg,
            )
            ndcg_str = f"{res.ndcg_at_10:.4f} [{res.ndcg_ci_low:.3f}, {res.ndcg_ci_high:.3f}]"
            print(
                f"{mode:<22} {ndcg_str:<24} {res.mrr:>7.4f} {res.precision_at_5:>7.4f} "
                f"{res.latency_seconds:>8.3f}  {', '.join(res.top_5_ids[:3])}"
            )
        except RuntimeError as exc:
            print(f"{mode:<22} {'BLOCKED':<24} {'—':>7} {'—':>7} {'—':>8}  {exc}")

    if len(rankings) >= 2:
        corrs = compute_mode_spearman(rankings)
        avail = list(rankings.keys())
        print("\nSpearman Rank Correlation Across Modes:")
        header = f"{'':<22}" + "".join(f"{m:>20}" for m in avail)
        print(header)
        for m1 in avail:
            row_vals = "".join(f"{corrs[(m1, m2)]:>20.4f}" for m2 in avail)
            print(f"{m1:<22}{row_vals}")


if __name__ == "__main__":
    main()
