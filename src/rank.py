"""2-stage candidate ranking CLI entrypoint."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.config import RankingConfig
from ranksense.data import load_candidates
from ranksense.pipeline import rank_candidates, validate_submission


def main() -> None:
    ap = argparse.ArgumentParser(description="Rank candidates against a Job Description.")
    ap.add_argument("--candidates", required=True, help="Path to candidates JSONL file")
    ap.add_argument("--jd", required=True, help="Path to Job Description text file")
    ap.add_argument("--out", default="output/submission.csv", help="Output CSV path")
    ap.add_argument(
        "--model", default="models/model.pt", help="Path to trained RankNet weights"
    )
    ap.add_argument("--top-k", type=int, default=1000, help="BM25 pool size (default: 1000)")
    ap.add_argument(
        "--top-n", type=int, default=100, help="Number of top candidates (default: 100)"
    )
    ap.add_argument(
        "--bm25-weight",
        type=float,
        default=0.60,
        help="Weight for BM25 score in final blend (default: 0.60)",
    )
    args = ap.parse_args()

    print(f"[rank] Loading {args.candidates} ...", flush=True)
    loaded = load_candidates(args.candidates)
    if loaded.skipped_lines:
        print(f"[rank] Skipped {loaded.skipped_lines} malformed lines", flush=True)
    print(f"  Total: {len(loaded.candidates):,}", flush=True)

    jd_text = Path(args.jd).read_text(encoding="utf-8")
    cfg = RankingConfig(
        bm25_weight=args.bm25_weight,
        top_k=args.top_k,
        top_n=args.top_n,
    )

    result = rank_candidates(
        candidates=loaded.candidates,
        jd_text=jd_text,
        model_path=args.model,
        config=cfg,
        rescale=True,
    )

    rows = [
        {
            "candidate_id": r.candidate_id,
            "rank": r.rank,
            "score": r.score,
            "reasoning": r.reasoning,
        }
        for r in result.ranked
    ]

    expected = min(args.top_n, len(loaded.candidates))
    errors = validate_submission(rows, expected_count=expected)
    if errors:
        print("\n[rank] ** Validation FAILED **")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    print("[rank] Validation passed")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[rank] Written -> {out_path}")
    print("[rank] Top 5:")
    for row in rows[:5]:
        print(
            f"  Rank {row['rank']:>3}: {row['candidate_id']}  "
            f"score={row['score']:.4f}  {row['reasoning'][:70]}"
        )
    print(
        f"\n[rank] BM25={result.bm25_seconds:.1f}s  "
        f"Stage2={result.stage2_seconds:.1f}s  "
        f"Total={result.total_seconds:.1f}s"
    )


if __name__ == "__main__":
    main()
