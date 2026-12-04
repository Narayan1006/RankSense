"""Generate a blind, deduplicated, shuffled labeling worksheet across multiple JDs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.config import get_config_for_jd
from ranksense.data import load_candidates
from ranksense.eval import generate_blind_worksheet


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate blind labeling worksheet CSV (supports full 100k dataset via --candidates)."
    )
    ap.add_argument("--candidates", default="data/sample_demo.jsonl", help="Path to candidates JSONL")
    ap.add_argument("--model", default="models/model.pt", help="Path to RankNet weights")
    ap.add_argument("--out", default="data/labeling_worksheet.csv", help="Output CSV path")
    ap.add_argument("--top-n", type=int, default=20, help="Top N per mode to pool (default: 20)")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow generating a partial draft worksheet if RankNet is unavailable.",
    )
    ap.add_argument(
        "--no-merge",
        action="store_true",
        help="Do not preserve existing relevance labels if output CSV already exists.",
    )
    args = ap.parse_args()

    loaded = load_candidates(args.candidates)
    jds = [
        (
            "redrob_senior_ml",
            Path("data/job_description.txt").read_text(encoding="utf-8"),
            get_config_for_jd("redrob_senior_ml"),
        ),
        (
            "backend_senior",
            Path("data/job_description_backend.txt").read_text(encoding="utf-8"),
            get_config_for_jd("backend_senior"),
        ),
    ]
    try:
        total, warnings = generate_blind_worksheet(
            candidates=loaded.candidates,
            jds=jds,
            out_csv=args.out,
            model_path=args.model,
            pool_top_n=args.top_n,
            require_all_modes=not args.allow_partial,
            merge_existing=not args.no_merge,
        )
    except RuntimeError as exc:
        print(f"[worksheet] ERROR: {exc}", file=sys.stderr)
        print("[worksheet] Pass --allow-partial only for a non-final draft.", file=sys.stderr)
        sys.exit(1)

    print(f"[worksheet] Wrote {total} blind rows -> {args.out}")
    for w in warnings:
        print(f"[worksheet] Note: {w}")


if __name__ == "__main__":
    main()
