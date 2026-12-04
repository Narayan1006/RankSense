"""Convert a filled-in labeling worksheet CSV into validated eval_labels.jsonl."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def convert_worksheet_to_labels(
    in_csv: str | Path,
    out_jsonl: str | Path,
    allow_partial: bool = False,
) -> tuple[int, int]:
    """
    Validate a labeled worksheet CSV and write JSONL judgments (jd_id, candidate_id, relevance).

    Validates:
    - No duplicate (jd_id, candidate_id) pairs
    - Every non-blank relevance is an integer in 0..3
    - No blank relevance values unless allow_partial=True

    Returns (written_count, unlabeled_count).
    """
    in_path = Path(in_csv)
    seen: set[tuple[str, str]] = set()
    records: list[dict[str, object]] = []
    unlabeled_count = 0

    with in_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row_num, row in enumerate(reader, start=2):
            jd_id = (row.get("jd_id") or "").strip()
            cid = (row.get("candidate_id") or "").strip()
            if not jd_id or not cid:
                raise ValueError(f"Row {row_num}: missing jd_id or candidate_id")

            key = (jd_id, cid)
            if key in seen:
                raise ValueError(f"Row {row_num}: duplicate (jd_id, candidate_id) pair {key}")
            seen.add(key)

            raw_rel = (row.get("relevance") or "").strip()
            if raw_rel == "":
                unlabeled_count += 1
                continue

            try:
                rel = int(raw_rel)
            except ValueError as exc:
                raise ValueError(
                    f"Row {row_num}: relevance must be integer 0-3, got '{raw_rel}'"
                ) from exc

            if rel < 0 or rel > 3:
                raise ValueError(f"Row {row_num}: relevance must be in 0..3, got {rel}")

            records.append({"jd_id": jd_id, "candidate_id": cid, "relevance": rel})

    if unlabeled_count > 0 and not allow_partial:
        raise ValueError(
            f"Found {unlabeled_count} unlabeled rows in '{in_path}'. "
            "Fill in all rows or pass --allow-partial to write a partial file."
        )

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return len(records), unlabeled_count


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert labeled worksheet CSV to eval_labels.jsonl.")
    ap.add_argument(
        "--in",
        dest="in_csv",
        default="data/labeling_worksheet_labeled.csv",
        help="Input labeled CSV path",
    )
    ap.add_argument(
        "--out",
        dest="out_jsonl",
        default="data/eval_labels.jsonl",
        help="Output JSONL path",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow writing partial labels even when some rows are blank",
    )
    args = ap.parse_args()

    try:
        written, skipped = convert_worksheet_to_labels(
            in_csv=args.in_csv,
            out_jsonl=args.out_jsonl,
            allow_partial=args.allow_partial,
        )
    except (OSError, ValueError) as exc:
        print(f"[labels] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"[labels] Wrote {written} validated judgments -> {args.out_jsonl} "
        f"(unlabeled rows skipped: {skipped})"
    )


if __name__ == "__main__":
    main()
