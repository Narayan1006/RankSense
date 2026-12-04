"""
Self-contained Google Colab / CI training + evaluation script for RankNet v2 (raw logits).

Usage on Colab (with full 100k dataset or sample_demo.jsonl):
    !git clone https://github.com/Narayan1006/RankSense.git
    %cd RankSense
    !python scripts/colab_train.py --candidates data/sample_demo.jsonl
    # Or with the full 100k dataset:
    !python scripts/colab_train.py --candidates /path/to/candidates.jsonl
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _ensure_deps(repo_root: Path) -> None:
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        print("[colab_train] Installing dependencies from pyproject.toml ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo_root)])

    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    _ensure_deps(repo_root)

    ap = argparse.ArgumentParser(description="Train RankNet v2 (raw logits) and evaluate.")
    ap.add_argument(
        "--candidates",
        default=str(repo_root / "data" / "sample_demo.jsonl"),
        help="Path to candidates JSONL (default: data/sample_demo.jsonl; pass 100k path if available)",
    )
    ap.add_argument("--jd", default=str(repo_root / "data" / "job_description.txt"))
    ap.add_argument("--jd-config", default="redrob_senior_ml")
    ap.add_argument("--out", default=str(repo_root / "models" / "ranknet_v2.pt"))
    ap.add_argument("--pairs", type=int, default=50_000)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    train_cmd = [
        sys.executable,
        str(repo_root / "src" / "train.py"),
        "--candidates",
        args.candidates,
        "--jd",
        args.jd,
        "--jd-config",
        args.jd_config,
        "--out",
        args.out,
        "--pairs",
        str(args.pairs),
        "--epochs",
        str(args.epochs),
    ]
    subprocess.check_call(train_cmd)

    eval_script = repo_root / "src" / "evaluate.py"
    for extra in ([], ["--labeled-only"]):
        subprocess.check_call(
            [
                sys.executable,
                str(eval_script),
                "--candidates",
                str(repo_root / "data" / "sample_demo.jsonl"),
                "--jd",
                args.jd,
                "--labels",
                str(repo_root / "data" / "eval_labels_draft.jsonl"),
                "--model",
                args.out,
                *extra,
            ]
        )


if __name__ == "__main__":
    main()
