"""2-stage RankNet training CLI with 80/20 candidate_id held-out split and metadata sidecar."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.config import get_config_for_jd
from ranksense.data import load_candidates
from ranksense.features import NUM_FEATURES, compute_composite, extract_all_features
from ranksense.metadata import save_model_metadata
from ranksense.model import RankNet, pairwise_loss


def split_candidates_by_id(
    candidates: list[dict[str, Any]],
    val_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Deterministically split candidate indices into (train_idx, held_out_idx) by candidate_id."""
    n_cands = len(candidates)
    if n_cands < 2:
        return list(range(n_cands)), []

    id_pairs = sorted((str(c.get("candidate_id", i)), i) for i, c in enumerate(candidates))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_cands)
    n_val = max(1, int(round(n_cands * val_fraction)))
    n_val = min(n_val, n_cands - 1)

    val_idx = sorted(id_pairs[int(p)][1] for p in perm[:n_val])
    train_idx = sorted(id_pairs[int(p)][1] for p in perm[n_val:])
    return train_idx, val_idx


def generate_pairs(
    composite: np.ndarray,
    n_pairs: int = 50_000,
    threshold: float = 0.08,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample candidate pairs where composite score differs by >= threshold."""
    if rng is None:
        rng = np.random.default_rng(42)

    n_cands = len(composite)
    if n_cands < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    idx_i: list[int] = []
    idx_j: list[int] = []
    attempts = 0
    max_attempts = n_pairs * 20

    while len(idx_i) < n_pairs and attempts < max_attempts:
        a, b = int(rng.integers(0, n_cands)), int(rng.integers(0, n_cands))
        if a != b and abs(composite[a] - composite[b]) >= threshold:
            if composite[a] > composite[b]:
                idx_i.append(a)
                idx_j.append(b)
            else:
                idx_i.append(b)
                idx_j.append(a)
        attempts += 1

    return np.array(idx_i, dtype=np.int64), np.array(idx_j, dtype=np.int64)


def compute_pairwise_accuracy(
    model: RankNet,
    normed_matrix: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
) -> float:
    """Compute fraction of pairs where model(i) > model(j)."""
    if len(idx_i) == 0:
        return 0.0
    model.eval()
    with torch.no_grad():
        si = model(torch.tensor(normed_matrix[idx_i], dtype=torch.float32))
        sj = model(torch.tensor(normed_matrix[idx_j], dtype=torch.float32))
        return float((si > sj).float().mean().item())


def train_ranknet(
    normed_matrix: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> tuple[RankNet, float]:
    """Train RankNet on pairwise feature indices and return (model, final_epoch_loss)."""
    model = RankNet(NUM_FEATURES)
    opt = optim.Adam(model.parameters(), lr=lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    labels = torch.ones(len(idx_i), dtype=torch.float32)

    feat_i = torch.tensor(normed_matrix[idx_i], dtype=torch.float32)
    feat_j = torch.tensor(normed_matrix[idx_j], dtype=torch.float32)
    ds = TensorDataset(feat_i, feat_j, labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    params = sum(p.numel() for p in model.parameters())
    print(f"\n[train] RankNet  features={NUM_FEATURES}  params={params:,}  epochs={epochs}")

    final_loss = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        total_loss = 0.0
        model.train()
        for xi, xj, lbl in loader:
            opt.zero_grad()
            loss = pairwise_loss(model(xi), model(xj), lbl)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(lbl)
        sched.step()
        final_loss = total_loss / max(len(idx_i), 1)
        print(
            f"  Epoch {epoch:>2}/{epochs}  loss={final_loss:.6f}  "
            f"lr={sched.get_last_lr()[0]:.6f}  {time.perf_counter()-t0:.1f}s"
        )

    return model, final_loss


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="Train RankNet on heuristic pseudo-labels.")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--jd", required=True)
    ap.add_argument(
        "--jd-config",
        default="redrob_senior_ml",
        help="JD config preset (e.g. redrob_senior_ml, backend_senior)",
    )
    ap.add_argument("--out", default="models/ranknet_v2.pt")
    ap.add_argument("--pairs", type=int, default=50_000)
    ap.add_argument("--val-pairs", type=int, default=10_000)
    ap.add_argument("--threshold", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--val-fraction", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    total_t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(f"[train] Loading {args.candidates} ...", flush=True)
    loaded = load_candidates(args.candidates)
    candidates = loaded.candidates
    jd_text = Path(args.jd).read_text(encoding="utf-8")
    print(f"  Total: {len(candidates):,} (skipped {loaded.skipped_lines})", flush=True)

    train_idx, val_idx = split_candidates_by_id(
        candidates, val_fraction=args.val_fraction, seed=args.seed
    )
    held_out_ids = [str(candidates[i].get("candidate_id", "")) for i in val_idx]
    print(
        f"[train] Split by candidate_id (seed={args.seed}): "
        f"train={len(train_idx):,}  held_out={len(val_idx):,}",
        flush=True,
    )
    print(f"[train] Held-out sample IDs (first 10): {', '.join(held_out_ids[:10])}", flush=True)

    corpus = [build_candidate_text(c) for c in candidates]
    bm25 = BM25Retriever().fit(corpus)
    bm25_raw = bm25.score_all(jd_text)
    b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
    bm25_norm = (bm25_raw - b_min) / (b_max - b_min + 1e-9)

    cfg = get_config_for_jd(args.jd_config)
    print(f"[train] Using JD config preset: {args.jd_config}", flush=True)
    _, normed = extract_all_features(candidates, config=cfg)
    behav_composite = compute_composite(normed)
    composite = 0.60 * bm25_norm + 0.40 * behav_composite

    train_normed = normed[train_idx]
    train_comp = composite[train_idx]
    tr_i, tr_j = generate_pairs(train_comp, args.pairs, args.threshold, rng=rng)
    print(f"[train] Generated {len(tr_i):,} train pairs", flush=True)

    val_normed = normed[val_idx]
    val_comp = composite[val_idx]
    va_i, va_j = generate_pairs(val_comp, args.val_pairs, args.threshold, rng=rng)
    print(f"[train] Generated {len(va_i):,} held-out pairs", flush=True)

    model, final_loss = train_ranknet(train_normed, tr_i, tr_j, epochs=args.epochs)
    held_out_acc = compute_pairwise_accuracy(model, val_normed, va_i, va_j)
    print(
        f"\n[train] Final train loss: {final_loss:.6f}  |  "
        f"Held-out pairwise accuracy: {held_out_acc:.4f}"
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)

    metadata = {
        "model_path": str(out_path),
        "jd_config": args.jd_config,
        "total_dataset_candidates": len(candidates),
        "training_candidates": len(train_idx),
        "held_out_candidates": len(val_idx),
        "held_out_sample_ids": held_out_ids[:20],
        "train_pairs": int(len(tr_i)),
        "held_out_pairs": int(len(va_i)),
        "seed": args.seed,
        "epochs": args.epochs,
        "final_train_loss": round(final_loss, 6),
        "held_out_pairwise_accuracy": round(held_out_acc, 4),
        "git_commit": _get_git_commit(),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = save_model_metadata(out_path, metadata)
    print(f"[train] Model saved -> {out_path}")
    print(f"[train] Metadata saved -> {meta_path}")
    print(f"[train] Total time: {time.perf_counter()-total_t0:.1f}s")


if __name__ == "__main__":
    main()
