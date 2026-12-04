"""2-stage RankNet training CLI (trained on heuristic pseudo-labels)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.data import load_candidates
from ranksense.features import NUM_FEATURES, compute_composite, extract_all_features
from ranksense.model import RankNet, pairwise_loss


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


def train_ranknet(
    normed_matrix: np.ndarray,
    idx_i: np.ndarray,
    idx_j: np.ndarray,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> RankNet:
    """Train RankNet on pairwise feature indices."""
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
        avg = total_loss / max(len(idx_i), 1)
        print(
            f"  Epoch {epoch:>2}/{epochs}  loss={avg:.6f}  "
            f"lr={sched.get_last_lr()[0]:.6f}  {time.perf_counter()-t0:.1f}s"
        )

    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Train RankNet on heuristic pseudo-labels.")
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--jd", required=True)
    ap.add_argument("--out", default="models/ranknet_v2.pt")
    ap.add_argument("--pairs", type=int, default=50_000)
    ap.add_argument("--threshold", type=float, default=0.08)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    total_t0 = time.perf_counter()
    print(f"[train] Loading {args.candidates} ...", flush=True)
    loaded = load_candidates(args.candidates)
    candidates = loaded.candidates
    jd_text = Path(args.jd).read_text(encoding="utf-8")
    print(f"  Total: {len(candidates):,} (skipped {loaded.skipped_lines})", flush=True)

    corpus = [build_candidate_text(c) for c in candidates]
    bm25 = BM25Retriever().fit(corpus)
    bm25_raw = bm25.score_all(jd_text)
    b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
    bm25_norm = (bm25_raw - b_min) / (b_max - b_min + 1e-9)

    _, normed = extract_all_features(candidates)
    behav_composite = compute_composite(normed)
    composite = 0.60 * bm25_norm + 0.40 * behav_composite

    idx_i, idx_j = generate_pairs(composite, args.pairs, args.threshold)
    print(f"[train] Generated {len(idx_i):,} pairs", flush=True)

    model = train_ranknet(normed, idx_i, idx_j, epochs=args.epochs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"\n[train] Model saved -> {out_path} in {time.perf_counter()-total_t0:.1f}s")


if __name__ == "__main__":
    main()
