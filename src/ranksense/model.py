"""Pairwise Learning-to-Rank Neural Network (RankNet)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ranksense.features import NUM_FEATURES


class RankNet(nn.Module):
    """3-layer MLP for pairwise candidate re-ranking."""

    def __init__(self, in_features: int = NUM_FEATURES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward(x)


def pairwise_loss(
    score_i: torch.Tensor,
    score_j: torch.Tensor,
    label: torch.Tensor,
) -> torch.Tensor:
    """RankNet pairwise BCE loss (label=1 if i > j, 0 if j > i, 0.5 if tied)."""
    diff = score_i - score_j
    return nn.functional.binary_cross_entropy(torch.sigmoid(diff), label, reduction="mean")


def load_model(path: str | Path, device: str = "cpu") -> RankNet:
    """Load RankNet weights safely using weights_only=True."""
    model = RankNet(NUM_FEATURES)
    state = torch.load(str(path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_scores(model: RankNet, normed_matrix: np.ndarray) -> np.ndarray:
    """Run inference on normalized features (N, 11) -> (N,) float32 scores."""
    if normed_matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    t = torch.tensor(normed_matrix, dtype=torch.float32)
    return model.score(t).numpy()
