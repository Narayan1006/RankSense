"""Pairwise Learning-to-Rank Neural Network (RankNet)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ranksense.features import NUM_FEATURES


class RankNet(nn.Module):
    """3-layer MLP outputting raw unbounded relevance logits for pairwise LTR."""

    def __init__(self, in_features: int = NUM_FEATURES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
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
    """RankNet pairwise BCE-with-logits loss on raw score differences."""
    return nn.functional.binary_cross_entropy_with_logits(
        score_i - score_j, label, reduction="mean"
    )


def load_model(path: str | Path, device: str = "cpu") -> RankNet:
    """Load RankNet weights safely using weights_only=True."""
    model = RankNet(NUM_FEATURES)
    state = torch.load(str(path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_scores(model: RankNet, normed_matrix: np.ndarray) -> np.ndarray:
    """Run inference on normalized features (N, 11) -> (N,) float32 raw logits."""
    if normed_matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    t = torch.tensor(normed_matrix, dtype=torch.float32)
    return model.score(t).numpy()


def model_metadata_path(model_path: str | Path) -> Path:
    """Return the JSON metadata sidecar path next to a .pt model file."""
    p = Path(model_path)
    return p.with_suffix(".meta.json")


def save_model_metadata(model_path: str | Path, metadata: dict[str, Any]) -> Path:
    """Write model metadata JSON sidecar next to the .pt checkpoint."""
    meta_path = model_metadata_path(model_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path


def load_model_metadata(model_path: str | Path) -> dict[str, Any] | None:
    """Load model metadata JSON sidecar if it exists, otherwise return None."""
    meta_path = model_metadata_path(model_path)
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))
