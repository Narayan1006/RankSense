"""Torch-free model metadata sidecar utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def model_metadata_path(model_path: str | Path) -> Path:
    """Return the JSON metadata sidecar path next to a .pt model file."""
    return Path(model_path).with_suffix(".meta.json")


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
