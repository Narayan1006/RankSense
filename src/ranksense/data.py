"""Unified JSONL candidate loading and parsing."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class LoadResult:
    candidates: list[dict[str, Any]]
    skipped_lines: int


def parse_candidates_lines(lines: Iterable[str]) -> LoadResult:
    """Parse JSONL lines into candidate dicts, counting malformed lines instead of crashing."""
    candidates: list[dict[str, Any]] = []
    skipped = 0

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if isinstance(obj, dict):
            candidates.append(obj)
        else:
            skipped += 1

    return LoadResult(candidates=candidates, skipped_lines=skipped)


def load_candidates(path: str | Path) -> LoadResult:
    """Load candidates from a JSONL file on disk."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        return parse_candidates_lines(f)
