"""Stage 2: Behavioral and career signal feature extraction."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
from scipy.stats import rankdata

from ranksense.config import RankingConfig

NUM_FEATURES = 11
FEATURE_NAMES = [
    "github_activity_score",
    "recruiter_response_rate",
    "recency_score",
    "interview_completion_rate",
    "notice_score",
    "open_to_work",
    "relocation_bonus",
    "yoe_sweet_spot",
    "title_relevance_score",
    "career_depth_score",
    "consulting_penalty",
]

# Positive budget = 1.15, penalty = -0.15 -> net sum = 1.00
COMPOSITE_WEIGHTS = np.array(
    [0.18, 0.12, 0.09, 0.08, 0.08, 0.07, 0.06, 0.11, 0.16, 0.20, -0.15],
    dtype=np.float32,
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _yoe_sweet_spot(yoe: float, config: RankingConfig) -> float:
    """Non-linear experience curve peaking at config.yoe_peak."""
    if yoe <= 0:
        return 0.0
    if yoe < config.yoe_min:
        return (yoe / config.yoe_min) * 0.55
    if yoe <= config.yoe_max:
        return max(0.0, 1.0 - abs(yoe - config.yoe_peak) / config.yoe_peak)
    if yoe <= config.yoe_max + 5.0:
        return 0.75 - (yoe - config.yoe_max) * 0.03
    return 0.60


def _title_relevance(candidate: dict[str, Any], role_signals: frozenset[str]) -> float:
    """Score whether current and recent job titles match configured role signals."""
    if not role_signals:
        return 0.0
    score = 0.0
    profile = candidate.get("profile") or {}
    if isinstance(profile, dict):
        current = str(profile.get("current_title") or "").lower()
        if any(kw in current for kw in role_signals):
            score += 0.6

    history = candidate.get("career_history") or []
    if isinstance(history, list):
        for role in history[:3]:
            if not isinstance(role, dict):
                continue
            role_title = str(role.get("title") or "").lower()
            if any(kw in role_title for kw in role_signals):
                score += 0.2

    return min(score, 1.0)


def _career_depth(candidate: dict[str, Any], production_evidence: frozenset[str]) -> float:
    """Scan career descriptions for evidence of production delivery."""
    if not production_evidence:
        return 0.0
    history = candidate.get("career_history") or []
    if not isinstance(history, list):
        return 0.0

    full_text = " ".join(
        str(role.get("description") or "")
        for role in history
        if isinstance(role, dict)
    ).lower()
    if not full_text.strip():
        return 0.0

    hits = sum(1 for kw in production_evidence if kw in full_text)
    return min(hits / 6.0, 1.0)


def _consulting_penalty(candidate: dict[str, Any], penalty_firms: frozenset[str]) -> float:
    """Fraction of career duration spent at configured penalty firms in [0, 1]."""
    if not penalty_firms:
        return 0.0
    history = candidate.get("career_history") or []
    if not isinstance(history, list) or not history:
        return 0.0

    total = 0.0
    consult = 0.0
    for role in history:
        if not isinstance(role, dict):
            continue
        dur = max(0.0, _safe_float(role.get("duration_months"), 0.0))
        total += dur
        company = str(role.get("company") or "").lower()
        if any(firm in company for firm in penalty_firms):
            consult += dur

    if total <= 0.0:
        return 0.0
    return min(consult / total, 1.0)


def extract_raw_features(
    candidate: dict[str, Any],
    config: RankingConfig | None = None,
    reference_ord: int | None = None,
) -> np.ndarray:
    """Extract 11 raw behavioral/career features as float32 shape (11,)."""
    cfg = config or RankingConfig()
    ref_ord = (
        reference_ord
        if reference_ord is not None
        else (cfg.reference_date or date.today()).toordinal()
    )

    signals = candidate.get("redrob_signals") or {}
    if not isinstance(signals, dict):
        signals = {}
    profile = candidate.get("profile") or {}
    if not isinstance(profile, dict):
        profile = {}

    github = max(0.0, _safe_float(signals.get("github_activity_score"), 0.0))
    rrr = max(0.0, min(1.0, _safe_float(signals.get("recruiter_response_rate"), 0.0)))

    las = str(signals.get("last_active_date") or "")
    try:
        y, m, d = las.split("-")
        days_since = max(0, ref_ord - date(int(y), int(m), int(d)).toordinal())
    except (ValueError, TypeError):
        days_since = 365
    recency = 1.0 - min(days_since, 730) / 730.0

    icr = max(0.0, min(1.0, _safe_float(signals.get("interview_completion_rate"), 0.0)))

    nd = max(0.0, _safe_float(signals.get("notice_period_days"), 90.0))
    notice = max(0.0, 1.0 - min(nd, 180.0) / 180.0)

    otw = 1.0 if signals.get("open_to_work_flag", False) else 0.0
    reloc = 1.0 if signals.get("willing_to_relocate", False) else 0.0

    yoe = max(0.0, _safe_float(profile.get("years_of_experience"), 0.0))
    yoe_sw = _yoe_sweet_spot(yoe, cfg)
    title_rel = _title_relevance(candidate, cfg.role_signals)
    depth = _career_depth(candidate, cfg.production_evidence)
    penalty = _consulting_penalty(candidate, cfg.penalty_firms)

    return np.array(
        [github, rrr, recency, icr, notice, otw, reloc, yoe_sw, title_rel, depth, penalty],
        dtype=np.float32,
    )


def percentile_normalize(raw: np.ndarray) -> np.ndarray:
    """Percentile-normalise each column. (N, 11) -> (N, 11) in [0, 1]."""
    if raw.size == 0:
        return np.zeros_like(raw, dtype=np.float32)
    n_rows, n_cols = raw.shape
    out = np.zeros_like(raw, dtype=np.float32)
    if n_rows == 1:
        return out
    denom = float(n_rows - 1)
    for j in range(n_cols):
        out[:, j] = (rankdata(raw[:, j], method="average") - 1.0) / denom
    return out


def compute_composite(normed: np.ndarray) -> np.ndarray:
    """Weighted sum of normalized features clamped to [0, 1]."""
    if normed.size == 0:
        return np.zeros(0, dtype=np.float32)
    raw_score = normed @ COMPOSITE_WEIGHTS
    lo, hi = float(raw_score.min()), float(raw_score.max())
    if hi > lo:
        return ((raw_score - lo) / (hi - lo)).astype(np.float32)
    return np.zeros(len(raw_score), dtype=np.float32)


def extract_all_features(
    candidates: list[dict[str, Any]],
    config: RankingConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw (N, 11) and percentile-normalized (N, 11) feature matrices."""
    if not candidates:
        empty = np.zeros((0, NUM_FEATURES), dtype=np.float32)
        return empty, empty.copy()

    cfg = config or RankingConfig()
    ref_ord = (cfg.reference_date or date.today()).toordinal()
    raw = np.stack(
        [extract_raw_features(c, config=cfg, reference_ord=ref_ord) for c in candidates],
        axis=0,
    )
    return raw, percentile_normalize(raw)
