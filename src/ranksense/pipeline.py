"""Unified 2-stage candidate ranking pipeline shared by CLI, API, and UI."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.cache import CachedPoolIndex
from ranksense.config import (
    DEFAULT_CONSULTING_FIRMS,
    DEFAULT_ROLE_SIGNALS,
    RankingConfig,
)
from ranksense.features import (
    FEATURE_NAMES,
    _consulting_penalty,
    _safe_float,
    _title_relevance,
    _yoe_sweet_spot,
    compute_composite,
    extract_all_features,
    percentile_normalize,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RankedCandidate:
    candidate_id: str
    rank: int
    score: float
    bm25_score: float
    ranknet_score: float
    reasoning: str
    candidate: dict[str, Any]
    feature_breakdown: dict[str, float] | None = None


@dataclass(frozen=True)
class RankingResult:
    ranked: list[RankedCandidate]
    total_candidates: int
    pool_size: int
    bm25_seconds: float
    stage2_seconds: float
    total_seconds: float
    used_fallback_composite: bool


def build_reasoning(candidate: dict[str, Any], bm25_norm_score: float) -> str:
    """Generate human-readable ranking explanation without 'Top 0%' artifacts."""
    profile = candidate.get("profile") or {}
    if not isinstance(profile, dict):
        profile = {}
    signals = candidate.get("redrob_signals") or {}
    if not isinstance(signals, dict):
        signals = {}

    title = str(profile.get("current_title") or "Engineer")
    yoe = float(profile.get("years_of_experience") or 0.0)
    rrr = float(signals.get("recruiter_response_rate") or 0.0)
    github = float(signals.get("github_activity_score") or 0.0)
    notice = float(signals.get("notice_period_days") or 90.0)
    otw = bool(signals.get("open_to_work_flag", False))

    sem_pct = int(round(max(0.0, min(1.0, float(bm25_norm_score))) * 100))
    top_pct = max(1, 100 - sem_pct)
    seeking = "actively seeking" if otw else "passive"

    return (
        f"{title} with {yoe:.1f} yrs exp; "
        f"semantic fit top {top_pct}%; "
        f"github={int(github)}; "
        f"response rate {rrr:.2f}; "
        f"notice {int(notice)}d; "
        f"{seeking}"
    )


def rescale_scores(
    scores: list[float],
    lo_target: float = 0.20,
    hi_target: float = 0.99,
) -> list[float]:
    """Linearly rescale scores into [lo_target, hi_target] rounded to 4 decimals."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    span = hi - lo if hi > lo else 1.0
    width = hi_target - lo_target
    return [round(lo_target + width * (v - lo) / span, 4) for v in scores]


def validate_submission(rows: list[dict[str, Any]], expected_count: int = 100) -> list[str]:
    """Validate submission rows for count, rank sequence, monotonicity, and tie-breaking."""
    errors: list[str] = []
    if len(rows) != expected_count:
        errors.append(f"Expected {expected_count} rows, got {len(rows)}")
        return errors

    ranks = [r["rank"] for r in rows]
    scores = [r["score"] for r in rows]

    if sorted(ranks) != list(range(1, expected_count + 1)):
        errors.append(f"Ranks must be exactly 1-{expected_count}")

    for i in range(len(rows) - 1):
        if scores[i] < scores[i + 1]:
            errors.append(
                f"Score not non-increasing at ranks "
                f"{rows[i]['rank']} ({scores[i]}) -> {rows[i + 1]['rank']} ({scores[i + 1]})"
            )
            break

    for i in range(len(rows) - 1):
        if scores[i] == scores[i + 1] and rows[i]["candidate_id"] > rows[i + 1]["candidate_id"]:
            errors.append(
                f"Equal scores at ranks {rows[i]['rank']} and {rows[i + 1]['rank']}: "
                f"tie-break requires candidate_id ascending "
                f"('{rows[i]['candidate_id']}' > '{rows[i + 1]['candidate_id']}')"
            )
            break

    return errors


def rank_candidates(
    candidates: list[dict[str, Any]],
    jd_text: str,
    model_path: str | Path | None = None,
    model: Any | None = None,
    config: RankingConfig | None = None,
    rescale: bool = True,
    cached_index: CachedPoolIndex | None = None,
) -> RankingResult:
    """Run the 2-stage BM25 + RankNet pipeline (reusing cached_index when provided)."""
    cfg = config or RankingConfig()
    total_t0 = time.perf_counter()
    n_cands = len(candidates)

    if n_cands == 0:
        return RankingResult(
            ranked=[],
            total_candidates=0,
            pool_size=0,
            bm25_seconds=0.0,
            stage2_seconds=0.0,
            total_seconds=0.0,
            used_fallback_composite=False,
        )

    # Stage 1: BM25 retrieval on titles (reuse cached index if available)
    t_bm25_start = time.perf_counter()
    if cached_index is not None:
        bm25 = cached_index.bm25
    else:
        corpus = [build_candidate_text(c) for c in candidates]
        bm25 = BM25Retriever().fit(corpus)
    bm25_raw = bm25.score_all(jd_text)
    b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
    bm25_norm = (bm25_raw - b_min) / (b_max - b_min + 1e-9)

    pool_size = min(cfg.top_k, n_cands)
    top_k_idx = np.argpartition(bm25_raw, -pool_size)[-pool_size:]
    top_k_idx = top_k_idx[np.argsort(-bm25_raw[top_k_idx])]
    bm25_seconds = time.perf_counter() - t_bm25_start

    # Stage 2: Behavioral feature extraction + RankNet scoring
    t_s2_start = time.perf_counter()
    if cached_index is not None:
        raw_mat = cached_index.raw_features.copy()
        if (
            cfg.role_signals != DEFAULT_ROLE_SIGNALS
            or cfg.penalty_firms != DEFAULT_CONSULTING_FIRMS
            or cfg.yoe_min != 4.0
            or cfg.yoe_max != 9.0
            or cfg.yoe_peak != 7.0
        ):
            for idx, cand in enumerate(candidates):
                profile = cand.get("profile") or {}
                yoe = (
                    max(0.0, _safe_float(profile.get("years_of_experience"), 0.0))
                    if isinstance(profile, dict)
                    else 0.0
                )
                raw_mat[idx, 7] = _yoe_sweet_spot(yoe, cfg)
                raw_mat[idx, 8] = _title_relevance(cand, cfg.role_signals)
                raw_mat[idx, 10] = _consulting_penalty(cand, cfg.penalty_firms)
        normed = percentile_normalize(raw_mat)
    else:
        _, normed = extract_all_features(candidates, config=cfg)
    topk_normed = normed[top_k_idx]

    used_fallback = False
    ranknet_sc: np.ndarray | None = None
    try:
        from ranksense.model import load_model, predict_scores

        active_model = model
        if active_model is None and model_path is not None:
            active_model = load_model(model_path, device="cpu")
        if active_model is not None:
            ranknet_sc = predict_scores(active_model, topk_normed)
    except Exception as exc:
        logger.warning(
            "Failed to run RankNet (%s); using composite fallback.",
            exc,
        )

    if ranknet_sc is None:
        used_fallback = True
        ranknet_sc = compute_composite(topk_normed)
    elif ranknet_sc.size > 0:
        r_min, r_max = float(ranknet_sc.min()), float(ranknet_sc.max())
        if r_max > r_min:
            ranknet_sc = ((ranknet_sc - r_min) / (r_max - r_min)).astype(np.float32)
        else:
            ranknet_sc = np.zeros_like(ranknet_sc, dtype=np.float32)

    stage2_seconds = time.perf_counter() - t_s2_start

    # Blend Stage 1 + Stage 2
    rank_w = 1.0 - cfg.bm25_weight
    blended = cfg.bm25_weight * bm25_norm[top_k_idx] + rank_w * ranknet_sc

    cand_ids = [str(candidates[i].get("candidate_id", "")) for i in top_k_idx]
    order = sorted(range(pool_size), key=lambda k: (-float(blended[k]), cand_ids[k]))
    top_n_pos = order[: min(cfg.top_n, pool_size)]

    raw_top_scores = [float(blended[p]) for p in top_n_pos]
    final_scores = (
        rescale_scores(raw_top_scores, cfg.rescale_min, cfg.rescale_max)
        if rescale
        else [round(v, 4) for v in raw_top_scores]
    )

    items: list[RankedCandidate] = []
    for pos, final_score in zip(top_n_pos, final_scores, strict=True):
        cand_idx = int(top_k_idx[pos])
        cand = candidates[cand_idx]
        breakdown = {
            name: round(float(normed[cand_idx, j]), 4)
            for j, name in enumerate(FEATURE_NAMES)
        }
        items.append(
            RankedCandidate(
                candidate_id=str(cand.get("candidate_id", "")),
                rank=0,
                score=final_score,
                bm25_score=float(bm25_norm[cand_idx]),
                ranknet_score=float(ranknet_sc[pos]),
                reasoning=build_reasoning(cand, float(bm25_norm[cand_idx])),
                candidate=cand,
                feature_breakdown=breakdown,
            )
        )

    # Sort deterministically after rounding/rescaling and assign 1-based ranks
    items.sort(key=lambda item: (-item.score, item.candidate_id))
    ranked = [
        RankedCandidate(
            candidate_id=item.candidate_id,
            rank=i + 1,
            score=item.score,
            bm25_score=item.bm25_score,
            ranknet_score=item.ranknet_score,
            reasoning=item.reasoning,
            candidate=item.candidate,
            feature_breakdown=item.feature_breakdown,
        )
        for i, item in enumerate(items)
    ]

    return RankingResult(
        ranked=ranked,
        total_candidates=n_cands,
        pool_size=pool_size,
        bm25_seconds=bm25_seconds,
        stage2_seconds=stage2_seconds,
        total_seconds=time.perf_counter() - total_t0,
        used_fallback_composite=used_fallback,
    )
