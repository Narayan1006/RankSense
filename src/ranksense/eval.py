"""Offline evaluation: NDCG@K, MRR, Precision@K, bootstrap CIs, and blind worksheet."""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from scipy.stats import spearmanr

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.config import RankingConfig
from ranksense.features import compute_composite, extract_all_features

RankingMode = Literal["random", "bm25_only", "heuristic_composite", "ranknet"]


@dataclass(frozen=True)
class EvalJudgment:
    jd_id: str
    candidate_id: str
    relevance: int  # 0 (irrelevant) .. 3 (strong fit)


@dataclass(frozen=True)
class BaselineEvalResult:
    mode: RankingMode
    ndcg_at_10: float
    ndcg_ci_low: float
    ndcg_ci_high: float
    mrr: float
    precision_at_5: float
    evaluated_candidates: int
    labeled_only: bool
    top_5_ids: list[str]
    latency_seconds: float


def load_eval_labels(path: str | Path, jd_id: str | None = None) -> dict[str, int]:
    """Load JSONL relevance judgments (jd_id, candidate_id, relevance 0-3)."""
    labels: dict[str, int] = {}
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no}: expected JSON object")
            row_jd = str(obj["jd_id"])
            if jd_id is not None and row_jd != jd_id:
                continue
            cid = str(obj["candidate_id"])
            rel = int(obj["relevance"])
            if rel < 0 or rel > 3:
                raise ValueError(f"Line {line_no}: relevance must be 0..3, got {rel}")
            labels[cid] = rel
    return labels


def _filter_ranked_ids(
    ranked_ids: list[str],
    relevance_map: dict[str, int],
    labeled_only: bool,
) -> list[str]:
    if not labeled_only:
        return ranked_ids
    return [cid for cid in ranked_ids if cid in relevance_map]


def dcg_at_k(relevances: list[int], k: int) -> float:
    """Compute Discounted Cumulative Gain at cutoff k using 2^rel - 1 gain."""
    total = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            total += (2**rel - 1) / math.log2(i + 2)
    return total


def ndcg_at_k(
    ranked_ids: list[str],
    relevance_map: dict[str, int],
    k: int = 10,
    labeled_only: bool = False,
) -> float:
    """
    Compute Normalized DCG@K.

    Unlabeled candidate handling:
    - labeled_only=False (default): unlabeled candidates in ranked_ids receive relevance=0
      (conservative lower bound when pooling is incomplete).
    - labeled_only=True: filters ranked_ids to candidates present in relevance_map before
      computing DCG@K.
    """
    if k <= 0 or not relevance_map:
        return 0.0
    effective_ids = _filter_ranked_ids(ranked_ids, relevance_map, labeled_only)
    actual_rels = [relevance_map.get(cid, 0) for cid in effective_ids[:k]]
    ideal_rels = sorted(relevance_map.values(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0.0:
        return 0.0
    return dcg_at_k(actual_rels, k) / idcg


def precision_at_k(
    ranked_ids: list[str],
    relevance_map: dict[str, int],
    k: int = 5,
    min_relevance: int = 2,
    labeled_only: bool = False,
) -> float:
    """Compute Precision@K: fraction of top-K candidates with relevance >= min_relevance."""
    if k <= 0:
        return 0.0
    effective_ids = _filter_ranked_ids(ranked_ids, relevance_map, labeled_only)
    top_k = effective_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for cid in top_k if relevance_map.get(cid, 0) >= min_relevance)
    return hits / float(len(top_k))


def mrr(
    ranked_ids: list[str],
    relevance_map: dict[str, int],
    min_relevance: int = 2,
    labeled_only: bool = False,
) -> float:
    """Compute Mean Reciprocal Rank for first candidate with relevance >= min_relevance."""
    effective_ids = _filter_ranked_ids(ranked_ids, relevance_map, labeled_only)
    for idx, cid in enumerate(effective_ids, start=1):
        if relevance_map.get(cid, 0) >= min_relevance:
            return 1.0 / idx
    return 0.0


def bootstrap_ndcg_ci(
    ranked_ids: list[str],
    relevance_map: dict[str, int],
    k: int = 10,
    n_bootstrap: int = 1000,
    seed: int = 42,
    labeled_only: bool = False,
) -> tuple[float, float, float]:
    """
    Estimate 95% bootstrap confidence interval for NDCG@K by resampling labeled items.
    Returns (point_estimate, ci_low_2_5, ci_high_97_5).
    """
    point = ndcg_at_k(ranked_ids, relevance_map, k=k, labeled_only=labeled_only)
    labeled_keys = [cid for cid in ranked_ids if cid in relevance_map]
    if len(labeled_keys) < 2 or n_bootstrap <= 0:
        return point, point, point

    pos_map = {cid: idx for idx, cid in enumerate(ranked_ids)}
    rng = np.random.default_rng(seed)
    samples = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        sampled_keys = rng.choice(labeled_keys, size=len(labeled_keys), replace=True)
        # Preserve relative ranking order of sampled labeled items; assign unique synthetic IDs
        sampled_ordered = sorted(
            ((pos_map[cid], idx, cid) for idx, cid in enumerate(sampled_keys)),
            key=lambda t: (t[0], t[1]),
        )
        boot_rel_map = {f"{cid}#{idx}": relevance_map[cid] for _, idx, cid in sampled_ordered}
        if labeled_only:
            boot_ranked = [f"{cid}#{idx}" for _, idx, cid in sampled_ordered]
        else:
            # Keep non-labeled positions as 0-relevance placeholders
            sampled_at_pos: dict[int, list[str]] = {}
            for pos, idx, cid in sampled_ordered:
                sampled_at_pos.setdefault(pos, []).append(f"{cid}#{idx}")
            boot_ranked = []
            for pos, cid in enumerate(ranked_ids):
                if pos in sampled_at_pos:
                    boot_ranked.extend(sampled_at_pos[pos])
                elif cid not in relevance_map:
                    boot_ranked.append(cid)
        samples[b] = ndcg_at_k(boot_ranked, boot_rel_map, k=k, labeled_only=labeled_only)

    ci_low, ci_high = np.percentile(samples, [2.5, 97.5])
    return point, float(ci_low), float(ci_high)


def rank_with_mode(
    candidates: list[dict[str, Any]],
    jd_text: str,
    mode: RankingMode,
    model_path: str | Path | None = None,
    config: RankingConfig | None = None,
    seed: int = 42,
) -> list[str]:
    """Return ordered candidate_ids for a baseline mode (no silent fallback)."""
    cfg = config or RankingConfig()
    n_cands = len(candidates)
    if n_cands == 0:
        return []

    cand_ids = [str(c.get("candidate_id", "")) for c in candidates]

    if mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_cands)
        return [cand_ids[int(i)] for i in perm]

    corpus = [build_candidate_text(c) for c in candidates]
    bm25 = BM25Retriever().fit(corpus)
    bm25_raw = bm25.score_all(jd_text)
    b_min, b_max = float(bm25_raw.min()), float(bm25_raw.max())
    bm25_norm = (bm25_raw - b_min) / (b_max - b_min + 1e-9)

    if mode == "bm25_only":
        order = sorted(range(n_cands), key=lambda i: (-float(bm25_norm[i]), cand_ids[i]))
        return [cand_ids[i] for i in order]

    pool_size = min(cfg.top_k, n_cands)
    top_k_idx = np.argpartition(bm25_raw, -pool_size)[-pool_size:]
    top_k_idx = top_k_idx[np.argsort(-bm25_raw[top_k_idx])]

    _, normed = extract_all_features(candidates, config=cfg)
    topk_normed = normed[top_k_idx]

    if mode == "heuristic_composite":
        stage2_scores = compute_composite(topk_normed)
    elif mode == "ranknet":
        if model_path is None:
            raise ValueError("model_path is required for mode='ranknet'")
        try:
            from ranksense.model import load_model, predict_scores

            model = load_model(model_path, device="cpu")
            raw_logits = predict_scores(model, topk_normed)
            r_min, r_max = float(raw_logits.min()), float(raw_logits.max())
            if r_max > r_min:
                stage2_scores = ((raw_logits - r_min) / (r_max - r_min)).astype(np.float32)
            else:
                stage2_scores = np.zeros_like(raw_logits, dtype=np.float32)
        except Exception as exc:
            raise RuntimeError(
                f"Real RankNet evaluation failed (refusing composite fallback): {exc}"
            ) from exc
    else:
        raise ValueError(f"Unsupported ranking mode: {mode}")

    rank_w = 1.0 - cfg.bm25_weight
    blended = cfg.bm25_weight * bm25_norm[top_k_idx] + rank_w * stage2_scores
    pool_order = sorted(
        range(pool_size),
        key=lambda k: (-float(blended[k]), cand_ids[int(top_k_idx[k])]),
    )
    ranked_pool_ids = [cand_ids[int(top_k_idx[pos])] for pos in pool_order]

    in_pool = set(ranked_pool_ids)
    tail_order = sorted(
        (i for i in range(n_cands) if cand_ids[i] not in in_pool),
        key=lambda i: (-float(bm25_norm[i]), cand_ids[i]),
    )
    return ranked_pool_ids + [cand_ids[i] for i in tail_order]


def evaluate_baselines(
    candidates: list[dict[str, Any]],
    jd_text: str,
    relevance_map: dict[str, int],
    modes: tuple[RankingMode, ...] = ("random", "bm25_only", "heuristic_composite", "ranknet"),
    model_path: str | Path | None = None,
    config: RankingConfig | None = None,
    k: int = 10,
    labeled_only: bool = False,
    n_bootstrap: int = 1000,
) -> dict[RankingMode, BaselineEvalResult]:
    """Evaluate selected ranking modes against relevance_map."""
    results: dict[RankingMode, BaselineEvalResult] = {}
    for mode in modes:
        t0 = time.perf_counter()
        ranked_ids = rank_with_mode(
            candidates=candidates,
            jd_text=jd_text,
            mode=mode,
            model_path=model_path,
            config=config,
        )
        elapsed = time.perf_counter() - t0
        point, ci_low, ci_high = bootstrap_ndcg_ci(
            ranked_ids=ranked_ids,
            relevance_map=relevance_map,
            k=k,
            n_bootstrap=n_bootstrap,
            labeled_only=labeled_only,
        )
        results[mode] = BaselineEvalResult(
            mode=mode,
            ndcg_at_10=point,
            ndcg_ci_low=ci_low,
            ndcg_ci_high=ci_high,
            mrr=mrr(ranked_ids, relevance_map, min_relevance=2, labeled_only=labeled_only),
            precision_at_5=precision_at_k(
                ranked_ids, relevance_map, k=5, min_relevance=2, labeled_only=labeled_only
            ),
            evaluated_candidates=len(candidates),
            labeled_only=labeled_only,
            top_5_ids=ranked_ids[:5],
            latency_seconds=elapsed,
        )
    return results


def compute_mode_spearman(
    rankings: dict[RankingMode, list[str]],
) -> dict[tuple[RankingMode, RankingMode], float]:
    """Compute pairwise Spearman rank correlation across evaluated modes."""
    modes = list(rankings.keys())
    if not modes:
        return {}
    ref_ids = rankings[modes[0]]
    rank_vectors: dict[RankingMode, list[int]] = {}
    for mode, ordered_ids in rankings.items():
        pos = {cid: idx for idx, cid in enumerate(ordered_ids)}
        rank_vectors[mode] = [pos[cid] for cid in ref_ids]

    corrs: dict[tuple[RankingMode, RankingMode], float] = {}
    for m1 in modes:
        for m2 in modes:
            val = float(spearmanr(rank_vectors[m1], rank_vectors[m2]).statistic)
            corrs[(m1, m2)] = 0.0 if math.isnan(val) else val
    return corrs


def generate_blind_worksheet(
    candidates: list[dict[str, Any]],
    jds: list[tuple[str, str, RankingConfig]],
    out_csv: str | Path,
    model_path: str | Path | None = None,
    pool_top_n: int = 20,
    seed: int = 42,
    require_all_modes: bool = True,
    merge_existing: bool = True,
    model_jd_config: str | None = None,
) -> tuple[int, list[str]]:
    """
    Pool top-N candidates from bm25_only, heuristic_composite, and ranknet,
    deduplicate per JD, shuffle blindly, and write a compact CSV with relevance column.

    If require_all_modes=True, raises RuntimeError if any mode (such as ranknet) fails.
    If merge_existing=True and out_csv already exists, preserves any non-empty relevance
    labels keyed by (jd_id, candidate_id) when adding new pooled candidates.
    Returns (total_rows_written, warnings).
    """
    out_path = Path(out_csv)
    if "_labeled" in out_path.name.lower():
        raise ValueError(
            f"Refusing to overwrite protected labeled worksheet path: '{out_path}'"
        )
    existing_labels: dict[tuple[str, str], str] = {}
    if merge_existing and out_path.exists():
        with out_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rel = (row.get("relevance") or "").strip()
                if rel != "":
                    existing_labels[(row["jd_id"], row["candidate_id"])] = rel

    cand_by_id = {str(c.get("candidate_id", "")): c for c in candidates}
    rng = np.random.default_rng(seed)
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []

    for jd_id, jd_text, cfg in jds:
        pooled_ids: set[str] = set()
        for mode in ("bm25_only", "heuristic_composite", "ranknet"):
            if mode == "ranknet" and model_jd_config is not None and model_jd_config != jd_id:
                warnings.append(
                    f"{jd_id}/ranknet: excluded — model not trained for this JD "
                    f"(trained on '{model_jd_config}')"
                )
                continue
            try:
                ranked = rank_with_mode(
                    candidates=candidates,
                    jd_text=jd_text,
                    mode=mode,
                    model_path=model_path,
                    config=cfg,
                )
                pooled_ids.update(ranked[:pool_top_n])
            except RuntimeError as exc:
                if require_all_modes:
                    raise RuntimeError(
                        f"Refusing to generate final worksheet without {mode} ({jd_id}): {exc}"
                    ) from exc
                warnings.append(f"{jd_id}/{mode}: {exc}")

        # Preserve already-labeled candidates for this JD even if outside the new pool
        for (existing_jd, existing_cid) in existing_labels:
            if existing_jd == jd_id and existing_cid in cand_by_id:
                pooled_ids.add(existing_cid)

        ordered_pool = sorted(pooled_ids)
        rng.shuffle(ordered_pool)

        for cid in ordered_pool:
            cand = cand_by_id.get(cid, {})
            profile = cand.get("profile") or {}
            signals = cand.get("redrob_signals") or {}
            rows.append({
                "jd_id": jd_id,
                "candidate_id": cid,
                "title": str(profile.get("current_title") or ""),
                "headline": str(profile.get("headline") or "")[:100],
                "years_of_experience": profile.get("years_of_experience", ""),
                "github_score": signals.get("github_activity_score", ""),
                "response_rate": signals.get("recruiter_response_rate", ""),
                "notice_days": signals.get("notice_period_days", ""),
                "open_to_work": signals.get("open_to_work_flag", ""),
                "relevance": existing_labels.get((jd_id, cid), ""),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "jd_id",
        "candidate_id",
        "title",
        "headline",
        "years_of_experience",
        "github_score",
        "response_rate",
        "notice_days",
        "open_to_work",
        "relevance",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return len(rows), warnings
