"""RankSense core package — 2-stage candidate retrieval and behavioral re-ranking."""

from ranksense.bm25 import BM25Retriever, build_candidate_text
from ranksense.config import RankingConfig
from ranksense.data import load_candidates, parse_candidates_lines
from ranksense.features import (
    COMPOSITE_WEIGHTS,
    FEATURE_NAMES,
    NUM_FEATURES,
    compute_composite,
    extract_all_features,
    extract_raw_features,
    percentile_normalize,
)
from ranksense.pipeline import (
    RankedCandidate,
    RankingResult,
    build_reasoning,
    rank_candidates,
    rescale_scores,
    validate_submission,
)

__all__ = [
    "BM25Retriever",
    "COMPOSITE_WEIGHTS",
    "FEATURE_NAMES",
    "NUM_FEATURES",
    "RankedCandidate",
    "RankingConfig",
    "RankingResult",
    "build_candidate_text",
    "build_reasoning",
    "compute_composite",
    "extract_all_features",
    "extract_raw_features",
    "load_candidates",
    "parse_candidates_lines",
    "percentile_normalize",
    "rank_candidates",
    "rescale_scores",
    "validate_submission",
]
