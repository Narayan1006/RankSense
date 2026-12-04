"""Typed configuration for JD-agnostic ranking and feature extraction."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

DEFAULT_CONSULTING_FIRMS: frozenset[str] = frozenset({
    "tcs",
    "tata consultancy",
    "infosys",
    "wipro",
    "accenture",
    "cognizant",
    "capgemini",
    "hcl",
    "tech mahindra",
})

DEFAULT_ROLE_SIGNALS: frozenset[str] = frozenset({
    "machine learning",
    "ml engineer",
    "nlp",
    "data scientist",
    "ai engineer",
    "ai specialist",
    "applied scientist",
    "research engineer",
    "recommendation",
    "search engineer",
    "retrieval engineer",
    "deep learning",
    "applied ml",
    "computer vision",
    "speech",
    "staff ml",
    "senior ml",
    "principal ml",
    "junior ml",
    "software engineer",
    "backend engineer",
    "platform engineer",
    "infrastructure",
    "data engineer",
    "analytics engineer",
})

DEFAULT_PRODUCTION_EVIDENCE: frozenset[str] = frozenset({
    "production",
    "deployed",
    "shipped",
    "launched",
    "live",
    "real users",
    "at scale",
    "million",
    "billion",
    "thousand",
    "users",
    "requests",
    "ranking",
    "retrieval",
    "recommendation",
    "search",
    "reranking",
    "embedding",
    "embeddings",
    "vector",
    "semantic",
    "similarity",
    "faiss",
    "elasticsearch",
    "opensearch",
    "pinecone",
    "a/b test",
    "ndcg",
    "mrr",
    "offline evaluation",
    "online evaluation",
    "pipeline",
    "inference",
    "serving",
    "latency",
    "throughput",
    "recruiter",
    "marketplace",
    "matching",
    "candidate",
})


@dataclass(frozen=True)
class RankingConfig:
    """Configuration controlling Stage 1 retrieval, Stage 2 features, and score blending."""

    bm25_weight: float = 0.60
    top_k: int = 1000
    top_n: int = 100
    rescale_min: float = 0.20
    rescale_max: float = 0.99

    # Target experience band (bell curve around yoe_peak)
    yoe_min: float = 4.0
    yoe_max: float = 9.0
    yoe_peak: float = 7.0

    # Domain/role signals (configurable per JD)
    role_signals: frozenset[str] = field(default_factory=lambda: DEFAULT_ROLE_SIGNALS)
    production_evidence: frozenset[str] = field(
        default_factory=lambda: DEFAULT_PRODUCTION_EVIDENCE
    )
    penalty_firms: frozenset[str] = field(default_factory=lambda: DEFAULT_CONSULTING_FIRMS)

    # Dynamic reference date for recency calculation (None -> date.today() at call time)
    reference_date: date | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.bm25_weight <= 1.0:
            raise ValueError(f"bm25_weight must be in [0, 1], got {self.bm25_weight}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {self.top_n}")
        if self.yoe_peak <= 0:
            raise ValueError(f"yoe_peak must be > 0, got {self.yoe_peak}")


BACKEND_ROLE_SIGNALS: frozenset[str] = frozenset({
    "backend engineer",
    "software engineer",
    "platform engineer",
    "distributed systems",
    "infrastructure",
    "systems engineer",
    "api engineer",
    "data engineer",
    "staff software",
    "senior software",
    "senior backend",
    "staff backend",
})

BACKEND_PRODUCTION_EVIDENCE: frozenset[str] = frozenset({
    "production",
    "deployed",
    "shipped",
    "launched",
    "live",
    "real users",
    "at scale",
    "million",
    "billion",
    "users",
    "requests",
    "api",
    "postgresql",
    "postgres",
    "redis",
    "kafka",
    "kubernetes",
    "docker",
    "microservices",
    "distributed",
    "pipeline",
    "latency",
    "throughput",
    "caching",
})


def get_config_for_jd(jd_id: str) -> RankingConfig:
    """Return a preset RankingConfig tailored to a known JD identifier."""
    if jd_id == "backend_senior":
        return RankingConfig(
            role_signals=BACKEND_ROLE_SIGNALS,
            production_evidence=BACKEND_PRODUCTION_EVIDENCE,
        )
    return RankingConfig()
