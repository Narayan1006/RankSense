"""Pydantic v2 request and response schemas for the RankSense API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_keyword_list(values: list[str] | None) -> list[str] | None:
    if values is None:
        return None
    if len(values) > 50:
        raise ValueError("Maximum 50 keywords allowed")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in values:
        item = raw.strip().lower()
        if not item:
            continue
        if len(item) > 64:
            raise ValueError("Each keyword must be at most 64 characters")
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


class HealthOut(BaseModel):
    status: str
    database: str | None = None


class ConfigOut(BaseModel):
    max_upload_bytes: int
    max_upload_lines: int


class ActiveModelOut(BaseModel):
    model_path: str
    available: bool
    jd_config: str | None = None
    training_candidates: int | None = None
    held_out_pairwise_accuracy: float | None = None
    trained_at: str | None = None
    pseudo_label_note: str


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=10)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    role: str
    is_active: bool
    created_at: datetime


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class JDCreate(BaseModel):
    slug: str = Field(min_length=2, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(min_length=2, max_length=255)
    jd_text: str = Field(min_length=10, max_length=50_000)
    bm25_weight: float = Field(default=0.60, ge=0.0, le=1.0)
    yoe_min: float = Field(default=4.0, ge=0.0, le=50.0)
    yoe_max: float = Field(default=9.0, ge=0.0, le=50.0)
    yoe_peak: float = Field(default=7.0, gt=0.0, le=50.0)
    role_signals: list[str] | None = None
    penalty_firms: list[str] | None = None

    @field_validator("role_signals", "penalty_firms")
    @classmethod
    def _validate_keywords(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_keyword_list(v)


class JDUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=2, max_length=255)
    jd_text: str | None = Field(default=None, min_length=10, max_length=50_000)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    yoe_min: float | None = Field(default=None, ge=0.0, le=50.0)
    yoe_max: float | None = Field(default=None, ge=0.0, le=50.0)
    yoe_peak: float | None = Field(default=None, gt=0.0, le=50.0)
    role_signals: list[str] | None = None
    penalty_firms: list[str] | None = None

    @field_validator("role_signals", "penalty_firms")
    @classmethod
    def _validate_keywords(cls, v: list[str] | None) -> list[str] | None:
        return _normalize_keyword_list(v)


class JDOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    slug: str
    title: str
    jd_text: str
    config_json: dict[str, Any]
    created_at: datetime


class PoolOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    source_filename: str
    candidate_count: int
    content_hash: str | None = None
    index_version: str | None = None
    index_cache_path: str | None = None
    created_at: datetime


class RankJobCreate(BaseModel):
    jd_id: int
    pool_id: int
    top_n: int = Field(default=100, ge=1, le=100)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=1.0)
    mode: Literal["heuristic_composite", "ranknet"] = "ranknet"


class JobAcceptedOut(BaseModel):
    job_id: int
    status: str


class JobStatusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    jd_id: int
    pool_id: int
    mode: str
    bm25_weight: float
    top_n: int
    status: str
    progress: int
    error_message: str | None = None
    bm25_seconds: float | None = None
    stage2_seconds: float | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RankedCandidateOut(BaseModel):
    candidate_id: str
    rank: int
    score: float
    bm25_score: float
    ranknet_score: float
    reasoning: str
    feature_breakdown: dict[str, float]


class PaginatedJobResultsOut(BaseModel):
    job_id: int
    total: int
    offset: int
    limit: int
    results: list[RankedCandidateOut]


class FeedbackUpsertRequest(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=128)
    label: Literal["shortlisted", "rejected", "neutral"]
    notes: str | None = Field(default=None, max_length=1000)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    job_id: int
    jd_id: int
    candidate_id: str
    user_id: int
    label: str
    notes: str | None = None
    created_at: datetime
    updated_at: datetime
