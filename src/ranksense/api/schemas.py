"""Pydantic v2 request and response schemas for the RankSense API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthOut(BaseModel):
    status: str
    database: str | None = None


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
    created_at: datetime


class RankSyncRequest(BaseModel):
    jd_id: int
    pool_id: int
    top_n: int = Field(default=20, ge=1, le=100)
    bm25_weight: float | None = Field(default=None, ge=0.0, le=1.0)


class RankedCandidateOut(BaseModel):
    candidate_id: str
    rank: int
    score: float
    bm25_score: float
    ranknet_score: float
    reasoning: str


class RankSyncResponse(BaseModel):
    jd_id: int
    pool_id: int
    total_candidates: int
    bm25_seconds: float
    stage2_seconds: float
    total_seconds: float
    used_fallback_composite: bool
    results: list[RankedCandidateOut]
