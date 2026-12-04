"""FastAPI application factory with auth, validation, rate limiting, and structured logging."""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ranksense.api.logging_config import configure_logging
from ranksense.api.rate_limit import SlidingWindowRateLimiter, rate_limit_dependency
from ranksense.api.schemas import (
    HealthOut,
    JDCreate,
    JDOut,
    LoginRequest,
    PoolOut,
    RankedCandidateOut,
    RankSyncRequest,
    RankSyncResponse,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
    UserOut,
)
from ranksense.api.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    get_current_user,
    get_db_session,
    get_settings,
    hash_password,
    require_role,
    verify_password,
)
from ranksense.api.settings import Settings
from ranksense.config import RankingConfig
from ranksense.data import load_candidates
from ranksense.db.models import Base, CandidatePool, JobDescription, User
from ranksense.db.session import create_db_engine, create_session_factory
from ranksense.pipeline import rank_candidates

logger = logging.getLogger("ranksense.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    app = FastAPI(title=cfg.app_name, version="0.2.0")
    engine = create_db_engine(cfg.database_url)
    Base.metadata.create_all(engine)

    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.rate_limiter = SlidingWindowRateLimiter()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        t0 = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": "Validation error", "errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception):
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    # ------------------------------------------------------------------
    # Health & Readiness
    # ------------------------------------------------------------------
    @app.get("/health", response_model=HealthOut, tags=["system"])
    def health() -> HealthOut:
        return HealthOut(status="ok")

    @app.get("/ready", response_model=HealthOut, tags=["system"])
    def ready(db: Session = Depends(get_db_session)) -> JSONResponse | HealthOut:
        try:
            db.execute(text("SELECT 1"))
            return HealthOut(status="ready", database="connected")
        except Exception as exc:
            logger.error("Readiness check failed: %s", exc)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "database": "unreachable"},
            )

    # ------------------------------------------------------------------
    # Auth (Argon2 + JWT access/refresh + rate limiting)
    # ------------------------------------------------------------------
    login_limit = rate_limit_dependency(
        "login",
        lambda req: (
            req.app.state.settings.login_rate_limit,
            req.app.state.settings.login_rate_window_seconds,
        ),
    )
    upload_limit = rate_limit_dependency(
        "upload",
        lambda req: (
            req.app.state.settings.upload_rate_limit,
            req.app.state.settings.upload_rate_window_seconds,
        ),
    )

    @app.post("/auth/register", response_model=UserOut, status_code=201, tags=["auth"])
    def register(payload: RegisterRequest, db: Session = Depends(get_db_session)) -> User:
        existing = db.scalar(select(User).where(User.email == payload.email.lower()))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email already registered",
            )
        user = User(
            email=payload.email.lower(),
            hashed_password=hash_password(payload.password),
            role="recruiter",
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    @app.post(
        "/auth/login",
        response_model=TokenPair,
        dependencies=[Depends(login_limit)],
        tags=["auth"],
    )
    def login(
        payload: LoginRequest,
        db: Session = Depends(get_db_session),
        app_cfg: Settings = Depends(get_settings),
    ) -> TokenPair:
        user = db.scalar(select(User).where(User.email == payload.email.lower()))
        if user is None or not verify_password(payload.password, user.hashed_password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password",
            )
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive",
            )
        return TokenPair(
            access_token=create_access_token(user.id, user.role, app_cfg),
            refresh_token=create_refresh_token(user.id, user.role, app_cfg),
        )

    @app.post("/auth/refresh", response_model=TokenPair, tags=["auth"])
    def refresh_tokens(
        payload: RefreshRequest,
        db: Session = Depends(get_db_session),
        app_cfg: Settings = Depends(get_settings),
    ) -> TokenPair:
        decoded = decode_token(payload.refresh_token, expected_type="refresh", settings=app_cfg)
        user = db.get(User, int(decoded["sub"]))
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found or inactive",
            )
        return TokenPair(
            access_token=create_access_token(user.id, user.role, app_cfg),
            refresh_token=create_refresh_token(user.id, user.role, app_cfg),
        )

    @app.get("/auth/me", response_model=UserOut, tags=["auth"])
    def me(current_user: User = Depends(get_current_user)) -> User:
        return current_user

    # ------------------------------------------------------------------
    # Job Descriptions
    # ------------------------------------------------------------------
    @app.get("/jds", response_model=list[JDOut], tags=["jds"])
    def list_jds(
        db: Session = Depends(get_db_session),
        _user: User = Depends(get_current_user),
    ) -> list[JobDescription]:
        return list(db.scalars(select(JobDescription).order_by(JobDescription.id.desc())).all())

    @app.post("/jds", response_model=JDOut, status_code=201, tags=["jds"])
    def create_jd(
        payload: JDCreate,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> JobDescription:
        if db.scalar(select(JobDescription).where(JobDescription.slug == payload.slug)) is not None:
            raise HTTPException(status_code=409, detail="JD slug already exists")
        jd = JobDescription(
            slug=payload.slug,
            title=payload.title,
            jd_text=payload.jd_text,
            config_json={
                "bm25_weight": payload.bm25_weight,
                "yoe_min": payload.yoe_min,
                "yoe_max": payload.yoe_max,
                "yoe_peak": payload.yoe_peak,
            },
            created_by_id=current_user.id,
        )
        db.add(jd)
        db.commit()
        db.refresh(jd)
        return jd

    @app.delete("/jds/{jd_id}", status_code=204, tags=["jds"])
    def delete_jd(
        jd_id: int,
        db: Session = Depends(get_db_session),
        _admin: User = Depends(require_role("admin")),
    ) -> None:
        jd = db.get(JobDescription, jd_id)
        if jd is None:
            raise HTTPException(status_code=404, detail="Job description not found")
        db.delete(jd)
        db.commit()

    # ------------------------------------------------------------------
    # Candidate Pools
    # ------------------------------------------------------------------
    @app.get("/pools", response_model=list[PoolOut], tags=["pools"])
    def list_pools(
        db: Session = Depends(get_db_session),
        _user: User = Depends(get_current_user),
    ) -> list[CandidatePool]:
        return list(db.scalars(select(CandidatePool).order_by(CandidatePool.id.desc())).all())

    @app.post(
        "/pools/upload",
        response_model=PoolOut,
        status_code=201,
        dependencies=[Depends(upload_limit)],
        tags=["pools"],
    )
    async def upload_pool(
        name: str = Form(..., min_length=2, max_length=255),
        file: UploadFile = File(...),
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
        app_cfg: Settings = Depends(get_settings),
    ) -> CandidatePool:
        raw = await file.read(app_cfg.max_upload_bytes + 1)
        if len(raw) > app_cfg.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Upload exceeds {app_cfg.max_upload_bytes} byte limit",
            )

        try:
            text_data = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="File must be UTF-8 encoded JSONL") from exc

        lines = [line for line in text_data.splitlines() if line.strip()]
        if len(lines) > app_cfg.max_upload_lines:
            raise HTTPException(
                status_code=400,
                detail=f"Upload exceeds {app_cfg.max_upload_lines} line limit",
            )
        if not lines:
            raise HTTPException(
                status_code=400, detail="Uploaded file contains no candidate records"
            )

        # Validate every record strictly without leaking internal paths or tracebacks
        import json as _json

        validated_count = 0
        for line_no, raw_line in enumerate(text_data.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = _json.loads(stripped)
            except _json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid JSON at line {line_no}",
                ) from exc
            if not isinstance(record, dict):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid record at line {line_no}: expected JSON object",
                )
            cid = record.get("candidate_id")
            if not isinstance(cid, str) or not cid.strip():
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid record at line {line_no}: missing string 'candidate_id'",
                )
            profile = record.get("profile")
            if profile is not None and not isinstance(profile, dict):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid record at line {line_no}: 'profile' must be an object",
                )
            validated_count += 1

        upload_root = Path(app_cfg.upload_dir)
        upload_root.mkdir(parents=True, exist_ok=True)
        safe_name = f"{uuid.uuid4().hex}.jsonl"
        dest_path = upload_root / safe_name
        dest_path.write_text(text_data, encoding="utf-8")

        pool = CandidatePool(
            name=name,
            source_filename=str(dest_path),
            candidate_count=validated_count,
            created_by_id=current_user.id,
        )
        db.add(pool)
        db.commit()
        db.refresh(pool)
        return pool

    # ------------------------------------------------------------------
    # Synchronous Ranking (Milestone 4; async jobs added in Milestone 5)
    # ------------------------------------------------------------------
    @app.post("/rank", response_model=RankSyncResponse, tags=["ranking"])
    def run_rank_sync(
        payload: RankSyncRequest,
        db: Session = Depends(get_db_session),
        _user: User = Depends(get_current_user),
        app_cfg: Settings = Depends(get_settings),
    ) -> RankSyncResponse:
        jd = db.get(JobDescription, payload.jd_id)
        if jd is None:
            raise HTTPException(status_code=404, detail="Job description not found")
        pool = db.get(CandidatePool, payload.pool_id)
        if pool is None:
            raise HTTPException(status_code=404, detail="Candidate pool not found")

        pool_path = Path(pool.source_filename)
        if not pool_path.exists():
            raise HTTPException(status_code=404, detail="Candidate pool file missing on disk")

        loaded = load_candidates(pool_path)
        jd_cfg = jd.config_json or {}
        bm25_w = (
            payload.bm25_weight
            if payload.bm25_weight is not None
            else float(jd_cfg.get("bm25_weight", 0.60))
        )
        ranking_cfg = RankingConfig(
            bm25_weight=bm25_w,
            top_n=payload.top_n,
            yoe_min=float(jd_cfg.get("yoe_min", 4.0)),
            yoe_max=float(jd_cfg.get("yoe_max", 9.0)),
            yoe_peak=float(jd_cfg.get("yoe_peak", 7.0)),
        )
        result = rank_candidates(
            candidates=loaded.candidates,
            jd_text=jd.jd_text,
            model_path=app_cfg.model_path,
            config=ranking_cfg,
            rescale=True,
        )
        return RankSyncResponse(
            jd_id=jd.id,
            pool_id=pool.id,
            total_candidates=result.total_candidates,
            bm25_seconds=round(result.bm25_seconds, 4),
            stage2_seconds=round(result.stage2_seconds, 4),
            total_seconds=round(result.total_seconds, 4),
            used_fallback_composite=result.used_fallback_composite,
            results=[
                RankedCandidateOut(
                    candidate_id=r.candidate_id,
                    rank=r.rank,
                    score=r.score,
                    bm25_score=r.bm25_score,
                    ranknet_score=r.ranknet_score,
                    reasoning=r.reasoning,
                )
                for r in result.ranked
            ],
        )

    return app
