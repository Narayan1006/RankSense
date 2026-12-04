"""FastAPI application factory with cached pool indexing, background jobs, and feedback."""
from __future__ import annotations

import csv
import io
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select, text, update
from sqlalchemy.orm import Session

from ranksense.api.logging_config import configure_logging
from ranksense.api.rate_limit import SlidingWindowRateLimiter, rate_limit_dependency
from ranksense.api.schemas import (
    ActiveModelOut,
    ConfigOut,
    FeedbackOut,
    FeedbackUpsertRequest,
    HealthOut,
    JDCreate,
    JDOut,
    JDUpdate,
    JobAcceptedOut,
    JobStatusOut,
    LoginRequest,
    PaginatedJobResultsOut,
    PoolOut,
    RankedCandidateOut,
    RankJobCreate,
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
from ranksense.cache import (
    CACHE_VERSION,
    build_pool_index,
    compute_sha256_bytes,
    load_pool_index,
    save_pool_index,
)
from ranksense.config import (
    DEFAULT_CONSULTING_FIRMS,
    DEFAULT_ROLE_SIGNALS,
    RankingConfig,
)
from ranksense.data import load_candidates
from ranksense.db.models import (
    Base,
    CandidateFeedback,
    CandidatePool,
    JobDescription,
    RankingJob,
    RankingResult,
    User,
)
from ranksense.db.session import create_db_engine, create_session_factory
from ranksense.metadata import load_model_metadata
from ranksense.pipeline import rank_candidates

logger = logging.getLogger("ranksense.api")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _assert_owner_or_admin(owner_id: int | None, current_user: User, resource_name: str) -> None:
    if current_user.role == "admin":
        return
    if owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"You do not have access to this {resource_name}",
        )


def _mark_interrupted_jobs(session_factory) -> None:
    """On startup, mark any jobs left queued/running as failed (interrupted)."""
    with session_factory() as db:
        db.execute(
            update(RankingJob)
            .where(RankingJob.status.in_(["queued", "running"]))
            .values(
                status="failed",
                error_message="Job interrupted by server restart.",
                finished_at=_utcnow(),
            )
        )
        db.commit()


def execute_ranking_job(job_id: int, session_factory, settings: Settings) -> None:
    """Background task executing a RankingJob using the pool's cached index."""
    with session_factory() as db:
        job = db.get(RankingJob, job_id)
        if job is None:
            return
        job.status = "running"
        job.progress = 10
        job.started_at = _utcnow()
        db.commit()

        try:
            jd = db.get(JobDescription, job.jd_id)
            pool = db.get(CandidatePool, job.pool_id)
            if jd is None or pool is None:
                raise ValueError("Referenced job description or candidate pool no longer exists.")

            pool_path = Path(pool.source_filename)
            if not pool_path.exists():
                raise FileNotFoundError("Candidate pool file is missing.")

            loaded = load_candidates(pool_path)
            candidates = loaded.candidates
            job.progress = 30
            db.commit()

            # Load or build cached BM25 + raw behavioral feature index
            cached = None
            if pool.index_cache_path:
                cached = load_pool_index(pool.index_cache_path, expected_hash=pool.content_hash)

            if cached is None:
                raw_bytes = pool_path.read_bytes()
                content_hash = pool.content_hash or compute_sha256_bytes(raw_bytes)
                cached = build_pool_index(candidates, content_hash=content_hash)
                cache_dir = Path(settings.upload_dir) / "cache"
                cache_path = save_pool_index(cached, cache_dir / f"pool_{pool.id}.npz")
                pool.content_hash = content_hash
                pool.index_version = CACHE_VERSION
                pool.index_cache_path = str(cache_path)
                db.commit()

            job.progress = 55
            db.commit()

            jd_cfg = jd.config_json or {}
            raw_roles = jd_cfg.get("role_signals")
            raw_firms = jd_cfg.get("penalty_firms")
            ranking_cfg = RankingConfig(
                bm25_weight=job.bm25_weight,
                top_n=job.top_n,
                yoe_min=float(jd_cfg.get("yoe_min", 4.0)),
                yoe_max=float(jd_cfg.get("yoe_max", 9.0)),
                yoe_peak=float(jd_cfg.get("yoe_peak", 7.0)),
                role_signals=(
                    frozenset(raw_roles) if isinstance(raw_roles, list) else DEFAULT_ROLE_SIGNALS
                ),
                penalty_firms=(
                    frozenset(raw_firms)
                    if isinstance(raw_firms, list)
                    else DEFAULT_CONSULTING_FIRMS
                ),
            )
            model_arg = settings.model_path if job.mode == "ranknet" else None
            result = rank_candidates(
                candidates=candidates,
                jd_text=jd.jd_text,
                model_path=model_arg,
                config=ranking_cfg,
                rescale=True,
                cached_index=cached,
            )

            job.progress = 85
            db.commit()

            for item in result.ranked:
                db.add(
                    RankingResult(
                        job_id=job.id,
                        candidate_id=item.candidate_id,
                        rank=item.rank,
                        score=item.score,
                        bm25_score=item.bm25_score,
                        ranknet_score=item.ranknet_score,
                        reasoning=item.reasoning,
                        feature_breakdown_json=item.feature_breakdown or {},
                        candidate_snapshot_json=item.candidate,
                    )
                )

            job.bm25_seconds = round(result.bm25_seconds, 4)
            job.stage2_seconds = round(result.stage2_seconds, 4)
            job.status = "succeeded"
            job.progress = 100
            job.finished_at = _utcnow()
            db.commit()
        except Exception as exc:
            logger.exception("Ranking job %s failed: %s", job_id, exc)
            db.rollback()
            failed_job = db.get(RankingJob, job_id)
            if failed_job is not None:
                failed_job.status = "failed"
                failed_job.error_message = "Ranking job failed due to an internal processing error."
                failed_job.finished_at = _utcnow()
                db.commit()


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    app = FastAPI(title=cfg.app_name, version="0.3.0")
    engine = create_db_engine(cfg.database_url)
    Base.metadata.create_all(engine)

    session_factory = create_session_factory(engine)
    _mark_interrupted_jobs(session_factory)

    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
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

    @app.get("/config", response_model=ConfigOut, tags=["system"])
    def get_config(app_cfg: Settings = Depends(get_settings)) -> ConfigOut:
        return ConfigOut(
            max_upload_bytes=app_cfg.max_upload_bytes,
            max_upload_lines=app_cfg.max_upload_lines,
        )

    @app.get("/models/active", response_model=ActiveModelOut, tags=["system"])
    def get_active_model(app_cfg: Settings = Depends(get_settings)) -> ActiveModelOut:
        model_file = Path(app_cfg.model_path)
        meta = load_model_metadata(model_file)
        return ActiveModelOut(
            model_path=app_cfg.model_path,
            available=model_file.exists(),
            jd_config=str(meta["jd_config"]) if meta and meta.get("jd_config") else None,
            training_candidates=(
                int(meta["training_candidates"])
                if meta and meta.get("training_candidates") is not None
                else None
            ),
            held_out_pairwise_accuracy=(
                float(meta["held_out_pairwise_accuracy"])
                if meta and meta.get("held_out_pairwise_accuracy") is not None
                else None
            ),
            trained_at=str(meta["trained_at"]) if meta and meta.get("trained_at") else None,
            pseudo_label_note=(
                "RankNet is trained on heuristic pseudo-labels, not real recruiter outcomes."
            ),
        )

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
    # Auth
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
        cfg_json: dict = {
            "bm25_weight": payload.bm25_weight,
            "yoe_min": payload.yoe_min,
            "yoe_max": payload.yoe_max,
            "yoe_peak": payload.yoe_peak,
        }
        if payload.role_signals is not None:
            cfg_json["role_signals"] = payload.role_signals
        if payload.penalty_firms is not None:
            cfg_json["penalty_firms"] = payload.penalty_firms

        jd = JobDescription(
            slug=payload.slug,
            title=payload.title,
            jd_text=payload.jd_text,
            config_json=cfg_json,
            created_by_id=current_user.id,
        )
        db.add(jd)
        db.commit()
        db.refresh(jd)
        return jd

    @app.patch("/jds/{jd_id}", response_model=JDOut, tags=["jds"])
    def update_jd(
        jd_id: int,
        payload: JDUpdate,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> JobDescription:
        jd = db.get(JobDescription, jd_id)
        if jd is None:
            raise HTTPException(status_code=404, detail="Job description not found")
        _assert_owner_or_admin(jd.created_by_id, current_user, "job description")

        if payload.title is not None:
            jd.title = payload.title
        if payload.jd_text is not None:
            jd.jd_text = payload.jd_text

        cfg_json = dict(jd.config_json or {})
        if payload.bm25_weight is not None:
            cfg_json["bm25_weight"] = payload.bm25_weight
        if payload.yoe_min is not None:
            cfg_json["yoe_min"] = payload.yoe_min
        if payload.yoe_max is not None:
            cfg_json["yoe_max"] = payload.yoe_max
        if payload.yoe_peak is not None:
            cfg_json["yoe_peak"] = payload.yoe_peak
        if payload.role_signals is not None:
            cfg_json["role_signals"] = payload.role_signals
        if payload.penalty_firms is not None:
            cfg_json["penalty_firms"] = payload.penalty_firms
        jd.config_json = cfg_json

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
    # Candidate Pools (Ownership + Cached Index)
    # ------------------------------------------------------------------
    @app.get("/pools", response_model=list[PoolOut], tags=["pools"])
    def list_pools(
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> list[CandidatePool]:
        stmt = select(CandidatePool).order_by(CandidatePool.id.desc())
        if current_user.role != "admin":
            stmt = stmt.where(CandidatePool.created_by_id == current_user.id)
        return list(db.scalars(stmt).all())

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

        validated_candidates: list[dict] = []
        for line_no, raw_line in enumerate(text_data.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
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
            validated_candidates.append(record)

        upload_root = Path(app_cfg.upload_dir)
        upload_root.mkdir(parents=True, exist_ok=True)
        safe_name = f"{uuid.uuid4().hex}.jsonl"
        dest_path = upload_root / safe_name
        dest_path.write_text(text_data, encoding="utf-8")

        content_hash = compute_sha256_bytes(raw)
        pool = CandidatePool(
            name=name,
            source_filename=str(dest_path),
            candidate_count=len(validated_candidates),
            content_hash=content_hash,
            index_version=CACHE_VERSION,
            created_by_id=current_user.id,
        )
        db.add(pool)
        db.flush()

        cached = build_pool_index(validated_candidates, content_hash=content_hash)
        cache_path = save_pool_index(cached, upload_root / "cache" / f"pool_{pool.id}.npz")
        pool.index_cache_path = str(cache_path)
        db.commit()
        db.refresh(pool)
        return pool

    @app.delete("/pools/{pool_id}", status_code=204, tags=["pools"])
    def delete_pool(
        pool_id: int,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
        app_cfg: Settings = Depends(get_settings),
    ) -> None:
        pool = db.get(CandidatePool, pool_id)
        if pool is None:
            raise HTTPException(status_code=404, detail="Candidate pool not found")
        _assert_owner_or_admin(pool.created_by_id, current_user, "candidate pool")

        referencing_job = db.scalar(
            select(RankingJob.id).where(RankingJob.pool_id == pool_id).limit(1)
        )
        if referencing_job is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot delete pool while ranking jobs reference it.",
            )

        # Build cache path server-side only; never trust stored cache path blindly
        upload_root = Path(app_cfg.upload_dir).resolve()
        server_cache_path = (upload_root / "cache" / f"pool_{pool.id}.npz").resolve()
        if server_cache_path.is_relative_to(upload_root) and server_cache_path.exists():
            server_cache_path.unlink(missing_ok=True)

        src_path = Path(pool.source_filename).resolve()
        if src_path.is_relative_to(upload_root) and src_path.exists():
            src_path.unlink(missing_ok=True)

        db.delete(pool)
        db.commit()

    # ------------------------------------------------------------------
    # Background Ranking Jobs
    # ------------------------------------------------------------------
    @app.post(
        "/rank",
        response_model=JobAcceptedOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["ranking"],
    )
    def enqueue_rank_job(
        payload: RankJobCreate,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
        app_cfg: Settings = Depends(get_settings),
    ) -> JobAcceptedOut:
        jd = db.get(JobDescription, payload.jd_id)
        if jd is None:
            raise HTTPException(status_code=404, detail="Job description not found")
        pool = db.get(CandidatePool, payload.pool_id)
        if pool is None:
            raise HTTPException(status_code=404, detail="Candidate pool not found")
        _assert_owner_or_admin(pool.created_by_id, current_user, "candidate pool")

        if payload.mode == "ranknet":
            meta = load_model_metadata(app_cfg.model_path)
            model_jd_cfg = str(meta["jd_config"]) if meta and meta.get("jd_config") else None
            if model_jd_cfg is not None and jd.slug != model_jd_cfg:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=(
                        f"RankNet model '{app_cfg.model_path}' was trained for JD config "
                        f"'{model_jd_cfg}', not '{jd.slug}'. Switch to heuristic_composite "
                        "or train a matching model."
                    ),
                )

        jd_cfg = jd.config_json or {}
        bm25_w = (
            payload.bm25_weight
            if payload.bm25_weight is not None
            else float(jd_cfg.get("bm25_weight", 0.60))
        )
        job = RankingJob(
            jd_id=jd.id,
            pool_id=pool.id,
            created_by_id=current_user.id,
            mode=payload.mode,
            bm25_weight=bm25_w,
            top_n=payload.top_n,
            status="queued",
            progress=0,
        )
        db.add(job)
        db.commit()
        db.refresh(job)

        background_tasks.add_task(
            execute_ranking_job,
            job.id,
            app.state.session_factory,
            app_cfg,
        )
        return JobAcceptedOut(job_id=job.id, status=job.status)

    @app.get("/jobs", response_model=list[JobStatusOut], tags=["jobs"])
    def list_jobs(
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> list[RankingJob]:
        stmt = select(RankingJob).order_by(RankingJob.id.desc())
        if current_user.role != "admin":
            stmt = stmt.where(RankingJob.created_by_id == current_user.id)
        return list(db.scalars(stmt).all())

    @app.get("/jobs/{job_id}", response_model=JobStatusOut, tags=["jobs"])
    def get_job_status(
        job_id: int,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> RankingJob:
        job = db.get(RankingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ranking job not found")
        _assert_owner_or_admin(job.created_by_id, current_user, "ranking job")
        return job

    @app.get("/jobs/{job_id}/results", response_model=PaginatedJobResultsOut, tags=["jobs"])
    def get_job_results(
        job_id: int,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=100),
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> PaginatedJobResultsOut:
        job = db.get(RankingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ranking job not found")
        _assert_owner_or_admin(job.created_by_id, current_user, "ranking job")

        all_rows = list(
            db.scalars(
                select(RankingResult)
                .where(RankingResult.job_id == job_id)
                .order_by(RankingResult.rank.asc())
            ).all()
        )
        page = all_rows[offset : offset + limit]
        return PaginatedJobResultsOut(
            job_id=job_id,
            total=len(all_rows),
            offset=offset,
            limit=limit,
            results=[
                RankedCandidateOut(
                    candidate_id=r.candidate_id,
                    rank=r.rank,
                    score=r.score,
                    bm25_score=r.bm25_score,
                    ranknet_score=r.ranknet_score,
                    reasoning=r.reasoning,
                    feature_breakdown=r.feature_breakdown_json or {},
                )
                for r in page
            ],
        )

    @app.get("/jobs/{job_id}/results.csv", tags=["jobs"])
    def export_job_results_csv(
        job_id: int,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> StreamingResponse:
        job = db.get(RankingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ranking job not found")
        _assert_owner_or_admin(job.created_by_id, current_user, "ranking job")

        rows = list(
            db.scalars(
                select(RankingResult)
                .where(RankingResult.job_id == job_id)
                .order_by(RankingResult.rank.asc())
            ).all()
        )
        fb_rows = list(
            db.scalars(
                select(CandidateFeedback).where(
                    CandidateFeedback.job_id == job_id,
                    CandidateFeedback.user_id == current_user.id,
                )
            ).all()
        )
        fb_map = {fb.candidate_id: fb.label for fb in fb_rows}

        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=[
                "rank",
                "candidate_id",
                "score",
                "bm25_score",
                "ranknet_score",
                "feedback_label",
                "reasoning",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "rank": r.rank,
                "candidate_id": r.candidate_id,
                "score": r.score,
                "bm25_score": r.bm25_score,
                "ranknet_score": r.ranknet_score,
                "feedback_label": fb_map.get(r.candidate_id, ""),
                "reasoning": r.reasoning,
            })

        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="job_{job_id}_results.csv"'},
        )

    # ------------------------------------------------------------------
    # Recruiter Feedback (Upsert + Query)
    # ------------------------------------------------------------------
    @app.post("/jobs/{job_id}/feedback", response_model=FeedbackOut, tags=["feedback"])
    def upsert_job_feedback(
        job_id: int,
        payload: FeedbackUpsertRequest,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> CandidateFeedback:
        job = db.get(RankingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ranking job not found")
        _assert_owner_or_admin(job.created_by_id, current_user, "ranking job")

        belongs = db.scalar(
            select(RankingResult).where(
                RankingResult.job_id == job_id,
                RankingResult.candidate_id == payload.candidate_id,
            )
        )
        if belongs is None:
            raise HTTPException(
                status_code=404,
                detail="Candidate does not belong to this ranking job",
            )

        existing = db.scalar(
            select(CandidateFeedback).where(
                CandidateFeedback.job_id == job_id,
                CandidateFeedback.user_id == current_user.id,
                CandidateFeedback.candidate_id == payload.candidate_id,
            )
        )
        if existing is not None:
            existing.label = payload.label
            existing.notes = payload.notes
            existing.updated_at = _utcnow()
            db.commit()
            db.refresh(existing)
            return existing

        fb = CandidateFeedback(
            job_id=job_id,
            jd_id=job.jd_id,
            candidate_id=payload.candidate_id,
            user_id=current_user.id,
            label=payload.label,
            notes=payload.notes,
        )
        db.add(fb)
        db.commit()
        db.refresh(fb)
        return fb

    @app.get("/jobs/{job_id}/feedback", response_model=list[FeedbackOut], tags=["feedback"])
    def get_job_feedback(
        job_id: int,
        db: Session = Depends(get_db_session),
        current_user: User = Depends(get_current_user),
    ) -> list[CandidateFeedback]:
        job = db.get(RankingJob, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Ranking job not found")
        _assert_owner_or_admin(job.created_by_id, current_user, "ranking job")

        stmt = select(CandidateFeedback).where(CandidateFeedback.job_id == job_id)
        if current_user.role != "admin":
            stmt = stmt.where(CandidateFeedback.user_id == current_user.id)
        return list(db.scalars(stmt.order_by(CandidateFeedback.id.asc())).all())

    return app
