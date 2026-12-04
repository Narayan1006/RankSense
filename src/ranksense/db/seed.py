"""Idempotent database seed script for local development."""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ranksense.data import load_candidates
from ranksense.db.models import Base, CandidatePool, JobDescription, User
from ranksense.db.session import create_db_engine, create_session_factory


def seed_database(session: Session, repo_root: Path) -> None:
    """Insert default job descriptions and sample candidate pool if missing."""
    demo_user = session.scalar(select(User).where(User.email == "recruiter@ranksense.local"))
    if demo_user is None:
        demo_user = User(
            email="recruiter@ranksense.local",
            hashed_password="CHANGE_ME_ON_AUTH_SETUP",
            role="recruiter",
            is_active=True,
        )
        session.add(demo_user)
        session.flush()

    jds_to_seed = [
        (
            "redrob_senior_ml",
            "Senior Machine Learning Engineer",
            repo_root / "data" / "job_description.txt",
            {"yoe_min": 4.0, "yoe_max": 9.0, "yoe_peak": 7.0, "bm25_weight": 0.60},
        ),
        (
            "backend_senior",
            "Senior Backend Engineer",
            repo_root / "data" / "job_description_backend.txt",
            {"yoe_min": 4.0, "yoe_max": 9.0, "yoe_peak": 7.0, "bm25_weight": 0.60},
        ),
    ]

    for slug, title, jd_path, cfg_json in jds_to_seed:
        existing_jd = session.scalar(select(JobDescription).where(JobDescription.slug == slug))
        if existing_jd is None and jd_path.exists():
            session.add(
                JobDescription(
                    slug=slug,
                    title=title,
                    jd_text=jd_path.read_text(encoding="utf-8"),
                    config_json=cfg_json,
                    created_by_id=demo_user.id,
                )
            )

    sample_path = repo_root / "data" / "sample_demo.jsonl"
    existing_pool = session.scalar(
        select(CandidatePool).where(CandidatePool.source_filename == "sample_demo.jsonl")
    )
    if existing_pool is None and sample_path.exists():
        loaded = load_candidates(sample_path)
        session.add(
            CandidatePool(
                name="Sample Demo Pool (200 candidates)",
                source_filename="sample_demo.jsonl",
                candidate_count=len(loaded.candidates),
                created_by_id=demo_user.id,
            )
        )

    session.commit()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    engine = create_db_engine()
    Base.metadata.create_all(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        seed_database(session, repo_root)
    print("[seed] Database seeded successfully.")


if __name__ == "__main__":
    main()
