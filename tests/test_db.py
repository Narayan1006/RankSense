"""Database layer tests (SQLite local dev, ORM models, seed script)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import sqlalchemy  # noqa: F401
    _SQLALCHEMY_AVAILABLE = True
except ImportError:
    _SQLALCHEMY_AVAILABLE = False


class TestDatabaseConfig(unittest.TestCase):
    def test_get_database_url_defaults_to_sqlite_and_respects_env(self) -> None:
        if not _SQLALCHEMY_AVAILABLE:
            self.skipTest("sqlalchemy not installed in current environment")
        from ranksense.db.session import get_database_url

        prev = os.environ.pop("DATABASE_URL", None)
        try:
            self.assertEqual(get_database_url(), "sqlite:///./ranksense.db")
            os.environ["DATABASE_URL"] = "postgresql+psycopg://user:pass@localhost:5432/ranksense"
            self.assertTrue(get_database_url().startswith("postgresql+psycopg://"))
        finally:
            if prev is not None:
                os.environ["DATABASE_URL"] = prev
            else:
                os.environ.pop("DATABASE_URL", None)


@unittest.skipUnless(_SQLALCHEMY_AVAILABLE, "sqlalchemy not installed in current environment")
class TestDatabaseORM(unittest.TestCase):
    def test_create_tables_seed_and_job_lifecycle(self) -> None:
        from sqlalchemy import select

        from ranksense.db.models import Base, JobDescription, RankingJob, RankingResult
        from ranksense.db.seed import seed_database
        from ranksense.db.session import create_db_engine, create_session_factory

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = Path(tmp.name)
        try:
            engine = create_db_engine(f"sqlite:///{db_path}")
            Base.metadata.create_all(engine)
            factory = create_session_factory(engine)
            repo_root = Path(__file__).resolve().parents[1]

            with factory() as session:
                seed_database(session, repo_root)
                # Idempotent second seed call
                seed_database(session, repo_root)
                jds = session.scalars(select(JobDescription)).all()
                self.assertEqual(len(jds), 2)

                job = RankingJob(
                    jd_id=jds[0].id,
                    pool_id=1,
                    mode="heuristic_composite",
                    bm25_weight=0.60,
                    top_n=20,
                    status="succeeded",
                    progress=100,
                )
                session.add(job)
                session.flush()
                session.add(
                    RankingResult(
                        job_id=job.id,
                        candidate_id="CAND_0060072",
                        rank=1,
                        score=0.99,
                        bm25_score=1.0,
                        ranknet_score=0.95,
                        reasoning="Staff ML Engineer",
                        candidate_snapshot_json={"candidate_id": "CAND_0060072"},
                    )
                )
                session.commit()
                self.assertEqual(len(job.results), 1)
            engine.dispose()
        finally:
            db_path.unlink(missing_ok=True)

    def test_alembic_migration_roundtrip_matches_orm_models(self) -> None:
        from alembic import command
        from alembic.config import Config
        from sqlalchemy import inspect

        from ranksense.db.models import Base
        from ranksense.db.session import create_db_engine

        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            db_path = Path(tmp.name)

        prev_db_url = os.environ.get("DATABASE_URL")
        os.environ["DATABASE_URL"] = f"sqlite:///{db_path}"
        try:
            cfg = Config(str(repo_root / "alembic.ini"))
            command.upgrade(cfg, "head")
            engine = create_db_engine(os.environ["DATABASE_URL"])
            migrated_tables = set(inspect(engine).get_table_names()) - {"alembic_version"}
            expected_tables = set(Base.metadata.tables.keys())
            self.assertEqual(migrated_tables, expected_tables)
            engine.dispose()

            command.downgrade(cfg, "base")
            engine = create_db_engine(os.environ["DATABASE_URL"])
            after_downgrade = set(inspect(engine).get_table_names()) - {"alembic_version"}
            self.assertEqual(after_downgrade, set())
            engine.dispose()

            command.upgrade(cfg, "head")
        finally:
            if prev_db_url is not None:
                os.environ["DATABASE_URL"] = prev_db_url
            else:
                os.environ.pop("DATABASE_URL", None)
            db_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
