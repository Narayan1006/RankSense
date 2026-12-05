"""Integration tests for FastAPI endpoints, cached index, async jobs, ownership, and feedback."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

try:
    import argon2  # noqa: F401
    import jwt  # noqa: F401
    import sqlalchemy  # noqa: F401
    from fastapi.testclient import TestClient  # noqa: F401

    _API_AVAILABLE = True
except ImportError:
    _API_AVAILABLE = False


@unittest.skipUnless(
    _API_AVAILABLE,
    "fastapi/auth/sqlalchemy dependencies not installed in current environment",
)
class TestRankSenseAPI(unittest.TestCase):
    def setUp(self) -> None:
        from fastapi.testclient import TestClient

        from ranksense.api.app import create_app
        from ranksense.api.settings import Settings

        self._tmp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp_dir.name)
        self.settings = Settings(
            environment="test",
            database_url=f"sqlite:///{tmp_path / 'api_test.db'}",
            upload_dir=str(tmp_path / "uploads"),
            jwt_secret_key="test-secret-key-at-least-32-characters-long",
            max_upload_bytes=10_000,
            max_upload_lines=10,
            login_rate_limit=3,
            login_rate_window_seconds=60,
            upload_rate_limit=5,
            upload_rate_window_seconds=60,
        )
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.app.state.engine.dispose()
        self._tmp_dir.cleanup()

    def _register_and_login(self, email: str, password: str) -> dict[str, str]:
        reg = self.client.post(
            "/auth/register",
            json={"email": email, "password": password},
        )
        self.assertEqual(reg.status_code, 201, reg.text)
        self.assertEqual(reg.json()["role"], "recruiter")
        login = self.client.post("/auth/login", json={"email": email, "password": password})
        self.assertEqual(login.status_code, 200, login.text)
        return login.json()

    def _create_admin_and_login(self, email: str, password: str) -> dict[str, str]:
        from ranksense.api.security import hash_password
        from ranksense.db.models import User

        with self.app.state.session_factory() as db:
            db.add(User(email=email.lower(), hashed_password=hash_password(password), role="admin"))
            db.commit()
        login = self.client.post("/auth/login", json={"email": email, "password": password})
        self.assertEqual(login.status_code, 200, login.text)
        return login.json()

    def test_settings_fail_fast_outside_dev_without_jwt_secret(self) -> None:
        from ranksense.api.settings import Settings

        with self.assertRaises(ValueError):
            Settings(environment="production", jwt_secret_key="")
        with self.assertRaises(ValueError):
            Settings(
                environment="development",
                jwt_secret_key="CHANGE_ME_TO_A_RANDOM_32_PLUS_CHAR_SECRET",
            )

    def test_health_ready_and_config(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 200)
        r_ready = self.client.get("/ready")
        self.assertEqual(r_ready.status_code, 200)
        self.assertEqual(r_ready.json()["database"], "connected")

        r_cfg = self.client.get("/config")
        self.assertEqual(r_cfg.status_code, 200)
        self.assertEqual(r_cfg.json()["max_upload_bytes"], self.settings.max_upload_bytes)
        self.assertEqual(r_cfg.json()["max_upload_lines"], self.settings.max_upload_lines)

        r_model = self.client.get("/models/active")
        self.assertEqual(r_model.status_code, 200)
        self.assertIn("pseudo_label_note", r_model.json())

    def test_model_path_env_overrides_active_model(self) -> None:
        from ranksense.api.app import create_app
        from ranksense.api.settings import Settings
        from ranksense.metadata import save_model_metadata

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pt_file = tmp_path / "custom_v2.pt"
            pt_file.write_bytes(b"stub")
            save_model_metadata(
                pt_file,
                {
                    "jd_config": "redrob_senior_ml",
                    "training_candidates": 80000,
                    "held_out_pairwise_accuracy": 0.91,
                },
            )
            custom_app = create_app(
                Settings(
                    environment="test",
                    database_url=f"sqlite:///{tmp_path / 'm.db'}",
                    model_path=str(pt_file),
                )
            )
            client = self.client.__class__(custom_app)
            r = client.get("/models/active")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["model_path"], str(pt_file))
            self.assertEqual(r.json()["training_candidates"], 80000)
            custom_app.state.engine.dispose()

    def test_register_cannot_escalate_role(self) -> None:
        resp = self.client.post(
            "/auth/register",
            json={"email": "hacker@example.com", "password": "StrongPass123!", "role": "admin"},
        )
        self.assertEqual(resp.status_code, 422)

    def test_auth_401_403_and_token_type_isolation(self) -> None:
        self.assertEqual(self.client.get("/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/jds").status_code, 401)

        recruiter_tokens = self._register_and_login("rec@example.com", "StrongPass123!")
        admin_tokens = self._create_admin_and_login("adm@example.com", "StrongPass123!")

        bad_auth = {"Authorization": f"Bearer {recruiter_tokens['refresh_token']}"}
        self.assertEqual(self.client.get("/auth/me", headers=bad_auth).status_code, 401)

        bad_refresh = self.client.post(
            "/auth/refresh",
            json={"refresh_token": recruiter_tokens["access_token"]},
        )
        self.assertEqual(bad_refresh.status_code, 401)

        refreshed = self.client.post(
            "/auth/refresh",
            json={"refresh_token": recruiter_tokens["refresh_token"]},
        )
        self.assertEqual(refreshed.status_code, 200)

        rec_hdr = {"Authorization": f"Bearer {recruiter_tokens['access_token']}"}
        jd_resp = self.client.post(
            "/jds",
            headers=rec_hdr,
            json={
                "slug": "ml-eng",
                "title": "Senior ML Engineer",
                "jd_text": (
                    "Looking for a Senior ML Engineer with ranking and retrieval experience."
                ),
            },
        )
        self.assertEqual(jd_resp.status_code, 201)
        jd_id = jd_resp.json()["id"]

        self.assertEqual(self.client.delete(f"/jds/{jd_id}", headers=rec_hdr).status_code, 403)
        adm_hdr = {"Authorization": f"Bearer {admin_tokens['access_token']}"}
        self.assertEqual(self.client.delete(f"/jds/{jd_id}", headers=adm_hdr).status_code, 204)

    def test_login_rate_limiting(self) -> None:
        self._register_and_login("rate@example.com", "StrongPass123!")
        self.app.state.rate_limiter.reset()
        for _ in range(self.settings.login_rate_limit):
            r = self.client.post(
                "/auth/login", json={"email": "rate@example.com", "password": "wrong"}
            )
            self.assertEqual(r.status_code, 401)
        blocked = self.client.post(
            "/auth/login", json={"email": "rate@example.com", "password": "wrong"}
        )
        self.assertEqual(blocked.status_code, 429)

    def test_async_jobs_ownership_feedback_and_csv_export(self) -> None:
        user1 = self._register_and_login("u1@example.com", "StrongPass123!")
        user2 = self._register_and_login("u2@example.com", "StrongPass123!")
        admin = self._create_admin_and_login("adm2@example.com", "StrongPass123!")
        hdr1 = {"Authorization": f"Bearer {user1['access_token']}"}
        hdr2 = {"Authorization": f"Bearer {user2['access_token']}"}
        hdr_adm = {"Authorization": f"Bearer {admin['access_token']}"}

        # Upload pool as user1 (builds cached .npz index)
        cands = "\n".join([
            json.dumps({
                "candidate_id": "CAND_1",
                "profile": {"current_title": "Staff ML Engineer", "years_of_experience": 7.0},
                "career_history": [
                    {
                        "title": "Staff ML Engineer",
                        "company": "Acme",
                        "duration_months": 36,
                        "description": "Deployed production ranking pipeline.",
                    }
                ],
                "redrob_signals": {
                    "github_activity_score": 85,
                    "recruiter_response_rate": 0.9,
                    "open_to_work_flag": True,
                },
            }),
            json.dumps({
                "candidate_id": "CAND_2",
                "profile": {"current_title": "Accountant", "years_of_experience": 5.0},
                "career_history": [
                    {
                        "title": "Accountant",
                        "company": "TCS",
                        "duration_months": 36,
                        "description": "Audits.",
                    }
                ],
                "redrob_signals": {
                    "github_activity_score": 0,
                    "recruiter_response_rate": 0.1,
                    "open_to_work_flag": False,
                },
            }),
        ]).encode("utf-8")
        r_pool = self.client.post(
            "/pools/upload",
            headers=hdr1,
            data={"name": "User1 Pool"},
            files={"file": ("pool.jsonl", cands, "application/jsonl")},
        )
        self.assertEqual(r_pool.status_code, 201, r_pool.text)
        pool_id = r_pool.json()["id"]
        self.assertIsNotNone(r_pool.json()["content_hash"])
        self.assertIsNotNone(r_pool.json()["index_cache_path"])

        r_jd = self.client.post(
            "/jds",
            headers=hdr1,
            json={
                "slug": "ml-lead",
                "title": "Staff ML Engineer",
                "jd_text": "Staff ML Engineer for ranking and retrieval systems.",
            },
        )
        jd_id = r_jd.json()["id"]

        # User2 cannot enqueue job on User1's pool -> 403
        r_cross = self.client.post(
            "/rank",
            headers=hdr2,
            json={"jd_id": jd_id, "pool_id": pool_id, "mode": "heuristic_composite"},
        )
        self.assertEqual(r_cross.status_code, 403)

        # User1 enqueues async job -> 202
        r_rank = self.client.post(
            "/rank",
            headers=hdr1,
            json={"jd_id": jd_id, "pool_id": pool_id, "top_n": 10, "mode": "heuristic_composite"},
        )
        self.assertEqual(r_rank.status_code, 202, r_rank.text)
        job_id = r_rank.json()["job_id"]

        # Status & results (TestClient runs BackgroundTasks before returning)
        r_status = self.client.get(f"/jobs/{job_id}", headers=hdr1)
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.json()["status"], "succeeded")
        self.assertEqual(r_status.json()["progress"], 100)

        r_res = self.client.get(f"/jobs/{job_id}/results?offset=0&limit=1", headers=hdr1)
        self.assertEqual(r_res.status_code, 200)
        res_body = r_res.json()
        self.assertEqual(res_body["total"], 2)
        self.assertEqual(len(res_body["results"]), 1)
        self.assertEqual(res_body["results"][0]["candidate_id"], "CAND_1")
        self.assertIn("github_activity_score", res_body["results"][0]["feature_breakdown"])

        # Cross-user access -> 403; missing job -> 404; admin -> 200
        self.assertEqual(self.client.get(f"/jobs/{job_id}", headers=hdr2).status_code, 403)
        self.assertEqual(self.client.get(f"/jobs/{job_id}/results", headers=hdr2).status_code, 403)
        self.assertEqual(self.client.get("/jobs/99999", headers=hdr1).status_code, 404)
        self.assertEqual(self.client.get(f"/jobs/{job_id}", headers=hdr_adm).status_code, 200)
        self.assertEqual(len(self.client.get("/jobs", headers=hdr2).json()), 0)

        # Feedback upsert & validation
        r_bad_cand = self.client.post(
            f"/jobs/{job_id}/feedback",
            headers=hdr1,
            json={"candidate_id": "NON_EXISTENT", "label": "shortlisted"},
        )
        self.assertEqual(r_bad_cand.status_code, 404)

        r_fb1 = self.client.post(
            f"/jobs/{job_id}/feedback",
            headers=hdr1,
            json={"candidate_id": "CAND_1", "label": "shortlisted", "notes": "Strong fit"},
        )
        self.assertEqual(r_fb1.status_code, 200)
        self.assertEqual(r_fb1.json()["label"], "shortlisted")

        # Upsert updates same row instead of duplicating
        r_fb2 = self.client.post(
            f"/jobs/{job_id}/feedback",
            headers=hdr1,
            json={"candidate_id": "CAND_1", "label": "neutral"},
        )
        self.assertEqual(r_fb2.status_code, 200)
        self.assertEqual(r_fb2.json()["id"], r_fb1.json()["id"])
        self.assertEqual(len(self.client.get(f"/jobs/{job_id}/feedback", headers=hdr1).json()), 1)

        # CSV export includes feedback label
        r_csv = self.client.get(f"/jobs/{job_id}/results.csv", headers=hdr1)
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("feedback_label", r_csv.text)
        self.assertIn("neutral", r_csv.text)

        # DELETE /pools/{id} blocked with 409 while referencing job exists
        self.assertEqual(self.client.delete(f"/pools/{pool_id}", headers=hdr2).status_code, 403)
        self.assertEqual(self.client.delete("/pools/99999", headers=hdr1).status_code, 404)
        self.assertEqual(self.client.delete(f"/pools/{pool_id}", headers=hdr1).status_code, 409)

        # Upload a second pool with no jobs, then delete it and verify .npz cache is removed
        r_pool2 = self.client.post(
            "/pools/upload",
            headers=hdr1,
            data={"name": "Disposable Pool"},
            files={"file": ("p2.jsonl", cands, "application/jsonl")},
        )
        self.assertEqual(r_pool2.status_code, 201)
        p2_id = r_pool2.json()["id"]
        p2_cache = Path(r_pool2.json()["index_cache_path"])
        self.assertTrue(p2_cache.exists())
        self.assertEqual(self.client.delete(f"/pools/{p2_id}", headers=hdr1).status_code, 204)
        self.assertFalse(p2_cache.exists())

        # PATCH /jds/{id} with role_signals & penalty_firms + 403 cross-user check
        self.assertEqual(
            self.client.patch(f"/jds/{jd_id}", headers=hdr2, json={"title": "Hacked"}).status_code,
            403,
        )
        r_patch = self.client.patch(
            f"/jds/{jd_id}",
            headers=hdr1,
            json={
                "title": "Principal ML Engineer",
                "role_signals": ["  Staff ML ", "ML Engineer", "ml engineer"],
                "penalty_firms": ["TCS"],
            },
        )
        self.assertEqual(r_patch.status_code, 200)
        self.assertEqual(r_patch.json()["title"], "Principal ML Engineer")
        self.assertEqual(
            r_patch.json()["config_json"]["role_signals"], ["staff ml", "ml engineer"]
        )
        self.assertEqual(r_patch.json()["config_json"]["penalty_firms"], ["tcs"])

        # RankNet 422 guard when active model .meta.json specifies a different jd_config
        from ranksense.metadata import save_model_metadata

        with tempfile.TemporaryDirectory() as mdir:
            pt_file = Path(mdir) / "m.pt"
            pt_file.write_bytes(b"stub")
            save_model_metadata(
                pt_file, {"jd_config": "redrob_senior_ml", "training_candidates": 80000}
            )
            prev_model_path = self.app.state.settings.model_path
            self.app.state.settings.model_path = str(pt_file)
            try:
                r_mismatch = self.client.post(
                    "/rank",
                    headers=hdr1,
                    json={"jd_id": jd_id, "pool_id": pool_id, "mode": "ranknet"},
                )
                self.assertEqual(r_mismatch.status_code, 422)
                self.assertIn("redrob_senior_ml", r_mismatch.json()["detail"])
            finally:
                self.app.state.settings.model_path = prev_model_path

    def test_startup_marks_interrupted_jobs_failed_and_safe_failure_message(self) -> None:
        from ranksense.api.app import create_app, execute_ranking_job
        from ranksense.db.models import JobDescription, RankingJob

        with self.app.state.session_factory() as db:
            jd = JobDescription(
                slug="s1", title="T", jd_text="Long enough JD text.", config_json={}
            )
            db.add(jd)
            db.flush()
            from ranksense.db.models import CandidatePool

            pool = CandidatePool(
                name="P", source_filename="/nonexistent/secret/path.jsonl", candidate_count=1
            )
            db.add(pool)
            db.flush()
            interrupted = RankingJob(
                jd_id=jd.id, pool_id=pool.id, status="running", progress=50
            )
            missing_file_job = RankingJob(
                jd_id=jd.id, pool_id=pool.id, status="succeeded", progress=100
            )
            db.add_all([interrupted, missing_file_job])
            db.commit()
            interrupted_id = interrupted.id
            fail_target_id = missing_file_job.id

        # Startup recovery marks running job as failed
        restarted = create_app(self.settings)
        with restarted.state.session_factory() as db:
            j = db.get(RankingJob, interrupted_id)
            assert j is not None
            self.assertEqual(j.status, "failed")
            self.assertIn("interrupted", (j.error_message or "").lower())

        # Safe error message on missing file (does not leak /nonexistent/secret/path.jsonl)
        execute_ranking_job(fail_target_id, restarted.state.session_factory, self.settings)
        with restarted.state.session_factory() as db:
            jf = db.get(RankingJob, fail_target_id)
            assert jf is not None
            self.assertEqual(jf.status, "failed")
            self.assertNotIn("/nonexistent/secret", jf.error_message or "")
        restarted.state.engine.dispose()


if __name__ == "__main__":
    unittest.main()
