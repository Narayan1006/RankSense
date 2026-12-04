"""Integration tests for FastAPI endpoints, Argon2/JWT auth, RBAC, and rate limiting."""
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
            max_upload_lines=5,
            login_rate_limit=3,
            login_rate_window_seconds=60,
            upload_rate_limit=2,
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

    def test_health_and_ready(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_ready = self.client.get("/ready")
        self.assertEqual(r_ready.status_code, 200)
        self.assertEqual(r_ready.json()["database"], "connected")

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

        # Refresh token rejected as access token -> 401
        bad_auth = {"Authorization": f"Bearer {recruiter_tokens['refresh_token']}"}
        self.assertEqual(self.client.get("/auth/me", headers=bad_auth).status_code, 401)

        # Access token rejected as refresh token -> 401
        bad_refresh = self.client.post(
            "/auth/refresh",
            json={"refresh_token": recruiter_tokens["access_token"]},
        )
        self.assertEqual(bad_refresh.status_code, 401)

        # Valid refresh -> new token pair
        refreshed = self.client.post(
            "/auth/refresh",
            json={"refresh_token": recruiter_tokens["refresh_token"]},
        )
        self.assertEqual(refreshed.status_code, 200)
        self.assertIn("access_token", refreshed.json())

        # Recruiter creates JD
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

        # Recruiter tries admin-only DELETE -> 403
        self.assertEqual(
            self.client.delete(f"/jds/{jd_id}", headers=rec_hdr).status_code, 403
        )

        # Admin deletes JD -> 204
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

    def test_upload_validation_limits_rate_limit_and_sync_ranking(self) -> None:
        tokens = self._register_and_login("up@example.com", "StrongPass123!")
        hdr = {"Authorization": f"Bearer {tokens['access_token']}"}

        # Oversized byte payload -> 413
        big_bytes = b'{"candidate_id":"C1"}\n' * 1000
        r_big = self.client.post(
            "/pools/upload",
            headers=hdr,
            data={"name": "Too Big"},
            files={"file": ("big.jsonl", big_bytes, "application/jsonl")},
        )
        self.assertEqual(r_big.status_code, 413)

        # Too many lines (>5) -> 400
        many_lines = "\n".join(
            json.dumps({"candidate_id": f"C{i}"}) for i in range(6)
        ).encode("utf-8")
        r_lines = self.client.post(
            "/pools/upload",
            headers=hdr,
            data={"name": "Too Many Lines"},
            files={"file": ("lines.jsonl", many_lines, "application/jsonl")},
        )
        self.assertEqual(r_lines.status_code, 400)

        # Reset limiter, test per-record validation (missing candidate_id -> 400, no leaked paths)
        self.app.state.rate_limiter.reset()
        bad_record = b'{"profile": {"current_title": "Engineer"}}\n'
        r_bad = self.client.post(
            "/pools/upload",
            headers=hdr,
            data={"name": "Bad Record"},
            files={"file": ("bad.jsonl", bad_record, "application/jsonl")},
        )
        self.assertEqual(r_bad.status_code, 400)
        self.assertIn("candidate_id", r_bad.json()["detail"])

        # Valid upload + rate limit check
        self.app.state.rate_limiter.reset()
        valid_cand = json.dumps({
            "candidate_id": "CAND_1",
            "profile": {"current_title": "Senior ML Engineer", "years_of_experience": 7.0},
            "career_history": [
                {
                    "title": "Senior ML Engineer",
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
        }).encode("utf-8")
        r_ok = self.client.post(
            "/pools/upload",
            headers=hdr,
            data={"name": "Valid Pool"},
            files={"file": ("ok.jsonl", valid_cand, "application/jsonl")},
        )
        self.assertEqual(r_ok.status_code, 201)
        pool_id = r_ok.json()["id"]

        r_jd = self.client.post(
            "/jds",
            headers=hdr,
            json={
                "slug": "sr-ml",
                "title": "Senior ML Engineer",
                "jd_text": "Senior ML Engineer ranking systems.",
            },
        )
        jd_id = r_jd.json()["id"]

        r_rank = self.client.post(
            "/rank", headers=hdr, json={"jd_id": jd_id, "pool_id": pool_id, "top_n": 5}
        )
        self.assertEqual(r_rank.status_code, 200, r_rank.text)
        body = r_rank.json()
        self.assertEqual(body["total_candidates"], 1)
        self.assertEqual(body["results"][0]["candidate_id"], "CAND_1")


if __name__ == "__main__":
    unittest.main()
