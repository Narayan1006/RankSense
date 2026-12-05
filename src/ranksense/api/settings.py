"""Environment-based settings for the RankSense FastAPI service."""
from __future__ import annotations

import logging
import secrets
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("ranksense.api.settings")


def _default_model_path() -> str:
    v2 = Path("models/ranknet_v2.pt")
    return str(v2) if v2.exists() else "models/model.pt"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "RankSense API"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "sqlite:///./ranksense.db"
    model_path: str = ""
    upload_dir: str = "data/uploads"

    # Auth / JWT — must be set via JWT_SECRET_KEY outside development
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # Upload & rate limits
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_upload_lines: int = 100_000
    login_rate_limit: int = 5
    login_rate_window_seconds: int = 60
    upload_rate_limit: int = 10
    upload_rate_window_seconds: int = 60

    # CORS (restrictive; never "*")
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    @model_validator(mode="after")
    def _validate_jwt_secret(self) -> Settings:
        env = self.environment.strip().lower()
        if self.jwt_secret_key.strip().startswith("CHANGE_ME"):
            raise ValueError(
                "JWT_SECRET_KEY must not use the placeholder value from .env.example."
            )
        if not self.jwt_secret_key:
            if env in {"development", "dev", "test"}:
                self.jwt_secret_key = secrets.token_urlsafe(32)
                logger.warning(
                    "JWT_SECRET_KEY not set; generated ephemeral secret for %s environment.",
                    self.environment,
                )
            else:
                raise ValueError(
                    "JWT_SECRET_KEY must be set (>= 32 chars) when ENVIRONMENT is not development."
                )
        elif len(self.jwt_secret_key) < 32 and env not in {"development", "dev", "test"}:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters outside development.")
        if not self.model_path.strip():
            self.model_path = _default_model_path()
        return self
