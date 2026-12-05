#!/bin/sh
set -eu

echo "[entrypoint] Running Alembic migrations..."
alembic upgrade head

if [ "${SEED_DEMO:-false}" = "true" ]; then
  echo "[entrypoint] SEED_DEMO=true — seeding demo data..."
  python -m ranksense.db.seed
fi

echo "[entrypoint] Starting Uvicorn..."
exec uvicorn ranksense.api.app:create_app --factory --host 0.0.0.0 --port 8000
