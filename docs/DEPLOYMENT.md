# RankSense Deployment Guide

This guide covers deploying **RankSense** (`api` + `PostgreSQL 16` + `frontend`) using Docker Compose or a managed host such as **Render** or **Fly.io**.

---

## 1. Local / Single-VM Docker Compose

1. Copy `.env.example` to `.env` and replace all `CHANGE_ME_*` placeholders:
   ```bash
   cp .env.example .env
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
2. Start PostgreSQL 16, FastAPI (`alembic upgrade head` runs automatically via `scripts/docker-entrypoint.sh`), and Nginx:
   ```bash
   docker compose up -d --build
   ```
3. Verify health:
   - API: `http://localhost:8000/health` and `http://localhost:8000/ready`
   - Frontend: `http://localhost:5173/`
4. Demo seeding is **off** by default (`SEED_DEMO=false`). Only set `SEED_DEMO=true` for staging/demo environments.
5. **Database isolation:** `db` (`postgres:16-alpine`) has no `ports:` mapping in `docker-compose.yml` and is **not** published to the host by default; only the `api` container can reach `db:5432` on the internal Compose network.
6. **Model selection (`MODEL_PATH`):** When `MODEL_PATH` is unset/blank, the API automatically serves `models/ranknet_v2.pt` if present, falling back to `models/model.pt` (the saturated v1 checkpoint kept only for historical comparison). Set `MODEL_PATH=...` in `.env` to override. Sample E2E smoke tests verify system wiring only and are **not** evidence of ranking quality.

---

## 1b. Docker-Based 100k Training, Evaluation & Worksheet Generation

Use the `ml` Compose profile (`docker-compose.yml`) to run PyTorch inside Linux containers on Windows without hitting local DLL policies. Your host dataset folder is mounted read-only at `/host_data`, and only `./models` and `./data` are written back:

```powershell
$HOST_DATA_DIR = "C:\path\to\folder_with_100k"
$env:HOST_DATA_DIR = $HOST_DATA_DIR

# 1. Train RankNet v2 (80/20 split + metadata sidecar)
docker compose --profile ml run --rm ml scripts/colab_train.py `
  --candidates /host_data/candidates.jsonl `
  --jd data/job_description.txt `
  --jd-config redrob_senior_ml `
  --out models/ranknet_v2.pt

# 2. Evaluate with Spearman matrix and 95% bootstrap CIs (prints model + metadata)
docker compose --profile ml run --rm ml src/evaluate.py `
  --candidates /host_data/candidates.jsonl `
  --model models/ranknet_v2.pt

# 3. Generate blind 3-mode labeling worksheet (preserves existing labels)
docker compose --profile ml run --rm ml src/generate_worksheet.py `
  --candidates /host_data/candidates.jsonl `
  --model models/ranknet_v2.pt `
  --out data/labeling_worksheet.csv
```

---

## 2. Managed Host Deployment (Render / Fly.io)

### Option A: Render
1. **Database:** Provision a managed **Render PostgreSQL 16** instance and copy its `Internal Database URL` (`postgresql+psycopg://...`).
2. **Backend Web Service:**
   - Environment: **Docker** (root `Dockerfile`).
   - Health Check Path: `/health`.
   - Attach a **Persistent Disk** mounted at `/app/data/uploads` (stores uploaded `.jsonl` pools and `.npz` caches).
   - Environment Variables:
     - `ENVIRONMENT=production`
     - `DATABASE_URL=<postgres-url>`
     - `JWT_SECRET_KEY=<32+-char random secret>`
     - `CORS_ORIGINS=["https://<your-frontend-domain>"]`
     - `SEED_DEMO=false`
3. **Frontend Static Site / Docker Service:**
   - Build `frontend/Dockerfile` with build arg `VITE_API_BASE_URL=https://<your-api-domain>`.

### Option B: Fly.io
1. Provision Postgres (`fly postgres create`) and attach it (`fly postgres attach`).
2. Create a volume for uploads & `.npz` caches (`fly volumes create ranksense_uploads --size 5`).
3. Set secrets (`fly secrets set JWT_SECRET_KEY=... ENVIRONMENT=production CORS_ORIGINS='["https://..."]'`) and deploy (`fly deploy`).

---

## 3. HTTPS, Secrets & Backups
- **HTTPS:** Terminate TLS at Render/Fly/Cloudflare or an external reverse proxy (Caddy/Nginx + Let's Encrypt). Never expose plain HTTP in production.
- **Secrets:** `src/ranksense/api/settings.py` **fails fast** on startup if `JWT_SECRET_KEY` is unset, `< 32` characters outside `development`, or still uses a `CHANGE_ME` placeholder.
- **Backups:** Enable automated daily snapshots on managed PostgreSQL, or run `pg_dump` against the `pgdata` volume:
  ```bash
  docker compose exec -T db pg_dump -U ranksense ranksense > backup_$(date +%F).sql
  ```

---

## 4. Known Operational Limits
- **Single worker:** Uvicorn runs as a single process (`--workers 1`) because rate-limiting state and `BackgroundTasks` are process-local.
- **In-process `BackgroundTasks`:** Queued/running jobs are lost if the container restarts (on startup, `_mark_interrupted_jobs()` marks them `failed`). Production replacement: Redis + Celery/RQ/ARQ worker.
- **In-memory rate limiter:** `/auth/login` and `/pools/upload` limits reset on restart and do not share state across replicas. Production replacement: Redis-backed sliding-window limiter.
