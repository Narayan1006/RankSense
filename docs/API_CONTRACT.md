# RankSense API Contract (v0.3.0)

Base URL (local dev): `http://localhost:8000`  
Authentication: Bearer JWT (`Authorization: Bearer <access_token>`) on all protected routes.

---

## Error Codes

| Status | Meaning | Example Cause |
|---:|---|---|
| `400` | Bad Request | Malformed JSONL, missing `candidate_id`, >100k lines |
| `401` | Unauthorized | Missing/expired/invalid JWT, or wrong token `type` |
| `403` | Forbidden | Cross-user access to pool/job/feedback, or non-admin deleting JD |
| `404` | Not Found | JD, Pool, Job, or `candidate_id` in job not found |
| `409` | Conflict | Duplicate email or JD slug |
| `413` | Payload Too Large | Upload exceeds `MAX_UPLOAD_BYTES` (10 MB default) |
| `422` | Unprocessable Entity | Pydantic schema validation error (`errors[]`) |
| `429` | Too Many Requests | Rate limit exceeded (`Retry-After` header included) |
| `500` | Internal Server Error | Unexpected server error (no stack traces leaked) |
| `503` | Service Unavailable | `/ready` failed DB connectivity check |

---

## 1. System

### `GET /health`
- **Auth:** None
- **200:** `{"status": "ok"}`

### `GET /config`
- **Auth:** None
- **200:** `{"max_upload_bytes": 10485760, "max_upload_lines": 100000}`

### `GET /models/active`
- **Auth:** None
- **200:** `{"model_path": "models/model.pt", "available": true, "jd_config": "redrob_senior_ml", "training_candidates": 80000, "held_out_pairwise_accuracy": 0.91, "trained_at": "...", "pseudo_label_note": "..."}`

### `GET /ready`
- **Auth:** None
- **200:** `{"status": "ready", "database": "connected"}`
- **503:** `{"status": "not_ready", "database": "unreachable"}`

---

## 2. Authentication

### `POST /auth/register`
- **Auth:** None (role is always `"recruiter"`; passing `"role"` returns `422`)
- **Body:** `{"email": "rec@example.com", "password": "min-8-chars"}`
- **201:** `{"id": 1, "email": "rec@example.com", "role": "recruiter", "is_active": true, "created_at": "..."}`

### `POST /auth/login` *(rate-limited: 5/60s per IP)*
- **Auth:** None
- **Body:** `{"email": "rec@example.com", "password": "..."}`
- **200:** `{"access_token": "...", "refresh_token": "...", "token_type": "bearer"}`

### `POST /auth/refresh`
- **Auth:** None (rejects access tokens with `401`)
- **Body:** `{"refresh_token": "..."}`
- **200:** `{"access_token": "...", "refresh_token": "...", "token_type": "bearer"}`

### `GET /auth/me`
- **Auth:** Bearer access token
- **200:** `UserOut`

---

## 3. Job Descriptions

### `GET /jds`
- **Auth:** Bearer
- **200:** `JDOut[]`

### `POST /jds`
- **Auth:** Bearer
- **Body:**
  ```json
  {
    "slug": "senior-ml",
    "title": "Senior ML Engineer",
    "jd_text": "...",
    "bm25_weight": 0.6,
    "yoe_min": 4.0,
    "yoe_max": 9.0,
    "yoe_peak": 7.0,
    "role_signals": ["machine learning", "nlp"],
    "penalty_firms": ["tcs", "infosys"]
  }
  ```
  *(Note: `role_signals` and `penalty_firms` are optional; max 50 items, trimmed, lowercased, max 64 chars each.)*
- **201:** `JDOut`

### `PATCH /jds/{jd_id}`
- **Auth:** Bearer (owner or `admin`; `403` cross-user, `404` missing)
- **Body:** Partial `JDCreate` fields (`title`, `jd_text`, `bm25_weight`, `yoe_min`, `yoe_max`, `yoe_peak`, `role_signals`, `penalty_firms`)
- **200:** `JDOut`

### `DELETE /jds/{jd_id}`
- **Auth:** Bearer (`role == "admin"` only; `403` for recruiters)
- **204:** Empty body

---

## 4. Candidate Pools (Owner-Scoped; Admin Sees All)

### `GET /pools`
- **Auth:** Bearer
- **200:** `PoolOut[]` (each includes `id`, `name`, `candidate_count`, `content_hash`, `index_version`, `index_cache_path`, `created_at`)

### `POST /pools/upload` *(rate-limited: 10/60s per IP)*
- **Auth:** Bearer
- **Content-Type:** `multipart/form-data` (`name`: string, `file`: `.jsonl`)
- **Side Effect:** Validates every line, writes `.jsonl`, and builds/saves the cached `.npz` BM25 + behavioral feature index once.
- **201:** `PoolOut`

### `DELETE /pools/{pool_id}`
- **Auth:** Bearer (owner or `admin`; `403` cross-user, `404` missing)
- **Behavior:** Removes the pool row and its server-side `.npz` cache + uploaded `.jsonl` file. Returns `409 Conflict` if any `RankingJob` references this pool.
- **204:** Empty body

---

## 5. Background Ranking Jobs & Results (Owner-Scoped; Admin Sees All)

### `POST /rank`
- **Auth:** Bearer (`403` if pool belongs to another user)
- **Body:**
  ```json
  {
    "jd_id": 1,
    "pool_id": 1,
    "top_n": 100,
    "bm25_weight": 0.6,
    "mode": "ranknet"
  }
  ```
  (`mode`: `"ranknet"` | `"heuristic_composite"`)
- **202 Accepted:** `{"job_id": 42, "status": "queued"}`

### `GET /jobs`
- **Auth:** Bearer
- **200:** `JobStatusOut[]`

### `GET /jobs/{job_id}`
- **Auth:** Bearer (`403` cross-user, `404` missing)
- **200:**
  ```json
  {
    "id": 42,
    "jd_id": 1,
    "pool_id": 1,
    "mode": "ranknet",
    "bm25_weight": 0.6,
    "top_n": 100,
    "status": "succeeded",
    "progress": 100,
    "error_message": null,
    "bm25_seconds": 0.012,
    "stage2_seconds": 0.031,
    "created_at": "...",
    "started_at": "...",
    "finished_at": "..."
  }
  ```
  (`status`: `"queued" | "running" | "succeeded" | "failed"`)

### `GET /jobs/{job_id}/results?offset=0&limit=20`
- **Auth:** Bearer (`403` cross-user, `404` missing)
- **200:**
  ```json
  {
    "job_id": 42,
    "total": 100,
    "offset": 0,
    "limit": 20,
    "results": [
      {
        "candidate_id": "CAND_0060072",
        "rank": 1,
        "score": 0.99,
        "bm25_score": 1.0,
        "ranknet_score": 0.95,
        "reasoning": "...",
        "feature_breakdown": {
          "github_activity_score": 0.92,
          "recruiter_response_rate": 0.5,
          "recency_score": 0.8,
          "interview_completion_rate": 0.7,
          "notice_score": 0.6,
          "open_to_work": 0.0,
          "relocation_bonus": 1.0,
          "yoe_sweet_spot": 0.88,
          "title_relevance_score": 0.9,
          "career_depth_score": 0.85,
          "consulting_penalty": 0.0
        }
      }
    ]
  }
  ```

### `GET /jobs/{job_id}/results.csv`
- **Auth:** Bearer (`403` cross-user, `404` missing)
- **200:** `text/csv` attachment (`rank,candidate_id,score,bm25_score,ranknet_score,feedback_label,reasoning`)

---

## 6. Recruiter Feedback (Owner-Scoped; Admin Sees All)

### `POST /jobs/{job_id}/feedback`
- **Auth:** Bearer (`403` cross-user, `404` if job or `candidate_id` not in job)
- **Body:** `{"candidate_id": "CAND_0060072", "label": "shortlisted", "notes": "Optional"}`
  (`label`: `"shortlisted" | "rejected" | "neutral"`)
- **200:** `FeedbackOut` (upserts one row per `(job_id, user_id, candidate_id)`)

### `GET /jobs/{job_id}/feedback`
- **Auth:** Bearer (`403` cross-user, `404` missing)
- **200:** `FeedbackOut[]`
