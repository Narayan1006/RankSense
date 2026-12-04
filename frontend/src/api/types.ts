/** TypeScript types strictly matching docs/API_CONTRACT.md (v0.3.0). */

export interface HealthOut {
  status: string;
  database?: string | null;
}

export interface ConfigOut {
  max_upload_bytes: number;
  max_upload_lines: number;
}

export interface ActiveModelOut {
  model_path: string;
  available: boolean;
  jd_config?: string | null;
  training_candidates?: number | null;
  held_out_pairwise_accuracy?: number | null;
  trained_at?: string | null;
  pseudo_label_note: string;
}

export interface UserOut {
  id: number;
  email: string;
  role: "recruiter" | "admin" | string;
  is_active: boolean;
  created_at: string;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: "bearer" | string;
}

export interface RegisterRequest {
  email: string;
  password: string;
}

export interface LoginRequest {
  email: string;
  password: string;
}

export interface JDCreate {
  slug: string;
  title: string;
  jd_text: string;
  bm25_weight?: number;
  yoe_min?: number;
  yoe_max?: number;
  yoe_peak?: number;
  role_signals?: string[];
  penalty_firms?: string[];
}

export interface JDUpdate {
  title?: string;
  jd_text?: string;
  bm25_weight?: number;
  yoe_min?: number;
  yoe_max?: number;
  yoe_peak?: number;
  role_signals?: string[];
  penalty_firms?: string[];
}

export interface JDOut {
  id: number;
  slug: string;
  title: string;
  jd_text: string;
  config_json: Record<string, unknown>;
  created_at: string;
}

export interface PoolOut {
  id: number;
  name: string;
  source_filename: string;
  candidate_count: number;
  content_hash?: string | null;
  index_version?: string | null;
  index_cache_path?: string | null;
  created_at: string;
}

export type RankingMode = "ranknet" | "heuristic_composite";

export interface RankJobCreate {
  jd_id: number;
  pool_id: number;
  top_n?: number;
  bm25_weight?: number | null;
  mode?: RankingMode;
}

export interface JobAcceptedOut {
  job_id: number;
  status: string;
}

export type JobStatusValue = "queued" | "running" | "succeeded" | "failed";

export interface JobStatusOut {
  id: number;
  jd_id: number;
  pool_id: number;
  mode: string;
  bm25_weight: number;
  top_n: number;
  status: JobStatusValue;
  progress: number;
  error_message?: string | null;
  bm25_seconds?: number | null;
  stage2_seconds?: number | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
}

export interface RankedCandidateOut {
  candidate_id: string;
  rank: number;
  score: number;
  bm25_score: number;
  ranknet_score: number;
  reasoning: string;
  feature_breakdown: Record<string, number>;
}

export interface PaginatedJobResultsOut {
  job_id: number;
  total: number;
  offset: number;
  limit: number;
  results: RankedCandidateOut[];
}

export type FeedbackLabel = "shortlisted" | "rejected" | "neutral";

export interface FeedbackUpsertRequest {
  candidate_id: string;
  label: FeedbackLabel;
  notes?: string | null;
}

export interface FeedbackOut {
  id: number;
  job_id: number;
  jd_id: number;
  candidate_id: string;
  user_id: number;
  label: FeedbackLabel;
  notes?: string | null;
  created_at: string;
  updated_at: string;
}
