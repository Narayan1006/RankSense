import type {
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
  RankJobCreate,
  RegisterRequest,
  TokenPair,
  UserOut,
} from "./types";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly errors?: unknown[];
  readonly retryAfter?: number;

  constructor(
    status: number,
    detail: string,
    options?: { errors?: unknown[]; retryAfter?: number }
  ) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.errors = options?.errors;
    this.retryAfter = options?.retryAfter;
  }
}

export interface RankSenseClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
  onUnauthorized?: () => void;
}

export class RankSenseClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;
  private readonly onUnauthorized?: () => void;

  // In-memory token storage (never persisted to localStorage to avoid XSS token theft)
  private accessToken: string | null = null;
  private refreshToken: string | null = null;
  private refreshInFlight: Promise<boolean> | null = null;

  constructor(options: RankSenseClientOptions = {}) {
    const envBase =
      typeof import.meta !== "undefined" && import.meta.env?.VITE_API_BASE_URL
        ? String(import.meta.env.VITE_API_BASE_URL)
        : "http://localhost:8000";
    this.baseUrl = (options.baseUrl ?? envBase).replace(/\/+$/, "");
    this.fetchImpl = options.fetchImpl ?? ((...args) => globalThis.fetch(...args));
    this.onUnauthorized = options.onUnauthorized;
  }

  setTokens(tokens: TokenPair): void {
    this.accessToken = tokens.access_token;
    this.refreshToken = tokens.refresh_token;
  }

  clearTokens(): void {
    this.accessToken = null;
    this.refreshToken = null;
  }

  hasSession(): boolean {
    return this.accessToken !== null;
  }

  private async parseError(res: Response): Promise<ApiError> {
    const retryHeader = res.headers.get("Retry-After");
    const retryAfter = retryHeader ? Number(retryHeader) : undefined;
    let detail = `Request failed (${res.status})`;
    let errors: unknown[] | undefined;

    try {
      const body = (await res.json()) as { detail?: unknown; errors?: unknown[] };
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      }
      if (Array.isArray(body.errors)) {
        errors = body.errors;
      }
    } catch {
      // Non-JSON error response; keep status fallback
    }

    return new ApiError(res.status, detail, { errors, retryAfter });
  }

  private async tryRefresh(): Promise<boolean> {
    if (!this.refreshToken) {
      return false;
    }
    if (this.refreshInFlight) {
      return this.refreshInFlight;
    }

    this.refreshInFlight = (async () => {
      try {
        const res = await this.fetchImpl(`${this.baseUrl}/auth/refresh`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ refresh_token: this.refreshToken }),
        });
        if (!res.ok) {
          return false;
        }
        const tokens = (await res.json()) as TokenPair;
        this.setTokens(tokens);
        return true;
      } catch {
        return false;
      } finally {
        this.refreshInFlight = null;
      }
    })();

    return this.refreshInFlight;
  }

  private async request<T>(
    path: string,
    init: RequestInit = {},
    options: { auth?: boolean; allowRefresh?: boolean; rawResponse?: boolean } = {}
  ): Promise<T> {
    const auth = options.auth ?? true;
    const allowRefresh = options.allowRefresh ?? true;

    const headers = new Headers(init.headers);
    if (auth && this.accessToken) {
      headers.set("Authorization", `Bearer ${this.accessToken}`);
    }
    if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await this.fetchImpl(`${this.baseUrl}${path}`, {
      ...init,
      headers,
    });

    if (res.status === 401 && auth && allowRefresh) {
      const refreshed = await this.tryRefresh();
      if (refreshed) {
        return this.request<T>(path, init, { ...options, allowRefresh: false });
      }
      this.clearTokens();
      this.onUnauthorized?.();
      throw await this.parseError(res);
    }

    if (!res.ok) {
      throw await this.parseError(res);
    }

    if (options.rawResponse) {
      return res as unknown as T;
    }
    if (res.status === 204) {
      return undefined as T;
    }
    return (await res.json()) as T;
  }

  // System
  health(): Promise<HealthOut> {
    return this.request<HealthOut>("/health", {}, { auth: false });
  }

  ready(): Promise<HealthOut> {
    return this.request<HealthOut>("/ready", {}, { auth: false });
  }

  getConfig(): Promise<ConfigOut> {
    return this.request<ConfigOut>("/config", {}, { auth: false });
  }

  getActiveModel(): Promise<ActiveModelOut> {
    return this.request<ActiveModelOut>("/models/active", {}, { auth: false });
  }

  // Auth
  register(payload: RegisterRequest): Promise<UserOut> {
    return this.request<UserOut>(
      "/auth/register",
      { method: "POST", body: JSON.stringify(payload) },
      { auth: false }
    );
  }

  async login(payload: LoginRequest): Promise<TokenPair> {
    const tokens = await this.request<TokenPair>(
      "/auth/login",
      { method: "POST", body: JSON.stringify(payload) },
      { auth: false }
    );
    this.setTokens(tokens);
    return tokens;
  }

  logout(): void {
    this.clearTokens();
  }

  me(): Promise<UserOut> {
    return this.request<UserOut>("/auth/me");
  }

  // Job Descriptions
  listJDs(): Promise<JDOut[]> {
    return this.request<JDOut[]>("/jds");
  }

  createJD(payload: JDCreate): Promise<JDOut> {
    return this.request<JDOut>("/jds", { method: "POST", body: JSON.stringify(payload) });
  }

  updateJD(jdId: number, payload: JDUpdate): Promise<JDOut> {
    return this.request<JDOut>(`/jds/${jdId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    });
  }

  deleteJD(jdId: number): Promise<void> {
    return this.request<void>(`/jds/${jdId}`, { method: "DELETE" });
  }

  // Candidate Pools
  listPools(): Promise<PoolOut[]> {
    return this.request<PoolOut[]>("/pools");
  }

  uploadPool(name: string, file: File): Promise<PoolOut> {
    const form = new FormData();
    form.append("name", name);
    form.append("file", file);
    return this.request<PoolOut>("/pools/upload", { method: "POST", body: form });
  }

  deletePool(poolId: number): Promise<void> {
    return this.request<void>(`/pools/${poolId}`, { method: "DELETE" });
  }

  // Ranking Jobs & Results
  enqueueRankJob(payload: RankJobCreate): Promise<JobAcceptedOut> {
    return this.request<JobAcceptedOut>("/rank", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  listJobs(): Promise<JobStatusOut[]> {
    return this.request<JobStatusOut[]>("/jobs");
  }

  getJob(jobId: number): Promise<JobStatusOut> {
    return this.request<JobStatusOut>(`/jobs/${jobId}`);
  }

  getJobResults(jobId: number, offset = 0, limit = 20): Promise<PaginatedJobResultsOut> {
    return this.request<PaginatedJobResultsOut>(
      `/jobs/${jobId}/results?offset=${offset}&limit=${limit}`
    );
  }

  async exportJobResultsCsv(jobId: number): Promise<string> {
    const res = await this.request<Response>(
      `/jobs/${jobId}/results.csv`,
      {},
      { rawResponse: true }
    );
    return res.text();
  }

  // Feedback
  upsertFeedback(jobId: number, payload: FeedbackUpsertRequest): Promise<FeedbackOut> {
    return this.request<FeedbackOut>(`/jobs/${jobId}/feedback`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  getFeedback(jobId: number): Promise<FeedbackOut[]> {
    return this.request<FeedbackOut[]>(`/jobs/${jobId}/feedback`);
  }
}
