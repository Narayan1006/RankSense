import { useCallback, useEffect, useState } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { JobStatusOut } from "../api/types";

export interface JobHistoryPanelProps {
  client: RankSenseClient;
  onSelectJob: (job: JobStatusOut) => void;
}

export function JobHistoryPanel({ client, onSelectJob }: JobHistoryPanelProps) {
  const [jobs, setJobs] = useState<JobStatusOut[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadJobs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await client.listJobs();
      setJobs(list);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Failed to load job history.");
    } finally {
      setLoading(false);
    }
  }, [client]);

  useEffect(() => {
    void loadJobs();
  }, [loadJobs]);

  return (
    <section className="surface-card fade-up" aria-labelledby="history-heading">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          marginBottom: 18,
        }}
      >
        <div>
          <h2 id="history-heading" style={{ margin: 0, fontSize: "1.25rem" }}>
            Job <span className="serif-accent">history</span>
          </h2>
          <p style={{ margin: "4px 0 0", fontSize: "0.85rem", color: "var(--text-secondary)" }}>
            Past ranking runs, timings, and failure diagnostics.
          </p>
        </div>
        <button
          type="button"
          className="btn-secondary"
          onClick={() => void loadJobs()}
          disabled={loading}
        >
          {loading ? "Refreshing..." : "Refresh"}
        </button>
      </div>

      {loading && (
        <p style={{ color: "var(--text-secondary)" }} role="status">
          Loading job history...
        </p>
      )}

      {error && (
        <div className="alert-error" role="alert">
          <p style={{ margin: "0 0 10px" }}>{error}</p>
          <button type="button" className="btn-secondary" onClick={() => void loadJobs()}>
            Retry history
          </button>
        </div>
      )}

      {!loading && !error && jobs.length === 0 && (
        <p style={{ color: "var(--text-secondary)" }}>
          No ranking jobs yet. Run a ranking job from the Workspace tab.
        </p>
      )}

      {!loading && !error && jobs.length > 0 && (
        <div style={{ display: "grid", gap: 12 }}>
          {jobs.map((job) => (
            <div
              key={job.id}
              style={{
                display: "flex",
                flexWrap: "wrap",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 12,
                padding: "14px 16px",
                borderRadius: 16,
                border: "1px solid var(--border-hairline)",
                background: "var(--bg-page)",
              }}
            >
              <div>
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <strong>Job #{job.id}</strong>
                  <span
                    className="badge-butter"
                    style={{
                      background:
                        job.status === "failed"
                          ? "var(--status-error-bg)"
                          : job.status === "succeeded"
                            ? "var(--status-success-bg)"
                            : "var(--accent-tint)",
                      color:
                        job.status === "failed"
                          ? "var(--status-error-text)"
                          : job.status === "succeeded"
                            ? "var(--status-success-text)"
                            : "var(--text-primary)",
                    }}
                  >
                    {job.status}
                  </span>
                  <span style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                    {job.mode} · Top {job.top_n} · BM25 {Math.round(job.bm25_weight * 100)}%
                  </span>
                </div>
                <p style={{ margin: "4px 0 0", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
                  Created {new Date(job.created_at).toLocaleString()}
                  {job.bm25_seconds !== null &&
                    job.bm25_seconds !== undefined &&
                    job.stage2_seconds !== null &&
                    job.stage2_seconds !== undefined && (
                      <> · Runtime {(job.bm25_seconds + job.stage2_seconds).toFixed(3)}s</>
                    )}
                </p>
                {job.status === "failed" && job.error_message && (
                  <p style={{ margin: "6px 0 0", fontSize: "0.82rem", color: "var(--status-error-text)" }}>
                    {job.error_message}
                  </p>
                )}
              </div>

              {job.status === "succeeded" && (
                <button
                  type="button"
                  className="btn-primary"
                  style={{ padding: "8px 16px", fontSize: "0.85rem" }}
                  onClick={() => onSelectJob(job)}
                >
                  View results
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
