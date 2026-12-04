import { useEffect, useState, type FormEvent } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { ActiveModelOut, JDOut, JobStatusOut, PoolOut, RankingMode } from "../api/types";
import { useJobPolling } from "../hooks/useJobPolling";

export interface RunRankingPanelProps {
  client: RankSenseClient;
  selectedPool: PoolOut | null;
  selectedJd: JDOut | null;
  onJobSucceeded?: (job: JobStatusOut) => void;
}

export function RunRankingPanel({
  client,
  selectedPool,
  selectedJd,
  onJobSucceeded,
}: RunRankingPanelProps) {
  const [topN, setTopN] = useState(20);
  const [mode, setMode] = useState<RankingMode>("ranknet");
  const [activeModel, setActiveModel] = useState<ActiveModelOut | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<number | null>(null);

  useEffect(() => {
    client
      .getActiveModel()
      .then((m) => setActiveModel(m))
      .catch(() => {
        // Ignore if /models/active is unavailable
      });
  }, [client]);

  const { job, polling, pollError } = useJobPolling({
    client,
    jobId: activeJobId,
    onSucceeded: onJobSucceeded,
  });

  const jdMismatch = Boolean(
    mode === "ranknet" &&
      selectedJd &&
      activeModel?.jd_config &&
      activeModel.jd_config !== selectedJd.slug
  );

  const canRun =
    selectedPool !== null && selectedJd !== null && !jdMismatch && !submitting && !polling;

  async function handleStartRanking(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!selectedPool || !selectedJd) {
      setSubmitError("Select both a candidate pool and a job description first.");
      return;
    }

    setSubmitError(null);
    setSubmitting(true);
    try {
      const accepted = await client.enqueueRankJob({
        pool_id: selectedPool.id,
        jd_id: selectedJd.id,
        top_n: topN,
        mode,
      });
      setActiveJobId(accepted.job_id);
    } catch (err) {
      setSubmitError(err instanceof ApiError ? err.detail : "Failed to start ranking job.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="surface-card fade-up" style={{ marginTop: 24 }} aria-labelledby="run-heading">
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "baseline",
          gap: 12,
          marginBottom: 14,
        }}
      >
        <h2 id="run-heading" style={{ margin: 0, fontSize: "1.25rem" }}>
          Run <span className="serif-accent">ranking</span>
        </h2>
        <span style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>
          Pool: <strong>{selectedPool?.name ?? "None selected"}</strong> · JD:{" "}
          <strong>{selectedJd?.title ?? "None selected"}</strong>
        </span>
      </div>

      {activeModel && (
        <div
          style={{
            background: "var(--bg-subtle)",
            border: "1px solid var(--border-hairline)",
            borderRadius: 14,
            padding: "10px 14px",
            marginBottom: 16,
            fontSize: "0.84rem",
            color: "var(--text-secondary)",
          }}
        >
          <div>
            Active model: <strong style={{ color: "var(--text-primary)" }}>{activeModel.model_path}</strong>
            {activeModel.jd_config && <> · trained for <code>{activeModel.jd_config}</code></>}
            {activeModel.training_candidates != null && (
              <> · {activeModel.training_candidates.toLocaleString()} train candidates</>
            )}
            {activeModel.held_out_pairwise_accuracy != null && (
              <> · held-out acc {(activeModel.held_out_pairwise_accuracy * 100).toFixed(1)}%</>
            )}
          </div>
          <div style={{ marginTop: 4 }}>{activeModel.pseudo_label_note}</div>
        </div>
      )}

      {jdMismatch && (
        <div className="alert-warn" role="alert" style={{ marginBottom: 16 }}>
          RankNet model was trained for <code>{activeModel?.jd_config}</code>, not{" "}
          <code>{selectedJd?.slug}</code>. Switch scoring mode to{" "}
          <strong>Heuristic composite</strong> to run ranking for this JD.
        </div>
      )}

      {submitError && (
        <div className="alert-error" role="alert" style={{ marginBottom: 16 }}>
          {submitError}
        </div>
      )}

      {pollError && (
        <div className="alert-error" role="alert" style={{ marginBottom: 16 }}>
          {pollError}
        </div>
      )}

      <form
        onSubmit={handleStartRanking}
        style={{ display: "flex", flexWrap: "wrap", gap: 16, alignItems: "flex-end" }}
      >
        <div>
          <label htmlFor="rank-top-n" className="field-label">
            Top N
          </label>
          <select
            id="rank-top-n"
            className="field-input"
            value={topN}
            onChange={(e) => setTopN(Number(e.target.value))}
            disabled={submitting || polling}
          >
            <option value={10}>10</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
            <option value={100}>100</option>
          </select>
        </div>

        <div>
          <label htmlFor="rank-mode" className="field-label">
            Scoring mode
          </label>
          <select
            id="rank-mode"
            className="field-input"
            value={mode}
            onChange={(e) => setMode(e.target.value as RankingMode)}
            disabled={submitting || polling}
          >
            <option value="ranknet">RankNet (2-stage)</option>
            <option value="heuristic_composite">Heuristic composite</option>
          </select>
        </div>

        <button type="submit" className="btn-primary" disabled={!canRun}>
          {submitting ? "Queueing job..." : polling ? "Ranking in progress..." : "Start ranking"}
        </button>
      </form>

      {job && (
        <div
          style={{
            marginTop: 20,
            paddingTop: 18,
            borderTop: "1px solid var(--border-hairline)",
          }}
          aria-live="polite"
        >
          {job.status === "failed" ? (
            <div className="alert-error" role="alert">
              <strong>Ranking job #{job.id} failed:</strong>{" "}
              {job.error_message || "An unexpected error occurred."}
            </div>
          ) : (
            <div>
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  fontSize: "0.88rem",
                  marginBottom: 8,
                }}
              >
                <span>
                  Job #{job.id} · Status: <strong>{job.status}</strong>
                </span>
                <span>{job.progress}%</span>
              </div>
              <div
                role="progressbar"
                aria-valuenow={job.progress}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-label="Ranking job progress"
                style={{
                  height: 10,
                  borderRadius: "var(--radius-pill)",
                  background: "var(--bg-subtle)",
                  overflow: "hidden",
                  border: "1px solid var(--border-hairline)",
                }}
              >
                <div
                  style={{
                    width: `${job.progress}%`,
                    height: "100%",
                    background: "var(--accent-primary)",
                    transition: "width 200ms ease",
                  }}
                />
              </div>
              {job.status === "succeeded" && (
                <p style={{ margin: "10px 0 0", fontSize: "0.85rem", color: "var(--text-secondary)" }}>
                  Completed in{" "}
                  {((job.bm25_seconds ?? 0) + (job.stage2_seconds ?? 0)).toFixed(3)}s.
                </p>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
