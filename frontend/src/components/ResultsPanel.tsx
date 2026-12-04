import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type {
  ActiveModelOut,
  FeedbackLabel,
  JobStatusOut,
  RankedCandidateOut,
} from "../api/types";

export interface ResultsPanelProps {
  client: RankSenseClient;
  job: JobStatusOut;
  pageSize?: number;
}

const FEEDBACK_OPTIONS: { label: FeedbackLabel; text: string }[] = [
  { label: "shortlisted", text: "Shortlist" },
  { label: "rejected", text: "Reject" },
  { label: "neutral", text: "Neutral" },
];

export function ResultsPanel({ client, job, pageSize = 10 }: ResultsPanelProps) {
  const [results, setResults] = useState<RankedCandidateOut[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [feedbackMap, setFeedbackMap] = useState<Record<string, FeedbackLabel>>({});
  const [feedbackError, setFeedbackError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);
  const [activeModel, setActiveModel] = useState<ActiveModelOut | null>(null);

  // Accessible Drawer state
  const [drawerCandidate, setDrawerCandidate] = useState<RankedCandidateOut | null>(null);
  const drawerRef = useRef<HTMLDivElement | null>(null);
  const returnFocusRef = useRef<HTMLButtonElement | null>(null);

  const loadPage = useCallback(
    async (pageOffset: number) => {
      setLoading(true);
      setLoadError(null);
      try {
        const [page, fbList] = await Promise.all([
          client.getJobResults(job.id, pageOffset, pageSize),
          client.getFeedback(job.id),
        ]);
        setResults(page.results);
        setTotal(page.total);
        setOffset(page.offset);
        const map: Record<string, FeedbackLabel> = {};
        for (const item of fbList) {
          map[item.candidate_id] = item.label;
        }
        setFeedbackMap(map);
      } catch (err) {
        setLoadError(err instanceof ApiError ? err.detail : "Failed to load ranking results.");
      } finally {
        setLoading(false);
      }
    },
    [client, job.id, pageSize]
  );

  useEffect(() => {
    void loadPage(0);
    if (job.mode === "ranknet") {
      client
        .getActiveModel()
        .then((m) => setActiveModel(m))
        .catch(() => {});
    }
  }, [client, job.mode, loadPage]);

  // Focus management + Escape + Tab focus trap for drawer
  useEffect(() => {
    if (!drawerCandidate) {
      return;
    }
    const drawerEl = drawerRef.current;
    const focusables = drawerEl?.querySelectorAll<HTMLElement>(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    );
    focusables?.[0]?.focus();

    function handleKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") {
        e.preventDefault();
        setDrawerCandidate(null);
        returnFocusRef.current?.focus();
        return;
      }
      if (e.key === "Tab" && focusables && focusables.length > 0) {
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [drawerCandidate]);

  function openDrawer(candidate: RankedCandidateOut, triggerBtn: HTMLButtonElement) {
    returnFocusRef.current = triggerBtn;
    setDrawerCandidate(candidate);
  }

  function closeDrawer() {
    setDrawerCandidate(null);
    returnFocusRef.current?.focus();
  }

  async function handleFeedback(candidateId: string, nextLabel: FeedbackLabel) {
    setFeedbackError(null);
    const prevLabel = feedbackMap[candidateId];

    // Optimistic update
    setFeedbackMap((prev) => ({ ...prev, [candidateId]: nextLabel }));
    try {
      await client.upsertFeedback(job.id, { candidate_id: candidateId, label: nextLabel });
    } catch (err) {
      // Rollback on failure
      setFeedbackMap((prev) => {
        const copy = { ...prev };
        if (prevLabel === undefined) {
          delete copy[candidateId];
        } else {
          copy[candidateId] = prevLabel;
        }
        return copy;
      });
      setFeedbackError(
        err instanceof ApiError ? err.detail : "Failed to save feedback. Reverted change."
      );
    }
  }

  async function handleExportCsv() {
    setExporting(true);
    setFeedbackError(null);
    try {
      const csvText = await client.exportJobResultsCsv(job.id);
      const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `ranksense_job_${job.id}.csv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setFeedbackError(err instanceof ApiError ? err.detail : "Failed to export CSV.");
    } finally {
      setExporting(false);
    }
  }

  const startIdx = total === 0 ? 0 : offset + 1;
  const endIdx = Math.min(offset + results.length, total);

  return (
    <section className="surface-card fade-up" style={{ marginTop: 24 }} aria-labelledby="results-heading">
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 12,
          marginBottom: 16,
        }}
      >
        <div>
          <h2 id="results-heading" style={{ margin: 0, fontSize: "1.25rem" }}>
            Ranked <span className="serif-accent">candidates</span>
          </h2>
          <p style={{ margin: "4px 0 0", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Job #{job.id} · Mode: <strong>{job.mode}</strong>
            {job.mode === "ranknet" && activeModel ? (
              <> · Model: <code>{activeModel.model_path}</code></>
            ) : job.mode === "heuristic_composite" ? (
              <> · Model: linear behavioral composite</>
            ) : null}
          </p>
        </div>

        <button
          type="button"
          className="btn-secondary"
          onClick={() => void handleExportCsv()}
          disabled={exporting || total === 0}
        >
          {exporting ? "Exporting..." : "Export CSV"}
        </button>
      </div>

      {feedbackError && (
        <div className="alert-error" role="alert" style={{ marginBottom: 14 }}>
          {feedbackError}
        </div>
      )}

      {loading && (
        <p style={{ color: "var(--text-secondary)" }} role="status">
          Loading ranked candidates...
        </p>
      )}

      {loadError && (
        <div className="alert-error" role="alert">
          <p style={{ margin: "0 0 10px" }}>{loadError}</p>
          <button type="button" className="btn-secondary" onClick={() => void loadPage(offset)}>
            Retry results
          </button>
        </div>
      )}

      {!loading && !loadError && results.length === 0 && (
        <p style={{ color: "var(--text-secondary)" }}>No candidates were ranked for this job.</p>
      )}

      {!loading && !loadError && results.length > 0 && (
        <>
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.9rem" }}>
              <thead>
                <tr
                  style={{
                    borderBottom: "1px solid var(--border-strong)",
                    textAlign: "left",
                    color: "var(--text-secondary)",
                    fontSize: "0.8rem",
                  }}
                >
                  <th style={{ padding: "10px 8px" }}>Rank</th>
                  <th style={{ padding: "10px 8px" }}>Candidate</th>
                  <th style={{ padding: "10px 8px" }}>Score</th>
                  <th style={{ padding: "10px 8px" }}>Reasoning</th>
                  <th style={{ padding: "10px 8px" }}>Decision</th>
                  <th style={{ padding: "10px 8px" }}>Breakdown</th>
                </tr>
              </thead>
              <tbody>
                {results.map((row) => {
                  const currentFeedback = feedbackMap[row.candidate_id];
                  return (
                    <tr
                      key={row.candidate_id}
                      style={{ borderBottom: "1px solid var(--border-hairline)" }}
                    >
                      <td style={{ padding: "12px 8px", fontWeight: 700 }}>#{row.rank}</td>
                      <td style={{ padding: "12px 8px", fontWeight: 600 }}>{row.candidate_id}</td>
                      <td style={{ padding: "12px 8px" }}>{row.score.toFixed(4)}</td>
                      <td
                        style={{
                          padding: "12px 8px",
                          color: "var(--text-secondary)",
                          maxWidth: 320,
                        }}
                      >
                        {row.reasoning}
                      </td>
                      <td style={{ padding: "12px 8px" }}>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {FEEDBACK_OPTIONS.map((opt) => {
                            const active = currentFeedback === opt.label;
                            return (
                              <button
                                key={opt.label}
                                type="button"
                                aria-pressed={active}
                                aria-label={`${opt.text} ${row.candidate_id}`}
                                onClick={() => void handleFeedback(row.candidate_id, opt.label)}
                                style={{
                                  padding: "5px 10px",
                                  borderRadius: "var(--radius-pill)",
                                  border: "1px solid var(--border-strong)",
                                  background: active ? "var(--accent-primary)" : "var(--bg-surface)",
                                  color: "var(--text-primary)",
                                  fontSize: "0.78rem",
                                  fontWeight: active ? 700 : 500,
                                  cursor: "pointer",
                                }}
                              >
                                {opt.text}
                              </button>
                            );
                          })}
                        </div>
                      </td>
                      <td style={{ padding: "12px 8px" }}>
                        <button
                          type="button"
                          className="btn-secondary"
                          style={{ padding: "6px 12px", fontSize: "0.8rem" }}
                          onClick={(e) => openDrawer(row, e.currentTarget)}
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginTop: 18,
              paddingTop: 14,
              borderTop: "1px solid var(--border-hairline)",
              fontSize: "0.85rem",
              color: "var(--text-secondary)",
            }}
          >
            <span>
              Showing {startIdx}–{endIdx} of {total}
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                className="btn-secondary"
                disabled={offset === 0}
                onClick={() => void loadPage(Math.max(0, offset - pageSize))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={offset + pageSize >= total}
                onClick={() => void loadPage(offset + pageSize)}
              >
                Next
              </button>
            </div>
          </div>
        </>
      )}

      {/* Accessible Feature-Breakdown Drawer */}
      {drawerCandidate && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(28, 26, 20, 0.36)",
            display: "flex",
            justifyContent: "flex-end",
            zIndex: 50,
          }}
          onClick={(e) => {
            if (e.target === e.currentTarget) {
              closeDrawer();
            }
          }}
        >
          <div
            ref={drawerRef}
            role="dialog"
            aria-modal="true"
            aria-labelledby="drawer-title"
            style={{
              width: "100%",
              maxWidth: 460,
              height: "100%",
              background: "var(--bg-page)",
              padding: "28px 24px",
              overflowY: "auto",
              boxShadow: "var(--shadow-lift)",
            }}
          >
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                marginBottom: 18,
                paddingBottom: 14,
                borderBottom: "1px solid var(--border-hairline)",
              }}
            >
              <div>
                <p style={{ margin: 0, fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                  Rank #{drawerCandidate.rank} · Score {drawerCandidate.score.toFixed(4)}
                </p>
                <h3 id="drawer-title" style={{ margin: "2px 0 0", fontSize: "1.25rem" }}>
                  {drawerCandidate.candidate_id}
                </h3>
              </div>
              <button type="button" className="btn-secondary" onClick={closeDrawer}>
                Close
              </button>
            </div>

            <p style={{ fontSize: "0.9rem", color: "var(--text-secondary)", marginBottom: 20 }}>
              {drawerCandidate.reasoning}
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "1fr 1fr",
                gap: 10,
                marginBottom: 22,
              }}
            >
              <div className="surface-card" style={{ padding: 14 }}>
                <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                  BM25 title fit
                </div>
                <strong style={{ fontSize: "1.1rem" }}>
                  {(drawerCandidate.bm25_score * 100).toFixed(1)}%
                </strong>
              </div>
              <div className="surface-card" style={{ padding: 14 }}>
                <div style={{ fontSize: "0.76rem", color: "var(--text-secondary)" }}>
                  Stage-2 score ({job.mode})
                </div>
                <strong style={{ fontSize: "1.1rem" }}>
                  {drawerCandidate.ranknet_score.toFixed(4)}
                </strong>
              </div>
            </div>

            <h4 style={{ margin: "0 0 12px", fontSize: "0.95rem" }}>
              Behavioral feature breakdown (percentile-normalized)
            </h4>
            <div style={{ display: "grid", gap: 10 }}>
              {Object.entries(drawerCandidate.feature_breakdown).map(([feat, val]) => (
                <div key={feat}>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      fontSize: "0.82rem",
                      marginBottom: 4,
                    }}
                  >
                    <span>{feat}</span>
                    <strong>{val.toFixed(3)}</strong>
                  </div>
                  <div
                    style={{
                      height: 7,
                      borderRadius: "var(--radius-pill)",
                      background: "var(--bg-subtle)",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${Math.max(0, Math.min(100, val * 100))}%`,
                        height: "100%",
                        background: "var(--accent-primary)",
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
