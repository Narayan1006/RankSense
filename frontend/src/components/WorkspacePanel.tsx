import { useCallback, useEffect, useState, type FormEvent } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { JDOut, PoolOut } from "../api/types";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB per docs/API_CONTRACT.md

export interface WorkspacePanelProps {
  client: RankSenseClient;
  selectedPoolId: number | null;
  selectedJdId: number | null;
  onSelectPool: (pool: PoolOut | null) => void;
  onSelectJd: (jd: JDOut | null) => void;
}

function slugifyTitle(title: string): string {
  return title
    .toLowerCase()
    .trim()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 64);
}

export function WorkspacePanel({
  client,
  selectedPoolId,
  selectedJdId,
  onSelectPool,
  onSelectJd,
}: WorkspacePanelProps) {
  const [pools, setPools] = useState<PoolOut[]>([]);
  const [jds, setJds] = useState<JDOut[]>([]);
  const [loadingPools, setLoadingPools] = useState(true);
  const [loadingJds, setLoadingJds] = useState(true);
  const [poolsError, setPoolsError] = useState<string | null>(null);
  const [jdsError, setJdsError] = useState<string | null>(null);

  // Upload pool form state
  const [poolName, setPoolName] = useState("");
  const [poolFile, setPoolFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Create JD form state
  const [jdTitle, setJdTitle] = useState("");
  const [jdSlug, setJdSlug] = useState("");
  const [slugTouched, setSlugTouched] = useState(false);
  const [jdText, setJdText] = useState("");
  const [bm25Weight, setBm25Weight] = useState(0.6);
  const [yoeMin, setYoeMin] = useState(4);
  const [yoeMax, setYoeMax] = useState(9);
  const [yoePeak, setYoePeak] = useState(7);
  const [creatingJd, setCreatingJd] = useState(false);
  const [jdCreateError, setJdCreateError] = useState<string | null>(null);

  const loadPools = useCallback(async () => {
    setLoadingPools(true);
    setPoolsError(null);
    try {
      const data = await client.listPools();
      setPools(data);
    } catch (err) {
      setPoolsError(err instanceof ApiError ? err.detail : "Failed to load candidate pools.");
    } finally {
      setLoadingPools(false);
    }
  }, [client]);

  const loadJds = useCallback(async () => {
    setLoadingJds(true);
    setJdsError(null);
    try {
      const data = await client.listJDs();
      setJds(data);
    } catch (err) {
      setJdsError(err instanceof ApiError ? err.detail : "Failed to load job descriptions.");
    } finally {
      setLoadingJds(false);
    }
  }, [client]);

  useEffect(() => {
    void loadPools();
    void loadJds();
  }, [loadPools, loadJds]);

  async function handleUploadPool(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setUploadError(null);

    const trimmedName = poolName.trim();
    if (trimmedName.length < 2) {
      setUploadError("Pool name must be at least 2 characters.");
      return;
    }
    if (!poolFile) {
      setUploadError("Please select a .jsonl candidate file.");
      return;
    }
    const lowerName = poolFile.name.toLowerCase();
    if (!lowerName.endsWith(".jsonl") && !lowerName.endsWith(".json")) {
      setUploadError("Unsupported file type. Please upload a .jsonl file.");
      return;
    }
    if (poolFile.size === 0) {
      setUploadError("Selected file is empty.");
      return;
    }
    if (poolFile.size > MAX_UPLOAD_BYTES) {
      setUploadError("File exceeds the 10 MB client upload limit.");
      return;
    }

    setUploading(true);
    try {
      const created = await client.uploadPool(trimmedName, poolFile);
      setPools((prev) => [created, ...prev]);
      onSelectPool(created);
      setPoolName("");
      setPoolFile(null);
    } catch (err) {
      if (err instanceof ApiError) {
        if (err.status === 413) {
          setUploadError(`Payload too large: ${err.detail}`);
        } else if (err.status === 429) {
          setUploadError(
            `Upload rate limit reached.${err.retryAfter ? ` Retry in ${err.retryAfter}s.` : ""}`
          );
        } else {
          setUploadError(err.detail);
        }
      } else {
        setUploadError("Upload failed. Please try again.");
      }
    } finally {
      setUploading(false);
    }
  }

  async function handleCreateJd(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setJdCreateError(null);

    const title = jdTitle.trim();
    const slug = (slugTouched ? jdSlug : slugifyTitle(title)).trim();
    const text = jdText.trim();

    if (title.length < 2) {
      setJdCreateError("Job title must be at least 2 characters.");
      return;
    }
    if (!/^[a-zA-Z0-9_-]{2,128}$/.test(slug)) {
      setJdCreateError("Slug must be 2–128 characters (letters, numbers, hyphens, underscores).");
      return;
    }
    if (text.length < 10) {
      setJdCreateError("Job description text must be at least 10 characters.");
      return;
    }

    setCreatingJd(true);
    try {
      const created = await client.createJD({
        slug,
        title,
        jd_text: text,
        bm25_weight: bm25Weight,
        yoe_min: yoeMin,
        yoe_max: yoeMax,
        yoe_peak: yoePeak,
      });
      setJds((prev) => [created, ...prev]);
      onSelectJd(created);
      setJdTitle("");
      setJdSlug("");
      setSlugTouched(false);
      setJdText("");
    } catch (err) {
      setJdCreateError(err instanceof ApiError ? err.detail : "Failed to create job description.");
    } finally {
      setCreatingJd(false);
    }
  }

  return (
    <div className="workspace-grid fade-up">
      {/* Candidate Pools Column */}
      <section className="surface-card" aria-labelledby="pools-heading">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 16,
          }}
        >
          <h2 id="pools-heading" style={{ margin: 0, fontSize: "1.2rem" }}>
            Candidate pools
          </h2>
          <span style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            {pools.length} saved
          </span>
        </div>

        {loadingPools && (
          <p style={{ color: "var(--text-secondary)" }} role="status">
            Loading candidate pools...
          </p>
        )}

        {poolsError && (
          <div className="alert-error" role="alert" style={{ marginBottom: 16 }}>
            <p style={{ margin: "0 0 10px" }}>{poolsError}</p>
            <button type="button" className="btn-secondary" onClick={() => void loadPools()}>
              Retry pools
            </button>
          </div>
        )}

        {!loadingPools && !poolsError && pools.length === 0 && (
          <p style={{ color: "var(--text-secondary)", marginBottom: 20 }}>
            No candidate pools yet. Upload a JSONL pool below to index it once.
          </p>
        )}

        {pools.length > 0 && (
          <div style={{ display: "grid", gap: 10, marginBottom: 24 }}>
            {pools.map((pool) => (
              <button
                key={pool.id}
                type="button"
                className="select-card"
                aria-pressed={selectedPoolId === pool.id}
                onClick={() => onSelectPool(pool)}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <strong style={{ fontSize: "0.95rem" }}>{pool.name}</strong>
                  {pool.index_cache_path && <span className="badge-butter">Cached index</span>}
                </div>
                <p
                  style={{
                    margin: "4px 0 0",
                    fontSize: "0.82rem",
                    color: "var(--text-secondary)",
                  }}
                >
                  {pool.candidate_count.toLocaleString()} candidates
                </p>
              </button>
            ))}
          </div>
        )}

        <hr style={{ border: "none", borderTop: "1px solid var(--border-hairline)", margin: "20px 0" }} />

        <h3 style={{ margin: "0 0 6px", fontSize: "1rem" }}>Upload JSONL pool</h3>
        <p style={{ margin: "0 0 14px", fontSize: "0.82rem", color: "var(--text-secondary)" }}>
          Limits: max 10 MB · max 100,000 lines · UTF-8 JSONL with <code>candidate_id</code>.
        </p>

        {uploadError && (
          <div className="alert-error" role="alert" style={{ marginBottom: 14 }}>
            {uploadError}
          </div>
        )}

        <form onSubmit={handleUploadPool} noValidate>
          <div style={{ marginBottom: 12 }}>
            <label htmlFor="pool-name" className="field-label">
              Pool name
            </label>
            <input
              id="pool-name"
              type="text"
              className="field-input"
              placeholder="e.g. Q4 ML Sourcing Pool"
              value={poolName}
              onChange={(e) => setPoolName(e.target.value)}
              disabled={uploading}
            />
          </div>

          <div style={{ marginBottom: 16 }}>
            <label htmlFor="pool-file" className="field-label">
              JSONL file
            </label>
            <input
              id="pool-file"
              type="file"
              accept=".jsonl,.json,application/jsonl"
              className="field-input"
              onChange={(e) => setPoolFile(e.target.files?.[0] ?? null)}
              disabled={uploading}
            />
          </div>

          <button type="submit" className="btn-primary" disabled={uploading}>
            {uploading ? "Uploading & indexing..." : "Upload pool"}
          </button>
        </form>
      </section>

      {/* Job Descriptions Column */}
      <section className="surface-card" aria-labelledby="jds-heading">
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "baseline",
            marginBottom: 16,
          }}
        >
          <h2 id="jds-heading" style={{ margin: 0, fontSize: "1.2rem" }}>
            Job descriptions
          </h2>
          <span style={{ fontSize: "0.82rem", color: "var(--text-secondary)" }}>
            {jds.length} saved
          </span>
        </div>

        {loadingJds && (
          <p style={{ color: "var(--text-secondary)" }} role="status">
            Loading job descriptions...
          </p>
        )}

        {jdsError && (
          <div className="alert-error" role="alert" style={{ marginBottom: 16 }}>
            <p style={{ margin: "0 0 10px" }}>{jdsError}</p>
            <button type="button" className="btn-secondary" onClick={() => void loadJds()}>
              Retry JDs
            </button>
          </div>
        )}

        {!loadingJds && !jdsError && jds.length === 0 && (
          <p style={{ color: "var(--text-secondary)", marginBottom: 20 }}>
            No job descriptions yet. Create one below to configure role criteria.
          </p>
        )}

        {jds.length > 0 && (
          <div style={{ display: "grid", gap: 10, marginBottom: 24 }}>
            {jds.map((jd) => (
              <button
                key={jd.id}
                type="button"
                className="select-card"
                aria-pressed={selectedJdId === jd.id}
                onClick={() => onSelectJd(jd)}
              >
                <strong style={{ fontSize: "0.95rem" }}>{jd.title}</strong>
                <p
                  style={{
                    margin: "4px 0 0",
                    fontSize: "0.82rem",
                    color: "var(--text-secondary)",
                  }}
                >
                  {jd.slug} · YoE {String(jd.config_json.yoe_min ?? 4)}–
                  {String(jd.config_json.yoe_max ?? 9)} yrs · BM25{" "}
                  {Math.round(Number(jd.config_json.bm25_weight ?? 0.6) * 100)}%
                </p>
              </button>
            ))}
          </div>
        )}

        <hr style={{ border: "none", borderTop: "1px solid var(--border-hairline)", margin: "20px 0" }} />

        <h3 style={{ margin: "0 0 14px", fontSize: "1rem" }}>New job description</h3>

        {jdCreateError && (
          <div className="alert-error" role="alert" style={{ marginBottom: 14 }}>
            {jdCreateError}
          </div>
        )}

        <form onSubmit={handleCreateJd} noValidate>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
            <div>
              <label htmlFor="jd-title" className="field-label">
                Role title
              </label>
              <input
                id="jd-title"
                type="text"
                className="field-input"
                placeholder="Senior ML Engineer"
                value={jdTitle}
                onChange={(e) => {
                  setJdTitle(e.target.value);
                  if (!slugTouched) {
                    setJdSlug(slugifyTitle(e.target.value));
                  }
                }}
                disabled={creatingJd}
              />
            </div>

            <div>
              <label htmlFor="jd-slug" className="field-label">
                Slug
              </label>
              <input
                id="jd-slug"
                type="text"
                className="field-input"
                placeholder="senior-ml-engineer"
                value={jdSlug}
                onChange={(e) => {
                  setSlugTouched(true);
                  setJdSlug(e.target.value);
                }}
                disabled={creatingJd}
              />
            </div>
          </div>

          <div style={{ marginBottom: 12 }}>
            <label htmlFor="jd-text" className="field-label">
              Description text
            </label>
            <textarea
              id="jd-text"
              rows={4}
              className="field-input"
              placeholder="Paste role responsibilities and technical expectations..."
              value={jdText}
              onChange={(e) => setJdText(e.target.value)}
              disabled={creatingJd}
            />
          </div>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
              gap: 10,
              marginBottom: 16,
            }}
          >
            <div>
              <label htmlFor="jd-bm25" className="field-label">
                BM25 wt
              </label>
              <input
                id="jd-bm25"
                type="number"
                step="0.05"
                min="0"
                max="1"
                className="field-input"
                value={bm25Weight}
                onChange={(e) => setBm25Weight(Number(e.target.value))}
                disabled={creatingJd}
              />
            </div>
            <div>
              <label htmlFor="jd-yoe-min" className="field-label">
                YoE min
              </label>
              <input
                id="jd-yoe-min"
                type="number"
                step="0.5"
                min="0"
                max="50"
                className="field-input"
                value={yoeMin}
                onChange={(e) => setYoeMin(Number(e.target.value))}
                disabled={creatingJd}
              />
            </div>
            <div>
              <label htmlFor="jd-yoe-max" className="field-label">
                YoE max
              </label>
              <input
                id="jd-yoe-max"
                type="number"
                step="0.5"
                min="0"
                max="50"
                className="field-input"
                value={yoeMax}
                onChange={(e) => setYoeMax(Number(e.target.value))}
                disabled={creatingJd}
              />
            </div>
            <div>
              <label htmlFor="jd-yoe-peak" className="field-label">
                YoE peak
              </label>
              <input
                id="jd-yoe-peak"
                type="number"
                step="0.5"
                min="0.5"
                max="50"
                className="field-input"
                value={yoePeak}
                onChange={(e) => setYoePeak(Number(e.target.value))}
                disabled={creatingJd}
              />
            </div>
          </div>

          <button type="submit" className="btn-primary" disabled={creatingJd}>
            {creatingJd ? "Saving JD..." : "Save job description"}
          </button>
        </form>
      </section>
    </div>
  );
}
