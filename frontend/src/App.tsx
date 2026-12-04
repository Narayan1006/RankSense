import { useMemo, useState } from "react";
import { RankSenseClient } from "./api/client";
import type { JDOut, JobStatusOut, PoolOut, UserOut } from "./api/types";
import { AuthScreen } from "./components/AuthScreen";
import { JobHistoryPanel } from "./components/JobHistoryPanel";
import { ResultsPanel } from "./components/ResultsPanel";
import { RunRankingPanel } from "./components/RunRankingPanel";
import { WorkspacePanel } from "./components/WorkspacePanel";
import "./styles/global.css";

type ActiveTab = "workspace" | "history";

export function App() {
  const [user, setUser] = useState<UserOut | null>(null);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>("workspace");
  const [selectedPool, setSelectedPool] = useState<PoolOut | null>(null);
  const [selectedJd, setSelectedJd] = useState<JDOut | null>(null);
  const [completedJob, setCompletedJob] = useState<JobStatusOut | null>(null);

  const client = useMemo(
    () =>
      new RankSenseClient({
        onUnauthorized: () => {
          setUser(null);
          setSessionNotice("Your session expired. Please sign in again.");
        },
      }),
    []
  );

  function handleSignOut() {
    client.logout();
    setUser(null);
    setSelectedPool(null);
    setSelectedJd(null);
    setCompletedJob(null);
    setActiveTab("workspace");
    setSessionNotice(null);
  }

  if (!user) {
    return (
      <AuthScreen
        client={client}
        sessionNotice={sessionNotice}
        onAuthenticated={(u) => {
          setSessionNotice(null);
          setUser(u);
        }}
      />
    );
  }

  return (
    <main style={{ maxWidth: 1120, margin: "0 auto", padding: "40px 24px 72px" }}>
      <header
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 16,
          paddingBottom: 20,
          borderBottom: "1px solid var(--border-hairline)",
          marginBottom: 28,
        }}
      >
        <div>
          <p
            style={{
              margin: 0,
              fontSize: "0.8rem",
              color: "var(--text-secondary)",
              letterSpacing: "0.08em",
              textTransform: "uppercase",
            }}
          >
            RankSense
          </p>
          <h1 style={{ margin: "4px 0 0", fontSize: "1.85rem", letterSpacing: "-0.02em" }}>
            Recruiting <span className="serif-accent">workspace</span>
          </h1>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
          <div className="pill-tabs" role="tablist" aria-label="Workspace views">
            <button
              type="button"
              role="tab"
              className="pill-tab"
              aria-selected={activeTab === "workspace"}
              onClick={() => setActiveTab("workspace")}
            >
              Workspace
            </button>
            <button
              type="button"
              role="tab"
              className="pill-tab"
              aria-selected={activeTab === "history"}
              onClick={() => setActiveTab("history")}
            >
              Job history
            </button>
          </div>
          <span style={{ fontSize: "0.9rem", color: "var(--text-secondary)" }}>{user.email}</span>
          <button type="button" className="btn-secondary" onClick={handleSignOut}>
            Sign out
          </button>
        </div>
      </header>

      {activeTab === "workspace" ? (
        <>
          <WorkspacePanel
            client={client}
            selectedPoolId={selectedPool?.id ?? null}
            selectedJdId={selectedJd?.id ?? null}
            onSelectPool={setSelectedPool}
            onSelectJd={setSelectedJd}
          />

          <RunRankingPanel
            client={client}
            selectedPool={selectedPool}
            selectedJd={selectedJd}
            onJobSucceeded={setCompletedJob}
          />

          {completedJob && <ResultsPanel client={client} job={completedJob} />}
        </>
      ) : (
        <JobHistoryPanel
          client={client}
          onSelectJob={(job) => {
            setCompletedJob(job);
            setActiveTab("workspace");
          }}
        />
      )}
    </main>
  );
}

export default App;
