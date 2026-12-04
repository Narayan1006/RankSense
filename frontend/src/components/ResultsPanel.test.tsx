import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import type { JobStatusOut } from "../api/types";
import { ResultsPanel } from "./ResultsPanel";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const SAMPLE_JOB: JobStatusOut = {
  id: 42,
  jd_id: 1,
  pool_id: 1,
  mode: "heuristic_composite",
  bm25_weight: 0.6,
  top_n: 20,
  status: "succeeded",
  progress: 100,
  created_at: "2026-01-01T00:00:00Z",
};

describe("ResultsPanel", () => {
  it("renders mode/model info, opens accessible drawer on Inspect, and returns focus on Escape", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url) => {
      const u = String(url);
      if (u.includes("/results")) {
        return Promise.resolve(
          jsonResponse({
            job_id: 42,
            total: 1,
            offset: 0,
            limit: 10,
            results: [
              {
                candidate_id: "CAND_001",
                rank: 1,
                score: 0.95,
                bm25_score: 0.9,
                ranknet_score: 0.88,
                reasoning: "Staff ML Engineer with 7.0 yrs exp",
                feature_breakdown: {
                  github_activity_score: 0.92,
                  yoe_sweet_spot: 1.0,
                },
              },
            ],
          })
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(<ResultsPanel client={client} job={SAMPLE_JOB} pageSize={10} />);

    expect(await screen.findByText("CAND_001")).toBeInTheDocument();
    expect(screen.getByText(/heuristic_composite/i)).toBeInTheDocument();

    const inspectBtn = screen.getByRole("button", { name: "Inspect" });
    inspectBtn.focus();
    fireEvent.click(inspectBtn);

    const dialog = screen.getByRole("dialog");
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(dialog).toHaveTextContent("github_activity_score");

    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(document.activeElement).toBe(inspectBtn);
  });

  it("applies optimistic feedback update and rolls back on API error", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url, init) => {
      const u = String(url);
      if (u.includes("/results")) {
        return Promise.resolve(
          jsonResponse({
            job_id: 42,
            total: 1,
            offset: 0,
            limit: 10,
            results: [
              {
                candidate_id: "CAND_001",
                rank: 1,
                score: 0.95,
                bm25_score: 0.9,
                ranknet_score: 0.88,
                reasoning: "Staff ML Engineer",
                feature_breakdown: { github_activity_score: 0.92 },
              },
            ],
          })
        );
      }
      if (u.includes("/feedback") && init?.method === "POST") {
        return Promise.resolve(jsonResponse({ detail: "Server error saving feedback" }, 500));
      }
      return Promise.resolve(jsonResponse([]));
    });

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(<ResultsPanel client={client} job={SAMPLE_JOB} pageSize={10} />);

    const shortlistBtn = await screen.findByRole("button", { name: "Shortlist CAND_001" });
    expect(shortlistBtn).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(shortlistBtn);
    // Optimistically pressed immediately
    expect(shortlistBtn).toHaveAttribute("aria-pressed", "true");

    // Rolled back after 500 error
    await waitFor(() => {
      expect(shortlistBtn).toHaveAttribute("aria-pressed", "false");
    });
    expect(screen.getByRole("alert")).toHaveTextContent("Server error saving feedback");
  });
});
