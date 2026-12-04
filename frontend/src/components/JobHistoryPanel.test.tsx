import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import { JobHistoryPanel } from "./JobHistoryPanel";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("JobHistoryPanel", () => {
  it("renders empty state when user has no jobs", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValueOnce(jsonResponse([]));
    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(<JobHistoryPanel client={client} onSelectJob={vi.fn()} />);

    expect(await screen.findByText(/No ranking jobs yet/i)).toBeInTheDocument();
  });

  it("renders succeeded and failed jobs and lets user open succeeded results", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValueOnce(
      jsonResponse([
        {
          id: 11,
          jd_id: 1,
          pool_id: 2,
          mode: "ranknet",
          bm25_weight: 0.6,
          top_n: 20,
          status: "succeeded",
          progress: 100,
          bm25_seconds: 0.01,
          stage2_seconds: 0.02,
          created_at: "2026-01-01T00:00:00Z",
        },
        {
          id: 10,
          jd_id: 1,
          pool_id: 2,
          mode: "heuristic_composite",
          bm25_weight: 0.6,
          top_n: 20,
          status: "failed",
          progress: 30,
          error_message: "Job interrupted by server restart.",
          created_at: "2026-01-01T00:00:00Z",
        },
      ])
    );

    const onSelectJob = vi.fn();
    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(<JobHistoryPanel client={client} onSelectJob={onSelectJob} />);

    expect(await screen.findByText("Job #11")).toBeInTheDocument();
    expect(screen.getByText("Job interrupted by server restart.")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "View results" }));
    expect(onSelectJob).toHaveBeenCalledWith(expect.objectContaining({ id: 11 }));
  });
});
