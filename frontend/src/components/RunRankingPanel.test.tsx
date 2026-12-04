import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import { RunRankingPanel } from "./RunRankingPanel";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("RunRankingPanel", () => {
  it("starts a ranking job and renders a safe failed state when the job fails", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ job_id: 77, status: "queued" }, 202))
      .mockResolvedValueOnce(
        jsonResponse({
          id: 77,
          jd_id: 1,
          pool_id: 2,
          mode: "ranknet",
          bm25_weight: 0.6,
          top_n: 20,
          status: "failed",
          progress: 30,
          error_message: "Ranking job failed due to an internal processing error.",
          created_at: "2026-01-01T00:00:00Z",
        })
      );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(
      <RunRankingPanel
        client={client}
        selectedPool={{
          id: 2,
          name: "Demo Pool",
          source_filename: "d.jsonl",
          candidate_count: 200,
          created_at: "2026-01-01T00:00:00Z",
        }}
        selectedJd={{
          id: 1,
          slug: "ml",
          title: "ML Engineer",
          jd_text: "Build ML systems.",
          config_json: {},
          created_at: "2026-01-01T00:00:00Z",
        }}
      />
    );

    fireEvent.click(screen.getByRole("button", { name: "Start ranking" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(
      "Ranking job #77 failed: Ranking job failed due to an internal processing error."
    );
  });
});
