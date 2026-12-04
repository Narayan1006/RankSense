import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import { WorkspacePanel } from "./WorkspacePanel";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("WorkspacePanel", () => {
  it("renders empty states when no pools or JDs exist", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(jsonResponse([]));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(
      <WorkspacePanel
        client={client}
        selectedPoolId={null}
        selectedJdId={null}
        onSelectPool={vi.fn()}
        onSelectJd={vi.fn()}
      />
    );

    expect(await screen.findByText(/No candidate pools yet/i)).toBeInTheDocument();
    expect(await screen.findByText(/No job descriptions yet/i)).toBeInTheDocument();
  });

  it("renders error state with retry button and recovers on retry", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ detail: "Database unavailable" }, 503))
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(
        jsonResponse([
          {
            id: 1,
            name: "Recovered Pool",
            source_filename: "p.jsonl",
            candidate_count: 200,
            index_cache_path: "cache/p1.npz",
            created_at: "2026-01-01T00:00:00Z",
          },
        ])
      );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(
      <WorkspacePanel
        client={client}
        selectedPoolId={null}
        selectedJdId={null}
        onSelectPool={vi.fn()}
        onSelectJd={vi.fn()}
      />
    );

    expect(await screen.findByText("Database unavailable")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry pools" }));

    expect(await screen.findByText("Recovered Pool")).toBeInTheDocument();
  });

  it("validates file extension and size client-side before upload and surfaces 400 line errors", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(jsonResponse([]))
      .mockResolvedValueOnce(
        jsonResponse({ detail: "Invalid record at line 3: missing string 'candidate_id'" }, 400)
      );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(
      <WorkspacePanel
        client={client}
        selectedPoolId={null}
        selectedJdId={null}
        onSelectPool={vi.fn()}
        onSelectJd={vi.fn()}
      />
    );

    await screen.findByText(/No candidate pools yet/i);

    fireEvent.change(screen.getByLabelText("Pool name"), { target: { value: "Bad Type Pool" } });
    const badExt = new File(["hello"], "notes.txt", { type: "text/plain" });
    fireEvent.change(screen.getByLabelText("JSONL file"), { target: { files: [badExt] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload pool" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Unsupported file type");
    expect(fetchMock).toHaveBeenCalledTimes(2); // initial GETs only

    // Valid extension, backend returns 400 per-record validation error
    const validExt = new File(['{"bad": true}\n'], "pool.jsonl", { type: "application/jsonl" });
    fireEvent.change(screen.getByLabelText("JSONL file"), { target: { files: [validExt] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload pool" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        "Invalid record at line 3: missing string 'candidate_id'"
      );
    });
  });
});
