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
  it("renders empty states and reads upload limits from GET /config", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url) => {
      const u = String(url);
      if (u.endsWith("/config")) {
        return Promise.resolve(jsonResponse({ max_upload_bytes: 5242880, max_upload_lines: 25000 }));
      }
      return Promise.resolve(jsonResponse([]));
    });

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
    expect(await screen.findByText(/max 5 MB · max 25,000 lines/i)).toBeInTheDocument();
  });

  it("renders error state with retry button and recovers on retry", async () => {
    let poolCalls = 0;
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url) => {
      const u = String(url);
      if (u.endsWith("/pools")) {
        poolCalls += 1;
        if (poolCalls === 1) {
          return Promise.resolve(jsonResponse({ detail: "Database unavailable" }, 503));
        }
        return Promise.resolve(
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
      }
      if (u.endsWith("/config")) {
        return Promise.resolve(jsonResponse({ max_upload_bytes: 10485760, max_upload_lines: 100000 }));
      }
      return Promise.resolve(jsonResponse([]));
    });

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

  it("supports in-page delete pool confirmation and editing a JD", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url, init) => {
      const u = String(url);
      if (u.endsWith("/pools")) {
        return Promise.resolve(
          jsonResponse([
            {
              id: 10,
              name: "Pool A",
              source_filename: "a.jsonl",
              candidate_count: 50,
              index_cache_path: "cache/p10.npz",
              created_at: "2026-01-01T00:00:00Z",
            },
          ])
        );
      }
      if (u.endsWith("/jds")) {
        return Promise.resolve(
          jsonResponse([
            {
              id: 20,
              slug: "backend-sr",
              title: "Backend Engineer",
              jd_text: "Build distributed APIs in Python and PostgreSQL.",
              config_json: { bm25_weight: 0.6, yoe_min: 4, yoe_max: 9, yoe_peak: 7 },
              created_at: "2026-01-01T00:00:00Z",
            },
          ])
        );
      }
      if (u.endsWith("/pools/10") && init?.method === "DELETE") {
        return Promise.resolve(new Response(null, { status: 204 }));
      }
      if (u.endsWith("/jds/20") && init?.method === "PATCH") {
        return Promise.resolve(
          jsonResponse({
            id: 20,
            slug: "backend-sr",
            title: "Staff Backend Engineer",
            jd_text: "Build distributed APIs in Python and PostgreSQL.",
            config_json: {
              bm25_weight: 0.6,
              yoe_min: 4,
              yoe_max: 9,
              yoe_peak: 7,
              role_signals: ["backend engineer"],
              penalty_firms: ["tcs"],
            },
            created_at: "2026-01-01T00:00:00Z",
          })
        );
      }
      return Promise.resolve(jsonResponse({ max_upload_bytes: 10485760, max_upload_lines: 100000 }));
    });

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    render(
      <WorkspacePanel
        client={client}
        selectedPoolId={10}
        selectedJdId={20}
        onSelectPool={vi.fn()}
        onSelectJd={vi.fn()}
      />
    );

    expect(await screen.findByText("Pool A")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Delete Pool A" }));
    expect(screen.getByText(/Remove this pool and its cached index/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));

    await waitFor(() => {
      expect(screen.queryByText("Pool A")).not.toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Edit Backend Engineer" }));
    fireEvent.change(screen.getByLabelText("Role title"), {
      target: { value: "Staff Backend Engineer" },
    });
    fireEvent.change(screen.getByLabelText(/Role signals/i), {
      target: { value: "backend engineer" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Update job description" }));

    expect(await screen.findByText("Staff Backend Engineer")).toBeInTheDocument();
  });

  it("validates file extension client-side before upload and surfaces 400 line errors", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url) => {
      const u = String(url);
      if (u.endsWith("/config")) {
        return Promise.resolve(jsonResponse({ max_upload_bytes: 10485760, max_upload_lines: 100000 }));
      }
      if (u.endsWith("/pools/upload")) {
        return Promise.resolve(
          jsonResponse({ detail: "Invalid record at line 3: missing string 'candidate_id'" }, 400)
        );
      }
      return Promise.resolve(jsonResponse([]));
    });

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
