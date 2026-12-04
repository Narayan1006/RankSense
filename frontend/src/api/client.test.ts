import { describe, expect, it, vi } from "vitest";
import { ApiError, RankSenseClient } from "./client";

function jsonResponse(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

describe("RankSenseClient", () => {
  it("stores tokens in memory on login and attaches Bearer header", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(
        jsonResponse({ access_token: "acc-1", refresh_token: "ref-1", token_type: "bearer" })
      )
      .mockResolvedValueOnce(
        jsonResponse({
          id: 1,
          email: "rec@example.com",
          role: "recruiter",
          is_active: true,
          created_at: "2026-01-01T00:00:00Z",
        })
      );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    await client.login({ email: "rec@example.com", password: "secret" });
    expect(client.hasSession()).toBe(true);

    const user = await client.me();
    expect(user.email).toBe("rec@example.com");

    const secondInit = fetchMock.mock.calls[1]?.[1];
    const hdrs = new Headers(secondInit?.headers);
    expect(hdrs.get("Authorization")).toBe("Bearer acc-1");
  });

  it("refreshes on 401 and retries original request once", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ detail: "Token has expired" }, 401))
      .mockResolvedValueOnce(
        jsonResponse({ access_token: "acc-2", refresh_token: "ref-2", token_type: "bearer" })
      )
      .mockResolvedValueOnce(jsonResponse([{ id: 1, title: "ML Eng" }]));

    const onUnauthorized = vi.fn();
    const client = new RankSenseClient({
      baseUrl: "http://api.test",
      fetchImpl: fetchMock,
      onUnauthorized,
    });
    client.setTokens({ access_token: "acc-old", refresh_token: "ref-1", token_type: "bearer" });

    const jds = await client.listJDs();
    expect(jds).toHaveLength(1);
    expect(onUnauthorized).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(3);

    const retryHdrs = new Headers(fetchMock.mock.calls[2]?.[1]?.headers);
    expect(retryHdrs.get("Authorization")).toBe("Bearer acc-2");
  });

  it("clears session and invokes onUnauthorized when refresh fails", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ detail: "Expired" }, 401))
      .mockResolvedValueOnce(jsonResponse({ detail: "Invalid refresh" }, 401));

    const onUnauthorized = vi.fn();
    const client = new RankSenseClient({
      baseUrl: "http://api.test",
      fetchImpl: fetchMock,
      onUnauthorized,
    });
    client.setTokens({ access_token: "acc-old", refresh_token: "ref-bad", token_type: "bearer" });

    await expect(client.listPools()).rejects.toBeInstanceOf(ApiError);
    expect(client.hasSession()).toBe(false);
    expect(onUnauthorized).toHaveBeenCalledTimes(1);
  });

  it("parses 429 Retry-After and 422 validation errors", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(
        jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "42" })
      )
      .mockResolvedValueOnce(
        jsonResponse({ detail: "Validation error", errors: [{ loc: ["email"] }] }, 422)
      );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });

    try {
      await client.login({ email: "a@b.com", password: "x" });
      expect.unreachable();
    } catch (err) {
      expect(err).toBeInstanceOf(ApiError);
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(429);
      expect(apiErr.retryAfter).toBe(42);
    }

    try {
      await client.register({ email: "bad", password: "x" });
      expect.unreachable();
    } catch (err) {
      const apiErr = err as ApiError;
      expect(apiErr.status).toBe(422);
      expect(apiErr.errors).toHaveLength(1);
    }
  });

  it("supports FormData pool upload, 202 rank enqueue, feedback upsert, and CSV export", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(
        jsonResponse({ id: 7, name: "Demo", source_filename: "x.jsonl", candidate_count: 2 }, 201)
      )
      .mockResolvedValueOnce(jsonResponse({ job_id: 99, status: "queued" }, 202))
      .mockResolvedValueOnce(
        jsonResponse({ id: 1, job_id: 99, jd_id: 1, candidate_id: "C1", user_id: 1, label: "shortlisted" })
      )
      .mockResolvedValueOnce(new Response("rank,candidate_id\n1,C1\n", { status: 200 }));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const file = new File(['{"candidate_id":"C1"}\n'], "demo.jsonl", { type: "application/jsonl" });
    const pool = await client.uploadPool("Demo", file);
    expect(pool.id).toBe(7);

    const accepted = await client.enqueueRankJob({ jd_id: 1, pool_id: 7, mode: "ranknet" });
    expect(accepted.job_id).toBe(99);

    const fb = await client.upsertFeedback(99, { candidate_id: "C1", label: "shortlisted" });
    expect(fb.label).toBe("shortlisted");

    const csv = await client.exportJobResultsCsv(99);
    expect(csv).toContain("rank,candidate_id");
  });
});
