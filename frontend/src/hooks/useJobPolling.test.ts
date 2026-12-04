import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import { useJobPolling } from "./useJobPolling";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("useJobPolling", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("polls with exponential backoff until succeeded", async () => {
    vi.useFakeTimers();
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ id: 5, status: "queued", progress: 0 }))
      .mockResolvedValueOnce(jsonResponse({ id: 5, status: "running", progress: 55 }))
      .mockResolvedValueOnce(jsonResponse({ id: 5, status: "succeeded", progress: 100 }));

    const onSucceeded = vi.fn();
    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const { result } = renderHook(() =>
      useJobPolling({ client, jobId: 5, initialDelayMs: 500, maxDelayMs: 4000, onSucceeded })
    );

    await act(async () => {
      await Promise.resolve();
    });
    expect(result.current.job?.status).toBe("queued");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
    });
    expect(result.current.job?.status).toBe("running");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(999);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(result.current.job?.status).toBe("succeeded");
    expect(result.current.polling).toBe(false);
    expect(onSucceeded).toHaveBeenCalledTimes(1);
  });

  it("stops immediately on 404 without retrying", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ detail: "Ranking job not found" }, 404));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const { result } = renderHook(() => useJobPolling({ client, jobId: 404 }));

    await act(async () => {
      await Promise.resolve();
    });
    expect(result.current.polling).toBe(false);
    expect(result.current.pollError).toBe("Ranking job not found.");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("retries transient network errors up to maxRetries then stops", async () => {
    vi.useFakeTimers();
    const fetchMock = vi.fn<typeof fetch>().mockRejectedValue(new Error("Network down"));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const { result } = renderHook(() =>
      useJobPolling({ client, jobId: 8, initialDelayMs: 100, maxDelayMs: 200, maxRetries: 2 })
    );

    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(100);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200);
    });

    expect(result.current.polling).toBe(false);
    expect(result.current.pollError).toContain("Network error");
    expect(fetchMock).toHaveBeenCalledTimes(3); // initial + 2 retries
  });

  it("stops with timeout message when maxDurationMs is exceeded", async () => {
    vi.useFakeTimers();
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({ id: 12, status: "running", progress: 20 }));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const { result } = renderHook(() =>
      useJobPolling({
        client,
        jobId: 12,
        initialDelayMs: 500,
        maxDelayMs: 500,
        maxDurationMs: 1000,
      })
    );

    await act(async () => {
      await Promise.resolve();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(500);
    });

    expect(result.current.polling).toBe(false);
    expect(result.current.pollError).toContain("Polling timed out");
  });

  it("cancels pending timeout on unmount", async () => {
    vi.useFakeTimers();
    const clearSpy = vi.spyOn(window, "clearTimeout");
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse({ id: 9, status: "running", progress: 30 }));

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    client.setTokens({ access_token: "acc", refresh_token: "ref", token_type: "bearer" });

    const { unmount } = renderHook(() =>
      useJobPolling({ client, jobId: 9, initialDelayMs: 500, maxDelayMs: 4000 })
    );

    await act(async () => {
      await Promise.resolve();
    });
    unmount();
    expect(clearSpy).toHaveBeenCalled();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    clearSpy.mockRestore();
  });
});
