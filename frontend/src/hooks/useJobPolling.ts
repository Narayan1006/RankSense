import { useEffect, useState } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { JobStatusOut } from "../api/types";

export interface UseJobPollingOptions {
  client: RankSenseClient;
  jobId: number | null;
  initialDelayMs?: number;
  maxDelayMs?: number;
  maxRetries?: number;
  maxDurationMs?: number;
  onSucceeded?: (job: JobStatusOut) => void;
}

export interface UseJobPollingResult {
  job: JobStatusOut | null;
  polling: boolean;
  pollError: string | null;
}

export function useJobPolling({
  client,
  jobId,
  initialDelayMs = 500,
  maxDelayMs = 5000,
  maxRetries = 3,
  maxDurationMs = 60_000,
  onSucceeded,
}: UseJobPollingOptions): UseJobPollingResult {
  const [job, setJob] = useState<JobStatusOut | null>(null);
  const [polling, setPolling] = useState(false);
  const [pollError, setPollError] = useState<string | null>(null);

  useEffect(() => {
    if (jobId === null) {
      setJob(null);
      setPolling(false);
      setPollError(null);
      return;
    }

    let cancelled = false;
    let timerId: number | undefined;
    let delay = initialDelayMs;
    let consecutiveErrors = 0;
    const startedAtMs = Date.now();

    setPolling(true);
    setPollError(null);

    function scheduleNext() {
      const nextDelay = delay;
      delay = Math.min(maxDelayMs, delay * 2);
      timerId = window.setTimeout(() => {
        void pollOnce();
      }, nextDelay);
    }

    async function pollOnce() {
      if (cancelled || jobId === null) {
        return;
      }
      if (Date.now() - startedAtMs >= maxDurationMs) {
        setPolling(false);
        setPollError("Polling timed out. Check Job History for updates.");
        return;
      }

      try {
        const current = await client.getJob(jobId);
        if (cancelled) {
          return;
        }
        consecutiveErrors = 0;
        setJob(current);

        if (current.status === "succeeded" || current.status === "failed") {
          setPolling(false);
          if (current.status === "succeeded") {
            onSucceeded?.(current);
          }
          return;
        }

        scheduleNext();
      } catch (err) {
        if (cancelled) {
          return;
        }
        if (err instanceof ApiError && (err.status === 404 || err.status === 401 || err.status === 403)) {
          setPolling(false);
          setPollError(err.status === 404 ? "Ranking job not found." : err.detail);
          return;
        }
        consecutiveErrors += 1;
        if (consecutiveErrors > maxRetries) {
          setPolling(false);
          setPollError(
            err instanceof ApiError
              ? err.detail
              : "Network error while polling job status. Please retry."
          );
          return;
        }
        scheduleNext();
      }
    }

    void pollOnce();

    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [client, jobId, initialDelayMs, maxDelayMs, maxRetries, maxDurationMs, onSucceeded]);

  return { job, polling, pollError };
}
