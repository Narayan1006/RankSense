import { useEffect, useState } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { JobStatusOut } from "../api/types";

export interface UseJobPollingOptions {
  client: RankSenseClient;
  jobId: number | null;
  initialDelayMs?: number;
  maxDelayMs?: number;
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

    setPolling(true);
    setPollError(null);

    async function pollOnce() {
      if (cancelled || jobId === null) {
        return;
      }
      try {
        const current = await client.getJob(jobId);
        if (cancelled) {
          return;
        }
        setJob(current);

        if (current.status === "succeeded" || current.status === "failed") {
          setPolling(false);
          if (current.status === "succeeded") {
            onSucceeded?.(current);
          }
          return;
        }

        const nextDelay = delay;
        delay = Math.min(maxDelayMs, delay * 2);
        timerId = window.setTimeout(() => {
          void pollOnce();
        }, nextDelay);
      } catch (err) {
        if (cancelled) {
          return;
        }
        setPolling(false);
        setPollError(err instanceof ApiError ? err.detail : "Failed to poll ranking job status.");
      }
    }

    void pollOnce();

    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [client, jobId, initialDelayMs, maxDelayMs, onSucceeded]);

  return { job, polling, pollError };
}
