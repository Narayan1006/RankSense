import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { RankSenseClient } from "../api/client";
import { AuthScreen } from "./AuthScreen";

function jsonResponse(body: unknown, status = 200, headers?: Record<string, string>): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...headers },
  });
}

describe("AuthScreen", () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it("renders login and register tabs without any role selection input", () => {
    const client = new RankSenseClient({ baseUrl: "http://api.test" });
    render(<AuthScreen client={client} onAuthenticated={vi.fn()} />);

    expect(screen.getByRole("tab", { name: "Sign in" })).toHaveAttribute("aria-selected", "true");
    fireEvent.click(screen.getByRole("tab", { name: "Create account" }));
    expect(screen.getByRole("tab", { name: "Create account" })).toHaveAttribute(
      "aria-selected",
      "true"
    );
    expect(screen.queryByLabelText(/role/i)).not.toBeInTheDocument();
  });

  it("shows loading state and calls onAuthenticated on login", async () => {
    let resolveLogin!: (res: Response) => void;
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveLogin = resolve;
          })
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

    const onAuth = vi.fn();
    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    render(<AuthScreen client={client} onAuthenticated={onAuth} />);

    fireEvent.change(screen.getByLabelText(/work email/i), {
      target: { value: "rec@example.com" },
    });
    fireEvent.change(screen.getByLabelText(/password/i), {
      target: { value: "StrongPass123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    expect(screen.getByRole("button", { name: "Signing in..." })).toBeDisabled();

    resolveLogin(
      jsonResponse({ access_token: "acc", refresh_token: "ref", token_type: "bearer" })
    );

    await waitFor(() => {
      expect(onAuth).toHaveBeenCalledWith(
        expect.objectContaining({ email: "rec@example.com", role: "recruiter" })
      );
    });
  });

  it("displays accessible rate-limit message with Retry-After on 429", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValueOnce(
      jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "45" })
    );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    render(<AuthScreen client={client} onAuthenticated={vi.fn()} />);

    fireEvent.change(screen.getByLabelText(/work email/i), {
      target: { value: "rec@example.com" },
    });
    fireEvent.change(screen.getByLabelText(/password/i), {
      target: { value: "wrong" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Too many login attempts. Try again in 45s.");
  });

  it("validates minimum password length on register before calling API", async () => {
    const fetchMock = vi.fn<typeof fetch>();
    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    render(<AuthScreen client={client} onAuthenticated={vi.fn()} />);

    fireEvent.click(screen.getByRole("tab", { name: "Create account" }));
    fireEvent.change(screen.getByLabelText(/work email/i), {
      target: { value: "new@example.com" },
    });
    fireEvent.change(screen.getByLabelText(/password/i), {
      target: { value: "short" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Create recruiter account" }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("at least 8 characters");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("clears 429 countdown timer on unmount and clears password input on submit", async () => {
    vi.useFakeTimers();
    const clearSpy = vi.spyOn(window, "clearInterval");
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValueOnce(
      jsonResponse({ detail: "Rate limit exceeded" }, 429, { "Retry-After": "10" })
    );

    const client = new RankSenseClient({ baseUrl: "http://api.test", fetchImpl: fetchMock });
    const { unmount } = render(<AuthScreen client={client} onAuthenticated={vi.fn()} />);

    const pwdInput = screen.getByLabelText(/password/i) as HTMLInputElement;
    fireEvent.change(screen.getByLabelText(/work email/i), {
      target: { value: "rec@example.com" },
    });
    fireEvent.change(pwdInput, {
      target: { value: "StrongPass123!" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));

    // Password cleared from input state immediately
    expect(pwdInput.value).toBe("");

    await act(async () => {
      await Promise.resolve();
    });
    expect(screen.getByRole("alert")).toHaveTextContent("Try again in 10s.");

    unmount();
    expect(clearSpy).toHaveBeenCalled();
    clearSpy.mockRestore();
  });
});
