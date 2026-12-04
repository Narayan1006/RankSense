import { useEffect, useState, type FormEvent } from "react";
import { ApiError, type RankSenseClient } from "../api/client";
import type { UserOut } from "../api/types";

export interface AuthScreenProps {
  client: RankSenseClient;
  onAuthenticated: (user: UserOut) => void;
  sessionNotice?: string | null;
}

type AuthMode = "login" | "register";

export function AuthScreen({ client, onAuthenticated, sessionNotice }: AuthScreenProps) {
  const [mode, setMode] = useState<AuthMode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cooldownSeconds, setCooldownSeconds] = useState(0);

  useEffect(() => {
    if (cooldownSeconds <= 0) {
      return;
    }
    const timerId = window.setInterval(() => {
      setCooldownSeconds((prev) => (prev <= 1 ? 0 : prev - 1));
    }, 1000);
    return () => {
      window.clearInterval(timerId);
    };
  }, [cooldownSeconds]);

  function switchMode(next: AuthMode) {
    setMode(next);
    setError(null);
  }

  function formatAuthError(err: unknown): string {
    if (err instanceof ApiError) {
      if (err.status === 429) {
        const seconds = err.retryAfter && err.retryAfter > 0 ? err.retryAfter : 60;
        setCooldownSeconds(seconds);
        return `Too many login attempts. Try again in ${seconds}s.`;
      }
      if (err.status === 422) {
        return "Please enter a valid email address and a password of at least 8 characters.";
      }
      return err.detail;
    }
    return "Unable to reach the RankSense server. Please try again.";
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);

    const trimmedEmail = email.trim();
    const submittedPassword = password;
    if (!trimmedEmail || !trimmedEmail.includes("@")) {
      setError("Please enter a valid email address.");
      return;
    }
    if (mode === "register" && submittedPassword.length < 8) {
      setError("Password must be at least 8 characters.");
      return;
    }
    if (!submittedPassword) {
      setError("Please enter your password.");
      return;
    }

    // Clear password from React state immediately on submit
    setPassword("");
    setLoading(true);
    try {
      if (mode === "register") {
        await client.register({ email: trimmedEmail, password: submittedPassword });
      }
      await client.login({ email: trimmedEmail, password: submittedPassword });
      const user = await client.me();
      onAuthenticated(user);
    } catch (err) {
      setError(formatAuthError(err));
    } finally {
      setLoading(false);
    }
  }

  const displayedError =
    cooldownSeconds > 0
      ? `Too many login attempts. Try again in ${cooldownSeconds}s.`
      : error;

  return (
    <main
      style={{
        minHeight: "100vh",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "32px 20px",
      }}
    >
      <div style={{ width: "100%", maxWidth: 460 }}>
        <header className="fade-up" style={{ marginBottom: 28, textAlign: "center" }}>
          <p
            style={{
              color: "var(--text-secondary)",
              fontSize: "0.8rem",
              letterSpacing: "0.1em",
              textTransform: "uppercase",
              margin: 0,
            }}
          >
            RankSense
          </p>
          <h1
            style={{
              fontSize: "2.35rem",
              fontWeight: 700,
              letterSpacing: "-0.025em",
              margin: "8px 0 8px",
            }}
          >
            Hiring with <span className="serif-accent">signal</span>.
          </h1>
          <p style={{ color: "var(--text-secondary)", margin: 0, fontSize: "0.95rem" }}>
            Two-stage candidate retrieval and behavioral ranking.
          </p>
        </header>

        <section className="surface-card-xl fade-up" aria-label="Authentication">
          <div style={{ display: "flex", justifyContent: "center", marginBottom: 24 }}>
            <div className="pill-tabs" role="tablist" aria-label="Authentication mode">
              <button
                type="button"
                role="tab"
                className="pill-tab"
                aria-selected={mode === "login"}
                onClick={() => switchMode("login")}
                disabled={loading}
              >
                Sign in
              </button>
              <button
                type="button"
                role="tab"
                className="pill-tab"
                aria-selected={mode === "register"}
                onClick={() => switchMode("register")}
                disabled={loading}
              >
                Create account
              </button>
            </div>
          </div>

          {sessionNotice && !displayedError && (
            <div className="alert-warn" role="status" style={{ marginBottom: 18 }}>
              {sessionNotice}
            </div>
          )}

          {displayedError && (
            <div id="auth-error" className="alert-error" role="alert" style={{ marginBottom: 18 }}>
              {displayedError}
            </div>
          )}

          <form onSubmit={handleSubmit} noValidate>
            <div style={{ marginBottom: 16 }}>
              <label htmlFor="auth-email" className="field-label">
                Work email
              </label>
              <input
                id="auth-email"
                name="email"
                type="email"
                className="field-input"
                autoComplete="email"
                placeholder="recruiter@company.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                disabled={loading}
                aria-invalid={Boolean(displayedError)}
                aria-describedby={displayedError ? "auth-error" : undefined}
                required
              />
            </div>

            <div style={{ marginBottom: 22 }}>
              <label htmlFor="auth-password" className="field-label">
                Password
              </label>
              <input
                id="auth-password"
                name="password"
                type="password"
                className="field-input"
                autoComplete={mode === "login" ? "current-password" : "new-password"}
                placeholder={mode === "register" ? "Minimum 8 characters" : "Enter your password"}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                disabled={loading}
                aria-invalid={Boolean(displayedError)}
                aria-describedby={displayedError ? "auth-error" : undefined}
                required
              />
            </div>

            <button
              type="submit"
              className="btn-primary"
              style={{ width: "100%" }}
              disabled={loading || cooldownSeconds > 0}
            >
              {loading
                ? mode === "login"
                  ? "Signing in..."
                  : "Creating account..."
                : cooldownSeconds > 0
                  ? `Wait ${cooldownSeconds}s`
                  : mode === "login"
                    ? "Sign in"
                    : "Create recruiter account"}
            </button>
          </form>
        </section>
      </div>
    </main>
  );
}
