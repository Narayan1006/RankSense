# RankSense Frontend (`/frontend`)

React + TypeScript + Vite UI built against [../docs/API_CONTRACT.md](../docs/API_CONTRACT.md).

## Environment & CORS Setup
1. Copy the env template:
   ```bash
   cp .env.example .env
   ```
2. Ensure `VITE_API_BASE_URL` matches the FastAPI server URL (default `http://localhost:8000`).
3. Ensure the backend `CORS_ORIGINS` includes the Vite dev origin (`http://localhost:5173`).

## Token Storage Tradeoff & `HttpOnly` Cookie Path
- **Chosen approach:** Access and refresh JWTs are held **in memory** inside `RankSenseClient` (never written to `localStorage` or `sessionStorage`).
- **Tradeoff:** Storing tokens in memory prevents XSS scripts from reading persisted tokens out of `localStorage`, at the cost of requiring the user to sign in again after a full browser page refresh.
- **What an `HttpOnly` refresh cookie would change on the backend:**
  1. `POST /auth/login` and `POST /auth/refresh` would set `Set-Cookie: refresh_token=<jwt>; HttpOnly; Secure; SameSite=Lax; Path=/auth/refresh` instead of returning `refresh_token` in the JSON body.
  2. `POST /auth/refresh` would read the refresh token from `Request.cookies` and require CSRF protection (such as a custom `X-Requested-With` header or double-submit CSRF token) alongside restrictive `CORS_ORIGINS` with `allow_credentials=True`.
  3. A `POST /auth/logout` endpoint would be added to clear the `HttpOnly` cookie on sign-out.

## Dependencies Added
**Dependencies:**
- `react` — Core UI component library.
- `react-dom` — Browser DOM renderer for React.

**DevDependencies:**
- `@testing-library/jest-dom` — Accessible DOM assertions (`toBeInTheDocument`, `toHaveAttribute`) for Vitest.
- `@testing-library/react` — Component rendering and user-event testing utilities.
- `@types/react` — TypeScript type definitions for React.
- `@types/react-dom` — TypeScript type definitions for ReactDOM.
- `@vitejs/plugin-react` — Official Vite plugin for React Fast Refresh and JSX transform.
- `eslint` — JavaScript/TypeScript linter for CI.
- `jsdom` — Browser-like DOM environment for running Vitest unit tests in Node.
- `typescript` — Static typechecking (`tsc --noEmit`).
- `typescript-eslint` — TypeScript parser and recommended lint rules for ESLint 9.
- `vite` — Fast dev server and production bundler.
- `vitest` — Native Vite unit test runner.
