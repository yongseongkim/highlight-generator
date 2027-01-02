# Frontend Agent Guide

Keep this file concise and English. User-facing docs live in `frontend/README.md`.

## Commands

- Install: `npm install --prefix frontend`
- Typecheck: `npm --prefix frontend run typecheck`
- Tests: `npm --prefix frontend test`
- Production static build (`frontend/dist/`): `npm --prefix frontend run build`
- Dev server (proxies `/api` and `/auth` to `127.0.0.1:8000`): `npm --prefix frontend run dev`

## Code map

Vite + React + TypeScript static SPA served Same-Origin by `backend/` (no separate SSR/Node pod).

| Files under `frontend/src/` | Responsibility |
| --- | --- |
| `App.tsx`, `styles.css` | Session gate (`/api/me`, `/auth/login`), topbar worker status, adaptive polling |
| `api.ts`, `types.ts` | Same-Origin fetch client, `XMLHttpRequest` progress `PUT` upload, API types |
| `courtGeometry.ts`, `courtGeometry.test.ts` | Client-side convex 4-pt court (>= 0.5% area) + net (>= 5% length) validation, YouTube ID parser |
| `candidateSelection.ts`, `candidateSelection.test.ts` | Candidate clip presets, target-duration greedy re-selection, continuous playback queue, boundary badge metadata, hidden-item filtering, and duration summary helpers |
| `workerTargets.ts`, `workerTargets.test.ts` | Worker target option resolution (omits remote/`auto` choices in local-only mode) |
| `components/BrandMark.tsx` | Borderless inline vector brand symbol (transparent `public/favicon.svg`, `favicon.ico`, `icon-512-transparent.png`; white-background app icons `apple-touch-icon.png`, `icon-192.png`, `icon-512.png`, `site.webmanifest`) |
| `components/CourtCanvas.tsx` | Pointer-draggable 4-corner court + 2-point ground net Canvas over preview/thumbnail/local image |
| `components/NewJobWizard.tsx` | 2-step upload/YouTube wizard, worker target picker (`auto`/`windows`/`gcp`/`tencent`/`local`), duration-proportional clip defaults |
| `components/CandidatePicker.tsx` | Unified segment continuous player, match timeline markers, scroll-triggered floating PiP, target-duration budgeting, thumbnail cards with `ESTIMATED`/`VERIFIED` badges, persisted hide/label corrections (`PATCH /api/jobs/{id}/candidates`), and custom reel builder (`POST /api/jobs/{id}/reel`) |
| `components/JobList.tsx` | Status pills, fallback attempt trace, court resume action, recommended/custom reels, expandable candidate picker, Drive/clip/poses links |

## Invariants

- **Static Same-Origin build only**: do not introduce SSR or a separate frontend pod;
  keep `frontend/dist/` consumable by `backend/app/main.py` and `backend/Dockerfile`.
- **Mirror court geometry rules**: keep `src/courtGeometry.ts` thresholds identical
  to `worker/highlight/court.py` and `worker/packaging.py` (convex 4-pt quad in
  `[0, 1]`, area >= `0.005`, optional net length >= `0.05`).
- **Upload `PUT` parity**: never branch upload code on `local` vs `oci`; always `PUT`
  to the backend-supplied `upload.url`, enabling `withCredentials` only for Same-Origin URLs.
- **No secrets in browser**: rely exclusively on `HttpOnly` session cookies from `backend/`;
  never store OAuth tokens, PAR keys, or worker tokens in `localStorage`.
