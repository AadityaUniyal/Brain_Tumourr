# Sulcus web (`web/`)

Frontend for the Sulcus brain-tumour MRI research prototype. **Research use only, not for clinical use.**
It talks only to the v2 API described in [`../docs/API_V2_CONTRACT.md`](../docs/API_V2_CONTRACT.md).

Stack: Vite, React 19, TypeScript (strict), react-router, Niivue (3D viewer, lazy-loaded), Vitest +
Testing Library. No UI kit, no CSS framework, no chart library: styles are `src/styles/tokens.css` (CSS variables,
light/dark) and `src/styles/app.css`; charts are hand-written SVG.

## Requirements

Node 22+, npm 11+.

```bash
cd web
npm ci
```

## Run

### Mock mode (no backend needed)

```bash
npm run dev:mock        # http://localhost:5173
```

`--mode mock` loads `.env.mock` (`VITE_MOCK=1`), which installs a small in-browser fetch shim
(`src/mock/install.ts`) that answers `/api/v2/*` from fixtures (`src/mock/fixtures.ts`). Everything served this way
is labelled **MOCK** in the UI (banner, tags, IDs).

- Evidence numbers in the fixture are copied from `reports/metrics/benchmark_results.json`,
  `leakage_audit_comparison.json` and `selective_risk_coverage_calibration.json`.
- The 3D case `MOCK-SYNTH-001` is a synthetic 32³ phantom (sphere lesion in an ellipsoid "head"), not patient
  data. Regenerate it with `npm run gen:mock-nifti` (writes `src/mock/assets/*.nii.gz` and `thumb.png`).
- Slice analysis in mock mode returns fixed responses chosen by file name (glioma/pituitary samples are accepted,
  the meningioma sample abstains on a 2-class conformal set, the corrupted sample abstains as out of distribution,
  other uploads get a fixed abstained response). Masks and CAMs are drawn synthetically.
- Mock sign-in: guest always works; attending accepts any name and an access code of 4+ characters except
  `0000` (which returns 401); 5 failures in a row return 429. These are mock-only rules.
- The purple "Scenario controls" bar switches the 3D model status (`not_trained`/`active`), an empty or one-case
  library, and `pipeline_3d` null or mock rows, so every UI state can be checked.

Mock code is loaded with a dynamic import behind `import.meta.env.VITE_MOCK`, so it is not part of a normal build.

### Against the real API

```bash
# terminal 1, repo root
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
# terminal 2
cd web && npm run dev   # proxies /api and /health to http://127.0.0.1:8000
```

## Build

```bash
npm run build           # tsc -b && vite build -> web/dist
```

`dist/` is a static site meant to be served by FastAPI at `/`. Asset URLs are relative (`base: './'`) and
`index.html` sets `<base href="/">` so deep links such as `/cases/ABC` still load assets from the root. The server
must return `index.html` for unknown non-API paths (SPA fallback) so client routes work on reload. If the app is
ever mounted under a sub-path, change the `<base href>` accordingly.

## Test

```bash
npm run typecheck
npm test -- --run
```

Tests cover: API client error mapping and auth header handling; the sign-in flow (attending, guest, 401/403/429);
accepted vs abstained slice results; Evidence with `pipeline_3d` null and present; Case library empty and error
states; 3D upload gating.

## Layout

```
src/
  api/        types.ts (contract types), client.ts (fetch, auth header, errors), session.ts (sessionStorage)
  auth/       AuthContext (sign-in/out, token expiry)
  components/ Layout, SignInDialog, SliceCanvas/SliceResult, NiivueViewer, Charts (survival, confusion, bars)
  pages/      Home, Slice, Cases, CaseViewer (lazy, Niivue), Evidence, Upload, Admin, NotFound
  mock/       fetch shim, fixtures, synthetic NIfTI assets (mock mode only)
  styles/     tokens.css, app.css
scripts/gen-mock-nifti.mjs
```

## Notes and assumptions

- The session token is stored in `sessionStorage` only, cleared on 401 and when it expires. Credentials are never
  prefilled or stored.
- `pipeline_3d` shape is not fixed by the contract yet; the UI expects `{ "tasks": { "<task>": [rows] } }` with rows
  `{model, metric, value, ci_low, ci_high, split}` and also accepts a bare `{ "<task>": [rows] }`.
- `mask_png` is treated as a binary mask (bright = tumour); `cam_png` may be colour or grayscale (grayscale is
  colour-mapped in the browser).
- `index.html` contains a tiny inline script that applies the saved theme before first paint; a strict CSP without
  `'unsafe-inline'` would block it (harmless: the theme is still applied after load).
