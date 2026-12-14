# Sulcus product plan

Sulcus is a research prototype, not a medical device. The plan below makes it a web app that someone could actually
use on their own scans, without that use ever creating a privacy problem, and keeps every claim measurable.

## Who it is for

| Person | What they want in the first minute | What they must never get |
|---|---|---|
| Engineer or recruiter evaluating the work | See the model work on a real scan, then see the evidence | A demo that only works on curated samples |
| ML student or researcher | Run it on their own slices, compare, export the result | Numbers they cannot trace to a test set |
| Clinician, curious | An honest answer, including "I don't know" | Anything that reads as a diagnosis |

Patients are not a target user. The app says so, and it never asks for identity.

## What is wrong with the current architecture

1. **Every scan is uploaded.** The model runs only on the server, so the privacy promise is "we don't store it",
   which a user has to take on trust.
2. **One region, scale to zero.** Users far from Southeast Asia, or the first user after a quiet spell, wait for
   the server before anything happens.
3. **Pages, not a workspace.** Each analysis is thrown away on navigation. There is no history, no comparison, no
   export: nothing a person would come back to.

## Target architecture: local first

```
Browser (installable app)
  ├─ App shell + service worker  (cached: works offline after first visit)
  ├─ On-device engine            onnxruntime-web, int8 model, WASM (WebGPU later)
  │    decode → normalise → model → calibration → conformal set → OOD → mask → RANO → Grad-CAM
  ├─ Workspace (IndexedDB)       history, notes, comparisons; stays on the device
  └─ Report export               printable report, mask and overlay PNGs
Server (Azure Container Apps)
  ├─ Static app + model files     long-lived cache headers
  ├─ Evidence + explorer API      public test-set data only
  └─ Server analysis (fallback)   DICOM / NIfTI / MAT, or a device that cannot run the model;
                                  processed in memory, never stored, only label + decision audited
```

The privacy claim becomes checkable: in on-device mode the network tab shows no request carrying the image.

## Plan, in order

| # | Piece | Done when | Measure | Status |
|---|---|---|---|---|
| 1 | Int8 browser model + parity report | Quantised model agrees with the fp32 server on the 474 test slices | Label / decision / set agreement, test metrics both ways, size | Done (2026-12-14): [on_device_int8.json](../reports/metrics/on_device_int8.json); measured on the deployed file: same label 98.9%, same decision 96.4%, 22.6 MB |
| 2 | On-device engine in TypeScript | Same output shape as the server, unit-tested against server outputs | Max prob difference, mask agreement on samples | Done: [web/src/engine/](../web/src/engine/), parity tests on two test slices and four resize cases |
| 3 | Privacy-first Slice analysis | PNG/JPG run on device by default; other formats ask before uploading | Zero image bytes sent in on-device mode | Done: no POST requests in on-device mode (checked in Chromium with Playwright) |
| 4 | Workspace | Every analysis saved on the device; reopen, compare, delete all | Works offline; one-click "erase everything" | Done except comparison: history, notes, delete, erase everything, can be switched off |
| 5 | Report export | One printable page per analysis with the decision, its reasons and limits | Prints cleanly on A4 and Letter | Done: one page on A4 and on Letter (checked as Chromium PDF output only) |
| 6 | Server hardening | Security headers, per-IP rate limit on analysis, no image data in logs | Header check passes; burst of requests gets 429 | Done: [test_security.py](../tests/test_security.py) |
| 7 | Landing story | A privacy chapter: where the scan goes, live; real product footage | Time to first result from landing | Privacy chapter and footage done: a 44 s walkthrough recorded from the site by [record_product_video.py](../scripts/record_product_video.py), 0 files uploaded during the recording, with a transcript that seeks the video. VP9 WebM only: a browser that cannot play it gets the poster and transcript. Time to first result not measured |
| 8 | Later | WebGPU, in-browser DICOM with tag stripping, multi-slice volumes | Latency on a mid-range phone | Not started |

## What will not be claimed

- No clinical use, no compliance certifications (HIPAA, GDPR, CE). The app is built so it does not need to hold
  personal data, which is the honest version of "secure".
- On-device results are compared with the server on the test set and the difference is published, not hidden.
