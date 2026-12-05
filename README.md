# Sulcus: Brain Tumour MRI Research Prototype

**Research prototype. Not a medical device. Not for clinical use.**

Sulcus segments and classifies brain tumours (meningioma, glioma, pituitary) on single 2D T1-contrast MRI
slices, evaluates with strict patient-level splits, and abstains when it is unsure or the input looks unfamiliar.
It is being rebuilt into a patient-matched 3D glioma pipeline; see [docs/REBUILD_PLAN.md](docs/REBUILD_PLAN.md).

> **Withdrawn (2026-12-05): IDH / 1p/19q / survival ("virtual biopsy", DeepSurv).**
> Earlier versions of this README reported C-index 0.819, IDH AUROC 0.918 and 1p/19q AUROC 0.750 on 810 TCGA
> patients. Those numbers are invalid: the imaging features were taken from *different* patients (Figshare) and
> randomly attached to the TCGA labels, and the GBM cohort label (which determined part of the target) was an
> input. The endpoint now returns `410 Gone`. Details: [reports/metrics/withdrawn/README.md](reports/metrics/withdrawn/README.md).

---

## What works today

| Component | What it does | Evidence |
|---|---|---|
| Patient-level splitting | 5-fold `StratifiedGroupKFold` by patient; a naive slice split would leak 179 of 181 test patients into training | [leakage_audit_comparison.json](reports/metrics/leakage_audit_comparison.json) |
| DualHead network | ResNet-34 encoder + attention-gated U-Net decoder; classification + tumour mask from one 128×128 slice | [dual_head_net.py](src/models/dual_head_net.py) |
| Safety layer | Temperature calibration, energy-based OOD check, split conformal sets, selective prediction | [src/inference/](src/inference/) |
| Robustness tests | Simulated bias field, Rician noise and motion artefacts | [physics_robustness_results.json](reports/metrics/physics_robustness_results.json) |
| Serving | FastAPI + static frontend, async job queue, PDF report, DICOM PHI scrubber | [api/](api/) |

### Results: 2D slice classifier

Held-out test set: **474 slices from 35 patients** never seen in training (Figshare, Cheng et al.).

| Metric | Value |
|---|---|
| Accuracy | 88.2% (95% CI 81.0–93.7%) |
| Balanced accuracy | 86.9% (78.1–93.3%) |
| Macro F1 | 0.873 |
| Macro AUROC | 0.978 |
| Expected calibration error (15-bin, uncalibrated) | 0.039 |
| Segmentation Dice (mean) | 0.528 (0.455–0.592) |

Per class (recall): glioma 91.7%, pituitary 92.9%, meningioma 76.1% (meningioma ↔ glioma is the main confusion).
Source: [benchmark_results.json](reports/metrics/benchmark_results.json).

**Calibrated uncertainty (fitted on validation only).** Temperature (T = 0.78), the conformal threshold, the
energy OOD threshold and the confidence threshold were all fitted on validation fold 0 (488 slices, 40 patients),
then measured once on the test split, with patient-level bootstrap 95% CIs
([slice_calibration.json](reports/metrics/slice_calibration.json), [calibrate_slice_model.py](scripts/calibrate_slice_model.py)):

| On the test split | Target | Measured (95% CI) |
|---|---|---|
| Conformal set coverage | 95% | 91.6% (85.2–96.3%), mean set size 1.07 |
| Selective accuracy on accepted slices | 95% | 92.4% (86.2–96.7%) at 89.0% coverage |
| ECE after temperature scaling | — | 0.045 (0.025–0.103), 0.051 before |

Neither 95% target is met on test. The thresholds were not re-tuned on the test set to make them pass. The earlier
"98.9% selective accuracy" was tuned on the test set and is superseded
([reports/metrics/superseded/](reports/metrics/superseded/)). The CI gate enforces 90% regression floors, not 95%.

### Limitations (read before citing)

- 2D single slices from one sequence and one hospital; no external test set.
- Test set is 35 patients, so confidence intervals are wide (not yet reported).
- Segmentation Dice of 0.53 is low for this dataset.
- The meningioma / glioma / pituitary task is easier than real pre-operative questions (molecular status, grade).
- The "eloquent cortex resectability" values come from fixed 2D coordinates without registration and are not validated.

---

## Run locally

```bash
pip install -r requirements.txt
uvicorn api.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

```bash
curl -X POST "http://localhost:8000/api/v1/diagnose" -F "file=@frontend/samples/glioma_sample.png"
```

### Sign-in

- **Guest** sign-in is always available and is read-only.
- **Attending** sign-in (notes, deleting registry records, audit log) needs an access code. Set it on the server:
  `SULCUS_ATTENDING_ACCESS_CODE=<code>`. If unset, attending sign-in is disabled.
- Set `SULCUS_SESSION_SECRET` to a long random value in any deployment. If unset, a random secret is generated
  at start-up and sessions end when the server restarts. Sessions expire after 8 hours.

### Tests and regression gate

```bash
python -m pytest tests/ --ignore=tests/locustfile.py -q
python scripts/ci_regression_gate.py
```

---

## Deployment

Target: Azure Container Apps (scale to zero) with Azure Blob and Table Storage, in resource group
`rg-sulcus-clinical-ai`. Infrastructure: [infra/terraform/](infra/terraform/). The cost-saving deployment plan
(GHCR instead of ACR, log caps, budget alerts, built-in auth) is in [docs/REBUILD_PLAN.md](docs/REBUILD_PLAN.md).

Measured serving benchmarks ([onnx_benchmark.json](benchmarks/onnx_benchmark.json)): ONNX Runtime FP32 on CPU
22.4 ms p50 per slice vs PyTorch 35.7 ms. INT8 quantisation is 75% smaller but ~16× slower on this CPU and
distorts the mask, so it is not used.

## Documents

- [Rebuild plan](docs/REBUILD_PLAN.md)
- [Model card](docs/MODEL_CARD.md)
- [Validation notes](docs/CLINICAL_VALIDATION.md)
- [CLAIM checklist](docs/CLAIM_CHECKLIST.md)
- [API reference](docs/API_REFERENCE.md)
- [System architecture](docs/SYSTEM_ARCHITECTURE.md)
