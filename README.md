# Sulcus: Brain Tumour MRI Research Prototype

[![CI](https://github.com/AadityaUniyal/Brain_Tumourr/actions/workflows/ci.yml/badge.svg)](https://github.com/AadityaUniyal/Brain_Tumourr/actions/workflows/ci.yml)
[![Serving image](https://github.com/AadityaUniyal/Brain_Tumourr/actions/workflows/publish-image.yml/badge.svg)](https://github.com/AadityaUniyal/Brain_Tumourr/actions/workflows/publish-image.yml)

**Research prototype. Not a medical device. Not for clinical use.**

**Live demo:** [neurovision-elite-backend.onrender.com](https://neurovision-elite-backend.onrender.com) (free Render instance: it sleeps after
15 idle minutes, so the first visit after that has to wake it and can take about a minute).

**Status (2026-12-17):** the live site serves model v3 with calibration v3.1, and runs an int8 copy of it inside the
browser so PNG and JPEG scans are analysed without being uploaded. CI on `main` is green, and all 9 regression floors pass.
On images from other sources the model is much weaker (63% accuracy) and mostly declines to answer: see
[External test](#external-test-kaggle-images-after-removing-figshare-copies).

| Link | What it is |
|---|---|
| [Home](https://neurovision-elite-backend.onrender.com/) | Live PACS-style viewer on curated test slices, decision walkthrough, 474-slice contact sheet |
| [Slice analysis](https://neurovision-elite-backend.onrender.com/slice) | Analyse your own slice: PNG/JPEG run in your browser and are never uploaded; DICOM/NIfTI go to the server only after you agree. Or try the four samples |
| [History](https://neurovision-elite-backend.onrender.com/history) | Your past analyses, kept only in this browser: notes, printable report, overlay/mask/JSON export, erase everything |
| [Privacy & data](https://neurovision-elite-backend.onrender.com/privacy) | Exactly where a scan goes in each mode, and how to check it in the network tab |
| [Test-set explorer](https://neurovision-elite-backend.onrender.com/explorer) | Every held-out slice, scored and re-runnable on the server |
| [Evidence](https://neurovision-elite-backend.onrender.com/evidence) | Every metric with its CI, calibration, OOD evaluation, v2 → v3 → v3.1 history |
| [API docs (OpenAPI)](https://neurovision-elite-backend.onrender.com/docs) | Interactive FastAPI reference; [`/api/v2/evidence`](https://neurovision-elite-backend.onrender.com/api/v2/evidence) returns the metrics as JSON |
| [Health check](https://neurovision-elite-backend.onrender.com/health) | Liveness probe |
| [Serving image](https://github.com/AadityaUniyal/Brain_Tumourr/pkgs/container/sulcus-serving) | `ghcr.io/aadityauniyal/sulcus-serving:<commit>` |
| [Model card](docs/MODEL_CARD.md) | Intended use, data, metrics and limitations |

Sulcus reads a single 2D T1-contrast MRI slice. It classifies the tumour as meningioma, glioma or pituitary,
outlines it, and declines to answer when it is unsure or the input does not look like a training scan. Apart from
the [external test](#external-test-kaggle-images-after-removing-figshare-copies), every number below comes from a
held-out test split of **474 slices from 35 patients** that the model never saw in training. Each is reported with a
patient-level bootstrap 95% CI, including where a target was missed.

## Updates

| Date | Change |
|---|---|
| 2026-12-31 | **Classical baselines.** HOG + LBP + intensity features with gradient boosting reach 87.8% on the same test slices (deployed model 91.1%). The paired gap, −3.4 points (95% CI −12.1 to +4.9), is not significant with 35 test patients. See [Against classical baselines](#against-classical-baselines-same-474-test-slices). |
| 2026-12-17 | **Live demo moved to Render.** The Azure for Students credit ran out and the subscription was disabled. The demo now runs on a free Render web service that builds the same Dockerfile on every push to `main`. |
| 2026-12-17 | **External test.** The Kaggle "Brain Tumor MRI Dataset" turned out to contain 3,038 of Figshare's 3,064 slices, rotated or transposed and often twice, so two matching stages remove them first (whole-image in 8 orientations, then ECC-aligned for re-cropped copies). On the 222 tumour images left, read once: 63.1% accuracy against 91.1% internally, ECE 0.27, conformal coverage 75%. The OOD check refuses 89% of them and answers 25, of which 21 are right. Of 428 tumour-free scans it refuses 96%; the 19 it answers are all called glioma. See [External test](#external-test-kaggle-images-after-removing-figshare-copies). |
| 2026-12-15 | **Walkthrough video.** The home page has a 44-second silent walkthrough recorded from the app by [record_product_video.py](scripts/record_product_video.py): a scan dropped on the page and analysed in the browser, the workbench, a refusal, the history and the report. A counter in the recording counts files sent to the server and stays at 0. Its captions are listed under it as a transcript that jumps to each part. A PNG or JPEG dropped on the home page now also runs on the device. |
| 2026-12-14 | **Your scan never leaves your device.** The model now also runs in the browser: an int8 copy (22.6 MB, down from 89.6 MB) on onnxruntime-web in a background thread, with the calibration, conformal set, OOD check, outline and RANO measurements re-implemented in TypeScript and unit-tested against the Python service. Measured on the exact file the live site serves, on the 474 test slices it gives the same top class as the server on 98.9% and the same answer-or-abstain decision on 96.4%; it abstains on 11 slices the server answers and answers 2 wrongly where the server would have abstained ([on_device_int8.json](reports/metrics/on_device_int8.json)); the Evidence page says whether the file being served is the one measured. Analyses are kept in a history on the device, with a printable report. The server gained security headers (CSP, HSTS, cross-origin isolation) and a per-IP rate limit on analysis. Plan: [PRODUCT_PLAN.md](docs/PRODUCT_PLAN.md). |
| 2026-12-13 | **Installable web app.** Add Sulcus to a phone or desktop, share an image to it from another app, and open the app shell offline. A scroll-driven landing sequence runs the live model. |
| 2026-12-12 | **Where the outline fails, and one fix that didn't work.** Out-of-fold error analysis on 2,590 slices: outline Dice is 0.86 on contrast-enhancing lesions but 0.62 on lesions darker than the brain around them, and contrast predicts a missing outline more strongly than size does. Lowering the mask threshold barely helps (0.777 → 0.781), and doubling the outline loss on non-enhancing lesions did not help either (+0.001, rule needed +0.020), so v3 stays. Both results are on the [Evidence page](https://neurovision-elite-backend.onrender.com/evidence#seg-fail-ev). |
| 2026-12-11 | **Demo samples replaced with held-out test slices.** The old samples were training slices, and the model drew no outline on the glioma one: a small lesion darker than surrounding brain, missed even though the model trained on it. The new samples follow a fixed rule: per class, the correctly answered test slice with median outline quality (Dice: meningioma 0.95, glioma 0.80, pituitary 0.90). See [build_demo_samples.py](scripts/build_demo_samples.py) and [samples.json](web/public/samples/samples.json). `/health` now reports the same version as the rest of the API. |
| 2026-12-07 | **v3.1 calibration.** Thresholds refitted on out-of-fold scores from all 198 training patients. Real scans wrongly rejected as unfamiliar fell from 9.9% to 4.9%, and ECE from 0.053 to 0.049. Fixed a bug where the answer could be missing from its own conformal set. Same model weights. |
| 2026-12-07 | README: live links, CI badges, per-class precision, measured live latency. |
| 2026-12-06 | **v3 model.** Retrained at 256 px on GPU with a fixed input-scaling bug. Accuracy rose from 88.2% to 91.1%, Dice from 0.53 to 0.78, and meningioma recall from 76% to 86%. |
| 2026-12-06 | Web app redesigned: PACS-style light-box home page, decision walkthrough, and a test-set explorer where every held-out slice can be re-run. |
| 2026-12-05 | Torch-free ONNX serving and API v2. The OOD check switched from energy score to Mahalanobis distance. The image is published to GHCR by GitHub Actions and deployed to Azure Container Apps. |
| 2026-12-05 | **Withdrew** the radiogenomics / survival model (see below), and secured sign-in. |

Full history: [commit log](https://github.com/AadityaUniyal/Brain_Tumourr/commits/main).

> **Withdrawn (2026-12-05): IDH / 1p/19q / survival ("virtual biopsy", DeepSurv).** Earlier versions reported
> C-index 0.819 and IDH AUROC 0.918 on 810 TCGA patients. Those numbers are invalid: the imaging features
> came from *different* patients and were randomly attached to the TCGA labels. The endpoint now returns
> `410 Gone`. Details: [reports/metrics/withdrawn/README.md](reports/metrics/withdrawn/README.md).

---

## What the demo shows

| Page | What you can do |
|---|---|
| **Home** | Run the model live on curated test slices in a PACS-style viewer: drag to change window/level, press M/E/H to toggle the mask, ground truth and saliency. A scrolling walkthrough follows one slice through each decision step. A 44 s video tours the whole app. A contact sheet shows all 474 test slices, coloured by outcome. |
| **Explorer** | Open any held-out slice, re-run it on the server, and compare the prediction with the radiologist's mask. |
| **Slice analysis** | Analyse your own slice, or one of four bundled samples: three held-out test slices, each a typical case for its class, and one corrupted image that should be refused. PNG and JPEG run on your device by default; the first run downloads the model once (about 20 MB) and it is cached for offline use. DICOM, NIfTI and MAT need the server's readers, so the app asks before sending them; DICOM files are scrubbed of PHI before analysis. |
| **History** | Every analysis of your own scans is saved in the browser (IndexedDB), never on the server. Add a note, print a one-page report, download the overlay, mask or JSON, or erase everything. Saving can be switched off. |
| **Privacy & data** | What happens to a scan in each mode, what the server keeps (an audit record with the label and decision only), and how to check it yourself. |
| **Evidence** | Every metric with its CI, the calibration diagnostics, the OOD evaluation, and the v2 → v3 → v3.1 history. |
| **Case library** | Reserved for the 3D glioma pipeline. It is empty until that model is trained and evaluated (see [rebuild plan](docs/REBUILD_PLAN.md)). |

## Results (model v3, calibration v3.1)

### Test split: 474 slices, 35 patients, read once

| Metric | v2 (previous) | **v3.1 (current)** | v3.1 95% CI |
|---|---|---|---|
| Accuracy | 88.2% | **91.1%** | 84.0–96.7% |
| Balanced accuracy | 86.9% | **90.3%** | 81.4–96.9% |
| Macro F1 | 0.873 | **0.907** | — |
| Macro AUROC | 0.978 | **0.985** | — |
| Meningioma recall (hardest class) | 76.1% | **86.3%** | 67.2–99.1% |
| Segmentation Dice (mean) | 0.528 | **0.781** | 0.712–0.841 |
| Selective accuracy (accepted slices) | 91.8% | **95.5%** at 89.5% coverage | 91.3–98.5% |
| Conformal set coverage (target 95%) | 91.6% | **93.5%**, mean set size 1.07 | 87.4–97.7% |
| Meningioma set coverage | 78.6% | **95.7%** | 88.4–100% |
| ECE after temperature scaling (15 bins) | 0.045 | **0.049** | 0.017–0.114 |
| Genuine slices rejected as unfamiliar (design rate 5%) | 3.8% | **4.9%** | 2.5–8.0% |

Per-class recall: glioma 94.0%, pituitary 90.7%, meningioma 86.3%. Per-class precision: pituitary 95.5%,
glioma 90.7%, meningioma 87.1%. The CI regression gate reads ECE from `benchmark_results.json` (0.047, 10 bins);
the calibration report uses 15 bins (0.049). Both are under the 0.05 floor. Meningioma vs glioma is still the main
confusion. Sources: [benchmark_results.json](reports/metrics/benchmark_results.json),
[slice_calibration.json](reports/metrics/slice_calibration.json),
[model_history.json](reports/metrics/model_history.json).

### Against classical baselines (same 474 test slices)

Does the deep network beat a simple model? Two scikit-learn baselines use hand-made features from the image alone
(HOG shape, LBP texture and an intensity histogram, at 128×128; no tumour mask). They were tuned by cross-validation on
the training pool's own patient folds, then read once on the same test slices as the deployed model. The differences
are paired: both models on the same slices, with a patient-level bootstrap of the gap.

| Model | Accuracy | Balanced accuracy | Macro AUROC | Accuracy gap vs deployed (95% CI) |
|---|---|---|---|---|
| **Deployed DualHead v3.1** | **91.1%** (84.0–96.7) | **90.3%** (81.4–96.9) | **0.985** | — |
| HOG + LBP + histogram, gradient boosting | 87.8% (78.4–95.1) | 88.8% (80.6–94.7) | 0.969 | −3.4 points (−12.1 to +4.9) |
| HOG + LBP + histogram, logistic regression | 87.6% (81.3–92.9) | 87.4% (81.6–92.3) | 0.965 | −3.6 points (−11.3 to +4.6) |

The deep model scores higher on every measure, but **this test set cannot show that it is better**: with 35 test
patients, every gap's CI includes zero. A like-for-like out-of-fold comparison on the ~200 training-pool patients
would have more power. Source: [baseline_classical.json](reports/metrics/baseline_classical.json),
[baseline_classical.py](scripts/baseline_classical.py).

### 5-fold patient-level cross-validation (test split not read)

| Fold | Patients | Accuracy | Macro F1 | Dice |
|---|---|---|---|---|
| 0 | 40 | 97.3% | 0.961 | 0.770 |
| 1 | 39 | 92.0% | 0.891 | 0.758 |
| 2 | 39 | 97.3% | 0.968 | 0.833 |
| 3 | 40 | 97.1% | 0.972 | 0.811 |
| 4 | 40 | 95.9% | 0.949 | 0.743 |
| **Mean ± SD** | | **95.9 ± 2.3%** | **0.948 ± 0.033** | **0.783 ± 0.038** |

Source: [cv_v3.json](reports/metrics/cv_v3.json). Re-training folds 1–4 for v3.1 calibration reproduced these
within run-to-run noise (macro F1 0.949 ± 0.033; [cv_v31_refit.json](reports/metrics/cv_v31_refit.json)).

### What changed from v2 to v3

1. **Fixed an input-scaling bug.** v2 divided images that were already in [0, 1] by 255 again before ImageNet
   normalisation, so the encoder saw almost-constant inputs. The fix is versioned (`preprocessing_version: 2` in the
   serving manifest) so old bundles still load correctly.
2. **New training recipe** ([train_slice_gpu.py](scripts/train_slice_gpu.py)):
   - 256 px input instead of 128 px; full fine-tuning instead of frozen early layers; 40 epochs on GPU instead of 8 on CPU.
   - AdamW with separate encoder and head learning rates, warm-up then cosine decay, EMA weights, bf16.
   - Loss: class-weighted cross-entropy with label smoothing, plus BCE and soft Dice for the mask.
   - Augmentation: affine transforms, gamma, contrast and noise.
3. **Protocol.** The recipe was fixed with 5-fold CV first. The final model trains on folds 1–4 for a fixed
   40 epochs, with no early stopping. The test split is evaluated once.
4. **Class-conditional (Mondrian) conformal prediction** replaces one shared threshold, so each class gets its own
   cut-off.

### v3.1: recalibration on out-of-fold scores (same weights)

v3 fitted every threshold on fold 0 alone (488 slices, 40 patients). Fold 0 turned out to be the easiest fold
(97.3% accuracy against 91.1% on test), so its thresholds were too permissive for harder patients. On test, v3
rejected 9.9% of genuine slices against a 5% design rate, and its ECE (0.053) failed the CI gate.

v3.1 keeps the v3 weights and refits only the temperature and thresholds. It uses **out-of-fold scores for all
2,590 training-pool slices (198 patients)**:
- Fold 0 is scored by the deployed model.
- Each of folds 1–4 is scored by a model with the same recipe, trained on the other four folds.
- Each fold model's Mahalanobis statistics come from its own training folds.

The rules for each threshold did not change. See
[calibrate_slice_model.py](scripts/calibrate_slice_model.py) `--oof-dir`.

v3.1 also fixes a set-construction bug. With per-class thresholds, the top class could be left out of its own
set: glioma needs p ≥ 0.84 to enter, meningioma only p ≥ 0.02. A slice could then be answered "Glioma" with the
set {Meningioma}, and accepted. The top class is now always in the set. Adding a class can only raise coverage,
and such a case becomes a two-class set that abstains. A unit test on a synthetic image caught this, not a
test-set metric.

| On the test split | v3 (fold 0) | **v3.1 (out-of-fold)** | Target |
|---|---|---|---|
| Genuine slices rejected as unfamiliar | 9.9% | **4.9%** | 5% (design rate) |
| ECE after temperature scaling | 0.053 | **0.049** | ≤ 0.05 (CI floor) |
| Conformal set coverage | 92.2% | **93.5%** | 95% |
| Meningioma set coverage | 86.3% | **95.7%** | 95% |
| Pituitary set coverage | 90.7% | 90.7% | 95% |
| Selective accuracy | 95.1% | **95.5%** (at 89.5% coverage) | 95% |

The false-rejection rate now matches its design rate, which suggests the pooled thresholds transfer to new
patients. The cost is that slightly fewer slices get an answer (89.5% against 90.1%).

**This is a post-hoc change.** It was prompted by v3's test results. The protocol was written down before the
run, and nothing was tuned on test. The split was read twice for v3.1: once before the set-construction fix and
once after it. The first read gave coverage 92.8% and selective accuracy 94.7%.

### What is still short, and why

- **Test accuracy (91.1%) is below CV (95.9%).** The 35 test patients appear harder than most CV folds. Fold 1
  (92.0%) shows the same spread. With 35 patients, the CI is about ±6 points.
- **Overall conformal coverage (93.5%) is still below 95%**, and pituitary coverage is 90.7%. The thresholds
  come from fold models rather than the deployed model itself, so the formal guarantee only holds approximately.
- Nothing was re-tuned on the test set to make a number pass. The earlier "98.9% selective accuracy" was tuned
  on test and has been superseded ([reports/metrics/superseded/](reports/metrics/superseded/)).

### Where the outline fails

[analyze_lesion_failures.py](scripts/analyze_lesion_failures.py) scores every training-pool slice with the fold
model that did not train on it (2,590 slices, 198 patients), then splits outline quality by lesion contrast (mean
intensity inside the expert mask ÷ a 7 px ring of brain around it) and by size. CIs are patient-level bootstrap
([lesion_failure_analysis.json](reports/metrics/lesion_failure_analysis.json)).

| Lesion vs surrounding brain | Slices | Mean Dice (95% CI) | No outline drawn |
|---|---|---|---|
| Darker (< 0.95) | 621 | 0.62 (0.58–0.68) | 3.2% |
| Similar (0.95–1.15) | 299 | 0.64 (0.57–0.70) | 3.3% |
| Enhancing (> 1.15) | 1,670 | 0.86 (0.84–0.87) | 0.9% |

- The test split shows the same pattern (darker 0.64, enhancing 0.83; 474 slices, so wide CIs).
- In a logistic model of "no outline drawn", contrast weighs more than size (standardised coefficients −1.26 vs
  −0.75). Small and dark together is the worst corner: 75 slices, Dice 0.42, 13% with no outline.
- **Threshold:** the best out-of-fold mask threshold (0.1) lifts mean Dice only from 0.777 to 0.781. The model is
  confidently wrong on these lesions, not under-confident, so the threshold stays at 0.5.
- **Tried and rejected:** twice the outline loss for non-enhancing slices, same CV and seed. The rule, set before
  the run: keep it only if non-enhancing Dice rises by 0.02 or more while enhancing Dice and accuracy each fall by
  0.01 or less. Result: non-enhancing 0.629 → 0.631, enhancing 0.859 → 0.852, accuracy 95.8% → 95.1%. Rejected
  ([cv_nonenhancing_w2.json](reports/metrics/cv_nonenhancing_w2.json),
  [lesion_failure_cv_nonenhancing_w2.json](reports/metrics/lesion_failure_cv_nonenhancing_w2.json)).
  Reweighting the loss cannot add information the single post-contrast T1 slice lacks; other MRI sequences
  (FLAIR, T2) would, and this dataset has none.

### Out-of-distribution check

The classifier is confident on everything (median top-class probability on noise images is 0.95), so a separate
check is needed. The input is rejected when the squared Mahalanobis distance of its 512-d embedding to the
nearest class mean is above the 95th percentile of the out-of-fold calibration scores. Results on proxy OOD sets
([evaluate_ood.py](scripts/evaluate_ood.py), [ood_evaluation.json](reports/metrics/ood_evaluation.json)):

| Proxy OOD set | n | Softmax confidence (MSP) | Mahalanobis, v2 | Mahalanobis, v3 (fold-0 threshold) | **Mahalanobis, v3.1** |
|---|---|---|---|---|---|
| Natural photos | 140 | 71% | 68% | 100% | **100%** |
| Text and digits | 120 | 79% | 99% | 100% | **100%** |
| Textures | 112 | 84% | 100% | 100% | **100%** |
| Other medical images (retina, histology, cells) | 100 | 64% | 100% | 100% | **100%** |
| Synthetic shapes | 150 | 97% | 85% | 100% | **100%** |
| Noise and gradients | 100 | 65% | 98% | 100% | **100%** |
| Heavily corrupted MRI slices | 200 | 62% | 60% | 98.5% | **97.0%** |
| **Genuine test slices wrongly rejected** | 474 | 12.0% | 3.8% | 9.9% | **4.9%** (CI 2.5–8.0%) |

v3.1's threshold (254, against 224 for v3) halves the false rejections. It catches 3 fewer of the 200 corrupted
slices.

These are proxies. The [external test](#external-test-kaggle-images-after-removing-figshare-copies) below adds real
T2, FLAIR and CT brain scans: 95.6% of 428 tumour-free ones are refused. Other-organ MRI is still unmeasured.

### External test: Kaggle images after removing Figshare copies

The external set is the Kaggle "Brain Tumor MRI Dataset" (Masoud Nickparvar, version 2, CC BY 4.0): 7,200 images.
Its data card says it combines Figshare, SARTAJ and Br35H, so our own data had to come out first
([dedup_external.py](scripts/dedup_external.py), [kaggle_v2_dedup.json](reports/metrics/external/kaggle_v2_dedup.json)).

**Most of it is Figshare.** 3,038 of Figshare's 3,064 slices are in it, stored rotated 270° or transposed (what MATLAB
v7.3 files look like when read with `h5py` and not transposed back), 1,760 of them more than once: 5,018 copies in
all. A first matcher that compared only the original and its mirror found none of them. Copies are now removed in two
stages, with thresholds measured on Figshare itself:

1. **Whole-image copies** in any of 8 orientations: 64×64 correlation ≥ 0.99. A Figshare slice re-saved as JPEG with
   a gamma change stays ≥ 0.9905; two different slices of one patient reach at most 0.981. Images at 0.95–0.99 are
   excluded too, as likely neighbouring slices.
2. **Re-cropped copies.** By eye, pairs at r = 0.8 were still the same slice, cropped or zoomed. Every remaining image
   is aligned to its closest Figshare slices with an ECC affine fit and excluded at aligned r ≥ 0.95. On Figshare,
   re-cropped, rescaled JPEG copies align at ≥ 0.984 and always find the right slice. This stage removed 191
   meningioma images that stage 1 missed.

Copies inside the Kaggle set were collapsed as well: 1,372 of the 1,800 "no tumour" images are duplicates, and 973
duplicates sit on both sides of Kaggle's own Training/Testing split.

| Class | Kaggle images | Figshare copies | Re-cropped Figshare copies | Duplicates inside Kaggle | **Kept** |
|---|---|---|---|---|---|
| Glioma | 1,800 | 1,724 | 0 | 12 | **64** |
| Meningioma | 1,800 | 1,359 | 191 | 120 | **130** |
| Pituitary | 1,800 | 1,744 | 0 | 28 | **28** |
| No tumour | 1,800 | 0 | 0 | 1,372 | **428** |

The pairs nearest each cut-off, and the kept images closest to any Figshare slice, are drawn in
[external_dedup_pairs.png](reports/figures/external_dedup_pairs.png).

**Results.** The deployed model (v3.1) ran once over the kept images through the production service, with nothing
tuned ([evaluate_external.py](scripts/evaluate_external.py),
[kaggle_v2_results.json](reports/metrics/external/kaggle_v2_results.json)). The rule that a class needs 20 images
to enter the macro averages was fixed before that run.

| 222 tumour images | External (95% CI) | Internal test |
|---|---|---|
| Top-1 accuracy | **63.1%** (56.3–69.4) | 91.1% |
| Balanced accuracy | 61.3% (53.7–69.0) | 90.3% |
| Macro AUROC | 0.79 | 0.985 |
| ECE (15 bins) | **0.274** | 0.049 |
| Conformal set coverage (target 95%) | **75.2%** (69.8–80.6) | 93.5% |
| Flagged as unfamiliar | **88.7%** (84.2–92.8) | 4.9% |
| Answered | 11.3% (25 images) | 89.5% |
| Accuracy when answered | **84.0%** (67.9–96.3), 21 of 25 | 95.5% |

| 428 "no tumour" images | |
|---|---|
| Refused, all as unfamiliar | **95.6%** (93.5–97.4) |
| Answered: a tumour reported in a scan labelled tumour-free | 4.4% (19): all "Glioma", mean confidence 0.96, outline drawn on 17 |

Per-class recall: glioma 67.2%, meningioma 63.1%, pituitary 53.6% (n = 28). Meningioma is most often called glioma
(41 of 130).

What this shows:
- **The classifier does not transfer.** Accuracy falls by 28 points but confidence does not: 73% of these images
  get a top probability of 0.9 or more. Calibration and the conformal guarantee, both fitted on Figshare, break
  under the shift.
- **The OOD check carries the safety.** It refuses 89% of the tumour images and 96% of the tumour-free ones, so the
  app mostly says "unfamiliar" instead of being wrong on 37%. The cost is that it answers one slice in nine.
- **It flags the source, not only wrong inputs.** The refused images include clean post-contrast T1 slices with
  obvious lesions ([external_answers.png](reports/figures/external_answers.png)), and the classifier was right on
  60% of what it refused. Moving the threshold would trade refusals for confident errors. The fix is training data
  from more than one source, de-duplicated by patient, since this Kaggle set is mostly Figshare.
- **Tumour-free scans are the dangerous case.** The model has no "no tumour" class, so the OOD check is its only
  defence. The 19 scans that got past it were reported as glioma at about 96% confidence, with an outline.

Caveats: the dataset has no patient IDs, so the CIs are image-level bootstraps and too narrow if one patient
contributed several images. Slices of Figshare patients that are not themselves in Figshare cannot be detected. The
images are JPEG exports of mixed sequence: the "no tumour" images are mostly T2 and FLAIR with a few CT, and some
tumour images are FLAIR or CT too. Their labels were not reviewed by us.

### Limitations (read before citing)

- These are 2D single slices from one sequence, and the model was trained on one public dataset (Figshare, Cheng et
  al.). On images from other sources it is right on 63% and answers only 11%; see the
  [external test](#external-test-kaggle-images-after-removing-figshare-copies).
- With 35 test patients, every CI is wide.
- Meningioma vs glioma on a single slice is easier than real pre-operative questions such as grade or molecular
  status.
- Small lesions that do not enhance with contrast can be missed entirely. One such glioma training slice
  (`1841.mat`, 247 mask pixels at 256 px, darker than the surrounding brain) gets a top outline probability of 0.003,
  although its class is still predicted correctly. See [Where the outline fails](#where-the-outline-fails).
- The "eloquent cortex resectability" values use fixed 2D coordinates without registration and are not validated.

---

## Engineering

| Component | What it does | Where |
|---|---|---|
| Patient-level splitting | `StratifiedGroupKFold` by patient. A naive slice split would leak 179 of 181 test patients into training. | [leakage_audit_comparison.json](reports/metrics/leakage_audit_comparison.json) |
| DualHead network | ResNet-34 encoder plus an attention-gated U-Net decoder: class and mask from one pass. | [dual_head_net.py](src/models/dual_head_net.py) |
| Safety layer | Temperature scaling, Mondrian conformal sets, Mahalanobis OOD, selective answering | [slice_service.py](src/serving/slice_service.py) |
| Serving | ONNX Runtime, torch-free image, FastAPI. A parity script replays the test split through the production service. | [api/](api/), [verify_serving_parity.py](scripts/verify_serving_parity.py) |
| On-device engine | Int8 model on onnxruntime-web (WASM, multi-threaded when the page is cross-origin isolated) in a Web Worker. The model file is checked against its SHA-256 before use. The int8 file is committed ([models/browser/](models/browser/)) and the image build refuses any file whose hash differs from the one the parity report measured. Pre- and post-processing ported to TypeScript and tested against fixtures produced by the Python service (resize, normalisation, calibration, conformal set, Mahalanobis, mask, RANO). | [web/src/engine/](web/src/engine/), [build_browser_model.py](scripts/build_browser_model.py), [quantize_for_browser.py](scripts/quantize_for_browser.py) |
| Frontend | React + Vite installable web app: PACS viewer, scrollytelling walkthrough, test-set atlas, on-device history and reports | [web/](web/) |
| Server hardening | CSP without inline scripts, HSTS, COOP/COEP, nosniff, no referrer; per-IP sliding-window rate limit on the analysis routes (429 with Retry-After); large model files served precompressed | [app.py](api/app.py), [ratelimit.py](api/ratelimit.py), [test_security.py](tests/test_security.py) |
| Robustness | Simulated bias field, Rician noise and motion artefacts | [physics_robustness_results.json](reports/metrics/physics_robustness_results.json) |
| Pipeline | DVC stages: CV → train → calibrate → export → OOD → explorer → history | [dvc.yaml](dvc.yaml) |
| CI | On every push: backend and frontend tests, the regression gate on test metrics ([ci_regression_gate.py](scripts/ci_regression_gate.py)), and the image published to GHCR | [.github/workflows/](.github/workflows/) |

Latency, live demo (measured 2026-12-07): 20 warm requests to `/api/v2/slice/analyze` with the bundled glioma
sample took **1.64 s median end to end (p95 2.44 s)** on the 0.5 vCPU container. This includes the network: a bare
`/health` request from the same client took 0.97 s, so the model and its safety checks take well under a second.

Model-only CPU latency ([onnx_benchmark.json](benchmarks/onnx_benchmark.json)) is still the v2 measurement at
128 px: ONNX Runtime FP32 22.4 ms p50 against 35.7 ms for PyTorch. It has not been re-measured for the 256 px v3
model. A first run gave 84 ms for both runtimes, but repeat runs on the same laptop varied more than tenfold, so
that figure is not reported as a result.

That benchmark also found INT8 slower and its mask distorted, for the v2 model with a different quantisation
recipe. The v3 browser model uses dynamic quantisation (weights only, activations at run time) and was checked on the
whole test split instead: outline Dice 0.781 for both, and the int8 masks overlap the fp32 ones at Dice 0.970. In the
browser on one laptop (4 threads), a slice took about 0.3 s after the model was loaded; this has not been measured
across devices. The fp32 figures in [on_device_int8.json](reports/metrics/on_device_int8.json) come from the serving
path on the explorer PNGs, so they can differ from the tables above by a slice or two.

## Run locally

```bash
pip install -r requirements-serve.txt
python scripts/build_browser_model.py     # measured int8 model + calibration -> web/public/model/ (needs models/serving/)
cd web && npm ci && npm run build && cd ..
uvicorn api.app:app --host 0.0.0.0 --port 8000
# open http://localhost:8000
```

```bash
curl -X POST "http://localhost:8000/api/v2/slice/analyze" -F "file=@web/public/samples/glioma_sample.png"
```

Reproduce the model (requires the Figshare dataset in `data/` and a CUDA GPU):

```bash
python scripts/train_slice_gpu.py --cv       # 5-fold CV -> reports/metrics/cv_v3.json
python scripts/train_slice_gpu.py --final    # folds 1-4 -> models/checkpoints/
python scripts/train_slice_gpu.py --cv --folds 1,2,3,4 --save-dir models/cv --out reports/metrics/cv_v31_refit.json
python scripts/calibrate_slice_model.py --oof-dir models/cv   # fit on out-of-fold scores, read test once
python scripts/export_serving_bundle.py && python scripts/evaluate_ood.py
```

### Sign-in

- **Guest** sign-in is always available and is read-only.
- **Attending** sign-in (notes, deleting registry records, audit log) needs `SULCUS_ATTENDING_ACCESS_CODE` set on the server.
- Set `SULCUS_SESSION_SECRET` to a long random value in any deployment. Sessions expire after 8 hours.

### Tests and regression gate

```bash
python -m pytest tests/ --ignore=tests/locustfile.py -q
cd web && npx vitest run
python scripts/ci_regression_gate.py
```

## Deployment

The live demo is a free Render web service (Docker, Oregon, 512 MB, sleeps after 15 idle minutes) that builds the
[Dockerfile](Dockerfile) on every push to `main`. Separately, GitHub Actions builds the same Dockerfile, smoke-tests it
and publishes it to GHCR as `ghcr.io/aadityauniyal/sulcus-serving:<commit>`. No cloud storage is configured, so
audit events are kept only in memory.

Until 2026-12-17 the demo ran on Azure Container Apps (`rg-sulcus-clinical-ai`, audit events in Azure Table Storage);
the Azure for Students credit ran out and the subscription was disabled. [infra/terraform/](infra/terraform/) still
describes that Azure setup.

## Documents

- [Model card](docs/MODEL_CARD.md)
- [Product plan (local-first web app)](docs/PRODUCT_PLAN.md)
- [Rebuild plan (3D glioma pipeline)](docs/REBUILD_PLAN.md)
- [Validation notes](docs/CLINICAL_VALIDATION.md)
- [CLAIM checklist](docs/CLAIM_CHECKLIST.md)
- [API reference](docs/API_REFERENCE.md)
- [System architecture](docs/SYSTEM_ARCHITECTURE.md)

## Author

Built and maintained by [Aaditya Uniyal](https://github.com/AadityaUniyal), the sole contributor to this repository.
