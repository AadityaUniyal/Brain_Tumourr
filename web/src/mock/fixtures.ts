// Fixtures for VITE_MOCK=1. They follow docs/API_V2_CONTRACT.md.
// Evidence numbers are copied from the real reports (reports/metrics/benchmark_results.json,
// leakage_audit_comparison.json, selective_risk_coverage_calibration.json). Everything about the 3D case is
// synthetic and labelled MOCK.
import type { CaseDetail, CaseSummary, Evidence, Meta, Pipeline3dSummary } from '../api/types';

export const MOCK_CASE_ID = 'MOCK-SYNTH-001';
export const MOCK_SHA = 'mock0000000000000000000000000000000000000000000000000000000000000';

export function metaFixture(status3d: 'not_trained' | 'active'): Meta {
  return {
    app_version: '3.0.0-mock',
    research_use_only: true,
    models: [
      {
        model_id: 'neurovision-dualhead-v2',
        task: '2d_slice',
        status: 'active',
        sha256: '728e97161aabc3b49d9a571d85cf5b47e17a157557e25b67f5a0ad40b29e94bd',
      },
      { model_id: 'sulcus-glioma-3d-v1', task: '3d_glioma_pipeline', status: status3d, sha256: status3d === 'active' ? MOCK_SHA : null },
    ],
    withdrawn: [
      {
        model_id: 'neurovision-radiogenomics-deepsurv-v3',
        reason:
          'Imaging features came from different (Figshare) patients randomly attached to TCGA labels, and the cohort label was an input; reported IDH/1p19q/survival performance was invalid.',
      },
    ],
    attending_sign_in_enabled: true,
  };
}

export const evidenceFixture: Evidence = {
  // Copied verbatim from the real GET /api/v2/evidence (keep in sync when reports/metrics change).
  slice_model: {
    "test_set": {
      "slices": 474,
      "patients": 35,
      "source": "Figshare brain tumour dataset (Cheng et al.), patient-level split"
    },
    "overall": {
      "accuracy": {
        "value": 0.8819,
        "ci_low": 0.8101,
        "ci_high": 0.9366
      },
      "balanced_accuracy": {
        "value": 0.8688,
        "ci_low": 0.781,
        "ci_high": 0.9326
      },
      "macro_f1": {
        "value": 0.8729,
        "ci_low": null,
        "ci_high": null
      },
      "auroc_macro": {
        "value": 0.9775,
        "ci_low": null,
        "ci_high": null
      },
      "ece_after_temperature": {
        "value": 0.0451,
        "ci_low": 0.0247,
        "ci_high": 0.1034
      },
      "ece_before_temperature": 0.0506
    },
    "per_class": {
      "Meningioma": {
        "precision": 0.84,
        "recall": 0.761,
        "f1": 0.798,
        "support": 117
      },
      "Glioma": {
        "precision": 0.881,
        "recall": 0.917,
        "f1": 0.898,
        "support": 217
      },
      "Pituitary": {
        "precision": 0.915,
        "recall": 0.929,
        "f1": 0.922,
        "support": 140
      }
    },
    "confusion_matrix": {
      "labels": [
        "Meningioma",
        "Glioma",
        "Pituitary"
      ],
      "matrix": [
        [
          89,
          17,
          11
        ],
        [
          17,
          199,
          1
        ],
        [
          0,
          10,
          130
        ]
      ]
    },
    "segmentation": {
      "dice": {
        "value": 0.5276,
        "ci_low": 0.455,
        "ci_high": 0.5923
      },
      "iou": 0.4033
    },
    "uncertainty": {
      "conformal_target_coverage": 0.95,
      "conformal_coverage": {
        "value": 0.9156,
        "ci_low": 0.852,
        "ci_high": 0.963
      },
      "conformal_mean_set_size": {
        "value": 1.0696,
        "ci_low": 1.0414,
        "ci_high": 1.1035
      },
      "selective_target_accuracy": 0.95,
      "selective_coverage": {
        "value": 0.9008,
        "ci_low": 0.8565,
        "ci_high": 0.9392
      },
      "selective_accuracy": {
        "value": 0.918,
        "ci_low": 0.8475,
        "ci_high": 0.9696
      },
      "fitted_on": "validation fold 0 (488 slices, 40 patients)",
      "note": "Thresholds fitted on validation only; test numbers are what they are, targets not met."
    },
    "ood": {
      "method": "Mahalanobis distance of the image embedding (training-fold statistics, validation threshold)",
      "test_false_rejection": {
        "value": 0.038,
        "ci_low": 0.0134,
        "ci_high": 0.0709
      },
      "proxy_sets": [
        {
          "name": "natural_photos",
          "n": 140,
          "detection_rate": 0.6786,
          "previous_energy_detection_rate": 0.4357,
          "auroc": 0.9621
        },
        {
          "name": "documents_and_digits",
          "n": 120,
          "detection_rate": 0.9917,
          "previous_energy_detection_rate": 0.075,
          "auroc": 0.9971
        },
        {
          "name": "textures",
          "n": 112,
          "detection_rate": 1.0,
          "previous_energy_detection_rate": 0.3036,
          "auroc": 0.9994
        },
        {
          "name": "other_medical_images",
          "n": 100,
          "detection_rate": 1.0,
          "previous_energy_detection_rate": 0.3,
          "auroc": 0.9946
        },
        {
          "name": "synthetic_shapes",
          "n": 150,
          "detection_rate": 0.8533,
          "previous_energy_detection_rate": 0.3733,
          "auroc": 0.9788
        },
        {
          "name": "noise_and_gradients",
          "n": 100,
          "detection_rate": 0.98,
          "previous_energy_detection_rate": 0.06,
          "auroc": 0.992
        },
        {
          "name": "corrupted_mri_near_ood",
          "n": 200,
          "detection_rate": 0.6,
          "previous_energy_detection_rate": 0.23,
          "auroc": 0.9461
        }
      ],
      "caveats": [
        "OOD sets are proxies generated offline; no other MRI sequence, organ or scanner is included.",
        "Detection rates on real-world inputs (e.g. T2/FLAIR slices, CT, non-brain MRI) are unknown."
      ]
    },
    "bootstrap": {
      "unit": "patient",
      "replicates": 2000,
      "interval": "95% percentile"
    },
    "segmentation_failures": {
      "out_of_fold": {
        "n": 2590,
        "by_contrast": [
          { "name": "darker (<0.95)", "n": 621, "dice_mean": 0.6241, "dice_ci": [0.58, 0.67], "empty_rate": 0.0322, "empty_ci": [0.0164, 0.0509] },
          { "name": "similar (0.95-1.15)", "n": 299, "dice_mean": 0.6397, "dice_ci": [0.59, 0.69], "empty_rate": 0.0334, "empty_ci": [0.0112, 0.064] },
          { "name": "enhancing (>1.15)", "n": 1670, "dice_mean": 0.8585, "dice_ci": [0.84, 0.88], "empty_rate": 0.009, "empty_ci": [0.0035, 0.0148] }
        ],
        "by_size": [
          { "name": "< 429 px", "n": 647, "dice_mean": 0.759, "empty_rate": 0.0309 },
          { "name": ">= 1544 px", "n": 648, "dice_mean": 0.7468, "empty_rate": 0.0139 }
        ],
        "logistic": { "log_area": -0.746, "contrast": -1.257 }
      },
      "test": null,
      "threshold": { "current": 0.5, "best": 0.1, "dice_at_current": 0.777, "dice_at_best": 0.7815 },
      "fix_trials": [
        {
          "name": "Outline loss x2 for non-enhancing lesions",
          "change": "Slices whose lesion contrast is < 1.15 get twice the outline loss; same 5-fold CV and seed as v3",
          "kept": false,
          "verdict": "Rejected: non-enhancing Dice 0.629 -> 0.631 (+0.001; needed +0.020), enhancing 0.859 -> 0.852, classification accuracy 0.958 -> 0.951. The deployed model stays v3.",
          "by_contrast": [
            { "name": "darker (<0.95)", "n": 621, "dice_mean": 0.6233, "empty_rate": 0.037 },
            { "name": "similar (0.95-1.15)", "n": 299, "dice_mean": 0.6456, "empty_rate": 0.0268 },
            { "name": "enhancing (>1.15)", "n": 1670, "dice_mean": 0.8516, "empty_rate": 0.0102 }
          ],
          "baseline_by_contrast": [
            { "name": "darker (<0.95)", "n": 621, "dice_mean": 0.6241, "empty_rate": 0.0322 },
            { "name": "similar (0.95-1.15)", "n": 299, "dice_mean": 0.6397, "empty_rate": 0.0334 },
            { "name": "enhancing (>1.15)", "n": 1670, "dice_mean": 0.8585, "empty_rate": 0.009 }
          ],
          "classification_accuracy": { "baseline": 0.9583, "candidate": 0.9506 }
        }
      ]
    },
    "baselines": {
      "features": "128x128 INTER_AREA; HOG 9 orientations, 16 px cells, 2x2 blocks; uniform LBP (P=8, R=1) histogram; 32-bin intensity histogram",
      "selection": "GridSearchCV on the training pool, the split's 5 patient folds, scoring balanced accuracy",
      "rows": [
        {
          "name": "Logistic regression",
          "accuracy": {
            "value": 0.8755274261603375,
            "ci_low": 0.8132825413918429,
            "ci_high": 0.929384289401439
          },
          "balanced_accuracy": {
            "value": 0.8744810744810745,
            "ci_low": 0.8162946843991624,
            "ci_high": 0.9225750171745326
          },
          "macro_auroc": {
            "value": 0.9645464903462649,
            "ci_low": 0.9320850127074051,
            "ci_high": 0.9860690102251927
          },
          "accuracy_gap": {
            "value": -0.03586497890295359,
            "ci_low": -0.11297847476464436,
            "ci_high": 0.04648401739395777
          }
        },
        {
          "name": "Gradient boosting",
          "accuracy": {
            "value": 0.8776371308016878,
            "ci_low": 0.7835423197492163,
            "ci_high": 0.9506720430107527
          },
          "balanced_accuracy": {
            "value": 0.8877420667743249,
            "ci_low": 0.8058223193652311,
            "ci_high": 0.9474977129066174
          },
          "macro_auroc": {
            "value": 0.9691072744526373,
            "ci_low": 0.9272962435756865,
            "ci_high": 0.9958434722906009
          },
          "accuracy_gap": {
            "value": -0.033755274261603296,
            "ci_low": -0.121442966075319,
            "ci_high": 0.0493953136810279
          }
        }
      ]
    },
    "external": {
      "dataset": "Kaggle 'Brain Tumor MRI Dataset' by Masoud Nickparvar, version 2 (CC BY 4.0)",
      "model_sha256": "cbd1fcc78a12e18fbb5494eb32b99889e6a3c6fadaa057ce6d12d74e668bacf4",
      "images": 7200,
      "figshare_slices_in_dataset": 3038,
      "figshare_slices_total": 3064,
      "removal": [
        {
          "name": "Meningioma",
          "images": 1800,
          "figshare_copies": 1359,
          "recropped_copies": 191,
          "internal_copies": 120,
          "kept": 130
        },
        {
          "name": "Glioma",
          "images": 1800,
          "figshare_copies": 1724,
          "recropped_copies": 0,
          "internal_copies": 12,
          "kept": 64
        },
        {
          "name": "Pituitary",
          "images": 1800,
          "figshare_copies": 1744,
          "recropped_copies": 0,
          "internal_copies": 28,
          "kept": 28
        },
        {
          "name": "No tumour",
          "images": 1800,
          "figshare_copies": 0,
          "recropped_copies": 0,
          "internal_copies": 1372,
          "kept": 428
        }
      ],
      "tumour": {
        "n": 222,
        "accuracy": {
          "value": 0.6306,
          "ci_low": 0.5631,
          "ci_high": 0.6937
        },
        "balanced_accuracy": {
          "value": 0.6128,
          "ci_low": 0.5369,
          "ci_high": 0.6897
        },
        "macro_auroc": 0.7922,
        "ece": 0.2735,
        "conformal_coverage": {
          "value": 0.7523,
          "ci_low": 0.6982,
          "ci_high": 0.8063
        },
        "rejected_as_unfamiliar": {
          "value": 0.8874,
          "ci_low": 0.8423,
          "ci_high": 0.9279
        },
        "answered": {
          "value": 0.1126,
          "ci_low": 0.0721,
          "ci_high": 0.1577
        },
        "answered_count": 25,
        "answered_correct": 21,
        "selective_accuracy": {
          "value": 0.84,
          "ci_low": 0.6786,
          "ci_high": 0.963
        },
        "recall": {
          "Meningioma": 0.6308,
          "Glioma": 0.6719,
          "Pituitary": 0.5357
        },
        "n_per_class": {
          "Meningioma": 130,
          "Glioma": 64,
          "Pituitary": 28
        }
      },
      "no_tumour": {
        "n": 428,
        "refused": {
          "value": 0.9556,
          "ci_low": 0.9346,
          "ci_high": 0.9743
        },
        "answered_count": 19,
        "answered_as": {
          "Meningioma": 0,
          "Glioma": 19,
          "Pituitary": 0
        },
        "outline_drawn_when_answered_count": 17,
        "mean_confidence_when_answered": 0.9609
      },
      "internal": {
        "accuracy": 0.9114,
        "balanced_accuracy": 0.9035,
        "conformal_coverage": 0.9346,
        "selective_coverage": 0.8945,
        "selective_accuracy": 0.9552,
        "ood_false_rejection": 0.0485,
        "ece": 0.0494
      },
      "caveats": [
        "No patient IDs: CIs are image-level bootstraps and understate uncertainty if a patient contributed several images.",
        "Slices of Figshare patients that are not themselves in Figshare cannot be detected and may remain.",
        "JPEG exports of unknown sequence, plane and scanner; the model was trained on post-contrast T1 only. By eye, most 'no tumour' images are T2 or FLAIR and a few are CT.",
        "Labels are the dataset's own and were not reviewed by us."
      ]
    },
    "leakage": {
      "patient_split_leakage_pct": 0.0,
      "naive_split_leakage_pct": 98.9
    }
  },
  pipeline_3d: null,
  limitations: [
    "Research prototype. Not a medical device and not for clinical decisions.",
    "The 2D slice model was trained and tested on one public dataset (Figshare, Cheng et al.; 233 patients). On 222 tumour images from other sources (a Kaggle set, after removing the Figshare slices it contains) its accuracy falls from 91% to 63%, its confidence and uncertainty sets are no longer calibrated, and it declines to answer 89% of them.",
    "Calibration (temperature, conformal threshold, OOD threshold, confidence threshold) was fitted on the validation fold only. On the test split, conformal coverage is 91.6% against a 95% target and selective accuracy is 92.4% against a 95% target: the guarantees are not met and are reported as measured.",
    "Segmentation Dice is 0.53 on test: masks and RANO measurements are rough estimates.",
    "Measurements need correct pixel spacing. Spacing is read from DICOM tags; for other formats the value you enter is assumed to apply to the uploaded image.",
    "The model sees one slice, not a volume, and only three tumour classes; any other finding (including a normal scan) is forced into one of the three classes unless flagged as out of distribution. Of 428 tumour-free scans from another source, 19 got through and were all reported as glioma.",
    "The out-of-distribution check (Mahalanobis distance on the model's image features) caught all proxy images (photos, text, textures, other medical images, shapes, noise) except 3% of heavily corrupted MRI slices. On real scans from other sources it refused 96% of tumour-free brain scans (mostly T2 or FLAIR, a few CT) but also 89% of tumour images, including clean post-contrast T1 slices: it flags an unfamiliar source, not only the wrong kind of scan. It was never tested on other organs. Do not rely on it alone."
  ],
  withdrawn: [
    {
      model_id: 'neurovision-radiogenomics-deepsurv-v3',
      reason:
        'Imaging features were taken from different patients (Figshare) and randomly attached to TCGA molecular and survival labels, and the GBM cohort label was a model input. The reported C-index 0.819, IDH AUROC 0.918 and 1p/19q AUROC 0.750 are invalid.',
      details_path: 'reports/metrics/withdrawn/README.md',
    },
  ],
};

/** Clearly fake 3D results, only shown when the mock control "3D evidence: mock rows" is on. */
export const pipeline3dMock: Pipeline3dSummary = {
  tasks: {
    'IDH status (MOCK)': [
      { model: 'MOCK sulcus-glioma-3d-v1', metric: 'AUROC', value: 0.5, ci_low: 0.4, ci_high: 0.6, split: 'internal_cv', n: 0 },
      { model: 'MOCK age-only baseline', metric: 'AUROC', value: 0.5, ci_low: 0.4, ci_high: 0.6, split: 'internal_cv', n: 0 },
      { model: 'MOCK sulcus-glioma-3d-v1', metric: 'AUROC', value: 0.5, ci_low: 0.35, ci_high: 0.65, split: 'external_tcga', n: 0 },
    ],
    'Overall survival (MOCK)': [
      { model: 'MOCK sulcus-glioma-3d-v1', metric: 'C-index', value: 0.5, ci_low: 0.45, ci_high: 0.55, split: 'external_tcga', n: 0 },
      { model: 'MOCK age + sex Cox baseline', metric: 'C-index', value: 0.5, ci_low: null, ci_high: null, split: 'external_tcga', n: 0 },
    ],
  },
};

export function caseSummaryFixture(thumbnail: string): CaseSummary {
  return {
    case_id: MOCK_CASE_ID,
    source: 'MOCK DATA: synthetic 32³ phantom (not a patient)',
    age: 50,
    sex: 'M',
    integrated_diagnosis: { label: 'Glioblastoma, IDH-wildtype (MOCK)', abstained: false },
    ground_truth: { idh: 'wildtype', codeletion_1p19q: 'non-codeleted' },
    thumbnail_png: thumbnail,
  };
}

function weibull(months: number, scale: number, shape: number) {
  return Math.exp(-Math.pow(months / scale, shape));
}
const MONTHS = Array.from({ length: 13 }, (_, i) => i * 5); // 0..60

export function caseDetailFixture(): CaseDetail {
  const files = (n: string) => `/api/v2/cases/${MOCK_CASE_ID}/files/${n}.nii.gz`;
  const curve = MONTHS.map((m) => ({ month: m, survival: +weibull(m, 19, 1.3).toFixed(3) }));
  return {
    case_id: MOCK_CASE_ID,
    source: 'MOCK DATA: synthetic 32³ phantom (not a patient)',
    demographics: { age: 50, sex: 'M' },
    volumes: (['t1', 't1ce', 't2', 'flair'] as const).map((n) => ({ name: n, url: files(n) })),
    segmentation: { url: files('seg'), labels: { '1': 'necrotic core', '2': 'oedema', '3': 'enhancing tumour' } },
    qc: { segmentation_quality: 0.86, passed: true, method: 'TTA flip agreement (Dice)' },
    volumetrics: { enhancing_cm3: 3.94, necrotic_cm3: 0.89, oedema_cm3: 20.14, total_cm3: 24.97 },
    location: { hemisphere: 'right', crosses_midline: false, centroid_mm: [10.5, 7.5, 4.5] },
    predictions: {
      idh_mutant: { probability: 0.08, conformal_set: ['wildtype'], abstained: false },
      codeletion_1p19q: { probability: null, conformal_set: null, abstained: false, not_applicable_reason: 'IDH-wildtype' },
      integrated_diagnosis: { label: 'Glioblastoma, IDH-wildtype (MOCK)', abstained: false, reasons: [] },
      survival: {
        curve,
        curve_ci: curve.map((p) => ({
          month: p.month,
          low: +Math.max(0, p.survival - 0.04 - p.month * 0.0025).toFixed(3),
          high: +Math.min(1, p.survival + 0.04 + p.month * 0.0025).toFixed(3),
        })),
        baseline_age_sex_curve: MONTHS.map((m) => ({ month: m, survival: +weibull(m, 24, 1.2).toFixed(3) })),
        median_months: +(19 * Math.pow(Math.log(2), 1 / 1.3)).toFixed(1),
      },
    },
    explanations: [
      { feature: 'enhancing fraction (MOCK)', direction: 'toward IDH-wildtype', contribution: 0.21 },
      { feature: 'necrosis present (MOCK)', direction: 'toward IDH-wildtype', contribution: 0.14 },
      { feature: 'age 50 (MOCK)', direction: 'toward IDH-wildtype', contribution: 0.09 },
      { feature: 'T2-FLAIR mismatch absent (MOCK)', direction: 'toward IDH-wildtype', contribution: 0.05 },
      { feature: 'frontal location (MOCK)', direction: 'toward IDH-mutant', contribution: -0.03 },
    ],
    ground_truth: { idh: 'wildtype', codeletion_1p19q: 'non-codeleted', os_months: 11.3, deceased: true },
    model: { model_id: 'sulcus-glioma-3d-v1 (MOCK)', sha256: MOCK_SHA },
  };
}
