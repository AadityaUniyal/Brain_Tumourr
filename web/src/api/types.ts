// Types mirroring docs/API_V2_CONTRACT.md. All JSON is snake_case; probabilities 0–1; mm, cm³.
// Where the contract is silent, the assumption is stated in a comment.

export type ModelStatus = 'active' | 'not_trained' | 'withdrawn';
export type Role = 'viewer' | 'attending';
export type Sex = 'M' | 'F';

export interface ErrorBody {
  detail: string;
}

// GET /api/v2/meta
export interface MetaModel {
  model_id: string;
  task: string; // '2d_slice' | '3d_glioma_pipeline' (open string for future tasks)
  status: ModelStatus;
  sha256: string | null;
}
export interface MetaWithdrawn {
  model_id: string;
  reason: string;
}
export interface Meta {
  app_version: string;
  research_use_only: boolean;
  models: MetaModel[];
  withdrawn: MetaWithdrawn[];
  attending_sign_in_enabled: boolean;
}

// GET /api/v2/evidence
export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}
/** A measured value with its patient-level bootstrap 95% CI (bounds null when no CI was computed). */
export interface MetricCI {
  value: number;
  ci_low: number | null;
  ci_high: number | null;
}
export interface SliceModelEvidence {
  test_set: { slices: number; patients: number; source: string };
  overall: {
    accuracy: MetricCI;
    balanced_accuracy: MetricCI;
    macro_f1: MetricCI;
    auroc_macro: MetricCI;
    ece_after_temperature: MetricCI;
    ece_before_temperature: number | null;
  };
  per_class: Record<string, PerClassMetrics>;
  confusion_matrix: { labels: string[]; matrix: number[][] };
  segmentation: { dice: MetricCI; iou: number };
  uncertainty: {
    conformal_target_coverage: number;
    conformal_coverage: MetricCI;
    conformal_mean_set_size: MetricCI;
    selective_target_accuracy: number;
    selective_coverage: MetricCI;
    selective_accuracy: MetricCI;
    fitted_on: string;
    note: string;
    /** Validation-fitted decision parameters (absent in older API builds). */
    calibration?: {
      temperature: number;
      conformal_q_hat: number;
      conformal_method?: string;
      conformal_q_hat_per_class?: Record<string, number> | null;
      confidence_threshold: number;
      ood_threshold: number;
    };
    per_class_coverage?: Record<string, MetricCI | null>;
  };
  ood: {
    method: string;
    test_false_rejection: MetricCI;
    proxy_sets: { name: string; n: number; detection_rate: number; previous_energy_detection_rate: number; auroc: number }[];
    caveats: string[];
  } | null;
  bootstrap: { unit: string; replicates: number; interval: string } | null;
  /** Where the outline fails, by lesion contrast and size (absent in older API builds). */
  segmentation_failures?: SegmentationFailures | null;
  /** The int8 browser model against the fp32 server model (absent in older API builds). */
  on_device?: OnDeviceEvidence | null;
  /** The one-shot test on Kaggle images after removing Figshare copies (absent in older API builds). */
  external?: ExternalEvidence | null;
  /** Classical models on the same test slices, with the paired gap to the deployed model (absent in older API builds). */
  baselines?: BaselineEvidence | null;
  leakage: { patient_split_leakage_pct: number; naive_split_leakage_pct: number } | null;
  /** Earlier deployed models, oldest first, with test metrics from the same split (absent in older API builds). */
  history?: ModelHistoryEntry[] | null;
}

/** scripts/baseline_classical.py. accuracy_gap = baseline minus deployed model, same slices, patient bootstrap. */
export interface BaselineEvidence {
  features: string;
  selection: string;
  rows: { name: string; accuracy: MetricCI; balanced_accuracy: MetricCI; macro_auroc: MetricCI; accuracy_gap: MetricCI }[];
}

/** scripts/dedup_external.py + scripts/evaluate_external.py. CIs here are image-level (no patient IDs). */
export interface ExternalEvidence {
  dataset: string;
  /** Checkpoint the test was run on; the same hash /meta reports for the active 2D model. */
  model_sha256?: string | null;
  images: number;
  figshare_slices_in_dataset: number;
  figshare_slices_total: number;
  removal: {
    name: string;
    images: number;
    figshare_copies: number;
    recropped_copies: number;
    internal_copies: number;
    kept: number;
  }[];
  tumour: {
    n: number;
    accuracy: MetricCI;
    balanced_accuracy: MetricCI;
    macro_auroc: number | null;
    ece: number;
    conformal_coverage: MetricCI;
    rejected_as_unfamiliar: MetricCI;
    answered: MetricCI;
    answered_count: number;
    answered_correct: number;
    selective_accuracy: MetricCI;
    recall: Record<string, number>;
    n_per_class: Record<string, number>;
  };
  no_tumour: {
    n: number;
    refused: MetricCI;
    answered_count: number;
    answered_as: Record<string, number>;
    outline_drawn_when_answered_count: number;
    mean_confidence_when_answered: number | null;
  } | null;
  internal: Partial<Record<
    | 'accuracy'
    | 'balanced_accuracy'
    | 'conformal_coverage'
    | 'selective_coverage'
    | 'selective_accuracy'
    | 'ood_false_rejection'
    | 'ece',
    number | null
  >>;
  caveats: string[];
}

export interface ModelHistoryEntry {
  model_id: string;
  label: string;
  summary: string;
  test: Partial<Record<
    | 'accuracy'
    | 'balanced_accuracy'
    | 'macro_f1'
    | 'recall_meningioma'
    | 'conformal_coverage'
    | 'conformal_coverage_meningioma'
    | 'selective_accuracy'
    | 'selective_coverage'
    | 'dice_mean'
    | 'ece'
    | 'ood_false_rejection',
    number
  >>;
}

/**
 * ASSUMPTION: the contract only says "per task, rows for each model/baseline with metric, value, ci_low,
 * ci_high, split". We assume `{ "tasks": { "<task>": Pipeline3dRow[] } }`; a bare `{ "<task>": rows }`
 * object is also accepted by `normalisePipeline3d`.
 */
export interface Pipeline3dRow {
  model: string;
  metric: string;
  value: number;
  ci_low: number | null;
  ci_high: number | null;
  split: 'internal_cv' | 'external_tcga' | string;
  n?: number;
}
export interface Pipeline3dSummary {
  tasks: Record<string, Pipeline3dRow[]>;
}

export interface EvidenceWithdrawn {
  model_id: string;
  reason: string;
  details_path?: string;
}
export interface Evidence {
  slice_model: SliceModelEvidence;
  pipeline_3d: Pipeline3dSummary | Record<string, Pipeline3dRow[]> | null;
  limitations: string[];
  withdrawn: EvidenceWithdrawn[];
}

// POST /api/v2/slice/analyze
export type Point = [number, number];
export interface OnDeviceMetrics {
  accuracy: number;
  answered: number;
  accuracy_when_answered: number;
  conformal_coverage: number;
  mean_dice: number;
  ood_flagged: number;
}
export interface OnDeviceEvidence {
  method: string;
  size_mb: { fp32: number; int8: number };
  agreement: {
    same_label: number;
    same_answer_or_abstain: number;
    same_conformal_set: number;
    same_ood_flag: number;
    max_prob_diff_median: number;
    max_prob_diff_p95: number;
    mask_dice_vs_fp32_mean: number;
  };
  test_metrics: { fp32: OnDeviceMetrics; int8: OnDeviceMetrics };
  n_slices: number;
  n_disagreements: number;
  new_wrong_answers: number;
  new_abstentions: number;
  model_sha256: string;
  /** Hash of the int8 file this deployment serves; null when no browser model is deployed. */
  served_model_sha256?: string | null;
  served_is_measured?: boolean | null;
}

export interface SliceAnalysis {
  prediction: {
    label: string;
    probabilities: Record<string, number>;
    conformal_set: string[];
    coverage_target: number;
  };
  decision: {
    accepted: boolean;
    reasons: string[];
    /** Mahalanobis distance of the image embedding to the training data; flagged when score > threshold.
     *  `energy` is the older logit-based score, reported for reference only (it no longer gates). */
    ood: { method: 'mahalanobis'; score: number; threshold: number; is_ood: boolean; energy: number };
  };
  measurements: {
    pixel_spacing_mm: number;
    spacing_from_dicom: boolean;
    area_mm2: number;
    model_grid_spacing_mm?: number;
    slice_thickness_mm?: number;
    native_size?: [number, number];
    volume_estimate_cm3?: number;
    // ASSUMPTION: rano may be null when no tumour is segmented (contract shows only the populated case).
    rano: {
      major_mm: number;
      minor_mm: number;
      product_cm2: number;
      major_line: [Point, Point];
      minor_line: [Point, Point];
    } | null;
  };
  images: {
    size: [number, number];
    slice_png: string;
    mask_png: string;
    cam_png: string;
  };
  model: { model_id: string; sha256: string };
}

// GET /api/v2/cases
export interface IntegratedDiagnosisSummary {
  label: string;
  abstained: boolean;
}
export interface GroundTruthSummary {
  idh: string;
  codeletion_1p19q: string;
}
export interface CaseSummary {
  case_id: string;
  source: string;
  age: number;
  sex: Sex;
  integrated_diagnosis: IntegratedDiagnosisSummary;
  ground_truth: GroundTruthSummary;
  thumbnail_png: string;
}
export interface CaseList {
  cases: CaseSummary[];
}

// GET /api/v2/cases/{id}
export type SequenceName = 't1' | 't1ce' | 't2' | 'flair';
export interface VolumeRef {
  name: SequenceName | string;
  url: string;
}
export interface SurvivalPoint {
  month: number;
  survival: number;
}
export interface SurvivalCiPoint {
  month: number;
  low: number;
  high: number;
}
export interface CaseDetail {
  case_id: string;
  source: string;
  demographics: { age: number; sex: Sex };
  volumes: VolumeRef[];
  segmentation: { url: string; labels: Record<string, string> };
  qc: { segmentation_quality: number; passed: boolean; method: string };
  volumetrics: { enhancing_cm3: number; necrotic_cm3: number; oedema_cm3: number; total_cm3: number };
  location: { hemisphere: string; crosses_midline: boolean; centroid_mm: [number, number, number] };
  predictions: {
    idh_mutant: { probability: number | null; conformal_set: string[] | null; abstained: boolean };
    codeletion_1p19q: {
      probability: number | null;
      conformal_set: string[] | null;
      abstained: boolean;
      not_applicable_reason?: string | null;
    };
    integrated_diagnosis: { label: string; abstained: boolean; reasons: string[] };
    survival: {
      curve: SurvivalPoint[];
      curve_ci: SurvivalCiPoint[];
      baseline_age_sex_curve: SurvivalPoint[];
      median_months: number | null;
    };
  };
  explanations: { feature: string; direction: string; contribution: number }[];
  ground_truth: {
    idh: string;
    codeletion_1p19q: string;
    os_months: number | null;
    deceased: boolean | null;
  };
  model: { model_id: string; sha256: string };
}

// POST /api/v2/jobs, GET /api/v2/jobs/{id}
export interface JobCreated {
  job_id: string;
}
export type JobStatus = 'queued' | 'running' | 'done' | 'failed';
export interface Job {
  job_id: string;
  status: JobStatus;
  case_id: string | null;
  error: string | null;
}

// POST /api/v2/auth/session
export type SessionRequest =
  | { is_guest: true }
  | { is_guest: false; name: string; access_code: string };
export interface SessionResponse {
  session_token: string;
  role: Role;
  name: string;
  expires_in_seconds: number;
}

// GET /api/v2/audit
export interface AuditEvent {
  timestamp: string;
  event_type: string;
  actor_id: string;
  details: Record<string, unknown>;
}
export interface AuditLog {
  events: AuditEvent[];
}

// GET /api/v2/explorer (scripts/build_test_explorer.py)
export interface ExplorerRecord {
  id: number;
  patient: string;
  truth: string;
  pred: string;
  probs: Record<string, number>;
  confidence: number;
  conformal_set: string[];
  accepted: boolean;
  reasons: string[];
  ood_score: number;
  is_ood: boolean;
  correct: boolean;
  covered: boolean;
  dice: number;
  native_size: [number, number];
}
export interface ExplorerPerClass {
  n: number;
  conformal_coverage: number;
  recall: number;
  answered: number;
  accuracy_when_answered: number | null;
  mean_dice: number;
}
export interface Histogram {
  edges: number[];
  counts: number[];
}
export interface Explorer {
  description: string;
  source: string;
  model: { model_id: string; sha256: string };
  classes: string[];
  /** Model input grid [h, w] (absent in older builds, which used 128 x 128). */
  grid?: [number, number];
  thresholds: { confidence: number; ood: number; coverage_target: number; conformal_q_hat?: Record<string, number> | number };
  summary: {
    n: number;
    patients: number;
    accuracy: number;
    conformal_coverage: number;
    answered: number;
    accuracy_when_answered: number | null;
    mean_dice: number;
    png_roundtrip_agreement: number;
  };
  analysis: {
    reliability: { lo: number; hi: number; n: number; confidence: number; accuracy: number }[];
    risk_coverage: { curve: { coverage: number; accuracy: number; threshold: number }[]; operating_point: { coverage: number; accuracy: number | null } };
    per_class: Record<string, ExplorerPerClass>;
    dice_histogram: Histogram;
    ood_histogram: Histogram;
  };
  records: ExplorerRecord[];
}

export interface FailureRow {
  name: string;
  n: number;
  dice_mean: number | null;
  dice_ci?: [number, number] | null;
  empty_rate: number | null;
  empty_ci?: [number, number] | null;
}

export interface FixTrial {
  name: string;
  change: string;
  verdict: string;
  /** Same out-of-fold rows as the baseline, for the candidate recipe. */
  by_contrast: FailureRow[];
  baseline_by_contrast: FailureRow[];
  classification_accuracy?: { baseline: number; candidate: number } | null;
  /** Whether the fix met its pre-stated rule and was adopted. */
  kept?: boolean | null;
}

export interface SegmentationFailures {
  definitions?: Record<string, unknown> | null;
  out_of_fold: { n: number; by_contrast: FailureRow[]; by_size: FailureRow[]; logistic?: { log_area: number; contrast: number } | string | null };
  test: { n: number; by_contrast: FailureRow[]; by_size: FailureRow[] } | null;
  threshold: { current: number; best: number | null; dice_at_current: number | null; dice_at_best: number | null } | null;
  fix_trials: FixTrial[];
}
