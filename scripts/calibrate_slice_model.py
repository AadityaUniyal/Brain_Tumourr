"""
Calibrate the 2D slice model on VALIDATION data only, then report once on the held-out TEST split.

Fixes three problems in the previous safety layer (and, since v2, replaces the energy OOD check, which missed
most proxy OOD inputs in scripts/evaluate_ood.py, with a Mahalanobis distance on the 512-d embeddings fitted on
training folds 1-4):
1. No temperature was stored with the checkpoint (T = 1 was used).
2. The conformal threshold was never calibrated: `ConformalPredictor.q_hat` stayed at its 0.95 default.
3. The selective-prediction threshold was chosen on the test set, so its accuracy was optimistic.

Everything is fit on validation fold 0 (the fold training used for early stopping; not ideal, but it is the
only held-out data that is not the test set). Test numbers come with patient-level bootstrap 95% CIs.

Outputs:
- models/checkpoints/neurovision_dualhead_best.calibration.json  (used by the serving code)
- models/checkpoints/neurovision_dualhead_best.ood.npz          (embedding class means + shared precision)
- reports/metrics/slice_calibration.json                          (evidence)

v3.1 (--oof-dir): fit everything on OUT-OF-FOLD scores from all five folds instead of fold 0 alone.
Fold 0 is scored by the deployed model (trained on folds 1-4); fold k = 1..4 by a model with the same recipe
trained on the other four folds (scripts/train_slice_gpu.py --cv --save-dir). Each fold model's Mahalanobis
statistics come from its own training folds. The deployed model's weights and its own OOD statistics are
unchanged; only the temperature and thresholds move. Fold 0 alone (40 patients) was easier than the test
patients, so its thresholds were too permissive; the pooled set covers all ~198 training-pool patients.
This is a post-hoc change made after reading v3's test results; it is reported as such, the protocol was fixed
before the run, and the test split is still read once.

Usage: python scripts/calibrate_slice_model.py [--bootstrap 2000] [--oof-dir models/cv]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessor import MedicalImagePreprocessor  # noqa: E402
from src.models.dual_head_net import DualHeadBrainTumorNet  # noqa: E402
from src.serving.ood import fit_mahalanobis, mahalanobis_score  # noqa: E402
from src.serving.slice_service import to_model_input as _serving_input  # noqa: E402

CHECKPOINT = ROOT / "models/checkpoints/neurovision_dualhead_best.pt"
CALIBRATION_OUT = CHECKPOINT.with_suffix(".calibration.json")
OOD_STATS_OUT = CHECKPOINT.with_suffix(".ood.npz")
METRICS_OUT = ROOT / "reports/metrics/slice_calibration.json"
BENCHMARK_OUT = ROOT / "reports/metrics/benchmark_results.json"
SPLITS_CSV = ROOT / "data/splits/patient_stratified_5folds.csv"
CLASS_NAMES = ["Meningioma", "Glioma", "Pituitary"]
LABEL_MAP = {1: 0, 2: 1, 3: 2}
TARGET_SIZE = (128, 128)  # replaced by the checkpoint's own target_size in main()
PREPROCESSING_VERSION = 1  # replaced by the checkpoint's own preprocessing_version in main()
VAL_FOLD = 0
ALPHA = 0.05
OOD_QUANTILE = 0.95
TARGET_SELECTIVE_ACC = 0.95
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_model_input(img01: np.ndarray) -> np.ndarray:
    """Exactly the serving transform for this checkpoint's preprocessing version, as [3, H, W] float32."""
    return _serving_input(img01, PREPROCESSING_VERSION)[0]


def load_split(df: pd.DataFrame, prep: MedicalImagePreprocessor):
    images, masks, labels, pids = [], [], [], []
    for _, row in df.iterrows():
        raw_img, raw_mask, raw_label, _ = prep.load_mat(str(ROOT / row["file_path"].replace("\\", "/")))
        img = cv2.resize(prep.normalize(raw_img), TARGET_SIZE, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(raw_mask.astype(np.float32), TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        images.append(img.astype(np.float32))  # [H, W] in [0, 1]; model input built per batch
        masks.append(mask > 0.5)
        labels.append(LABEL_MAP[int(raw_label)])
        pids.append(str(row["patient_id"]))
    return np.stack(images), np.stack(masks), np.array(labels), np.array(pids)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False  # full fp32, to stay close to ONNX Runtime on CPU
torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def run_model(model, images01: np.ndarray, batch: int = 32, want_seg: bool = True):
    """images01: [N, H, W] in [0, 1]. Returns logits, sigmoid masks (or None) and 512-d features."""
    model = model.to(DEVICE).eval()
    logits, segs, feats = [], [], []
    for i in range(0, len(images01), batch):
        x = np.stack([to_model_input(im) for im in images01[i:i + batch]])
        out = model(torch.from_numpy(x).to(DEVICE))
        logits.append(out["logits"].float().cpu().numpy())
        if want_seg:
            segs.append(torch.sigmoid(out["seg_mask"].float()).squeeze(1).cpu().numpy())
        feats.append(out["features"].float().cpu().numpy())
    return np.concatenate(logits), (np.concatenate(segs) if want_seg else None), np.concatenate(feats)


def load_weights(path: Path) -> DualHeadBrainTumorNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert tuple(ck.get("target_size", (128, 128))) == TARGET_SIZE, f"{path}: different input size"
    assert int(ck.get("preprocessing_version", 1)) == PREPROCESSING_VERSION, f"{path}: different preprocessing"
    m = DualHeadBrainTumorNet(num_classes=3, pretrained=False)
    m.load_state_dict(ck["model_state_dict"])
    return m.eval()


def out_of_fold_scores(deployed, pool_df, prep, oof_dir: Path):
    """Logits, Mahalanobis distances, labels and patient ids for every training-pool slice, each scored by a model
    that never trained on it. Fold 0 -> deployed model; fold k -> oof_dir/fold{k}.pt (trained on the other folds)."""
    img, _, y, pid = load_split(pool_df, prep)
    fold = pool_df["fold"].to_numpy()
    logits = np.zeros((len(y), 3), np.float64)
    maha = np.zeros(len(y), np.float64)
    per_fold, deployed_stats = [], None
    for k in sorted(np.unique(fold)):
        if k == VAL_FOLD:
            model, source = deployed, "deployed model"
        else:
            path = oof_dir / f"fold{k}.pt"
            ck_meta = torch.load(path, map_location="cpu", weights_only=False)
            assert ck_meta.get("fold") == k and ck_meta.get("trained_on_folds") == sorted(set(range(5)) - {k}), path
            del ck_meta
            model, source = load_weights(path), str(path.relative_to(ROOT)).replace("\\", "/")
        held, train = fold == k, fold != k
        _, _, tr_feat = run_model(model, img[train], want_seg=False)
        stats = fit_mahalanobis(tr_feat, y[train], num_classes=3)
        if k == VAL_FOLD:
            deployed_stats = stats  # = the deployed model's own statistics (training folds 1-4)
        lg, _, ft = run_model(model, img[held], want_seg=False)
        logits[held], maha[held] = lg, mahalanobis_score(ft, stats)
        per_fold.append({"fold": int(k), "scored_by": source, "slices": int(held.sum()),
                         "patients": int(len(np.unique(pid[held]))),
                         "accuracy": round(float((lg.argmax(1) == y[held]).mean()), 4),
                         "mahalanobis_p95": round(float(np.quantile(maha[held], OOD_QUANTILE)), 2),
                         "temperature_if_fit_alone": round(fit_temperature(lg, y[held]), 4)})
        print(f"  oof fold {k}: {per_fold[-1]}", flush=True)
        if model is not deployed:
            del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    return logits, maha, y, pid, per_fold, deployed_stats


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    def nll(t):
        logp = logits / t - logsumexp(logits / t, axis=1, keepdims=True)
        return -float(np.mean(logp[np.arange(len(labels)), labels]))
    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


def conformal_qhat(probs: np.ndarray, labels: np.ndarray, alpha: float) -> float:
    """Split conformal (LAC score = 1 - p_true) with the finite-sample correction."""
    n = len(labels)
    scores = 1.0 - probs[np.arange(n), labels]
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def mondrian_qhat(probs: np.ndarray, labels: np.ndarray, alpha: float) -> np.ndarray:
    """Class-conditional split conformal: one LAC threshold per true class, so coverage holds for each class
    (marginal conformal only promises it on average, and on this data under-covered Meningioma)."""
    return np.array([conformal_qhat(probs[labels == c], labels[labels == c], alpha) for c in range(probs.shape[1])])


def prediction_sets(probs: np.ndarray, qhat) -> np.ndarray:
    """Boolean [N, C]: class c is in the set if 1 - p_c <= qhat[c] (qhat scalar or per class), and the top class is
    always in the set (same rule as serving). With per-class thresholds the top class can otherwise be left out, so
    the answer would contradict its own set; adding it can only raise coverage."""
    sets = (1.0 - probs) <= np.broadcast_to(np.asarray(qhat, dtype=float), (probs.shape[1],))
    sets[np.arange(len(probs)), probs.argmax(axis=1)] = True
    return sets


def energy(logits: np.ndarray, t: float) -> np.ndarray:
    return -t * logsumexp(logits / t, axis=1)


def accept_mask(probs, sets, ood_scores, tau, ood_thr):
    return (probs.max(axis=1) >= tau) & (sets.sum(axis=1) == 1) & (ood_scores <= ood_thr)


def choose_tau(probs, sets, energies, labels, e_thr, target):
    """Smallest confidence threshold whose selective accuracy on validation reaches `target`."""
    correct = probs.argmax(axis=1) == labels
    for tau in np.round(np.arange(0.34, 1.0, 0.01), 2):
        acc_mask = accept_mask(probs, sets, energies, tau, e_thr)
        if acc_mask.sum() >= 20 and correct[acc_mask].mean() >= target:
            return float(tau)
    return 0.99


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def dice(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    inter = (pred & gt).sum(axis=(1, 2))
    denom = pred.sum(axis=(1, 2)) + gt.sum(axis=(1, 2))
    return np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0)


def test_metrics(idx, probs, sets, ood_scores, labels, segs, masks, tau, ood_thr):
    p, s, e, y = probs[idx], sets[idx], ood_scores[idx], labels[idx]
    pred = p.argmax(axis=1)
    acc_m = accept_mask(p, s, e, tau, ood_thr)
    per_class_recall = [float((pred[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(3)]
    covered = s[np.arange(len(y)), y]
    per_class_cov = {f"conformal_coverage_{CLASS_NAMES[c].lower()}": float(covered[y == c].mean()) if (y == c).any() else np.nan
                     for c in range(3)}
    per_class_rec = {f"recall_{CLASS_NAMES[c].lower()}": per_class_recall[c] for c in range(3)}
    return {**per_class_cov, **per_class_rec,
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(np.nanmean(per_class_recall)),
        "ece": ece(p, y),
        "conformal_coverage": float(s[np.arange(len(y)), y].mean()),
        "conformal_mean_set_size": float(s.sum(axis=1).mean()),
        "ood_false_rejection": float((e > ood_thr).mean()),
        "selective_coverage": float(acc_m.mean()),
        "selective_accuracy": float((pred[acc_m] == y[acc_m]).mean()) if acc_m.any() else float("nan"),
        "dice_mean": float(dice(segs[idx] > 0.5, masks[idx]).mean()),
    }


def bootstrap(pids, compute, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    unique = np.unique(pids)
    index_by_pid = {p: np.flatnonzero(pids == p) for p in unique}
    point = compute(np.arange(len(pids)))
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_pid[p] for p in chosen])
        for k, v in compute(idx).items():
            samples[k].append(v)
    return {
        k: {"value": round(point[k], 4),
            "ci_low": round(float(np.nanpercentile(samples[k], 2.5)), 4),
            "ci_high": round(float(np.nanpercentile(samples[k], 97.5)), 4)}
        for k in point
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--oof-dir", type=str, default=None,
                    help="v3.1: fit calibration on out-of-fold scores (fold models fold1..fold4.pt in this folder)")
    args = ap.parse_args()
    t0 = time.time()
    global TARGET_SIZE, PREPROCESSING_VERSION
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    TARGET_SIZE = tuple(int(v) for v in ckpt.get("target_size", (128, 128)))
    PREPROCESSING_VERSION = int(ckpt.get("preprocessing_version", 1))
    print(f"checkpoint: {TARGET_SIZE[0]}x{TARGET_SIZE[1]}, preprocessing v{PREPROCESSING_VERSION}")

    df = pd.read_csv(SPLITS_CSV)
    val_df = df[(df["split"] != "test") & (df["fold"] == VAL_FOLD)]
    test_df = df[df["split"] == "test"]
    assert set(val_df.patient_id).isdisjoint(set(test_df.patient_id)), "validation and test share patients"

    prep = MedicalImagePreprocessor(target_size=TARGET_SIZE)
    pool_df = df[df["split"] != "test"]
    assert set(pool_df.patient_id).isdisjoint(set(test_df.patient_id)), "training pool and test share patients"
    model = DualHeadBrainTumorNet(num_classes=3, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    per_fold = None
    if args.oof_dir:
        print(f"Out-of-fold scores on the training pool ({len(pool_df)} slices, {pool_df.patient_id.nunique()} patients)...")
        v_logits, v_maha, v_y, v_pid, per_fold, ood_stats = out_of_fold_scores(model, pool_df, prep, ROOT / args.oof_dir)
        fitted_on = (f"out-of-fold scores from all 5 folds ({len(v_y)} slices, {len(np.unique(v_pid))} patients); "
                     f"fold {VAL_FOLD} scored by the deployed model, folds 1-4 by same-recipe fold models")
    else:
        print(f"Validation fold {VAL_FOLD} ({len(val_df)} slices, {val_df.patient_id.nunique()} patients)...")
        v_img, _, v_y, _ = load_split(val_df, prep)
        train_df = pool_df[pool_df["fold"] != VAL_FOLD]
        tr_img, _, tr_y, _ = load_split(train_df, prep)
        _, _, tr_feat = run_model(model, tr_img, want_seg=False)
        del tr_img
        ood_stats = fit_mahalanobis(tr_feat, tr_y, num_classes=3)
        v_logits, _, v_feat = run_model(model, v_img, want_seg=False)
        v_maha = mahalanobis_score(v_feat, ood_stats)
        fitted_on = f"validation fold {VAL_FOLD} ({len(v_y)} slices, {val_df.patient_id.nunique()} patients)"
    np.savez(OOD_STATS_OUT, **ood_stats)

    print(f"Test ({len(test_df)} slices, {test_df.patient_id.nunique()} patients): read once...")
    t_img, t_mask, t_y, t_pid = load_split(test_df, prep)
    t_logits, t_seg, t_feat = run_model(model, t_img)
    t_maha = mahalanobis_score(t_feat, ood_stats)

    temperature = fit_temperature(v_logits, v_y)
    v_probs, t_probs = softmax(v_logits / temperature, axis=1), softmax(t_logits / temperature, axis=1)
    qhat = conformal_qhat(v_probs, v_y, ALPHA)
    qhat_c = mondrian_qhat(v_probs, v_y, ALPHA)
    v_energy, t_energy = energy(v_logits, temperature), energy(t_logits, temperature)
    e_thr = float(np.quantile(v_energy, OOD_QUANTILE))  # reported for reference; no longer gates decisions
    m_thr = float(np.quantile(v_maha, OOD_QUANTILE))
    v_sets, t_sets = prediction_sets(v_probs, qhat_c), prediction_sets(t_probs, qhat_c)
    t_sets_marginal = prediction_sets(t_probs, qhat)
    tau = choose_tau(v_probs, v_sets, v_maha, v_y, m_thr, TARGET_SELECTIVE_ACC)

    calibration = {
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        "version": "v3.1 (out-of-fold calibration)" if args.oof_dir else "v3 (fold-0 calibration)",
        "fitted_on": fitted_on,
        "temperature": round(temperature, 4),
        "conformal": {"alpha": ALPHA, "score": "1 - p_true (LAC)", "method": "mondrian (class-conditional)",
                      "q_hat": round(qhat, 6),
                      "q_hat_per_class": {CLASS_NAMES[c]: round(float(qhat_c[c]), 6) for c in range(3)},
                      "calibration_counts": {CLASS_NAMES[c]: int((v_y == c).sum()) for c in range(3)}},
        "ood": {"method": "mahalanobis",
                "score": "squared Mahalanobis distance of the 512-d embedding to the nearest class mean "
                         "(class means + shared shrunk covariance from training folds 1-4)",
                "mahalanobis_threshold": round(m_thr, 4),
                "ood_stats_sha256": hashlib.sha256(OOD_STATS_OUT.read_bytes()).hexdigest(),
                "definition": f"{int(OOD_QUANTILE * 100)}th percentile of the calibration-set Mahalanobis distance",
                "energy_threshold_reference": round(e_thr, 4)},
        "selective": {"confidence_threshold": tau, "target_validation_accuracy": TARGET_SELECTIVE_ACC,
                      "rule": "accept if max prob >= threshold AND singleton conformal set AND Mahalanobis <= OOD threshold"},
        "preprocessing": {"resize": f"cv2.INTER_AREA to {TARGET_SIZE[0]}x{TARGET_SIZE[1]}",
                          "version": PREPROCESSING_VERSION,
                          "normalize": ("(x - imagenet_mean)/imagenet_std on [0,1] image" if PREPROCESSING_VERSION >= 2
                                        else "(x/255 - imagenet_mean)/imagenet_std on [0,1] image (v1 double-scaling)")},
    }
    CALIBRATION_OUT.write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")

    uncal_probs = softmax(t_logits, axis=1)
    results = bootstrap(
        t_pid,
        lambda idx: test_metrics(idx, t_probs, t_sets, t_maha, t_y, t_seg, t_mask, tau, m_thr),
        args.bootstrap,
    )
    marginal = bootstrap(
        t_pid,
        lambda idx: {k: v for k, v in test_metrics(idx, t_probs, t_sets_marginal, t_maha, t_y, t_seg, t_mask, tau, m_thr).items()
                     if k.startswith("conformal")},
        args.bootstrap,
    )
    summary = {
        "description": "2D slice model: calibration fit on held-out training-pool data (see calibration.fitted_on), metrics on the untouched test split",
        "calibration": calibration,
        "test_set": {"slices": int(len(t_y)), "patients": int(len(np.unique(t_pid)))},
        "bootstrap": {"unit": "patient", "replicates": args.bootstrap, "interval": "95% percentile"},
        "test_metrics": results,
        "test_conformal_marginal_reference": marginal,
        "test_ece_before_temperature": round(ece(uncal_probs, t_y), 4),
        "calibration_folds": per_fold,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    METRICS_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Benchmark-format report (precision / recall / F1 / AUROC / confusion / IoU) from the same single test pass.
    from src.training.metrics import compute_clinical_metrics

    bench = compute_clinical_metrics(y_true=t_y, y_pred=t_probs.argmax(axis=1), y_probs=t_probs,
                                     pred_masks=t_seg, true_masks=t_mask.astype(np.float32))
    BENCHMARK_OUT.write_text(json.dumps({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint_sha256": calibration["checkpoint_sha256"],
        "recipe": ckpt.get("recipe"),
        "validation_fold": VAL_FOLD,
        "held_out_test_results": bench,
    }, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"calibration": calibration, "test_metrics": results}, indent=2))


if __name__ == "__main__":
    main()
