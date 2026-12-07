"""
Writes reports/metrics/model_history.json: test-split metrics of each deployed slice model, oldest first.

Every entry is measured on the same untouched 474-slice / 35-patient test split, and no calibration was ever fitted
on it. Archived reports are kept locally in models/archive/:
- v2_128   : the 128 px model (8 CPU epochs, double-scaled input, marginal conformal).
- v3_fold0 : the v3 weights with every threshold fitted on validation fold 0 only.
The current reports are v3.1: the same v3 weights, calibrated on out-of-fold scores from all five folds.

    python scripts/build_model_history.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "models/archive"
METRICS = ROOT / "reports/metrics"
OUT = METRICS / "model_history.json"
KEYS = ["accuracy", "balanced_accuracy", "conformal_coverage", "selective_accuracy", "selective_coverage", "dice_mean",
        "ece", "ood_false_rejection"]


def entry(model_id, label, summary, cal, bench, explorer):
    tm = cal["test_metrics"]
    test = {k: tm[k]["value"] for k in KEYS if k in tm}
    test["macro_f1"] = round(bench["held_out_test_results"]["overall"]["macro_f1"], 4)
    test["recall_meningioma"] = round(bench["held_out_test_results"]["per_class"]["Meningioma"]["recall"], 4)
    if "conformal_coverage_meningioma" in tm:
        test["conformal_coverage_meningioma"] = tm["conformal_coverage_meningioma"]["value"]
    elif explorer:
        test["conformal_coverage_meningioma"] = explorer["analysis"]["per_class"]["Meningioma"]["conformal_coverage"]
    return {"model_id": model_id, "label": label, "summary": summary, "test": test}


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    v2 = ARCHIVE / "v2_128"
    models = [entry(
        "neurovision-dualhead-v2", "v2",
        "128 px · 8 epochs on CPU · frozen early layers · double-scaled input · marginal conformal",
        load(v2 / "slice_calibration.json"), load(v2 / "benchmark_results.json"), load(v2 / "test_explorer.json"),
    )]
    cal = load(METRICS / "slice_calibration.json")
    bench = load(METRICS / "benchmark_results.json")
    recipe = bench.get("recipe") or {}
    trained = (f"{recipe.get('size', 256)} px · {recipe.get('epochs', 40)} epochs on GPU · full fine-tune · "
               "fixed input scaling")
    v3 = ARCHIVE / "v3_fold0"
    oof = "out-of-fold" in cal["calibration"].get("fitted_on", "")
    if oof and (v3 / "slice_calibration.json").exists():
        models.append(entry("neurovision-dualhead-v3", "v3", f"{trained} · thresholds fitted on fold 0",
                            load(v3 / "slice_calibration.json"), load(v3 / "benchmark_results.json"), None))
    models.append(entry(
        "neurovision-dualhead-v3", "v3.1" if oof else "v3",
        "same weights · thresholds fitted on out-of-fold scores from all 5 folds" if oof else trained,
        cal, bench, None,
    ))
    OUT.write_text(json.dumps({
        "description": "Same test split (474 slices, 35 patients) for every entry; calibration never fitted on test.",
        "models": models,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(models, indent=2))


if __name__ == "__main__":
    main()
