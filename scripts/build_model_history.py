"""
Writes reports/metrics/model_history.json: test-split metrics of each deployed slice model, oldest first.

Both entries are measured on the same untouched 474-slice / 35-patient test split, each with its own
validation-fitted calibration. The v2 numbers come from the archived reports of the 128 px model
(models/archive/v2_128/, kept locally); the v3 numbers from the current reports.

    python scripts/build_model_history.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "models/archive/v2_128"
METRICS = ROOT / "reports/metrics"
OUT = METRICS / "model_history.json"
KEYS = ["accuracy", "balanced_accuracy", "conformal_coverage", "selective_accuracy", "selective_coverage", "dice_mean", "ece"]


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
    v2 = entry(
        "neurovision-dualhead-v2", "v2",
        "128 px · 8 epochs on CPU · frozen early layers · double-scaled input · marginal conformal",
        load(ARCHIVE / "slice_calibration.json"), load(ARCHIVE / "benchmark_results.json"), load(ARCHIVE / "test_explorer.json"),
    )
    cal = load(METRICS / "slice_calibration.json")
    bench = load(METRICS / "benchmark_results.json")
    recipe = bench.get("recipe") or {}
    v3 = entry(
        "neurovision-dualhead-v3", "v3",
        f"{recipe.get('size', 256)} px · {recipe.get('epochs', 40)} epochs on GPU · full fine-tune · fixed input scaling · "
        "class-conditional conformal",
        cal, bench, None,
    )
    OUT.write_text(json.dumps({
        "description": "Same test split (474 slices, 35 patients) for every model; calibration fitted on validation fold 0 each time.",
        "models": [v2, v3],
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([v2, v3], indent=2))


if __name__ == "__main__":
    main()
