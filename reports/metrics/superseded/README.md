# Superseded results

`selective_risk_coverage_calibration.json`: the selective-prediction threshold was chosen on the test set
itself, and the conformal threshold was never calibrated (it used a hard-coded default). Its 98.9% selective
accuracy is therefore optimistic. Replaced by `reports/metrics/slice_calibration.json`, where temperature,
conformal and OOD thresholds are fit on validation fold 0 and the test split is used only for reporting.
