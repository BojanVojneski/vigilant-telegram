# Score calibration

Per-emotion Platt scaling is fitted on half the development data; the other
half selects thresholds by macro-F0.5. This reduces the data available for
threshold selection. Labels with fewer than 10 positives or negatives in the
calibration half use uncalibrated scores. The test split is used only for the
final before/after comparison and reliability curves; it does not select
calibrators or thresholds. Calibration does not guarantee that scores are
psychological probabilities.
