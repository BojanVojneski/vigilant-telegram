# Bootstrap confidence intervals

Rows are resampled with replacement, preserving each comment's full
multi-label vector. Intervals are percentile 95% intervals from 1,000
resamples (or the explicitly requested count). F1 for a label absent from a
bootstrap draw is assigned zero, matching the reported zero-division rule.
Rare labels therefore have wider and sometimes asymmetric intervals.
