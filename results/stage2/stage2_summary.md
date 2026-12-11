# Stage 2 results

The fixed TF-IDF model scores macro-F1 **0.423** and micro-F1 **0.542** on
5,427 test comments. A 1,000-draw row bootstrap gives 95% percentile intervals
of **0.395–0.444** for macro-F1 and **0.531–0.553** for micro-F1.

The model's 28-emotion macro-F1 is 0.423, versus 0.503 after collapsing to six
Ekman categories and 0.574 at four sentiment groups. Ekman excludes neutral;
the coarser scores are not directly comparable because disagreements among
constituent emotions disappear. At sentiment granularity, VADER's macro-F1 is
0.444, 0.130 below VerA's 0.574. VADER cannot predict the ambiguous group, so
this is a limited lexicon baseline, not evidence that the learned model
outperforms every non-ML approach.

The dev-only learning curve rises from 0.280 macro-F1 at 10% of training data
to 0.420 at 100%. This suggests performance may still benefit from more
training data; the single full-data run has no uncertainty band.

Rare-label test intervals are wide: nervousness (23 positives) has F1 0.125
with a 95% interval of 0.000–0.286; grief (6 positives) spans 0.000–0.800.
This supports caution around individual rare-label scores.

Inter-rater alpha is variable (for example, 0.126 for nervousness and 0.715
for gratitude). Alpha and the model's class-balanced agreement with strict
test-set majorities have Spearman rho 0.766 (p=0.000002) across 28 labels.
This is descriptive association, not proof that disagreement causes model
errors; labels are not independent and reliability does not define emotional
truth.

Per-emotion thresholds raised macro precision from 0.514 to 0.526, while
macro-F1 fell from 0.423 to 0.417 and recall fell from 0.382 to 0.368.
Balanced class weights and Platt calibration did not improve macro-F1 in
these experiments. Calibration used half of dev for fitting and the other half
for threshold selection. These choices should not be retuned against test.
