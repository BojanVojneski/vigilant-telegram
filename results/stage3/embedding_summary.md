# Sentence-embedding baseline

The `all-MiniLM-L6-v2` embeddings plus one-vs-rest logistic regression
selected `C=5` and threshold `0.225` using development macro-F0.5. On the
fixed test split, macro-F1 is **0.370** (95% row-bootstrap CI **0.345–0.390**)
and micro-F1 is **0.501** (95% CI **0.490–0.511**).

The existing TF-IDF model scores macro-F1 **0.423** (95% CI **0.395–0.444**)
and micro-F1 **0.542** (95% CI **0.531–0.553**). On this run the embedding
model is 5.2 macro-F1 points lower; this does not establish that embeddings
are generally inferior, only that this tested configuration did not improve
on this TF-IDF baseline.

Encoding train/dev data and searching three C values took about 280 seconds
on CPU. The model requires the external encoder weights (about 86.6 MB in
float32) plus a small classifier artifact (about 0.05 MB). TF-IDF training
time was not recorded in its original run, so a speed ratio is not reported.
The dense embedding dimensions are less directly interpretable than TF-IDF
word coefficients.

This project uses the TF-IDF and sentence-embedding models as the Stage 3
comparison. This release's model conclusions apply to the tested
configurations, not to all embedding methods.
