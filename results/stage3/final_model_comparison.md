# Final model comparison

All F1 values use the same fixed test split. Intervals are 95% row-bootstrap
percentile intervals. Hyperparameters and thresholds were chosen on dev.
TF-IDF training time was not recorded during its original run. Model size
means the serialized TF-IDF artifact and the encoder parameter estimate
plus classifier for embeddings; these are useful deployment-size
estimates, not identical serialization measures. The sentence encoder
weights are downloaded separately and are not stored in this repository.

| Model | Macro_F1 | Macro_F1_95_CI | Micro_F1 | Micro_F1_95_CI | Training_time_seconds | Model_size_MB | Explainable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + logistic regression | 0.423 | [0.395, 0.444] | 0.542 | [0.531, 0.553] |  | 3.064 | High: word-level coefficients |
| Sentence embeddings + logistic regression | 0.370 | [0.345, 0.390] | 0.501 | [0.490, 0.511] | 279.844 | 86.695 | Limited: dense embedding dimensions |
