# Baseline comparison

Metrics are calculated on the fixed GoEmotions test split. VADER is evaluated
only against the four sentiment groups; its three-way lexicon output is not
presented as a 28-emotion classifier. Ambiguous sentiment is not predicted by
VADER. The majority baseline always predicts neutral.

An improvement over VADER is evidence against this particular lexicon
baseline, not proof that all learned features are useful or that predictions
represent a writer's true emotion.
