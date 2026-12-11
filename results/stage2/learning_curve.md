# Learning curve

Each subset uses the selected model's C, n-gram range, and decision threshold.
All scores are on dev; test was not used. Random subsets reserve at least one
training example for each emotion, then sample the remaining rows uniformly.
The 100% point has one unique training set, so its band is zero and should not
be read as an uncertainty estimate. Bands at other fractions show ±1 sample
standard deviation from three runs.
