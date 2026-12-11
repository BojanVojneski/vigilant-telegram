# Threshold and class-weight experiments

The per-emotion threshold maximizes that label's F0.5 on dev. Labels with
fewer than 30 positive dev examples use the shared threshold
(0.250) to reduce threshold overfitting. The balanced
class-weight model uses the selected C and n-gram range; its shared threshold
is selected by macro-F0.5 on dev. Test was evaluated only after these rules
were fixed. The comparison is exploratory and does not make the test set
available for further tuning.
