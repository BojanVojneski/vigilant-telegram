# Error analysis

This review covers 15 fixed-test errors selected as five false-positive
examples, five false-negative examples, and five examples involving a rare
emotion. These groups are selected examples, not estimates of error
frequency. The private candidate file maps the review numbers to their
original comments; it contains raw text and IDs and is gitignored. The table
below deliberately omits both.

## Emotion overlap and extra labels

| Review | Label difference | Likely explanation |
|---:|---|---|
| 1 | sadness missed; love and remorse added | A multi-clause comment contains distinct emotional cues; TF-IDF associates apology and affection words with labels beyond the annotated sadness. |
| 2 | disgust added to admiration | Contradictory positive and negative wording can trigger several learned associations; irony and annotation ambiguity are plausible. |
| 3 | excitement missed; admiration and optimism added | Closely related positive emotions are difficult to separate from a short sports-oriented expression. |
| 4 | admiration added to gratitude | Congratulatory language overlaps with both appreciation and praise. |
| 5 | neutral added to sadness | The classifier's neutral score can cross the shared threshold alongside a non-neutral label. |
| 11 | embarrassment added to disapproval | Negative judgment wording overlaps with embarrassment-related terms, creating a false positive. |
| 13 | pride added to admiration | Praise and pride often co-occur in language, but only admiration was annotated here. |

## Implicit meaning and missing cues

| Review | Label difference | Likely explanation |
|---:|---|---|
| 6 | remorse missed | The apology is qualified by surrounding context; a bag-of-words model cannot represent the full conversational intent well. |
| 7 | annoyance and disapproval missed | An indirect idiom and reference-dependent wording provide weak direct lexical evidence. |
| 8 | curiosity missed | The question is explicit, but the model ranks admiration above curiosity; the labels are not interchangeable. |
| 9 | fear missed | A morally alarming topic does not necessarily contain the fear vocabulary learned by the model. |
| 10 | amusement missed | The text explicitly frames itself as joking while criticizing others; sarcasm and tone may be inconsistently labeled. |

## Rare-label instability

| Review | Label difference | Likely explanation |
|---:|---|---|
| 12 | embarrassment missed | The embarrassment cue is contextual and the class has few test examples, so its decision boundary is unstable. |
| 14 | pride missed | The self-description may be ironic; pride has limited support and is easy to miss at the shared threshold. |
| 15 | curiosity and embarrassment missed | The comment relies on conversational context and both labels are subtle; embarrassment is especially rare. |

## Takeaway

The examples show three recurring limits: related emotions overlap, short
texts often require context or sarcasm interpretation, and rare labels are
unstable. Some disagreement may reflect annotator subjectivity rather than
only model failure. The selected cases support qualitative error analysis,
not a claim that these causes account for a measured share of all errors.
