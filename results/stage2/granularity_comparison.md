# Granularity comparison

The same fixed model scores and the same threshold are evaluated after
collapsing true and predicted labels. The six Ekman classes exclude neutral,
because the supplied Ekman mapping has no neutral category; rows with only a
neutral label therefore have no positive Ekman category. Coarser scores may
increase because errors between sibling emotions disappear after remapping;
they are not directly interchangeable with the 28-label scores.
