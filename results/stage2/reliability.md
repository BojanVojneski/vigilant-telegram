# Inter-rater reliability

Binary nominal Krippendorff alpha was computed per emotion from the raw
GoEmotions item-rater rows. The reliability matrix is shaped raters by items;
unrated item-rater combinations are represented as NaN, as documented by the
`krippendorff` package. Package version: 0.9.0.

Model agreement is measured only on the held-out test comments and only when
the raw ratings have a strict binary majority. Human agreement compares each
individual rating to the majority of the other raters, excluding ties to avoid
the inflation caused by including a rater in their own reference majority.
These agreement values are not interchangeable with classifier accuracy.
Plain agreement can be dominated by the negative class, so balanced agreement
is also reported and used for the descriptive correlation.

Spearman rho between alpha and model/majority balanced agreement: 0.766 (p=2e-06).

This is descriptive evidence about rating consistency, not proof that model
errors are caused by label noise. Raw comment text, item IDs, and rater IDs are
not written to the output directory.
