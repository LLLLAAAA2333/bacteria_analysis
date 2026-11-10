# XGBoost comparison figure captions

All figures use the same 52 source-held-out strains from nine genera represented
in training. Each of five outer folds excludes a complete source group; eligible
inner validation samples and fold-specific neural templates match the preceding
Ridge and random-forest comparison. Chemical levels are reported log2 levels
minus the sample mean across 149 measurement families. All predictions include
the corresponding training-genus chemical mean. This comparison concerns new
sources in known genera. The two candidates were identified in earlier analyses
of the same cohort. Colors consistently identify Ridge, random forest and
XGBoost as blue, teal and ochre. All six figures are provided as PNG, PDF and SVG.

**Figure 1. Does boosting improve chemical prediction?**
`figures/model_error_comparison`

Pooled held-out RMSE for 1-Methylhistidine and Citrulline, using either all
13 neural amplitudes or ADF alone. Smaller values indicate better continuous
predictions. Dashed vertical lines show the training-genus-mean baseline.
The chemical panels use different horizontal scales, both starting at zero;
point offsets only separate model labels. Each model-target-input combination
uses the same 52 strains, with equal strain weights. These are descriptive
out-of-fold errors; the display does not supply confidence intervals or
independent fold replicates.

**Figure 2. XGBoost gains vary across sources.**
`figures/source_error_comparison`

Reduction in squared error when replacing Ridge or random forest with XGBoost,
holding the chemical, neural inputs and evaluation strains fixed. Each point
equals 100 × (1 − XGBoost SSE / comparator SSE); positive values favor XGBoost.
The five individual sources contain 9, 7, 16, 12 and 8 evaluated strains.
Pooled points use errors from all 52 strains, rather than averaging the five
source percentages. Both input panels share a vertical scale within a chemical.
Training sets overlap between folds, so source points are not independent
replicates. All sources are shown without performance-based selection.

**Figures S1 and S2. High and low chemical ranking.**
`supporting_figures/roc_pr_all` and `supporting_figures/roc_pr_adf`

ROC and precision-recall curves for all 13 neurons and ADF alone, respectively.
The positive label is an observed chemical level above the training-genus mean;
the ranking score is predicted level minus that same mean. Observed and predicted
margins with absolute value at most 1e−12 log2 units are treated as zero.
Markers show the fixed score > 0 decision, with zero assigned to the lower class.
ROC diagonals indicate chance ranking; PR horizontal lines show positive-label
prevalence, 17/52 for 1-Methylhistidine and 29/52 for Citrulline. AP is calculated
by recall-weighted precision steps, not trapezoidal interpolation. The models
are regressors tuned on inner squared error; no classification threshold was
chosen using the outer test data. These pooled curves use all eligible strains,
and the axes share the same ranges across models and chemicals.

**Figures S3 and S4. Continuous chemical predictions.**
`supporting_figures/predictions_all` and `supporting_figures/predictions_adf`

Observed versus predicted deviations from the training-genus chemical mean for
all 13 neurons and ADF alone, respectively. Each point represents one of the
52 held-out strains; every evaluated strain is shown. The dashed line indicates
perfect prediction, and zero reference lines indicate the genus-mean baseline.
Axes have equal units and common ranges across algorithms within each chemical.
Displayed RMSE is the pooled continuous error, unchanged by subtracting the same
baseline from both coordinates. No regression line, post-hoc calibration or
outer-test adjustment is fitted to these points.
