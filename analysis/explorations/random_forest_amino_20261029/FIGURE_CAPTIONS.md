# Figure captions

All figures use the same 52 source-held-out strains from nine known genera
and five source groups. Chemical targets are log2 reported levels minus the
mean log2 level of all 149 measurement families. Neural amplitudes use the
same screened features as the preceding Ridge analysis. Outer and inner
source partitions, eligible validation strains and fold-local temporal
templates are unchanged. Forest parameters are selected separately for each
target, input set and outer fold using inner-held-out squared error. All
figures use the prespecified primary forest seed, 20261029. Alternative seeds
are recorded separately and are not used to select a model for display.

**Figure 1 — Matched held-out prediction errors.** Points show pooled RMSE
for Ridge and random forest with all 13 neurons or ADF alone. Connecting
segments identify models evaluated on the same strains, not uncertainty
intervals. The vertical dashed line is the training-genus-mean baseline.
Both methods predict deviations from the same training-genus mean and add
that reference back. Lower RMSE is better. The two chemical panels use
different horizontal scales, both starting at zero. File:
figures/model_error_comparison.

**Figure 2 — Source-specific change in error.** Each circle is one held-out
source group; the diamond pools all 52 strains. The vertical coordinate is
100 x (1 - forest SSE / Ridge SSE) within the displayed source or pooled
evaluation set. Positive values favor the forest; negative values favor
Ridge. Pooled gain is computed from the pooled sums of squared errors and
is not the arithmetic mean of source gains. Source sample counts are shown.
Vertical scales match across the two input sets within each chemical, but
differ between chemicals. These points are descriptive subgroup results,
not independent experimental replicates or confidence intervals. File:
figures/source_error_comparison.

**Figures S1 and S2 — ROC and precision-recall curves.** Separate figures
compare Ridge and forest using 13 neurons and ADF alone, respectively. The
positive class is an observed chemical level strictly above the outer-
training same-genus mean. Scores are the predicted deviations from that
same reference, not probabilities. Curves pool saved outer-held-out
predictions. Symbols mark the fixed score > 0 operating point; ROC diagonal
and PR prevalence lines provide references. AUC is ROC area and AP is
non-interpolated average precision. The labels, thresholds and sample set
are identical between methods. Files: supporting_figures/roc_pr_all and
supporting_figures/roc_pr_adf.

**Figures S3 and S4 — Continuous predictions.** Separate figures compare
13-neuron and ADF-only predictions. Each point is one held-out strain. Both
observed and predicted values subtract the same training-genus mean.
Dashed lines indicate exact prediction and are not fitted calibration lines.
Axis limits and aspect ratios match between algorithms within a chemical;
chemical panels have different ranges. Forest predictions average training
residuals and do not extrapolate beyond the training residual range. Files:
supporting_figures/predictions_all and supporting_figures/predictions_adf.

The two chemicals and ADF were identified during earlier exploration of the
same cohort. These figures compare model generalization under fixed source
holdout; they do not provide an independent validation cohort or establish
causal molecular recognition. All models, negative results, subgroup metrics
and random-seed sensitivity results are retained in the accompanying tables.
