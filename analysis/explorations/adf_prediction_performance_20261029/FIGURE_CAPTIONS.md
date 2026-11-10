# Figure captions

All figures use the same 52 source-held-out strains from nine genera and five
source groups. Models and preprocessing were fitted within the saved training
partitions. No model is fitted or threshold optimized in this display analysis.
Targets are log2 reported chemical levels minus the mean log2 level of all 149
measurement families. The candidates were selected during prior exploration
of this cohort; these are not results from an independent discovery-validation
cohort. Each figure is provided as PNG, PDF and SVG.

**Figure 1 — Confusion matrices.** Rows are observed classes and columns are
predicted classes. “Above” means strictly above the saved outer-training
same-genus mean for that strain; “At / below” includes equality. The same
reference and labels are used for both models. Each cell shows a strain count
and the percentage of its observed-class row. Positive/negative supports are
17/35 for 1-Methylhistidine and 29/23 for Citrulline. These are secondary
high/low decisions from continuous regressors, not chemical-identity classes.
File: figures/confusion_matrices.

**Figure 2 — ROC and precision-recall curves.** Scores are predicted chemical
deviations from the corresponding outer-training same-genus mean, in log2
units. Curves pool the saved predictions across the five source groups.
Circles mark the fixed score > 0 operating point used in Figure 1. The ROC
diagonal is the no-discrimination reference; horizontal PR reference lines
show each target's positive prevalence. AUC is ROC area; AP is non-interpolated
average precision. Tied scores are handled as groups. Scores are not
probabilities. Source- and genus-specific metrics with support counts are
provided in the accompanying tables rather than treating strains as
independent replicates for confidence intervals. File: figures/roc_pr_curves.

**Figure 3 — Continuous held-out predictions.** Each point is one strain.
Both axes subtract the same outer-training same-genus chemical mean, making
zero the fixed high/low threshold. Dashed lines indicate exact prediction,
not fitted regression lines. Axis limits and aspect ratios are identical
between models within a chemical; the two chemicals have different ranges.
RMSE is calculated on the original relative chemical coordinate and is
unchanged by subtracting a shared reference. File: figures/regression_predictions.

**Figure 4 — Absolute-error cumulative distributions.** Curves show the
fraction of the 52 held-out strains with absolute chemical prediction error
at or below each horizontal-axis value. The genus-mean baseline, ADF-only
model and 13-neuron model use identical strains. Curves further left at a
given cumulative fraction indicate smaller errors at that quantile; crossings
indicate that this ordering need not hold at every quantile. Both panels show
the full error range, with different horizontal scales.
File: figures/error_ecdf.

**Figure S1 — Conditional confusion matrices.** The partner-only model uses
genus and the measured other chemical; the second model also uses ADF. The
partner is Citrulline when predicting 1-Methylhistidine and vice versa. All
models use the same class labels and training-genus threshold as Figure 1.
Both conditional models require the observed partner at evaluation time.
Counts and row percentages follow Figure 1.
File: supporting_figures/conditional_confusion_matrices.

**Figure S2 — Conditional ROC and precision-recall curves.** Curves compare
the partner-only and partner-plus-ADF predictions on the same high/low task
as Figure 2. The score reference remains the training-genus mean, not the
partner-model prediction. Thus the curves evaluate total conditional-model
performance and do not directly quantify the incremental ADF contribution.
The latter is assessed using the paired regression errors in the accompanying
report. A lower squared error need not imply better rank discrimination.
File: supporting_figures/conditional_roc_pr_curves.

References: [ROC score and threshold definitions](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
and [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
