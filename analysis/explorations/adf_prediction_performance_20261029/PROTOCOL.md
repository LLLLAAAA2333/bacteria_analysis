# Held-out prediction performance: fixed display rules

2026-10-29. The requested deliverables are confusion matrices and performance
curves for the ongoing ADF analysis. This protocol is written before computing
the new binary metrics. Reuse saved predictions; no new fitting, feature
selection, threshold optimization, or tuning is performed.

## Fixed comparisons and evaluation set

The primary targets are 1-Methylhistidine (M) and Citrulline (C), expressed as
log2 reported chemical level minus the mean log2 level of all 149 measurement
families. Compare ADF alone with all 13 neurons. Use the same 52 known-genus
strains from nine genera and five held-out source groups as the previous
analysis. Each strain's prediction and same-genus mean come from training
data excluding its source group. This is known-genus, new-source evaluation,
not a test on previously unseen genera. The candidates were identified in
this cohort; these displays remain exploratory evaluation of that selection.

Supporting displays compare genus + measured partner chemical with genus +
measured partner chemical + ADF. These predictions require the other chemical
at evaluation time. They answer the conditional-information question and are
not neural-only predictions. All comparisons retain all 52 strains.

## Binary interpretation

The original task is regression. For a secondary high/low interpretation,
define b as each strain's saved outer-training same-genus mean, d = observed
minus b, and s = predicted minus b. The positive class is strictly above b
(d > 0); the negative class is at or below b. Predicted positive means s > 0.
Collapse absolute margins <= 1e-12 log2 units to zero for both d and s before
classification and ranking, to avoid assigning meaning to numerical roundoff.
All models for a target share exactly the same b and true labels. Neither a
whole-dataset median nor any test-derived optimal threshold is used. These
classes are relative chemical levels, not chemical identities or presence.

The scores s are continuous regression deviations, not probabilities. ROC and
precision-recall (PR) curves sweep these scores. Plot the fixed zero-cutoff
operating point from the confusion counts, respecting the strict > rule and
ties. Average precision (AP) uses recall-weighted precision steps, not
trapezoidal PR area. AUC and balanced accuracy are undefined for a one-class
subgroup; AP is left undefined if there are no positive examples. Precision
is undefined when no positive prediction is made. Preserve missing values.

## Metrics, curves and uncertainty

Save counts, row-normalized confusion matrices, accuracy, balanced accuracy,
sensitivity, specificity, precision, F1, ROC AUC, AP, class support, zero-margin
counts, and distinct-score counts. Export complete ROC/PR coordinates. Report
these metrics pooled and separately by source group and genus with support
counts, without claiming that tiny subgroups provide stable estimates.

Keep the continuous task visible using observed-versus-predicted deviations
from b, RMSE, MAE, and absolute-error empirical cumulative distribution curves.
Include the genus-mean baseline in error curves. Squared-error improvement
uses that same genus baseline; conditional improvement additionally uses the
partner-only baseline. Never relabel this improvement as conventional R2.

No epoch loss curve is available for these closed-form Ridge regressions.
Do not invent one or refit models solely to create training curves. No
independent-replicate confidence intervals are constructed from the correlated
strains or five source groups. The subgroup tables describe heterogeneity.

## Verification and provenance

Hash-check the prior result manifests before and after analysis. Check sample
identity and target/baseline agreement across models, reproduce the previous
RMSE and gains, and compare ADF-only predictions with the later independently
saved reference. Verify binary metrics using independent count/rank
calculations (including score ties), confusion row totals, curve endpoints,
and fixed operating points. Retain full per-strain scores, plot coordinates,
inputs and parameters. Save PNG/PDF/SVG figures with English labels and
external captions. Keep existing results, raw data, and Notebooks unchanged.

Method references: [ROC scores and thresholds](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)
and [average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
