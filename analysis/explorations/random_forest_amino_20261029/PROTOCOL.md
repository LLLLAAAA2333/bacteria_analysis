# Random forest versus Ridge: fixed source-held-out comparison

2026-10-29. The investigator requests a nonlinear random-forest comparison
with the existing Ridge predictions for 1-Methylhistidine and Citrulline.
These specifications are fixed before fitting or inspecting forest results.

## Matched data and prediction question

Reuse the same 106-strain training pool, five outer source groups, saved inner
source partitions, and 52 eligible outer-test strains from nine known genera.
Keep the same screened neural amplitudes and their training-only temporal
templates. Each inner split must use its own cached templates, identified by
the exact inner-training strain IDs. Preserve raw data, existing results,
Notebooks, and formal poster files.

Targets are the saved relative log2 chemical coordinates: each reported
chemical log2 level minus the mean log2 level of all 149 measurement families.
Fit each target separately. Primary comparison uses all 13 neurons; the
prespecified ADF-only comparison asks whether allowing a nonlinear single-
neuron relationship changes the result. No partner chemical is supplied.
No additional chemical, neuron subset, response window, or nonlinear model
family will be selected in this run.

## Matching the genus baseline

In every inner and outer training split, subtract training same-genus means
from the neural amplitudes and the chemical target. Fit a forest to the
within-genus target using the centered amplitudes, with a shared nonlinear
function across genera. Predict a held-out strain using training-only neural
centering, then add back its training-genus chemical mean:

    prediction = training_genus_mean_y + forest(x - training_genus_mean_x)

No held-out chemical values or held-out group means enter fitting or tuning.
This is residual prediction conditional on a known genus. It is not a test
of an entirely unseen genus or a forest with learned genus-specific curves.
Tree predictions are averages of training target residuals and do not
extrapolate beyond their training residual range. The forest correction need
not be zero at zero-centered neural input. No post-hoc test calibration is used.

## Forest configuration and nested tuning

Use sklearn RandomForestRegressor with 500 trees, squared_error criterion,
bootstrap=True, max_samples=None, min_samples_split=2, and n_jobs=1.
The primary random seed is 20261029. Use the same seed across parameter
candidates so candidate comparisons are not selected across random seeds.

The fixed grid is min_samples_leaf in {2, 5, 10}, max_depth in {2, None}, and
max_features in {0.5, 1.0} for all 13 neurons or {1.0} for ADF only. Thus there
are 12 and 6 forest configurations. Include the training-genus-mean-only
candidate as a zero neural correction, analogous to the infinite penalty in
the existing Ridge grid. No additional shrinkage parameter is introduced.

Select one configuration per outer fold, target and input set by the summed
squared error on all eligible inner-held-out strains, matching the Ridge
selection objective and inner evaluation identities. Ties within
1e-12 * max(1, minimum inner SSE) favor the baseline first, then larger leaf
size, shallower depth, and smaller max_features, in that order. Refit the
selected configuration on the complete outer training split. The outer test
target is used only for evaluation after the model and parameters are fixed.

Reproduce the existing Ridge fits with their unchanged lambda grid and exact
inner splits, and verify against previously saved predictions and penalties.
For forest Monte Carlo sensitivity, refit the selected outer configurations
with seeds 20261030 and 20261031; do not retune or select among these seeds.
Report this as seed sensitivity, not an independent-data confidence interval.

## Evaluation and presentation

Primary metrics: paired held-out RMSE, MAE, squared-error reduction relative
to the same training-genus-mean baseline, and random-forest error change
relative to the matched Ridge model. Report pooled strain-equal results,
source-equal and genus-equal summaries, and all source/genus subgroup metrics
with support counts. These are descriptive comparisons; five overlapping
training folds do not supply five independent experimental replications.

Secondary high/low evaluation keeps the previous labels: observed chemical
level > its training-genus mean is positive; prediction > that same mean is
predicted positive. Collapse absolute margins <=1e-12 log2 units to zero.
Compute ROC AUC, AP, balanced accuracy and confusion counts without selecting
a test threshold. Report continuous error alongside ranking metrics. Keep
all selected null-baseline states and all unfavorable forest results.

Show matched model error and source-level differences as main figures; use
ROC/PR curves and predicted-versus-observed deviations as supporting displays.
Use English figure text, concise external captions, and PNG/PDF/SVG exports.
No feature-importance or mechanistic follow-up is part of this comparison.

## Verification

Hash-check the saved inputs and previous deliveries before and after running.
Verify source, date and animal separation in every distinct split; identical
evaluation strains, targets, baselines and inner identities; and fold-local
feature training IDs. Independently reconstruct forest predictions by
traversing saved trees and averaging leaf values. Recompute inner SSE and
parameter choice from saved inner predictions. Check baseline fallback,
unknown-genus rejection, centering and absence of outer-target access with
small synthetic cases. Save selected models, all inner tuning predictions,
parameters, source identities, scores, software versions and executable code.

Method reference: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html).
