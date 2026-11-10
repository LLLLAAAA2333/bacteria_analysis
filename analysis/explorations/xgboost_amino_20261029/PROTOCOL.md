# XGBoost, Ridge and random forest: fixed source-held-out comparison

2026-10-29. The investigator requests XGBoost using the same outer source
holdout and inner tuning design, compared with the saved Ridge and random-
forest predictions for 1-Methylhistidine and Citrulline. The following
choices are fixed before fitting or inspecting XGBoost results.

## Matched samples and coordinates

Keep the 106-strain training pool, five outer source groups, saved inner
source partitions, and the same 52 evaluated strains from nine known genera.
Reuse screened neural amplitudes with the exact training-only temporal
templates for each outer and inner split. The input sets remain all 13
neurons (primary) and ADF only (prespecified single-neuron comparison).
Targets remain the saved relative log2 chemical levels: reported chemical
log2 level minus the mean log2 level of all 149 measurement families. Fit
each chemical separately. No measured partner chemical is supplied.

Center both the neural features and target using training same-genus means
inside every split. Fit XGBoost on these deviations and add the saved
training-genus chemical mean to its prediction, exactly matching the forest
residual-prediction design. Baselines, centering, source identities, eligible
inner validation strains and neural feature fitting IDs must match the
preceding comparisons. This evaluates new sources in known genera, not
entirely unseen genera.

## Fixed XGBoost search

Use XGBoost 3.2.0 in a Python 3.11 analysis environment (compatible with the
existing scientific packages), CPU gbtree regression,
objective=reg:squarederror, tree_method=hist,
learning_rate=0.05, max_bin=256, subsample=0.8, colsample_bytree=1.0,
gamma=0, reg_alpha=0, base_score=0.0, and one worker thread. The zero initial
residual intercept is explicit. No monotonicity or interaction constraints
are imposed. The primary random seed is 20261029.

Tune max_depth in {1, 2, 3}, min_child_weight in {2, 5}, reg_lambda in
{1, 10}, and boosting rounds in {25, 100, 400}: 36 parameter combinations
per target and input set. Also include the training-genus-mean-only model,
equivalent to a zero neural correction. This baseline is available in the
existing Ridge and forest searches too.

For each structural setting, fit 400 rounds on each inner training split,
and evaluate only the fixed prefixes 25, 100 and 400 on its eligible inner
validation rows. Prefix predictions are checked against independently fitted
short models. Select the setting and round count by the summed squared error
over the same eligible inner validation strains used for Ridge and forest.
The outer target values are unavailable to the fitting/tuning function.
Refit the chosen number of rounds on the complete outer training split.
No outer-test eval_set, early stopping or post-hoc calibration is allowed.

Ties within 1e-12 * max(1, minimum inner SSE) favor the null baseline first,
then fewer rounds, shallower trees, larger min_child_weight, and larger
reg_lambda, in that order. Use the same seed for all parameter candidates.
The grid is fixed once; do not expand it after seeing outer-test performance.

Refit selected outer configurations with seeds 20261030 and 20261031 without
retuning or choosing the best seed. This describes algorithm randomness,
not data uncertainty or repeated nested cross-validation.

## Comparators and evaluation

Reuse the hash-verified primary Ridge and random-forest predictions from
random_forest_amino_20261029. Those models already used the exact source
partitions and were independently reproduced/verified. Reconstruct saved
Ridge parameters and forest tree predictions as a check; do not change their
parameters or select a different seed. No new model family or feature search
is part of this task.

Primary evaluation is paired held-out RMSE and squared error; also report
MAE and improvement relative to the common genus-mean baseline. Compare
XGBoost separately with Ridge and forest for the same input set. Report
strain-equal pooled, source-equal and genus-equal summaries, and all
source/genus subgroup metrics with sample counts. These are descriptive
comparisons on overlapping training folds, not independent replicates.

Secondary high/low evaluation retains the previous positive label observed
level > training-genus mean and score predicted level minus that same mean.
Collapse margins with absolute value <=1e-12 log2 units to zero. Report ROC
AUC, AP, balanced accuracy and confusion counts without a test-chosen
cutpoint. Keep ranking and continuous error interpretations separate.

## Verification and outputs

Hash-check prior deliveries, input data, fitting code, Notebooks and formal
poster files before/after. Verify no shared source, animal or recording date
for all distinct splits, correct cached feature training identities, exact
evaluation matches, and inner-only hyperparameter selection. Recompute SSE
and chosen parameters from saved inner predictions. Independently traverse
the saved XGBoost trees and sum leaf contributions, accounting for float32
rounding. Check JSON model reloads, fixed-round prefix equivalence, baseline
fallback, training-only centering, unknown-genus rejection, and split leakage.

Save models in native JSON, centering parameters, all inner tuning predictions,
selected parameters, source identities, scores, software/dependency versions
and code snapshots. Create English figures with external captions in
PNG/PDF/SVG and a Chinese result report. Preserve all prior scientific files.

References: [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)
and [prediction with iteration ranges](https://xgboost.readthedocs.io/en/stable/prediction.html).
