# Trial-based comparison of bacterial-source classifiers

Frozen before reading held-out results, 2026-11-07 (Asia/Shanghai).

## Question and scope

Compare common supervised classification families on a single stimulus trial,
with every trial and stimulus from the held-out animal excluded from training.
The user explicitly selected trial inputs and whole-animal holdout. Assess what
known single-source identification can and cannot establish about eventual
bacterial demixing. No synthetic mixtures, mixture-fraction predictions,
cross-date model fitting, or new biological experiments are added in this run.
The 16 families cover common alternatives; this is not every possible ML method
or an exhaustive architecture/parameter search.

## Inputs and representation

- Existing trial_curves.parquet and trial_design.csv: 2,696 trials, 49 animals,
  106 known sources, 9 dates, 607 animal/source groups. Trials per group range
  from 1 to 8 (median 4). Available bilateral neurons were averaged upstream.
- Trial identity is date + worm_key + segment_index. Neuron classes must align
  within that actual stimulus, not by arbitrary within-source trial number.
- Each input is 13 neuron classes x 40 one-second delta-F/F0 samples. Missing
  whole-neuron traces remain NaN. Re-averaging trials must reproduce the saved
  animal curves to numerical tolerance; no raw fluorescence is modified.
- Fix the same representation for all families: eight nonoverlapping 5-second
  means per neuron (104 features), divided by that trial's RMS over measured
  neurons and times. This isolates algorithm comparisons within the previously
  promising representation; it does not prove this is every family's optimal
  representation or establish concentration invariance.
- Training-only class-balanced observed means/variances standardize features;
  absent entries are imputed by training means. Observed-coordinate LDA alone
  uses measured-coordinate marginal Gaussian scores at test time, with the
  existing implementation and numerical diagonal stabilization.

## Families and fixed tuning grid

The implementation and candidate_grid.json give all defaults and parameters.
There are 34 candidates across 16 families; all use normalized 5-second bins.

| Family | Candidate settings |
| --- | --- |
| Observed-coordinate LDA | shrinkage auto, 0.5, 0.9 |
| Mean-imputed LDA | shrinkage auto, 0.5, 0.9 |
| Ridge classifier | alpha 1, 100 |
| Logistic regression | C 0.1, 10; lbfgs, maximum 1,500 iterations |
| Linear SVM | C 0.1, 10; maximum 5,000 iterations |
| RBF SVM | C 1, 100; gamma scale |
| Nearest centroid | Euclidean distance after common preprocessing |
| Nearest neighbors | k 1, 3, 7; inverse-distance voting |
| Gaussian naive Bayes | variance smoothing 1e-4, 0.1 |
| Regularized QDA | eigen solver, covariance shrinkage 0.5, 0.9; reg_param 1e-6 |
| Decision tree | minimum leaf size 1, 4 |
| Random forest | 160 trees; max_features sqrt, 0.5 |
| Extra Trees | 160 trees; max_features sqrt, 0.5 |
| Histogram gradient boosting | 50 iterations, rate 0.1; 7 or 15 leaves; minimum leaf 3; L2 1 |
| XGBoost | 60 iterations, rate 0.1; depth 2 or 4; hist, 64 bins, L2 1 |
| Small MLP | hidden 64 / alpha 0.1, or hidden 64-32 / alpha 1; lbfgs, 1,200 iterations |

No classifier uses automatic random-row validation or early stopping. MLP and
XGBoost use balanced class weights; other classifiers use their specified
balanced losses or uniform Gaussian class priors where supported. Nearest
neighbors retains standard distance-weighted voting. All training trials are
retained, so an animal with more trials contributes more training rows. This is
a limitation, not an increase in independent-animal replication. Inner scoring
and all headline metrics equalize animal contributions within source/date.

Before the run, a numerical/timing check on one training subset (without using
held-out accuracy to choose methods) identified the default QDA SVD solver as
invalid when class sample count <104. It was replaced by the documented eigen
solver with shrinkage. The MLP iteration budget was increased after a numerical
convergence warning. Remaining convergence warnings will be retained and
reported, not silently suppressed or fixed using outer-test scores.

## Validation and selection

- Outer: 49 leave-one-animal-out folds using date|worm_key, always 106 candidates.
  The held-out animal contributes all its source trials to the test set.
- Inner: three whole-animal folds assigned separately within each recording
  date, using the existing deterministic grouping implementation. Only outer
  training data enters scaling, imputation, fitting and candidate selection.
- Inner objective: average trial correctness within animal/source; then average
  animals within source/date, dates within source, and finally sources equally.
- Select one configuration separately per family, plus one global configuration
  across the entire grid. Exact score ties within 1e-12 favor earlier fixed grid
  order. The globally selected procedure is the primary broad-search estimate.
- Also evaluate the previous frequently selected recipe (normalized 5-second
  observed-coordinate auto-shrinkage LDA), newly trained on trials in each fold.
  This is a matched trial baseline, not the old animal-average prediction score.
- Seed 20261107; inner group seed = seed + outer-fold index. Estimator seeds are
  seed + 10*outer_fold + inner_fold, or +9 for outer refits.
- Classification score ties within 1e-10 use ascending source ID, identically in
  tuning and evaluation. Save tie counts and fractional expected Top-1 as a
  sensitivity. Top-5 uses the same source-ID rule for tied scores.

## Outputs, interpretation and checks

Save all outer trial predictions, per-class scores, inner correctness matrices,
selected settings, warning/timing logs, all train/test memberships, source and
animal summaries, and input/code hashes. Four numerical worker processes with
one computational thread per estimator are an execution choice, not extra
statistical replications.

Lead the Kami report with readable confusion matrices, actual trial answers and
paired improvements/errors. Plot counts with their true denominators; report
the source/date/animal-balanced main metric separately from raw trial accuracy.
Use English scientific figures and Chinese explanatory reading guides. Show a
complete first-date panel with an Other column for predictions outside its
sources; selection is chronological, not based on performance. Keep full
106-source results and all method comparisons in the same no-navigation report.

Animal-average scores from the earlier run answer a different prediction task
and cannot be used as a direct trial-model improvement estimate. The highest
observed family score is descriptive; the global training-only selector avoids
declaring that outer-test winner an unbiased newly selected model performance.
No p-values or confidence intervals treating trials/folds as independent are
reported. Most sources occur on one date, so animal holdout does not establish
cross-date or culture-batch generalization.

Single-source classification selects one label from a known library. Demixing
would identify multiple components and their proportions under concentration
changes and nonlinear mixture responses. This dataset contains no validation
of those mixture targets. Broad classifier results will be interpreted as
evidence about one prerequisite, not as observed demixing performance or proof
that demixing is impossible.

Checks: trial/animal cache agreement; group isolation and class coverage for
every split; replication-invariant evaluation weights; every family finite on
high-dimensional missing-data fixtures; deterministic tie rules; baseline LDA
agreement; independently rederive selections, scores/metrics, confusion totals
and source coverage from saved artifacts; unchanged input and model-code hashes.

Primary method sources consulted 2026-11-07: scikit-learn classifier comparison,
nested cross-validation, grouped cross-validation, ensemble, QDA and MLP docs;
XGBoost parameter documentation. Exact installed versions are in manifest.json.
