# Matched comparison of trial classifiers and three input representations

Revised before any outer-test result was inspected, 2026-11-07 Asia/Shanghai.
The user expanded the objective to compare amplitude, 5-second bins and every
time point on EXACTLY THE SAME whole-animal splits. The interrupted single-input
run had no completed outer fold; its protocol, code and partial logs are retained
in superseded_bins5_unit. Its fits are not reused in the present comparison.

## Question and scope

Compare common supervised classification families on a single stimulus trial,
with every trial and stimulus from the held-out animal excluded from training.
The user explicitly selected trial inputs and whole-animal holdout. Assess what
known single-source identification can and cannot establish about eventual
bacterial demixing. No synthetic mixtures, mixture-fraction predictions,
cross-date model fitting, or new biological experiments are added in this run.
Cross all three inputs with every family on identical outer and inner animal
memberships. The 16 families cover common alternatives; this is not every possible ML method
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
- AMPLITUDE, 13 features: signed projection onto each neuron's 40-point temporal
  template, using the existing fit_representation definition. Templates have
  RMS=1 and largest-absolute entry positive. In each outer/inner fit, FIRST
  average only training trials within animal/source, THEN learn templates from
  these animal averages with the existing SNR >=0.5 and minimum-two-animal gate,
  equal source/date template weights. Project individual trials onto those
  templates without test-source gates. Classifiers are still trained on trials.
  Save templates, identified-neuron flags and retained-condition counts.
- FIVE-SECOND BINS, 104 features: eight nonoverlapping 5-s means per neuron.
- ALL TIME POINTS, 520 features: all 40 one-second samples per neuron, unchanged.
- No per-trial RMS/unit normalization in any of the three inputs; this retains
  response magnitude and separates the representation comparison from a second
  amplitude-normalization choice. Different feature counts entail different
  dimensionality and estimation difficulty, not only information content.
- Training-only class-balanced observed means/variances standardize features;
  absent entries are imputed by training means. Observed-coordinate LDA alone
  uses measured-coordinate marginal Gaussian scores at test time, with the
  existing implementation and numerical diagonal stabilization.

## Families and fixed tuning grid

The implementation and candidate_grid.json give all defaults and parameters.
Cross the same 34 settings with all three inputs: 102 candidates across 16
families. The full-dimensional interface is checked before the revised run.

| Family | Candidate settings |
| --- | --- |
| Observed-coordinate LDA | shrinkage auto, 0.5, 0.9 |
| Mean-imputed LDA | shrinkage auto, 0.5, 0.9 |
| Ridge classifier | alpha 1, 100 |
| Logistic regression | C 0.1, 10; lbfgs, maximum 1,500 iterations |
| Linear SVM | C 0.1, 10; SVC linear kernel, libsvm, tol 1e-3 |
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

Before the interrupted single-input run, a numerical/timing check on one training subset (without using
held-out accuracy to choose methods) identified the default QDA SVD solver as
invalid when class sample count <104. It was replaced by the documented eigen
solver with shrinkage. The MLP iteration budget was increased after a numerical
convergence warning. Remaining convergence warnings will be retained and
reported, not silently suppressed or fixed using outer-test scores.

Before any outer result in the three-input run, full-input LinearSVC's primal
solver took multiple minutes without completing its first setting. A training-
only dual-solver check reached 1,000 iterations without convergence (31–47 s).
Linear-kernel SVC converged at both C settings in about 0.6 s without warnings.
Therefore use SVC(kernel=linear) for ALL three inputs. This changes the standard
implementation to hinge-loss pairwise libsvm models, with an OVR-shaped decision
score, and matches the implementation of the RBF SVM. It is not claimed to be
numerically equivalent to LinearSVC's squared-hinge OVR objective. The stopped
run and code are retained in superseded_liblinear; no fit is reused. Selection
was based solely on training execution/convergence, never held-out accuracy.

## Validation and selection

- Outer: 49 leave-one-animal-out folds using date|worm_key, always 106 candidates.
  The held-out animal contributes all its source trials to the test set.
- Inner: three whole-animal folds assigned separately within each recording
  date, using the existing deterministic grouping implementation. Only outer
  training data enters scaling, imputation, fitting and candidate selection.
- Inner objective: average trial correctness within animal/source; then average
  animals within source/date, dates within source, and finally sources equally.
- Select hyperparameters separately for all 48 family/input combinations.
  Additionally select a classifier for each fixed input (three procedures),
  and a global classifier/input pair across all 102 candidates (one procedure).
  This yields 52 series of held-out predictions. The three within-input
  selectors are the primary matched feature comparison; the global selector
  estimates the broader search procedure. Exact inner-score ties within 1e-12
  favor earlier fixed grid order. The highest outer-test family score is
  descriptive, not an unbiased estimate of a newly selected winner.
- Temporal templates, scaling, imputation and model selection use only the
  fitting animals in each outer/inner split. All three inputs use the same
  exact memberships and the same parameter settings for each family.
- Seed 20261107; inner group seed = seed + outer-fold index. Estimator seeds are
  seed + 10*outer_fold + inner_fold, or +9 for outer refits.
- Classification score ties within 1e-10 use ascending source ID, identically in
  tuning and evaluation. Save tie counts and fractional expected Top-1 as a
  sensitivity. Top-5 uses the same source-ID rule for tied scores.

## Outputs, interpretation and checks

Save all outer trial predictions, per-class scores, inner correctness matrices,
training-only temporal templates and template-coverage audit,
selected settings, warning/timing logs, all train/test memberships, source and
animal summaries, and input/code hashes. Six numerical worker processes with
one computational thread per estimator are an execution choice, not extra
statistical replications.

Lead the Kami report with readable confusion matrices for all three inputs,
actual trial answers and paired improvements/errors. Show all 48 method/input
comparisons with actual correct/incorrect trial counts. Plot counts with their true denominators; report
the source/date/animal-balanced main metric separately from raw trial accuracy.
Use English scientific figures and Chinese explanatory reading guides. Show a
complete first-date panel with an Other column for predictions outside its
sources; selection is chronological, not based on performance. Keep full
106-source results and all 48 method/input comparisons in the same no-navigation report.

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
520-dimensional missing-data fixtures; deterministic tie rules; baseline LDA
agreement; independently rederive selections, scores/metrics, confusion totals
and source coverage from saved artifacts; training-only template aggregation
and invariance to held-out perturbation; identical candidate settings across
inputs; unchanged input and model-code hashes.

Primary method sources consulted 2026-11-07: scikit-learn classifier comparison,
nested cross-validation, grouped cross-validation, ensemble, QDA and MLP docs;
XGBoost parameter documentation. Exact installed versions are in manifest.json.
