# New-animal identification of single-strain culture products

Protocol fixed on 2026-11-06 before fitting classifiers. This is an exploratory
analysis of the existing cohort, not validation on newly collected cultures.

## Question and observational unit

Identify a known bacterial source from previously unseen animals. Inputs are
the saved animal-mean ΔF/F₀ curves (0–39 s, 1 s samples), not the 106 strain
means. Trials have already been averaged within animal; a multi-animal test
uses distinct animals receiving the same strain on the same recording date.
Animal identity is `date|worm_key`. All records from an animal stay on one side.
No raw data, existing notebooks, or earlier results will be changed.

## Prespecified validation

1. **Single animal:** leave each of the 49 animals out globally. The training
   library contains all 106 strains. Every tested source must remain in training.
2. **Animal-number curves:** 60 deterministic random splits (seed 20261106),
   retaining exactly two training animals per date. All other animals are test
   animals. Exhaustively average combinations of 1–5 distinct test animals within
   a strain × date. Training data and the 106-source library are fixed within a
   split as test animal count changes. Separate fixed evaluation cohorts support
   maxima of 2, 3, 4, and 5 test animals; curves with different cohorts must not
   be joined. Single-animal leave-out and this smaller-training-budget experiment
   are separate analyses.
3. **Date transfer:** for the six strains recorded on two dates, leave a whole
   date out, train on their other-date records, and classify among these six
   strains. Compare with global animal leave-out on the same six-strain task.
   Temporal templates may use all other-date training sources. All six strains
   are Bacteroides; this cannot establish general cross-culture performance.

## Features, fitting, and methods

The 13 neuron classes and 40-s window are inherited from the existing atlas.
For each split, refit the existing uncentred, equal-strain/equal-condition
temporal-template model using training animals only (SNR ≥ 0.5, ≥2 animals,
1-s samples). Project every observed individual curve onto that neuron's
training template. Do **not** zero test features using a strain-specific gate.
Unidentified templates remain missing and are audited.

The primary feature is 13 signed amplitudes. Prespecified classifiers:
observed-coordinate nearest centroid, shrinkage LDA (primary report and confusion
matrix), multinomial logistic regression (C=1), RBF SVM (C=1, gamma=scale), and
random forest (300 trees, sqrt features). Use uniform class priors or balanced
class weights where applicable. No outer-test hyperparameter tuning. Fixed
hyperparameters and method comparisons do not constitute model selection on an
independent validation cohort; the best observed method is exploratory.

Mean imputation and feature scaling use class-balanced training observations
only. The observed-coordinate centroid excludes missing test coordinates from
its distance; missing training class-coordinate means use the global training
mean. No test label enters feature construction. Additional fixed comparisons:
unit-normalized amplitudes, eight 5-s bins per neuron (104 features), and RMS
amplitude over observed neurons. Unit normalization is not assumed to remove
biological concentration effects. Multi-animal features are formed by averaging
observed curves before representation; missing coordinates are not set to zero.

## Date and missing-neuron controls

- Date-only uniform-within-date source prediction, using training membership.
- Re-rank source scores within the training source library for the known test
  date (11–13 candidates), with its own chance level. This conditions on date;
  it is not a batch-corrected 106-source task.
- Predict date from amplitudes and from missing-neuron indicators under the
  same animal holdouts. Date predictability can reflect source composition as
  well as technical effects, and cannot distinguish these causes.
- Classify source from the 13 observation/missingness indicators alone, and
  compare amplitudes with and without explicit indicators.
- A fixed, completely observed ASH/ASJ pair removes missing coordinates but also
  removes other neurons; it does not isolate the causal effect of missingness.
- Complete-case sensitivity: 51 strains with ≥3 complete 13-neuron animal
  records, using only complete records in classifier fitting and testing.
  Templates still use outer-training animals only. Report this selected cohort
  separately, without extrapolating to all 106 strains.

## Outcomes and reporting

Primary metric: mean source recall, weighting dates equally within source and
sources equally. Also report top-5 hit rate, mean reciprocal rank, micro accuracy,
and the full row-normalized source confusion matrix. Exact score ties receive
fractional credit and fractional confusion weights rather than alphabetic wins.
Output per-source recall, leading wrong predictions, and symmetric confusion
pairs with available animal/date counts. A confusion matrix describes this
candidate library and testing budget, not a biological equivalence class.

Animal-number curves report the mean and 10th–90th percentiles across the 60
splits. These are split-sensitivity ranges, **not confidence intervals or 60
independent experiments**. Test combinations reuse animals. The single-animal
holdout results are internal out-of-fold estimates without an independent
confirmatory test. No population significance claim will be based on repeat or
combination counts. Training-set-dependent exclusions and exact coverage are
audited and retained in the output tables.

## Verification and delivery

Persist input hashes, animal assignments, training templates, model settings,
individual and grouped out-of-fold predictions, metrics and English-labeled
figures. Verify animal/date disjointness where required, class coverage,
multi-animal composition, metrics from saved predictions, and an independent
nearest-centroid reconstruction. Add focused tests for leakage, tie handling,
and grouping invariants. Deliver a readable Chinese report plus reusable Python
functions callable from the existing notebooks; do not create a new notebook.

Method references: [grouped validation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data),
[training-only preprocessing](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage),
[shrinkage LDA](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html).
