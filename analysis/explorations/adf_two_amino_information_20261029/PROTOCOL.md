# ADF, 1-Methylhistidine and Citrulline: direction and conditional information

2026-10-29. The investigator requests within-genus stability of the opposite
ADF associations and whether the two chemicals supply distinct information.
The following comparisons are fixed before inspecting these new results.

## Data and coordinates

Keep the previous 106-strain training pool, 52 source-held-out evaluation strains
from nine genera, five source groups, fixed neural screening, and nested source
partitions. Reuse and hash-check the saved training-only neural feature cache.
ADF amplitudes are signed Delta F/F0 coefficients on RMS=1 temporal templates.
Align template signs to the prior reference for interpretation only; this sign
change does not alter regression predictions or squared errors after refitting.
No chemical information determines the template orientation.

Fix M = 1-Methylhistidine and C = Citrulline. The primary chemical coordinates
are log2 reported levels minus the mean of all 149 measurement families (G).
Also retain uncentered log2 levels to inspect shared-background effects. No new
chemical candidate, neuron, time window or nonlinear model is selected here.

## Within-genus direction

Construct one descriptive ADF amplitude per evaluated strain using that
strain's outer-training template. Compute M-C, ADF-M and ADF-C correlations,
and ADF-M controlling C / ADF-C controlling M, separately in all nine genera.
Use ordinary linear residualization with an intercept; retain sample count,
nuisance rank, remaining degrees of freedom, amplitude range and zero counts.
Do not report a correlation when its residual correlation degrees of freedom
are below one or a residual is numerically constant. Thus some small-genus
conditional results are unavailable rather than assigned artificial values.

Show pooled descriptive associations after removing genus intercepts, and
after jointly removing genus and source intercepts. Repeat using raw log
chemistry, controlling G where appropriate. To describe stability, delete each
strain and each source group in turn and recompute the associations on the
remaining saved coordinates. Also delete each genus from pooled summaries.
These are sensitivity ranges and sign counts, not confidence intervals or
independent experimental replicates. Preserve every genus and sign reversal.

## Conditional chemical decoding

For each outer source, predict M from genus + C, then add ADF; predict C from
genus + M, then add ADF. Genus and the other chemical are unpenalized nuisance
terms. ADF is penalized with the unchanged Ridge grid (10^-4 through 10^4,
plus infinite shrinkage). Choose the penalty on inner held-out sources only,
using their own neural template cache. Fit nuisance projections and feature
scales inside each training split. The conditional baseline is refitted on
the same training rows. Also record the ordinary genus-mean baseline.

Repeat for raw log targets with the other raw log chemical and G as nuisance
terms. This checks whether an ADF increment survives explicit control of
overall panel level. As a reference, reproduce the earlier ADF-only models for
the two relative targets; save analogous raw-target ADF-only predictions.
These conditional analyses use the measured partner chemical at test time and
answer an information question, not a neural-only deployment scenario.

## Joint chemical prediction of ADF

Reverse the regression to test whether both chemical coordinates improve
prediction of the same ADF response: M only, C only, M+C, balance M-C, and
common level (M+C)/2. This reverse direction describes predictive information,
not causal direction. Use unpenalized genus intercepts and independently tuned
Ridge penalties, with source-training scaling and templates. Critically, the
ADF target itself must be re-expressed using each inner training template;
never reuse outer-template ADF targets for inner validation.

Repeat with raw M/C predictors and unpenalized G. The balance is exactly the
same raw log ratio under either chemical coordinate system. Save the full
model's gain relative to each single-chemical model, by source and genus as
well as in aggregate. The common/balance models are fixed interpretable
comparisons; their separately standardized Ridge penalties need not be
invariant to reparameterization of the two-chemical model.

## Interpretation and verification

Distinct information means incremental linear predictive information after
conditioning on the partner, supported by held-out performance and stable
direction. It does not mean statistical independence of the two metabolites
or direct receptor specificity. Report correlation, conditional association,
held-out gain and genus heterogeneity separately. The candidates originate
from the earlier screen of this same cohort and remain exploratory.

Check residualization against direct regression, nuisance-plus-Ridge solutions
against independently constructed penalized normal equations, fold-local ADF
targets, source separation, unchanged inputs, and reference prediction
reconstruction. Save all predictions, tuning losses, parameters and identities,
English scientific figures and a Chinese report. Preserve prior analyses,
raw data, Notebooks and formal poster files.

Method references: [partial regression](https://www.statsmodels.org/v0.12.2/examples/notebooks/generated/regression_plots.html)
and [cross-validation preprocessing](https://scikit-learn.org/stable/modules/cross_validation.html).
