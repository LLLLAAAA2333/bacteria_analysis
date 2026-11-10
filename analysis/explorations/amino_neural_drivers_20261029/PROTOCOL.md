# Amino-acid / peptide decoding: neurons, chemical members, and genera

2026-10-29. The investigator requested deeper analysis of the amino-acid/peptide
readout, specifically its neural contributors, chemical constituents and
consistency across genera. These analysis choices are fixed before inspecting
the new attribution or subgroup results.

The reference is the previous screened-amplitude Ridge with unpenalized genus
intercepts and shared within-genus neural slopes. It predicts the amino-class
mean log concentration minus the overall mean log concentration. Its existing
source-held-out comparison contains 52 strains from nine genera, with no shared
neural date or animal across training/test. All 106 strains remain available in
the corresponding training partitions. Frozen QC and condition-level SNR rules
remain unchanged.

## Neural contributors

Reuse the saved training-only neural features for the exact same inner/outer
source partitions, verifying training identities and file hashes. Each neuron's
temporal template was fitted separately, so removing another neuron does not
change its template. Compare the full 13-neuron model with all 13 leave-one-neuron
out models and all 13 single-neuron models. Every model selects its own Ridge
penalty inside training sources, using the original grid and training-genus-mean
baseline. Preserve every neuron and negative result.

Report loss increase after removal (full gain minus removal-model gain),
single-neuron gain, and coefficients per training within-genus amplitude SD,
with fold-template signs aligned only for interpretation. On each held-out
strain, decompose the full neural increment into c_j = beta_j*(a_j-training
genus mean a_j). Its exact symmetric squared-error allocation is
c_j*(2*d-p), where d is the observed deviation from the training genus mean and
p=sum(c_j). These allocations sum to the full error improvement. They describe
this fitted predictor, while the independently retuned ablations test retained
predictive information.

## Chemical constituents

The amino SubClass contains 57 reported annotations in 52 measurement families.
The other panel contains 97 families; no family crosses this membership boundary.
Let A and O be the equal-family mean log concentrations of the amino and other
sets. The original target is exactly T = (97/149)*(A-O). First separate the A
and O contributions to alignment with the existing held-out neural increment.
For all 149 families, report the signed contribution q_f*mean(r_f*p), where
r_f subtracts the corresponding training-genus chemical mean, q_f is the exact
target coefficient, and p is the held-out neural increment. Contributions sum
to mean(d*p). This is a cross-product alignment decomposition, not a causal molecular effect
or a decomposition of prediction R².

Decode every one of the 52 amino families separately, both its raw mean log
concentration and its difference from the original overall panel mean. Keep
the same screened 13-neuron features, source folds, genus intercepts, and
per-target nested penalty selection. Also include A, O, the overall level, and
T as four aggregate targets. This gives 108 fixed targets; no member is chosen
using the new results. Multi-annotation families remain jointly labelled rather
than being presented as resolved molecules.

Chemical tables report contributions, individual-target gains, per-source and
per-genus performance, and whether improvement persists across weighting
schemes. For compact figures, show the eight amino families with largest
positive alignment contributions to the original readout, retaining their individual
decoding outcomes regardless of sign. Full rankings and all other families
remain available. Any ranking is exploratory within the existing cohort.

## Consistency across genera

Report the original readout's error gain and the alignment between observed and
predicted deviations from training-genus means for every eligible genus. Save
all genus x source cells, sample counts and training-peer coverage. Also show
each neuron's retrained ablation effect by genus.

Test slope transfer: for each outer test genus, estimate the neural–chemical
slopes using other genera only. Select the penalty using only those other genera
inside the outer training data, with inner source separation and training genus
peers. The target genus's source-separated training rows provide its chemical
and neural intercept/center, but never the slope or penalty choice. Neural
templates continue to use the same source-training feature cache, including
target-genus predictor curves when available. Thus this tests transfer of the
supervised slope to a known genus, not prediction of a completely unseen genus
with no chemical calibration. Compare with the original shared-slope model on
the identical 52 held-out strains and baseline.

## Evaluation and delivery

Primary summaries weight strains equally; source- and genus-equal summaries
use the same predictions. Gains are 1-model SSE/baseline SSE. Do not interpret
overlapping folds as independent replicates, pool ordinary p values, or label
the largest of many chemical gains as independently confirmed. No nonlinear
model search, new time-window search or new experimental data are introduced.

Check reconstruction of the original five predictions/penalties, exact neural
and chemical decompositions, absence of test-target influence, exclusion of the
target genus from transferred-slope fitting/tuning, and source separation. Audit
new fitted predictions against independent penalized normal equations. Save
complete parameters, identities, tuning losses, English-labelled figures and a
concise Chinese results report in this directory. Existing analysis outputs,
raw data, Notebooks and formal poster figures are preserved.

Interpretation methods: [linear coefficient interpretation](https://scikit-learn.org/stable/auto_examples/inspection/plot_linear_model_coefficient_interpretation.html)
and [correlated feature importance](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html).
