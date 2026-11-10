# Chemical–neural follow-up: fixed analysis choices

2026-10-29, Asia/Shanghai. The investigator authorized completion of the proposed
axis-stability, within/between-genus and focused decoding analyses, including
assessment of temporal information. These choices are recorded before computing
the new outcomes. Results are saved here; existing inputs and poster files remain
unchanged.

## 1. Stability of the existing shared dimension

Use the five saved source-separated, training-template PLS fits from 27 October.
Compare them with the frozen full-cohort unit-response fit. Convert each chemical
direction to coefficients on the same full-cohort standardized annotation space
before comparing directions. A single joint sign is aligned to the reference
chemical direction for display only. Account for any neuron-template sign change
when comparing neural coefficients, and also compare the neuron × time kernels.
Export every coefficient, all pairwise cosines and reference comparisons. The
largest 12 absolute reference family coefficients define the compact chemical
display before examining fold stability. These are interpretation diagnostics,
not additional held-out performance estimates.

## 2. Between- and within-genus variation

Decompose the frozen full-cohort score cross-product exactly into within-genus
and between-genus terms, with strain weights retained. Report the corresponding
x/y variance partitions, overall correlation, genus-centered correlation and
all genus-specific correlations with n >= 3. Singleton groups have zero within
variation. Also report residual correlation after jointly removing genus and
source-group intercepts. These are descriptive projections, not causal variance
attributions.

Repeat the within/between decomposition separately in each held-out source fold
using its own saved learned axes. Never concatenate different latent axes to
calculate a pooled correlation. Include all five folds and their sample counts.

## 3. Focused chemical decoding

**Targets fixed from chemical metadata, without using neural associations.**
Start with the existing 162 QC annotations and 149 measurement families. A
family's log concentration is its member-annotation mean. The overall index is
the equally weighted mean of all family log concentrations. Select every named
SubClass represented by at least five distinct families, excluding missing/`na`
labels. The metadata resolve this rule to amino acids/peptides/analogues (52
families), fatty acids/conjugates (19), and carbohydrates/conjugates (7).

For each class, first average log concentrations of its annotations within each
family, then average families equally. Decode both the class index and its
difference from the overall index. Primary endpoints are the overall index and
the three class-minus-overall contrasts; the three class-level indices are
secondary. The indices describe average proportional concentration changes in
the measured panel, not total molar abundance or pathways. Membership and
explicit linear weights are saved before fitting. The existing full-data PLS
chemical score is not a decoding target.

**Neural inputs.** Retain all 13 neuron classes and all 106 strains. Compare four
fixed representations: (1) screened unit configuration plus coefficient norm
(14 features, matching the previous decoding representation), (2) screened
signed template amplitudes (13), (3) unscreened projections onto the same
training-learned templates (13), and (4) unscreened response means in 0–9,
10–19 and 20–39 s (39). The temporal hypothesis is that stimulus, early recovery
and late recovery contain chemical information beyond a single shared waveform
coefficient. The unscreened amplitude control separates temporal information
from the effect of screening. All date-condition curves are equal-date averaged
within a strain; no smoothing or response-based time-window search is performed.

**Validation and fitting.** Reuse the five source connected components; no strain,
animal or recorded neural date is shared across a split. Outer validation leaves
out one component, inner tuning leaves out one of the remaining components.
Templates are relearned on each inner/outer training set. Features are centered
and SD-scaled using training rows only. Ridge has an unpenalized intercept and
loss mean(squared error) + lambda * squared coefficient norm. The fixed grid is
10^-4, 10^-3, ..., 10^4, plus an exact training-mean fallback at infinity.
Choose one penalty per target and representation by pooled inner-validation
squared error in original target units, with ties favoring stronger shrinkage.
Strains have equal fitting and primary evaluation weights. Report source-equal
and genus-equal summaries alongside the primary strain-equal summary.

**Beyond genus.** For held-out strains whose genus is represented in that outer
training set, compare the training genus mean against a genus-intercept Ridge
with shared within-genus neural slopes. Inner validation similarly includes only
strains with a training genus peer; all eligible rows are retained. Genus
intercepts are unpenalized and no test chemical value enters any fit. The same
four neural representations and seven targets are used. Save coverage and report
these matched comparisons separately from the all-strain primary analysis.

**Metrics.** Primary: 1 − summed squared model error / summed squared baseline
error, plus RMSE in log2 concentration/index units. Preserve negative gains.
Report each source fold, per-strain errors, and all-target tables. Targets have
fixed chemical definitions and units, so pooled raw-unit prediction errors are
meaningful. No ordinary t test across overlapping folds, post-hoc target/model
expansion, or pooled PLS latent-coordinate correlation is used. Three source
weighting summaries are descriptive sensitivity estimates, not confidence
intervals. Any better-performing representation remains a candidate for future
data rather than receiving a fresh independent test by being selected here.

## Checks and delivery

Verify exact covariance decomposition, joint-sign invariance, chemical index
weights and common-log-shift behavior, Ridge against an independent solve,
genus-intercept behavior, training-only feature/template learning, complete
outer coverage and source separation. Reconstruct predictions from saved raw
coefficients/intercepts. Save inputs/code hashes, split membership, tuning losses,
model parameters, figures with English labels, and a concise Chinese results
report. Inspect figure renders before delivering the results.
