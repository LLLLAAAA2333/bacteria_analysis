# ADF and two amino-acid readouts

The analyses retain 52 held-out strains from nine genera and the previous five
source groups, with a 106-strain training pool. No neural recording date or
animal overlaps training and test. Fixed response screening and source-training
temporal templates are reused. ADF coefficients are signed Delta F/F0 amplitudes
on RMS=1 templates. M denotes 1-Methylhistidine and C denotes Citrulline. Primary
chemical levels are log2 reported concentrations minus the equal-family mean G
of the 149-family panel. Names follow the existing measurement annotations.

## Presentation figures

**genus_adf_directions.** Within-genus Pearson correlations of each chemical
readout with ADF, before and after linear adjustment for the other chemical.
Each strain's ADF coordinate uses its outer-training template, with signs
aligned to the reference without chemical information. Gray circles are
marginal estimates; teal diamonds are conditional estimates. Connecting lines
show the change after adjustment, not confidence limits. Counts are strains,
not independent experimental replicates. Conditional correlations require at
least one residual correlation degree of freedom, n − nuisance rank − 1;
Leuconostoc (n=3) therefore has no conditional point. Every genus and sign
reversal is retained. These descriptive estimates use genus-specific
associations and are distinct from shared-coefficient prediction gains.

**conditional_adf_information.** Incremental source-held-out information from
ADF for each chemical after accounting for its partner. The relative-level
baseline contains unpenalized genus intercepts and the other relative chemical.
The raw-level sensitivity baseline contains unpenalized genus intercepts,
the other raw log2 chemical and G. ADF is added with a separately nested-tuned
Ridge penalty. Bars show pooled squared-error reduction against the applicable
partner-only baseline; dark points are the five source gains. Small vertical
offsets separate the points and carry no quantitative meaning. Points are not
independent replications or confidence intervals. Negative gains and exact
zeros from infinite shrinkage are preserved. Measured partner chemistry is
available at test time for these conditional information comparisons.

**joint_chemical_information.** Prediction of ADF from each fixed chemical
representation: M alone, C alone, both, M−C, or (M+C)/2. All models use
unpenalized genus intercepts and independently tuned Ridge penalties with
source-training scaling. Gains are 100 × (1 − model SSE / genus-mean SSE),
using the same observations and outer-fold ADF targets. Every inner ADF target
is expressed with its own inner-training temporal template. M−C equals the
raw log2 concentration ratio because G cancels; the shared mean is the mean
of the two relative levels. The two-chemical and transformed-coordinate Ridge
fits need not be invariant under reparameterization. The bars describe
out-of-sample information and do not imply causal direction or direct sensing.

## Supporting figure

**source_deletion_sensitivity.** Within-genus ADF associations before and after
partner adjustment, with the range obtained by deleting one source group at
a time from the saved held-out coordinates. Teal points are the complete-genus
estimate; blue lines span valid deletion estimates. A single valid deletion
has zero range, and unavailable ranges remain absent. Parentheses show the
number of valid source deletions over the number attempted, not sample counts.
These ranges are sensitivity summaries, not confidence intervals; templates
and models are not refitted. Insufficient residual degrees of freedom or a
constant residual makes a deletion result unavailable. Primary sample counts
and response-zero coverage are supplied in genus_support.csv.

Genus- and source-adjusted pooled associations, all strain/source/genus
deletions, both chemical coordinate systems, complete model predictions and
paired errors are retained in the accompanying CSV/JSON files. Candidate
selection originates from the earlier screen of this cohort; no independent
confirmation of that selection is asserted here.
