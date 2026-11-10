# Amino-acid and peptide decoding figures

All results are source-held-out predictions on the same 52 strains from nine
genera. The five outer source groups have no shared neural recording date or
animal across training and test. Baselines use source-training genus means;
Ridge penalties and neural temporal templates use the corresponding training
partitions only. Gains are 100 × (1 − model SSE / baseline SSE), not classification
accuracy. Relative chemical targets subtract the 149-family mean log2 level.
The 52 amino-class measurement families comprise 57 reported annotations.
Figures show descriptive point estimates. Fold-specific metrics and every
prediction are supplied; folds with overlapping training sets are not treated
as independent inferential replicates.

## Presentation figures

**candidate_neural_links.** Source-held-out prediction of relative
1-Methylhistidine, Citrulline and Arginine using all 13 neurons, removal of the
highlighted neuron, or that neuron alone. Every comparison is independently
retuned inside training sources. Shared x scales enable direct gain comparisons.
Citrulline and Arginine were selected for positive contribution to the original
class readout and positive individual prediction across all five sources;
1-Methylhistidine was subsequently selected as the strongest individual relative
target in the complete fixed 52-family screen. Highlighted neurons have the
largest retrained removal loss for their target. Candidate selection and neuron
ranking use this cohort; the plotted estimates are exploratory, not independent
validation of those selections.

**methylhistidine_genus_prediction.** Held-out RMSE for relative
1-Methylhistidine by genus, comparing the training-genus-mean baseline, slopes
learned jointly from all training genera, and slopes learned from other genera.
The transferred fit excludes the evaluation genus from supervised slope fitting
and penalty selection, but retains source-training chemical/neural mean
calibration from that genus. Temporal templates remain source-trained and can
include that genus's training predictor curves. Counts are held-out strains;
each genus spans two to four source groups. Smaller RMSE is better. Six of nine
genera improve under both slope models. This figure uses a narrower error axis
than the separate Citrulline/Arginine figure.

**candidate_genus_prediction.** The same genus-specific RMSE comparison for
relative Citrulline and Arginine. These two panels share the same error scale.
All nine eligible genera are retained. Absolute error is shown because several
Arginine genus baselines have very small errors, producing large negative
percentage gains despite modest absolute differences. Seven genera improve for
Citrulline under shared slopes and six under transferred slopes; four improve
for Arginine under either model. These are calibrated known-genus transfers,
not predictions for previously unseen genera without chemical calibration.

**genus_amino_transfer.** Prediction of the amino-class relative readout by
genus. Left: baseline, shared-slope and transferred-slope RMSE. Right: each
genus's fraction of the net held-out squared-error improvement. Negative shares
are losses offsetting improvements in other genera; shares sum to 100% for each
model. Limosilactobacillus contributes 97.17% of the shared-slope net gain and
84.73% of the transferred-slope net gain. Influence calculations use fixed saved
predictions, not refitted deletion estimates or confidence intervals.

## Supporting inspection figures

**all_neurons_amino_readout.** All 13 neurons, ordered by the loss of
amino-class prediction improvement after individually removing a neuron and
retuning the remaining model. Left: loss in percentage points; positive values
mean useful joint information was removed. Right: single-neuron gain with
independent tuning, with the 13-neuron reference shown as a dashed line. Removal
and single-neuron performance measure different properties of correlated
predictors; neither is a causal neuronal effect.

**chemical_alignment_top8.** The eight amino families with the largest
positive contributions to alignment of the original class readout with its
held-out neural prediction increment. The selection uses alignment rank,
regardless of individual-target decoding success. Left: exact signed
cross-product share q_f × mean(r_f p) / mean(d p), where r_f subtracts the
source-training genus chemical mean, q_f is the original class target weight,
p is the held-out neural increment and d is the observed deviation. These
quantities are not ordinary sample covariances, variance-explained fractions or
molecular causal effects. Right: independently tuned prediction gain for the
family's relative level and its log2 reported concentration before panel
centering. Negative gains are retained. The metadata spelling
“Gama-glutamylalanine” is preserved. All 149 alignment contributions and all
52 amino-family decoding results are available in chemical_summary.csv.
1-Methylhistidine is not in this selected plot because its class-alignment share
is negative (-3.06%); its high individual prediction gain is reported separately.

**all_neurons_candidates.** All 13 retuned neuron-removal comparisons for
relative 1-Methylhistidine, Citrulline and Arginine. The same neuron order as the
amino-class inspection figure is used to permit comparison, with a common
percentage-point x scale. Positive loss indicates reduced performance after
removal; negative loss indicates a better retuned predictor without that neuron.

Chemical names follow the existing measurement annotations. Multiple
annotations sharing a measurement family remain grouped in the full data
tables. Neural coefficient signs are aligned to the reference temporal
templates only for interpretation and do not identify activation/inhibition
or direct chemical sensing.
