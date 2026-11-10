# Candidate-level follow-up

The first fixed screen identified Citrulline and Arginine as amino-family
members that both contribute positively to the class readout's alignment and
show positive individual relative-target prediction gains in all five source
groups. Their raw log levels also show aggregate improvement. Selection of
these two candidates uses the results from this cohort; this follow-up is an
exploratory localization of that signal, not independent confirmation of the
candidate selection.

Before inspecting the additional fits, fix the following comparisons for both
relative targets (family log2 level minus the 149-family mean): all 13 retuned
leave-one-neuron-out fits, all 13 single-neuron fits, and supervised slope
transfer excluding the target genus. Reuse the identical feature cache,
source splits, penalty grid, training-genus calibration, and 52 evaluation
strains used in PROTOCOL.md. Reproduce each candidate's existing full-model
predictions first. Save all comparisons, including negative gains.

Use saved predictions to show each genus's and strain's contribution to the
net error improvement. These deletion summaries do not refit the model.
Check every fitted prediction independently with penalized normal equations,
the absence of source overlap, and the exclusion of the transfer genus from
both slope fitting and penalty selection.
