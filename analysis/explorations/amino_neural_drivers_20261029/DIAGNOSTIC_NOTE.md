# Additional inspection after the fixed comparisons

The completed results showed different rankings for retuned neuron removal and
the exact allocation of the existing prediction's error improvement. In
particular, ASJ had the largest retuned-removal loss but a slightly negative
symmetric allocation. To make that distinction explicit, the additional
inspection sets each neuron's contribution to its training-genus mean in the
already fitted model, one at a time, without changing any other coefficient.
All 13 neurons are retained in this inspection.

Genus-level performance also differed substantially. Saved-prediction summaries
therefore report each genus's contribution to the net squared-error reduction,
and aggregate gains after deleting each genus or strain in turn. These are
fixed-prediction influence summaries, not refitted jackknife estimates or
confidence intervals. No target, candidate model, penalty grid, or original
validation result is changed.
