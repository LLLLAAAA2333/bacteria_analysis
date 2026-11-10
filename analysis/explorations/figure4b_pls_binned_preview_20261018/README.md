# Figure 4B binned preview — 2026-10-18

This version follows the current formal heatmap convention while retaining the frozen PLS score used in preview A. It is a separate preview.

![Figure 4B binned preview](fig04b_pls_binned_preview.png)

- Ten equal-count chemical-score bins; all 106 strains and 13 neurons retained.
- Color = observed bin-mean amplitude minus neuron full-cohort mean, in ΔF/F₀.
- Neuron rows follow the existing descending binned-trend ordering rule.
- No SD scaling, unit normalization, fitting or change to preview A.
- Bins are newly assigned from the frozen PLS score; old independent-score bin memberships are not reused.

[Vector PDF](fig04b_pls_binned_preview.pdf) · [SVG](fig04b_pls_binned_preview.svg) · [Bin membership](bin_membership.csv) · [All bin summaries](neural_summary_a.csv)

## Caption

B, observed amplitude deviations across ten equal-count bins of the same frozen PLS chemical composition score used in preview A. All 106 strains and all 13 neurons are retained; each bin contains 10-11 strains. Equal-width columns show bin median scores and sample counts despite unequal numeric score ranges. Each color value is the arithmetic within-bin mean of saved signed amplitude coefficients minus that neuron's mean across all 106 strains, retaining ΔF/F₀ units. This follows the current formal Figure 4 heatmap convention. Rows are ordered by descending Spearman correlation between the ten bin means and bin median scores; ties use the original neuron order. This is a descriptive display order, not a significance test. The common linear color scale is centered at zero and covers all 130 displayed cells. No row SD scaling, per-strain unit normalization, smoothing, predicted responses or color clipping is used. The frozen score, amplitudes and fitted axes are unchanged. Bin means summarize individual variation and do not provide independent validation of the supervised chemical-neural association. The unbinned preview remains available for the individual values. Formal Figure 4 is unchanged.
