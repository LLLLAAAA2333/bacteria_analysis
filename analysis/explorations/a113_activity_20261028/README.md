# A113 activity

The figures show all 13 neuron classes for A113 on 9 June 2026, using the
existing reviewed one-second animal-mean ΔF/F₀ curves from −5 to 39 s.
Each input curve is already averaged across trials within an animal.

- Gray lines: individual animals.
- Blue line: equal-animal mean.
- Blue band: mean ± one sample standard deviation across animals (ddof = 1).
- Yellow window: stimulus from 0 to 10 s.
- Most neurons have five animals; ASEL and ASER have four.

`a113_mean_sd` uses the same y-axis limits for every neuron. The
`a113_mean_sd_local_scale` version uses a separate y-axis range for each neuron
to show smaller responses. Both versions contain the same data and are supplied
as PNG, PDF and SVG.

No SNR screening, template reconstruction, smoothing or missing-value filling
was applied to these plotted curves. The SD describes animal-to-animal spread,
not the standard error of the mean. No neuron was selected or omitted.

`a113_animal_curves.csv` contains the plotted animal curves.
`a113_mean_sd.csv` contains the mean and SD at each second.
`a113_existing_condition_metrics.csv` is an unchanged A113 subset of the saved
SNR and amplitude table; those screening decisions were not applied to the plot.
`parameters.json` records sources, hashes and plotting assumptions.

Reproduce from the repository root:

```python
%run analysis/explorations/a113_activity_20261028/plot_activity.py
```

The saved split diagnostics identify 27 distinct A113 splits in which one half
has an all-zero SNR-screened reconstruction. The original animal-mean curves
shown here are not zeroed by that screening rule.
