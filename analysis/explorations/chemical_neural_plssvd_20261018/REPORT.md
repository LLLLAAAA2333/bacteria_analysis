# Single-component PLS-SVD exploration

106 strains · 29 genera · 162 QC annotations · all 149 measurement families · all 13 raw signed amplitudes.

Full-cohort jointly learned axes: Spearman rho = 0.556571; Pearson r = 0.534458. These are descriptive training correlations, not held-out evidence.

全队列训练相关为 ρ=0.557、r=0.534；四个普通留出块的 ρ 依次为 -0.014、0.558、0.293、0.430。神经轴的最大绝对权重来自 AWCON（v=-0.865），神经投影与该神经元的实测 amplitude 的描述性相关为 r=-0.978。本次得到了一对可明确解释的加权对比，但留出排序并不一致，来源隔离验证也尚不可行。

## Held-out results

| Scheme | Block | Train | Test | Test genera | Status | Spearman rho | Pearson r | Projection gain |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| ordinary | 1 | 76 | 30 | 2 | fitted | -0.0145 | -0.0156 | 64.03% |
| animal_purged | 1 | 37 | 30 | 2 | infeasible | — | — | — |
| ordinary | 2 | 80 | 26 | 9 | fitted | 0.5576 | 0.3814 | -105.38% |
| animal_purged | 2 | 19 | 26 | 9 | infeasible | — | — | — |
| ordinary | 3 | 81 | 25 | 9 | fitted | 0.2931 | 0.2342 | 8.25% |
| animal_purged | 3 | 20 | 25 | 9 | infeasible | — | — | — |
| ordinary | 4 | 81 | 25 | 9 | fitted | 0.4300 | 0.4145 | 24.33% |
| animal_purged | 4 | 9 | 25 | 9 | infeasible | — | — | — |

Every held-out block uses its own training-frozen pair of axes. Do not pool these coordinates. Projection gain is relative to the training neural mean projected as y=0, not full 13D prediction.

Rank correspondence and amplitude calibration are distinct: block 1 has rho near zero despite positive projection gain; block 2 has positive rho despite negative projection gain. Error includes the offset from the training mean, whereas correlation measures ordering/co-variation within the test block.

All four source-purged training sets fail the locked minimum of 40 strains and were not fitted. Ordinary blocks retain shared animals and dates. Source-isolated reproducibility therefore remains untested.

## Full-cohort neural weights

| Neuron | Weight | Squared weight | Structure loading |
|---|---:|---:|---:|
| ASK | -0.098137 | 0.009631 | -0.431987 |
| ADL | 0.008668 | 0.000075 | 0.016232 |
| ASI | -0.034529 | 0.001192 | -0.328441 |
| AWA | 0.069451 | 0.004823 | 0.104529 |
| AWB | 0.112377 | 0.012629 | 0.175531 |
| ASG | 0.006860 | 0.000047 | 0.077798 |
| ADF | 0.361110 | 0.130400 | 0.347332 |
| ASH | 0.287629 | 0.082731 | 0.382030 |
| ASJ | -0.083335 | 0.006945 | -0.416933 |
| ASEL | -0.036890 | 0.001361 | -0.120454 |
| ASER | -0.022839 | 0.000522 | -0.068027 |
| AWCON | -0.864914 | 0.748077 | -0.977854 |
| AWCOFF | -0.039597 | 0.001568 | 0.004218 |

## Full-cohort chemical weights

All 149 weights and member annotations are in family_weights.csv. The PNG displays the 20 largest absolute weights for readability; no family is dropped from fitting or scores.

- Arginine: +0.244013 (family `175.1 / 70.0 | Amide`).
- Malic acid: +0.168662 (family `133.0 / 115.1 | Amide`).
- N-Acetylserine: -0.165654 (family `146.0 / 98.0 | Amide`).
- Glucaric acid: +0.165206 (family `209.0 / 85.0 | Amide`).
- Acetylglycine: -0.162603 (family `116.0 / 74.0 | Amide`).
- O-Phosphoethanolamine: +0.157576 (family `142 / 44 | Amide`).
- 1-Methylhistidine: +0.157139 (family `170.1 / 123.9 | Amide`).
- 2,6-Diaminopimelic acid: +0.151423 (family `191 / 128 | Amide`).
- N-Acetylglutamic acid: -0.148984 (family `190 / 130 | Amide`).
- 5-Aminopentanoic acid: +0.146793 (family `118 / 83 | Amide`).
- Lumichrome: +0.144827 (family `243 / 198 | C18`).
- Vitamin B1: +0.144170 (family `265.1 / 122.1 | Amide`).

## Interpretation and boundaries

PLS-SVD maximizes covariance, not Spearman correlation. Both axes use paired training data. Weights are linear-contrast coefficients, not independent molecule effects or excitation/inhibition labels. Structure loading is a descriptive same-score correlation. No new significance tests, components or models were selected.

Fixed templates/SNR gating/chemical QC and repeated prior exploration make this conditional internal validation. All raw amplitudes, zeros, extremes and family coordinates are retained. Figure 4, captions, catalogues, notebooks, inputs and previous outputs are preserved.

[Full scatter](figures/full_cohort_axes.png) · [Weights](figures/weights.png) · [Held-out scatters](figures/held_out_axes.png) · [Observed responses](figures/observed_responses.png)

See PROTOCOL.md, design_manifest.json, validation_design.csv, model_parameters.npz, scores.csv, metrics.csv, family_weights.csv, neural_weights.csv, direction_stability.csv and execution_evidence/.
