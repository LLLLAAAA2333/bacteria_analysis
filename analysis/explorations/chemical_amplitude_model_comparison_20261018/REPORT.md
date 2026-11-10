# Does model flexibility improve held-out amplitude prediction?

All 106 strains, all 149 fixed measurement families (162 QC annotations), all 13 raw signed amplitude coordinates; no scaling of neural targets. Outer and inner source partitions are identical to the previous shared-penalty Ridge experiment. Both new models tune independently for each neuron using inner genus-held-out raw MSE.

## Pooled raw-amplitude error

Gain = 1 − model SSE / fold-training-mean SSE. Positive means lower error, negative means higher error. Strain-equal is primary; genus-equal gives each genus equal total evaluation weight.

| Validation | Model | Strain-equal gain | Genus-equal gain |
|---|---|---:|---:|
| Genus held out | Training mean | 0.00% | 0.00% |
| Genus held out | Shared-penalty Ridge | 9.09% | 5.88% |
| Genus held out | Per-neuron Ridge | 6.27% | 3.91% |
| Genus held out | Per-neuron RBF Ridge | -2.89% | -0.22% |
| Genus held out; animals purged | Training mean | 0.00% | 0.00% |
| Genus held out; animals purged | Shared-penalty Ridge | -0.59% | 0.21% |
| Genus held out; animals purged | Per-neuron Ridge | -1.74% | -1.18% |
| Genus held out; animals purged | Per-neuron RBF Ridge | -1.66% | -2.70% |

## Every neuron

Each cell lists shared Ridge / per-neuron Ridge / RBF Ridge gain over the mean baseline.

| Neuron | Genus held out | Animals purged |
|---|---|---|
| ASK | 11.87% / 9.47% / 6.58% | 1.61% / -1.79% / -7.83% |
| ADL | -6.96% / -0.35% / -0.98% | -0.17% / -0.13% / -1.78% |
| ASI | 0.69% / -6.16% / -10.44% | 0.14% / 5.35% / 5.39% |
| AWA | -3.73% / -9.83% / -8.00% | -1.20% / -0.06% / -0.84% |
| AWB | 1.54% / -1.83% / 1.41% | -0.33% / -0.38% / -5.27% |
| ASG | -6.37% / -0.04% / 0.00% | 0.23% / 0.51% / 0.49% |
| ADF | 22.56% / 8.94% / 8.82% | 0.62% / -4.10% / -1.63% |
| ASH | 10.30% / -1.57% / 14.18% | -0.86% / -7.77% / -3.28% |
| ASJ | 7.87% / 4.68% / 4.91% | 1.48% / 0.82% / 0.12% |
| ASEL | 1.89% / -2.99% / -5.69% | -2.25% / -0.04% / -1.25% |
| ASER | 0.12% / -1.66% / 1.04% | 0.58% / -0.07% / -0.36% |
| AWCON | 8.50% / 8.50% / -7.54% | -0.72% / -0.74% / -1.44% |
| AWCOFF | 24.55% / 40.94% / 40.02% | -0.54% / -19.41% / 3.02% |

## Checks and interpretation limits

- Reused and checked 58 outer folds and 1479 inner partitions; old shared-penalty choices, inner losses and predictions reproduced.
- All exported predictions independently reconstructed, maximum absolute difference 9.4e-15; kernel coefficients also checked against a direct centered-kernel solve.
- Both new models include the exact training-mean fallback. All tuning is training-only; RBF bandwidth reference distances are refitted inside each inner training set.
- Animal purging also removes shared dates and reduces outer training to 44–95 strains (inner minimum 11). Performance changes cannot be assigned separately to these effects.
- Fixed neural templates, SNR gating and chemical QC remain conditional full-cohort representations. These results do not establish causal chemical effects or validate an end-to-end model from new raw animals. Families are measurement groups, not pathways.
- This tests one nonlinear model and one relaxation of shared tuning. It does not rule out all nonlinear relationships. No further model search or Figure 4 replacement was performed.

## Supporting figures and exports

[All-neuron error comparison](figures/neuron_model_comparison.png). [Complete scatter PDF, three models × two schemes](figures/all_oof_scatters.pdf). Separate PNG/PDF/SVG scatters are in `figures/`. Each panel retains all 106 strains, zeros and extremes. x is outer-fold predicted amplitude, y is observed original amplitude, dashed line y=x. Per-neuron x/y ranges match across every model and validation scheme. No binning, clipping, selected examples or recalibration.

`overall.csv`, `neuron_performance.csv`, `genus_performance.csv` and `strain_performance.csv` retain all error contributions. `selection.csv` and `tuning.csv.gz` retain every per-neuron hyperparameter and inner loss. `fold_parameters.npz` and `inner_parameters.npz` contain the saved raw-unit regression/kernel states, chemical scales, training family vectors and inner losses. See `PROTOCOL.md`, `verification.json` and `manifest.json` for method and execution evidence.

## Observed comparison and final evidence

Both added models have higher pooled raw prediction error than shared-penalty Ridge in both validation schemes; the genus-equal summaries give the same direction. The largest ordinary-LOGO increase in per-neuron Ridge gain is AWCOFF (24.55% to 40.94%); its animal-purged gain is −19.41%, versus +3.02% for RBF Ridge. The full 13-neuron results above retain all improvements and deteriorations. These specific extensions do not improve overall held-out prediction; this is not a test of every possible nonlinear relationship.

All 16 focused tests passed on the first attempt. A separate export audit checked 1,508 per-neuron tuning decisions, all 16 overall metric rows and every error-contribution table. All 78 scatter panels retain 106 points each. The error comparison and representative full-range scatter figures were visually inspected. Inputs, previous results, notebooks and Figure 4 were hash-verified unchanged. Actual commands, code snapshots, logs and exit codes are retained under `execution_evidence/`; the C2C archive and snapshot attempts failed its whole-workspace byte limit, so no successful C2C archive is claimed.
