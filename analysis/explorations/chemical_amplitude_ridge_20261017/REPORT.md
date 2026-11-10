# All-family Ridge prediction of raw amplitude

All 106 strains, 149 fixed chemical families (162 QC annotations), 13 raw signed amplitude coordinates. One nested-selected penalty shared across neurons. These are supervised held-out predictions, not a neural-independent chemical score.

## Performance

Gain = 1 − pooled model SSE / pooled outer-training-mean SSE. Positive values improve on the fold-specific mean; negative values are worse. All calculations use original amplitude units, including every zero and extreme.

| Validation | Model | Strain-equal gain | Genus-equal gain |
|---|---|---:|---:|
| Genus held out | training_mean | 0.00% | 0.00% |
| Genus held out | global | 2.27% | 1.95% |
| Genus held out | PC1 | 1.44% | 1.70% |
| Genus held out | PC2 | 1.72% | 1.26% |
| Genus held out | ridge | 9.09% | 5.88% |
| Genus held out; animals purged | training_mean | 0.00% | 0.00% |
| Genus held out; animals purged | global | -1.11% | 1.14% |
| Genus held out; animals purged | PC1 | -1.76% | -0.84% |
| Genus held out; animals purged | PC2 | -3.65% | -3.52% |
| Genus held out; animals purged | ridge | -0.59% | 0.21% |

## All-neuron Ridge results

| Neuron | Genus-held-out gain | Animal-purged gain |
|---|---:|---:|
| ASK | 11.87% | 1.61% |
| ADL | -6.96% | -0.17% |
| ASI | 0.69% | 0.14% |
| AWA | -3.73% | -1.20% |
| AWB | 1.54% | -0.33% |
| ASG | -6.37% | 0.23% |
| ADF | 22.56% | 0.62% |
| ASH | 10.30% | -0.86% |
| ASJ | 7.87% | 1.48% |
| ASEL | 1.89% | -2.25% |
| ASER | 0.12% | 0.58% |
| AWCON | 8.50% | -0.72% |
| AWCOFF | 24.55% | -0.54% |

## Validation and source coverage

- `leave_one_genus_out`: 29 outer folds; outer training 77–105 strains; 812 inner folds; inner training 66–104 strains. Maximum outer animal/date overlap: 27/5; inner: 27/5. Selected λ counts: 10: 29.
- `leave_one_genus_out_no_shared_animals`: 29 outer folds; outer training 44–95 strains; 667 inner folds; inner training 11–82 strains. Maximum outer animal/date overlap: 0/0; inner: 0/0. Selected λ counts: 10: 1, 100: 19, 1000: 5, inf: 4.

Animal identity includes collection date. Purging shared animals also removes shared dates in these data and reduces training size. Changes in performance cannot be assigned separately to animal reuse, date, or training size.

## Error concentration

The following descriptive audit uses the six strains with largest observed 13D amplitude norm (ceiling of 5% of 106), fixed without examining model gains. All strain, genus, and neuron contributions are exported; this audit does not exclude any point.

Strains: A247, A296, A290, A289, A288, A300.

- `leave_one_genus_out`: these six strains account for 53.21% of baseline SSE and contribute 6.08% of pooled-baseline SSE as prediction benefit. The largest neuron benefit is AWCON: 5.55% of pooled-baseline SSE. Negative benefit indicates increased error.
- `leave_one_genus_out_no_shared_animals`: these six strains account for 53.42% of baseline SSE and contribute 0.21% of pooled-baseline SSE as prediction benefit. The largest neuron benefit is ADF: 0.06% of pooled-baseline SSE. Negative benefit indicates increased error.

## Figures and interpretation limits

- [Ordinary genus-held-out scatter](figures/ridge_logo.png)
- [Animal-purged genus-held-out scatter](figures/ridge_logo_no_shared_animals.png)

Each panel contains all 106 strains; x is the nested Ridge outer-fold prediction, y is measured raw amplitude. Dashed line: y=x. Same x/y limits within each neuron, also matched between validation schemes; ranges differ between neurons. No binning, clipping, regression recalibration, or selected neurons. PDF and SVG versions are supplied.

The same saved neural templates, SNR screening and globally defined chemical QC remain fixed. This is conditional internal validation, not animal-level raw-data validation or proof of causal chemical effects, chemical-batch independence, or phylogenetic independence. The existing “families” are measurement groups, not pathway averages. No ordinary correlation p values or fold-independent confidence intervals are reported. No alternate model search or main Figure 4 replacement is part of this execution.

## Reproducibility

All five models in all 58 outer folds were reconstructed from saved parameters; maximum absolute error: 2.22e-16. See `folds.csv`, `inner_audit.csv.gz`, `tuning.csv`, `inner_losses.csv.gz`, `fold_parameters.npz`, `source_membership.csv`, `predictions.csv.gz`, `overall.csv` and the complete contribution tables. The protocol and manifest record the authorization, objective, preprocessing, inputs, source hashes and protected Figure 4 files.

Independent audit checked all 58 outer and 1,479 inner source partitions and inner training scales. All 58 Ridge fits also matched a separate normal-equation calculation (maximum coefficient difference 1.34e-16). All 17 focused tests passed after two recorded test-only fixes; actual attempt logs, snapshots and exit codes are retained under `execution_evidence/`. Both PNGs were visually inspected for labels, full ranges and all 13 panels. Input data, notebooks and main presentation figures were hash-verified unchanged. C2C whole-workspace archiving exceeded its byte limit; this bundle therefore retains the direct authorization and local evidence rather than claiming a successful archive.
