# Raw amplitude versus unit response for one PLS-SVD axis

Revision 1, fixed before unit-response fitting on 2026-10-18.

## Goal and human authorization

The investigator requested: “纵轴用unit response的结果可以对比一下吗”. This authorizes the present target-representation comparison within the single-component PLS-SVD exploration. Retain all 106 strains, all 162 QC annotations / 149 fixed measurement families, all 13 neural coordinates, and exactly the previous validation design. Figure 4 and the earlier raw-amplitude exploration remain unchanged. These implementation details instantiate the request; no separate human review of this file is claimed.

## Representations and fixed comparisons

For each strain, define `u_i = a_i / ||a_i||_2` using its original signed, SNR-gated 13D amplitude vector **before** training-set centering. Do not normalize a centered vector or the final scalar projection. This is a sample-local transformation: held-out u uses that strain's observed a only, without contributing to training parameters. Preserve every zero coordinate and sign. Reject zero/near-zero vectors (norm <= 1e-8) rather than drop rows or insert an epsilon. Metadata/preflight found no such vector: minimum norm 0.2928247338597755. There are 454 zero coordinates, all retained.

Compare three specified readings, without a search:

1. **Raw amplitude**: reuse the saved full-cohort and four ordinary training-fold states, coordinates and metrics from `chemical_neural_plssvd_20261018`; do not refit them.
2. **Unit response, refit axes**: fit `PLSSVD(n_components=1, scale=False)` to training family scores S and unit responses U. As before, annotation standardization uses training mean/sample SD, averaging is within the same family, and there is no second family scaling or neuron SD scaling. Center S and U on training means. Learn both w_U and v_U, with the same joint sign convention (largest-absolute chemical weight positive). The readouts are `x_U=(S-mean_S_train)w_U` and `y_U=(U-mean_U_train)v_U`. Both axes may change. y_U is dimensionless and describes relative response configuration rather than original response strength.
3. **Unit response, fixed raw axes**: a projection-only control addressing the literal y-input change. Preserve the old chemical transform, mean_S, w_a and v_a exactly, so x is the old raw-model x. Replace neural input a by u, center u on the training unit mean, and read `y_U|a=(U-mean_U_train)v_a`. No PLS directions are fitted for this control. A training-only scalar gamma is recalibrated for its own target if reporting projected-error metrics. Do not flip either axis using the control/test correlation.

The third reading distinguishes sample normalization from re-learning the joint axes. It is not a second model family or a feature-selection procedure. All 149 families and all 13 coordinates remain in every reading.

## Validation and reporting

Copy and hash-check the existing locked four-block design, with test sizes 30, 26, 25 and 25, intact genera, minimum two test genera and at least 15 test strains. Reuse exact train/test/purged IDs. Do not reallocate genera, change seeds, lower the 40-training-strain minimum or add folds. The animal-purged training sizes remain 37, 19, 20 and 9; all four remain infeasible and are not fitted.

Every fitted unit model and fixed-axis control uses training-only centers and calibration. Unit models refit the chemical scaling inside each training fold; verify these chemical scales equal the prior raw-model scales on identical inputs. Unit weights use training responses only; held-out responses enter solely to construct their observed u and y for evaluation.

Report full-cohort training and each block's held-out Spearman rho (primary), Pearson r, both complete weight tables, chemical/neural direction stability and the raw-versus-unit comparison. Do not pool different folds' scalar coordinates, calculate naive correlation p values, give independent-fold intervals or select the best representation as a confirmatory finding. Optional projection RMSE and gain use each reading's own target and training-mean baseline; raw and unit RMSE have different units and are not directly comparable. A stronger unit relationship would concern relative configuration, not prove improved raw-amplitude prediction.

Save separate full-range inspection plots, all CSVs/states, a compact HTML/Markdown comparison report and execution evidence under this directory. English text in plots. Use independent plot scales when target units differ and disclose this. Complete weights stay available even where display labels are restricted to the largest absolute coefficients. No Notebook execution/creation, raw-data changes, dependency installation, configuration/service changes or new ChatGPT messages.

## Checks and review

Focused checks: row normalization before centering; invariance to positive per-strain amplitude rescaling; preservation of signs/zeros; explicit rejection of undefined vectors; unit SVD versus direct matrix algebra; fixed-control x/w/v identity; training-only unit center/calibration; existing grouped/source partitions unchanged. Independently reconstruct exported unit scores and correlations from saved states, verify all target norms and original data, check direct SVD on every unit fit, compare reused raw results exactly, inspect plots/HTML and hash-check all previous protected inputs/results/main figures/notebooks.

Use the existing environment and small notebook-callable functions. The earlier C2C session/plan are null and its whole-workspace archive exceeded byte limits; retain actual local authorization, scoped source snapshots, hashes and test/run logs if that limitation repeats, without changing settings. Human review follows the complete requested comparison. No further components or methods are selected from these results.
