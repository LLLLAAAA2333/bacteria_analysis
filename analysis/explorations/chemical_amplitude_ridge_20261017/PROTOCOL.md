# All-family chemistry → raw amplitude: execution protocol

Revision: 1. Fixed before model fitting on 2026-10-17.

## Goal and authorization

The investigator explicitly requested: “可以接受横轴改成监督预测的 amplitude。先按 Pro 的首选方案，用全部 149 个 family 做 13 维原始 amplitude 的 Ridge 检验，完成留一属及去共享动物验证，画出 13 个神经元的折外预测与实测散点，暂时不替换 Figure 4 主图。”

This authorizes the method in `docs/handoffs/fig04_amplitude_axes_chatgpt_pro_20261017/proposed_analysis_plan.md` and the saved Pro response. That consultation draft remains a historical record. This protocol records the requested execution and ordinary implementation settings; it does not claim the investigator separately reviewed this file.

## Fixed inputs and assumptions

- All 106 strains, 29 genera, 162 existing QC-passing chemical annotations, and 149 existing measurement families (Mass × chromatography column). These families are measurement groups, not biochemical pathways.
- Target: all 13 signed, SNR-gated, RMS-one-template coefficients `a`, in the established neuron order, in original ΔF/F₀ amplitude units. Keep every zero and extreme. No unit-vector normalization, target SD scaling, neural projection, target selection, or molecular/PC screening.
- Chemical preprocessing: training-only annotation mean and sample SD (`ddof=1`), followed by an unweighted mean within each fixed family. No additional family SD scaling. Retain all annotations and families. Fail explicitly if an annotation is constant in a training set; the preflight found none in any planned inner fold (smallest SD 0.06821).
- The previously fitted neural templates, screening and chemical QC remain fixed. Validation is conditional on these representations, not a refit from raw animals.

## Chosen method and parameters

One multi-output Ridge, with an unpenalized intercept and one shared λ:

`(1 / n_train) * ||A - b - S B||²_F + λ * ||B||²_F`.

Each training strain has equal weight. Raw target coordinates contribute in their original units; no neuron-wise weighting or scaling. Reuse the existing project's finite grid `10**[-4, -3, -2, -1, 0, 1, 2, 3, 4]`, plus an exact `λ=∞` training-mean fallback. Do not expand the grid or search other models after seeing results. Select the minimum pooled inner-validation raw squared error over all strains and all 13 coordinates. For numerical ties within `1e-12 * max(1, minimum loss)`, choose the stronger penalty.

Two predeclared outer schemes, each leaving out one entire genus:

1. Ordinary leave-one-genus-out (29 folds).
2. Leave-one-genus-out with all training strains sharing any animal with the held-out strains removed (29 folds). Animal identity is `(date, worm_key)`, never a local worm label alone.

Tune λ using leave-one-genus-out within each outer training set. Refit chemical scaling and family scores inside every inner training set. In scheme 2, purge shared animals from inner training as well. Audit date overlaps in both schemes; do not impose an additional date rule or reinterpret animal purging as an independent date experiment. Save exact train, validation, test and purged strain lists.

On each identical outer training/test split, also fit a training-mean baseline and three separate univariate OLS controls: global score, chemical PC1, and chemical PC2. Global is the equal average of all family scores. PCA centers all families, adds no family SD scaling, uses chemical variance order, and fixes each sign by its largest absolute chemical loading. Fit PCA on training chemistry only. No joint PC1+PC2 model or component selection.

## Acceptance checks and reporting

- Every strain has exactly one genuinely held-out prediction per neuron and scheme, with no missing values. No outer test target enters tuning, scaling or fitting. All 149 families and all 13 targets remain present.
- Export inner audit/tuning losses, outer chemistry/PCA/Ridge parameters, membership and predictions sufficient to reconstruct every plotted point. Verify saved predictions independently and audit source isolation at both levels.
- Primary performance: `1 - pooled SSE_model / pooled SSE_outer_training_mean`, strains equally weighted, using all original 13 amplitude coordinates. Also report genus-equal performance and all neuron, genus and strain error contributions. Report effects continuously without a post hoc success threshold, naive correlation p values or fold-independent uncertainty intervals.
- Plot every neuron in the established order: x = Ridge outer-fold predicted amplitude; y = observed raw amplitude; identity line; matching x/y limits within each neuron; all 106 strains, zeros and extremes visible. Separate ordinary and purged figures. No binning, calibrated refit, clipped ranges or selected neurons.
- Document that purging also removes shared dates in this cohort and changes training sizes (outer 44–95; inner as few as 11). Differences cannot be attributed separately to animals, dates, or sample size.
- If the fixed model fails or gains are concentrated, report this and stop this model search. Do not replace Figure 4 or modify its Notebook, captions or catalogue.

## Scope, evidence and review milestone

Implement small callable analysis functions and one script, run the requested analysis and focused tests using the existing environment, and save a separate exploration bundle. Raw inputs, current notebooks and presentation figures are read-only. No dependency installation, service/configuration/account changes, new Pro messages, or subsequent analyses are authorized. Preserve and verify input and protected-file hashes. Review the complete results with the investigator after this execution; no further model search is included.

The `codex-with-chatgpt` archive is attempted using the direct human instruction above. If the existing whole-workspace snapshot exceeds the tool's limits, record the actual failure and retain local protocol, authorization, code/input hashes and real test logs; do not alter archive settings or invent a successful record.

## Open questions

None required for this fixed exploratory execution. Placement in the main Figure 4 remains deferred by the investigator.
