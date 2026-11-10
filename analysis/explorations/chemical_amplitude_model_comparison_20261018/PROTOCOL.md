# Per-neuron linear and nonlinear amplitude prediction

Revision: 1. Fixed on 2026-10-18 before fitting the new models.

## Goal and human authorization

The investigator requested: “那就先做模型对照：每个神经元单独调参的 Ridge，再加一个非线性模型。保持全部 149 个 family、原始 amplitude、留一属及去共享动物验证不变，比较折外预测效果，暂时不改 Figure 4。”

This authorizes two additional models and their comparison with the saved shared-penalty Ridge. The older protocol's stop rule applied to that completed run; this direct instruction authorizes the present comparison. The settings below instantiate the requested comparison; no separate human review of this file is claimed.

## Fixed data and validation

Reuse all 106 strains, 29 genera, 162 QC annotations, all 149 measurement families, and all 13 signed original amplitude coefficients in their existing order. No molecule/family/neuron selection, target SD scaling, unit responses, PCA reduction, neural projection, removed zeros/extremes, or refitting of raw-data templates.

Reuse exactly the 58 saved outer folds and the 1,479 inner training/validation splits from `analysis/explorations/chemical_amplitude_ridge_20261017`. There are 29 ordinary leave-one-genus-out folds and 29 with shared animals purged from training. Independently verify the saved lists against genus and animal membership. In the purged scheme, apply the same animal isolation in the inner loop and audit dates. Identity is `date::worm_key`. Purging also separates dates and reduces training sizes; those changes cannot be attributed separately.

Within each training split, refit annotation mean and sample SD (`ddof=1`), then average standardized annotations within each fixed family. No extra family scaling. Every scale, kernel distance reference, model fit and tuning decision uses its corresponding training split only. Fail explicitly on constant annotation scales or undefined kernel distance scale.

## Two additional models, fixed finite search

1. **Per-neuron Ridge**: same linear model, unpenalized intercept and mean-squared-error convention as before, but select λ independently for each neuron. Use the unchanged grid `10**[-4,-3,-2,-1,0,1,2,3,4]` plus an exact infinite-penalty training-mean fallback. For fixed λ, the objective is `mean_i (a_ij - b_j - S_i B_j)^2 + λ ||B_j||²`.

2. **RBF kernel Ridge**, also tuned independently for each neuron: one nonlinear model family with the same raw squared-error loss, an unpenalized intercept, and the same penalty grid. Kernel `K(s,t)=exp(-γ ||s-t||²)`, using all 149 coordinates. In each training split, let `d²_med` be the median strictly positive off-diagonal squared Euclidean distance among training family vectors. The three fixed candidates are `γ = c/d²_med`, with `c ∈ {0.1,1,10}`. Neither validation nor outer test chemistry contributes to this scale. No additional kernel types, interactions, feature screening, ensemble search, or grid expansion.

Kernel training uses the centered kernel `Kc = H K H` and centered raw targets, solving `(Kc + n_train λ I) α = A - mean(A)`. Center the test-to-training kernel using training column means, the training grand mean and the test row's similarities to training rows. Predictions add back the training target mean. This gives an unpenalized intercept without changing target units. Infinite λ returns the training mean exactly, represented once as a candidate (27 finite width/penalty pairs plus the mean).

For each neuron and model separately, minimize pooled inner-validation raw MSE over all outer-training strains, with equal strain weights. No outer response enters tuning. Numerical ties within `1e-12 * max(1, minimum MSE)` favor stronger λ, then smaller `c` (the broader kernel). This isolates shared versus independent penalty selection in the first comparison, and linear versus nonlinear response in the second.

RBF kernel Ridge is a nonlinear function of the original inputs while retaining Ridge regularization and squared loss; see the [scikit-learn kernel Ridge documentation](https://scikit-learn.org/stable/modules/kernel_ridge.html). A failure of this specific model does not rule out every nonlinear relationship.

## Comparators, outputs and checks

- Compare training mean, saved shared-λ Ridge, per-neuron Ridge and per-neuron RBF Ridge on identical held-out observations. Reproduce the old shared-λ inner losses and λ choices from the new per-neuron Ridge loss arrays. Reuse saved shared-λ predictions only after checking input/output hashes and fold alignment.
- Primary metric remains `1 - pooled SSE_model / pooled SSE_fold_training_mean` in original 13D amplitude units, strains equally weighted. Also report genus-equal metrics, every neuron, and full genus/strain error contributions. Report model differences continuously, without choosing a winner from visual spread, post hoc thresholds, naive correlation p values or independent-fold intervals.
- Save all predictions, selected parameters, per-candidate/per-neuron inner losses, chemical scales, exact fold lists and reconstructable outer coefficients/kernel states. Check synthetic nonlinear fitting against a separate centered-kernel solve, the unpenalized intercept and raw target units, held-out-data exclusion, independent neuron tuning, and inner/outer source isolation.
- Provide a compact all-neuron error comparison and the complete 13-neuron predicted-versus-observed scatter resources for all three fitted models and both schemes. Keep all 106 points, zeros and extremes, identity lines and matched x/y ranges within each neuron, comparable across all models and schemes. Figures are English. No clipping, binning or recalibration.
- Save a separate exploration bundle under `analysis/explorations/chemical_amplitude_model_comparison_20261018`. Preserve old results, raw data, notebooks and Figure 4, and verify their hashes. Do not select further models after reviewing this comparison.

## Scope, execution evidence and review

Small callable functions and a script using the existing environment; no new notebook, dependency installation, configuration/service changes or new ChatGPT messages. Use the continuing `codex-with-chatgpt` local evidence workflow. Attempt its archive without changing workspace settings; if the known snapshot-size limit recurs, retain the actual failure, direct authorization, protocol, code/input hashes, and real test/run logs locally. Human review occurs after the complete requested comparison. No unresolved decision blocks execution.
