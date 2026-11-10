# One shared chemical–neural amplitude axis

Revision 1. Fixed before fitting on 2026-10-18 (Asia/Shanghai).

## Goal and authorization

The investigator explicitly requested: “可以接受横轴也用神经数据学习权重。先按单成分 PLS-SVD 做一次探索，保留全部 family 和原始 amplitude，看看相关性、两侧权重和留出验证结果，暂时不要改 Figure 4。”

This authorizes the single-component exploration discussed in `docs/handoffs/fig04_monotone_axes_chatgpt_pro_20261018/proposed_axes_plan.md`. The present file instantiates reproducible implementation details; it is not a claim that the investigator separately reviewed this file. The historical discussion and its receipt remain unchanged. No additional model, component search, feature selection, or Figure 4 change is authorized.

## Fixed inputs and method

Reuse the existing 106 strains, 29 genera, all 162 QC annotations grouped into all 149 fixed measurement families, and all 13 signed raw template-amplitude coefficients. Reuse the frozen neural templates, SNR gating, chemical QC, genus labels and `date::worm_key` source membership from the earlier amplitude work. Check their input hashes and preserve prior outputs. No raw-data or template refitting.

In each training set, standardize each log2 annotation using its training mean and sample SD (`ddof=1`), then average within each fixed family. Do not apply another family SD scaling. Fail explicitly for a constant training annotation rather than drop it.

Center the family matrix S and raw neural matrix A on training means. Fit exactly `PLSSVD(n_components=1, scale=False)`, the leading singular-vector pair of centered `S.T @ A`. Normalize the two public weight vectors to unit length as in PLSSVD. Set the largest-absolute chemical weight positive (ties use fixed sorted family order), flipping both weights together. Do not flip axes using test results.

Readouts are `x=(S-mean_S_train) @ w` and `y=(A-mean_A_train) @ v`. x is a dimensionless chemical contrast; y is an observed raw-amplitude projection in ΔF/F0. No neuron SD scaling, per-strain response normalization, ranks as fitting inputs, removed zeros/extremes, whitening, nonlinear fit or predicted amplitude on the y axis. The fitting objective is covariance, not correlation or monotonicity.

## Four-block internal validation

Before reading any model result, fix one deterministic, approximately strain-balanced allocation of intact genera into four test blocks. Sort genera by descending strain count, breaking ties alphabetically. Assign the next genus to the least populated block (ties: fewer genera, then block number). When the number of remaining genera equals the number still needed to give every block at least two genera, restrict assignments to blocks below that minimum. This keeps each test block multi-genus even though Bacteroides alone contains 29 strains. No random seed, outcomes or chemical values enter this allocation. Animal/date identities are used to audit and purge its training sets, not to choose a favorable allocation.

Save the exact assignments and source audit **before** fitting. Each block must contain at least 15 test strains and two genera. Run the ordinary scheme and, where feasible, the same block after removing every training strain sharing any animal with any test strain. Audit dates separately. Retain the discussion's provisional minimum of 40 training strains for both schemes; smaller sets are marked infeasible, not fitted. A metadata-only preliminary check already showed that source purging can make several blocks too small. Do not change the allocation or thresholds to obtain results. Report partial or wholly infeasible source-isolated validation explicitly.

Every training set independently refits annotation scales, both centers and both weights. The test responses are used only to read out y and evaluate; they never enter a fitted state. One component has no inner tuning.

Primary metric: Spearman rho within each held-out block. Secondary: Pearson r. Also fix a training-only scalar calibration `gamma=sum(x*y)/sum(x*x)` and report held-out projected-amplitude RMSE and `1-SSE/(sum(y*y))`, relative to the training-mean neural projection y=0. These amplitude metrics do not measure full 13-dimensional prediction. No pooled OOF correlation, average-fold confidence interval or naive correlation p value. Each fold has a different learned pair of axes; do not concatenate their coordinates as one common measurement.

No minimum meaningful rho was selected by the investigator. Report continuous estimates and their variation without declaring a numerical pass threshold. Undefined correlations are explicitly identified. Nonpositive/unstable held-out relationships or incomplete source isolation limit a stable-monotonic-axis claim; they do not trigger another component or model search.

## Weights, interpretation and outputs

Save all 149 chemical weights with their member annotations, all 13 neural weights, training centers/scales and reconstructable states for every fitted model. Include descriptive structure loadings (correlation of each input coordinate with its own score); these are not independent molecular effects. Compare chemical directions in the shared original log2-annotation coordinates `theta_m=w_family(m)/(family_size*SD_m_train)`, and neural directions in the existing raw-amplitude coordinates. Absolute cosine summaries resolve the arbitrary global sign only for descriptive stability; never use full-cohort directions to alter validation readouts.

Provide the exploratory full-cohort scatter, both weight displays, the full observed 13-neuron response resource, separate held-out scatter panels for each estimable block, CSV exports and a compact readable HTML/Markdown report under this directory. Chemical weight plot labels may show the 20 largest absolute weights with that display rule disclosed; all families remain in fitting and in the complete table. All figure text is English, ranges retain extremes and no color clipping or row normalization is used.

Keep the callable analysis functions small and usable from an existing notebook. Do not create or execute a notebook, modify Figure 4/captions/catalogue, install dependencies or alter services/configuration. No new ChatGPT messages are needed for this execution.

## Checks and human review

Before fitting the cohort, use focused synthetic checks for the SVD definition and raw scaling, training/test separation, fixed projection, sign rule, grouped/source-isolated partitions and tied-rank metrics. Independently reconstruct exported scores and metrics from saved inputs and weights, audit train-only scales and source exclusions, compare all fits with a direct SVD, and verify protected input/previous-output hashes. Inspect the generated exploratory plots for readable labels and complete ranges. Retain real commands, hashes and exit codes locally. Continue the local codex-with-chatgpt evidence workflow; its known whole-workspace byte limit must not prompt configuration changes or block the directly authorized analysis.

Human review occurs after the complete requested exploration. This run does not authorize replacement of Figure 4 or a further method search. Previously explored cohort, fixed representations, correlated measurements and incomplete source-isolated coverage remain limitations of internal validation.
