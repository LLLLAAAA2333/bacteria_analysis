# Figure 4 A/B panel design: discussion after the completed model comparisons

Date: 2026-10-18, Asia/Shanghai.
Message ID: `c2c-consult-fig04-panels-20261018-cafcfcf88bce-r1`.
Workspace: `bacteria_analysis / cafcfcf88bce`.
This is a browser text-and-attachment consultation, not an MCP-verified connection or an execution approval.

## User's present request and scope

After synthesizing many previous sessions, the investigator asks what Figure 4 is now best suited to express, and how its A and B panels should show the relation between chemistry and neural responses. Discuss the proposal first; do not modify figures, run new analyses, fit models, search additional axes, or create a new analysis pipeline. The investigator explicitly authorizes discussion with GPT in Chrome.

This continues the earlier consultation in this same chat, whose message ID was `c2c-consult-fig04-amplitude-axes-20261017-cafcfcf88bce-r1`. Your suggested all-family Ridge test has now been run, followed by two additional investigator-authorized model controls. They are completed results, not pending recommendations.

## The question and definitions that must remain fixed

- All 106 strains from 29 genera, all 13 neurons. Fixed neuron order: ASK, ADL, ASI, AWA, AWB, ASG, ADF, ASH, ASJ, ASEL, ASER, AWCON, AWCOFF.
- The investigator chooses original signed amplitude a, not per-strain L2-normalized u. The purpose is to retain differences in overall amplitude and response configuration. No neuron SD standardization, deletion of zeros, or exclusion of extremes.
- a is a processed SNR-gated coefficient of a saved RMS=1 temporal template, in ΔF/F₀; it is not raw fluorescence. Templates cover 0–39 seconds; SNR threshold 0.5 and at least two animals per condition. Signs follow template orientation and zeros include screening effects.
- Chemistry comprises 162 complete QC annotations and 149 fixed Mass × column measurement families. A family is not a biological pathway or chemical Class. Log₂ concentrations are standardized by training means and sample SD, averaged within families. Family columns are not SD-standardized again.
- Current independent global score g averages all 149 family scores with positive equal family weights. Its construction does not use neural values. This is distinct from the historical neural-supervised four-metabolite global score.
- The investigator previously objected that scatterplots whose x and y are both error reduction do not directly show a chemical quantity versus a neural quantity. They also correctly pointed out that binning unchanged points does not strengthen strain-level association. Latest scatter explorations therefore omit binning.
- A binned empirical response heatmap was explicitly accepted for a different descriptive purpose: which neurons change as g increases. It is still an available candidate, not automatically cancelled by the request for unbinned scatterplots.
- A supervised predicted-amplitude x-axis was explicitly accepted as a candidate. That does not make it an independent chemical score or authorize replacement of the current main figure.
- The poster should have one clear scientific message and English figure text. Main panels should not default to exhaustive matrices, all-model atlases or 13 tiny panels if the comparison becomes unreadable. Keep uncertainties and coverage limits; move detailed inspection resources to supporting materials.

## Current Figure 4 on disk

The first attached image is `fig04_global_score_amplitude_full_range.png`, the complete-range companion to the current two-panel main figure. The ordinary main display restricts A to −0.8 to 0.9 ΔF/F₀, with seven lower observations marked at their true g positions by triangles. All 106 observations remain in every calculation.

- Current A: x = independent global g; y = p = (a − full-cohort mean(a)) · d, where d = beta/||beta|| is the unit 13-neuron OLS slope direction learned using g and all neural observations. The positive fitted slope equals ||beta|| by construction. The projection is descriptive and is not overall neural magnitude ||a|| or independent evidence.
- Current B: 13 neurons × 10 equal-count g bins of 10–11 strains. Color = observed within-bin mean a minus each neuron's full-cohort mean, in ΔF/F₀. Neurons sorted by descending Spearman trend over bin means. Columns are equal width despite unequal g ranges. No row z-scoring, smoothing or heatmap color clipping. This summarizes means, not uncertainty, probability, or independent prediction.
- These panels have not been replaced by subsequent model explorations. No final revised A/B layout is approved.

## Existing univariate and family diagnostics

Independent g: 13D training R² = 2.70%, leave-one-strain error reduction = 0.16%, leave-one-genus reduction = 2.27% strain-equal / 1.95% genus-equal.

Chemical PCA uses all families, centering only, fixed PC1 and PC2 without neural selection/rotation. PC1 and PC2 account for 24.99% and 12.05% of CHEMICAL variance. All displayed y coordinates use the existing global-trained d.

| Axis | Fixed-projection Pearson r | Spearman rho | Leave-one-strain 13D gain | Leave-one-genus 13D gain |
|---|---:|---:|---:|---:|
| Global | 0.231 | 0.259 | 0.16% | 2.27% |
| PC1 | 0.287 | 0.333 | 2.74% | 1.44% |
| PC2 | 0.375 | 0.574 | 6.51% | 1.72% |

Every validation fits preprocessing/PCA/neural regression within its training set and evaluates all 13 original a coordinates, not the shared full-data display projection. PC1 and PC2 were each evaluated as a single predictor, not jointly. Your earlier concern about the global-trained display direction therefore does not invalidate the separate 13D validation.

All 149 single-family models have been examined. Median genus-held-out gain = −0.74%; 52/149 exceed the mean in both strain/genus validation, and 19/149 exceed global in both. Arginine's observed maximum is 17.98% genus-held-out, with 92.2% of its training explained variation in AWCON. It is a post-exploration maximum, not an independently selected strong chemical/neural mechanism. Covariance cancellation cannot be converted into recoverable prediction capacity. No new molecules or score were selected from these results.

The historical four-metabolite score, its six non-member chemical correlates, and local Bacteroides/Bifidobacterium results are different definitions and tasks. Do not transfer their stronger results or chemical interpretation to the present independent score. Neural-to-chemistry prediction was also already explored and is a different prediction direction.

## Completed full-family supervised comparisons

All 149 family vectors predict all 13 raw signed a coordinates. The three full-input models share exactly the same 58 outer folds and 1,479 inner source partitions. Training-only preprocessing and nested genus splitting; animal purging also occurs within inner training sets. Training-mean baselines are specific to each outer training set.

Gain = 1 − pooled model SSE / pooled fold-training-mean SSE. The strain-equal pooled raw-amplitude criterion is primary; genus-equal gives each genus equal total evaluation weight. These are not correlation squared, relative RMSE reductions, or averages of per-neuron R².

| Model | LOGO strain-equal | LOGO genus-equal | Animals purged strain-equal | Animals purged genus-equal |
|---|---:|---:|---:|---:|
| Global single-axis OLS | 2.27% | 1.95% | −1.11% | 1.14% |
| PC1 single-axis OLS | 1.44% | 1.70% | −1.76% | −0.84% |
| PC2 single-axis OLS | 1.72% | 1.26% | −3.65% | −3.52% |
| Shared-penalty Ridge | 9.09% | 5.88% | −0.59% | 0.21% |
| Per-neuron Ridge | 6.27% | 3.91% | −1.74% | −1.18% |
| Per-neuron RBF kernel Ridge | −2.89% | −0.22% | −1.66% | −2.70% |

The second attachment, `neuron_model_comparison.png`, displays all neurons and both schemes. Every cell below is shared Ridge / per-neuron Ridge / RBF gain versus the corresponding training mean:

| Neuron | Genus held out | Shared animals purged |
|---|---|---|
| ASK | 11.87 / 9.47 / 6.58% | 1.61 / −1.79 / −7.83% |
| ADL | −6.96 / −0.35 / −0.98% | −0.17 / −0.13 / −1.78% |
| ASI | 0.69 / −6.16 / −10.44% | 0.14 / 5.35 / 5.39% |
| AWA | −3.73 / −9.83 / −8.00% | −1.20 / −0.06 / −0.84% |
| AWB | 1.54 / −1.83 / 1.41% | −0.33 / −0.38 / −5.27% |
| ASG | −6.37 / −0.04 / 0.00% | 0.23 / 0.51 / 0.49% |
| ADF | 22.56 / 8.94 / 8.82% | 0.62 / −4.10 / −1.63% |
| ASH | 10.30 / −1.57 / 14.18% | −0.86 / −7.77 / −3.28% |
| ASJ | 7.87 / 4.68 / 4.91% | 1.48 / 0.82 / 0.12% |
| ASEL | 1.89 / −2.99 / −5.69% | −2.25 / −0.04 / −1.25% |
| ASER | 0.12 / −1.66 / 1.04% | 0.58 / −0.07 / −0.36% |
| AWCON | 8.50 / 8.50 / −7.54% | −0.72 / −0.74 / −1.44% |
| AWCOFF | 24.55 / 40.94 / 40.02% | −0.54 / −19.41 / 3.02% |

Shared Ridge ordinary LOGO: the six strains with the largest observed 13D amplitude norm account for 53.21% of baseline SSE and 6.08 percentage points of the total 9.09-point gain. The rule was amplitude rank, not best model gains; all observations remain included. No neuron or strain can be described as generally predictive merely because it is a favorable example.

Shared lambda vs per-neuron lambda tests one shared-tuning constraint; RBF tests one particular nonlinear extension. Neither improves pooled predictions in either source scheme. This does not rule out every nonlinear relation.

The third and fourth attachments are `ridge_shared_logo.png` and `ridge_shared_logo_no_shared_animals.png`. They show all 13 outer-fold predicted-versus-observed scatters, one strain per point, with y=x. Axes are matched per neuron across models and schemes. Many panels form vertical strips because predictions stay near training means. There is no binning, clipping, best-neuron selection or recalibration.

## Source dependence and limitations

Ordinary outer training: 77–105 strains; purged outer training: 44–95, inner minimum: 11. There are 49 real animal identities, date::worm_key. Purging removes shared dates as well as animals in these data and reduces training size; performance changes cannot isolate these causes. Do not call the purged scheme an independent external experiment or conclude that the ordinary gain is proven spurious.

Neural templates, screening and chemistry QC remain fixed full-cohort representations. These are conditional internal validations, with no causal chemical intervention or completely independent raw-animal validation. There are no fold-independent CIs or naive correlation p values to add. Chemistry and neural measurements are strain-matched, not concentrations measured in each actual neural stimulus aliquot.

Earlier 17 and latest 16 focused checks passed; saved predictions, selected parameters and partitions were independently reconstructed/audited. Those are executor reports, not this reviewer's independent recomputation. No code/raw data are being supplied in this discussion.

## Layout choices to critically compare

Codex's tentative preference, open to challenge:

1. A directly shows observed neural amplitudes along the fixed independent chemical gradient, e.g. reuse the descriptive 13-neuron × 10-bin response heatmap as the relationship panel. B asks how far complete chemical profiles predict new strains, preferably a compact fixed-order per-neuron paired dot plot of SHARED Ridge gain under ordinary and purged LOGO, with pooled 13D gains stated separately. All-model and 13-scatter atlases become support. This combines a global one-axis descriptor with full-input prediction, so explicitly assess whether the two scientific questions still cohere and whether readers could mistake B for validation of A's heatmap. Sorting/aggregation in A is descriptive and uncertainty is not implied by smooth colors.
2. Your previous recommendation: A = all 13 predicted-versus-observed scatters, B = validation/error summary. Given the actual vertical-strip results and a poster rather than a data-inspection report, is this still the clearest main figure, or does it duplicate the performance message and create too many tiny panels?
3. Current main figure: one learned global projection scatter plus the binned heatmap. Is the projection informative enough to keep as primary evidence, or does it spend space repeating the score-selected direction while hiding other neural coordinates?

Suggest at most one primary A/B layout and one genuinely necessary alternative. If selecting a subset/example would be necessary, give a defensible stated selection rule and disclose that it is exploratory; do not choose AWCOFF simply because its gain is largest or imply it represents all neurons. Prefer layouts supported by the already saved results, and separate any would-require-new-analysis idea from the current recommendation.

## Requested response

1. One sentence for the defensible scientific message now, in Chinese plus one restrained English title; distinguish limited evidence from a claim of no chemical information.
2. Specific A/B proposal: scientific purpose, x/y, each mark/cell, units, observed/predicted status, source scheme, row/column order, uncertainty treatment, and material caveats. Explain why the panels complement each other and what relationship a reader can actually see.
3. Whether an A heatmap is enough or a scatter is indispensable; whether all 13 coordinates must appear in the main figure to avoid cherry-picking; how to avoid an unreadable poster.
4. Which previous visuals should move to support; what claims the recommended main figure cannot support.
5. Name exact attachments actually inspected and what remains unverified. Read all four images, not merely the statistics. No literature search is required. Do not propose a fresh model comparison, additional biological investigation, deletion of extremes or bins/axes chosen to strengthen appearance.

Please reconsider your earlier 13-scatter recommendation in light of these new outcomes. A suggestion is not investigator approval. Keep the response focused on design decisions and grounded scientific interpretation, approximately 1,200–1,800 Chinese characters if feasible, rather than restating the whole analysis history.
