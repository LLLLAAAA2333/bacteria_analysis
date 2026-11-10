# Fixed PLS chemical score: Pro consultation, 2026-10-18

Status: consultation completed; characterization proposal is unconfirmed and has not been executed. No Figure 4 change is authorized by this document.

Message ID: `c2c-consult-fixed-pls-chemistry-20261018-cafcfcf88bce-r1`.

## What is fixed

The investigator requested freezing the current PLS chemical score and sharing the results with GPT Pro. “Current” was interpreted as the latest discussed unit-response full-cohort chemical axis, not as a separate explicit investigator choice between raw and unit versions. The raw-amplitude version remains the comparison.

Score ID: `pls_chemical_score_v1_unit_full_cohort_20261018`. The numerical definition is saved in `poster/data/prepared/fixed_pls_chemical_score_20261018/`: all 162 annotation transforms, all 149 family weights and centers, sign, scale, and the existing 106 scores. Nothing was refitted. Reconstruction of the saved scores differed by at most 3.55e-15, an integrity check only.

## Main opinion

Pro supports retaining the coordinate as a **frozen chemical composition reference learned using neural pairing information**. It can describe which chemical profiles accompany which neural response configurations within this cohort. Freezing makes its definition reproducible; it does not make it independent of the neural data used to learn it.

The full-cohort unit association (Spearman rho 0.621) is a supervised descriptive result. Four ordinary genus-held-out associations (-0.244, 0.455, 0.293, 0.409) limit generalization. Source-purged fits were not performed under the existing provisional sample-size rule. Weak or unstable held-out mapping does not remove the coordinate's descriptive use, but it prevents a general predictive claim.

Raw and unit-refit chemical scores are nearly identical in this cohort (existing Pearson r 0.994686). This is evidence of limited sensitivity to this particular target treatment, not independent validation.

## Current composition interpretation

These are existing constituent-score Pearson loadings, not new calculations, independent validation, individual causal effects, or absolute concentration differences.

| Direction along the fixed score | Reported annotations that anchor the description |
| --- | --- |
| Higher score | Glucaric acid (+0.868), Vitamin B1 (+0.810), Lumichrome (+0.796), Vitamin B7 (+0.740), Betaine (+0.722), Malic acid (+0.710), Choline (+0.707), and some amino-acid-related annotations |
| Lower score | p-Hydroxymandelic acid (-0.668), Phenyllactic acid (-0.664), 2-Hydroxycaproic acid (-0.637), Gama-glutamylalanine (-0.618), Aspartic acid (-0.574), Asparagine (-0.535), and some N-acyl annotations |

The most defensible description is a **contrast among several measured chemical profiles**. Amino-acid-related and organic-acid-related annotations occur on both sides. For example, N-Acetylalanine and N-Acetylserine have opposite loading signs. Therefore this is not yet a general nutrient, acidity, acetylation, pathway, valence, or mechanism axis. All families enter the index, so correlations with its constituents describe its contents rather than validate its biological meaning.

Keep three quantities separate: weights define the linear formula; structure loadings describe observed co-variation with the score; measured concentrations describe each strain's reported ng/mL values. Pro did not receive the complete strain-by-annotation concentration matrix and did not estimate absolute concentration changes.

The metadata allow a measurement-context check, not a verdict about artifacts: some negative-side C18 hydroxy acids have nearby reported RTs, both score directions span C18 and Amide, and a family can contain multiple annotations with different RTs. Preserve all member names. Do not turn a family into a uniquely confirmed molecule or treat measurement proximity as proof of technical covariance.

## One bounded next characterization proposed for discussion

Goal: determine what existing co-variation constitutes this fixed coordinate. Use the existing 106 strains and all 149 families. No model comparison, component selection, feature removal, score redefinition, or new experiments are prerequisites.

1. **Describe an exact algebraic split without fitting.** With the frozen family-centered data h_if = S_if - mu_S,f and G_i = mean_f(h_if), write

   `x_i = sum_f(w_f) * G_i + sum_f[w_f * (h_if - G_i)]`.

   The two terms sum to the existing score. The first represents the common arithmetic level in the current standardized log coordinates; it is not total chemical concentration. The second is the remaining contrast under this particular decomposition; it does not remove every possible co-abundance pattern. Retain their covariance, since the two terms need not be uncorrelated. Do not add their separate variance fractions as independent explained proportions, or replace x with either term. The relationship to an older independently defined global index must be checked from its preprocessing before claiming exact equivalence.

2. **Inspect one complete chemical profile.** Sort strains only by frozen x and display all 149 observed family values, alongside existing weights/loadings, member annotations, reported chemical categories, column, RT and QC. Use a prespecified measurement-based family ordering, retain missing or mixed labels, and do not search enrichment thresholds or select only constituents that fit the proposed interpretation. This is a supporting inspection resource, not an automatic Figure 4 panel.

3. **Separate genus-between and genus-within co-variation descriptively.** Use the same x and constituent matrix to show how much of the observed association reflects genus means versus within-genus differences. Single-strain genera have no within-genus information. Keep the original sampling/weighting explicit; do not treat the resulting constituent associations as independent validation.

Acceptance checks, if the investigator authorizes this work: the frozen x and parameters remain identical; both algebraic terms reconstruct x within numerical precision; all families and strains are represented; covariance and genus coverage remain visible; no downstream choice is tuned to improve the x-y correlation. The sole review milestone would be delivery of these descriptive outputs and their limitations before any Figure 4 change.

Open questions are empirical, not resolved by this consultation: how much of the score follows the arithmetic common level, which profile contrasts persist beyond genus means, and whether observed co-variation clusters in measurement neighborhoods. Existing data may not distinguish biological and technical co-variation completely. Further records already confirmed unavailable are not a prerequisite.

## Neural interpretation and later Figure 4 discussion

The existing unit neural direction emphasizes ADF (+0.599) and ASH (+0.410) versus AWCON (-0.599), with all 13 coordinates retained. It describes a unit-vector configuration; it does not require corresponding increases or decreases in any individual raw amplitude and is not a direct label for excitation, inhibition or behavior.

Pro's optional future drawing suggestion is A: all-strain frozen chemical x versus the existing unit neural y, displaying the supervised descriptive association and full range; B: all 13 raw signed amplitude responses ordered by the same x, with one physical color scale, the full neural weight vector, and raw response norm. No deterministic monotone curve, pooled fold-coordinate scatter, or rank-one reconstruction should replace the observations. This suggestion has not been accepted as a Figure 4 design and no plot was changed.

Codex assessment: the fixed-coordinate composition characterization directly addresses the investigator's current question. The proposed arithmetic split is a transparent accounting identity, not a unique biological separation of abundance and composition. Keep that distinction explicit. Figure design can remain open until the investigator decides how much of this characterization to perform.

## Evidence and review limits

Pro reports reading all five attachments: the new `consultation_briefing(2).md`, all 149 rows and fields of `frozen_family_profile.csv`, all 162 rows of `feature_metadata.csv`, the three scatter panels in `full_cohort_comparison.png`, and the displayed chemical plus all 13 neural weights in `weight_comparison.png`. The original browser-copy response is preserved unchanged in `chatgpt_pro_response.md`; the completed page is in `pro_consultation_completed.jpg`.

Pro did not independently inspect the full per-strain matrix, fitting code, frozen parameter arrays, source splits, test execution, molecular identities, calibration, or database mappings. Test and reconstruction statements were executor reports. No new statistics, model fits or figure edits were performed for this consultation. Codex checked quoted examples against the existing exported tables and verified the protected file hashes.

This was a stable-ID browser-text consultation through the existing Chrome conversation. It was not a verified MCP workspace connection or a successful CLI archive/handoff; the c2c session and approved plan remain null. `consultation_receipt.json` records delivery and scope. Pro's recommendation does not authorize execution of the proposed characterization.
