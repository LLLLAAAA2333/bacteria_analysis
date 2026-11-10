## 01_single_animal_methods

Global leave-one-animal-out classification of 106 known culture sources (49 animals; 607 animal–source records). The first five classifiers use 13 training-template amplitudes; the last two use eight 5-s bins per neuron. Dates are weighted equally within source and sources equally. Top-5 is a candidate-list hit rate, not exact identification. These exploratory comparisons use the same cohort; the observed best method is not independently selected or confirmed.

## 02_animal_number

Fixed training budget: two animals per date (18 total), 60 whole-animal splits, and a 106-source candidate library throughout. Each panel keeps its evaluated source–date conditions fixed across test animal counts; panels differ in eligible cohorts and must not be joined. Responses from distinct held-out animals receiving the same source on the same date are averaged. Lines are split means; bands are 10th–90th split percentiles, not confidence intervals. Combinations and splits reuse animals. These models have less training data than Figure 01.

## 03_confusion_pairs

The 12 source pairs with the largest mean of the two directed confusion rates, selected separately for each LDA representation from global animal holdouts. A and B follow the displayed left/right source IDs. Rates weight dates equally within source; exact score ties are fractional. Each source has only 4–14 animal records, so large rates can be driven by few errors. This selected view does not define stable biological equivalence groups; full matrices and per-source coverage are supplied.

## 04_date_and_missingness

The same global animal-holdout predictions ranked among all 106 sources (left), or restricted to 11–13 sources observed in the known test date in training (right). Dotted lines are the relevant uniform guessing rates. Date-only prediction knows the recording date, not the response. Missingness uses only 13 observed/not-observed indicators. The ASH/ASJ control has no missing channels but only two neurons, so it cannot isolate a causal missing-data effect. Conditioning on date changes the classification task; it is not batch correction.

## 05_date_transfer

Six sources recorded on two dates each; a six-source candidate library in both comparisons. Whole-date holdouts exclude every animal and response from that date during template and classifier fitting. Both evaluations use the same source observations but different training budgets. Dotted line: 1/6 chance. All sources are Bacteroides; recording date does not identify culture-batch independence. The two temporal-feature models are explicitly post hoc sensitivity checks.

## 06_date_prediction

Logistic classification of nine recording dates under whole-animal holdout, with dates weighted equally. Dotted line: 1/9 chance. Each date measured a different source panel, so performance can arise from biological source composition, technical conditions, or both. This diagnostic does not estimate the fraction of source accuracy caused by batch artifacts.

## 07_complete_case

Selected sources with at least three complete 13-neuron animal records (51 sources; 159 records). Classifiers train and test only on these complete records under global animal holdout; temporal templates use only outer-training animals. No feature imputation is needed for this cohort. Dotted line: 1/51 chance. This selected, smaller library is not directly comparable to the full 106-source task. Temporal models are post hoc sensitivity checks.

## 08_date_matched

Post hoc matched-count sensitivity check: exactly three classifier-training records per candidate source, identical test animals, and a six-source library in both conditions. For sources present on the test date, references come from three calibration animals on that date or three animals from the other recorded date; the remaining candidates have identical references. Temporal templates are learned without the entire test date and held fixed between conditions. Bars are means over 60 reference selections; whiskers are 10th–90th split percentiles, not confidence intervals. Dotted line: 1/6 chance. All six sources are Bacteroides. The comparison controls classifier training count, but cannot distinguish technical date effects from other date-associated changes.

## full_confusion_amplitude_lda

Full row-normalized global animal-holdout confusion matrix. Sources are ordered by genus then ID; gray boundaries mark genera. Dates are weighted equally within source, and tied winners receive fractional weight. The matrix is an exhaustive inspection resource.

## full_confusion_timebins_lda

Full row-normalized global animal-holdout confusion matrix. Sources are ordered by genus then ID; gray boundaries mark genera. Dates are weighted equally within source, and tied winners receive fractional weight. The matrix is an exhaustive inspection resource.
