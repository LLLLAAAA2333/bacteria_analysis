# Matched reference-count check

Post hoc sensitivity check motivated by the observed decline in whole-date
holdouts. The original comparison also reduced training records. To separate
this from reference-date transfer, use the same six-source library, exactly
three classifier-training records per source, and identical test animals on
both sides. This is internal exploratory validation, not a new experiment.

For each of the five dates represented by the six repeated strains:

1. Select three calibration animals on that date; all other animals on that
   date are held out globally. Test all repeated sources recorded in those
   held-out animals.
2. For every candidate source present on the test date, compare a reference
   using those three same-date animals with a reference using three animals
   from that source's other date. For other candidate sources, use the same
   three other-date training records in both reference libraries.
3. Reuse the original training-only template learned with the entire test date
   excluded, identically for both references. Time-bin features do not use a
   temporal template. Mean imputation, scaling and classifier fitting use only
   each library's 18 training records.
4. Compare amplitude centroid, amplitude LDA and time-bin LDA. Use 60 random
   reference selections (seed 20261107), with no hyperparameter search. Report
   paired split means/differences; repeated selections are not independent.

The reference condition is selected using recording date and the known library
schedule, never the unknown test source label. All six candidates receive three
training records. No test animal contributes any training record. The comparison
estimates the benefit of references acquired on the test date under this design;
it cannot attribute the difference solely to technical batch effects or prove
independent culture-batch generalization.
