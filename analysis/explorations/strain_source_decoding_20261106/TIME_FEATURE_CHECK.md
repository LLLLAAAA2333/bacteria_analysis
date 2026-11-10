# Follow-up check of temporal features

Added after inspecting the prespecified single-animal results on 2026-11-06.
Eight-bin shrinkage LDA had higher observed accuracy than amplitude LDA. This
prompted a **post hoc sensitivity check**, not a new confirmatory test:

- Apply the already-fixed time-bin LDA and logistic models to both existing
  six-strain animal/date-transfer splits.
- Apply the same models to the already-defined complete-case cohort.
- Reuse exactly the saved split membership. Fit imputation, scale, and classifier
  on the corresponding training records only. No hyperparameter optimization or
  change in feature windows, labels, candidate libraries, or split definitions.

The original protocol, analysis code, and numerical outputs remain unchanged.
These supplemental results must be identified as follow-up checks. They test
whether the apparent advantage of temporal features survives the existing date
and observation-coverage controls; they do not provide independent replication.
