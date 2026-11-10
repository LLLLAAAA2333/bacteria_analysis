# Execution evidence

The user requested a unit-response y-axis comparison. PROTOCOL.md fixes the three readings before fitting: saved raw amplitude, unit target with one-component PLS-SVD refit, and a frozen-raw-axis projection control that changes the neural input only. No main-figure edit or new external message was performed.

- The previous four-block design is copied byte-for-byte, with the same infeasible animal-purged folds. No split or sample-size threshold was changed.
- All nine focused tests passed on the first attempt. They check row-unit invariants, zeros/signs, sample-local normalization, undefined responses, direct unit-target SVD, fixed raw axes, training-only centers, raw scaling and grouped validation.
- One numerical run made five new unit-target PLS-SVD fits. The five raw fits were reused; five controls retained raw w/v and recalibrated their own training unit center/scalar slope. No repeated fitting was performed.
- An independent algebra export audit reconstructed 18 new metric rows, five comparison rows and all ten new unit/control states. It verified all raw result-table rows were reused, all 149 families/13 coordinates/106 strains were retained and 454 zero coordinates were preserved.
- Source used for the numerical run is preserved under code_at_fit/. A subsequent report-only edit removed pandas pivot-axis header labels. Model states, coordinates, weights and metrics were hash-checked unchanged during report rendering.
- All three scientific PNG resources were visually inspected. All 15 scatter panels retain their complete points and ranges. The HTML loaded all three embedded images without page overflow; tables have 6/14/6/11/150 rows including headers. Header/data cell counts match. report_preview.jpg is the browser proof; the report tab was kept open.
- The C2C session/plan remain null. Its archive and snapshot each failed the known whole-workspace byte limit; actual logs/exit codes are retained. No successful C2C approval/begin/review/handoff is claimed, and no configuration was changed to bypass it. Direct user authorization, scoped source snapshots, input hashes and real test/run/audit logs provide local execution evidence.
