# Execution evidence

The human authorized one single-component PLS-SVD exploration with all families and raw amplitudes, both weight sets and held-out results, without changing Figure 4. The exact instruction is retained in PROTOCOL.md and analysis_complete.json.

- The C2C session and plan were null. Its plan-archive and snapshot commands each failed the whole-workspace byte limit (actual logs and exit codes retained). No successful C2C approval/begin, handoff, independent ChatGPT review or new external message is claimed. No workspace settings were changed to bypass that limit.
- Five synthetic checks passed on the second test attempt. The first attempt failed an arbitrary assertion that a shifted held-out score mean exceed 1; it was replaced by direct verification of the frozen training-scale projection and a nonzero test mean. The fitting implementation did not change. Both attempts and code hashes are retained.
- One numerical execution fitted the full cohort and four ordinary training folds. All four animal-purged folds were skipped for insufficient training size under the locked design. analysis_complete.json guards against repeated fitting.
- The independent algebra/SVD export audit passed: five fitted states, eight source partitions and nine metric rows. It read saved fits and did not refit PLSSVD or select a new model.
- A report-only update repaired a clipped heatmap strip label and added descriptive interpretation. The exact source used for numerical fitting is preserved under code_at_fit/. The model states, scores, weights, metrics and fold results were hash-checked unchanged during report rendering.
- All four PNG resources were visually inspected, including the corrected heatmap. The HTML loaded all four embedded images, had no page overflow, and exposed tables with 9, 14, 6 and 150 rows (including headers). report_preview.jpg shows the rendered result. The result page was kept open in the in-app browser.
