"""Evaluate saved source-held-out regressions; no model fitting or data changes.

Run with the repository's Python environment, or import binary_metrics and
prepare_predictions from a Notebook. Chemical values/margins are in log2 units.
See PROTOCOL.md for the fixed sample, target, and threshold definitions.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.metrics import roc_auc_score, roc_curve


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
AMINO = OUT.parent / "amino_neural_drivers_20261029"
ADF = OUT.parent / "adf_two_amino_information_20261029"
ZERO_TOL = 1e-12
TARGETS = {
    "M": ("1-Methylhistidine", "relative::170.1 / 123.9 | Amide", "methylhistidine_details"),
    "C": ("Citrulline", "relative::176.1 / 159.2 | Amide", "candidate_details"),
}
MODEL_LABELS = {
    "genus_mean": "Genus mean",
    "adf": "ADF only",
    "all_neurons": "13 neurons",
    "partner": "Partner only",
    "partner_adf": "Partner + ADF",
}


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def check_prior_results():
    """Validate all files in both prior delivery manifests, read only."""
    checked = {}
    for folder in (AMINO, ADF):
        manifest = folder / "delivery_manifest.json"
        entries = json.loads(manifest.read_text())["file_hashes"]
        for relative, expected in entries.items():
            path = folder / relative
            assert file_hash(path) == expected, f"Changed prior result: {path}"
        checked[str(folder.relative_to(ROOT))] = {
            "n_files": len(entries), "manifest_sha256": file_hash(manifest)
        }
    return checked


def zero_roundoff(values):
    a = np.asarray(values, dtype=float).copy()
    assert np.isfinite(a).all()
    a[np.abs(a) <= ZERO_TOL] = 0.0
    return a


def binary_metrics(truth, score):
    """Fixed >0 decisions; truth is bool (n,), score is a continuous (n,) margin.

    AUC/BA are NaN with one class; AP is NaN without positives. Undefined
    precision is NaN. The caller applies zero_roundoff to chemical margins.
    """
    truth = np.asarray(truth, dtype=bool)
    score = np.asarray(score, dtype=float)
    assert truth.ndim == score.ndim == 1 and truth.shape == score.shape
    assert truth.size > 0 and np.isfinite(score).all()
    pred = score > 0
    tn = int(np.sum(~truth & ~pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    tp = int(np.sum(truth & pred))
    npos, nneg = tp + fn, tn + fp
    div = lambda x, y: float(x / y) if y else np.nan
    sensitivity, specificity = div(tp, npos), div(tn, nneg)
    return {
        "n": truth.size, "n_positive": npos, "n_negative": nneg,
        "prevalence": npos / truth.size, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / truth.size,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": div(tp, tp + fp), "f1": div(2 * tp, 2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(truth, score)) if npos and nneg else np.nan,
        "average_precision": float(average_precision_score(truth, score)) if npos else np.nan,
        "n_predicted_positive": int(pred.sum()), "n_zero_scores": int((score == 0).sum()),
        "n_unique_scores": int(np.unique(score).size),
    }


def prepare_predictions():
    """Return a long (520, p) table: 2 targets x 5 fixed models x 52 strains."""
    saved_adf = pd.read_csv(ADF / "predictions.csv")
    rows, checks = [], {}
    identity = ["strain", "genus", "source_group"]
    for target, (label, family, subdir) in TARGETS.items():
        path = AMINO / subdir / "predictions.csv"
        saved = pd.read_csv(path)
        saved = saved.loc[saved.target.eq(family)]
        reference = saved.loc[saved.model.eq("only::ADF")].sort_values("strain").reset_index(drop=True)
        reproduced = saved_adf.loc[
            saved_adf.task.eq("reference_decoding") & saved_adf.coordinate.eq("relative")
            & saved_adf.target.eq(target)
        ].sort_values("strain").reset_index(drop=True)
        assert reference[identity].equals(reproduced[identity])
        np.testing.assert_allclose(reference[["observed", "predicted", "baseline"]],
                                   reproduced[["observed", "predicted", "baseline"]], atol=1e-12, rtol=0)
        checks[f"{target}_reference_prediction_max_error"] = float(np.max(np.abs(
            reference.predicted.to_numpy() - reproduced.predicted.to_numpy())))

        def add(frame, model, prediction, baseline, source):
            item = frame[identity + ["state_id", "observed"]].copy()
            item["target"], item["chemical"], item["model"] = target, label, model
            item["model_label"] = MODEL_LABELS[model]
            item["predicted"] = frame[prediction].to_numpy()
            item["genus_baseline"] = frame[baseline].to_numpy()
            item["input_file"] = str(source.relative_to(ROOT))
            item["requires_partner_chemical"] = model in ("partner", "partner_adf")
            rows.append(item)

        for original, model in [("only::ADF", "adf"), ("full", "all_neurons")]:
            add(saved.loc[saved.model.eq(original)], model, "predicted", "baseline", path)
        add(reference, "genus_mean", "baseline", "baseline", path)
        conditional = saved_adf.loc[
            saved_adf.task.eq("conditional_decoding") & saved_adf.coordinate.eq("relative")
            & saved_adf.target.eq(target)
        ]
        add(conditional, "partner", "baseline", "genus_baseline", ADF / "predictions.csv")
        add(conditional, "partner_adf", "predicted", "genus_baseline", ADF / "predictions.csv")

    data = pd.concat(rows, ignore_index=True).sort_values(["target", "model", "strain"])
    assert len(data) == 520
    assert not data.duplicated(["target", "model", "strain"]).any()
    for target, block in data.groupby("target"):
        ref = block.loc[block.model.eq("genus_mean")].set_index("strain").sort_index()
        assert len(ref) == 52 and ref.genus.nunique() == 9 and ref.source_group.nunique() == 5
        for model, part in block.groupby("model"):
            part = part.set_index("strain").sort_index()
            assert part.index.equals(ref.index) and part[["genus", "source_group"]].equals(ref[["genus", "source_group"]])
            np.testing.assert_allclose(part[["observed", "genus_baseline"]],
                                       ref[["observed", "genus_baseline"]], atol=1e-12, rtol=0)
    # Use one common, saved baseline per strain; only sub-picounit rounding differs.
    canonical = data.loc[data.model.eq("genus_mean"), ["target", "strain", "observed", "genus_baseline"]]
    data = data.drop(columns=["observed", "genus_baseline"]).merge(
        canonical, on=["target", "strain"], validate="many_to_one")
    data["observed_margin"] = zero_roundoff(data.observed - data.genus_baseline)
    data["score"] = zero_roundoff(data.predicted - data.genus_baseline)
    data["true_positive"] = data.observed_margin.gt(0)
    data["predicted_positive"] = data.score.gt(0)
    data["absolute_error"] = np.abs(data.observed - data.predicted)
    return data, checks


def evaluate_group(frame):
    metrics = binary_metrics(frame.true_positive, frame.score)
    mse = float(np.mean((frame.observed - frame.predicted) ** 2))
    baseline_mse = float(np.mean((frame.observed - frame.genus_baseline) ** 2))
    metrics.update({
        "n_genera": frame.genus.nunique(), "n_sources": frame.source_group.nunique(),
        "n_zero_observed_margins": int(frame.observed_margin.eq(0).sum()),
        "mse": mse, "rmse": np.sqrt(mse), "mae": float(frame.absolute_error.mean()),
        "genus_baseline_mse": baseline_mse, "genus_baseline_rmse": np.sqrt(baseline_mse),
        "gain_vs_genus_mean": 1 - mse / baseline_mse if baseline_mse else np.nan,
    })
    return metrics


def independent_checks(frame, metrics):
    """Verify AUC with pairwise wins, and AP by grouped score thresholds."""
    y, score = frame.true_positive.to_numpy(), frame.score.to_numpy()
    pos, neg = score[y], score[~y]
    comparison = pos[:, None] - neg[None, :]
    auc = float(np.mean((comparison > 0) + 0.5 * (comparison == 0)))
    ap, previous_tp = 0.0, 0
    for threshold in np.sort(np.unique(score))[::-1]:
        selected = score >= threshold
        tp = int(y[selected].sum())
        ap += (tp - previous_tp) / y.sum() * tp / selected.sum()
        previous_tp = tp
    np.testing.assert_allclose([auc, ap], [metrics["roc_auc"], metrics["average_precision"]], atol=1e-14, rtol=0)
    # Compare score>0 predictions to sklearn's >=threshold curve convention.
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    fixed_fpr = metrics["fp"] / metrics["n_negative"]
    fixed_tpr = metrics["sensitivity"]
    assert np.any(np.isclose(fpr, fixed_fpr) & np.isclose(tpr, fixed_tpr))
    assert (fpr[0], tpr[0], fpr[-1], tpr[-1]) == (0, 0, 1, 1)
    assert np.all(np.diff(fpr) >= 0) and np.all(np.diff(tpr) >= 0)
    assert metrics["tn"] + metrics["fp"] == metrics["n_negative"]
    assert metrics["fn"] + metrics["tp"] == metrics["n_positive"]
    assert sum(metrics[k] for k in ("tn", "fp", "fn", "tp")) == len(frame)
    return {"pairwise_auc": auc, "threshold_block_ap": float(ap), "fixed_point_on_roc": True}


def check_saved_regression_metrics(overall):
    checks = []
    conditional = pd.read_csv(ADF / "performance.csv")
    for target, (_, family, subdir) in TARGETS.items():
        previous = pd.read_csv(AMINO / subdir / "performance.csv")
        for model, original in [("adf", "only::ADF"), ("all_neurons", "full")]:
            old = previous.loc[previous.target.eq(family) & previous.model.eq(original)
                               & previous.weighting.eq("strain_equal")].iloc[0]
            new = overall.loc[overall.target.eq(target) & overall.model.eq(model)].iloc[0]
            np.testing.assert_allclose(new[["rmse", "gain_vs_genus_mean"]].astype(float),
                                       old[["rmse", "gain"]].astype(float), atol=1e-12, rtol=0)
            checks.append(f"{target}:{model}")
        old = conditional.loc[conditional.task.eq("conditional_decoding")
                              & conditional.coordinate.eq("relative") & conditional.target.eq(target)
                              & conditional.weighting.eq("strain_equal")].iloc[0]
        p = overall.loc[overall.target.eq(target) & overall.model.eq("partner")].iloc[0]
        a = overall.loc[overall.target.eq(target) & overall.model.eq("partner_adf")].iloc[0]
        gain = 1 - a.mse / p.mse
        np.testing.assert_allclose([p.rmse, a.rmse, gain], [old.baseline_rmse, old.rmse, old.gain], atol=1e-12, rtol=0)
        checks.append(f"{target}:conditional")
    return checks


def synthetic_checks():
    # Deliberately tied scores: pairwise AUC=5/8; grouped AP=7/12.
    result = binary_metrics([False, True, False, True], [-1, 0, 1, 1])
    np.testing.assert_allclose([result["roc_auc"], result["average_precision"]], [5/8, 7/12])
    assert [result[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]
    # Complete shrinkage: zero is predicted negative, ranking gives AUC=1/2.
    result = binary_metrics([True, False, True, False], [0, 0, 0, 0])
    assert result["roc_auc"] == result["average_precision"] == result["balanced_accuracy"] == 0.5
    assert result["tp"] == result["fp"] == 0 and np.isnan(result["precision"])
    # One-class subgroups must not silently acquire a two-class score.
    result = binary_metrics([False, False], [-1, 1])
    assert all(np.isnan(result[k]) for k in ["roc_auc", "balanced_accuracy", "average_precision"])
    result = binary_metrics([True, True], [-1, 1])
    assert np.isnan(result["roc_auc"]) and np.isnan(result["balanced_accuracy"])
    assert result["average_precision"] == 1.0
    np.testing.assert_equal(zero_roundoff([-2e-12, -1e-13, 0, 1e-13, 2e-12]), [-2e-12, 0, 0, 0, 2e-12])
    return 5


def main():
    before = check_prior_results()
    n_synthetic = synthetic_checks()
    data, checks = prepare_predictions()
    data.to_csv(OUT / "per_strain_predictions.csv", index=False)
    overall_rows, confusion_rows, curve_rows, ecdf_rows = [], [], [], []
    verification = {"prior_manifests_before": before, "n_synthetic_checks": n_synthetic, **checks}
    verification["independent_binary_checks"] = {}
    for (target, model), frame in data.groupby(["target", "model"], sort=False):
        meta = {"target": target, "chemical": TARGETS[target][0], "model": model, "model_label": MODEL_LABELS[model]}
        metrics = evaluate_group(frame)
        overall_rows.append({**meta, **metrics})
        verification["independent_binary_checks"][f"{target}:{model}"] = independent_checks(frame, metrics)
        counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
        for actual in (0, 1):
            for predicted in (0, 1):
                confusion_rows.append({**meta, "observed_class": actual, "predicted_class": predicted,
                                       "count": counts[actual, predicted], "row_total": counts[actual].sum(),
                                       "row_fraction": counts[actual, predicted] / counts[actual].sum()})
        fpr, tpr, thresholds = roc_curve(frame.true_positive, frame.score, drop_intermediate=False)
        for x, y, threshold in zip(fpr, tpr, thresholds):
            curve_rows.append({**meta, "curve": "ROC", "x": x, "y": y, "threshold_ge": threshold})
        precision, recall, thresholds = precision_recall_curve(frame.true_positive, frame.score, drop_intermediate=False)
        assert recall[0] == 1 and recall[-1] == 0 and precision[-1] == 1
        for x, y, threshold in zip(recall, precision, np.r_[thresholds, np.nan]):
            curve_rows.append({**meta, "curve": "PR", "x": x, "y": y, "threshold_ge": threshold})
        for rank, error in enumerate(np.sort(frame.absolute_error), start=1):
            ecdf_rows.append({**meta, "absolute_error": error, "fraction": rank / len(frame)})

    overall = pd.DataFrame(overall_rows)
    overall.to_csv(OUT / "metrics_overall.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(OUT / "confusion_matrices.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / "curve_coordinates.csv", index=False)
    pd.DataFrame(ecdf_rows).to_csv(OUT / "error_ecdf.csv", index=False)
    for group in ("source_group", "genus"):
        rows = []
        for (target, model, value), frame in data.groupby(["target", "model", group]):
            rows.append({"target": target, "model": model, group: value, **evaluate_group(frame)})
        pd.DataFrame(rows).to_csv(OUT / f"metrics_by_{group}.csv", index=False)
    verification["previous_regression_metrics_reproduced"] = check_saved_regression_metrics(overall)
    verification["prior_manifests_after"] = check_prior_results()
    assert before == verification["prior_manifests_after"]
    verification.update({"n_rows": len(data), "n_strains": data.strain.nunique(),
                         "n_genera": data.genus.nunique(), "n_sources": data.source_group.nunique(),
                         "same_truth_and_genus_baseline_for_all_models": True})
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    inputs = sorted(set(data.input_file))
    config = {"zero_tolerance_log2": ZERO_TOL, "positive_rule": "margin > 0",
              "chemical_coordinate": "log2 reported level minus panel log2 mean (149 families)",
              "n_models_fit_this_run": 0, "threshold_optimized_on_test": False,
              "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
              "input_sha256": {p: file_hash(ROOT / p) for p in inputs},
              "protocol_sha256": file_hash(OUT / "PROTOCOL.md")}
    (OUT / "parameters.json").write_text(json.dumps(config, indent=2) + "\n")
    print(overall[["target", "model", "n_positive", "n_negative", "accuracy", "balanced_accuracy",
                   "roc_auc", "average_precision", "rmse", "gain_vs_genus_mean"]].to_string(index=False))
    print(f"Verified {sum(v['n_files'] for v in before.values())} prior files; {n_synthetic} edge-case checks passed.")


if __name__ == "__main__":
    main()
