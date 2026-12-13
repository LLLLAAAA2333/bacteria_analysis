"""Report figures that count each actual stimulus presentation as one trial."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

TRIAL_KEY = ["date", "worm_key", "segment_index"]
TIME = [str(i) for i in range(40)]
SCHEMES = ("six_strains_animal", "six_strains_date")


def read_curves(parquet, strains, metadata, cells=None):
    filters = [("sample_id", "in", list(strains))]
    if cells is not None:
        filters.append(("neuron_class", "in", list(cells)))
    curves = pd.read_parquet(parquet, filters=filters).reset_index()
    assert not curves.duplicated(TRIAL_KEY + ["neuron_class"]).any()
    assert np.isfinite(curves[TIME].to_numpy()).all()
    labels = metadata[TRIAL_KEY + ["sample_id", "record_id", "animal_id", "animal_record_id"]]
    joined = curves.merge(labels, how="left", on=TRIAL_KEY + ["sample_id"], validate="many_to_one")
    assert joined.record_id.notna().all() and len(joined) == len(curves)
    return joined


def response_summary(parquet, metadata):
    curves = read_curves(parquet, ("A231", "A232"), metadata, cells=("AWA", "AWB"))
    rows = []
    for (neuron, strain), group in curves.groupby(["neuron_class", "sample_id"]):
        values = group[TIME].to_numpy(dtype=float)
        n = group.record_id.nunique()
        assert n == len(values)
        window = values[:, :10].mean(axis=1)
        rows.append(pd.DataFrame({
            "neuron": neuron, "strain": strain, "time_s": np.arange(40),
            "n_trials": n, "n_animals": group.animal_id.nunique(),
            "mean_dff": values.mean(axis=0),
            "sem_dff": values.std(axis=0, ddof=1) / np.sqrt(n),
            "positive_trials_0_to_10_s": int((window > 0).sum()),
            "negative_trials_0_to_10_s": int((window < 0).sum())
        }))
    return pd.concat(rows, ignore_index=True)


def checkpoint_predictions(trial_directory, metadata):
    verified = json.loads((trial_directory / "checkpoint_verification.json").read_text())
    groups = []
    for fold in verified["completed_folds"]:
        path = trial_directory / "folds" / f"{fold:02d}" / "predictions.parquet"
        groups.append(pd.read_parquet(path, filters=[("model", "=", "all_methods")]))
    predictions = pd.concat(groups, ignore_index=True)
    assert not predictions.duplicated(TRIAL_KEY).any()
    assert (predictions.n_candidates == 106).all()
    assert (predictions.correct.astype(bool) == (predictions.sample_id == predictions.predicted)).all()
    assert len(predictions) == verified["tested_trials"]
    refs = metadata.set_index("record_id")[TRIAL_KEY + ["sample_id"]]
    tested = predictions.set_index("record_id")[TRIAL_KEY + ["sample_id"]]
    pd.testing.assert_frame_equal(tested.sort_index(), refs.loc[tested.index].sort_index(),
                                  check_dtype=False)
    return predictions


def first_date_counts(predictions, metadata):
    date = metadata.date.min()
    first = predictions[predictions.date.eq(date)]
    assert set(first.record_id) == set(metadata.loc[metadata.date.eq(date), "record_id"])
    sources = sorted(first.sample_id.unique())
    reported = first.predicted.where(first.predicted.isin(sources), "Other")
    matrix = pd.crosstab(first.sample_id, reported).reindex(
        index=sources, columns=sources + ["Other"], fill_value=0)
    assert matrix.to_numpy().sum() == len(first)
    assert np.trace(matrix[sources].to_numpy()) == first.correct.sum()
    return first, matrix.rename_axis(index="true_source", columns="predicted_source")


def six_source_predictions(root, parquet, metadata, directory):
    sys.path.insert(0, str(root / "poster/src"))
    from poster_analysis import strain_identification as si
    from poster_analysis import strain_identification_optimization as opt

    run = root / "analysis/explorations/strain_source_optimization_20261106"
    folds = pd.read_csv(run / "split_audit.csv")
    folds = folds.loc[folds.scheme.isin(SCHEMES) & folds.level.eq("outer")]
    selections = pd.read_csv(run / "selected_candidates.csv")
    selections = selections.loc[selections.scheme.isin(SCHEMES) & selections.selector.eq("nested_all")]
    folds = folds.merge(selections[["scheme", "fold", "candidate"]], on=["scheme", "fold"],
                        validate="one_to_one")
    recorded = pd.read_csv(run / "readable_confusion_six_strains_animal.csv", index_col=0)
    sources = recorded.index.tolist()
    assert len(sources) == 6 and set(sources) == set(recorded.columns)
    meta = metadata.loc[metadata.sample_id.isin(sources)].reset_index(drop=True)
    assert not meta.duplicated(TRIAL_KEY).any()
    curves = read_curves(parquet, sources, meta)
    row_index = meta.reset_index().set_index("record_id")["index"]
    cells = {name: i for i, name in enumerate(si.NEURON_ORDER)}
    raw = np.full((len(meta), len(cells), len(TIME)), np.nan)
    raw[curves.record_id.map(row_index).to_numpy(), curves.neuron_class.map(cells).to_numpy()] = curves[TIME].to_numpy()
    np.testing.assert_array_equal(np.isfinite(raw).all(axis=2).sum(axis=1), meta.n_neurons)
    lookup = {x["candidate"]: x for x in opt.candidate_grid()}
    out, audits = [], []
    # The chosen feature and penalty are frozen training-only selections from the corresponding archived fold.
    # Refit all learned quantities on individual training trials, using only that fold's original membership.
    with threadpool_limits(limits=1):
        for fold in folds.itertuples():
            train_parents = json.loads(fold.train_records)
            test_parents = json.loads(fold.test_records)
            train = np.flatnonzero(meta.animal_record_id.isin(train_parents))
            test = np.flatnonzero(meta.animal_record_id.isin(test_parents))
            assert set(meta.iloc[train].animal_record_id) == set(train_parents)
            assert set(meta.iloc[test].animal_record_id) == set(test_parents)
            assert not set(meta.iloc[train].animal_id) & set(meta.iloc[test].animal_id)
            assert set(meta.iloc[train].sample_id) == set(sources)
            if fold.scheme == "six_strains_date":
                assert not set(meta.iloc[train].date) & set(meta.iloc[test].date)
            spec = lookup[fold.candidate]
            bases, _ = opt.fit_time_bases(raw, meta, train)
            train_x = opt.feature_bundle(raw[train], bases)[spec["feature"]]
            test_x = opt.feature_bundle(raw[test], bases)[spec["feature"]]
            state = opt.fit_model(train_x, meta.iloc[train].sample_id, spec)
            score = opt.score_model(state, test_x)
            assert score.shape == (len(test), 6) and np.isfinite(score).all()
            # Follow the original six-class ranking, checking all winners are unique.
            ranked = si.rank_scores(score, state["classes"], meta.iloc[test].sample_id.to_numpy())
            assert ranked.n_top_ties.eq(1).all()
            rows = meta.iloc[test][["record_id", *TRIAL_KEY, "animal_id", "animal_record_id", "sample_id"]].reset_index(drop=True)
            rows["scheme"], rows["fold"], rows["candidate"] = fold.scheme, fold.fold, fold.candidate
            rows["predicted"] = ranked.predicted
            rows["correct"] = rows.sample_id.eq(rows.predicted)
            np.testing.assert_array_equal(rows.correct, ranked.correct.astype(bool))
            out.append(rows)
            audits.append({"scheme": fold.scheme, "fold": fold.fold, "candidate": fold.candidate,
                           "n_train_trials":len(train), "n_test_trials":len(test),
                           "n_train_animals":meta.iloc[train].animal_id.nunique(),
                           "n_test_animals":meta.iloc[test].animal_id.nunique()})
    result = pd.concat(out, ignore_index=True)
    for scheme in SCHEMES:
        subset = result[result.scheme.eq(scheme)]
        assert set(subset.record_id) == set(meta.record_id) and not subset.record_id.duplicated().any()
    pd.DataFrame(audits).to_csv(directory / "six_sources_trial_folds.csv", index=False)
    return result


def make_data(root, directory):
    directory.mkdir(parents=True, exist_ok=True)
    base = root / "analysis/explorations/strain_trial_methods_20261107"
    meta = pd.read_csv(base / "trial_metadata.csv", dtype={"date": str})
    assert len(meta) == meta.record_id.nunique() == 2696 and not meta.duplicated(TRIAL_KEY).any()
    parquet = root / "reports/population/exploration_20260929/tables/trial_curves.parquet"
    summary = response_summary(parquet, meta)
    summary.to_csv(directory / "a231_a232_trial_means.csv", index=False)
    all_predictions = checkpoint_predictions(base, meta)
    day, counts = first_date_counts(all_predictions, meta)
    counts.to_csv(directory / "first_date_trial_confusion.csv")
    six = six_source_predictions(root, parquet, meta, directory)
    six.to_csv(directory / "six_sources_trial_predictions.csv", index=False)
    print(summary.drop_duplicates(["neuron","strain"])[["neuron","strain","n_trials","n_animals","positive_trials_0_to_10_s","negative_trials_0_to_10_s"]].to_string(index=False))
    print("First date:", len(day), int(day.correct.sum()), "correct.", int(counts.Other.sum()), "outside daily panel.")
    print(six.groupby("scheme").correct.agg(["sum","count"]).to_string())


if __name__ == "__main__":
    make_data(Path(__file__).resolve().parents[3], Path(__file__).resolve().parent)
