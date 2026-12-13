"""Build the offline stimulus PCA explorer from the existing waveform and CV inputs.

From the repository root, run:
    pixi run --locked python analysis/explorations/sample_identification_lda_20261204/plot_stimulus_pca.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from plot_sample_identification import N_SAMPLES, ROOT, TRIAL, load_inputs
from plot_species_recall import NEURONS, SECONDS


N_TRIALS = 3736
PREDICTIONS = ROOT / "output/sample_identification_lda_145strains_stratified_10fold/trial_predictions.csv"
OUTPUT = ROOT / "output/stimulus_pca_145strains/stimulus-pca.html"
TEMPLATE = Path(__file__).with_name("stimulus_pca.html.in")


def project_waveforms(waveforms):
    """Standardize measured coordinates and put missing coordinates at zero."""
    observed = np.isfinite(waveforms)
    counts = observed.sum(axis=0)
    measured = np.where(observed, waveforms, np.nan)
    means = np.nanmean(measured, axis=0)
    scales = np.nanstd(measured, axis=0, ddof=0)
    if not ((counts > 0).all() and np.isfinite(scales).all() and (scales > 0).all()):
        raise ValueError("Every neuron/time coordinate must have a nonzero measured SD")

    standardized = np.divide(
        measured - means, scales, out=np.zeros_like(measured), where=observed
    )
    np.testing.assert_allclose(standardized.sum(axis=0) / counts, 0, atol=1e-12)
    np.testing.assert_allclose(np.square(standardized).sum(axis=0) / counts, 1, atol=1e-12)

    pca = PCA(n_components=2, svd_solver="full")
    with threadpool_limits(limits=1, user_api="blas"):
        scores = pca.fit_transform(standardized)
    return scores, pca.explained_variance_ratio_, (~observed).sum()


def attach_predictions(stimuli):
    """Check that the saved ten-fold file has one matched prediction per stimulus."""
    coverage = ["n_observed_neuron_classes", "n_observed_coordinates"]
    columns = [*TRIAL, *coverage, "fold", "true_sample_id", "predicted_sample_id", "correct"]
    predictions = pd.read_csv(PREDICTIONS, usecols=columns, dtype={"date": str})
    if len(predictions) != N_TRIALS or set(predictions.fold) != set(range(1, 11)):
        raise ValueError("Expected one saved prediction per stimulus from ten folds")

    joined = stimuli.merge(predictions, on=TRIAL, how="outer", validate="one_to_one",
                           indicator=True, suffixes=("", "_prediction"))
    if not joined._merge.eq("both").all():
        raise ValueError("Waveform and prediction stimulus keys differ")
    np.testing.assert_array_equal(joined.strain, joined.true_sample_id)
    for column in coverage:
        np.testing.assert_array_equal(joined[column], joined[f"{column}_prediction"])
    np.testing.assert_array_equal(joined.correct, joined.strain.eq(joined.predicted_sample_id))
    if not joined.predicted_sample_id.isin(joined.strain).all():
        raise ValueError("A predicted ID is missing from the 145-strain cohort")
    return joined


def padded_range(scores):
    margin = 0.055 * np.ptp(scores)
    return [float(scores.min() - margin), float(scores.max() + margin)]


def main():
    trials, waveforms, _ = load_inputs(ROOT)
    usable = trials.n_observed_coordinates.gt(0).to_numpy()
    x = waveforms[usable]
    if x.shape != (N_TRIALS, len(NEURONS) * len(SECONDS)):
        raise ValueError(f"Unexpected stimulus matrix shape {x.shape}")

    scores, explained_variance, n_missing = project_waveforms(x)
    stimuli = trials.loc[usable].assign(pc1=scores[:, 0], pc2=scores[:, 1])
    matched = attach_predictions(stimuli).sort_values(TRIAL)
    strains = []
    for strain, group in matched.groupby("strain", sort=True):
        strains.append({
            "id": strain,
            "center": group[["pc1", "pc2"]].mean().round(8).tolist(),
            "hits": int(group.correct.sum()),
            "stimuli": group[["pc1", "pc2", "predicted_sample_id"]].round(8).values.tolist(),
        })
    if len(strains) != N_SAMPLES:
        raise ValueError(f"Expected {N_SAMPLES} strains, found {len(strains)}")

    payload = json.dumps({
        "strains": strains,
        "variancePercent": (100 * explained_variance).tolist(),
        "ranges": [padded_range(axis) for axis in scores.T],
    }, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__PCA_DATA__", payload)
    html = html.replace("__PLOTLY_JS__", get_plotlyjs().replace("</script", "<\\/script"))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"{len(strains)} strains, {x.shape[0]:,} stimuli, {x.shape[1]} features, "
          f"{n_missing:,} missing cells imputed at the observed column means.")
    print(f"PC1 {explained_variance[0]:.2%}, PC2 {explained_variance[1]:.2%}. "
          f"Both axes cover all stimuli. {OUTPUT}")


if __name__ == "__main__":
    main()
