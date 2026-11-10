"""Read-only arithmetic audit of two strains; no fitting or source-data writes.

Run from any directory with Python 3. Outputs JSON to stdout. All projections
are already saved under the primary SNR=0.5 templates. The before-gate view
does not remove the effect of screening on the previously learned templates.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESPONSE = ROOT / "poster/data/prepared/responses_unbinned"
LOCAL = ROOT / "poster/data/prepared/local_states_unbinned"
STRAINS = ("A178", "A199")


def audit():
    hashes = {}

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def verify(path, expected):
        actual = digest(path)
        assert actual == expected, f"Saved provenance mismatch: {path}"
        hashes[str(path.relative_to(ROOT))] = actual

    def read_rows(path):
        with path.open(newline="") as stream:
            return [r for r in csv.DictReader(stream) if r["strain"] in STRAINS]

    rm = json.loads((RESPONSE / "manifest.json").read_text())
    lm = json.loads((LOCAL / "manifest.json").read_text())
    response_names = ["condition_metrics", "strain_coefficients", "strain_audit",
                      "filter_state_by_strain_cell"]
    for name in response_names:
        rel = f"tables/{name}.csv"
        verify(RESPONSE / rel, rm["output_sha256"][rel])
    verify(LOCAL / "strain_scores.csv", lm["output_sha256"]["strain_scores.csv"])
    for name in ["poster/data/prepared/responses_unbinned/manifest.json",
                 "poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv"]:
        verify(ROOT / name, lm["input_sha256"][name])
    for manifest, names in [(rm, ["poster/src/poster_analysis/preparation.py"]),
                            (lm, ["poster/src/poster_analysis/local_states.py",
                                  "poster/src/poster_analysis/atlas.py",
                                  "poster/src/poster_analysis/constants.py"])]:
        for name in names:
            verify(ROOT / name, manifest["code_sha256"][name])
    hashes[str((LOCAL / "manifest.json").relative_to(ROOT))] = digest(LOCAL / "manifest.json")
    assert rm["representation"] == lm["representation"] == "unbinned_1s_template"
    assert rm["snr_threshold"] == lm["snr_threshold"] == 0.5
    assert rm["min_animals"] == lm["min_animals"] == 2
    neurons = rm["parameters"]["cells"]
    conditions = read_rows(RESPONSE / "tables/condition_metrics.csv")
    coeff = {r["strain"]: r for r in read_rows(RESPONSE / "tables/strain_coefficients.csv")}
    scores = {r["strain"]: r for r in read_rows(LOCAL / "strain_scores.csv")}
    saved_audit = {(r["strain"], r["cell"]): r for r in read_rows(RESPONSE / "tables/strain_audit.csv")}
    states = {(r["strain"], r["cell"]): r for r in read_rows(RESPONSE / "tables/filter_state_by_strain_cell.csv")}
    details, summaries = [], []
    max_unit_error = 0.0
    for strain in STRAINS:
        rows = {r["cell"]: r for r in conditions if r["strain"] == strain}
        assert len([r for r in conditions if r["strain"] == strain]) == 13
        assert set(rows) == set(neurons)
        blocks = {r["block"] for r in rows.values()}
        assert len(blocks) == 1, "This audit assumes one saved block per strain"
        raw = {n: float(rows[n]["raw_coefficient"]) for n in neurons}
        gated = {n: float(rows[n]["coefficient"]) for n in neurons}
        assert all(math.isfinite(v) for v in [*raw.values(), *gated.values()])
        raw_norm = math.sqrt(sum(v * v for v in raw.values()))
        gated_norm = math.sqrt(sum(v * v for v in gated.values()))
        for neuron in neurons:
            row = rows[neuron]
            n = int(row["n_animals"])
            p, v, c = (float(row[k]) for k in ("signal_power", "scatter_power", "coherent_power"))
            assert n >= 2 and row["eligible"] == "True"
            assert math.isclose(c, p - v / n, rel_tol=1e-12, abs_tol=1e-15)
            snr = math.sqrt(max(c, 0) / v)
            assert math.isclose(snr, float(row["snr"]), rel_tol=1e-12, abs_tol=1e-15)
            retained = snr >= 0.5
            assert row["status"] == ("retained" if retained else "below_snr")
            assert gated[neuron] == (raw[neuron] if retained else 0.0)
            assert gated[neuron] == float(coeff[strain][neuron])
            sa, state = saved_audit[strain, neuron], states[strain, neuron]
            assert int(sa["n_dates"]) == int(state["n_dates"]) == 1
            assert float(sa["raw_coefficient"]) == raw[neuron]
            assert float(sa["coefficient"]) == gated[neuron]
            assert int(sa["n_animals_recorded"]) == n
            assert state["state"] == ("retained" if retained else "zeroed")
            unit = gated[neuron] / gated_norm
            error = abs(unit - float(scores[strain][f"unit_{neuron}"]))
            max_unit_error = max(max_unit_error, error)
            assert error < 1e-12
            details.append(dict(
                **row, noise_of_mean=v / n,
                raw_vector_norm=raw_norm, gated_vector_norm=gated_norm,
                unit_before_gate_fixed_template=raw[neuron] / raw_norm,
                gate_only_at_raw_norm=gated[neuron] / raw_norm,
                unit_after_gate=unit,
                saved_fig04_unit=float(scores[strain][f"unit_{neuron}"]),
                direct_gate_delta=(gated[neuron] - raw[neuron]) / raw_norm,
                renormalization_delta=unit - gated[neuron] / raw_norm))
        summaries.append(dict(
            strain=strain, block=next(iter(blocks)),
            chemical_score=float(scores[strain]["chemical_score"]),
            raw_vector_norm=raw_norm, gated_vector_norm=gated_norm,
            retained_neurons=[n for n in neurons if rows[n]["status"] == "retained"],
            suppressed_neurons=[n for n in neurons if rows[n]["status"] == "below_snr"],
            retained_coordinate_rescaling_percent=100 * (raw_norm / gated_norm - 1),
            removed_squared_norm_fraction=1 - gated_norm**2 / raw_norm**2,
            ash_squared_norm_fraction_before=raw["ASH"]**2 / raw_norm**2,
            ash_squared_norm_fraction_after=gated["ASH"]**2 / gated_norm**2))
    for name, expected in hashes.items():
        assert digest(ROOT / name) == expected, f"Source changed during audit: {name}"
    return dict(
        strains=list(STRAINS), source_sha256=hashes,
        verification=dict(condition_rows=26, reconstructed_fig04_coordinates=26,
                          max_unit_absolute_error=max_unit_error,
                          input_hashes_unchanged=True, fits_executed=0),
        scope="Existing primary-template coefficients only; no template, score, regression, or threshold refitting.",
        limitations=["No individual curves or raw fluorescence were reprocessed.",
                     "Before-gate coefficients use templates previously fitted after screening.",
                     "One saved recording block per strain; strain and date effects cannot be separated by this pair."],
        summaries=summaries, coordinates=details)


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2, allow_nan=False))
