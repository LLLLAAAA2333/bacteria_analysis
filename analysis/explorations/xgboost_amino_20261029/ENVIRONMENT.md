# Reproducible analysis runtime

This comparison uses XGBoost 3.2.0 with Python 3.11 and the repository's
existing NumPy, pandas, SciPy, scikit-learn and Matplotlib installations.
The XGBoost virtual environment inherits those packages without upgrading
them. XGBoost 3.2.0 was the available wheel compatible with the existing
Python 3.11 runtime; the attempted 3.4.2 pin was unavailable for this runtime.

From the repository root:

```bash
.pixi/envs/default/bin/python -m venv --system-site-packages .pixi/xgboost-amino-20261029
.pixi/xgboost-amino-20261029/bin/python -m pip install --only-binary=:all: --no-deps -r analysis/explorations/xgboost_amino_20261029/requirements.txt
.pixi/xgboost-amino-20261029/bin/python -m unittest discover -s tests/poster -p 'test_xgboost_amino.py' -v
.pixi/xgboost-amino-20261029/bin/python analysis/explorations/xgboost_amino_20261029/run_analysis.py
.pixi/xgboost-amino-20261029/bin/python analysis/explorations/xgboost_amino_20261029/render_figures.py
.pixi/xgboost-amino-20261029/bin/python analysis/explorations/xgboost_amino_20261029/verify_saved_results.py
```

The virtual environment is local and ignored by Git. `environment.json`
records the versions and executable used for the delivered result. Native
model JSON files and their genus-centering metadata are saved separately
under `models/`, so the predictions do not depend on Python pickle state.
The existing `pixi.toml`, `pixi.lock` and base scientific environment are
unchanged. Model/figure reruns write only this exploration directory.

Read saved prediction and curve CSVs with `float_precision='round_trip'` in
pandas to preserve exactly tied ranking scores. `precision_preservation.json`
records the comparison against the preceding saved predictions and metrics.
