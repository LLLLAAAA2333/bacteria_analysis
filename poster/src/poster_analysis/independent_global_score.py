"""Chemical-only global score: all QC annotations, equal family weights.

The construction functions accept chemistry and measurement metadata only.
No clustering, feature selection or neural target is used to define a score.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .global_score import SCHEMES, validation_splits


def transform_global_score(log_frame, parameters):
    """Apply fixed training scales; return score, family means, and annotation z."""
    features = parameters.index
    if not log_frame.index.is_unique or not log_frame.columns.is_unique:
        raise ValueError('Chemical row and annotation labels must be unique')
    if len(features) != len(log_frame.columns) or set(features) != set(log_frame.columns):
        raise ValueError('Every QC annotation must be present, without extra features')
    values = log_frame.loc[:, features]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('Finite log2 concentrations are required; no imputation')
    z = (values - parameters['mean']) / parameters.sd
    family_means = z.T.groupby(parameters.family, sort=True).mean().T
    score = family_means.mean(axis=1).rename('chemical_score')
    np.testing.assert_allclose(score, z @ parameters.weight, atol=1e-12)
    return score, family_means, z


def fit_global_score(log_frame, metadata):
    """Fit scales and positive weights on ALL supplied chemical training rows.

    Input: strain x QC-annotation log2 concentrations, metadata with family.
    Output parameters have one row per annotation; constant features raise
    instead of silently changing the requested all-annotation definition.
    """
    if len(log_frame) < 2 or not log_frame.index.is_unique or not log_frame.columns.is_unique:
        raise ValueError('At least two uniquely labelled chemical training rows are required')
    if not metadata.index.is_unique:
        raise ValueError('Annotation metadata must be unique')
    if not np.isfinite(log_frame.to_numpy()).all():
        raise ValueError('Finite log2 concentrations are required; no imputation')
    family = metadata.loc[log_frame.columns, 'family']
    if family.isna().any() or family.astype(str).str.strip().eq('').any():
        raise ValueError('Every QC annotation requires a measurement family')
    sd = log_frame.std(ddof=1)
    if sd.le(1e-12).any():
        raise ValueError('Cannot standardize constant training annotations: ' + ', '.join(sd.index[sd.le(1e-12)]))
    counts = family.value_counts()
    parameters = pd.DataFrame(dict(family=family, mean=log_frame.mean(), sd=sd,
        family_size=family.map(counts), weight=1./(len(counts)*family.map(counts))))
    parameters.index = parameters.index.rename('annotation')
    np.testing.assert_allclose(parameters.groupby('family').weight.sum(), 1./len(counts), atol=1e-15)
    np.testing.assert_allclose(parameters.weight.sum(), 1., atol=1e-15)
    score, family_means, z = transform_global_score(log_frame, parameters)
    return dict(parameters=parameters, score=score, family_scores=family_means, annotation_z=z)


def chemical_validation_folds(x, metadata, context):
    """Build fold-local chemical parameters once, shared by a and u fitting."""
    if not x.index.equals(context.index):
        raise ValueError('Chemical rows and genus context must align')
    folds, parameters, test_scores = [], [], []
    for scheme in SCHEMES:
        for fold_id, train, test in validation_splits(x.index.tolist(), context.genus, scheme):
            fitted = fit_global_score(x.loc[train], metadata)
            score, _, _ = transform_global_score(x.loc[test], fitted['parameters'])
            common = dict(scheme=scheme, fold_id=fold_id)
            cp = fitted['parameters'].reset_index().assign(**common)
            parameters.append(cp)
            folds.append(dict(**common, train_ids_json=json.dumps(train), test_ids_json=json.dumps(test),
                n_train=len(train), n_test=len(test), n_annotations=len(cp), n_families=cp.family.nunique()))
            test_scores.append(score.rename_axis('strain').reset_index().assign(**common))
    return dict(folds=pd.DataFrame(folds), chemical_parameters=pd.concat(parameters, ignore_index=True),
                test_scores=pd.concat(test_scores, ignore_index=True))


def plot_prediction_comparison(performance):
    """Target-specific gains from held-out predictions; zero is mean prediction."""
    fig, ax = plt.subplots(figsize=(9.5, 4.2), layout='constrained')
    conditions = [('leave_one_strain_out', 'strain_equal'),
                  ('leave_one_genus_out', 'strain_equal'), ('leave_one_genus_out', 'genus_equal')]
    for target, color, offset, label in [('a', '#C66B36', -.11, 'Amplitude (a)'),
                                         ('u', '#347FA3', .11, 'Configuration (u)')]:
        block = performance.loc[performance.target.eq(target) & performance.scope.eq('all_strains')
                                & performance.neuron.eq('all13') & performance.model.eq('score_linear')]
        gain = [100*float(block.loc[block.scheme.eq(s) & block.weighting.eq(w), 'improvement_over_mean'].iloc[0])
                for s, w in conditions]
        ax.scatter(gain, np.arange(3)+offset, s=48, color=color, label=label)
    ax.axvline(0, color='#9AA4AA', lw=.8)
    ax.set(yticks=np.arange(3), yticklabels=['Strain held out\nEqual strain weight',
        'Genus held out\nEqual strain weight', 'Genus held out\nEqual genus weight'],
        xlabel='Error reduction vs target-specific mean (%)', title='Prediction from the same global chemical score')
    ax.invert_yaxis()
    ax.margins(x=.22, y=.2)
    ax.legend(frameon=False, loc='best', fontsize=10)
    return fig
