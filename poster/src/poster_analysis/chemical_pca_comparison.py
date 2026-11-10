"""Chemistry-only PCA of every fixed family, with amplitude comparisons.

PC identities are fixed by descending chemical variance. No neural target is
accepted by PCA fitting or transformation, and no component search is made.
"""
import json

import numpy as np
import pandas as pd

from .independent_global_score import transform_global_score
from .local_states import fit_ols

AXES = ['global', 'PC1', 'PC2']


def fit_family_pca(family_scores):
    """Center all family columns and fit SVD; return PC1 and PC2, unscaled.

    Input: [strain, family] means of annotation log2 z scores. No family-score
    SD scaling is added. Signs are fixed by a positive largest-absolute
    loading (ties: sorted family ID), never by a neural correlation.
    """
    if not family_scores.index.is_unique or not family_scores.columns.is_unique:
        raise ValueError('PCA requires unique strain and family labels')
    if min(family_scores.shape) < 3 or not np.isfinite(family_scores.to_numpy()).all():
        raise ValueError('PCA requires at least three finite rows and families')
    frame = family_scores.loc[:, sorted(family_scores.columns)]
    center = frame.mean()
    centered = frame.to_numpy()-center.to_numpy()
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular[1] <= 1e-12:
        raise ValueError('Chemical data do not define two nonzero principal components')
    components = vt[:2].T.copy()
    anchors = []
    for k in range(2):
        anchor = int(np.argmax(np.abs(components[:, k])))
        if components[anchor, k] < 0:
            components[:, k] *= -1
        anchors.append(frame.columns[anchor])
    parameters = pd.DataFrame({'family_mean': center, 'PC1': components[:, 0],
                               'PC2': components[:, 1]})
    parameters.index.name = 'family'
    variance = singular**2/(len(frame)-1)
    spectrum = pd.DataFrame({'component': np.arange(1, len(singular)+1),
        'explained_variance': variance, 'explained_variance_ratio': variance/variance.sum()})
    scores = transform_family_pca(family_scores, parameters)
    return dict(parameters=parameters, scores=scores, spectrum=spectrum,
                sign_anchor_families=anchors)


def transform_family_pca(family_scores, parameters):
    """Apply only fitted chemical centering and fixed PC1/PC2 loadings."""
    if not family_scores.columns.is_unique or not parameters.index.is_unique:
        raise ValueError('PCA family labels must be unique')
    if set(family_scores.columns) != set(parameters.index):
        raise ValueError('Every fitted family must be present without additions or omissions')
    values = family_scores.loc[:, parameters.index].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError('Finite family scores are required')
    return pd.DataFrame((values-parameters.family_mean.to_numpy()) @ parameters[['PC1', 'PC2']].to_numpy(),
                        index=family_scores.index, columns=['PC1', 'PC2'])


def quantile_axis_bins(axis, n_bins=10):
    """Chemical coordinate alone defines equal-count bins and median positions."""
    if not axis.index.is_unique or not np.isfinite(axis).all():
        raise ValueError('Unique strains and finite chemical coordinates required')
    ordered = axis.rename('chemical_score').rename_axis('strain').reset_index().sort_values(
        ['chemical_score', 'strain']).reset_index(drop=True)
    labels, edges = pd.qcut(ordered.chemical_score, n_bins, labels=False, retbins=True)
    membership = ordered.assign(score_bin=labels+1)
    rows = []
    for k in range(n_bins):
        part = membership.loc[membership.score_bin.eq(k+1), 'chemical_score']
        if len(part) < 2:
            raise ValueError('Every fixed bin must contain at least two strains')
        rows.append(dict(score_bin=k+1, n_strains=len(part), score_median=float(part.median()),
            score_min=float(part.min()), score_max=float(part.max()),
            lower_edge=float(edges[k]), upper_edge=float(edges[k+1])))
    return membership, pd.DataFrame(rows)


def validate_pca_axes(log2, metadata, amplitudes, context, folds, chemical_parameters, progress=None):
    """PC1/PC2/global each predict all original amplitude coordinates separately.

    Recompute chemical family scores and PCA using ONLY training chemistry.
    Each fixed PC ordinal is retained in every fold; no matching to a full-data
    neural result, PC swapping, sign optimization, tuning or joint PC model.
    The saved global-derived display projection is never read here.
    """
    if not (log2.index.equals(amplitudes.index) and log2.index.equals(context.index)):
        raise ValueError('All strain indices must align')
    predictions, neural_parameters, pca_parameters, explained, audit = [], [], [], [], []
    max_lstsq_error = 0.
    for i, row in enumerate(folds.itertuples(index=False)):
        train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
        if set(train) & set(test) or set(train) | set(test) != set(log2.index):
            raise ValueError('Training and test sets must partition all strains')
        cp = chemical_parameters.loc[chemical_parameters.scheme.eq(row.scheme)
            & chemical_parameters.fold_id.eq(row.fold_id)].set_index('annotation')
        if set(cp.index) != set(log2.columns):
            raise ValueError('Every QC annotation must remain in every fold')
        np.testing.assert_allclose(cp['mean'], log2.loc[train, cp.index].mean(), atol=1e-12)
        np.testing.assert_allclose(cp.sd, log2.loc[train, cp.index].std(ddof=1), atol=1e-12)
        pd.testing.assert_series_equal(cp.family, metadata.loc[cp.index, 'family'], check_names=False)
        train_global, train_family, _ = transform_global_score(log2.loc[train], cp)
        test_global, test_family, _ = transform_global_score(log2.loc[test], cp)
        pca = fit_family_pca(train_family)
        train_axes = pca['scores'].assign(global_score=train_global).rename(columns={'global_score': 'global'})[AXES]
        test_axes = transform_family_pca(test_family, pca['parameters']).assign(
            global_score=test_global).rename(columns={'global_score': 'global'})[AXES]
        common = dict(scheme=row.scheme, fold_id=row.fold_id)
        pca_parameters.append(pca['parameters'].reset_index().assign(**common))
        explained.append(pca['spectrum'].iloc[:2].assign(**common))
        audit.append(dict(**common, n_train=len(train), n_test=len(test),
            n_annotations=len(cp), n_families=train_family.shape[1],
            train_ids_json=row.train_ids_json, test_ids_json=row.test_ids_json))
        baseline = amplitudes.loc[train].mean().to_numpy()
        observed = amplitudes.loc[test].to_numpy()
        for axis in AXES:
            model = fit_ols(train_axes[axis], amplitudes.loc[train])
            prediction = model.intercept.to_numpy()+test_axes[axis].to_numpy()[:, None]*model.slope.to_numpy()
            design = np.column_stack([np.ones(len(train)), train_axes[axis]])
            independent = np.column_stack([np.ones(len(test)), test_axes[axis]]) @ np.linalg.lstsq(
                design, amplitudes.loc[train].to_numpy(), rcond=None)[0]
            max_lstsq_error = max(max_lstsq_error, float(np.max(np.abs(independent-prediction))))
            neural_parameters.append(model.rename(columns={'genus_mean': 'training_neural_mean'})
                                     .reset_index().assign(axis=axis, **common))
            for k, strain in enumerate(test):
                for j, neuron in enumerate(amplitudes.columns):
                    predictions.append(dict(**common, axis=axis, strain=strain,
                        genus=context.loc[strain, 'genus'], neuron=neuron,
                        chemical_coordinate=float(test_axes.loc[strain, axis]),
                        observed=float(observed[k, j]), predicted=float(prediction[k, j]),
                        training_mean=float(baseline[j])))
        if progress and ((i+1) % 25 == 0 or i+1 == len(folds)):
            progress(f'{i+1}/{len(folds)} folds: chemistry-only PC1/PC2 and global')
    assert max_lstsq_error < 1e-11
    predictions = pd.DataFrame(predictions)
    keys = ['scheme', 'axis', 'strain', 'neuron']
    if predictions.duplicated(keys).any():
        raise ValueError('A strain-neuron prediction was duplicated')
    assert predictions.groupby(['scheme', 'axis']).size().eq(len(amplitudes)*amplitudes.shape[1]).all()
    performance = []
    genus_counts = context.genus.value_counts()
    for (scheme, axis), block in predictions.groupby(['scheme', 'axis']):
        for weighting in ['strain_equal', 'genus_equal']:
            for neuron, part in [('all13', block), *list(block.groupby('neuron'))]:
                weights = np.ones(len(part)) if weighting == 'strain_equal' else 1/part.genus.map(genus_counts).to_numpy()
                sse = float(np.sum(weights*(part.observed-part.predicted)**2))
                base = float(np.sum(weights*(part.observed-part.training_mean)**2))
                performance.append(dict(scheme=scheme, axis=axis, weighting=weighting,
                    neuron=neuron, model_sse=sse, baseline_sse=base,
                    improvement_over_mean=1-sse/base))
    return dict(predictions=predictions, performance=pd.DataFrame(performance),
        neural_parameters=pd.concat(neural_parameters, ignore_index=True),
        pca_parameters=pd.concat(pca_parameters, ignore_index=True),
        explained_variance=pd.concat(explained, ignore_index=True),
        folds=pd.DataFrame(audit), max_lstsq_error=max_lstsq_error)
