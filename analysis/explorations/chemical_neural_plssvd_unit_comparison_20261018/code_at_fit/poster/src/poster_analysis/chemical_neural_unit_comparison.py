"""Unit-response conversion and frozen-axis control for the existing PLS-SVD.

No fitting or file access on import. Reuse fit_axes(log, unit, metadata) from
chemical_neural_plssvd for the unit-target fit; it adds no neural scaling.
"""
import numpy as np
import pandas as pd

from .chemical_neural_plssvd import project_axes


def unit_response(amplitudes, *, minimum_norm=1e-8):
    """a[n,neurons] -> (u[n,neurons], norm[n]); normalize BEFORE centering.

    All signed and zero coordinates remain. A zero/near-zero strain raises;
    no epsilon, target SD scaling, row dropping or cross-strain statistic.
    """
    a = amplitudes.to_numpy(float)
    if (a.ndim != 2 or not amplitudes.index.is_unique
            or not amplitudes.columns.is_unique or not np.isfinite(a).all()):
        raise ValueError('Unique, finite amplitude rows and coordinates required')
    norm = np.linalg.norm(a, axis=1)
    if np.any(norm <= minimum_norm):
        ids = amplitudes.index[norm <= minimum_norm].tolist()
        raise ValueError(f'Undefined unit response for zero/near-zero vectors: {ids}')
    magnitude = pd.Series(norm, index=amplitudes.index, name='amplitude_norm')
    return amplitudes.div(magnitude, axis=0), magnitude


def state_from_arrays(parameters, metadata, fit_id):
    """Restore a labelled prior PLS state from the non-pickled NPZ export."""
    key = fit_id+'__'
    annotations = parameters['annotation_names'].tolist()
    families = parameters['family_names'].tolist()
    neurons = parameters['neuron_names'].tolist()
    chemical = pd.DataFrame(index=pd.Index(annotations, name='annotation'))
    chemical['family'] = metadata.loc[annotations, 'family']
    for name in ['mean', 'sd', 'family_size']:
        chemical[name] = parameters[key+'chemical_'+name]
    chemical['weight'] = 1./(len(families)*chemical.family_size)
    return dict(chemical_parameters=chemical,
        family_mean=pd.Series(parameters[key+'family_mean'], index=families),
        neural_mean=pd.Series(parameters[key+'neural_mean'], index=neurons),
        family_weight=pd.Series(parameters[key+'family_weight'], index=families, name='weight'),
        neural_weight=pd.Series(parameters[key+'neural_weight'], index=neurons, name='weight'),
        gamma=float(parameters[key+'gamma']))


def frozen_raw_axes_with_unit_target(log_train, unit_train, raw_state):
    """Keep old w/v and chemical state; center U and calibrate on TRAIN only."""
    if not log_train.index.equals(unit_train.index):
        raise ValueError('Training chemistry and unit-response rows must align')
    if not np.allclose(np.linalg.norm(unit_train, axis=1), 1., rtol=1e-12, atol=1e-12):
        raise ValueError('Expected row-unit responses before training centering')
    state = {k: value.copy() if hasattr(value, 'copy') else value
             for k, value in raw_state.items()}
    state['neural_mean'] = unit_train.loc[:, state['neural_weight'].index].mean(axis=0)
    state['gamma'] = 0.
    scores = project_axes(log_train, unit_train, state)
    denominator = float(scores.x @ scores.x)
    if denominator <= 0:
        raise ValueError('The frozen training chemical projection has no variation')
    state['gamma'] = float((scores.x @ scores.y)/denominator)
    return state
