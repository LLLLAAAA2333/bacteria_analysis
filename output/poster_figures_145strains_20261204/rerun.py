"""Recompute the four conference-poster figures from the recorded time courses.

Run with the repository's Pixi Python. All generated files go next to this script.
"""

from importlib.metadata import version
from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use('Agg')
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'poster/src'))

from poster_analysis.binned_score_display import binned_neural_means, neuron_trend_order
from poster_analysis.chemical_neural_plssvd import fit_axes, project_axes, projection_metrics
from poster_analysis.chemical_neural_unit_comparison import unit_response
from poster_analysis.constants import NEURONS
from poster_analysis.global_comparison import describe_correspondence, distance_matrices, paired_distances
from poster_analysis.independent_global_score import transform_global_score
from poster_analysis.preparation import (
    _condition_table, _sha256, _template_table, aggregate_strains, build_display_tables,
    fit_representation,
)
from poster_analysis.repeatability import (
    MIN_SHARED, _accumulate, _finish, _partition_animals, extract_distributions, split_cosine,
)

LEGACY = ROOT / 'data/106bac.parquet'
SUPPLEMENTS = tuple(ROOT / 'data/20261123_new' / f'{name}.parquet' for name in (
    '20260624_named_long', '20260710_named_long', '20260731_named_long', '20261123_named_long_v2',
))
WORKBOOK = ROOT / 'data/metabolism_raw_data.xlsx'
FC_DIR = ROOT / 'reports/population/population_first_20260930/tables'
CHEM_DIR = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
OLD_N = ROOT / 'poster/data/prepared/responses_unbinned/tables'
OLD_R = ROOT / 'poster/data/prepared/repeatability_unbinned/tables'
OLD_PLS = ROOT / 'poster/data/prepared/figure4_pls_20261018'
OLD_TABLES = ROOT / 'poster/tables'
PANEL_COLUMNS = CHEM_DIR / 'fresh_chemical_log2.csv'
PANEL_METADATA = CHEM_DIR / 'fresh_feature_metadata.csv'
FC_ALL = FC_DIR / 'aligned_chemical_log2fc_all.csv'
FC_106 = FC_DIR / 'aligned_chemical_log2fc_paired.csv'

TRIAL = ['sample_id', 'date', 'worm_key', 'segment_index']
WORM_CELL = ['sample_id', 'date', 'worm_key', 'neuron_class']
SIGNAL = 'delta_F_over_F0'
RENAME_BILATERAL = {n + side: n for n in NEURONS[:9] for side in ('L', 'R')}
FIT_TIMES = np.arange(40)
DISPLAY_TIMES = FIT_TIMES[:25]
QC_FLAGS = ['interval_qc', 'n_seg_qc', 'baseline_qc', 'f0_fit_status']
SNR, MIN_WORMS = .5, 2
SEED, N_SPLITS = 20261001, 100
EXAMPLE = ('A300', '20260520', 'AWCON')
HIST_EDGES = np.arange(-1., 1.0001, .05)


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def read_recording(path):
    """Equal available tracks per class within trial, then equal trials per worm."""
    legacy = path == LEGACY
    aliases = ({'stim_name': 'stimulus', 'time_point': 'time_index',
                'start_time': 'onset', 'end_time': 'offset'} if legacy else
               {'batch_id': 'date', 'stimulus_onset_index': 'onset',
                'stimulus_offset_index': 'offset', 'digital_id': 'channel'})
    columns = ['worm_key', 'segment_index', 'neuron', SIGNAL, *aliases]
    columns += ['date'] if legacy else ['stimulus', 'time_index', 'time_s', 'output_sampling_rate_hz', *QC_FLAGS]
    frame = pd.read_parquet(path, columns=columns).rename(columns=aliases)
    if not legacy and not (frame.output_sampling_rate_hz.eq(1).all() and frame.time_s.eq(frame.time_index).all()):
        raise ValueError(f'Unexpected sampling grid in {path.name}')
    if not frame.onset.eq(5).all() or (legacy and not frame.offset.eq(15).all()):
        raise ValueError(f'Unexpected stimulus indices in {path.name}')
    frame['time_s'] = frame.time_index - frame.onset
    frame['date'] = frame.date.astype(str)
    frame['worm_key'] = frame.worm_key.astype(str)
    frame['sample_id'] = frame.stimulus.astype(str).str.extract(r'^(A\d{3})(?=\s|$)', expand=False)
    if legacy and frame.sample_id.isna().any():
        raise ValueError('A legacy stimulus has no strain ID')
    frame = frame.dropna(subset=['sample_id'])
    design = frame[[*TRIAL, 'onset', 'offset']].drop_duplicates()
    if design.duplicated(TRIAL[1:]).any():
        raise ValueError(f'Conflicting stimulus metadata in {path.name}')
    frame['neuron_class'] = frame.neuron.astype(str).replace(RENAME_BILATERAL)
    frame = frame.loc[frame.neuron_class.isin(NEURONS)].copy()
    frame['channel'] = frame.neuron.astype(str) if legacy else frame.channel.astype(str)
    frame['passes_acquisition_qc'] = True if legacy else frame[QC_FLAGS].eq('ok').all(axis=1)
    trace = [*TRIAL, 'neuron_class', 'channel']
    if frame[[*trace, 'time_s']].isna().any().any() or frame.duplicated([*trace, 'time_s']).any():
        raise ValueError(f'Incomplete or duplicate tracked sample identities in {path.name}')
    passes = frame.groupby(trace, observed=True).passes_acquisition_qc.all()
    traces = frame.pivot(index=trace, columns='time_s', values=SIGNAL).reindex(columns=np.arange(-5, 40))
    complete = np.isfinite(traces[FIT_TIMES].to_numpy()).all(axis=1)
    good = traces.loc[passes.reindex(traces.index).to_numpy() & complete]
    if legacy and len(good) != len(traces):
        raise ValueError('Legacy trial curves did not reproduce the complete fit window')
    trials = good.groupby(level=[*TRIAL, 'neuron_class']).mean()
    worms = trials.groupby(level=WORM_CELL).mean()
    baseline_sd = (trials.loc[:, -5:-1].std(axis=1, ddof=1, skipna=False)
                   .groupby(level=WORM_CELL).median().rename('baseline_sd'))
    used = trials.index.to_frame(index=False)[TRIAL].drop_duplicates()
    audit = design.merge(used.assign(used=True), how='left', on=TRIAL, validate='one_to_one')
    audit['used'] = audit.used.eq(True)
    counts = []
    for date, rows in audit.groupby('date'):
        rows_used = rows.loc[rows.used]
        counts.append(dict(date=date, input_file=path.name, n_input_strains=rows.sample_id.nunique(),
            n_input_trials=len(rows), n_used_trials=len(rows_used), n_input_worms=rows.worm_key.nunique(),
            n_used_worms=rows_used.worm_key.nunique(), n_used_strains=rows_used.sample_id.nunique(),
            n_used_trials_stimulus_10s=int((rows_used.offset - rows_used.onset).eq(10).sum())))
    return dict(worms=worms, baseline_sd=baseline_sd, trial_audit=audit, date_counts=pd.DataFrame(counts))


def make_worm_inputs(recordings):
    """Arrange a worm × (strain, date) × neuron × time tensor without filling gaps."""
    curves = pd.concat([record['worms'] for record in recordings], verify_integrity=True).sort_index()
    baseline_sd = pd.concat([record['baseline_sd'] for record in recordings], verify_integrity=True)
    trial_audit = pd.concat([record['trial_audit'] for record in recordings], ignore_index=True).sort_values(TRIAL)
    members = curves.index.to_frame(index=False)
    worm_ids = members.date + '|' + members.worm_key
    animals = sorted(worm_ids.unique())
    conditions = sorted(set(zip(trial_audit.sample_id, trial_audit.date)))
    animal_index = {label: i for i, label in enumerate(animals)}
    condition_index = {label: i for i, label in enumerate(conditions)}
    neuron_index = {neuron: i for i, neuron in enumerate(NEURONS)}
    shape = (len(animals), len(conditions), len(NEURONS))
    raw = np.full((*shape, len(FIT_TIMES)), np.nan)
    baseline = np.full(shape, np.nan)
    indices = (worm_ids.map(animal_index), [condition_index[k] for k in zip(members.sample_id, members.date)],
               members.neuron_class.map(neuron_index))
    raw[indices] = curves[FIT_TIMES].to_numpy(float)
    baseline[indices] = baseline_sd.loc[curves.index].to_numpy(float)
    return dict(raw=raw, baseline_sd=baseline, animals=animals, conditions=conditions,
                trial_audit=trial_audit, date_counts=pd.concat([rec['date_counts'] for rec in recordings]))


def fit_neural(inputs):
    conditions = inputs['conditions']
    result = fit_representation(inputs['raw'], inputs['baseline_sd'], [s for s, _ in conditions],
                                threshold=SNR, min_animals=MIN_WORMS, bin_seconds=1)
    if not result['template_identified'].all():
        raise ValueError('One or more neuron classes lack a fit-window template')
    templates = result['templates']
    np.testing.assert_allclose(np.sqrt(np.mean(templates ** 2, axis=1)), 1., atol=1e-12)
    assert (templates[np.arange(len(NEURONS)), np.argmax(np.abs(templates), axis=1)] > 0).all()
    values, ids = aggregate_strains(result['coefficients'], conditions)
    amplitude = pd.DataFrame(values, index=pd.Index(ids, name='strain'), columns=NEURONS)
    display = build_display_tables(result, conditions, NEURONS)
    strain, date, neuron = EXAMPLE
    k, c = conditions.index((strain, date)), NEURONS.index(neuron)
    example = pd.DataFrame(dict(time_s=FIT_TIMES, observed=result['means'][k, c], template=templates[c],
        reconstructed=result['reconstruction'][k, c]))
    assert result['status'][k, c] == 'retained'
    example_info = dict(strain=strain, date=date, neuron=neuron, worms=int(result['counts'][k, c]),
                        amplitude=float(result['coefficients'][k, c]), residual_rms=float(result['residual_rms'][k, c]))
    return dict(fit=result, amplitude=amplitude, display=display, example=example, example_info=example_info)


def fit_repeatability(inputs, strains):
    raw, conditions, animals = (inputs[k] for k in ['raw', 'conditions', 'animals'])
    rng = np.random.default_rng(SEED)
    shape = (len(strains), len(strains))
    accumulator = {'sum': np.zeros(shape), 'n': np.zeros(shape, dtype=int), 'coverage': np.zeros(shape)}
    assignments = []
    for repeat in range(N_SPLITS):
        left = _partition_animals(animals, rng)
        assignments.append(pd.DataFrame(dict(split=repeat, animal_id=animals, half=np.where(left, 'A', 'B'))))
        halves = []
        for mask in (left, ~left):
            fit = fit_representation(raw[mask], None, [s for s, _ in conditions], threshold=SNR,
                                     min_animals=MIN_WORMS, bin_seconds=1)
            profiles, ids = aggregate_strains(fit['reconstruction'], conditions)
            assert ids == list(strains)
            halves.append(profiles)
        similarity, shared = split_cosine(*halves, min_shared=MIN_SHARED)
        _accumulate(accumulator, similarity, shared)
        if (repeat + 1) % 20 == 0:
            print(f'Whole-worm splits {repeat + 1}/{N_SPLITS}', flush=True)
    mean, counts, shared = _finish(accumulator)
    assert np.array_equal(np.isfinite(mean), counts > 0)
    return dict(mean=mean, valid_splits=counts, shared_cells=shared,
                assignments=pd.concat(assignments, ignore_index=True), distributions=extract_distributions(mean),
                histogram_edges=HIST_EDGES)


def concentration_panel(all_ids, legacy_ids):
    """Audit the original QC panel against complete positive concentrations in all input strains."""
    legacy_log2 = csv(PANEL_COLUMNS, index_col=0).loc[legacy_ids]
    metadata = csv(PANEL_METADATA, index_col='metabolite').loc[legacy_log2.columns]
    qc_columns = [f'QC-{i}' for i in range(1, 40)]
    workbook = pd.read_excel(WORKBOOK, sheet_name='all', usecols=['name', *all_ids, *qc_columns])
    workbook['name'] = workbook.name.str.strip()
    workbook = workbook.set_index('name', verify_integrity=True)
    qc = workbook[qc_columns].apply(pd.to_numeric, errors='raise')
    rsd = qc.std(axis=1, ddof=1) / qc.mean(axis=1)
    qc_selected = qc.notna().sum(axis=1).ge(2) & np.isfinite(rsd) & rsd.between(0, .30)
    concentration = workbook.loc[:, all_ids].apply(pd.to_numeric, errors='raise').T
    positive = np.isfinite(concentration) & concentration.gt(0)
    assert set(legacy_log2.columns) == set(workbook.index[qc_selected & positive.loc[legacy_ids].all()])
    assert metadata.unit.eq('ng/mL').all()
    names = legacy_log2.columns
    values = concentration.loc[:, names]
    coverage = pd.DataFrame(dict(family=metadata.family, qc_rsd=rsd.loc[names],
        missing_values=values.isna().sum(), n_positive_finite=positive.loc[:, names].sum(),
        kept=positive.loc[:, names].all()))
    extended = values.loc[:, coverage.kept]
    assert (len(names), metadata.family.nunique(), extended.shape[1], metadata.loc[extended.columns].family.nunique()) == (162, 149, 154, 141)
    error = max_error(np.log2(values.loc[legacy_ids]), legacy_log2)
    return np.log2(extended), legacy_log2, metadata, coverage, values, error


def eligible_amplitudes(amplitude, minimum_norm):
    array = amplitude.to_numpy(float)
    complete = np.isfinite(array).all(axis=1)
    return complete & (np.linalg.norm(array, axis=1) > minimum_norm)


def fit_distances(chemical, amplitude):
    valid = amplitude.loc[eligible_amplitudes(amplitude, 1e-12)]
    chemical_valid, neural = distance_matrices(chemical.loc[valid.index], valid)
    pairs = paired_distances(chemical_valid, neural)
    if len(valid) == len(amplitude):
        chemical_all = chemical_valid
    else:
        distances = squareform(pdist(chemical.to_numpy(), metric='euclidean') / np.sqrt(chemical.shape[1]))
        chemical_all = pd.DataFrame(distances, index=chemical.index, columns=chemical.index)
    return dict(chemical=chemical_all, neural=neural.reindex(index=chemical.index, columns=chemical.index),
                pairs=pairs, valid_ids=valid.index, metrics=describe_correspondence(pairs))


def fit_pls(log2, amplitude, metadata):
    valid = amplitude.loc[eligible_amplitudes(amplitude, 1e-8)]
    log2 = log2.loc[valid.index]
    unit, norms = unit_response(valid)
    state = fit_axes(log2, unit, metadata)
    projection_scores = project_axes(log2, unit, state)
    projection = projection_metrics(projection_scores)
    scores = projection_scores.rename(columns={
        'x': 'chemical_score', 'y': 'unit_response_projection', 'predicted_y': 'fitted_trend'})
    _, family_means, _ = transform_global_score(log2, state['chemical_parameters'])
    family_corr = family_means.apply(lambda col: col.corr(scores.chemical_score))
    members = state['chemical_parameters'].reset_index().groupby('family').annotation.apply(list)
    groups = pd.DataFrame(dict(family_mean=state['family_mean'], weight=state['family_weight'],
        structure_loading=family_corr, member_annotations_json=members.map(json.dumps)))
    examples = pd.concat([groups.nsmallest(3, 'structure_loading').assign(direction='lower'),
                         groups.nlargest(3, 'structure_loading').assign(direction='higher')])
    assert examples.loc[examples.direction.eq('lower')].structure_loading.lt(0).all()
    assert examples.loc[examples.direction.eq('higher')].structure_loading.gt(0).all()
    membership, bins, summary = binned_neural_means(
        scores[['chemical_score']].join(valid.add_prefix('observed_')).reset_index(), n_bins=10)
    order = neuron_trend_order(summary)
    heatmap = summary.pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[order.neuron]
    assert heatmap.shape == (13, 10) and len(membership) == len(scores)
    neural_direction = pd.DataFrame(dict(unit_response_mean=state['neural_mean'], weight=state['neural_weight']))
    return dict(scores=scores, groups=groups, examples=examples, membership=membership, bins=bins,
                summary=summary, order=order, heatmap=heatmap, unit=unit, norms=norms, log2=log2,
                annotation_parameters=state['chemical_parameters'], family_values=family_means,
                neural_direction=neural_direction, projection=projection, gamma=state['gamma'])


def max_error(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=True)
    difference = np.abs(np.asarray(a) - np.asarray(b))
    return float(np.nanmax(difference))


def check_legacy(neural, distances, pls, fc_error, workbook_error):
    amplitude = neural['amplitude']
    stored_amplitude = csv(OLD_N / 'strain_coefficients.csv', index_col=0).loc[amplitude.index, NEURONS]
    amplitude_error = max_error(amplitude, stored_amplitude)
    with np.load(OLD_N / 'representation_arrays.npz', allow_pickle=False) as saved:
        template_error = max_error(neural['fit']['templates'], saved['templates'])
    chemical_error = max_error(distances['chemical'], csv(OLD_TABLES / 'fig03_chemical_distance_380.csv',
                               index_col=0).loc[amplitude.index, amplitude.index])
    distance_error = max_error(distances['neural'], csv(OLD_TABLES / 'fig03_neural_distance.csv',
                               index_col=0).loc[amplitude.index, amplitude.index])
    saved_r = json.loads((OLD_TABLES / 'fig03_descriptive_correspondence.json').read_text())['pearson_r']
    r = distances['metrics']['pearson_r']
    np.testing.assert_allclose(r, saved_r, rtol=0, atol=1e-9)
    saved_scores = csv(OLD_PLS / 'scatter_display.csv', index_col='strain').loc[amplitude.index]
    saved_scores = saved_scores.rename(columns={'saved_trend': 'fitted_trend'})
    score_error = max_error(pls['scores'], saved_scores[pls['scores'].columns])
    saved_heatmap = csv(OLD_PLS / 'heatmap_display.csv', index_col=0)
    saved_heatmap.columns = saved_heatmap.columns.astype(int)
    heatmap_error = max_error(pls['heatmap'], saved_heatmap.loc[pls['heatmap'].index, pls['heatmap'].columns])
    stored_r2 = json.loads((OLD_PLS / 'verification.json').read_text())['projection_r2']
    r2 = pls['projection']['projection_gain']
    np.testing.assert_allclose(r2, stored_r2, rtol=0, atol=1e-11)
    return dict(figure3_pearson_r=r, figure3_saved_pearson_r=saved_r,
                figure4_in_sample_r2=r2, figure4_saved_in_sample_r2=stored_r2,
                old_vs_all_fc_max_abs_error=fc_error, workbook_log2_max_abs_error=workbook_error,
                templates_max_abs_error=template_error, amplitudes_max_abs_error=amplitude_error,
                chemical_distance_max_abs_error=chemical_error, neural_distance_max_abs_error=distance_error,
                pls_coordinates_max_abs_error=score_error, pls_heatmap_max_abs_error=heatmap_error)


def metric_summary(inputs, neural, repeat, distances, pls):
    counts = inputs['date_counts']
    states = neural['display']['filter_state_by_strain_cell'].state.value_counts()
    profiles = neural['amplitude']
    d = repeat['distributions']
    between = np.isfinite(repeat['mean']).copy()
    np.fill_diagonal(between, False)
    return dict(n_input_strains=len(profiles), n_dates=len(counts), n_conditions=len(inputs['conditions']),
        n_input_worms=int(counts.n_input_worms.sum()), n_used_worms=len(inputs['animals']),
        n_input_trials=int(counts.n_input_trials.sum()), n_used_trials=int(counts.n_used_trials.sum()),
        n_atlas_strains=int(profiles.notna().any(axis=1).sum()), n_templates=len(NEURONS),
        n_complete_amplitude_strains=int(profiles.notna().all(axis=1).sum()),
        n_amplitudes_available=int(profiles.notna().sum().sum()), n_amplitudes_unavailable=int(states.get('unavailable', 0)),
        n_amplitudes_screened_to_zero=int(states.get('zeroed', 0)), n_amplitudes_mixed_dates=int(states.get('mixed_dates', 0)),
        example=neural['example_info'], same_strain_n=len(d['same']), different_strain_pairs=len(d['different']),
        different_strain_n=int(between.any(axis=1).sum()), undefined_same_strain_n=d['undefined_same'],
        undefined_different_strain_pairs=d['undefined_different'], same_strain_mean=float(d['same'].mean()),
        different_strain_mean=float(d['different'].mean()), figure3={**distances['metrics'],
            'n_chemical_matrix_strains': len(distances['chemical']), 'n_neural_matrix_strains': len(distances['valid_ids'])},
        figure4=dict(n_strains=len(pls['scores']), n_annotations=pls['log2'].shape[1], n_groups=len(pls['groups']),
                     bin_sizes=pls['bins'].n_strains.tolist(), in_sample_r2=pls['projection']['projection_gain'],
                     gamma=pls['gamma']))


def comparison_table(old, new):
    """One row per quantitative result for review and typesetting."""
    rows = []

    def add(panel, quantity, get):
        rows.append(dict(panel=panel, quantity=quantity, value_106=get(old), value_145=get(new)))

    add('1A', 'Strains with a reconstructed response', lambda m: m['n_atlas_strains'])
    add('1B', 'Strains with a same-strain similarity', lambda m: m['same_strain_n'])
    add('1B', 'Strains represented in different-strain pairs', lambda m: m['different_strain_n'])
    add('1B', 'Valid different-strain pairs', lambda m: m['different_strain_pairs'])
    add('1B', 'Undefined different-strain pairs', lambda m: m['undefined_different_strain_pairs'])
    add('1B', 'Mean cosine, same strain', lambda m: m['same_strain_mean'])
    add('1B', 'Mean cosine, different strains', lambda m: m['different_strain_mean'])
    add('2A', 'Strains in the A300–AWCON example', lambda m: 1)
    add('2A', 'Worms in the A300–AWCON example', lambda m: m['example']['worms'])
    add('2A', 'A300–AWCON signed amplitude (ΔF/F₀)', lambda m: m['example']['amplitude'])
    add('2B', 'Strains with any amplitude', lambda m: m['n_atlas_strains'])
    add('2B', 'Strains with all 13 finite amplitudes', lambda m: m['n_complete_amplitude_strains'])
    add('2B', 'Number of time-course templates', lambda m: m['n_templates'])
    add('2B', 'Unavailable amplitude entries', lambda m: m['n_amplitudes_unavailable'])
    add('2B', 'Amplitude entries screened to zero', lambda m: m['n_amplitudes_screened_to_zero'])
    for panel, label, key in [('3A', 'Strains in neural distance matrix', 'n_neural_matrix_strains'),
                              ('3B', 'Strains in chemical distance matrix', 'n_chemical_matrix_strains'),
                              ('3C', 'Strains in matched distance pairs', 'n_strains'),
                              ('3C', 'Matched unique pairs', 'n_pairs'),
                              ('3C', 'Pearson r', 'pearson_r'), ('3C', 'Spearman rho', 'spearman_rho')]:
        add(panel, label, lambda m: m['figure3'][key])
    for label, key in [('Strains in all PLS panels', 'n_strains'), ('Complete concentration annotations', 'n_annotations'),
                       ('Measurement groups', 'n_groups'), ('In-sample projection R²', 'in_sample_r2')]:
        add('4', label, lambda m: m['figure4'][key])
    return pd.DataFrame(rows)


def write_results(tables, inputs, neural, repeat, distances, pls, coverage, concentrations, log2fc, summary):
    fit, display = neural['fit'], neural['display']
    order = display['figure_row_order'].strain
    d = repeat['distributions']
    edges = repeat['histogram_edges']
    histogram = pd.DataFrame(dict(left=edges[:-1], right=edges[1:]))
    for key in ['same', 'different']:
        histogram[f'{key}_n'] = np.histogram(d[key], bins=edges)[0]
        histogram[f'{key}_density'] = histogram[f'{key}_n'] / (len(d[key]) * np.diff(edges))
        assert histogram[f'{key}_n'].sum() == len(d[key])
    names = neural['amplitude'].index
    i, j = np.triu_indices(len(names))
    paired_repeat = pd.DataFrame(dict(strain_a=names[i], strain_b=names[j], same_strain=i == j,
        mean_cosine=repeat['mean'][i, j], n_valid_splits=repeat['valid_splits'][i, j],
        mean_shared_cells=repeat['shared_cells'][i, j]))
    outputs = {
        'recording_coverage': (inputs['date_counts'], False), 'trial_inclusion': (inputs['trial_audit'], False),
        'condition_metrics': (_condition_table(fit, inputs['conditions'], NEURONS), False),
        'strain_filter_states': (display['filter_state_by_strain_cell'], False),
        'figure_row_order': (display['figure_row_order'], False),
        'fig1a_reconstructed_0_to_24s': (display['display_profile'], True),
        'fig1b_repeatability_pairs': (paired_repeat, False), 'fig1b_histogram': (histogram, False),
        'fig1b_whole_worm_assignments': (repeat['assignments'], False),
        'fig2a_A300_AWCON': (neural['example'], False), 'fig2b_templates': (_template_table(fit, NEURONS), False),
        'fig2b_signed_amplitudes': (neural['amplitude'].loc[order], True),
        'fig3a_neural_distance': (distances['neural'].loc[order, order], True),
        'fig3b_chemical_distance': (distances['chemical'].loc[order, order], True),
        'fig3c_matched_pairs': (distances['pairs'], False), 'fig3_input_log2fc': (log2fc, True),
        'fig4_concentration_coverage': (coverage, True), 'fig4_candidate_concentrations_ng_ml': (concentrations, True),
        'fig4_model_log2_concentrations': (pls['log2'], True), 'fig4_amplitude_norms': (pls['norms'], True),
        'fig4_unit_responses': (pls['unit'], True), 'fig4_annotation_scaling': (pls['annotation_parameters'], True),
        'fig4_chemical_group_scores': (pls['family_values'], True),
        'fig4_chemical_group_weights_and_correlations': (pls['groups'].rename_axis('family'), True),
        'fig4_neural_weights_and_center': (pls['neural_direction'].rename_axis('neuron'), True),
        'fig4a_scatter': (pls['scores'], True), 'fig4b_bins': (pls['bins'], False),
        'fig4b_bin_membership': (pls['membership'], False), 'fig4b_bin_neuron_summary': (pls['summary'], False),
        'fig4b_neuron_order': (pls['order'], False), 'fig4b_heatmap': (pls['heatmap'], True),
        'fig4c_selected_groups': (pls['examples'].sort_values('structure_loading').rename_axis('family'), True),
        'comparison_106_145': (comparison_table(summary['106'], summary['145']), False),
    }
    for name, (frame, index) in outputs.items():
        frame.to_csv(tables / f'{name}.csv', index=index)
    np.savez_compressed(tables / 'condition_curves_0_to_39s.npz', conditions=np.asarray(inputs['conditions']),
        neurons=np.asarray(NEURONS), time_s=FIT_TIMES, observed=fit['means'], reconstructed=fit['reconstruction'],
        templates=fit['templates'], n_worms=fit['counts'], status=fit['status'])


def main():
    from plot_figures import render

    sources = [LEGACY, *SUPPLEMENTS, WORKBOOK, PANEL_COLUMNS, PANEL_METADATA, FC_ALL, FC_106,
               OLD_N / 'strain_coefficients.csv', OLD_N / 'representation_arrays.npz', OLD_R / 'split_filtered_cosine.csv',
               OLD_TABLES / 'fig03_chemical_distance_380.csv', OLD_TABLES / 'fig03_neural_distance.csv',
               OLD_TABLES / 'fig03_descriptive_correspondence.json', OLD_PLS / 'scatter_display.csv',
               OLD_PLS / 'heatmap_display.csv', OLD_PLS / 'verification.json']
    hashes = {str(p.relative_to(ROOT)): _sha256(p) for p in sources}
    original = read_recording(LEGACY)
    input_106 = make_worm_inputs([original])
    input_145 = make_worm_inputs([original, *(read_recording(p) for p in SUPPLEMENTS)])
    old = fit_neural(input_106)
    new = fit_neural(input_145)
    old_ids, new_ids = old['amplitude'].index, new['amplitude'].index
    assert (len(old_ids), len(new_ids)) == (106, 145) and old_ids.isin(new_ids).all()
    assert (input_106['date_counts'].date.nunique(), input_145['date_counts'].date.nunique()) == (9, 13)
    fc_old = csv(FC_106, index_col=0).loc[old_ids]
    fc_new = csv(FC_ALL, index_col=0).loc[new_ids]
    assert fc_old.shape == (106, 380) and fc_new.shape == (145, 380)
    assert fc_new.columns.equals(fc_old.columns) and np.isfinite(fc_new.to_numpy()).all()
    np.testing.assert_array_equal(fc_old, fc_new.loc[old_ids])
    log2_new, log2_old, metadata, coverage, concentrations, workbook_error = concentration_panel(new_ids, old_ids)
    dist_106 = fit_distances(fc_old, old['amplitude'])
    dist_145 = fit_distances(fc_new, new['amplitude'])
    pls_106 = fit_pls(log2_old, old['amplitude'], metadata)
    pls_145 = fit_pls(log2_new, new['amplitude'], metadata)
    checks = check_legacy(old, dist_106, pls_106, 0.0, workbook_error)
    print(f"Reproduced 106 strains: Figure 3 r={checks['figure3_pearson_r']:.9f}; "
          f"Figure 4 in-sample R²={checks['figure4_in_sample_r2']:.9f}", flush=True)
    print(f"Expanded fits: Figure 3 r={dist_145['metrics']['pearson_r']:.9f} "
          f"(n={dist_145['metrics']['n_strains']}); Figure 4 R²={pls_145['projection']['projection_gain']:.9f} "
          f"(n={len(pls_145['scores'])})", flush=True)
    repeat_106 = csv(OLD_R / 'split_filtered_cosine.csv', index_col=0).loc[old_ids, old_ids].to_numpy()
    repeat_145 = fit_repeatability(input_145, new_ids)
    metrics = {'106': metric_summary(input_106, old, dict(mean=repeat_106,
                   distributions=extract_distributions(repeat_106)), dist_106, pls_106),
               '145': metric_summary(input_145, new, repeat_145, dist_145, pls_145)}
    assert all(_sha256(ROOT / name) == sha for name, sha in hashes.items())
    tables = HERE / 'tables'
    tables.mkdir(exist_ok=True)
    write_results(tables, input_145, new, repeat_145, dist_145, pls_145, coverage, concentrations, fc_new, metrics)
    parameters = dict(fit_times_s=FIT_TIMES.tolist(), display_times_s=DISPLAY_TIMES.tolist(),
        min_worms_per_condition=MIN_WORMS, min_snr=SNR, split_seed=SEED, n_splits=N_SPLITS,
        min_shared_cells_cross_half=MIN_SHARED, figure_row_order_rule_145=new['display']['row_order_rule'],
        neuron_order=NEURONS, qc_flags_required_ok=QC_FLAGS, chemical_log2fc_annotations=380,
        concentration_workbook_sheet='all', pls_score_bins=10,
        package_versions={p: version(p) for p in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'matplotlib', 'pyarrow', 'openpyxl']})
    diagnostics = dict(metrics=metrics, legacy_reproduction=checks, parameters=parameters, input_sha256=hashes)
    render(HERE / 'figures', new, repeat_145, dist_145, pls_145, metrics['145'])
    (HERE / 'results.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
