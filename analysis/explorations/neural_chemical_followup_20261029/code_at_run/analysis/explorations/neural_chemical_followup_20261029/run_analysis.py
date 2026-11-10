"""Execute the fixed follow-up using existing saved measurements and fits."""
from datetime import datetime
from hashlib import sha256
import itertools
import json
from pathlib import Path
import shutil
import sys
import textwrap
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SAVED = ROOT/'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
CV = ROOT/'analysis/explorations/pls_cross_validation_20261027'
RESPONSES = ROOT/'poster/data/prepared/responses_unbinned/tables/representation_arrays.npz'
sys.path.insert(0, str(ROOT/'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poster_analysis.chemical_neural_unit_comparison import state_from_arrays
from poster_analysis.chemical_neural_plssvd import correlation, project_axes
from poster_analysis.neural_chemical_followup import (
    chemical_indices, covariance_partition, residual_coordinates,
    common_chemical_direction, cosine, decode_source_groups, prediction_summary,
    REPRESENTATIONS)


TARGET_LABELS = {'overall': 'Overall chemical level',
    'amino_relative': 'Amino-acid / peptide contrast',
    'fatty_relative': 'Fatty-acid contrast',
    'carbohydrate_relative': 'Carbohydrate contrast',
    'amino_level': 'Amino-acid / peptide level',
    'fatty_level': 'Fatty-acid level',
    'carbohydrate_level': 'Carbohydrate level'}
PRIMARY = ['overall', 'amino_relative', 'fatty_relative', 'carbohydrate_relative']
MODEL_LABELS = {'config_norm': 'Configuration + magnitude',
    'screened_amplitude': 'Screened amplitude',
    'unscreened_amplitude': 'Unscreened amplitude',
    'epoch_means': 'Three response epochs'}
COLORS = {'config_norm': '#6685A4', 'screened_amplitude': '#22928E',
          'unscreened_amplitude': '#B68244', 'epoch_means': '#AD5573'}
STYLE = {'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none',
    'pdf.fonttype': 42, 'axes.labelcolor': '#293B45', 'text.color': '#293B45'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(name, value):
    (OUT/name).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2)+'\n')


def save_figure(fig, name):
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUT/f'{name}.{extension}', dpi=190, bbox_inches='tight')
    plt.close(fig)


def axis_diagnostics(log, metadata, arrays):
    with np.load(SAVED/'model_parameters.npz', allow_pickle=False) as parameters:
        reference = state_from_arrays(parameters, metadata, 'unit_refit__full_cohort')
    p = reference['chemical_parameters']
    ref_c = common_chemical_direction(reference, p.sd)
    ref_n = reference['neural_weight']
    ref_t = pd.DataFrame(arrays['templates'], index=arrays['cells'], columns=range(40)).loc[ref_n.index]
    family_log = log.T.groupby(metadata.family, sort=True).mean().T
    source_templates = pd.read_csv(CV/'fold_templates.csv')
    directions, summary, chemical_rows, neural_rows, loadings, template_rows = {}, [], [], [], [], []
    full_scores = pd.read_csv(SAVED/'scores.csv')
    full_scores = full_scores.loc[full_scores.variant.eq('unit_refit') &
        full_scores.scope.eq('full_cohort')].set_index('strain').loc[log.index]
    directions['Reference'] = dict(chemical=ref_c.to_numpy(), neural=ref_n.to_numpy(),
                                   kernel=(ref_t.to_numpy()*ref_n.to_numpy()[:, None]).ravel())
    for family in family_log:
        loadings.append(dict(fold='Reference', family=family,
            loading=correlation(family_log[family].to_numpy(), full_scores.x.to_numpy())))
    for cell in ref_n.index:
        neural_rows.append(dict(fold='Reference', neuron=cell, weight=float(ref_n[cell])))
    for annotation, coefficient in ref_c.items():
        chemical_rows.append(dict(fold='Reference', annotation=annotation,
                                  coefficient=coefficient, family=metadata.loc[annotation, 'family']))
    with np.load(CV/'model_parameters.npz', allow_pickle=False) as parameters:
        for fold in ['S1', 'S2', 'S3', 'S4', 'S5']:
            state = state_from_arrays(parameters, metadata, 'source_refit_templates__'+fold)
            current_c = common_chemical_direction(state, p.sd).reindex(ref_c.index)
            sign = 1. if current_c.to_numpy()@ref_c.to_numpy() >= 0 else -1.
            current_c *= sign
            template = source_templates.loc[source_templates.fold.eq(fold)].set_index('neuron')
            template = template.loc[ref_n.index, [str(i) for i in range(40)]].to_numpy()
            template_cos = np.array([cosine(t, r) for t, r in zip(template, ref_t.to_numpy())])
            template_sign = np.where(template_cos < 0, -1., 1.)
            neural = state['neural_weight'].reindex(ref_n.index).to_numpy()*sign*template_sign
            kernel = (template*state['neural_weight'].reindex(ref_n.index).to_numpy()[:, None]*sign).ravel()
            directions[fold] = dict(chemical=current_c.to_numpy(), neural=neural, kernel=kernel)
            summary.append(dict(fold=fold, joint_sign=sign,
                chemical_cosine=cosine(current_c, ref_c), neural_cosine=cosine(neural, ref_n),
                kernel_cosine=cosine(kernel, directions['Reference']['kernel']),
                min_abs_template_cosine=float(np.min(np.abs(template_cos))),
                n_template_sign_flips=int((template_sign < 0).sum())))
            for cell, weight, tc, ts in zip(ref_n.index, neural, template_cos, template_sign):
                neural_rows.append(dict(fold=fold, neuron=cell, weight=weight))
                template_rows.append(dict(fold=fold, neuron=cell, template_cosine=tc, sign_to_reference=ts))
            for annotation, coefficient in current_c.items():
                chemical_rows.append(dict(fold=fold, annotation=annotation,
                    coefficient=coefficient, family=metadata.loc[annotation, 'family']))
            raw_c = current_c/p.sd
            chemical_x = log.loc[:, raw_c.index]@raw_c
            for family in family_log:
                loadings.append(dict(fold=fold, family=family,
                    loading=correlation(family_log[family].to_numpy(), chemical_x.to_numpy())))
    pairwise = []
    for left, right in itertools.combinations(directions, 2):
        for side in ['chemical', 'neural', 'kernel']:
            pairwise.append(dict(left=left, right=right, side=side,
                                 cosine=cosine(directions[left][side], directions[right][side])))
    frames = dict(axis_reference_comparison=pd.DataFrame(summary),
        axis_pairwise_cosines=pd.DataFrame(pairwise),
        aligned_neural_weights=pd.DataFrame(neural_rows),
        common_scale_chemical_coefficients=pd.DataFrame(chemical_rows),
        chemical_structure_loadings=pd.DataFrame(loadings),
        template_direction_comparison=pd.DataFrame(template_rows))
    for name, frame in frames.items():
        frame.to_csv(OUT/f'{name}.csv', index=False)
    selected = reference['family_weight'].abs().nlargest(12).index.tolist()
    names = metadata.reset_index().groupby('family')[metadata.index.name or 'index'].agg(lambda a: ' / '.join(a))
    labels = {f: textwrap.fill(names[f], 31) for f in selected}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(16, 6.5), gridspec_kw={'width_ratios': [1., 1.3, 2.]}, layout='constrained')
        s = frames['axis_reference_comparison']
        for offset, side, color in [(-.09, 'chemical', '#B68244'), (.09, 'neural', '#22928E')]:
            axes[0].scatter(s[side+'_cosine'], np.arange(5)+offset, s=48, color=color, label=side.title())
        axes[0].set(yticks=np.arange(5), yticklabels=s.fold, xlim=(-.02, 1.04),
                    xlabel='Cosine to reference', title='Axis stability')
        axes[0].invert_yaxis()
        axes[0].axvline(1, color='#C4CDD2', lw=.8, zorder=0)
        axes[0].legend(frameon=False, loc='lower left')
        order = ['Reference', 'S1', 'S2', 'S3', 'S4', 'S5']
        neural = frames['aligned_neural_weights'].pivot(index='neuron', columns='fold', values='weight').loc[ref_n.index, order]
        bound = np.abs(neural.to_numpy()).max()
        im = axes[1].imshow(neural, aspect='auto', cmap='RdBu_r', vmin=-bound, vmax=bound)
        axes[1].set(yticks=np.arange(len(neural)), yticklabels=neural.index,
                    xticks=np.arange(6), xticklabels=['Ref.', 'S1', 'S2', 'S3', 'S4', 'S5'], title='Neural direction')
        fig.colorbar(im, ax=axes[1], shrink=.65, label='Aligned coefficient', fraction=.05)
        loading = frames['chemical_structure_loadings'].pivot(index='family', columns='fold', values='loading').loc[selected, order]
        im = axes[2].imshow(loading, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
        axes[2].set(yticks=np.arange(len(selected)), yticklabels=[labels[f] for f in selected],
                    xticks=np.arange(6), xticklabels=['Ref.', 'S1', 'S2', 'S3', 'S4', 'S5'], title='Chemical loadings')
        axes[2].tick_params(axis='y', labelsize=9)
        fig.colorbar(im, ax=axes[2], shrink=.65, label='Pearson r', fraction=.04)
        save_figure(fig, 'axis_stability')
    return frames, full_scores


def genus_diagnostics(full_scores, assignments):
    frame = full_scores[['x', 'y', 'genus']].copy()
    frame['source_group'] = assignments.source_group
    full, within = covariance_partition(frame)
    source, _ = covariance_partition(frame, 'source_group')
    joint = residual_coordinates(frame, ['genus', 'source_group'])
    frame.to_csv(OUT/'frozen_coordinates.csv')
    within.to_csv(OUT/'genus_centered_coordinates.csv')
    joint['residuals'].to_csv(OUT/'genus_source_residual_coordinates.csv')
    pd.DataFrame([dict(grouping='genus', **full), dict(grouping='source_group', **source)]
                 ).to_csv(OUT/'covariance_decomposition.csv', index=False)
    genus_rows = []
    for genus, part in frame.groupby('genus', sort=True):
        genus_rows.append(dict(genus=genus, n=len(part),
            pearson_r=correlation(part.x.to_numpy(), part.y.to_numpy()) if len(part) >= 3 else np.nan,
            x_sd=part.x.std(), y_sd=part.y.std(), n_sources=part.source_group.nunique()))
    pd.DataFrame(genus_rows).to_csv(OUT/'genus_correlations.csv', index=False)
    saved = pd.read_csv(CV/'scores.csv')
    held = saved.loc[saved.scheme.eq('source_refit_templates') & saved.scope.eq('held_out')]
    held_rows = []
    for fold, part in held.groupby('fold', sort=True):
        values, _ = covariance_partition(part)
        held_rows.append(dict(fold=fold, **values))
    held_partition = pd.DataFrame(held_rows)
    held_partition.to_csv(OUT/'heldout_genus_decomposition.csv', index=False)
    counts = frame.genus.value_counts()
    usable = within.loc[within.genus.map(counts).ge(2)]
    centered = frame.copy()
    centered[['x', 'y']] -= frame[['x', 'y']].mean()
    highlighted = counts.nlargest(2).index.tolist()
    color_map = {highlighted[0]: '#347B9E', highlighted[1]: '#C47B36'}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.7, 4.4), gridspec_kw={'width_ratios': [1., 1., .7]}, layout='constrained')
        limit_x = max(np.abs(centered.x).max(), np.abs(usable.x).max())*1.08
        limit_y = max(np.abs(centered.y).max(), np.abs(usable.y).max())*1.08
        for ax, part, title, r in [(axes[0], centered, 'All strains', full['total_r']),
                                   (axes[1], usable, 'Within genera', full['within_r'])]:
            for label in ['Other genera', *highlighted]:
                subset = part.loc[~part.genus.isin(highlighted)] if label == 'Other genera' else part.loc[part.genus.eq(label)]
                ax.scatter(subset.x, subset.y, s=27, alpha=.8, color=color_map.get(label, '#AAB5BC'), label=label)
            ax.axhline(0, color='#D5DDE1', lw=.7, zorder=0)
            ax.axvline(0, color='#D5DDE1', lw=.7, zorder=0)
            ax.set(xlim=(-limit_x, limit_x), ylim=(-limit_y, limit_y),
                   title=f'{title}   r = {r:.3f}', xlabel='Chemical score (centered)')
        axes[0].set_ylabel('Neural score (centered)')
        axes[0].legend(frameon=False, fontsize=8.5, loc='lower right')
        shares = [full['between_xy_fraction']*100, full['within_xy_fraction']*100]
        axes[2].bar(['Between\ngenera', 'Within\ngenera'], shares, color=['#6685A4', '#B68244'], width=.62)
        axes[2].axhline(0, color='#AAB5BC', lw=.8)
        axes[2].set(ylabel='Share of total covariance (%)', title='Covariance partition')
        save_figure(fig, 'within_between_genera')
    return dict(genus=full, source=source,
        joint_residual={k: v for k, v in joint.items() if k != 'residuals'},
        heldout=held_partition.to_dict('records'))


def decoder_figures(summary, fold_summary, predictions):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13.3, 5.2), layout='constrained')
        for ax, task, title in [(axes[0], 'all_strains', 'Chemical information across sources'),
                                (axes[1], 'seen_genus', 'Information beyond genus')]:
            data = summary.loc[summary.task.eq(task) & summary.weighting.eq('strain_equal')]
            for i, name in enumerate(REPRESENTATIONS):
                part = data.loc[data.representation.eq(name)].set_index('target').loc[PRIMARY]
                ax.scatter(part.gain*100, np.arange(4)+(i-1.5)*.13, color=COLORS[name], s=42, label=MODEL_LABELS[name])
            ax.axvline(0, color='#9AA9B2', lw=1, zorder=0)
            ax.set(yticks=np.arange(4), yticklabels=[TARGET_LABELS[t] for t in PRIMARY],
                   xlabel='Reduction in held-out squared error (%)', title=title, ylim=(3.55, -.55))
            ax.grid(axis='x', color='#E3E8EB', lw=.6, zorder=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc='outside lower center', frameon=False)
        save_figure(fig, 'focused_decoding')
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), layout='constrained')
        colors = plt.cm.cividis(np.linspace(.05, .9, 5))
        for ax, target in zip(axes.flat, PRIMARY):
            for color, fold in zip(colors, ['S1', 'S2', 'S3', 'S4', 'S5']):
                data = fold_summary.loc[fold_summary.task.eq('all_strains') & fold_summary.target.eq(target)
                    & fold_summary.source_group.eq(fold)].set_index('representation').loc[list(REPRESENTATIONS)]
                ax.plot(np.arange(4), data.gain*100, marker='o', markersize=4.2, lw=.8, color=color, label=fold, alpha=.85)
            ax.axhline(0, color='#AAB5BC', lw=.7)
            ax.set(xticks=np.arange(4), xticklabels=['Config.\n+ norm', 'Screened\namplitude',
                'Unscreened\namplitude', 'Three\nepochs'], ylabel='Error reduction (%)', title=TARGET_LABELS[target])
        axes.flat[0].legend(frameon=False, ncol=3, fontsize=9)
        save_figure(fig, 'decoding_by_source')
        fig, axes = plt.subplots(4, 4, figsize=(13.8, 13.5), layout='constrained')
        for i, target in enumerate(PRIMARY):
            all_values = predictions.loc[predictions.task.eq('all_strains') & predictions.target.eq(target)]
            low = min(all_values.observed.min(), all_values.predicted.min())
            high = max(all_values.observed.max(), all_values.predicted.max())
            pad = .06*(high-low)
            bounds = [low-pad, high+pad]
            for j, model in enumerate(REPRESENTATIONS):
                ax = axes[i, j]
                part = all_values.loc[all_values.representation.eq(model)]
                ax.scatter(part.predicted, part.observed, s=14, alpha=.75, color=COLORS[model])
                ax.plot(bounds, bounds, color='#AAB5BC', linestyle='--', lw=.8)
                ax.set(xlim=bounds, ylim=bounds, aspect='equal')
                if i == 0:
                    ax.set_title(textwrap.fill(MODEL_LABELS[model], 22))
                if j == 0:
                    ax.set_ylabel(TARGET_LABELS[target]+'\nObserved')
                if i == 3:
                    ax.set_xlabel('Predicted')
        save_figure(fig, 'all_primary_prediction_scatters')


def export_and_verify_decoder(result, targets, assignments):
    predictions = result['predictions']
    predictions.to_csv(OUT/'predictions.csv', index=False)
    for field in ['parameters', 'tuning', 'splits']:
        result[field].to_csv(OUT/f'{field}.csv', index=False)
    fits = {f['feature_fit_id']: f for f in result['feature_fits']}
    params, state_index, reconstruction_errors = {}, [], []
    for parameter_id, state in result['states'].items():
        for field in ['coefficient', 'intercept', 'feature_mean', 'feature_scale', 'chosen_lambda']:
            params[parameter_id+'__'+field] = state[field]
        entry = {k: v for k, v in state.items() if k not in
                 ['coefficient', 'intercept', 'feature_mean', 'feature_scale', 'chosen_lambda']}
        entry['parameter_id'] = parameter_id
        state_index.append(entry)
        descriptor = result['parameters'].set_index('parameter_id').loc[parameter_id]
        feature = fits[state['feature_fit_id']]['features'][descriptor.representation]
        x = feature.loc[state['test_ids'], state['feature_names']].to_numpy()
        rebuilt = x@state['coefficient']+state['intercept']
        saved = predictions.loc[predictions.parameter_id.eq(parameter_id)].pivot(
            index='strain', columns='target', values='predicted').loc[state['test_ids'], state['target_names']]
        error = np.max(np.abs(rebuilt-saved.to_numpy()))
        reconstruction_errors.append(float(error))
        np.testing.assert_allclose(rebuilt, saved, atol=1e-10, rtol=1e-12)
    np.savez_compressed(OUT/'model_parameters.npz', **params)
    write_json('parameter_index.json', state_index)
    template_tables, template_audit = [], []
    for fit in result['feature_fits']:
        template_tables.append(fit['templates'].rename_axis('neuron').reset_index().assign(feature_fit_id=fit['feature_fit_id']))
        template_audit.append(fit['template_audit'].assign(feature_fit_id=fit['feature_fit_id']))
    pd.concat(template_tables).to_csv(OUT/'training_templates.csv', index=False)
    pd.concat(template_audit).to_csv(OUT/'training_template_audit.csv', index=False)
    write_json('feature_fit_training_ids.json', {key: fit['train_ids'] for key, fit in fits.items()})
    for model in REPRESENTATIONS:
        frames = [fit['features'][model].rename_axis('strain').reset_index().assign(
            feature_fit_id=fit['feature_fit_id']) for fit in result['feature_fits']]
        pd.concat(frames).to_csv(OUT/f'features_{model}.csv.gz', index=False)
    for (task, model, target), part in predictions.groupby(['task', 'representation', 'target']):
        assert part.strain.is_unique
        if task == 'all_strains':
            assert set(part.strain) == set(targets.index)
        assert np.allclose(part.observed, targets.loc[part.strain, target])
    assert result['splits'][['n_shared_animals', 'n_shared_dates']].eq(0).all().all()
    summary, folds = prediction_summary(predictions)
    summary.to_csv(OUT/'decoding_summary.csv', index=False)
    folds.to_csv(OUT/'decoding_by_source.csv', index=False)
    # Independent pandas implementation checks the principal aggregate, not
    # the helper's own intermediate arrays.
    audit = predictions.assign(se=(predictions.predicted-predictions.observed)**2,
                               baseline_se=(predictions.baseline-predictions.observed)**2)
    aggregate = audit.groupby(['task', 'representation', 'target'])[['se', 'baseline_se']].sum()
    primary = summary.loc[summary.weighting.eq('strain_equal')].set_index(['task', 'representation', 'target'])
    independent_gain = 1.-aggregate.se/aggregate.baseline_se
    np.testing.assert_allclose(primary.loc[independent_gain.index].gain, independent_gain, atol=1e-12)
    checks = dict(max_prediction_reconstruction_error=max(reconstruction_errors),
        unique_outer_predictions=True, all_106_strains_predicted=True,
        zero_shared_animals_and_dates=True, independently_verified_aggregate_gains=True,
        n_parameter_states=len(result['states']), n_unique_template_fits=len(fits),
        n_prediction_rows=len(predictions), n_split_records=len(result['splits']))
    return summary, folds, checks


def main():
    inputs = [RESPONSES, OUT/'PROTOCOL.md',
        *[SAVED/name for name in ['input_log2_chemistry.csv', 'feature_metadata.csv', 'cohort.csv',
                                 'source_membership.csv', 'model_parameters.npz', 'scores.csv']],
        *[CV/name for name in ['source_assignments.csv', 'model_parameters.npz', 'scores.csv', 'fold_templates.csv']]]
    protected = inputs+[ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
                        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md']
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    write_json('input_hashes_before.json', before)
    log = pd.read_csv(SAVED/'input_log2_chemistry.csv', index_col='strain')
    metadata = pd.read_csv(SAVED/'feature_metadata.csv', index_col=0).loc[log.columns]
    cohort = pd.read_csv(SAVED/'cohort.csv', index_col='strain').loc[log.index]
    assignments = pd.read_csv(CV/'source_assignments.csv', index_col='strain').loc[log.index]
    membership = pd.read_csv(SAVED/'source_membership.csv', dtype=str)
    with np.load(RESPONSES, allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    np.testing.assert_array_equal(arrays['fit_times_s'], np.arange(40))
    indices = chemical_indices(log, metadata)
    for key, frame in indices.items():
        frame.to_csv(OUT/f'chemical_target_{key}.csv', index=key in ['values', 'weights'])
    assert len(indices['definitions']) == 7
    print('Fixed targets and source splits saved; computing axis and genus diagnostics.', flush=True)
    stability, full = axis_diagnostics(log, metadata, arrays)
    genus = genus_diagnostics(full, assignments)
    print('Starting nested source-separated chemical decoding.', flush=True)
    with threadpool_limits(limits=1):
        result = decode_source_groups(arrays, indices['values'], cohort, assignments, membership,
            progress=lambda message: print(message, flush=True))
    summary, folds, checks = export_and_verify_decoder(result, indices['values'], assignments)
    decoder_figures(summary, folds, result['predictions'])
    unchanged = {str(p.relative_to(ROOT)): digest(p) == before[str(p.relative_to(ROOT))] for p in protected}
    assert all(unchanged.values())
    checks['protected_files_unchanged'] = unchanged
    write_json('verification.json', checks)
    write_json('numerical_results.json', dict(axis_stability=stability['axis_reference_comparison'].to_dict('records'),
        genus_structure=genus, decoding_primary=summary.loc[summary.target.isin(PRIMARY)
            & summary.weighting.eq('strain_equal')].to_dict('records')))
    code = [Path(__file__).resolve(), ROOT/'poster/src/poster_analysis/neural_chemical_followup.py',
            ROOT/'poster/src/poster_analysis/pls_fold_response.py',
            ROOT/'tests/poster/test_neural_chemical_followup.py']
    for path in code:
        destination = OUT/'code_at_run'/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    write_json('manifest.json', dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        input_hashes=before, code_hashes={str(p.relative_to(ROOT)): digest(p) for p in code},
        n_strains=len(log), n_annotations=len(metadata), n_families=metadata.family.nunique(),
        chemical_targets=indices['definitions'].to_dict('records'),
        source_groups=assignments.source_group.value_counts().to_dict(),
        validation='nested leave-source-component-out; inner and outer training templates',
        representation_labels=MODEL_LABELS, target_labels=TARGET_LABELS))
    print('Complete. Primary strain-equal gains (%):', flush=True)
    print((100*summary.loc[summary.target.isin(PRIMARY)&summary.weighting.eq('strain_equal')]
           .pivot(index=['task', 'target'], columns='representation', values='gain')).round(2).to_string(), flush=True)
    print('Axis stability:', stability['axis_reference_comparison'].to_string(index=False), flush=True)
    print('Genus decomposition:', {k: genus['genus'][k] for k in
        ['total_r', 'within_r', 'between_r', 'within_xy_fraction', 'between_xy_fraction']}, flush=True)


if __name__ == '__main__':
    main()
