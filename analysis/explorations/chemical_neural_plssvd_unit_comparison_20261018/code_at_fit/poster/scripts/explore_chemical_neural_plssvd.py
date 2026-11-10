"""Run one authorized shared-axis exploration; never write to Figure 4.

Use the existing .pixi/envs/default/bin/python from the repository root.
The metadata-only design must already be locked in the exploration directory.
Fitting is refused once analysis_complete.json exists; reports can be rebuilt
from exports with build_report(), without refitting anything.
"""
from datetime import datetime, timezone
from hashlib import sha256
import base64
import html
import json
from pathlib import Path
import sys
from textwrap import shorten

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from explore_chemical_amplitude_ridge import load_inputs
from poster_analysis import chemical_neural_plssvd as shared
from poster_analysis.constants import NEURONS
from poster_analysis.independent_global_score import transform_global_score

OUT = ROOT / 'analysis/explorations/chemical_neural_plssvd_20261018'
COLORS = ['#397fa5', '#c6753d', '#609076', '#91769d']
AUTHORIZATION = ('可以接受横轴也用神经数据学习权重。先按单成分 PLS-SVD 做一次探索，'
                 '保留全部 family 和原始 amplitude，看看相关性、两侧权重和留出验证结果，'
                 '暂时不要改 Figure 4。')


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def check_design():
    design = json.loads((OUT / 'design_manifest.json').read_text())
    for name, expected in design['sha256'].items():
        assert digest(OUT / name) == expected, f'Locked design changed: {name}'
    return pd.read_csv(OUT / 'validation_design.csv').fillna({'reason': ''})


def save_state(arrays, fit_id, state):
    for name in ['family_mean', 'neural_mean', 'family_weight', 'neural_weight']:
        arrays[fit_id+'__'+name] = state[name].to_numpy()
    for name in ['mean', 'sd', 'family_size']:
        arrays[fit_id+'__chemical_'+name] = state['chemical_parameters'][name].to_numpy()
    arrays[fit_id+'__gamma'] = np.asarray(state['gamma'])


def weight_tables(state, log_train, amplitude_train, metadata, fit_id):
    _, family, _ = transform_global_score(log_train, state['chemical_parameters'])
    scores = shared.project_axes(log_train, amplitude_train, state)
    members = metadata.groupby('family', sort=True).apply(
        lambda frame: json.dumps(frame.index.tolist(), ensure_ascii=False), include_groups=False)
    chemical = state['family_weight'].rename_axis('family').reset_index()
    chemical['member_annotations_json'] = chemical.family.map(members)
    chemical['structure_loading'] = [shared.correlation(family[f], scores.x) for f in chemical.family]
    chemical['squared_weight'] = chemical.weight**2
    neural = state['neural_weight'].rename_axis('neuron').reset_index()
    neural['structure_loading'] = [shared.correlation(amplitude_train[n], scores.y)
                                   for n in neural.neuron]
    neural['squared_weight'] = neural.weight**2
    chemical['fit_id'], neural['fit_id'] = fit_id, fit_id
    return chemical, neural


def run_analysis():
    """Fit once; serialize all numerical outputs before drawing any plots."""
    if (OUT / 'analysis_complete.json').exists() or (OUT / 'model_parameters.npz').exists():
        raise FileExistsError('Saved fits exist; inspect/rebuild reports without refitting')
    folds = check_design()
    protected = json.loads((OUT / 'protected_files_before.json').read_text())
    assert all(digest(ROOT / p) == h for p, h in protected.items())
    paths, log2, metadata, amplitude, cohort, membership, animals, dates = load_inputs()
    assignment = pd.read_csv(OUT / 'block_assignments.csv', index_col='strain').loc[log2.index]
    check_assignment, check_folds = shared.validation_blocks(cohort.genus, animals, dates)
    pd.testing.assert_frame_equal(assignment, check_assignment)
    pd.testing.assert_frame_equal(folds, check_folds, check_dtype=False)
    log2.to_csv(OUT / 'input_log2_chemistry.csv')
    amplitude.to_csv(OUT / 'raw_amplitudes.csv')
    metadata.to_csv(OUT / 'feature_metadata.csv')
    cohort.to_csv(OUT / 'cohort.csv')
    membership.to_csv(OUT / 'source_membership.csv', index=False)
    arrays = dict(annotation_names=log2.columns.to_numpy(str),
                  neuron_names=amplitude.columns.to_numpy(str))
    metrics, scores, chemical_weights, neural_weights, stability = [], [], [], [], []
    states = {}

    def fit_one(fit_id, train, scheme, block):
        state = shared.fit_axes(log2.loc[train], amplitude.loc[train], metadata)
        states[fit_id] = state
        save_state(arrays, fit_id, state)
        c, n = weight_tables(state, log2.loc[train], amplitude.loc[train], metadata, fit_id)
        chemical_weights.append(c)
        neural_weights.append(n)
        train_scores = shared.project_axes(log2.loc[train], amplitude.loc[train], state)
        scope = 'full_cohort' if fit_id == 'full_cohort' else 'training'
        metrics.append(dict(fit_id=fit_id, scheme=scheme, block=block, scope=scope,
                            **shared.projection_metrics(train_scores)))
        scores.append(train_scores.rename_axis('strain').reset_index().assign(
            fit_id=fit_id, scheme=scheme, block=block, scope=scope))
        return state

    with threadpool_limits(limits=1):
        full = fit_one('full_cohort', log2.index.tolist(), 'full_cohort', 0)
        arrays['family_names'] = full['family_weight'].index.to_numpy(str)
        _, family, _ = transform_global_score(log2, full['chemical_parameters'])
        family.to_csv(OUT / 'full_cohort_family_scores.csv')
        for i, row in folds.iterrows():
            if row.status != 'eligible':
                print(f'Skipped {row.scheme} block {row.block}: n_train={row.n_train}', flush=True)
                continue
            train, test = json.loads(row.train_ids_json), json.loads(row.test_ids_json)
            fit_id = f'{row.scheme}_block_{row.block}'
            state = fit_one(fit_id, train, row.scheme, int(row.block))
            held = shared.project_axes(log2.loc[test], amplitude.loc[test], state)
            measured = shared.projection_metrics(held)
            metrics.append(dict(fit_id=fit_id, scheme=row.scheme, block=int(row.block),
                                scope='held_out', **measured))
            scores.append(held.rename_axis('strain').reset_index().assign(
                fit_id=fit_id, scheme=row.scheme, block=int(row.block), scope='held_out'))
            folds.loc[i, 'status'] = 'fitted'
            for key, value in measured.items():
                folds.loc[i, key] = value
            print(f'{fit_id}: n_train={len(train)}, n_test={len(test)}, '
                  f'rho={measured["spearman_rho"]:.6f}, r={measured["pearson_r"]:.6f}', flush=True)
        for fit_id, state in states.items():
            stability.append(dict(fit_id=fit_id, **shared.direction_similarity(state, full)))
    np.savez_compressed(OUT / 'model_parameters.npz', **arrays)
    pd.DataFrame(metrics).to_csv(OUT / 'metrics.csv', index=False)
    points = pd.concat(scores, ignore_index=True)
    points['genus'] = points.strain.map(cohort.genus)
    points.to_csv(OUT / 'scores.csv', index=False)
    pd.concat(chemical_weights, ignore_index=True).to_csv(OUT / 'family_weights.csv', index=False)
    pd.concat(neural_weights, ignore_index=True).to_csv(OUT / 'neural_weights.csv', index=False)
    pd.DataFrame(stability).to_csv(OUT / 'direction_stability.csv', index=False)
    folds.to_csv(OUT / 'fold_results.csv', index=False)
    completion = dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization=AUTHORIZATION, method='PLSSVD(n_components=1, scale=False)',
        n_strains=106, n_annotations=162, n_families=149, n_neurons=13,
        fitted_models=list(states), input_sha256={str(p.relative_to(ROOT)): digest(p) for p in paths.values()},
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, sklearn=sklearn.__version__),
        protocol_sha256=digest(OUT / 'PROTOCOL.md'), design_sha256=digest(OUT / 'design_manifest.json'),
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            ROOT / 'poster/src/poster_analysis/chemical_neural_plssvd.py']},
        figure4_changed=False, c2c_archive='Failed: whole-workspace snapshot exceeds byte limits; real log retained.')
    (OUT / 'analysis_complete.json').write_text(json.dumps(completion, ensure_ascii=False, indent=2)+'\n')
    print('Numerical exports saved; analysis_complete.json prevents repeated fitting.', flush=True)


def draw_figures():
    """Inspection resources from frozen exports, with complete numerical ranges."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    folder = OUT / 'figures'
    folder.mkdir(exist_ok=True)
    points = pd.read_csv(OUT / 'scores.csv')
    full = points.loc[points.scope.eq('full_cohort')].set_index('strain')
    assignment = pd.read_csv(OUT / 'block_assignments.csv', index_col='strain')
    checks = []

    def scatter(ax, frame, color, name):
        plotted = ax.scatter(frame.x, frame.y, s=30, c=color, alpha=.82,
                             edgecolors='white', linewidths=.35)
        ax.axhline(0., color='#c8ced1', lw=.6, zorder=0)
        ax.axvline(0., color='#c8ced1', lw=.6, zorder=0)
        ax.margins(.08)
        actual = np.asarray(plotted.get_offsets())
        np.testing.assert_allclose(actual, frame[['x', 'y']].to_numpy(), atol=0., rtol=0.)
        lo, hi = ax.get_xlim(), ax.get_ylim()
        assert np.all((actual[:, 0] > lo[0]) & (actual[:, 0] < lo[1]))
        assert np.all((actual[:, 1] > hi[0]) & (actual[:, 1] < hi[1]))
        checks.append(dict(resource=name, n_points=len(frame), all_points_visible=True))

    fig, ax = plt.subplots(figsize=(7.2, 5.5), layout='constrained')
    colors = [COLORS[int(k)-1] for k in assignment.loc[full.index].block]
    scatter(ax, full, colors, 'full_cohort_axes')
    ax.set(xlabel='Chemical contrast score', ylabel='Neural amplitude projection (ΔF/F₀)',
           title='Jointly learned axes — full cohort')
    for k, color in enumerate(COLORS, start=1):
        ax.scatter([], [], c=color, s=26, label=f'Block {k}')
    ax.legend(frameon=False, fontsize=8)
    save_plot(fig, 'full_cohort_axes')

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.5), layout='constrained')
    folds = pd.read_csv(OUT / 'fold_results.csv')
    for ax, row in zip(axes.flat, folds.loc[folds.scheme.eq('ordinary')].itertuples(index=False)):
        held = points.loc[points.scope.eq('held_out') & points.scheme.eq('ordinary')
                          & points.block.eq(row.block)]
        if row.status == 'fitted':
            scatter(ax, held, COLORS[int(row.block)-1], f'ordinary_block_{row.block}')
        else:
            ax.text(.5, .5, 'Not estimable', transform=ax.transAxes, ha='center')
        ax.set_title(f'Block {row.block} (n = {row.n_test})')
    fig.supxlabel('Chemical contrast score', fontsize=12)
    fig.supylabel('Observed neural amplitude projection (ΔF/F₀)', fontsize=12)
    save_plot(fig, 'held_out_axes')

    chemical = pd.read_csv(OUT / 'family_weights.csv').query('fit_id == "full_cohort"').copy()
    neural = pd.read_csv(OUT / 'neural_weights.csv').query('fit_id == "full_cohort"').set_index('neuron').loc[NEURONS]
    top = chemical.iloc[np.argsort(-abs(chemical.weight.to_numpy()), kind='stable')[:20]].sort_values('weight')
    labels = [shorten(' / '.join(json.loads(s)), width=47, placeholder='…')
              for s in top.member_annotations_json]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.5), gridspec_kw={'width_ratios': [1.65, 1]}, layout='constrained')
    for ax, values, names in [(axes[0], top.weight.to_numpy(), labels),
                             (axes[1], neural.weight.to_numpy()[::-1], NEURONS[::-1])]:
        ax.barh(np.arange(len(values)), values, color=np.where(values >= 0, COLORS[0], COLORS[1]), height=.7)
        ax.axvline(0., lw=.7, color='#8b969d')
        ax.set(yticks=np.arange(len(values)), yticklabels=names, xlabel='Projection weight')
        ax.tick_params(axis='y', labelsize=8)
    axes[0].set_title('Chemical weights — 20 largest absolute values')
    axes[1].set_title('Neural weights — all 13 neurons')
    save_plot(fig, 'weights')

    raw = pd.read_csv(OUT / 'raw_amplitudes.csv', index_col='strain').loc[:, NEURONS]
    ordered = full.sort_values('x').index
    observed = (raw-raw.mean()).loc[ordered].to_numpy().T
    bound = float(np.max(abs(observed)))
    fig = plt.figure(figsize=(12., 6.), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[8, 1.2], height_ratios=[1, 5])
    strip, ax, weights = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    strip.plot(np.arange(106), full.loc[ordered].x, color=COLORS[0], lw=1.2)
    strip.set(xlim=(-.5, 105.5), xticks=[])
    strip.set_title('Chemical contrast score', loc='left', fontsize=10)
    image = ax.imshow(observed, aspect='auto', cmap='RdBu_r', vmin=-bound, vmax=bound,
                      interpolation='nearest')
    ax.set(yticks=np.arange(13), yticklabels=NEURONS,
           xticks=[0, 25, 52, 79, 105], xticklabels=['1', '26', '53', '80', '106'],
           xlabel='Strains ordered by chemical contrast')
    weights.barh(np.arange(13), neural.weight, color=np.where(neural.weight >= 0, COLORS[0], COLORS[1]))
    weights.set(ylim=(12.5, -.5), yticks=[], xlabel='Neural weight')
    weights.axvline(0., lw=.7, color='#8b969d')
    fig.colorbar(image, ax=ax, fraction=.025, pad=.02, label='Observed amplitude deviation (ΔF/F₀)')
    np.testing.assert_allclose(np.asarray(image.get_array()), observed)
    checks.append(dict(resource='observed_responses', n_points=observed.size,
                       all_points_visible=True, color_bound=bound))
    save_plot(fig, 'observed_responses')
    pd.DataFrame(checks).to_csv(OUT / 'figure_checks.csv', index=False)


def save_plot(fig, name):
    for extension in ['png', 'svg']:
        fig.savefig(OUT / 'figures' / f'{name}.{extension}', dpi=180)
    plt.close(fig)


def build_report():
    """Render the numerical exports; this function performs no model fitting."""
    metrics = pd.read_csv(OUT / 'metrics.csv')
    full = metrics.loc[metrics.scope.eq('full_cohort')].iloc[0]
    folds = pd.read_csv(OUT / 'fold_results.csv')
    chemical = pd.read_csv(OUT / 'family_weights.csv').query('fit_id == "full_cohort"').copy()
    neural = pd.read_csv(OUT / 'neural_weights.csv').query('fit_id == "full_cohort"').copy()
    stability = pd.read_csv(OUT / 'direction_stability.csv')
    leading = neural.iloc[np.argmax(abs(neural.weight.to_numpy()))]
    held_rho = folds.loc[folds.status.eq('fitted'), 'spearman_rho'].to_numpy()
    observed_summary = (f'全队列训练相关为 ρ={full.spearman_rho:.3f}、r={full.pearson_r:.3f}；'
        f'四个普通留出块的 ρ 依次为 '+ '、'.join(f'{v:.3f}' for v in held_rho)+'。'
        f'神经轴的最大绝对权重来自 {leading.neuron}（v={leading.weight:+.3f}），'
        f'神经投影与该神经元的实测 amplitude 的描述性相关为 r={leading.structure_loading:.3f}。'
        '本次得到了一对可明确解释的加权对比，但留出排序并不一致，来源隔离验证也尚不可行。')
    chemical['annotations'] = chemical.member_annotations_json.map(lambda s: ' / '.join(json.loads(s)))
    chemical = chemical.iloc[np.argsort(-abs(chemical.weight.to_numpy()), kind='stable')]
    table = folds[['scheme', 'block', 'n_train', 'n_test', 'n_test_genera', 'status',
                   'spearman_rho', 'pearson_r', 'rmse', 'projection_gain']].copy()
    table['projection_gain'] *= 100.
    table = table.rename(columns={'projection_gain': 'projection_gain_pct'})
    markdown = ['# Single-component PLS-SVD exploration', '',
        '106 strains · 29 genera · 162 QC annotations · all 149 measurement families · all 13 raw signed amplitudes.', '',
        f'Full-cohort jointly learned axes: Spearman rho = {full.spearman_rho:.6f}; Pearson r = {full.pearson_r:.6f}. '
        'These are descriptive training correlations, not held-out evidence.', '',
        observed_summary, '',
        '## Held-out results', '',
        '| Scheme | Block | Train | Test | Test genera | Status | Spearman rho | Pearson r | Projection gain |',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|']
    for row in folds.itertuples(index=False):
        def fmt(value, percent=False):
            return ('—' if pd.isna(value) else f'{100*value:.2f}%' if percent else f'{value:.4f}')
        markdown.append(f'| {row.scheme} | {row.block} | {row.n_train} | {row.n_test} | '
            f'{row.n_test_genera} | {row.status} | {fmt(row.spearman_rho)} | {fmt(row.pearson_r)} | '
            f'{fmt(row.projection_gain, True)} |')
    markdown += ['', 'Every held-out block uses its own training-frozen pair of axes. Do not pool these coordinates. '
        'Projection gain is relative to the training neural mean projected as y=0, not full 13D prediction.', '',
        'Rank correspondence and amplitude calibration are distinct: block 1 has rho near zero despite positive '
        'projection gain; block 2 has positive rho despite negative projection gain. Error includes the offset '
        'from the training mean, whereas correlation measures ordering/co-variation within the test block.', '',
        'All four source-purged training sets fail the locked minimum of 40 strains and were not fitted. '
        'Ordinary blocks retain shared animals and dates. Source-isolated reproducibility therefore remains untested.', '',
        '## Full-cohort neural weights', '', '| Neuron | Weight | Squared weight | Structure loading |', '|---|---:|---:|---:|']
    for row in neural.itertuples(index=False):
        markdown.append(f'| {row.neuron} | {row.weight:.6f} | {row.squared_weight:.6f} | {row.structure_loading:.6f} |')
    markdown += ['', '## Full-cohort chemical weights', '',
        'All 149 weights and member annotations are in family_weights.csv. The PNG displays the 20 largest absolute '
        'weights for readability; no family is dropped from fitting or scores.', '']
    for row in chemical.head(12).itertuples(index=False):
        markdown.append(f'- {row.annotations}: {row.weight:+.6f} (family `{row.family}`).')
    markdown += ['', '## Interpretation and boundaries', '',
        'PLS-SVD maximizes covariance, not Spearman correlation. Both axes use paired training data. '
        'Weights are linear-contrast coefficients, not independent molecule effects or excitation/inhibition labels. '
        'Structure loading is a descriptive same-score correlation. No new significance tests, components or models were selected.', '',
        'Fixed templates/SNR gating/chemical QC and repeated prior exploration make this conditional internal validation. '
        'All raw amplitudes, zeros, extremes and family coordinates are retained. Figure 4, captions, catalogues, '
        'notebooks, inputs and previous outputs are preserved.', '',
        '[Full scatter](figures/full_cohort_axes.png) · [Weights](figures/weights.png) · '
        '[Held-out scatters](figures/held_out_axes.png) · [Observed responses](figures/observed_responses.png)', '',
        'See PROTOCOL.md, design_manifest.json, validation_design.csv, model_parameters.npz, scores.csv, '
        'metrics.csv, family_weights.csv, neural_weights.csv, direction_stability.csv and execution_evidence/.', '']
    (OUT / 'REPORT.md').write_text('\n'.join(markdown))

    def image(name, caption):
        encoded = base64.b64encode((OUT / 'figures' / f'{name}.png').read_bytes()).decode()
        return f'<figure><img src="data:image/png;base64,{encoded}" alt="{name}"><figcaption>{caption}</figcaption></figure>'

    def html_table(frame):
        return frame.to_html(index=False, border=0, na_rep='—', float_format=lambda v: f'{v:.4f}')

    body = f'''<p class="eyebrow">FIGURE 4 · 独立探索记录 · 2026-10-18</p>
    <h1>化学与原始神经幅度的共同变化轴</h1>
    <p>单成分 PLS-SVD；全部 106 株、149 个 family、13 个原始 signed amplitude。<strong>Figure 4 尚未修改。</strong></p>
    <div class="metrics"><div>全队列 Spearman ρ<strong>{full.spearman_rho:.3f}</strong></div>
    <div>全队列 Pearson r<strong>{full.pearson_r:.3f}</strong></div><div>实际拟合<strong>1 + 4</strong>全队列 + 普通留出</div></div>
    <p><strong>当前观察：</strong>{observed_summary}</p>
    <p>全队列结果是共同学习双轴的训练相关。留出证据须看下方各测试块；不同块不能拼成同一个纵轴。</p>
    <h2>两个轴的定义</h2>
    <p><b>x = (S − μ<sub>S,train</sub>)w</b>：全部 family 的加权化学对比，无量纲。注释 log₂ 浓度按训练均值和样本 SD 标准化后在 family 内平均，不再次标准化 family。</p>
    <p><b>y = (A − μ<sub>A,train</sub>)v</b>：实测原始 amplitude 的共同方向投影，单位 ΔF/F₀。神经元只中心化，不按 SD 缩放或按菌株归一化。w、v 是训练集上协方差最大的单位权重；全部坐标保留。</p>
    {image('full_cohort_axes', '全队列探索性散点：106 个实测点，包含零值和极值。颜色仅标识事先固定的四个属测试块。横轴也使用了训练神经信息。')}
    <h2>留出验证</h2>
    <p>完整属不跨块；分块只用属和株数，且每块至少两个属。每个测试块使用相应训练集固定的均值、SD 和双轴。Spearman 是主要读数；没有汇总 OOF 相关，也没有普通相关 p 值。</p>
    <div class="table">{html_table(table)}</div>
    <p>排序对应与幅度校准需分别理解：Block 1 的 ρ 接近零但投影误差改善，Block 2 的 ρ 为正但投影误差变大。原单位误差包含相对训练均值的偏移，相关则考察测试块内部的对应，不能互相替代。</p>
    <p class="note">去共享动物后，四个训练集只剩 37、19、20、9 株，全部少于锁定的 40 株底线，因此没有拟合。普通留出仍有共享动物与日期，当前不能验证来源隔离后的可重复性。Projection gain 仅针对各块神经投影，相对训练均值 y=0，不是完整 13 维解释率。</p>
    {image('held_out_axes', '四个普通测试块分别显示；每块的权重独立从训练数据学习，测试图之间没有统一的神经方向。')}
    <h2>两侧权重与实际响应</h2>
    {image('weights', '化学侧仅为排版展示绝对值最大的 20 项；完整 149 项均参与拟合，见下方完整表。神经侧展示全部 13 项。正负号表示对投影的贡献方向，不代表因果效应或兴奋／抑制。')}
    <div class="table">{html_table(neural[['neuron', 'weight', 'squared_weight', 'structure_loading']])}</div>
    <p>Squared weight 是单位方向的坐标权重平方，不是解释方差占比；structure loading 是输入与同侧得分的描述性 Pearson 相关。</p>
    {image('observed_responses', '全部 13×106 个实测 amplitude 偏移，按全队列化学得分排序；等宽列表示排序。统一完整范围色标，无行标准化、颜色裁切或预测值替代。顶部显示实际化学得分，右侧为神经权重。')}
    <h2>方向稳定性</h2><div class="table">{html_table(stability)}</div>
    <p>绝对余弦只用于描述方向相似度，不是独立验证或置信区间。化学方向先换回共同 log₂ 注释坐标，神经方向在原幅度坐标比较。没有用全队列方向调整任何测试坐标。</p>
    <details><summary>查看全部 149 个 family 的全队列权重与注释</summary><div class="table">{html_table(chemical[['family', 'annotations', 'weight', 'squared_weight', 'structure_loading']])}</div></details>
    <h2>边界与可复核材料</h2>
    <p>目标是最大协方差，不能保证最大单调相关。固定模板、SNR 筛选、化学 QC 和此前多轮探索使结果属于条件性的内部验证。本轮未搜索其他成分／模型，未删除大响应、零值或 family，未改主图、Notebook 或原始数据。</p>
    <p><a href="PROTOCOL.md">固定协议</a> · <a href="REPORT.md">Markdown 报告</a> · <a href="metrics.csv">相关与误差</a> · <a href="family_weights.csv">全部化学权重</a> · <a href="neural_weights.csv">全部神经权重</a> · <a href="scores.csv">所有坐标</a> · <a href="model_parameters.npz">拟合状态</a> · <a href="validation_design.csv">锁定划分</a> · <a href="verification.json">复核结果</a></p>'''
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Single-component PLS-SVD exploration</title><style>
    :root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f4f5f3;color:#233039;font:16px/1.75 system-ui,-apple-system,"PingFang SC",sans-serif}main{max-width:1120px;margin:auto;padding:48px 32px 80px}h1{font-size:32px;line-height:1.35;margin:8px 0 20px}h2{margin:44px 0 14px;font-size:23px}p{max-width:980px}.eyebrow{letter-spacing:.12em;font-size:12px;color:#61757f}.metrics{display:flex;gap:32px;border-top:1px solid #cbd5d9;border-bottom:1px solid #cbd5d9;padding:22px 0;margin:28px 0}.metrics>div{flex:1;color:#61757f}.metrics strong{display:block;font-size:32px;color:#233039}figure{margin:28px 0}img{display:block;max-width:100%;height:auto;background:white}figcaption{font-size:13px;color:#61757f;margin-top:10px;line-height:1.65}.table{overflow-x:auto;background:#fff;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.5}td,th{text-align:left;border-bottom:1px solid #e2e7e8;padding:9px 11px;vertical-align:top}th{background:#e8eef0}.note{padding:16px 20px;border-left:3px solid #c6753d;background:#faf0e7}a{color:#28617f}details{margin-top:28px}summary{cursor:pointer;font-weight:600}@media(max-width:650px){main{padding:28px 18px}.metrics{gap:16px;flex-wrap:wrap}h1{font-size:26px}}
    </style><main>'''+body+'</main></html>'
    (OUT / 'report.html').write_text(page)


if __name__ == '__main__':
    run_analysis()
    draw_figures()
    build_report()
