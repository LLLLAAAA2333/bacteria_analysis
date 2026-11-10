"""Compare row-unit responses with saved raw-amplitude PLS-SVD results.

Run with the existing project Python. Five unit-target PLS fits only; the raw
models are reused. A frozen-raw-axis unit projection is a separate control.
No notebook or Figure 4 output is modified.
"""
from datetime import datetime, timezone
from pathlib import Path
import base64
import json
import shutil
import sys
from textwrap import shorten

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from explore_chemical_neural_plssvd import digest, save_state, weight_tables, COLORS
from poster_analysis import chemical_neural_plssvd as shared
from poster_analysis.chemical_neural_unit_comparison import (
    frozen_raw_axes_with_unit_target, state_from_arrays, unit_response)
from poster_analysis.constants import NEURONS

BASE = ROOT / 'analysis/explorations/chemical_neural_plssvd_20261018'
OUT = ROOT / 'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
VARIANTS = ['raw_amplitude', 'unit_refit', 'unit_fixed_raw_axes']
LABELS = ['Raw amplitude', 'Unit response — refit axes', 'Unit response — raw axes']


def run_comparison():
    if (OUT / 'analysis_complete.json').exists() or (OUT / 'model_parameters.npz').exists():
        raise FileExistsError('Saved comparison exists; rebuild plots/report without fitting again')
    protected = json.loads((OUT / 'protected_files_before.json').read_text())
    assert all(digest(ROOT / p) == h for p, h in protected.items())
    reuse = json.loads((OUT / 'design_reuse.json').read_text())
    assert digest(OUT / 'PROTOCOL.md') == reuse['new_protocol_sha256']
    for name, expected in reuse['design_files_sha256'].items():
        assert digest(OUT / name) == expected == digest(BASE / name)
    for name in ['input_log2_chemistry.csv', 'raw_amplitudes.csv', 'feature_metadata.csv',
                 'cohort.csv', 'source_membership.csv']:
        shutil.copy2(BASE / name, OUT / name)
    log2 = pd.read_csv(OUT / 'input_log2_chemistry.csv', index_col='strain')
    amplitude = pd.read_csv(OUT / 'raw_amplitudes.csv', index_col='strain')
    metadata = pd.read_csv(OUT / 'feature_metadata.csv', index_col='annotation')
    cohort = pd.read_csv(OUT / 'cohort.csv', index_col='strain')
    unit, norms = unit_response(amplitude)
    unit.to_csv(OUT / 'unit_responses.csv')
    norms.to_csv(OUT / 'amplitude_norms.csv')
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1., atol=1e-14)
    assert unit.eq(0).equals(amplitude.eq(0))
    design = pd.read_csv(OUT / 'validation_design.csv')
    metrics = [pd.read_csv(BASE / 'metrics.csv').assign(variant=VARIANTS[0])]
    scores = [pd.read_csv(BASE / 'scores.csv').assign(variant=VARIANTS[0])]
    chemical = [pd.read_csv(BASE / 'family_weights.csv').assign(variant=VARIANTS[0])]
    neural = [pd.read_csv(BASE / 'neural_weights.csv').assign(variant=VARIANTS[0])]
    states, arrays, comparisons = {}, {}, []
    fit_specs = [('full_cohort', 'full_cohort', 0, log2.index.tolist(), [])]
    for row in design.loc[design.status.eq('eligible')].itertuples(index=False):
        fit_specs.append((f'{row.scheme}_block_{row.block}', row.scheme, int(row.block),
                          json.loads(row.train_ids_json), json.loads(row.test_ids_json)))
    with np.load(BASE / 'model_parameters.npz', allow_pickle=False) as old, threadpool_limits(limits=1):
        for name in ['annotation_names', 'family_names', 'neuron_names']:
            arrays[name] = old[name]
        for fit_id, scheme, block, train, test in fit_specs:
            raw = state_from_arrays(old, metadata, fit_id)
            new = shared.fit_axes(log2.loc[train], unit.loc[train], metadata)
            np.testing.assert_allclose(new['chemical_parameters']['mean'], raw['chemical_parameters']['mean'], atol=1e-12)
            np.testing.assert_allclose(new['chemical_parameters'].sd, raw['chemical_parameters'].sd, atol=1e-12)
            control = frozen_raw_axes_with_unit_target(log2.loc[train], unit.loc[train], raw)
            raw_train = shared.project_axes(log2.loc[train], amplitude.loc[train], raw)
            new_train = shared.project_axes(log2.loc[train], unit.loc[train], new)
            comparisons.append(dict(fit_id=fit_id, **shared.direction_similarity(new, raw),
                training_chemical_score_r=shared.correlation(new_train.x, raw_train.x)))
            for variant, state in [('unit_refit', new), ('unit_fixed_raw_axes', control)]:
                states[variant+'__'+fit_id] = state
                save_state(arrays, variant+'__'+fit_id, state)
                c, n = weight_tables(state, log2.loc[train], unit.loc[train], metadata, fit_id)
                chemical.append(c.assign(variant=variant))
                neural.append(n.assign(variant=variant))
                for scope, ids in [('full_cohort' if block == 0 else 'training', train), ('held_out', test)]:
                    if not ids:
                        continue
                    points = shared.project_axes(log2.loc[ids], unit.loc[ids], state)
                    if variant == 'unit_fixed_raw_axes':
                        raw_points = shared.project_axes(log2.loc[ids], amplitude.loc[ids], raw)
                        np.testing.assert_array_equal(points.x, raw_points.x)
                    measured = shared.projection_metrics(points)
                    common = dict(fit_id=fit_id, scheme=scheme, block=block, scope=scope, variant=variant)
                    metrics.append(pd.DataFrame([{**common, **measured}]))
                    scores.append(points.rename_axis('strain').reset_index().assign(**common,
                        genus=cohort.loc[ids].genus.to_numpy()))
                    if scope != 'training':
                        print(f'{variant}, {fit_id}, {scope}: rho={measured["spearman_rho"]:.6f}, '
                              f'r={measured["pearson_r"]:.6f}', flush=True)
    np.savez_compressed(OUT / 'model_parameters.npz', **arrays)
    metric = pd.concat(metrics, ignore_index=True)
    metric.to_csv(OUT / 'metrics.csv', index=False)
    pd.concat(scores, ignore_index=True).to_csv(OUT / 'scores.csv', index=False)
    pd.concat(chemical, ignore_index=True).to_csv(OUT / 'family_weights.csv', index=False)
    pd.concat(neural, ignore_index=True).to_csv(OUT / 'neural_weights.csv', index=False)
    pd.DataFrame(comparisons).to_csv(OUT / 'raw_unit_axis_comparison.csv', index=False)
    stable = pd.read_csv(BASE / 'direction_stability.csv').assign(variant=VARIANTS[0])
    unit_stability = pd.DataFrame([dict(fit_id=fit_id.split('__', 1)[1], variant='unit_refit',
        **shared.direction_similarity(state, states['unit_refit__full_cohort']))
        for fit_id, state in states.items() if fit_id.startswith('unit_refit__')])
    pd.concat([stable, unit_stability], ignore_index=True).to_csv(OUT / 'direction_stability.csv', index=False)
    comparison = metric.loc[metric.scope.isin(['full_cohort', 'held_out'])].pivot(
        index=['scope', 'block', 'n'], columns='variant', values=['spearman_rho', 'pearson_r'])
    comparison.columns = [f'{variant}__{measure}' for measure, variant in comparison.columns]
    comparison.reset_index().sort_values('block').to_csv(OUT / 'comparison.csv', index=False)
    completion = dict(completed_at_utc=datetime.now(timezone.utc).isoformat(),
        authorization='纵轴用unit response的结果可以对比一下吗',
        method='PLSSVD(n_components=1, scale=False)',
        unit_definition='u_i = a_i / ||a_i||_2 before training centering',
        new_plssvd_fits=5, raw_fits_reused=5, fixed_axis_projection_controls=5,
        source_isolated_fits=0, design_reused=True, all_149_families_retained=True,
        all_106_strains_and_13_neurons_retained=True, n_zero_coordinates=int(unit.eq(0).sum().sum()),
        minimum_original_norm=float(norms.min()), maximum_original_norm=float(norms.max()),
        figure4_changed=False, previous_raw_exploration_changed=False,
        source_manifest_sha256=digest(BASE / 'manifest.json'),
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__),
            ROOT / 'poster/src/poster_analysis/chemical_neural_unit_comparison.py',
            ROOT / 'poster/src/poster_analysis/chemical_neural_plssvd.py']})
    (OUT / 'analysis_complete.json').write_text(json.dumps(completion, ensure_ascii=False, indent=2)+'\n')


def draw_figures():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    (OUT / 'figures').mkdir(exist_ok=True)
    scores = pd.read_csv(OUT / 'scores.csv')
    assignment = pd.read_csv(OUT / 'block_assignments.csv', index_col='strain')
    checks = []

    def scatter(ax, frame, name):
        color = [COLORS[int(k)-1] for k in assignment.loc[frame.strain].block]
        points = ax.scatter(frame.x, frame.y, c=color, s=25, alpha=.8,
                            edgecolors='white', linewidths=.3)
        ax.axhline(0., color='#c8ced1', lw=.6, zorder=0)
        ax.axvline(0., color='#c8ced1', lw=.6, zorder=0)
        ax.margins(.08)
        plotted = np.asarray(points.get_offsets())
        np.testing.assert_array_equal(plotted, frame[['x', 'y']].to_numpy())
        xl, yl = ax.get_xlim(), ax.get_ylim()
        assert np.all((plotted[:, 0] > xl[0]) & (plotted[:, 0] < xl[1]))
        assert np.all((plotted[:, 1] > yl[0]) & (plotted[:, 1] < yl[1]))
        checks.append(dict(panel=name, n_points=len(frame), all_visible=True))

    def save(fig, name):
        for ext in ['png', 'svg']:
            fig.savefig(OUT / 'figures' / f'{name}.{ext}', dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15., 4.9), layout='constrained')
    for ax, variant, title in zip(axes, VARIANTS, LABELS):
        frame = scores.loc[scores.variant.eq(variant) & scores.scope.eq('full_cohort')]
        scatter(ax, frame, variant+'_full_cohort')
        ax.set(title=title, xlabel='Chemical contrast score',
               ylabel='Neural projection (ΔF/F₀)' if variant == VARIANTS[0] else 'Unit-response projection')
    save(fig, 'full_cohort_comparison')
    fig, axes = plt.subplots(4, 3, figsize=(14., 13.5), layout='constrained')
    for k in range(1, 5):
        for j, variant in enumerate(VARIANTS):
            ax = axes[k-1, j]
            held = scores.loc[scores.variant.eq(variant) & scores.scope.eq('held_out') & scores.block.eq(k)]
            scatter(ax, held, f'{variant}_block_{k}')
            ax.set_ylabel(f'Block {k}\n'+('Projection (ΔF/F₀)' if j == 0 else 'Unit projection'))
            if k == 1:
                ax.set_title(LABELS[j])
    fig.supxlabel('Chemical contrast score', fontsize=12)
    save(fig, 'held_out_comparison')

    chemical = pd.read_csv(OUT / 'family_weights.csv').query('fit_id == "full_cohort"')
    neural = pd.read_csv(OUT / 'neural_weights.csv').query('fit_id == "full_cohort"')
    chem = chemical.pivot(index='family', columns='variant', values='weight')
    selected = chem[VARIANTS[:2]].abs().max(axis=1).nlargest(20).index
    selected = chem.loc[selected].sort_values('unit_refit').index
    members = chemical.drop_duplicates('family').set_index('family').member_annotations_json
    labels = [shorten(' / '.join(json.loads(members[f])), width=45, placeholder='…') for f in selected]
    neu = neural.pivot(index='neuron', columns='variant', values='weight').loc[NEURONS[::-1]]
    fig, axes = plt.subplots(1, 2, figsize=(13., 7.8), gridspec_kw={'width_ratios': [1.6, 1]}, layout='constrained')
    for j, (variant, color, label) in enumerate(zip(VARIANTS[:2], ['#8a949b', '#397fa5'], ['Raw amplitude', 'Unit response'])):
        axes[0].barh(np.arange(20)+(j-.5)*.34, chem.loc[selected, variant], height=.31, color=color, label=label)
        axes[1].barh(np.arange(13)+(j-.5)*.34, neu[variant], height=.31, color=color, label=label)
    for ax in axes:
        ax.axvline(0., lw=.7, color='#8b969d')
        ax.set_xlabel('Projection weight')
    axes[0].set(yticks=np.arange(20), yticklabels=labels, title='Chemical weights — 20 largest across either fit')
    axes[1].set(yticks=np.arange(13), yticklabels=NEURONS[::-1], title='Neural weights — all 13 neurons')
    axes[0].tick_params(axis='y', labelsize=8)
    axes[1].legend(frameon=False, fontsize=9)
    save(fig, 'weight_comparison')
    pd.DataFrame(checks).to_csv(OUT / 'figure_checks.csv', index=False)


def build_report():
    comparison = pd.read_csv(OUT / 'comparison.csv')
    weights = pd.read_csv(OUT / 'neural_weights.csv').query('fit_id == "full_cohort"')
    chemical = pd.read_csv(OUT / 'family_weights.csv').query('fit_id == "full_cohort"')
    axis = pd.read_csv(OUT / 'raw_unit_axis_comparison.csv')
    stability = pd.read_csv(OUT / 'direction_stability.csv')
    table = comparison[['scope', 'block', 'n']].copy()
    for variant, label in zip(VARIANTS, LABELS):
        table[label+' (ρ / r)'] = [f'{rho:.3f} / {r:.3f}' for rho, r in zip(
            comparison[variant+'__spearman_rho'], comparison[variant+'__pearson_r'])]
    held = comparison.loc[comparison.scope.eq('held_out')]
    n_higher = int((held.unit_refit__spearman_rho > held.raw_amplitude__spearman_rho).sum())
    full = comparison.loc[comparison.scope.eq('full_cohort')].iloc[0]
    summary = (f'全队列训练 Spearman ρ：raw {full.raw_amplitude__spearman_rho:.3f}；'
        f'unit 重学双轴 {full.unit_refit__spearman_rho:.3f}；固定原双轴后换 unit {full.unit_fixed_raw_axes__spearman_rho:.3f}。'
        f'四个普通留出块中，unit 重学版的 ρ 高于 raw 的为 {n_higher} 个。逐块结果如下，不计算合并 OOF 相关。')
    neural_table = weights.pivot(index='neuron', columns='variant', values='weight').loc[NEURONS, VARIANTS[:2]].reset_index()
    chem = chemical.pivot(index='family', columns='variant', values='weight').loc[:, VARIANTS[:2]]
    member = chemical.drop_duplicates('family').set_index('family').member_annotations_json
    chem.insert(0, 'annotations', member.map(lambda s: ' / '.join(json.loads(s))))
    chem = chem.iloc[np.argsort(-chem[VARIANTS[:2]].abs().max(axis=1).to_numpy(), kind='stable')].reset_index()
    md = ['# Raw amplitude versus unit-response PLS-SVD', '', summary, '',
          'u_i = a_i / ||a_i||_2 before centering; all 106 strains, 149 families and 13 coordinates retained.', '',
          '| Scope | Block | n | Raw ρ / r | Unit refit ρ / r | Unit, fixed raw axes ρ / r |',
          '|---|---:|---:|---:|---:|---:|']
    for row in table.itertuples(index=False, name=None):
        md.append('| '+' | '.join(str(v) for v in row)+' |')
    md += ['', 'Raw results are reused, not refitted. Unit refit learns BOTH axes on training U. '
        'The frozen-axis control keeps old chemistry, w and v exactly; only the neural input, training unit mean '
        'and scalar calibration change. Full-cohort metrics are training descriptions.', '',
        'All four animal-purged folds remain infeasible: training sizes 37/19/20/9 < 40. Ordinary folds '
        'retain shared animals/dates. No source-isolated generalization claim.', '',
        'Unit y is dimensionless relative response configuration; raw y has ΔF/F0 units and retains strength. '
        'Correlation can be compared descriptively, while RMSE across these units cannot be compared directly. '
        'Projection gains also use each reading’s own target and baseline, not a common raw 13D endpoint.', '',
        '## Neural weights', '', neural_table.to_csv(index=False),
        'All chemical weights, structure loadings, centers, scales and scalar coordinates are exported. '
        'No component/model/feature search or Figure 4 change.', '',
        '[Full comparison](figures/full_cohort_comparison.png) · [Held-out comparison](figures/held_out_comparison.png) · '
        '[Weights](figures/weight_comparison.png)', '']
    (OUT / 'REPORT.md').write_text('\n'.join(md))

    def image(name, caption):
        data = base64.b64encode((OUT / 'figures' / f'{name}.png').read_bytes()).decode()
        return f'<figure><img src="data:image/png;base64,{data}" alt="{name}"><figcaption>{caption}</figcaption></figure>'
    def html_table(frame):
        frame = frame.rename_axis(None, axis=1)
        return '<div class="table">'+frame.to_html(index=False, border=0, float_format=lambda v: f'{v:.5g}')+'</div>'
    body = f'''<p class="eyebrow">FIGURE 4 · UNIT RESPONSE 对比 · 2026-10-18</p><h1>保留响应幅度，还是比较相对响应配置？</h1>
    <p>同一批 106 株、149 个 family、13 个神经元；同一个成分数与留出划分。<strong>Figure 4 和上一轮 raw 结果均未修改。</strong></p>
    <p class="note">{summary}</p><h2>三种读数</h2>
    <p><b>Raw：</b>x=(S−μ<sub>S,T</sub>)w<sub>a</sub>，y=(A−μ<sub>A,T</sub>)v<sub>a</sub>，复用上一轮结果。</p>
    <p><b>Unit 重学：</b>先按每株原始 a 计算 u=a/‖a‖₂，再拟合一成分 PLS-SVD；x=(S−μ<sub>S,T</sub>)w<sub>u</sub>，y=(U−μ<sub>U,T</sub>)v<sub>u</sub>。两侧权重都会重新学习。</p>
    <p><b>Unit 固定原轴：</b>沿用 w<sub>a</sub>、v<sub>a</sub>，x 与 raw 完全相同，y=(U−μ<sub>U,T</sub>)v<sub>a</sub>。这个投影对照单独呈现归一化的影响，没有新拟合 PLS 方向。</p>
    <p>归一化在减训练均值之前进行，没有行删除、神经元 SD 缩放或 epsilon。106 个向量均可定义 unit response，454 个零坐标全部保留。Unit 纵轴无量纲，表示相对配置；raw 纵轴保留 ΔF/F₀ 幅度。</p>
    <h2>相关性：训练描述与逐块留出</h2>{html_table(table)}
    <p>表内为 Spearman ρ / Pearson r。全队列行是训练描述；各留出块独立冻结训练变换与权重，不能拼接为统一 OOF 纵轴。普通留出仍有共享来源。动物清理后的训练集分别为 37、19、20、9 株，均低于沿用的 40 株底线，未拟合隔离版。</p>
    {image('full_cohort_comparison', '三张图都保留全部 106 点；颜色沿用同一套事先固定的测试块。不同单位／投影使用各自完整数值范围。第三张与第一张横坐标相同；第二张的化学轴也重新学习。')}
    {image('held_out_comparison', '每行一个测试块，每列一种读数，保留全部测试点。图间坐标定义与范围可能不同；逐块相关见表。')}
    <h2>两侧权重</h2>{image('weight_comparison', '灰色为 raw，蓝色为 unit 重学。化学标签仅显示两种拟合中最大绝对权重排名靠前的 20 个 family，完整 149 项均参与模型。神经侧为全部 13 项。固定原轴对照的 w/v 与 raw 完全相同。')}
    {html_table(neural_table)}<p>系数正负由化学权重的固定符号规则决定，不直接表示因果效应或兴奋／抑制。单位化原始响应会改变各菌株在共同变化中的相对影响。</p>
    <h2>轴变化与稳定性</h2>{html_table(axis)}{html_table(stability)}
    <p>Raw/unit 对照的绝对余弦与训练化学得分相关仅描述轴的变化；跨折稳定性也只是描述量。化学方向换回共同 log₂ 注释坐标再比较。没有根据测试相关翻转坐标。</p>
    <details><summary>全部 149 个 family 的 raw / unit 权重</summary>{html_table(chem)}</details>
    <h2>解释范围与复核</h2><p>Unit 若有更清楚的对应，支持的是相对神经响应配置与化学对比的关系。各表示的 RMSE 单位不同，不能直接比较；投影误差收益也使用各自目标和训练均值基线。固定模板、SNR 筛选、化学 QC 与多轮探索的限制继续适用。</p>
    <p><a href="PROTOCOL.md">固定协议</a> · <a href="comparison.csv">相关对比</a> · <a href="metrics.csv">完整指标</a> · <a href="family_weights.csv">完整化学权重</a> · <a href="neural_weights.csv">完整神经权重</a> · <a href="scores.csv">逐株坐标</a> · <a href="model_parameters.npz">拟合状态</a> · <a href="verification.json">复核结果</a></p>'''
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PLS-SVD: raw versus unit response</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f4f5f3;color:#233039;font:16px/1.75 system-ui,-apple-system,"PingFang SC",sans-serif}main{max-width:1200px;margin:auto;padding:42px 30px 80px}h1{font-size:31px;line-height:1.4}h2{margin:38px 0 12px;font-size:23px}.eyebrow{font-size:12px;letter-spacing:.12em;color:#61757f}.note{border-left:3px solid #397fa5;background:#e8f0f3;padding:18px 22px}.table{overflow-x:auto;background:white;margin:20px 0}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;border-bottom:1px solid #e1e7e8;padding:9px 10px;vertical-align:top}th{background:#e8eef0}img{display:block;max-width:100%;height:auto;background:white}figure{margin:28px 0}figcaption{font-size:13px;color:#61757f;line-height:1.7;margin-top:10px}summary{cursor:pointer;font-weight:600}a{color:#28617f}@media(max-width:650px){main{padding:24px 16px}h1{font-size:25px}}
    </style><main>'''+body+'</main></html>'
    (OUT / 'report.html').write_text(page)


if __name__ == '__main__':
    run_comparison()
    draw_figures()
    build_report()
