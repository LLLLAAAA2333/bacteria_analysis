"""Execute the authorized a/u comparison and complete-coordinate heatmaps.

Run from the repository root with:
    .pixi/envs/default/bin/python poster/scripts/compare_score_amplitude.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.global_score import eligible_inputs, full_data_description, run_validation, summarize_predictions
from poster_analysis.local_states import fit_ols
from poster_analysis.provenance import digest
from poster_analysis.score_amplitude import (
    plot_error_comparison, plot_score_heatmap, projection_data, refit_saved_scores, verify_folds,
)
from poster_analysis.style import apply_style, save_figure

DESTINATION = ROOT / 'poster/data/prepared/global_score_amplitude_20261017'
PROTOCOL = ROOT / 'poster/docs/score_amplitude_protocol_20261017.md'
REPORT = ROOT / 'poster/docs/score_amplitude_results_20261017.md'
FIGURES = {
    'u_original': 'fig04_global_score_with_heatmap',
    'a_same_score': 'fig04_global_score_amplitude_same_score',
    'a_selected': 'fig04_global_amplitude_score_with_heatmap',
}


def write_report(performance, descriptions, members, selection_comparison, checks):
    labels = {'u_original': 'u，原 score', 'a_same_score': 'a，同 score', 'a_selected': 'a，重新选组'}
    conditions = [('leave_one_strain_out', 'strain_equal'),
                  ('leave_one_genus_out', 'strain_equal'), ('leave_one_genus_out', 'genus_equal')]
    selected = performance.query('scope == "all_strains" and neuron == "all13" and model == "score_linear"')
    lines = ['# Chemical score 拟合未单位化神经系数：结果', '',
        '2026-10-17，Asia/Shanghai。按研究者要求执行 a 拟合，并为原 u 与两种 a 拟合增加完整热图。全部 106 株、29 属、13 神经坐标保留。', '',
        'a 是既有 SNR 筛选、未分箱时间模板的有符号系数（ΔF/F₀）；u = a / ||a||₂。未重新筛选或拟合神经模板。', '',
        '## 留出预测', '',
        '下表为总平方误差相对各自训练均值基线的降低比例；正值为改善，负值为更差。不同神经目标的原始 RMSE 不能直接排名，改善比例也不能证明某种表示普遍优越。', '',
        '| 神经目标与选组 | 留一株，株等权 | 留一菌属，株等权 | 留一菌属，属等权 |',
        '|---|---:|---:|---:|']
    for variant, label in labels.items():
        block = selected.loc[selected.variant.eq(variant)]
        values = [float(block.loc[block.scheme.eq(s) & block.weighting.eq(w), 'improvement_over_mean'].iloc[0]) for s, w in conditions]
        lines.append('| ' + label + ' | ' + ' | '.join(f'{v:.2%}' for v in values) + ' |')
    same_genus = pd.read_csv(DESTINATION/'a_same_score/genus_performance.csv').query(
        'scope == "all_strains" and neuron == "all13" and model == "score_linear"')
    selected_genus = pd.read_csv(DESTINATION/'a_selected/genus_performance.csv').query(
        'scope == "all_strains" and neuron == "all13" and model == "score_linear"')
    genus_effects = same_genus.merge(selected_genus,
        on=['scheme', 'scope', 'genus', 'neuron', 'model'], suffixes=('_same', '_selected'), validate='one_to_one')
    genus_effects['mse_difference'] = genus_effects.mse_selected-genus_effects.mse_same
    genus_effects.to_csv(DESTINATION/'a_selection_genus_effects.csv', index=False)
    changed = genus_effects.loc[genus_effects.mse_difference.abs() > 1e-12]
    lines += ['', '**两种 a 拟合之间的差异范围。**以下仅比较同一 a 目标上的预测误差，区分改用 a 与更换化学选组的影响。', '']
    for row in changed.itertuples(index=False):
        lines.append(f'- {row.scheme}，{row.genus}（{int(row.n_strains_same)} 株）：'
            f'同 score 的 MSE 为 {row.mse_same:.6f}，重新选组后为 {row.mse_selected:.6f}。')
    if len(changed) == 1 and changed.iloc[0].scheme == 'leave_one_genus_out':
        lines += ['', '两种 a 拟合的留一株预测相同；跨属汇总的额外收益全部来自上述一折。'
            '因此，重新选组后的较大跨属改善不表示各菌属普遍改善。']
    neuron_errors = performance.query('variant == "a_selected" and scheme == "leave_one_genus_out" '
        'and scope == "all_strains" and weighting == "strain_equal" and neuron != "all13"').pivot(
        index='neuron', columns='model', values='mse')[['training_mean', 'score_linear']]
    total_baseline = neuron_errors.training_mean.sum()
    neuron_errors['baseline_error_fraction'] = neuron_errors.training_mean/total_baseline
    neuron_errors['gain_fraction_of_total_baseline'] = (neuron_errors.training_mean-neuron_errors.score_linear)/total_baseline
    neuron_errors.reset_index().to_csv(DESTINATION/'a_leave_genus_error_contributions.csv', index=False)
    awcon = neuron_errors.loc['AWCON']
    lines += ['', f'**幅度目标的误差权重。**在 a 重新选组、留一菌属、株等权汇总中，'
        f'AWCON 占训练均值基线总平方误差的 {awcon.baseline_error_fraction:.2%}，'
        f'其预测改善贡献了总基线误差的 {awcon.gain_fraction_of_total_baseline:.2%}。'
        '因此，整体改善主要反映大幅度坐标，不能解释为全部 13 个神经元均改善；完整逐神经元结果已保留。']
    lines += ['', '- **同 score 对照**：每折复用原 u 分析仅在该训练折发现的化学组与标准化，再用训练 a 拟合；没有把全数据四项公式固定传入验证。',
        '- **a 重新选组**：每折以 a 的 13 坐标训练总 SSE 选择一个化学组；其余方法与原流程相同。',
        '- 每种情况均为原来的 106 个留一株折和 29 个留一菌属折；每株、每神经元、每种方案恰好预测一次。', '',
        '![Held-out comparison](/Volumes/myssd/phd/bacteria_analysis/bacteria_analysis/poster/figures/supporting/fig04_score_amplitude_validation.png)', '',
        '### 留出 RMSE 与单位', '',
        '| 模型 | 留出方案 | 汇总权重 | 单位 | 均值基线 RMSE | Score RMSE |',
        '|---|---|---|---|---:|---:|']
    for row in selected.itertuples(index=False):
        mean = performance.loc[performance.variant.eq(row.variant) & performance.scheme.eq(row.scheme)
            & performance.scope.eq(row.scope) & performance.weighting.eq(row.weighting)
            & performance.neuron.eq('all13') & performance.model.eq('training_mean'), 'rmse'].iloc[0]
        lines.append(f'| {labels[row.variant]} | {row.scheme} | {row.weighting} | '
                     f'{"unit coefficient" if row.variant == "u_original" else "ΔF/F₀"} | {mean:.6f} | {row.rmse:.6f} |')
    lines += ['', '### 菌属身份之外的对照', '',
        '沿用原方案，只在留一株时训练集仍有同属样本的 90 株上评价。下列数值是菌属截距加 score 相对仅菌属均值的平方误差降低；正值才表示加入 score 有益。', '']
    for variant, label in labels.items():
        row = performance.loc[performance.variant.eq(variant) & performance.scheme.eq('leave_one_strain_out')
            & performance.scope.eq('known_genus') & performance.weighting.eq('strain_equal')
            & performance.neuron.eq('all13') & performance.model.eq('genus_score')].iloc[0]
        lines.append(f'- {label}：{row.improvement_over_genus:.2%}，{int(row.n_strains)} 株。')
    lines += ['', '## 全数据选组与描述性拟合', '',
        '| 模型 | 注释数 | 测量 family 数 | 训练内总 R² |', '|---|---:|---:|---:|']
    for row in descriptions.itertuples(index=False):
        lines.append(f'| {labels[row.variant]} | {int(row.n_annotations)} | {int(row.n_families)} | {row.apparent_score_r2:.2%} |')
    original = members.loc[members.variant.eq('u_original'), 'metabolite'].tolist()
    amplitude = members.loc[members.variant.eq('a_selected'), 'metabolite'].tolist()
    lines += ['', '原 u 与 a 同 score 的完整数据成员：' + '、'.join(original) + '。', '',
        'a 重新选组的完整数据成员：' + '、'.join(amplitude) + '。', '',
        '各成员权重见 full_members.csv；仍为选中组内 family 等权、family 内成员等权。该训练 R² 来自选择后的全数据拟合，不是预测验证。', '']
    if set(original) == set(amplitude):
        lines += ['本次两种 a 拟合的全数据 score、预测线与热图相同；分开保存是为了对应不同的留出选组规则，不能当作两次独立重复验证。', '']
    for scheme, part in selection_comparison.groupby('scheme'):
        lines.append(f'- {scheme}：a 与 u 选中完全相同成员的折数为 {int(part.same_members.sum())}/{len(part)}。')
    for row in selection_comparison.loc[~selection_comparison.same_members].itertuples(index=False):
        lines.append(f'- {row.scheme} / {row.fold_id}：原 u 训练选组为 '
            + '、'.join(json.loads(row.members_json_u)) + '；a 训练选组为 '
            + '、'.join(json.loads(row.members_json_a)) + '。')
    lines += ['', '## 散点与全部 13 神经元热图', '',
        '每张图上方为同一模型的描述性 score–神经投影散点，下方为实际观测的 13×106 系数矩阵。所有菌株均保留，按该模型全数据 score、再按 ID 排序；每列为一株，等宽列表示排序，不表示数值 score 间距。', '',
        '热图不做行 z-score、均值中心化、异常值删除或颜色截断。u 与 a 使用各自单位和完整范围的对称色标，颜色深浅不可跨目标直接比较。正负遵循既有神经模板方向，零值包含 SNR 筛选零，不能一概解释为无生理响应。', '',
        '散点纵轴为 (观测向量 − 全体神经均值) · (斜率向量 / 斜率范数)，线为保存的 13 条 OLS 预测在同方向上的投影。方向用展示样本学习，正拟合斜率由构造决定；留出预测表才提供泛化检查。', '']
    for variant, stem in FIGURES.items():
        path = ROOT / 'poster/figures/supporting' / (stem + '.png')
        lines += [f'### {labels[variant]}', '', f'![{variant}]({path})', '']
    lines += ['## 检查与范围', '',
        f'- a 的两套拟合各 {len(checks)//2} 折，预测从导出化学与神经参数重建，并用独立最小二乘求解核对。',
        f'- 最大预测重建差异 {checks.reconstruction_error.max():.3g}；独立 OLS 最大差异 {checks.independent_ols_error.max():.3g}。',
        '- 4 项新增幅度/投影检查与 7 项既有全局模型检查通过，涵盖测试目标隔离、幅度缩放、独立 OLS、组间隔离和完整热图。',
        '- 所有实际绘图点、预测线及 13×106 热图值均与导出的展示表逐项核对。',
        '- 原 u 预测、原化学与神经源表、现有 Figure 4、Notebook 和输入哈希保持不变。',
        '- 固定全数据神经模板、筛选和既有化学 QC；这是当前菌株队列的内部探索，不能当作外部验证、原始测量端到端验证或因果机制。折间训练集重叠，没有计算朴素折间置信区间。', '',
        f'[执行前方法]({PROTOCOL}) · [完整结果与 manifest]({DESTINATION}) · '
        f'[执行脚本]({Path(__file__).resolve()})', '']
    REPORT.write_text('\n'.join(lines))


def run():
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    stems = [ROOT / 'poster/figures/supporting' / name for name in [*FIGURES.values(), 'fig04_score_amplitude_validation']]
    if DESTINATION.exists() or REPORT.exists() or any(p.with_suffix('.png').exists() for p in stems):
        raise FileExistsError('Preserve existing amplitude exploration; choose an explicit new destination')
    previous = ROOT / 'poster/data/prepared/global_score_20261012'
    old_manifest = json.loads((previous / 'manifest.json').read_text())
    chemistry = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    sources = dict(log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv', coefficients=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv')
    for path in sources.values():
        assert digest(path) == old_manifest['input_sha256'][str(path.relative_to(ROOT))], path
    prior_names = ['selections', 'chemical_parameters', 'predictions', 'performance', 'full_scores',
                   'full_neural_parameters', 'full_chemical_parameters', 'full_members', 'full_description']
    old = {}
    for name in prior_names:
        path = previous / f'{name}.csv'
        assert digest(path) == old_manifest['output_sha256'][str(path.relative_to(ROOT))], path
        old[name] = pd.read_csv(path)
    protected = [*sources.values(), previous/'manifest.json', *[previous/f'{n}.csv' for n in prior_names],
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        *[ROOT/f'poster/figures/main/fig04_global_score_interpretation.{fmt}' for fmt in ['png','svg','pdf']]]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    raw_x = pd.read_csv(sources['log2'], index_col='strain')
    metadata = pd.read_csv(sources['metadata'], index_col='metabolite')
    raw_context = pd.read_csv(sources['context'], index_col='strain')
    coefficients = pd.read_csv(sources['coefficients'], index_col='strain').loc[:, NEURONS]
    x, unit, context, audit = eligible_inputs(raw_x, coefficients, raw_context)
    amplitude = coefficients.loc[x.index, NEURONS].copy()
    assert len(x) == 106 and x.shape[1] == 162 and context.genus.nunique() == 29
    for scheme, part in old['predictions'].groupby('scheme'):
        observed = part.pivot(index='strain', columns='neuron', values='observed').loc[x.index, NEURONS]
        np.testing.assert_allclose(observed, unit, atol=1e-12)
    recomputed, _ = summarize_predictions(old['predictions'])
    keys = ['scheme', 'scope', 'weighting', 'neuron', 'model']
    parity = recomputed.merge(old['performance'], on=keys, suffixes=('', '_old'), validate='one_to_one')
    np.testing.assert_allclose(parity.rmse, parity.rmse_old, atol=1e-12)
    print('106 strains, 29 genera; saved u results and source hashes verified.', flush=True)
    same = refit_saved_scores(x, amplitude, context, old['selections'], old['chemical_parameters'])
    print('a on the original fold-specific scores fitted.', flush=True)
    selected_a = run_validation(x, metadata, amplitude, context, progress=lambda s: print(s, flush=True))
    key = ['scheme', 'fold_id', 'strain', 'neuron']
    matched = same['predictions'].merge(old['predictions'], on=key, suffixes=('', '_u'), validate='one_to_one')
    np.testing.assert_allclose(matched.chemical_score, matched.chemical_score_u, atol=1e-12)
    for name in ['scheme', 'fold_id', 'train_ids_json', 'test_ids_json']:
        pd.testing.assert_series_equal(selected_a['selections'][name], old['selections'][name], check_names=False)
    checks = pd.concat([verify_folds(result, x, amplitude, context).assign(variant=label)
                        for label, result in [('a_same_score', same), ('a_selected', selected_a)]], ignore_index=True)
    performance = pd.concat([old['performance'].assign(variant='u_original'),
        same['performance'].assign(variant='a_same_score'), selected_a['performance'].assign(variant='a_selected')], ignore_index=True)
    chosen, a_scores, decomposition, a_description = full_data_description(x, metadata, amplitude, context)
    u_scores = old['full_scores'].set_index('strain')
    u_model = old['full_neural_parameters'].set_index('neuron')
    cp = old['full_chemical_parameters'].dropna(subset=['weight']).set_index('annotation')
    np.testing.assert_allclose(((x[cp.index]-cp['mean'])/cp.sd)@cp.weight, u_scores.loc[x.index, 'chemical_score'], atol=1e-12)
    same_model = fit_ols(u_scores.loc[x.index, 'chemical_score'], amplitude)
    same_r2 = 1 - same_model.sse_model.sum() / same_model.sse_mean.sum()
    descriptions = pd.concat([old['full_description'].assign(variant='u_original'),
        old['full_description'][['n_strains', 'n_genera', 'n_annotations', 'n_families']].assign(
            apparent_score_r2=same_r2, variant='a_same_score'), a_description.assign(variant='a_selected')], ignore_index=True)
    a_members = chosen['axes']['module_members'][chosen['state_id']]
    a_weights = chosen['axes']['score_weights'][chosen['state_id']]
    members = metadata.loc[a_members].copy()
    members['weight'] = a_weights
    members = pd.concat([old['full_members'].assign(variant='u_original'),
        old['full_members'].assign(variant='a_same_score'), members.reset_index().assign(variant='a_selected')], ignore_index=True)
    selection_comparison = selected_a['selections'].merge(old['selections'], on=['scheme', 'fold_id'],
        suffixes=('_a', '_u'), validate='one_to_one')
    selection_comparison['same_members'] = [set(json.loads(a)) == set(json.loads(u))
        for a, u in zip(selection_comparison.members_json_a, selection_comparison.members_json_u)]
    selection_comparison = selection_comparison[['scheme', 'fold_id', 'n_annotations_a', 'n_annotations_u',
        'n_families_a', 'n_families_u', 'members_json_a', 'members_json_u', 'same_members']]
    DESTINATION.mkdir(parents=True)
    for label, result in [('a_same_score', same), ('a_selected', selected_a)]:
        folder = DESTINATION / label
        folder.mkdir()
        for name, table in result.items():
            table.to_csv(folder / f'{name}.csv', index=False)
    for name, table in dict(performance=performance, full_fit_summary=descriptions, full_members=members,
        selection_comparison=selection_comparison, verification=checks, eligibility=audit,
        a_full_candidates=chosen['candidates'], a_within_between_decomposition=decomposition).items():
        table.to_csv(DESTINATION / f'{name}.csv', index=False)
    axes = chosen['axes']
    pd.DataFrame(dict(annotation=x.columns, mean=axes['means'], sd=axes['scales'],
        weight=a_weights.reindex(x.columns))).reset_index(drop=True).to_csv(DESTINATION/'a_full_chemical_parameters.csv', index=False)
    targets = [('u_original', u_scores, unit, u_model, 'Global chemical score'),
        ('a_same_score', u_scores, amplitude, same_model, 'Original global chemical score'),
        ('a_selected', a_scores, amplitude, chosen['model'], 'Amplitude-selected chemical score')]
    exports, display_checks, captions = [], [], {}
    with plt.rc_context():
        apply_style()
        for label, scores, observed, model, score_label in targets:
            frame, direction = projection_data(scores, observed, model)
            frame.to_csv(DESTINATION / f'display_{label}.csv', index=False)
            direction.to_csv(DESTINATION / f'full_neural_parameters_{label}.csv', index=False)
            target = 'u' if label == 'u_original' else 'a'
            fig, scatter, heat, artist = plot_score_heatmap(frame, target, score_label)
            np.testing.assert_allclose(scatter.collections[0].get_offsets(), frame[['chemical_score', 'observed_projection']], atol=0, rtol=0)
            np.testing.assert_allclose(scatter.lines[0].get_xdata(), frame.chemical_score, atol=0, rtol=0)
            np.testing.assert_allclose(scatter.lines[0].get_ydata(), frame.fitted_projection, atol=0, rtol=0)
            matrix = frame[[f'observed_{n}' for n in NEURONS]].to_numpy().T
            np.testing.assert_allclose(artist.get_array(), matrix, atol=0, rtol=0)
            assert artist.get_clim()[0] <= matrix.min() and artist.get_clim()[1] >= matrix.max()
            exports += save_figure(fig, ROOT/'poster/figures/supporting'/FIGURES[label])
            plt.close(fig)
            display_checks.append(dict(variant=label, n_strains=len(frame), n_neurons=len(NEURONS),
                n_heatmap_values=int(matrix.size), minimum=float(matrix.min()), maximum=float(matrix.max()),
                symmetric_color_limit=artist.get_clim()[1], exact_artist_parity=True))
            captions[label] = ('All 106 strains. A, observed centered neural vectors projected onto the unit fitted '
                '13-neuron slope direction; line projects full-data OLS predictions. The learned positive slope is '
                'descriptive, not held-out validation. B, all observed 13-neuron coefficients, fixed neuron order, '
                'columns sorted by the corresponding full-data score and strain ID. Equal-width columns denote '
                'rank, not score spacing. No neuron z-scoring, centering or color clipping. Zeros include gated '
                'responses; signs follow the existing templates. ' +
                ('Unit coefficients are dimensionless.' if target == 'u' else 'Signed amplitude coefficients retain delta F/F0 units.'))
        fig = plot_error_comparison(performance)
        exports += save_figure(fig, ROOT/'poster/figures/supporting/fig04_score_amplitude_validation')
        plt.close(fig)
    pd.DataFrame(display_checks).to_csv(DESTINATION/'display_verification.csv', index=False)
    (DESTINATION/'figure_captions.json').write_text(json.dumps(captions, indent=2)+'\n')
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    write_report(performance, descriptions, members, selection_comparison, checks)
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/score_amplitude.py',
        ROOT/'poster/src/poster_analysis/global_score.py', ROOT/'poster/src/poster_analysis/local_states.py',
        ROOT/'poster/src/poster_analysis/chemical_axes.py', ROOT/'poster/src/poster_analysis/style.py',
        ROOT/'tests/poster/test_score_amplitude.py', PROTOCOL]
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, n_strains=len(x), n_genera=context.genus.nunique(), n_neurons=len(NEURONS),
        n_folds_per_variant=len(old['selections']), source_hashes_verified=True, sources_unchanged=True,
        target_a='Existing SNR-gated signed RMS-one temporal-template coefficients in delta F/F0; not normalized',
        target_u='a divided by the per-strain L2 norm',
        variants=dict(u_original='Saved original unit-target results',
            a_same_score='Refit a on each original training-fold chemical score',
            a_selected='Relearn chemical groups and select by training 13-coordinate a SSE'),
        chemistry_parameters=axes['parameters'], hyperparameter_search=False, neural_refit=False,
        heatmap='All 13 x 106 observed coefficients, score-sorted, uncentered, no row z-score or clipping',
        limitations='Different prediction targets; fixed global neural representation and chemical QC; internal exploratory validation',
        max_prediction_reconstruction_error=float(checks.reconstruction_error.max()),
        max_independent_ols_error=float(checks.independent_ols_error.max()),
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.rglob('*.csv'),
            DESTINATION/'figure_captions.json', REPORT, *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(descriptions[['variant', 'n_annotations', 'n_families', 'apparent_score_r2']].to_string(index=False), flush=True)
    print(performance.query('scope == "all_strains" and neuron == "all13" and model == "score_linear"')
        [['variant', 'scheme', 'weighting', 'rmse', 'improvement_over_mean']].to_string(index=False), flush=True)
    print(f'Saved {REPORT}', flush=True)


if __name__ == '__main__':
    run()
