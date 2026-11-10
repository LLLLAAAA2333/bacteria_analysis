"""Run the requested chemical-only all-QC score fits for a and u.

    .pixi/envs/default/bin/python poster/scripts/fit_independent_global_score.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.global_score import eligible_inputs
from poster_analysis.independent_global_score import (
    chemical_validation_folds, fit_global_score, plot_prediction_comparison,
)
from poster_analysis.local_states import fit_ols
from poster_analysis.provenance import digest
from poster_analysis.score_amplitude import (
    plot_score_heatmap, projection_data, refit_saved_scores, verify_folds,
)
from poster_analysis.style import apply_style, save_figure

DESTINATION = ROOT/'poster/data/prepared/independent_global_score_20261017'
PROTOCOL = ROOT/'poster/docs/independent_global_score_protocol_20261017.md'
REPORT = ROOT/'poster/docs/independent_global_score_results_20261017.md'
FIGURE_ROOT = ROOT/'poster/figures/supporting'


def write_report(performance, full_summary, checks, score):
    main = performance.query('scope == "all_strains" and neuron == "all13" and model == "score_linear"')
    labels = {'a': 'a：保留模板系数幅度', 'u': 'u：单位神经向量'}
    conditions = [('leave_one_strain_out', 'strain_equal'),
                  ('leave_one_genus_out', 'strain_equal'), ('leave_one_genus_out', 'genus_equal')]
    lines = ['# 独立于神经数据的全 QC 化学 global score：a 与 u', '',
        '2026-10-17，Asia/Shanghai。依据研究者指定的化学定义直接执行。全部 106 株、162 个 QC 合格注释、149 个测量 family 参与。', '',
        '## Score 的确切定义', '',
        '输入仍为 log₂(c / 1 ng/mL)。对每个分子按化学训练集均值与样本 SD（ddof=1）标准化，在各 family 内平均，再对全部 149 个 family 等权平均。', '',
        r'\[s_i=\frac{1}{149}\sum_f\frac{1}{n_f}\sum_{m\in f}\frac{\log_2 c_{im}-\mu_m}{\sigma_m}.\]', '',
        '所有 162 个注释的权重均为正，每个 family 的权重和为 1/149。没有神经监督选组、候选组、聚类、PCA 或预测导向调权；a 与 u 使用完全相同的 score。最终 score 不再除以自身 SD。', '',
        f'全队列 score 范围为 {score.min():.4f} 至 {score.max():.4f}，样本 SD 为 {score.std(ddof=1):.4f}；一单位 score 不等于该 score 的一 SD。', '',
        '完整数据图使用全队列化学标准化参数；留出验证仅用该折训练株估计化学均值和 SD，测试株应用训练参数。全部 135 个训练折均无零方差分子，因此没有删减分子或尺度回退。', '',
        '## 留出预测比较', '',
        '下表是全部 13 坐标的总平方误差相对各自训练均值基线的降低。正数表示优于均值，负数表示比均值更差；不是 RMSE 的降低比例。a 与 u 是不同目标，原始 RMSE 单位不同。', '',
        '| 目标 | 留一株，株等权 | 留一菌属，株等权 | 留一菌属，属等权 |',
        '|---|---:|---:|---:|']
    for target, label in labels.items():
        block = main.loc[main.target.eq(target)]
        values = [float(block.loc[block.scheme.eq(s) & block.weighting.eq(w), 'improvement_over_mean'].iloc[0]) for s, w in conditions]
        lines.append('| '+label+' | '+' | '.join(f'{v:.2%}' for v in values)+' |')
    lines += ['', f'![Held-out prediction comparison]({FIGURE_ROOT}/fig04_independent_global_score_validation.png)', '',
        '| 目标 | 留出方案 | 汇总权重 | 均值基线 RMSE | Score RMSE |', '|---|---|---|---:|---:|']
    for row in main.itertuples(index=False):
        baseline = performance.loc[performance.target.eq(row.target) & performance.scheme.eq(row.scheme)
            & performance.scope.eq(row.scope) & performance.weighting.eq(row.weighting)
            & performance.neuron.eq('all13') & performance.model.eq('training_mean'), 'rmse'].iloc[0]
        lines.append(f'| {row.target} | {row.scheme} | {row.weighting} | {baseline:.6f} | {row.rmse:.6f} |')
    lines += ['', 'a 的 RMSE 单位为 ΔF/F₀，u 为无量纲单位系数。每个目标分别相对自身训练均值评价，不能通过两个 RMSE 的绝对大小判定 a 或 u 更好。', '',
        '全数据训练内描述性 R²：'+ '；'.join(f'{r.target} = {r.training_r2:.2%}' for r in full_summary.itertuples(index=False))+'。该值不是独立预测结果。', '',
        '## 散点和完整 13 神经元热图', '',
        '两种目标的横轴均为同一个纯化学 global score，热图菌株列顺序完全一致（score 后按 ID 打破并列）。每列是一株，等宽列表示排序，不表示 score 数值间距。全部 13×106 个实际观测值保留，无行 z-score、均值中心化、删株或颜色截断。a/u 使用各自单位和完整范围的对称色标。', '',
        '散点纵轴是观测神经向量减全体均值后，投影到对应 a 或 u 模型的单位斜率方向。化学 score 独立于神经数据，投影方向仍从神经数据拟合；因此正拟合斜率由构造决定，散点及线仅作描述，预测效果以留出结果为准。两种目标的神经投影方向不同。', '',
        'a 为既有未分箱、RMS=1 时间模板得到的 SNR 筛选后有符号系数；u = a / ||a||₂。零值包括筛选零，符号遵循各自模板方向，不能直接等同于兴奋/抑制。', '']
    for target, label in labels.items():
        lines += [f'### {label}', '', f'![{target} scatter and heatmap]({FIGURE_ROOT}/fig04_independent_global_score_{target}.png)', '']
    lines += ['## 核对与范围', '',
        '- a 与 u 的 106 个留一株折、29 个留一菌属折完全相同；每株、每神经元、每方案只预测一次。',
        '- 162 个注释完整保留在全数据和每一训练折中；各 family 总权重相等，两级平均与注释加权点积一致。',
        '- 全数据和逐折 score 在 a/u 之间一致，构造函数不接收神经目标；化学标准化仅读取训练化学值。',
        f'- 两种目标共 {len(checks)} 折的预测从导出参数重建，最大差异 {checks.reconstruction_error.max():.3g}；独立最小二乘核对最大差异 {checks.independent_ols_error.max():.3g}。',
        '- 两张图全部点、拟合线和各 1,378 个热图值与导出表逐项核对。所有源文件、既有结果及 Notebook 保持不变。',
        '- 完整逐神经元、逐属和既有已知属对照结果均保存，不按效果筛选。',
        '- 神经模板、筛选及化学 QC 固定，仍是本队列的内部预测检查；没有把重叠折当独立实验计算置信区间或显著性。',
        '- 先前的四项 score 是另一套神经监督定义，其六分子化学解释不自动适用于这里的新 score。', '',
        f'[方法]({PROTOCOL}) · [全部数据和参数]({DESTINATION}) · [执行脚本]({Path(__file__).resolve()})', '']
    REPORT.write_text('\n'.join(lines))


def run():
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    stems = [FIGURE_ROOT/f'fig04_independent_global_score_{name}' for name in ['a', 'u', 'validation']]
    if DESTINATION.exists() or REPORT.exists() or any(p.with_suffix('.png').exists() for p in stems):
        raise FileExistsError('Preserve existing results; explicitly choose a new output destination')
    chemistry = ROOT/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    source = dict(log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv', coefficients=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv')
    old_manifest_path = ROOT/'poster/data/prepared/global_score_20261012/manifest.json'
    old_manifest = json.loads(old_manifest_path.read_text())
    for path in source.values():
        assert digest(path) == old_manifest['input_sha256'][str(path.relative_to(ROOT))], path
    protected = [*source.values(), old_manifest_path,
        ROOT/'poster/data/prepared/global_score_amplitude_20261017/manifest.json',
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        *[ROOT/f'poster/figures/main/fig04_global_score_interpretation.{fmt}' for fmt in ['png', 'svg', 'pdf']]]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    x = pd.read_csv(source['log2'], index_col='strain').sort_index()
    metadata = pd.read_csv(source['metadata'], index_col='metabolite').loc[x.columns]
    context = pd.read_csv(source['context'], index_col='strain').loc[x.index]
    assert x.shape == (106, 162) and metadata.family.nunique() == 149
    assert np.isfinite(metadata.qc_rsd_recomputed).all() and metadata.qc_rsd_recomputed.le(.30).all()
    # These calls occur before loading a neural table and cannot access a/u.
    full = fit_global_score(x, metadata)
    chemical = chemical_validation_folds(x, metadata, context)
    print('Chemical-only score built: all 162 annotations, 149 families, 135 folds.', flush=True)
    previous_folds = pd.read_csv(ROOT/'poster/data/prepared/global_score_20261012/selections.csv')
    for column in ['scheme', 'fold_id', 'train_ids_json', 'test_ids_json']:
        pd.testing.assert_series_equal(chemical['folds'][column], previous_folds[column], check_names=False)
    assert chemical['folds'].n_annotations.eq(162).all() and chemical['folds'].n_families.eq(149).all()
    coefficients = pd.read_csv(source['coefficients'], index_col='strain').loc[:, NEURONS]
    paired_x, unit, paired_context, audit = eligible_inputs(x, coefficients, context)
    pd.testing.assert_frame_equal(paired_x, x)
    pd.testing.assert_frame_equal(paired_context, context)
    targets = dict(a=coefficients.loc[x.index, NEURONS], u=unit)
    np.testing.assert_allclose(np.linalg.norm(unit, axis=1), 1., atol=1e-12)
    results, verification, performances, summaries, full_models = {}, [], [], [], {}
    for target, observed in targets.items():
        result = refit_saved_scores(x, observed, context, chemical['folds'], chemical['chemical_parameters'])
        verification.append(verify_folds(result, x, observed, context).assign(target=target))
        performances.append(result['performance'].assign(target=target))
        model = fit_ols(full['score'], observed)
        full_models[target] = model
        summaries.append(dict(target=target, n_strains=len(x), n_neurons=len(NEURONS),
            training_r2=float(1-model.sse_model.sum()/model.sse_mean.sum())))
        results[target] = result
        print(f'{target}: all 135 folds fitted and independently reconstructed.', flush=True)
    keys = ['scheme', 'fold_id', 'strain', 'neuron']
    paired = results['a']['predictions'].merge(results['u']['predictions'], on=keys, suffixes=('_a', '_u'), validate='one_to_one')
    np.testing.assert_array_equal(paired.chemical_score_a, paired.chemical_score_u)
    score_audit = results['a']['predictions'].groupby(['scheme', 'fold_id', 'strain']).chemical_score.first().reset_index()
    score_audit = score_audit.merge(chemical['test_scores'], on=['scheme', 'fold_id', 'strain'], suffixes=('_fit', '_chemical'), validate='one_to_one')
    np.testing.assert_allclose(score_audit.chemical_score_fit, score_audit.chemical_score_chemical, atol=1e-12)
    performance, checks = pd.concat(performances, ignore_index=True), pd.concat(verification, ignore_index=True)
    full_summary = pd.DataFrame(summaries)
    DESTINATION.mkdir(parents=True)
    for name, table in chemical.items():
        table.to_csv(DESTINATION/f'{name}.csv', index=False)
    full['parameters'].to_csv(DESTINATION/'scoring_parameters.csv')
    full['score'].to_csv(DESTINATION/'global_score.csv')
    full['family_scores'].to_csv(DESTINATION/'family_scores.csv')
    full['annotation_z'].to_csv(DESTINATION/'annotation_z.csv')
    metadata.join(full['parameters'].drop(columns='family')).to_csv(DESTINATION/'all_annotation_weights.csv')
    for name, table in dict(performance=performance, verification=checks, eligibility=audit,
        score_parity=score_audit, full_fit_summary=full_summary).items():
        table.to_csv(DESTINATION/f'{name}.csv', index=False)
    for target, result in results.items():
        folder = DESTINATION/target
        folder.mkdir()
        for name in ['predictions', 'performance', 'genus_performance', 'neural_parameters', 'genus_training_means']:
            result[name].to_csv(folder/f'{name}.csv', index=False)
        full_models[target].rename(columns={'genus_mean': 'training_mean'}).to_csv(folder/'full_model.csv')
    scores = context.assign(chemical_score=full['score'])
    display_checks, exports, orders, captions = [], [], [], {}
    with plt.rc_context():
        apply_style()
        for target, observed in targets.items():
            frame, direction = projection_data(scores, observed, full_models[target])
            frame.to_csv(DESTINATION/f'display_{target}.csv', index=False)
            direction.to_csv(DESTINATION/f'projection_direction_{target}.csv', index=False)
            order = frame[['column_rank', 'strain', 'chemical_score']]
            orders.append(order)
            fig, scatter, heat, image = plot_score_heatmap(frame, target, 'Global chemical score')
            np.testing.assert_array_equal(scatter.collections[0].get_offsets(), frame[['chemical_score', 'observed_projection']])
            np.testing.assert_array_equal(scatter.lines[0].get_xdata(), frame.chemical_score)
            np.testing.assert_array_equal(scatter.lines[0].get_ydata(), frame.fitted_projection)
            matrix = frame[[f'observed_{n}' for n in NEURONS]].to_numpy().T
            np.testing.assert_array_equal(image.get_array(), matrix)
            assert image.get_clim()[0] <= matrix.min() and image.get_clim()[1] >= matrix.max()
            exports += save_figure(fig, FIGURE_ROOT/f'fig04_independent_global_score_{target}')
            plt.close(fig)
            display_checks.append(dict(target=target, n_strains=len(frame), n_neurons=len(NEURONS),
                n_heatmap_values=int(matrix.size), color_min=image.get_clim()[0], color_max=image.get_clim()[1],
                exact_artist_parity=True, color_clipping=False, neuron_zscore=False))
            captions[target] = ('All 106 strains, one chemical score constructed without neural data: standardized '
                'log2 concentrations of all 162 QC annotations, averaged within each of 149 measurement families '
                'then equally across families. A, observed centered neural vectors projected onto the target-specific '
                'unit OLS slope direction; line projects the full-data OLS predictions. The projection uses the '
                'displayed neural data and its positive fitted slope is structural, not independent validation. '
                'B, every observed coordinate for all 13 neurons and 106 strains, columns ordered by chemical '
                'score then strain ID. Equal-width columns denote rank, not score spacing. No row z-scoring, '
                'centering, deletion or color clipping. Zeros include SNR-gated values; signs follow existing templates. '
                + ('a retains signed amplitude in delta F/F0.' if target == 'a' else 'u is the per-strain unit neural vector.'))
        pd.testing.assert_frame_equal(orders[0], orders[1])
        orders[0].to_csv(DESTINATION/'column_order.csv', index=False)
        fig = plot_prediction_comparison(performance)
        exports += save_figure(fig, FIGURE_ROOT/'fig04_independent_global_score_validation')
        plt.close(fig)
    pd.DataFrame(display_checks).to_csv(DESTINATION/'display_verification.csv', index=False)
    (DESTINATION/'figure_captions.json').write_text(json.dumps(captions, indent=2)+'\n')
    write_report(performance, full_summary, checks, full['score'])
    assert all(digest(ROOT/name) == sha for name, sha in input_hashes.items())
    code = [Path(__file__), PROTOCOL, ROOT/'poster/src/poster_analysis/independent_global_score.py',
        ROOT/'poster/src/poster_analysis/score_amplitude.py', ROOT/'poster/src/poster_analysis/global_score.py',
        ROOT/'poster/src/poster_analysis/local_states.py', ROOT/'poster/src/poster_analysis/constants.py',
        ROOT/'poster/src/poster_analysis/style.py', ROOT/'tests/poster/test_independent_global_score.py']
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, n_strains=len(x), n_genera=context.genus.nunique(),
        n_annotations=len(x.columns), n_families=149, n_neurons=len(NEURONS), n_folds_per_target=135,
        score_definition='All QC log2 annotations, training sample z-score, within-family mean, equal-family mean',
        neural_independent_score=True, score_shared_between_a_and_u=True, feature_selection=False,
        clustering=False, neural_representation_refit=False, zero_sd_policy='Raise; zero cases observed',
        chemistry_sd_ddof=1, score_restandardized=False, positive_weight_for_every_annotation=True,
        metric='1 - held-out target MSE / target-specific training-mean MSE; strain- and genus-equal summaries',
        sources_unchanged=True, figure_data_verified=True,
        max_prediction_reconstruction_error=float(checks.reconstruction_error.max()),
        max_independent_ols_error=float(checks.independent_ols_error.max()),
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        limitations='Fixed global neural representation and chemical QC; learned display projection; internal validation',
        input_sha256=input_hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.rglob('*.csv'),
            DESTINATION/'figure_captions.json', REPORT, *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(full_summary.to_string(index=False), flush=True)
    print(performance.query('scope == "all_strains" and neuron == "all13" and model == "score_linear"')
        [['target', 'scheme', 'weighting', 'rmse', 'improvement_over_mean']].to_string(index=False), flush=True)
    print(f'Saved {REPORT}', flush=True)


if __name__ == '__main__':
    run()
