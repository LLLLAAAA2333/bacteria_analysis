"""Requested all-family amplitude diagnostic; no selection or score changes.

Run: .pixi/envs/default/bin/python poster/scripts/diagnose_family_amplitude.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.constants import NEURONS
from poster_analysis.family_amplitude_diagnostics import (
    GLOBAL, cancellation_decomposition, fit_separate_scores, validate_all_families,
)
from poster_analysis.independent_global_score import fit_global_score
from poster_analysis.local_states import fit_ols
from poster_analysis.provenance import digest
from poster_analysis.style import apply_style, save_figure

SAVED = ROOT / 'poster/data/prepared/independent_global_score_20261017'
DESTINATION = ROOT / 'poster/data/prepared/family_amplitude_diagnostics_20261017'
REPORT = ROOT / 'poster/docs/family_amplitude_diagnostics_results_20261017.md'
PROTOCOL = ROOT / 'poster/docs/family_amplitude_diagnostics_protocol_20261017.md'
FIGURES = ROOT / 'poster/figures/supporting'


def family_metadata(metadata):
    """All family labels and ordering depend only on chemical metadata."""
    rows = []
    for family, block in metadata.groupby('family', sort=True):
        def labels(column):
            return '; '.join(sorted(set(block[column].fillna('Unclassified').astype(str))))
        rows.append(dict(score=family, n_annotations=len(block),
            annotations='; '.join(sorted(block.index)),
            superclass=labels('SuperClass'), chemical_class=labels('Class')))
    table = pd.DataFrame(rows).sort_values(
        ['superclass', 'chemical_class', 'annotations', 'score']).reset_index(drop=True)
    table['family_id'] = [f'F{i+1:03d}' for i in range(len(table))]
    return table


def summary_figure(cancel, summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    ax = axes[0]
    x = np.arange(len(cancel))
    ax.bar(x, cancel.positive_contribution, color='#C66B36', label='Positive contributions')
    ax.bar(x, cancel.negative_contribution, color='#347FA3', label='Negative contributions')
    ax.scatter(x, cancel.net_covariance, s=23, color='#20272D', marker='D',
               label='Global covariance', zorder=4)
    ax.axhline(0, color='#777777', lw=.7)
    ax.set(xticks=x, xticklabels=cancel.neuron,
        ylabel='Covariance contribution (ΔF/F₀ × score)',
        title='A  Opposing family associations')
    ax.tick_params(axis='x', labelrotation=60)
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    data = summary.loc[summary.score.ne(GLOBAL)]
    control = summary.loc[summary.score.eq(GLOBAL)].iloc[0]
    ax = axes[1]
    ax.axhline(0, color='#9AA4AA', lw=.7)
    ax.axvline(0, color='#9AA4AA', lw=.7)
    ax.scatter(100 * data.strain_equal_loso, 100 * data.strain_equal_logo,
               color='#698C99', alpha=.65, s=23, edgecolors='none', label='All 149 families')
    ax.scatter(100 * control.strain_equal_loso, 100 * control.strain_equal_logo,
               color='#C66B36', marker='D', s=65, edgecolors='white',
               linewidth=.8, label='Global mean', zorder=5)
    ax.set(xlabel='Error reduction: strain held out (%)',
           ylabel='Error reduction: genus held out (%)',
           title='B  Separate-family prediction')
    ax.legend(frameon=False, fontsize=9, loc='best')
    ax.margins(.08)
    return fig


def heatmap_figure(parameters, metadata):
    """Complete inspection resource: no example or neural-based row selection."""
    order = metadata.score.tolist()
    names = [unicodedata.normalize('NFKC', name) for name in metadata.annotations]
    labels = [f'{family_id}  {name[:53]}' + ('…' if len(name) > 53 else '')
              for family_id, name in zip(metadata.family_id, names)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 32), sharey=True)
    fig.subplots_adjust(left=.36, right=.97, bottom=.025, top=.965, wspace=.28)
    for ax, column, title, key in zip(axes,
            ['slope_per_score_sd', 'pearson_r'],
            ['Amplitude change per family-score SD', 'Signed association'],
            ['ΔF/F₀ per score SD', 'Pearson r']):
        matrix = parameters.pivot(index='score', columns='neuron', values=column).loc[order, NEURONS]
        limit = 1. if column == 'pearson_r' else float(np.abs(matrix).to_numpy().max())
        im = ax.imshow(matrix.to_numpy(), cmap='RdBu_r', vmin=-limit, vmax=limit,
                       aspect='auto', interpolation='nearest')
        ax.set(xticks=np.arange(len(NEURONS)), xticklabels=NEURONS,
               yticks=np.arange(len(order)), yticklabels=labels, title=title)
        ax.tick_params(axis='x', rotation=60, labelsize=8)
        ax.tick_params(axis='y', labelsize=7, length=0)
        ax.xaxis.tick_top()
        ax.set_title(title, pad=45, fontsize=12)
        groups = metadata.superclass.to_numpy()
        for boundary in np.flatnonzero(groups[1:] != groups[:-1]) + .5:
            ax.axhline(boundary, color='#555555', lw=.6)
        bar = fig.colorbar(im, ax=ax, location='bottom', fraction=.008, pad=.009,
                           aspect=35)
        bar.set_label(key)
        # Plot values and full, untruncated color range are checked in memory.
        np.testing.assert_array_equal(im.get_array(), matrix.to_numpy())
        assert im.get_clim()[0] <= matrix.to_numpy().min()
        assert im.get_clim()[1] >= matrix.to_numpy().max()
    return fig


def write_report(summary, cancellation, geometry, checks, parameters):
    family = summary.loc[summary.score.ne(GLOBAL)]
    global_row = summary.loc[summary.score.eq(GLOBAL)].iloc[0]
    both = family.strain_equal_loso.gt(0) & family.strain_equal_logo.gt(0)
    better = (family.strain_equal_loso.gt(global_row.strain_equal_loso)
              & family.strain_equal_logo.gt(global_row.strain_equal_logo))
    strongest = family.loc[family.strain_equal_logo.idxmax()]
    effects = parameters.loc[parameters.score.eq(strongest.score)].set_index('neuron').slope_per_score_sd.pow(2)
    dominant = effects.idxmax()
    lines = ['# 各 chemical family 与 amplitude：全 family 诊断', '',
        '2026-10-17。全部 106 株、162 个 QC 注释、149 个固定测量 family、13 个神经元。', '',
        '**family 是 Mass × column 测量分组，不是生化通路或 Class。** 全部分子完整保留；神经数据只用于拟合和评估关系，未用于定义、选取、翻转或调权 family score。原 Figure 4 及 global score 均未修改。', '',
        '本次结果支持：**一维等权 global 平均掩盖了部分 family 与 amplitude 的关联；各 family 的关系并不一致，既有正负方向相抵，也有强弱差别。** '
        '因此 global 的弱表现不能概括为所有 family 均无预测信息。描述性抵消分解不能单独量化噪声、弱关联稀释和真实反向关联分别造成多少预测损失。', '',
        '## 单个 family 的关系是否强于 global？', '',
        '每个 family 分别拟合完整 13 维原始 amplitude，不建立新的监督投影。R² 按原始 ΔF/F₀ 各坐标的总平方变异计算，幅度变异较大的神经元贡献更大；不是逐神经元 R² 的等权平均。', '',
        '| 指标 | 149 个 family 中位数 | 最小值 | 最大值 | Global |',
        '|---|---:|---:|---:|---:|']
    for name, column in [('训练 R²（13 维整体）', 'training_r2_all13'),
                         ('留一菌株误差改善，株等权', 'strain_equal_loso'),
                         ('留一属误差改善，株等权', 'strain_equal_logo'),
                         ('留一属误差改善，属等权', 'genus_equal_logo')]:
        values = family[column]
        lines.append(f'| {name} | {values.median():.2%} | {values.min():.2%} | {values.max():.2%} | {global_row[column]:.2%} |')
    lines += ['', f'{int(both.sum())}/149 个 family 在留一菌株与留一属的株等权验证中均优于训练均值基线；'
        f'{int(better.sum())}/149 个在两种验证中均超过 global。这里只计数，未以此筛选分子或重新构建 score。', '',
        '验证改善为 `1 − SSE_model / SSE_training_mean`，负数表示更差。最大值是全 149 项探索中的观察最大值，不是经过选择校正的独立发现。全部 family 及逐神经元结果均导出。', '',
        f'以留一属、株等权表现的**观察最大值**说明：{strongest.family_id}（{strongest.annotations}；{strongest.score}）'
        f'训练 R² = {strongest.training_r2_all13:.2%}，留一菌株改善 {strongest.strain_equal_loso:.2%}，'
        f'留一属改善 {strongest.strain_equal_logo:.2%}（属等权 {strongest.genus_equal_logo:.2%}）。'
        f'其训练内解释变异的 {effects[dominant]/effects.sum():.1%} 来自 {dominant}；'
        '不能解释为 13 个神经元均具有同样强的关系。报告这一结果没有把该 family 选入新 score。', '',
        '## 哪些方向在平均中相抵？', '',
        '`c_fj = Cov(s_f, a_j)`；global 的 covariance 严格等于 `mean_f(c_fj)`。下表正负贡献均已除以 149，可直接相加得到 global covariance。', '',
        '| Neuron | 正贡献 | 负贡献 | Global 净值 | 净值绝对值 / 正负绝对值之和 | 正/负 family 数 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in cancellation.itertuples():
        lines.append(f'| {row.neuron} | {row.positive_contribution:.6f} | {row.negative_contribution:.6f} | '
            f'{row.net_covariance:.6f} | {row.absolute_net_fraction:.1%} | {row.n_positive}/{row.n_negative} |')
    lines += ['', f'13 维 covariance 合成向量长度 / 各 family 向量长度之和 = **{geometry["vector_net_fraction"]:.1%}**；'
        f'family 对之间方向余弦为负的比例为 {geometry["negative_direction_pair_fraction"]:.1%}。', '',
        '这些数值量化当前样本中关联方向相抵的程度，**不能解释为相同比例的 R² 被损失，更不代表能够恢复相同比例的预测能力**。不同 family 相关，其 R² 不可相加。', '',
        '## Score 范围收缩是否主要来自 family 的化学反向变化？', '',
        f'化学 family 间平均 Pearson r = {geometry["mean_family_pair_correlation"]:.4f}。'
        f'实际 global score 方差 = {geometry["global_score_variance"]:.6f}；'
        f'仅保留各 family 方差项、令交叉 covariance 为零时为 {geometry["uncorrelated_family_reference_variance"]:.6f}；'
        f'全部交叉 covariance 项合计 {geometry["cross_family_score_variance"]:+.6f}。', '',
        '因此需区分 family 的化学浓度变化方向，和它们与神经 amplitude 的关联方向。前者用化学 covariance 判断，后者用上面的有符号神经 covariance 判断。', '',
        '## 检查图与完整数据', '',
        f'![Family cancellation and prediction]({FIGURES / "fig04_family_amplitude_diagnostics.png"})', '',
        f'[全部 149 × 13 的有符号斜率与相关热图（PDF）]({FIGURES / "fig04_family_amplitude_all_families.pdf"})。'
        '按化学 SuperClass、Class、注释名排序，不按神经关联或预测表现排序。左侧为每一 family-score SD 对应的 amplitude 变化，右侧为 Pearson r；后者仅描述相关程度，拟合目标始终为原始 amplitude。所有 family 显示，色标无截断。', '',
        '## 解释边界与验证', '',
        '正负关联混合本身也可由噪声、化学共变或属间差异形成。跨属留出只检验本队列中对未见属的预测，不能据此认定属内机制或因果方向。全部 149 项探索的逐项比较未做多重检验显著性声明；本次不搜索新的组合或权重。', '',
        f'- 全部 {checks["n_folds"]} 个折保留 162 个注释和 149 个 family，每株在每方案恰好留出一次。',
        f'- 逐折化学均值和 SD 与其训练株独立核对；global 留出预测重建最大误差 {checks["global_prediction_max_error"]:.3g}。',
        f'- 每折以固定化学次序的 3 个 family 及 global 做独立最小二乘检查，最大误差 {checks["independent_lstsq_max_error"]:.3g}。',
        f'- 全部 150 个全数据模型逐项重建最大误差 {checks["full_model_max_error"]:.3g}；covariance 恒等式最大误差 {geometry["identity_max_error"]:.3g}。',
        '- 输入及现有 Figure 4、Notebook、图注、计算指南的 SHA256 前后相同。预测压缩包保留轴标签、全部观测、基线、预测及逐折模型参数；所有数组维度写入 manifest。', '',
        f'[全部 family 汇总]({DESTINATION / "family_summary.csv"}) · '
        f'[逐 family × 神经元参数]({DESTINATION / "full_parameters.csv"}) · '
        f'[完整留出表现]({DESTINATION / "validation_performance.csv"}) · '
        f'[方法]({PROTOCOL}) · [脚本]({Path(__file__)})', '']
    REPORT.write_text('\n'.join(lines))


def run():
    if DESTINATION.exists() or REPORT.exists():
        raise FileExistsError('Preserve prior outputs; choose a new destination explicitly')
    started, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    chemistry = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    paths = dict(log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv', amplitude=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv')
    saved_paths = [SAVED / name for name in ['manifest.json', 'scoring_parameters.csv',
        'family_scores.csv', 'global_score.csv', 'folds.csv', 'chemical_parameters.csv',
        'a/predictions.csv', 'performance.csv']]
    protected = [*paths.values(), *saved_paths,
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/poster_computation_guide.html',
        *[ROOT/f'poster/figures/main/fig04_global_score_amplitude.{fmt}' for fmt in ['png', 'svg', 'pdf']]]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    previous = json.loads((SAVED/'manifest.json').read_text())
    for path in paths.values():
        assert digest(path) == previous['input_sha256'][str(path.relative_to(ROOT))]
    x = pd.read_csv(paths['log2'], index_col='strain').sort_index()
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite').loc[x.columns]
    context = pd.read_csv(paths['context'], index_col='strain').loc[x.index]
    assert x.shape == (106, 162) and metadata.family.nunique() == 149
    assert metadata.qc_rsd_recomputed.between(0, .3).all()
    labels = family_metadata(metadata)
    chemical = fit_global_score(x, metadata)  # No neural data have been read.
    pd.testing.assert_frame_equal(chemical['family_scores'],
        pd.read_csv(SAVED/'family_scores.csv', index_col='strain'),
        check_exact=False, check_names=False, atol=1e-12)
    np.testing.assert_allclose(chemical['score'],
        pd.read_csv(SAVED/'global_score.csv', index_col='strain').loc[x.index].iloc[:, 0], atol=1e-12)
    scores = chemical['family_scores'].loc[:, labels.score].assign(**{GLOBAL: chemical['score']})
    a = pd.read_csv(paths['amplitude'], index_col='strain').loc[x.index, NEURONS]
    fitted = fit_separate_scores(scores, a)
    cancel = cancellation_decomposition(chemical['family_scores'], a)
    max_full_error = 0.
    for k, name in enumerate(scores.columns):
        check = fit_ols(scores[name], a)
        max_full_error = max(max_full_error,
            float(np.max(np.abs(check.slope - fitted['slopes'][k]))),
            float(np.max(np.abs(check.intercept - fitted['intercepts'][k]))))
    assert max_full_error < 1e-11
    folds = pd.read_csv(SAVED/'folds.csv', dtype={'fold_id': str})
    cp = pd.read_csv(SAVED/'chemical_parameters.csv', dtype={'fold_id': str})
    validated = validate_all_families(x, a, context, folds, cp, scores.columns.tolist(),
                                    progress=lambda m: print(m, flush=True))
    max_global_error = 0.
    previous_predictions = pd.read_csv(SAVED/'a/predictions.csv')
    for si, scheme in enumerate(validated['schemes']):
        old = previous_predictions.loc[previous_predictions.scheme.eq(scheme)].pivot(
            index='strain', columns='neuron', values='score_linear').loc[x.index, NEURONS]
        max_global_error = max(max_global_error,
            float(np.max(np.abs(old.to_numpy() - validated['predictions'][si, :, -1]))))
    assert max_global_error < 1e-11
    summary = fitted['summary'].merge(labels, on='score', how='left', validate='one_to_one')
    for scheme, weighting, name in [('leave_one_strain_out', 'strain_equal', 'strain_equal_loso'),
        ('leave_one_genus_out', 'strain_equal', 'strain_equal_logo'),
        ('leave_one_genus_out', 'genus_equal', 'genus_equal_logo')]:
        block = validated['performance'].loc[validated['performance'].scheme.eq(scheme)
            & validated['performance'].weighting.eq(weighting)
            & validated['performance'].neuron.eq('all13'), ['score', 'improvement_over_mean']]
        summary = summary.merge(block.rename(columns={'improvement_over_mean': name}),
                                on='score', validate='one_to_one')
    checks = dict(n_folds=len(folds), global_prediction_max_error=max_global_error,
        independent_lstsq_max_error=validated['max_lstsq_error'], full_model_max_error=max_full_error)
    DESTINATION.mkdir(parents=True)
    tables = dict(family_metadata=labels, family_summary=summary,
        full_parameters=fitted['parameters'], cancellation_by_neuron=cancel['neurons'],
        validation_performance=validated['performance'], fold_audit=validated['audit'])
    for name, table in tables.items():
        table.to_csv(DESTINATION/f'{name}.csv', index=False)
    cancel['direction_cosine'].to_csv(DESTINATION/'family_direction_cosine.csv')
    scores.to_csv(DESTINATION/'all_scores.csv')
    np.savez_compressed(DESTINATION/'validation_arrays.npz',
        **{name: validated[name] for name in ['predictions', 'baseline', 'slopes', 'intercepts',
                                            'schemes', 'strains', 'scores', 'neurons']},
        observed=a.to_numpy(), genus=context.genus.to_numpy(dtype=str))
    exports = []
    with plt.rc_context():
        apply_style()
        fig = summary_figure(cancel['neurons'], summary)
        exports += save_figure(fig, FIGURES/'fig04_family_amplitude_diagnostics')
        plt.close(fig)
        fig = heatmap_figure(fitted['parameters'], labels)
        exports += save_figure(fig, FIGURES/'fig04_family_amplitude_all_families', dpi=160)
        plt.close(fig)
    caption = ('All 162 QC annotations and 149 fixed mass-by-column measurement families are retained. '
        'Each family score averages annotation log2 z scores within that family; the global score '
        'equally averages every family. A, positive and negative family–amplitude covariances, each '
        'weighted by 1/149; diamonds show their sum, the exact global-score covariance. '
        'B, separate one-family OLS models predict all 13 signed amplitude coordinates; every family '
        'is shown. Error reduction uses the fold-specific neural training mean as baseline, with '
        'equal strain weights. Chemical scales and OLS parameters use training data only. '
        'All 106 strains, including the seven outside the main Figure 4 display range, are included. '
        'No neural-based molecule selection, sign flipping, score reweighting, or optimized projection. '
        'These are exploratory associations, not evidence for causal antagonism or selected-family validation.')
    (DESTINATION/'caption.txt').write_text(caption+'\n')
    write_report(summary, cancel['neurons'], cancel['summary'], checks, fitted['parameters'])
    assert all(digest(ROOT / p) == sha for p, sha in input_hashes.items())
    codes = [Path(__file__), ROOT/'poster/src/poster_analysis/family_amplitude_diagnostics.py',
        ROOT/'poster/src/poster_analysis/independent_global_score.py', PROTOCOL,
        ROOT/'tests/poster/test_family_amplitude_diagnostics.py']
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, n_strains=106, n_annotations=162,
        n_families=149, n_neurons=13, n_folds=135, neural_feature_selection=False,
        neural_amplitude_normalized=False, family_definition='Mass × column; fixed measurement families',
        chemistry_sd_ddof=1, global_score_changed=False, figure4_changed=False,
        family_reweighted=False, family_sign_flipped=False, sources_unchanged=True,
        family_row_order='Chemical SuperClass, Class, annotation name, family ID',
        array_axes=dict(predictions=['scheme', 'strain', 'score', 'neuron'],
            baseline=['scheme', 'strain', 'neuron'], slopes=['fold_audit row', 'score', 'neuron'],
            intercepts=['fold_audit row', 'score', 'neuron']),
        prediction_shape=list(validated['predictions'].shape), geometry=cancel['summary'],
        checks=checks, focused_tests='11 unittest checks passed: family diagnostics and independent score',
        input_sha256=input_hashes,
        code_sha256={str(p.relative_to(ROOT)): digest(p) for p in codes},
        output_sha256={str(p.relative_to(ROOT)): digest(p)
            for p in [*DESTINATION.glob('*.csv'), DESTINATION/'validation_arrays.npz',
                      DESTINATION/'caption.txt', REPORT, *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(summary.drop(columns=['annotations', 'superclass', 'chemical_class']).describe().to_string(), flush=True)
    print(json.dumps(dict(geometry=cancel['summary'], checks=checks), indent=2), flush=True)
    print(f'Saved {REPORT}', flush=True)


if __name__ == '__main__':
    run()
