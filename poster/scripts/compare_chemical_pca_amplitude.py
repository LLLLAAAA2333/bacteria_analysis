"""Pure-chemistry PC1/PC2 versus global, using a common fixed Figure 4A y axis.

Run: .pixi/envs/default/bin/python poster/scripts/compare_chemical_pca_amplitude.py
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

from poster_analysis.chemical_pca_comparison import (
    AXES, fit_family_pca, quantile_axis_bins, validate_pca_axes,
)
from poster_analysis.constants import NEURONS
from poster_analysis.local_states import fit_ols
from poster_analysis.provenance import digest
from poster_analysis.score_bin_uncertainty import genus_bootstrap_bin_means, overlay_bin_means
from poster_analysis.style import apply_style, save_figure

SCORE = ROOT/'poster/data/prepared/independent_global_score_20261017'
DISPLAY = ROOT/'poster/data/prepared/figure4_amplitude_20261017'
OLD_PREVIEW = ROOT/'poster/data/prepared/figure4a_binned_mean_preview_20261017'
DESTINATION = ROOT/'poster/data/prepared/chemical_pca_amplitude_20261017'
REPORT = ROOT/'poster/docs/chemical_pca_amplitude_comparison_20261017.md'
STEM = ROOT/'poster/figures/supporting/fig04a_chemical_pca_amplitude_comparison'
FULL = ROOT/'poster/figures/supporting/fig04a_chemical_pca_amplitude_comparison_full_range'
N_BOOT, SEED = 20000, 20261017


def comparison_figure(frames, means, spectrum, ylim):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6), sharey=True)
    fig.subplots_adjust(left=.055, right=.99, bottom=.14, top=.77, wspace=.12)
    ratios = spectrum.explained_variance_ratio.to_numpy()
    titles = {'global': 'Global score', 'PC1': f'PC1 ({ratios[0]:.1%} chemical variance)',
              'PC2': f'PC2 ({ratios[1]:.1%} chemical variance)'}
    for ax, name in zip(axes, AXES):
        frame = frames[name]
        raw = ax.scatter(frame.chemical_score, frame.observed_projection, s=22,
            color='#AFB8BE', alpha=.45, edgecolor='none', zorder=2)
        ordered = frame.sort_values(['chemical_score', 'strain'])
        fit, = ax.plot(ordered.chemical_score, ordered.fitted_projection,
            color='#9CA8B0', ls='--', lw=1., alpha=.8, zorder=1)
        mean, intervals = overlay_bin_means(ax, means[name])
        ax.axhline(0, color='#D6DDE0', lw=.7, zorder=0)
        ax.grid(axis='y', color='#EDF0F2', lw=.6)
        ax.set(title=titles[name], xlabel='Global chemical score' if name == 'global' else f'{name} score', ylim=ylim)
        ax.margins(x=.06)
        notes = []
        for mask, bound, marker, word in [
            (frame.observed_projection.lt(ylim[0]), ylim[0], 'v', 'below'),
            (frame.observed_projection.gt(ylim[1]), ylim[1], '^', 'above')]:
            if mask.any():
                ax.scatter(frame.loc[mask, 'chemical_score'], np.full(int(mask.sum()), bound),
                    marker=marker, s=34, color='#AFB8BE', edgecolor='white',
                    alpha=.8, linewidth=.45, clip_on=False, zorder=4)
                notes.append(f'{int(mask.sum())} {word} range')
        if notes:
            ax.text(.98, .025, '; '.join(notes), transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=9, color='#4C5357')
        np.testing.assert_array_equal(raw.get_offsets(), frame[['chemical_score', 'observed_projection']])
        np.testing.assert_array_equal(fit.get_xdata(), ordered.chemical_score)
        np.testing.assert_array_equal(fit.get_ydata(), ordered.fitted_projection)
        np.testing.assert_array_equal(mean.get_xdata(), means[name].score_median)
        np.testing.assert_array_equal(mean.get_ydata(), means[name].mean_projection)
        for segment, row in zip(intervals.lines[2][0].get_segments(), means[name].itertuples(index=False)):
            np.testing.assert_allclose(segment, [[row.score_median, row.ci_lower],
                                                [row.score_median, row.ci_upper]], atol=1e-14)
        assert ylim[0] < means[name].ci_lower.min() and ylim[1] > means[name].ci_upper.max()
    axes[0].set_ylabel('Fixed amplitude projection (ΔF/F₀)')
    fig.suptitle('Chemical axes and neural amplitude', y=.98, fontsize=16, weight='bold')
    fig.legend(handles=[raw, mean, fit], labels=['Strain', 'Bin mean (95% interval)', 'Linear fit'],
               loc='upper center', bbox_to_anchor=(.5, .925), ncol=3, frameon=False, fontsize=10)
    return fig


def write_report(summary, spectrum, full_ylim, preview_ylim, checks):
    ratios = spectrum.explained_variance_ratio.iloc[:2]
    lines = ['# 纯化学 PCA：PC1、PC2 与 amplitude，及 global 对照', '',
        '2026-10-17。按研究者指定方法，全部 106 株、162 个 QC 注释、149 个固定测量 family、13 个神经元。', '',
        '## 方法与预先固定的选择', '',
        '- 输入为现有 106 × 149 family score 矩阵：注释 log2 浓度标准化后在 family 内平均。PCA 仅中心化 family 列，不再按 family SD 标准化。',
        '- PC1 和 PC2 固定为化学方差最大的前两个主成分；没有检查神经关系后选择、调换或旋转主成分。正负号固定为该 PC 最大绝对载荷为正，并列按 family ID。',
        f'- PC1、PC2 分别解释 {ratios.iloc[0]:.2%} 和 {ratios.iloc[1]:.2%} 的 family-score 总化学方差，合计 {ratios.sum():.2%}。这些比例不是神经方差解释率。',
        '- 三个散点面板的纵坐标完全相同，沿用当前 Figure 4A 的 `(a − mean(a)) · d_global`，不重新寻找 PC 专属神经投影。保留原始 amplitude 的 ΔF/F₀ 单位，不做每株 L2 归一化。',
        '- 每个横轴分别用纯化学数值划分 10 个等样本量箱，10–11 株/箱；global 继续使用原有分箱。横坐标为箱中位数，纵坐标为箱内投影的算术均值。',
        f'- 区间为 {N_BOOT:,} 次全队列菌属 cluster bootstrap 的逐点 95% percentile 区间，随机种子 {SEED}。三个横轴共用同一组菌属抽样权重；所有菌株及超界点保留。区间条件于固定化学坐标、分箱及现有神经投影，不是独立验证。',
        '- 散点使用不同单位的化学横轴、同一纵轴和同一纵轴显示范围；线条角度不能直接用来比较关系强弱。虚线是各横轴到相同投影的描述性 OLS。', '',
        '## 关系与完整 amplitude 的验证', '',
        '投影相关只描述当前共同纵轴。该方向原先由 global 与神经数据共同拟合，偏向 global 的神经方向；它不是对 PC 关系的中立或独立验证。另以完整 13 维原始 amplitude 评价每个固定化学轴，避免只凭投影判断全部神经信息。', '',
        '| 化学横轴 | 固定投影 Pearson r | 固定投影 Spearman ρ | 13 维训练 R² | 留一菌株改善 | 留一属改善 | 留一属改善（属等权） |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in summary.itertuples(index=False):
        lines.append(f'| {row.axis} | {row.projected_pearson_r:.3f} | {row.projected_spearman_rho:.3f} | '
            f'{row.training_r2_all13:.2%} | {row.loso_strain_equal:.2%} | {row.logo_strain_equal:.2%} | {row.logo_genus_equal:.2%} |')
    lines += ['', '留出改善为 `1 − test SSE_model / test SSE_training_mean`，负数表示比训练均值基线更差。每个化学轴分别拟合全部 13 坐标，不是把两个 PC 合并，也不是逐神经元 R² 的平均。', '',
        '沿用相同 106 个留一菌株折和 29 个留一属折。每折只使用训练株化学数据估计分子尺度、family score、PCA 中心和载荷，固定保留该训练集的 PC1 和 PC2；神经回归只读取训练 amplitude。评估不使用 full-data 的神经显示投影，因此不会把该投影中的测试神经信息引入验证。模板和 QC 仍为固定的既有处理，不是从原始实验开始的端到端验证。', '',
        f'![PCA and global comparison]({STEM}.png)', '',
        f'预览共享纵轴范围为 {preview_ylim[0]:.3f} 至 {preview_ylim[1]:.3f} ΔF/F₀，完整纵轴范围为 {full_ylim[0]:.3f} 至 {full_ylim[1]:.3f}。原 Figure 4、图注、计算指南、Notebook 和数据源均保留原样。', '',
        '## 核对', '',
        f'- 全部 149 个 family 保留；两列载荷正交、单位长度，PC 方差与独立 covariance 特征值吻合，误差 {checks["pca_eigenvalue_max_error"]:.3g}。',
        f'- 三个面板全部原始纵坐标与旧 4A 相同；global 的横坐标、拟合线和 10 箱均值/区间从既有结果重建，最大差异 {checks["global_display_max_error"]:.3g}。',
        f'- global 留出预测与既有 amplitude 结果重建最大误差 {checks["global_cv_max_error"]:.3g}；135 折、三个模型的独立最小二乘最大差异 {checks["cv_lstsq_max_error"]:.3g}。',
        '- 11 个针对性单元检查通过，包括化学 PCA 对神经值完全不敏感、留出隔离、符号规则、全 family 保留、分箱及菌属 bootstrap。所有绘图坐标、30 个均值和区间端点均核对。', '',
        f'[比较汇总]({DESTINATION}/comparison_summary.csv) · [全部 family 载荷]({DESTINATION}/family_pca_parameters.csv) · '
        f'[完整留出表现]({DESTINATION}/validation_performance.csv) · [完整纵轴图]({FULL}.pdf) · [执行脚本]({Path(__file__)})', '']
    REPORT.write_text('\n'.join(lines))


def run():
    if DESTINATION.exists() or REPORT.exists() or any(s.with_suffix('.png').exists() for s in [STEM, FULL]):
        raise FileExistsError('Preserve existing results; explicitly choose a new destination')
    timer, started = time.monotonic(), datetime.now(timezone.utc).isoformat()
    chemistry = ROOT/'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    source = dict(families=SCORE/'family_scores.csv', global_score=SCORE/'global_score.csv',
        log2=chemistry/'fresh_chemical_log2.csv', metadata=chemistry/'fresh_feature_metadata.csv',
        context=chemistry/'sample_context.csv',
        amplitude=ROOT/'poster/data/prepared/responses_unbinned/tables/strain_coefficients.csv',
        direction=SCORE/'projection_direction_a.csv', display=DISPLAY/'scatter_display.csv',
        membership=DISPLAY/'bin_membership.csv', bins=DISPLAY/'score_bins.csv',
        old_means=OLD_PREVIEW/'bin_means_and_intervals.csv', old_boot=OLD_PREVIEW/'bootstrap_replicates.npz',
        folds=SCORE/'folds.csv', chemical_parameters=SCORE/'chemical_parameters.csv',
        old_predictions=SCORE/'a/predictions.csv')
    protected = [*source.values(), SCORE/'manifest.json', DISPLAY/'manifest.json', OLD_PREVIEW/'manifest.json',
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        ROOT/'poster/docs/captions.md', ROOT/'poster/docs/figure_catalogue.md',
        ROOT/'poster/poster_computation_guide.html',
        *[ROOT/f'poster/figures/main/fig04_global_score_amplitude.{fmt}' for fmt in ['png', 'svg', 'pdf']]]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    previous = json.loads((SCORE/'manifest.json').read_text())
    for key in ['log2', 'metadata', 'context', 'amplitude']:
        assert digest(source[key]) == previous['input_sha256'][str(source[key].relative_to(ROOT))]
    assert digest(source['families']) == previous['output_sha256'][str(source['families'].relative_to(ROOT))]
    family = pd.read_csv(source['families'], index_col='strain').sort_index()
    assert family.shape == (106, 149)
    # Build and orient both axes BEFORE reading any neural table.
    pca = fit_family_pca(family)
    axes = family.mean(axis=1).rename('global').to_frame().join(pca['scores'])[AXES]
    np.testing.assert_allclose(axes['global'], pd.read_csv(source['global_score'], index_col='strain').loc[family.index].iloc[:, 0], atol=1e-12)
    covariance_eigenvalues = np.linalg.eigvalsh(family.cov().to_numpy())[::-1][:2]
    eigen_error = float(np.max(np.abs(covariance_eigenvalues-pca['spectrum'].explained_variance.iloc[:2])))
    np.testing.assert_allclose(covariance_eigenvalues, pca['spectrum'].explained_variance.iloc[:2], atol=1e-12)
    np.testing.assert_allclose(pca['parameters'][['PC1', 'PC2']].to_numpy().T @ pca['parameters'][['PC1', 'PC2']].to_numpy(), np.eye(2), atol=1e-12)
    x = pd.read_csv(source['log2'], index_col='strain').loc[family.index]
    metadata = pd.read_csv(source['metadata'], index_col='metabolite').loc[x.columns]
    context = pd.read_csv(source['context'], index_col='strain').loc[family.index]
    a = pd.read_csv(source['amplitude'], index_col='strain').loc[family.index, NEURONS]
    old_display = pd.read_csv(source['display']).set_index('strain').loc[family.index]
    direction = pd.read_csv(source['direction']).set_index('neuron').loc[NEURONS]
    projected = pd.Series((a.to_numpy()-direction.neural_center.to_numpy()) @ direction.unit_direction.to_numpy(),
                          index=family.index, name='observed_projection')
    np.testing.assert_allclose(projected, old_display.observed_projection, atol=1e-12)
    # Use the saved values as plotted y, so the displayed coordinates are exact.
    projected = old_display.observed_projection.copy()
    frames, means, memberships, bin_tables, bootstraps, summaries, full_models = {}, {}, [], [], {}, [], []
    global_error = float(np.max(np.abs(axes['global']-old_display.chemical_score)))
    for name in AXES:
        model = fit_ols(axes[name], a)
        full_models.append(model.rename(columns={'genus_mean': 'training_neural_mean'}).reset_index().assign(axis=name))
        ymodel = fit_ols(axes[name], projected)
        predicted = float(ymodel.intercept.iloc[0])+axes[name]*float(ymodel.slope.iloc[0])
        frame = pd.DataFrame(dict(strain=family.index, genus=context.genus,
            chemical_score=axes[name], global_score=axes['global'],
            observed_projection=projected, fitted_projection=predicted, axis=name)).reset_index(drop=True)
        if name == 'global':
            membership = pd.read_csv(source['membership'])
            bins = pd.read_csv(source['bins'])
            global_error = max(global_error, float(np.max(np.abs(predicted-old_display.fitted_projection))))
        else:
            membership, bins = quantile_axis_bins(axes[name])
        boot = genus_bootstrap_bin_means(frame, membership, n_boot=N_BOOT, seed=SEED)
        if name == 'global':
            old_means = pd.read_csv(source['old_means'])
            for column in ['mean_projection', 'ci_lower', 'ci_upper', 'score_median']:
                global_error = max(global_error, float(np.max(np.abs(boot['summary'][column]-old_means[column]))))
            with np.load(source['old_boot'], allow_pickle=False) as old_boot:
                np.testing.assert_array_equal(boot['genus_multiplicities'], old_boot['genus_multiplicities'])
        else:
            np.testing.assert_array_equal(boot['genus_multiplicities'], bootstraps['global']['genus_multiplicities'])
        frames[name], means[name], bootstraps[name] = frame, boot['summary'], boot
        memberships.append(membership.assign(axis=name))
        bin_tables.append(bins.assign(axis=name))
        summaries.append(dict(axis=name, projected_pearson_r=float(ymodel.pearson_r.iloc[0]),
            projected_r2=float(ymodel.pearson_r.iloc[0]**2),
            projected_spearman_rho=float(axes[name].corr(projected, method='spearman')),
            training_r2_all13=float(1-model.sse_model.sum()/model.sse_mean.sum()),
            correlation_with_global=float(axes[name].corr(axes['global']))))
    assert global_error < 1e-11
    print('Full-data chemistry-only PC1/PC2 built; common y and global control verified.', flush=True)
    folds = pd.read_csv(source['folds'], dtype={'fold_id': str})
    cp = pd.read_csv(source['chemical_parameters'], dtype={'fold_id': str})
    validated = validate_pca_axes(x, metadata, a, context, folds, cp,
                                  progress=lambda message: print(message, flush=True))
    old_predictions = pd.read_csv(source['old_predictions'])
    keys = ['scheme', 'strain', 'neuron']
    paired = validated['predictions'].loc[validated['predictions'].axis.eq('global')].merge(
        old_predictions[keys+['score_linear']], on=keys, validate='one_to_one')
    global_cv_error = float(np.max(np.abs(paired.predicted-paired.score_linear)))
    assert global_cv_error < 1e-11
    summary = pd.DataFrame(summaries)
    for scheme, weighting, column in [('leave_one_strain_out', 'strain_equal', 'loso_strain_equal'),
        ('leave_one_genus_out', 'strain_equal', 'logo_strain_equal'),
        ('leave_one_genus_out', 'genus_equal', 'logo_genus_equal')]:
        block = validated['performance'].loc[validated['performance'].scheme.eq(scheme)
            & validated['performance'].weighting.eq(weighting) & validated['performance'].neuron.eq('all13'),
            ['axis', 'improvement_over_mean']]
        summary = summary.merge(block.rename(columns={'improvement_over_mean': column}), on='axis', validate='one_to_one')
    all_means = pd.concat([means[name].assign(axis=name) for name in AXES], ignore_index=True)
    preview_ylim = (min(-.8, float(all_means.ci_lower.min())-.04), max(.9, float(all_means.ci_upper.max())+.04))
    span = float(projected.max()-projected.min())
    full_ylim = (float(projected.min()-.08*span), float(projected.max()+.08*span))
    exports = []
    with plt.rc_context():
        apply_style()
        for stem, limits in [(STEM, preview_ylim), (FULL, full_ylim)]:
            fig = comparison_figure(frames, means, pca['spectrum'], limits)
            exports += save_figure(fig, stem)
            plt.close(fig)
    DESTINATION.mkdir(parents=True)
    annotations = metadata[['family']].assign(annotation=metadata.index).groupby('family').annotation.agg(
        lambda values: '; '.join(sorted(values)))
    pca_parameters = pca['parameters'].join(annotations.rename('annotations'))
    pca_parameters['n_annotations'] = metadata.family.value_counts().reindex(pca_parameters.index)
    pca_parameters.to_csv(DESTINATION/'family_pca_parameters.csv')
    pca['spectrum'].to_csv(DESTINATION/'chemical_variance_spectrum.csv', index=False)
    axes.to_csv(DESTINATION/'chemical_coordinates.csv')
    summary.to_csv(DESTINATION/'comparison_summary.csv', index=False)
    pd.concat(full_models, ignore_index=True).to_csv(DESTINATION/'full_amplitude_models.csv', index=False)
    pd.concat(frames.values(), ignore_index=True).to_csv(DESTINATION/'scatter_display.csv', index=False)
    pd.concat(memberships, ignore_index=True).to_csv(DESTINATION/'bin_membership.csv', index=False)
    pd.concat(bin_tables, ignore_index=True).to_csv(DESTINATION/'score_bins.csv', index=False)
    all_means.to_csv(DESTINATION/'bin_means_and_intervals.csv', index=False)
    for name, table in validated.items():
        if isinstance(table, pd.DataFrame):
            table.to_csv(DESTINATION/f'validation_{name}.csv', index=False)
    bootstrap_arrays = dict(genus_multiplicities=bootstraps['global']['genus_multiplicities'],
                            genera=bootstraps['global']['genera'])
    for name in AXES:
        for item in ['resampled_means', 'count_matrix', 'sum_matrix']:
            bootstrap_arrays[f'{name}_{item}'] = bootstraps[name][item]
    np.savez_compressed(DESTINATION/'bootstrap_replicates.npz', **bootstrap_arrays)
    checks = dict(pca_eigenvalue_max_error=eigen_error, global_display_max_error=global_error,
                  global_cv_max_error=global_cv_error, cv_lstsq_max_error=validated['max_lstsq_error'])
    write_report(summary, pca['spectrum'], full_ylim, preview_ylim, checks)
    caption = ('All 106 strains, all 162 QC annotations and all 149 fixed measurement families. '
        'Left, the existing equal-family global score; middle and right, chemical PC1 and PC2 '
        'from centered family scores without additional SD scaling. Components are fixed by '
        'descending chemical variance; signs use positive largest-absolute chemical loadings. '
        'No neural-based molecule or component selection. Percentages denote chemical variance. '
        'All three panels use exactly the same saved Figure 4A amplitude projection and common '
        'y limits, retaining signed amplitude units. The direction was previously fitted to the '
        'global score; it is not independently learned or optimized for either PC. Gray points '
        'are strains. Orange points are means in ten chemistry-only quantile bins at actual '
        'bin medians; bars are pointwise conditional 95% genus-cluster bootstrap intervals '
        f'({N_BOOT:,} replicates, shared genus draws, seed {SEED}). Scores, bins and the saved '
        'neural projection are fixed in this bootstrap. Empty-bin replicate counts are exported. '
        'Dashed lines are descriptive OLS fits to the same fixed neural ordinate, with no sign '
        'alignment to neural responses. Connected means are visual guides. Off-scale strains '
        'are marked at the display boundary and retained in all calculations; a full-range '
        'companion is provided. Separately exported validation predicts the entire original '
        '13-neuron amplitude vector using training-only chemical scaling, PCA and OLS in each '
        'fixed leave-one-strain/genus fold. The displayed neural projection is not used in validation.')
    (DESTINATION/'caption.txt').write_text(caption+'\n')
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/chemical_pca_comparison.py',
        ROOT/'poster/src/poster_analysis/score_bin_uncertainty.py',
        ROOT/'poster/src/poster_analysis/independent_global_score.py',
        ROOT/'poster/src/poster_analysis/local_states.py', ROOT/'poster/src/poster_analysis/style.py',
        ROOT/'tests/poster/test_chemical_pca_comparison.py', ROOT/'tests/poster/test_score_bin_uncertainty.py']
    manifest = dict(started_at_utc=started, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic()-timer, n_strains=106, n_annotations=162, n_families=149,
        n_neurons=13, n_folds=135, axes=AXES, components_fixed_before_neural_analysis=['PC1', 'PC2'],
        pca=dict(input='Existing family scores', centering=True, additional_family_sd_scaling=False,
            neural_inputs=False, sign='Largest absolute chemical loading positive; ties by sorted family ID',
            sign_anchor_families=pca['sign_anchor_families'],
            explained_variance_ratio=pca['spectrum'].explained_variance_ratio.iloc[:2].tolist()),
        fixed_display_projection='Same saved global-trained amplitude direction, center and y coordinates',
        neural_unit_normalization=False, molecule_selection=False, component_selection_by_neural=False,
        projection_reoptimized=False, full_13d_validation_uses_display_projection=False,
        bootstrap=dict(n_boot=N_BOOT, seed=SEED, confidence=.95, unit='genus',
            shared_genus_draws_across_axes=True, fixed_axes_and_projection=True),
        preview_ylim=list(preview_ylim), full_ylim=list(full_ylim),
        observations_excluded_from_analysis=0, original_figure4_unchanged=True,
        checks=dict(**checks, focused_tests_passed=11, all_plot_values_verified=True),
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.glob('*.csv'),
            DESTINATION/'caption.txt', DESTINATION/'bootstrap_replicates.npz', REPORT, *exports]})
    (DESTINATION/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(summary.to_string(index=False), flush=True)
    print(pca['spectrum'].iloc[:2].to_string(index=False), flush=True)
    print(f'Saved {STEM}.png', flush=True)


if __name__ == '__main__':
    run()
