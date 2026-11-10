"""Render an observed trend summary without refitting or changing the score.

    .pixi/envs/default/bin/python poster/scripts/render_independent_score_binned_heatmap.py
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'poster/src'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from poster_analysis.binned_score_display import binned_neural_means, neuron_trend_order, plot_binned_neural_means
from poster_analysis.constants import NEURONS
from poster_analysis.provenance import digest
from poster_analysis.style import apply_style, save_figure

N_BINS = 10
TARGETS = ['a']
DESTINATION = ROOT/'poster/data/prepared/independent_global_score_amplitude_binned10_20261017'
STEM = ROOT/'poster/figures/supporting/fig04_independent_global_score_amplitude_binned10'
REPORT = ROOT/'poster/docs/independent_global_score_amplitude_display_20261017.md'


def run():
    if DESTINATION.exists() or REPORT.exists() or STEM.with_suffix('.png').exists():
        raise FileExistsError('Preserve existing display; explicitly choose a new output path')
    source = ROOT/'poster/data/prepared/independent_global_score_20261017'
    manifest = json.loads((source/'manifest.json').read_text())
    paths = [source/f'display_{target}.csv' for target in TARGETS]
    for path in paths:
        assert digest(path) == manifest['output_sha256'][str(path.relative_to(ROOT))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in [*paths, source/'manifest.json']}
    frames = {target: pd.read_csv(source/f'display_{target}.csv') for target in TARGETS}
    for target in TARGETS[1:]:
        pd.testing.assert_frame_equal(frames[TARGETS[0]][['strain', 'chemical_score']], frames[target][['strain', 'chemical_score']])
    tables, outputs, memberships, bin_tables = {}, [], [], []
    DESTINATION.mkdir(parents=True)
    for target, frame in frames.items():
        membership, bins, table = binned_neural_means(frame, N_BINS)
        memberships.append(membership)
        bin_tables.append(bins)
        tables[target] = table
        table.to_csv(DESTINATION/f'neural_summary_{target}.csv', index=False)
        # Independently reconstruct every plotted mean from its source strains.
        source_values = frame.set_index('strain')[[f'observed_{n}' for n in NEURONS]]
        for row in table.itertuples(index=False):
            ids = membership.loc[membership.score_bin.eq(row.score_bin), 'strain']
            expected = source_values.loc[ids, f'observed_{row.neuron}'].mean()
            np.testing.assert_allclose(row.mean, expected, atol=1e-12)
            np.testing.assert_allclose(row.mean_deviation, expected-source_values[f'observed_{row.neuron}'].mean(), atol=1e-12)
    for membership, bins in zip(memberships[1:], bin_tables[1:]):
        pd.testing.assert_frame_equal(memberships[0], membership)
        pd.testing.assert_frame_equal(bin_tables[0], bins)
    memberships[0].to_csv(DESTINATION/'bin_membership.csv', index=False)
    bin_tables[0].to_csv(DESTINATION/'score_bins.csv', index=False)
    neuron_orders, order_tables = {}, []
    for target in TARGETS:
        ordered = neuron_trend_order(tables[target])
        neuron_orders[target] = ordered.neuron.tolist()
        assert set(neuron_orders[target]) == set(NEURONS) and len(neuron_orders[target]) == len(NEURONS)
        assert ordered.spearman_rho.dropna().is_monotonic_decreasing
        order_tables.append(ordered.assign(target=target))
    pd.concat(order_tables, ignore_index=True).to_csv(DESTINATION/'neuron_order.csv', index=False)
    with plt.rc_context():
        apply_style()
        fig, axes, artists = plot_binned_neural_means(tables, bin_tables[0], neuron_orders=neuron_orders)
        for target, ax, artist in zip(TARGETS, axes, artists):
            expected = tables[target].pivot(index='neuron', columns='score_bin', values='mean_deviation').loc[neuron_orders[target]]
            np.testing.assert_array_equal(artist.get_array(), expected.to_numpy())
            assert [tick.get_text() for tick in ax.get_yticklabels()] == neuron_orders[target]
            assert artist.get_clim()[0] <= expected.to_numpy().min() and artist.get_clim()[1] >= expected.to_numpy().max()
        outputs = save_figure(fig, STEM)
        plt.close(fig)
    counts = ', '.join(str(int(n)) for n in bin_tables[0].n_strains)
    caption = (f'All 106 strains grouped into {N_BINS} equal-count bins of the same neural-independent chemical score '
        f'({counts} strains). Columns show bin median scores; equal-width columns have unequal score ranges. Every cell is an observed within-bin mean '
        'minus that neuron\'s full-cohort mean, retaining signed amplitude a in delta F/F0. '
        'All 13 neurons are retained and ordered by descending Spearman correlation between '
        'the ten bin means and bin median score; ties use the original neuron order. Positive trends are above '
        'negative trends. This ordering is descriptive, '
        'not a significance test. No neuron SD scaling, smoothing, model-predicted values or '
        'color clipping. No per-strain unit normalization is applied. Subtracting a fixed neuron mean preserves '
        'between-bin amplitude differences and physical units. Within-bin SD and quartiles '
        'are exported as descriptive variation, not confidence intervals. This is a descriptive view of this '
        'mixed-genus cohort, not additional held-out predictive evidence.')
    (DESTINATION/'caption.txt').write_text(caption+'\n')
    REPORT.write_text('\n'.join([
        '# 以 amplitude 为主的神经趋势热图', '',
        '2026-10-17。研究者明确选择未单位化 amplitude a 作为当前主神经目标，关注实际响应量级及神经配置；u 仅保留为历史比较。当前图只展示 a，沿用 10 箱和趋势排序。', '',
        f'![Binned observed neural means]({STEM}.png)', '',
        f'- 横轴：仅按化学 score 划分的 {N_BINS} 个等样本量分位箱，每箱 10–11 株；刻度为中位数，并列出株数。箱的数值范围不同，绘图列宽相同。',
        '- 纵轴：按箱均值与 score 箱中位数的 Spearman 相关从正到负排序，完整保留 13 个神经元；相关相同按原顺序排列。',
        '- 颜色：箱内实测 amplitude 均值减该神经元全部 106 株的均值。仅移除固定基线，保留 ΔF/F₀ 单位及箱间幅度差异；不做每株 L2 单位化或行 z-score。',
        '- a 为现有 SNR 筛选、未分箱时间模板提取的有符号系数。保留整体向量量级；系数符号仍遵循各神经元模板，不能直接等同于兴奋/抑制。',
        '- 排序只用于展示，不是显著性检验；没有重新拟合神经模板或 chemical score。',
        '- 分箱数根据本次“更细分箱”的要求设为 10，没有按趋势强弱搜索箱数或筛选神经元。排序指标和方向事先固定。',
        '- 不把系数称为行为概率或响应概率。SD、四分位数和全部分箱成员另存；它们是描述性变异，不是置信区间。',
        '- 颜色图概括组内均值，不能代替单株变异或此前的留出验证。原独立 score 的预测收益仍然很小。', '',
        f'[完整分箱数值和成员]({DESTINATION}) · [原拟合结果]({ROOT}/poster/docs/independent_global_score_results_20261017.md)', '',
        'English caption: '+caption, '']))
    assert all(digest(ROOT/name) == sha for name, sha in hashes.items())
    code = [Path(__file__), ROOT/'poster/src/poster_analysis/binned_score_display.py', ROOT/'poster/src/poster_analysis/style.py']
    result = dict(rendered_at_utc=datetime.now(timezone.utc).isoformat(), n_strains=106, n_neurons=13, n_bins=N_BINS,
        targets=TARGETS, primary_neural_target='Signed amplitude a in delta F/F0; no per-strain L2 normalization',
        investigator_decision='Use amplitude a as primary to retain actual response magnitude; u retained as historical comparison',
        binning=f'pandas.qcut of chemical score, {N_BINS} equal-count bins',
        neuron_order='Descending Spearman correlation of bin means and bin median score; ties use original order',
        neuron_orders=neuron_orders,
        statistic='Observed bin mean minus neuron full-cohort mean; original units retained',
        fitted_values_used=False, neural_refit=False, score_changed=False, row_zscore=False, color_clipping=False,
        verification='Every amplitude cell independently reconstructed; plotted matrix and row names equal export',
        input_sha256=hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        output_sha256={str(p.relative_to(ROOT)): digest(p) for p in [*DESTINATION.glob('*.csv'), DESTINATION/'caption.txt', REPORT, *outputs]})
    (DESTINATION/'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(bin_tables[0].to_string(index=False))
    print(f'All {len(TARGETS)*N_BINS*len(NEURONS)} displayed bin-neuron means and complete memberships verified.')
    print('Neuron orders:', neuron_orders)
    print(f'Saved {STEM}.png')


if __name__ == '__main__':
    run()
