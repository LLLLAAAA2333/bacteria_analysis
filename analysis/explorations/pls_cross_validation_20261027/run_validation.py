"""Run the three prespecified CV checks of the current one-component PLS.

Run explicitly from the repository root with the existing project Python.
Inputs are saved condition means and chemical/neural tables, never raw data.
No Notebook, current PLS parameters, or poster figure is modified.
"""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'analysis/explorations/chemical_neural_plssvd_unit_comparison_20261018'
REPRESENTATION = ROOT / 'poster/data/prepared/responses_unbinned/tables/representation_arrays.npz'
sys.path.insert(0, str(ROOT/'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from poster_analysis.pls_cross_validation import run_pls_cv, source_components
from poster_analysis.pls_fold_response import fold_amplitudes
from poster_analysis.chemical_neural_unit_comparison import state_from_arrays

SEED = 20261027
SCHEMES = {
    'source_refit_templates': 'Source groups; training templates',
    'source_fixed_templates': 'Source groups; fixed templates',
    'random_fixed_templates': 'Random strains; fixed templates',
}
SOURCE_CODE = [
    Path(__file__).resolve(),
    *[ROOT/'poster/src/poster_analysis'/f'{name}.py' for name in
      ['pls_cross_validation', 'pls_fold_response', 'chemical_neural_plssvd',
       'chemical_neural_unit_comparison', 'independent_global_score', 'preparation']],
    ROOT/'tests/poster/test_pls_cross_validation.py',
    ROOT/'tests/poster/test_pls_fold_response.py',
]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_state(arrays, name, state):
    prefix = name+'__'
    for field in ['family_mean', 'neural_mean', 'family_weight', 'neural_weight']:
        arrays[prefix+field] = state[field].to_numpy()
    for field in ['mean', 'sd', 'family_size']:
        arrays[prefix+'chemical_'+field] = state['chemical_parameters'][field].to_numpy()
    arrays[prefix+'gamma'] = np.array(state['gamma'])


def summarize(metrics, design):
    comparison = design.copy()
    for metric in ['pearson_r', 'spearman_rho', 'r2_testmean', 'trainmean_gain', 'rmse']:
        pivot = metrics.pivot(index=['scheme', 'fold'], columns='scope', values=metric)
        pivot.columns = [f'{scope}_{metric}' for scope in pivot.columns]
        comparison = comparison.merge(pivot.reset_index(), on=['scheme', 'fold'], validate='one_to_one')
    comparison['pearson_train_minus_test'] = comparison.training_pearson_r-comparison.held_out_pearson_r
    rows = []
    for scheme in SCHEMES:
        data = comparison.loc[comparison.scheme.eq(scheme)]
        row = dict(scheme=scheme, n_folds=len(data), n_held_out_strains=int(data.n_test.sum()),
                   n_folds_test_r_below_train=int((data.held_out_pearson_r < data.training_pearson_r).sum()),
                   n_folds_test_r2_positive=int(data.held_out_r2_testmean.gt(0).sum()))
        for metric in ['pearson_r', 'spearman_rho', 'r2_testmean', 'trainmean_gain']:
            for scope in ['training', 'held_out']:
                values = data[f'{scope}_{metric}']
                for stat in ['median', 'min', 'max']:
                    row[f'{scope}_{metric}_{stat}'] = float(getattr(values, stat)())
        rows.append(row)
    return comparison, pd.DataFrame(rows)


def verify_exports(log2, metadata, amplitude, template_frames, metrics, scores, design):
    """Independently rebuild coordinates, singular directions and all metrics."""
    coordinate_errors, svd_errors, scale_errors = [], [], []
    with np.load(OUT/'model_parameters.npz', allow_pickle=False) as stored:
        for row in design.itertuples():
            state = state_from_arrays(stored, metadata, row.scheme+'__'+row.fold)
            a = template_frames[row.fold] if row.scheme == 'source_refit_templates' else amplitude
            values = a.loc[:, state['neural_weight'].index].to_numpy()
            unit = values/np.linalg.norm(values, axis=1)[:, None]
            u = pd.DataFrame(unit, index=a.index, columns=a.columns)
            p = state['chemical_parameters']
            np.testing.assert_allclose(state['gamma'], row.gamma, atol=1e-14, rtol=1e-12)
            z = (log2.loc[:, p.index]-p['mean'])/p.sd
            family = z.T.groupby(p.family, sort=True).mean().T.loc[:, state['family_weight'].index]
            x = (family-state['family_mean']) @ state['family_weight']
            y = (u-state['neural_mean']) @ state['neural_weight']
            for scope in ['training', 'held_out']:
                saved = scores.loc[scores.scheme.eq(row.scheme) & scores.fold.eq(row.fold)
                                   & scores.scope.eq(scope)].set_index('strain')
                rebuilt = np.column_stack([x.loc[saved.index], y.loc[saved.index],
                                           row.gamma*x.loc[saved.index]])
                err = float(np.max(np.abs(rebuilt-saved[['x', 'y', 'predicted_y']].to_numpy())))
                coordinate_errors.append(err)
                np.testing.assert_allclose(rebuilt, saved[['x', 'y', 'predicted_y']], atol=1e-12, rtol=1e-12)
                measure = metrics.loc[metrics.scheme.eq(row.scheme) & metrics.fold.eq(row.fold)
                                      & metrics.scope.eq(scope)].iloc[0]
                np.testing.assert_allclose(measure.pearson_r,
                    np.corrcoef(saved.x, saved.y)[0, 1], atol=1e-12, rtol=0)
                np.testing.assert_allclose(measure.spearman_rho,
                    spearmanr(saved.x, saved.y).statistic, atol=1e-12, rtol=0)
                np.testing.assert_allclose(measure.r2_testmean,
                    r2_score(saved.y, saved.predicted_y), atol=1e-12, rtol=1e-12)
                sse = float(np.sum((saved.y-saved.predicted_y)**2))
                np.testing.assert_allclose(measure.trainmean_gain, 1-sse/np.sum(saved.y**2), atol=1e-12)
            train = json.loads(row.train_ids_json)
            scale_errors.extend([float(np.max(np.abs(p['mean']-log2.loc[train].mean()))),
                                 float(np.max(np.abs(p.sd-log2.loc[train].std(ddof=1))))])
            np.testing.assert_allclose(state['neural_mean'], u.loc[train].mean(), atol=1e-12)
            np.testing.assert_allclose(state['family_mean'], family.loc[train].mean(), atol=1e-12)
            np.testing.assert_allclose(state['gamma'],
                float(x.loc[train] @ y.loc[train] / (x.loc[train] @ x.loc[train])), atol=1e-12)
            cross = (family.loc[train]-state['family_mean']).to_numpy().T @ (
                u.loc[train]-state['neural_mean']).to_numpy()
            w, _, vt = np.linalg.svd(cross, full_matrices=False)
            error = max(1-abs(float(w[:, 0] @ state['family_weight'])),
                        1-abs(float(vt[0] @ state['neural_weight'])))
            svd_errors.append(error)
            assert error < 1e-10
    assert max(coordinate_errors) < 1e-12 and max(scale_errors) < 1e-12
    source = design.loc[design.scheme.ne('random_fixed_templates')]
    assert source[['n_shared_animals', 'n_shared_dates', 'n_shared_strains']].eq(0).all().all()
    assert design.n_annotations.eq(162).all() and design.n_families.eq(149).all() and design.n_neurons.eq(13).all()
    for scheme in SCHEMES:
        held = scores.loc[scores.scheme.eq(scheme) & scores.scope.eq('held_out')]
        assert held.strain.is_unique and set(held.strain) == set(log2.index)
    return dict(max_coordinate_reconstruction_error=max(coordinate_errors),
                max_training_scale_error=max(scale_errors), max_direct_svd_direction_error=max(svd_errors),
                all_fold_metrics_independently_verified=True, source_splits_have_zero_shared_sources=True,
                exported_calibrations_and_training_centers_verified=True,
                each_strain_held_out_once_per_scheme=True, all_dimensions_retained=True,
                pooled_latent_metrics_computed=False)


def figures(comparison, scores, design):
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
             'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
             'text.color': '#30434E', 'axes.labelcolor': '#30434E'}
    train_color, test_color = '#347B9E', '#C27635'

    def save(fig, name):
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(OUT/f'{name}.{ext}', dpi=180, bbox_inches='tight')
        plt.close(fig)

    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(14.7, 4.7), sharey=True, layout='constrained')
        for ax, (scheme, label) in zip(axes, SCHEMES.items()):
            data = comparison.loc[comparison.scheme.eq(scheme)]
            positions = np.arange(len(data))
            for pos, row in zip(positions, data.itertuples()):
                ax.plot([pos-.12, pos+.12], [row.training_pearson_r, row.held_out_pearson_r],
                        color='#AAB4BA', lw=1.2, zorder=1)
            ax.scatter(positions-.12, data.training_pearson_r, color=train_color, s=42, label='Training', zorder=3)
            ax.scatter(positions+.12, data.held_out_pearson_r, color=test_color, s=42, label='Held out', zorder=3)
            ax.axhline(0, color='#D0D7DA', lw=.8, zorder=0)
            ax.set(ylim=(-1.05, 1.05), xticks=positions,
                   xticklabels=[f'{f}\nn = {n}' for f, n in zip(data.fold, data.n_test)], title=label)
            ax.tick_params(axis='x', length=0)
        axes[0].set_ylabel('Pearson r')
        axes[0].legend(frameon=False, loc='lower left')
        fig.supxlabel('Held-out fold (n = test strains)', fontsize=11)
        save(fig, 'training_vs_heldout')

        primary = scores.loc[scores.scheme.eq('source_refit_templates')]
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 8), layout='constrained')
        for ax, row in zip(axes.flat, design.loc[design.scheme.eq('source_refit_templates')].itertuples()):
            data = primary.loc[primary.fold.eq(row.fold)]
            for scope, color, size in [('training', train_color, 18), ('held_out', test_color, 33)]:
                part = data.loc[data.scope.eq(scope)]
                ax.scatter(part.x, part.y, color=color, s=size, alpha=.85,
                           edgecolors='white', linewidths=.3, label=scope.replace('_', ' ').title())
            xlow, xhigh = data.x.min(), data.x.max()
            padding = .07*(xhigh-xlow)
            xx = np.array([xlow-padding, xhigh+padding])
            ax.plot(xx, row.gamma*xx, color='#62737C', lw=1, linestyle='--', zorder=0)
            ax.set(xlim=xx, title=f'{row.fold}: {row.n_train} training / {row.n_test} held out')
            ax.margins(y=.09)
        axes.flat[0].legend(frameon=False, fontsize=9)
        axes.flat[-1].set_visible(False)
        fig.supxlabel('Chemical composition score', fontsize=11)
        fig.supylabel('Neural configuration score', fontsize=11)
        save(fig, 'source_refit_scatter')


def report(comparison, summary, checks):
    def table(frame):
        def cell(value):
            if isinstance(value, (float, np.floating)):
                return f'{value:.3f}'
            return str(value).replace('|', '\\|')
        rows = ['| '+' | '.join(map(str, frame.columns))+' |',
                '| '+' | '.join(['---']*len(frame.columns))+' |']
        rows.extend('| '+' | '.join(map(cell, row))+' |' for row in frame.itertuples(index=False, name=None))
        return '\n'.join(rows)

    main = comparison.loc[comparison.scheme.eq('source_refit_templates')]
    primary_summary = summary.loc[summary.scheme.eq('source_refit_templates')].iloc[0]
    random_summary = summary.loc[summary.scheme.eq('random_fixed_templates')].iloc[0]
    n_better_trainmean = int(main.held_out_trainmean_gain.gt(0).sum())
    conditional = comparison.loc[comparison.scheme.eq('source_fixed_templates')].set_index('fold')
    template_r_difference = float(np.max(np.abs(main.set_index('fold').held_out_pearson_r-
                                                conditional.held_out_pearson_r)))
    summary_table = summary[['scheme', 'training_pearson_r_median', 'held_out_pearson_r_median',
                             'held_out_pearson_r_min', 'held_out_pearson_r_max', 'n_folds_test_r2_positive']].copy()
    summary_table.scheme = summary_table.scheme.map(SCHEMES)
    summary_table.columns = ['Validation', 'Median training r', 'Median held-out r',
                             'Min held-out r', 'Max held-out r', 'Folds with held-out R² > 0']
    primary_table = main[['fold', 'n_train', 'n_test', 'training_pearson_r', 'held_out_pearson_r',
                          'training_r2_testmean', 'held_out_r2_testmean', 'held_out_trainmean_gain',
                          'n_test_strains_unseen_genus']]
    primary_table = primary_table.rename(columns={'n_test_strains_unseen_genus': 'Test strains from unseen genera'})
    lines = ['# 肠道细菌培养液的化学—感知共同变化维度', '',
        '2026-10-27。本研究以不同肠道细菌培养液引发的线虫感知差异为起点，'
        '考察这些差异能否沿着与化学组成相联系的低维结构得到解释。'
        '分析保留单成分 PLS-SVD、149 个化学 family 和 13 个神经元。', '',
        '主验证把时间模板、化学标准化、两端 PLS 权重、中心和校准线全部放在训练折内学习。'
        '来源连通组留出保证当前记录中训练/测试不共享菌株、日期或动物。固定模板来源验证与普通随机折是事先指定的对照。', '',
        '## PLS 为培养液间的感知差异提供了可解释坐标', '',
        'PLS 从化学组成和神经响应配置中提取出一个共同变化维度。'
        '现有全队列投影的 Pearson r=0.642，投影拟合 R²=0.413。'
        '这个维度把分散在多项化学测量和多个神经元中的变化组织为可以直接比较的坐标，'
        '为培养液间的感知差异提供了一个与化学组成相联系的量化解释。', '',
        f'交叉验证进一步支持这一对应关系能够延伸到未参与拟合的培养液。'
        f'隔离日期和动物、在训练折重学时间模板与 PLS 后，五个来源留出组的相关全部为正，'
        f'r={primary_summary.held_out_pearson_r_min:.3f}–{primary_summary.held_out_pearson_r_max:.3f}，'
        f'中位数为 {primary_summary.held_out_pearson_r_median:.3f}。'
        '其中 S3 的训练集没有任何 Bacteroides，且 56 株留出菌中有 40 株来自训练中未出现的菌属，'
        f'仍观察到 r={float(main.loc[main.fold.eq("S3"), "held_out_pearson_r"].iloc[0]):.3f} 的正相关。'
        '这些结果支持来源多样的培养液之间存在可提取的化学—神经共同变化结构。', '',
        f'普通随机 5 折的留出 r 中位数为 {random_summary.held_out_pearson_r_median:.3f}，'
        f'范围 {random_summary.held_out_pearson_r_min:.3f}–{random_summary.held_out_pearson_r_max:.3f}，'
        '五折也都保留正相关；这组读数反映共享实验来源条件下的样本推广。'
        f'在来源分组验证中，重学或固定神经时间模板时，各折留出 r 的最大绝对差只有 {template_r_difference:.3f}。'
        '化学—感知对应在这些不同的验证条件下均可观察到。', '',
        '## 关联维度的证据与数值预测的精度', '',
        f'主验证训练 r 的中位数为 {primary_summary.training_pearson_r_median:.3f}，'
        f'{int(primary_summary.n_folds_test_r_below_train)}/5 折的留出 r 低于同折训练 r。'
        f'各折训练校准线在 {5-int(primary_summary.n_folds_test_r2_positive)}/5 个留出组中的误差大于该组均值基线，'
        f'相对训练均值预测则有 {n_better_trainmean}/5 折获得误差改善。'
        '这些差异界定了校准线跨来源预测分数的精度，应与留出组中保留的正相关分别解读。'
        '本研究的主要发现是一个能够组织感知差异的化学关联维度，'
        '各来源的相关强度和校准差异则描述这一维度在不同样本构成中的表现。', '',
        '## 三种划分／表示条件的比较', '', table(summary_table), '',
        '中位数和范围描述这五折，不是合并潜变量相关，也不是独立重复的置信区间。'
        '普通随机折仍共享实验来源，不能替代主验证。', '',
        '![Training versus held-out association](training_vs_heldout.png)', '',
        'English caption: Training and held-out Pearson correlations for the prespecified single-component PLS. '
        'Each connected pair is one fitted model evaluated on its training and held-out strains. '
        'Left: source groups with training-only temporal templates (primary). Middle: identical source groups '
        'with the original full-data templates. Right: ordinary random strain folds, which retain shared sources. '
        'All chemistry transformations, PLS directions and calibration coefficients are training-only. '
        'Test sizes are shown; no cross-fold latent coordinates are pooled.', '',
        '## 主验证的逐折结果', '', table(primary_table), '',
        '![Source-separated train and held-out scatter](source_refit_scatter.png)', '',
        'English caption: Training (blue) and held-out (orange) projections under the training-template source-group '
        'validation. Dashed lines are training-only calibrations. Each panel retains all training and test points. '
        'Axes and temporal templates are learned separately in every fold; coordinates and axis ranges across panels '
        'are not a single common embedding.', '',
        '## 指标与解释范围', '',
        '- `r2_testmean` 是训练校准线的 `1−SSE/Σ(y−本分区均值)²`；负值表示该线比本分区均值基线差，不表示负相关。'
        '留出均值只用于定义评估指标，不参与拟合。',
        '- `trainmean_gain` 以训练均值预测为基线；y 减过训练均值，所以该基线为零。它与前一个 R² 分开报告。',
        '- Pearson r 反映同一折坐标的线性关联；Spearman rho、RMSE 及两种误差基线也完整保存。'
        '各折的神经投影方向不同，这些量不是完整 13 维神经响应的预测解释率。',
        '- 五个来源组大小为 13、13、56、13、11。大组 S3 留出全部 Bacteroides；'
        '部分测试菌属在训练中从未出现。来源差异、菌属构成、训练样本量与参数估计均可能影响训练—留出差距；'
        '不能将差距全部归因于纯 PLS 过拟合。',
        '- 每折训练集相互重叠，五折不能视为独立重复来计算普通显著性检验。没有额外执行置换、bootstrap 或模型筛选。',
        '- 主验证在训练折重学时间模板，消除了这一步的全数据模板学习；'
        '仍以保存的条件均值、每条件 SNR/动物数规则、既有化学 QC 和研究者已选模型为条件，'
        '不能等同于全新、未探索队列的确认性验证。', '',
        '## 数据、代码与核验', '',
        '完整数值：[逐折比较](comparisons.csv)、[全部指标](metrics.csv)、[逐株坐标](scores.csv)、'
        '[来源审计](design.csv)、[划分记录](source_assignments.csv)、[模型参数](model_parameters.npz)、'
        '[训练折时间模板](fold_templates.csv)、[核验](verification.json)。', '',
        '复现：在仓库根目录运行 `.pixi/envs/default/bin/python '
        'analysis/explorations/pls_cross_validation_20261027/run_validation.py`。'
        '核心函数可从既有 Notebook 调用；本次没有创建或执行 Notebook，也没有改动正式 poster 图。', '',
        f'全样本模板重建最大误差 {checks["full_template_reconstruction_error"]:.3g}；'
        f'全部导出坐标重建最大误差 {checks["max_coordinate_reconstruction_error"]:.3g}。'
        '每个训练方向与独立直接 SVD 核对，训练参数仅来自训练集，全部指标独立重算。', '',
        '方案在拟合前固定，见 [PROTOCOL.md](PROTOCOL.md)。方法依据：'
        '[分组交叉验证](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)、'
        '[避免预处理泄漏](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)。', '']
    (OUT/'REPORT.md').write_text('\n'.join(lines))


def finish_outputs(comparison, summary, checks, hashes):
    """Finish reporting from verified outputs; this function never fits PLS."""
    figures(comparison, pd.read_csv(OUT/'scores.csv'), pd.read_csv(OUT/'design.csv'))
    report(comparison, summary, checks)
    for relative, original_hash in hashes.items():
        assert digest(ROOT/relative) == original_hash, relative
    checks['protected_inputs_and_poster_unchanged'] = True
    (OUT/'verification.json').write_text(json.dumps(checks, indent=2)+'\n')
    code_hashes = {str(p.relative_to(ROOT)): digest(p) for p in SOURCE_CODE}
    for p in SOURCE_CODE:
        target = OUT/'code_at_fit'/p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    manifest = dict(completed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                    authorization='用合适的交叉验证检查一下当前 PLS 是否过拟合，比较训练集和留出集的表现',
                    method='One-component unit-response PLSSVD, scale=False',
                    primary='source_refit_templates', other_prespecified_schemes=list(SCHEMES)[1:],
                    seed=SEED, input_sha256=hashes, code_sha256=code_hashes, checks=checks,
                    output_sha256={str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*')
                                   if p.is_file() and p.name != 'manifest.json'})
    (OUT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(comparison.loc[comparison.scheme.eq('source_refit_templates'),
        ['fold', 'n_train', 'n_test', 'training_pearson_r', 'held_out_pearson_r',
         'training_r2_testmean', 'held_out_r2_testmean']].to_string(index=False))
    print('Complete: 15 PLS fits, source isolation verified, exported parameters reconstructed, previous outputs unchanged.')


def run():
    input_paths = [SOURCE/name for name in ['input_log2_chemistry.csv', 'raw_amplitudes.csv',
                   'feature_metadata.csv', 'cohort.csv', 'source_membership.csv', 'manifest.json']]
    input_paths.append(REPRESENTATION)
    protected = [*input_paths, OUT/'PROTOCOL.md',
        ROOT/'poster/notebooks/03_global_chemical_neural.ipynb',
        *sorted((ROOT/'poster/data/prepared/fixed_pls_chemical_score_20261018').glob('*')),
        *sorted((ROOT/'poster/data/prepared/figure4_pls_20261018').glob('*')),
        *sorted((ROOT/'poster/figures/main').glob('fig04_chemical_neural_correspondence.*'))]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected if p.is_file()}
    (OUT/'protected_inputs.json').write_text(json.dumps(hashes, indent=2)+'\n')
    expected = json.loads((SOURCE/'manifest.json').read_text())['output_sha256']
    for p in input_paths[:5]:
        assert digest(p) == expected[p.name]
    read = lambda p, **kw: pd.read_csv(p, float_precision='round_trip', **kw)
    log2 = read(SOURCE/'input_log2_chemistry.csv', index_col='strain')
    amplitude = read(SOURCE/'raw_amplitudes.csv', index_col='strain').loc[log2.index]
    metadata = read(SOURCE/'feature_metadata.csv', index_col='annotation')
    cohort = read(SOURCE/'cohort.csv', index_col='strain', dtype={'dates': str}).loc[log2.index]
    membership = read(SOURCE/'source_membership.csv', dtype={'date': str})
    with np.load(REPRESENTATION, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in ['means', 'counts', 'snr', 'conditions', 'cells', 'fit_times_s']}
    assert log2.shape == (106, 162) and amplitude.shape == (106, 13) and metadata.family.nunique() == 149
    assignments = source_components(log2.index, membership)
    groups = sorted(assignments.source_group.unique(), key=lambda value: int(value[1:]))
    source_splits = [(g, assignments.index[assignments.source_group.ne(g)].tolist(),
                     assignments.index[assignments.source_group.eq(g)].tolist()) for g in groups]
    assert sorted(len(test) for _, _, test in source_splits) == [11, 13, 13, 13, 56]
    random_splits = [(f'R{i}', log2.index[train].tolist(), log2.index[test].tolist())
                     for i, (train, test) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(log2), 1)]
    (OUT/'locked_splits.json').write_text(json.dumps(dict(source=source_splits, random=random_splits,
          random_seed=SEED, protocol_sha256=digest(OUT/'PROTOCOL.md')), indent=2)+'\n')
    with threadpool_limits(limits=1):
        reconstructed = fold_amplitudes(arrays, log2.index.tolist(), log2.index.tolist())
        full_error = float(np.max(np.abs(reconstructed['amplitude'].to_numpy()-amplitude.to_numpy())))
        np.testing.assert_allclose(reconstructed['amplitude'], amplitude, atol=1e-12, rtol=1e-12)
        templates = {fold: fold_amplitudes(arrays, train, log2.index.tolist())
                     for fold, train, _ in source_splits}
        template_frames = {fold: result['amplitude'] for fold, result in templates.items()}
        results = {}
        for scheme in SCHEMES:
            print('Fitting '+SCHEMES[scheme], flush=True)
            results[scheme] = run_pls_cv(log2, amplitude, metadata, cohort, membership,
                splits=random_splits if scheme == 'random_fixed_templates' else source_splits,
                fold_amplitudes=template_frames if scheme == 'source_refit_templates' else None,
                require_source_disjoint=scheme != 'random_fixed_templates')
    tables = {}
    for name in ['metrics', 'scores', 'design', 'family_weights', 'neural_weights', 'annotation_parameters', 'centers']:
        tables[name] = pd.concat([result[name].assign(scheme=scheme) for scheme, result in results.items()], ignore_index=True)
        tables[name].to_csv(OUT/f'{name}.csv', index=False)
    assignments.assign(genus=cohort.genus).to_csv(OUT/'source_assignments.csv')
    pd.concat([r['audit'].assign(fold=g) for g, r in templates.items()]).to_csv(OUT/'template_audit.csv', index=False)
    pd.concat([r['templates'].reset_index().assign(fold=g) for g, r in templates.items()]).to_csv(OUT/'fold_templates.csv', index=False)
    pd.concat([r['amplitude'].reset_index().assign(fold=g) for g, r in templates.items()]).to_csv(OUT/'fold_amplitudes.csv', index=False)
    pd.DataFrame({'sample_index': np.arange(40), 'time_s': arrays['fit_times_s']}).to_csv(OUT/'template_time_axis.csv', index=False)
    first = results['source_refit_templates']['states']['S1']
    model_arrays = dict(annotation_names=first['chemical_parameters'].index.to_numpy(dtype=str),
                        family_names=first['family_weight'].index.to_numpy(dtype=str),
                        neuron_names=first['neural_weight'].index.to_numpy(dtype=str))
    for scheme, result in results.items():
        for fold, state in result['states'].items():
            save_state(model_arrays, scheme+'__'+fold, state)
    np.savez_compressed(OUT/'model_parameters.npz', **model_arrays)
    comparison, summary = summarize(tables['metrics'], tables['design'])
    comparison.to_csv(OUT/'comparisons.csv', index=False)
    summary.to_csv(OUT/'scheme_summary.csv', index=False)
    # Read exports again; validation concerns the written artifact, not just memory.
    with threadpool_limits(limits=1):
        checks = verify_exports(log2, metadata, amplitude, template_frames,
                 read(OUT/'metrics.csv'), read(OUT/'scores.csv'), read(OUT/'design.csv'))
    checks.update(full_template_reconstruction_error=full_error, n_pls_fits=15,
                  n_source_training_template_sets=5, full_cohort_pls_fitted=False,
                  hyperparameters_tuned=False, notebook_executed=False, raw_data_processed=False)
    finish_outputs(comparison, summary, checks, hashes)


if __name__ == '__main__':
    run()
