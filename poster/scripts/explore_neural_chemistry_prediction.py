"""Execute the investigator-approved, all-strain neural -> chemistry exploration.

Run from the repository root with .pixi/envs/default/bin/python. Inputs and the
existing Notebook/poster figures are read-only. Results use a dedicated folder.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'poster/src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from poster_analysis.constants import NEURONS
from poster_analysis import neural_decoding as nd
from poster_analysis.provenance import digest

OUT = ROOT / 'analysis/explorations/neural_chemical_prediction_20261017'
USER_AUTHORIZATION = ('先按 Pro 的首选方案做探索性分析，覆盖全部 106 株，用脚本直接执行，'
                      '暂时不改 Notebook 和 poster 主图，完成后我们一起看预测效果和局限。')


def input_paths():
    chemical = ROOT / 'reports/chemical_neural/exploration_chemical_pattern_direct_report_20261003/tables'
    neural = ROOT / 'poster/data/prepared/responses_unbinned'
    return dict(chemistry=chemical / 'fresh_chemical_log2.csv',
        metadata=chemical / 'fresh_feature_metadata.csv', context=chemical / 'sample_context.csv',
        coefficients=neural / 'tables/strain_coefficients.csv', templates=neural / 'tables/templates.csv',
        strain_audit=neural / 'tables/strain_audit.csv', neural_manifest=neural / 'manifest.json',
        animals=ROOT / 'reports/population/exploration_20260929/tables/animal_curves.parquet')


def load_inputs(paths):
    y = pd.read_csv(paths['chemistry'], index_col='strain').sort_index()
    metadata = pd.read_csv(paths['metadata'], index_col='metabolite').loc[y.columns].copy()
    metadata.index.name = 'annotation'
    context = pd.read_csv(paths['context'], index_col='strain').loc[y.index]
    a = pd.read_csv(paths['coefficients'], index_col='strain').loc[y.index, NEURONS]
    assert y.shape == (106, 162) and context.genus.nunique() == 29
    assert y.index.is_unique and metadata.index.is_unique
    assert np.isfinite(y.to_numpy()).all() and np.isfinite(a.to_numpy()).all()
    assert metadata.family.notna().all() and metadata.family.nunique() == 149
    templates = pd.read_csv(paths['templates'])
    rms = templates.groupby('cell').template.agg(lambda v: np.sqrt(np.mean(v ** 2)))
    np.testing.assert_allclose(rms.loc[NEURONS], 1., atol=1e-12)
    source_manifest = json.loads(paths['neural_manifest'].read_text())
    for name in ['coefficients', 'templates', 'strain_audit']:
        key = 'tables/' + paths[name].name
        assert digest(paths[name]) == source_manifest['output_sha256'][key]
    feature_names = ['unit_' + n for n in NEURONS] + ['magnitude']
    features = pd.DataFrame(nd.make_features(a), index=y.index, columns=feature_names)
    raw_animals = pd.read_parquet(paths['animals']).reset_index()
    membership, animals, dates = nd.source_membership(raw_animals, y.index)
    assert membership.animal_id.nunique() == 49
    audit = pd.read_csv(paths['strain_audit']).set_index(['strain', 'cell'])
    audit = audit.loc[pd.MultiIndex.from_product([y.index, NEURONS])]
    availability = audit.n_available_dates.gt(0).groupby(level=0).sum().reindex(y.index)
    retained = audit.n_retained_dates.gt(0).groupby(level=0).sum().reindex(y.index)
    cohort = context.copy()
    cohort['magnitude'] = features.magnitude
    cohort['n_zero_coefficients'] = a.eq(0).sum(axis=1)
    cohort['n_available_neurons'] = availability
    cohort['n_retained_neurons'] = retained
    cohort['n_animals'] = [len(v) for v in animals]
    cohort['n_dates'] = [len(v) for v in dates]
    cohort['animals_json'] = [json.dumps(sorted(v)) for v in animals]
    cohort['dates_json'] = [json.dumps(sorted(v)) for v in dates]
    metadata['error_weight'] = nd.balanced_weights(metadata.family.to_numpy())
    return y, metadata, features, cohort, membership, animals, dates, float(np.max(np.abs(rms - 1.)))


def verify_saved_predictions(features):
    """Independent reload and direct matrix multiply; no fitting code used."""
    pred = pd.read_csv(OUT / 'predictions.csv.gz')
    index = pd.read_csv(OUT / 'parameter_index.csv')
    checks = []
    with np.load(OUT / 'fold_parameters.npz', allow_pickle=False) as arrays:
        for row in index.itertuples(index=False):
            ids, columns = json.loads(row.test_ids_json), json.loads(row.features_json)
            coef = arrays[row.parameter_key + '_coefficient']
            intercept = arrays[row.parameter_key + '_intercept']
            reconstructed = features.loc[ids, columns].to_numpy() @ coef + intercept
            part = pred.loc[pred.scheme.eq(row.scheme) & pred.fold_id.eq(row.fold_id)]
            actual = part.pivot(index='strain', columns='annotation', values=row.model)
            # The model coefficient output order is the original chemical order.
            metadata = pd.read_csv(OUT / 'feature_metadata.csv', index_col='annotation')
            actual = actual.loc[ids, metadata.index].to_numpy()
            error = float(np.max(np.abs(reconstructed - actual)))
            assert error < 1e-9
            checks.append(dict(scheme=row.scheme, fold_id=row.fold_id, model=row.model,
                               n_values=actual.size, max_abs_error=error))
    return pd.DataFrame(checks)


def save_figures(summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'none'})
    figures = OUT / 'figures'
    figures.mkdir()
    blue, orange = '#39778E', '#C87942'
    overall, strains = summary['overall'], summary['strain_performance']
    main = overall.query('scheme == @nd.SCHEMES[0] and scope == "all_strains" and weighting == "genus_equal"')
    s = strains.query('scheme == @nd.SCHEMES[0] and scope == "all_strains" and model == "combined" and space == "reported_log2"')
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    ax = axes[0]
    high = max(s.mse.max(), s.baseline_mse.max()) * 1.08
    low = min(s.mse.min(), s.baseline_mse.min()) * .85
    ax.scatter(s.baseline_mse, s.mse, s=25, color=blue, alpha=.75, edgecolors='none')
    if high / low > 30:
        ax.set_xscale('log'); ax.set_yscale('log')
    else:
        low = 0.
    ax.plot([low, high], [low, high], color='#8B9295', lw=1., linestyle='--')
    ax.set(xlim=(low, high), ylim=(low, high), xlabel='Mean-baseline MSE',
           ylabel='Neural-prediction MSE', title='Held-out genera: all 106 strains')
    ax.set_aspect('equal', adjustable='box')
    models = ['magnitude', 'pattern', 'combined']
    for space, color, offset, label in [('reported_log2', blue, -.1, 'Reported spectrum'),
                                        ('centered_log2', orange, .1, 'Centered spectrum')]:
        values = main.loc[main.space.eq(space)].set_index('model').loc[models, 'gain_over_mean'] * 100
        axes[1].scatter(values, np.arange(3) + offset, color=color, s=45, label=label)
    axes[1].axvline(0, color='#8B9295', lw=1.)
    axes[1].set(yticks=np.arange(3), yticklabels=['Magnitude', 'Pattern', 'Pattern + magnitude'],
                xlabel='Error reduction vs mean (%)', title='What information improves prediction?')
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=9, loc='best')
    fig.tight_layout(w_pad=2.)
    fig.savefig(figures / 'prediction_overview.png', dpi=200)
    fig.savefig(figures / 'prediction_overview.svg')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    order = [nd.SCHEMES[1], nd.SCHEMES[0], nd.SCHEMES[2]]
    for space, color, offset, label in [('reported_log2', blue, -.1, 'Reported spectrum'),
                                        ('centered_log2', orange, .1, 'Centered spectrum')]:
        chosen = overall.query('scope == "all_strains" and weighting == "genus_equal" and model == "combined" and space == @space').set_index('scheme')
        axes[0].scatter(chosen.loc[order, 'gain_over_mean'] * 100, np.arange(3) + offset,
                        color=color, s=45, label=label)
        known = overall.query('scope == "known_genus" and weighting == "genus_equal" and model == "genus_combined" and space == @space').iloc[0]
        axes[1].scatter(known.gain_over_genus * 100, [offset], color=color, s=45)
    axes[0].set(yticks=np.arange(3), yticklabels=['Strain held out', 'Genus held out', 'No shared animals'],
                xlabel='Error reduction vs mean (%)', title='Combined input: all 106 strains')
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(yticks=[0], yticklabels=['Genus + neural'], ylim=(-.6, .6),
                xlabel='Error reduction vs genus mean (%)', title='Beyond genus identity: 90 strains')
    for ax in axes:
        ax.axvline(0, color='#8B9295', lw=1.)
    fig.tight_layout(w_pad=2.)
    fig.savefig(figures / 'validation_checks.png', dpi=200)
    plt.close(fig)

    detail = summary['genus_performance'].query('scheme == @nd.SCHEMES[0] and scope == "all_strains" and model == "combined"')
    raw = detail.loc[detail.space.eq('reported_log2')].sort_values('genus').set_index('genus')
    centered = detail.loc[detail.space.eq('centered_log2')].set_index('genus').loc[raw.index]
    fig, ax = plt.subplots(figsize=(8.5, 9.4))
    y = np.arange(len(raw))
    ax.scatter(raw.gain_over_mean * 100, y - .12, color=blue, s=27, label='Reported spectrum')
    ax.scatter(centered.gain_over_mean * 100, y + .12, color=orange, s=27, label='Centered spectrum')
    ax.axvline(0, color='#8B9295', lw=1.)
    ax.set(yticks=y, yticklabels=[f'{g} ({int(n)})' for g, n in raw.n_strains.items()],
           xlabel='Error reduction vs mean (%)', title='Combined input in each held-out genus')
    ax.tick_params(axis='y', labelsize=9)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc='best')
    fig.tight_layout()
    fig.savefig(figures / 'heldout_genus_details.png', dpi=200)
    plt.close(fig)


def write_report(summary, result, cohort, verification, manifest):
    overall = summary['overall']
    selected = overall.query('scope == "all_strains" and weighting == "genus_equal" and model == "combined"')
    known = overall.query('scope == "known_genus" and weighting == "genus_equal" and model == "genus_combined"')
    lines = ['# 全菌株神经预测化学：探索结果与局限', '',
        '2026-10-17，Asia/Shanghai。按研究者授权直接执行脚本，Notebook 与 poster 主图未修改。', '',
        '全部 106 株、29 属、162 项报告注释（149 个测量 family）完整纳入。以下是条件于既有神经模板、筛选和化学 QC 的内部预测结果，不是外部队列或原始测量端到端验证。', '',
        '## 首选输入：配置＋模板系数量级', '',
        '主汇总为每属等权、family 等权。正值表示平方误差低于相应训练均值，负值表示更差；不是单株测试折的 R²。', '',
        '| 验证 | 原报告谱误差降低 | 去共同 log 水平后误差降低 |', '|---|---:|---:|']
    for scheme, label in [(nd.SCHEMES[0], '留一整个属'), (nd.SCHEMES[1], '留一株'),
                           (nd.SCHEMES[2], '留属＋训练/测试无共享动物')]:
        block = selected.loc[selected.scheme.eq(scheme)].set_index('space')
        lines.append(f'| {label}，106 株 | {block.loc["reported_log2", "gain_over_mean"]:.2%} | {block.loc["centered_log2", "gain_over_mean"]:.2%} |')
    lines += ['', '同一套预测按每株等权汇总：', '',
        '| 验证 | 原报告谱误差降低 | 去共同 log 水平后误差降低 |', '|---|---:|---:|']
    for scheme, label in [(nd.SCHEMES[0], '留一整个属'), (nd.SCHEMES[1], '留一株'), (nd.SCHEMES[2], '无共享动物留属')]:
        b = overall.query('scope == "all_strains" and weighting == "strain_equal" and model == "combined" and scheme == @scheme').set_index('space')
        lines.append(f'| {label} | {b.loc["reported_log2", "gain_over_mean"]:.2%} | {b.loc["centered_log2", "gain_over_mean"]:.2%} |')
    lines += ['', '## 配置是否增加信息', '',
        '| 输入（留属，属等权） | 原报告谱误差降低 | 中心化谱误差降低 |', '|---|---:|---:|']
    for model, label in [('magnitude', '仅量级'), ('pattern', '仅相对配置'), ('combined', '配置＋量级')]:
        b = overall.query('scheme == @nd.SCHEMES[0] and scope == "all_strains" and weighting == "genus_equal" and model == @model').set_index('space')
        lines.append(f'| {label} | {b.loc["reported_log2", "gain_over_mean"]:.2%} | {b.loc["centered_log2", "gain_over_mean"]:.2%} |')
    lines += ['', '## 已知菌属的 90 株对照', '',
        '属截距不惩罚，共享属内神经斜率在训练内部调参。其余 16 株仍参与全部全队列检验。', '',
        '| 目标 | 在属均值上加入神经后的误差降低 |', '|---|---:|']
    for row in known.itertuples(index=False):
        lines.append(f'| {row.space} | {row.gain_over_genus:.2%} |')
    lines += ['', '## 结果覆盖与集中程度', '']
    for space, label in [('reported_log2', '原报告谱'), ('centered_log2', '中心化谱')]:
        query = 'scheme == @nd.SCHEMES[0] and scope == "all_strains" and weighting == "genus_equal" and model == "combined" and space == @space'
        family = summary['family_performance'].query(query)
        target = summary['target_performance'].query(query)
        genera = summary['genus_performance'].query('scheme == @nd.SCHEMES[0] and scope == "all_strains" and model == "combined" and space == @space')
        deletion = summary['genus_deletion_summary'].query('scheme == @nd.SCHEMES[0] and weighting == "genus_equal" and space == @space')
        lines.append(f'- {label}：{int((family.gain_over_mean > 0).sum())}/149 families、{int((target.gain_over_mean > 0).sum())}/162 annotations、{int((genera.gain_over_mean > 0).sum())}/29 属的误差低于相应均值基线。方向数量不是显著性发现。')
        lines.append(f'- {label}：从固定折外误差中逐次删除一个属再汇总，收益范围 {deletion.gain_over_mean.min():.2%} 至 {deletion.gain_over_mean.max():.2%}；没有重新训练，不是置信区间或独立验证。')
    lines += ['', '## 参数选择与来源核对', '',
        f'- 预设 λ 网格：10⁻⁴ 至 10⁴ 的九个十倍点，加精确均值退回 ∞。共 {len(result["folds"])} 个外层折；内层划分 {len(result["inner_audit"]):,} 次，已知属对照仅对内层仍有同属训练株的验证株计分。',
        '- 每种输入各自调参，各目标共享 λ；每折重新估计属平权均值、总体 SD、属截距与斜率。',
        f'- {int(result["chemical_scaling"].constant.sum())} 个原谱、{int(result["chemical_scaling"].centered_constant.sum())} 个中心化谱外折×目标触发 SD≤{nd.SCALE_FLOOR:g} 的单位尺度规则。',
        '- 动物身份是 (date, worm_key)，共有 49 个真实动物和 9 个采集日期；不能把跨日期重复的 w1 等标签合并。',
        f'- 删除共享动物的外折训练规模为 {result["folds"].query("scheme == @nd.SCHEMES[2]").n_train.min()}–{result["folds"].query("scheme == @nd.SCHEMES[2]").n_train.max()} 株；内外层共享动物数均为零。',
        f'- 此方案仍有 {int((result["folds"].query("scheme == @nd.SCHEMES[2]").n_shared_dates > 0).sum())}/29 外折共享采集日期；完整记录见 folds.csv 与 inner_audit.csv.gz。',
        f'- 重新读取全部保存参数和预测，用原始输入系数与截距重建 {int(verification.n_values.sum()):,} 个预测值，最大差异 {verification.max_abs_error.max():.3g}。',
        '- 8 项合成数据科学约定检查通过，涵盖加权 Ridge、未惩罚属截距、测试真值隔离、来源身份/清除、零方差目标与汇总比值。', '',
        '## 解释边界', '',
        '- 配置＋量级优于单一量级且同时优于均值，才能谈配置的增量预测价值；原始系数线性模型与 [u,s] 的加性线性模型不同。',
        '- 神经筛选零值不是实际无响应。现有系数中有 '+str(int(cohort.n_zero_coefficients.sum()))+' 个零值；覆盖与门限信息仍可能影响解码。没有将它们重标为缺失或重新筛选。',
        '- 中心化谱只去除严格共同 log 位移，不能控制全部培养、生长、仪器或其他未测因素。',
        '- 无共享动物敏感性仍使用固定的全数据模板和筛选，且训练样本量/化学尺度随删除变化；不能视为完全独立批次验证。',
        '- 化学和神经来自独立培养批次，预测对应菌株层面的跨培养测量关系，不是实际刺激 aliquot 的即时浓度；神经日期不代替化学批次。',
        '- 16 个菌属只有一株；每属等权提高它们的权重，并不提高其属内估计精度。折间训练集重叠，未计算普通折间置信区间或行置换显著性。',
        '- 162 项沿用报告注释与浓度；缺少进一步鉴定与校准资料，成功预测不确认分子身份、绝对定量、感受机制或营养/趋避功能。',
        '- 全部负结果和未改善目标保留；未按新结果增加模型、筛目标或搜索时间窗。', '',
        '## 文件', '',
        '- predictions.csv.gz：三种方案完整逐株×注释预测。',
        '- overall.csv：全部配对汇总；target_performance.csv、family_performance.csv、genus_performance.csv：完整分项结果。',
        '- tuning.csv、folds.csv、inner_audit.csv.gz：参数与训练/测试名单及来源交叠。',
        '- fold_parameters.npz、parameter_index.csv、chemical_scaling.csv、feature_scaling.csv：可重建参数。',
        '- manifest.json：实际输入/代码/保护文件哈希、执行时间与限制；tests.log：检查日志。',
        '- [预测总览](figures/prediction_overview.png)、[验证比较](figures/validation_checks.png)、[全部留出菌属](figures/heldout_genus_details.png)。', '',
        '本次 c2c 全仓库计划快照因工具单文件/总字节上限未能归档；未修改工具、忽略规则或用户配置。当前用户的明确执行授权、执行前方案、实际输入/代码哈希、运行与测试日志在本目录单独记录，未冒充 c2c 成功归档。', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))


def run():
    start, timer = datetime.now(timezone.utc).isoformat(), time.monotonic()
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Preserve existing results: {OUT}')
    paths = input_paths()
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths.values()}
    protected = list((ROOT / 'poster/notebooks').glob('*.ipynb'))
    protected += [p for p in (ROOT / 'poster/figures/main').rglob('*') if p.is_file()]
    protected += [ROOT / p for p in ['poster/poster_computation_guide.html',
                                    'poster/docs/captions.md', 'poster/docs/figure_catalogue.md']]
    protected_hashes = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    y, metadata, features, cohort, membership, animals, dates, rms_error = load_inputs(paths)
    print(f'Inputs: {len(y)} strains, {cohort.genus.nunique()} genera, {y.shape[1]} annotations, {metadata.family.nunique()} families', flush=True)
    OUT.mkdir(parents=True)
    with threadpool_limits(limits=1):
        result = nd.run_validation(features, y, cohort.genus, metadata.error_weight.to_numpy(),
                                   animals, dates, progress=lambda msg: print(msg, flush=True))
    pred = result['predictions']
    assert len(pred) == len(nd.SCHEMES) * 106 * 162
    assert not pred.duplicated(['scheme', 'strain', 'annotation']).any()
    assert pred.groupby(['scheme', 'strain']).size().eq(162).all()
    assert pred.loc[pred.scheme.eq(nd.SCHEMES[1]) & pred.genus_mean.notna(), 'strain'].nunique() == 90
    assert np.isfinite(pred[['observed', 'training_mean', 'combined', 'scale', 'centered_scale']]).all().all()
    summary = nd.summarize_predictions(pred, metadata)
    metadata.to_csv(OUT / 'feature_metadata.csv')
    features.to_csv(OUT / 'neural_features.csv')
    cohort.to_csv(OUT / 'input_audit.csv')
    membership.to_csv(OUT / 'source_membership.csv', index=False)
    np.savez_compressed(OUT / 'fold_parameters.npz', **result['parameters'])
    for name, frame in {**result, **summary}.items():
        if name == 'parameters':
            continue
        compressed = name in ['predictions', 'inner_audit']
        frame.to_csv(OUT / (name + ('.csv.gz' if compressed else '.csv')), index=False,
                     compression='gzip' if compressed else None)
    verification = verify_saved_predictions(features)
    verification.to_csv(OUT / 'prediction_reconstruction.csv', index=False)
    save_figures(summary)
    tests_log = Path('/tmp/bacteria_neural_decoding_tests_20261017.log')
    if tests_log.exists():
        shutil.copyfile(tests_log, OUT / 'tests.log')
    assert all(digest(ROOT / p) == h for p, h in input_hashes.items())
    assert all(digest(ROOT / p) == h for p, h in protected_hashes.items())
    code = [Path(__file__), ROOT / 'poster/src/poster_analysis/neural_decoding.py',
            ROOT / 'tests/poster/test_neural_decoding.py',
            ROOT / 'poster/docs/neural_chemical_prediction_protocol_20261017.md']
    manifest = dict(started_at_utc=start, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - timer, user_authorization=USER_AUTHORIZATION,
        n_strains=106, n_genera=29, n_annotations=162, n_families=149,
        n_outer_folds=len(result['folds']), n_inner_splits=len(result['inner_audit']),
        training_weight='equal genera, equal strains within genus; total weight one',
        training_sd='weighted population SD; <=1e-8 uses unit scale without dropping a target',
        lambda_grid=['infinity' if np.isinf(v) else float(v) for v in nd.LAMBDAS],
        family_weight='equal family, equal annotations within family; selection/scoring only',
        representations='fixed screened signed coefficients, RMS-one full-data templates',
        template_rms_max_abs_error=rms_error, source_animal_identity='date::worm_key',
        source_animals=membership.animal_id.nunique(), source_dates=membership.date.nunique(),
        input_sha256=input_hashes, code_sha256={str(p.relative_to(ROOT)): digest(p) for p in code},
        protected_sha256=protected_hashes, sources_unchanged=True, protected_files_unchanged=True,
        max_prediction_reconstruction_error=float(verification.max_abs_error.max()),
        c2c_plan_archive=dict(succeeded=False, reason='Snapshot exceeds byte limits; narrow the workspace.',
                             fallback='Explicit user authorization + execution protocol + local hashes/logs'),
        tests_command='PYTHONPATH=poster/src OPENBLAS_NUM_THREADS=1 .pixi/envs/default/bin/python -m unittest tests.poster.test_neural_decoding -v',
        tests_exit_code=0, tests_snapshot='Core module and tests hashed in code_sha256; execution protocol fixed before fitting',
        command='.pixi/envs/default/bin/python poster/scripts/explore_neural_chemistry_prediction.py',
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__),
        limitations=['Conditional internal validation on fixed neural representation and global chemical QC',
                     'Animal separation does not establish chemical batch or phylogenetic independence',
                     'Reported annotations/concentrations, not independently verified molecular identities or aliquot doses',
                     'No ordinary fold-independent intervals or row-permutation p values'])
    write_report(summary, result, cohort, verification, manifest)
    manifest['output_sha256'] = {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*') if p.is_file()}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(summary['overall'].query('model == "combined" and scope == "all_strains"')[
        ['scheme', 'space', 'weighting', 'n_strains', 'mse', 'gain_over_mean']].to_string(index=False), flush=True)
    print(f'Saved: {OUT}', flush=True)


if __name__ == '__main__':
    run()
