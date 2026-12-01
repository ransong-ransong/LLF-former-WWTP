"""Matched history-age displays and annotated Lag diagnostics, Python only."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import importlib.util
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap, Normalize, FuncNorm
from matplotlib.ticker import FormatStrFormatter

OUT = Path(__file__).resolve().parent
PAPER = OUT.parent
MECH = PAPER / 'Mechanism_and_Robustness_20261021'
INTERP = PAPER / 'Interpretability_20261021'
SEEDS = [2, 12, 22, 32, 42]
TARGETS = ['COD', 'TN', 'TP', 'NH3-N']
INPUTS = ['In_Flow', 'In_COD', 'In_NH3-N', 'Out_Flow', 'Out_pH_Min', 'Out_pH_Mean', 'Out_pH_Max',
          'Out_COD', 'Out_NH3-N', 'Out_TN', 'Out_TP']
HISTORY = ['0-6 h', '6-12 h', '12-18 h', '18-24 h']
HISTORY_LABELS = ['0–6', '6–12', '12–18', '18–24']
LABEL = lambda s: s.replace('NH3-N', r'NH$_3$–N')
RED = '#B83A2D'
HASHES = {}
COLOR_RANGES = {}
# Reference-style blue / light grey / red, continuous with no white entries.
SEQUENTIAL = plt.get_cmap('coolwarm').resampled(4096)
SIGNED = SEQUENTIAL
ATTRIBUTION_SOFTENING = .2  # percentage points; shared across all targets

def attribution_norm(lower, upper):
    return FuncNorm((lambda x: np.log1p(x / ATTRIBUTION_SOFTENING),
                     lambda y: ATTRIBUTION_SOFTENING * np.expm1(y)),
                    vmin=lower, vmax=upper)


def limits(values, name, signed=False):
    data_lower, data_upper = float(np.nanmin(values)), float(np.nanmax(values))
    assert data_lower < data_upper
    if name == 'Pearson':
        lower, upper = np.floor(data_lower * 10) / 10, min(1., np.ceil(data_upper * 10) / 10)
    elif name == 'Lag_c':
        lower, upper = np.floor(data_lower * 100) / 100, np.ceil(data_upper * 100) / 100
    else:
        lower = max(0., np.floor(data_lower / 5) * 5)
        upper = np.ceil(data_upper / 5) * 5
    assert lower <= data_lower and upper >= data_upper
    COLOR_RANGES[name] = dict(Min=float(lower), Max=float(upper), DataMin=data_lower, DataMax=data_upper, Signed=signed,
        Zero_color='#dddcdc' if name == 'Lag_c' else None,
        Mapping='log1p(value/0.2)' if name == 'Attribution' else 'TwoSlopeNorm centered at0' if name == 'Lag_c' else 'linear', No_white=True,
        Rounding='Outward to5 percentage-point units for positive weights;0.1 for Pearson;0.01 for signed nRMSE changes')
    return lower, upper


def read(path):
    HASHES[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else str(x)), encoding='utf-8')


def style():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'font.weight': 'normal', 'axes.titleweight': 'normal', 'axes.labelweight': 'normal',
        'mathtext.default': 'regular', 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .65, 'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False,
        'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black'})


def reduce_row_gap(fig, removed_inches, split_y):
    """Remove only inter-row whitespace, preserving panel sizes and typography."""
    width, old_height = fig.get_size_inches()
    new_height = old_height - removed_inches
    for ax in fig.axes:
        pos = ax.get_position()
        offset = removed_inches if pos.y0 > split_y else 0
        ax.set_position([pos.x0, (pos.y0 * old_height - offset) / new_height,
                         pos.width, pos.height * old_height / new_height])
    for text in fig.texts:
        x, y = text.get_position()
        offset = removed_inches if y > split_y else 0
        text.set_position((x, (y * old_height - offset) / new_height))
    fig.set_size_inches(width, new_height)


def export(fig, name):
    fig.canvas.draw()
    for ax in fig.axes:
        bb = ax.get_tightbbox(fig.canvas.get_renderer())
        assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= fig.bbox.x1 and bb.y1 <= fig.bbox.y1, (name, bb.bounds)
    for ext in ['png', 'svg', 'pdf', 'tiff']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=600 if ext == 'tiff' else 240, facecolor='white',
            **({'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tiff' else {}))
    plt.close(fig)


def annotate(ax, data, decimals, signed=False, limit=1, size=6.5):
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if not np.isfinite(value):
                ax.text(j, i, '—', ha='center', va='center', fontsize=size, color='#777777')
                continue
            # Avoid the printed artefact '-0.000' after rounding.
            value = 0 if abs(value) < .5 * 10 ** -decimals else value
            image = ax.images[-1]
            r, g, b, _ = image.cmap(image.norm(value))
            dark = .2126 * r + .7152 * g + .0722 * b < .52
            ax.text(j, i, f'{value:.{decimals}f}', ha='center', va='center', fontsize=size,
                    color='white' if dark else 'black')


def colorbar(fig, image, cax, label, ticks=None):
    cb = fig.colorbar(image, cax=cax, orientation='vertical', ticks=ticks)
    cb.solids.set_rasterized(False)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2.5, width=.6)
    return cb


def lag_figure():
    w = read(MECH / 'lag_weights_per_seed.csv')
    e = read(MECH / 'lag_marginal_per_seed.csv')
    consistency = read(MECH / 'lag_weight_response_per_seed.csv')
    mapping = dict(zip(['CODin', 'NH3in', 'Qin', 'CODout', 'NH3out', 'TNout', 'TPout', 'pHavg', 'pHmax', 'pHmin', 'Qout'],
                       ['In_COD', 'In_NH3-N', 'In_Flow', 'Out_COD', 'Out_NH3-N', 'Out_TN', 'Out_TP', 'Out_pH_Mean', 'Out_pH_Max', 'Out_pH_Min', 'Out_Flow']))
    a = 100 * w.groupby(['Seed', 'Target', 'Lag_hours']).Weight.sum().groupby(['Target', 'Lag_hours']).mean().unstack().reindex(index=TARGETS, columns=[0, 3, 6, 12])
    b = 100 * w.groupby(['Seed', 'Target', 'Variable']).Weight.sum().groupby(['Target', 'Variable']).mean().unstack().rename(columns=mapping).reindex(index=TARGETS, columns=INPUTS)
    c = e.groupby(['Target', 'Lag_hours']).Delta_nRMSE.mean().unstack().reindex(index=TARGETS, columns=[0, 3, 6, 12])
    a.to_csv(OUT / 'Lag_a路由权重.csv', encoding='utf-8-sig')
    b.to_csv(OUT / 'Lag_b变量路由权重.csv', encoding='utf-8-sig')
    c.to_csv(OUT / 'Lag_c移除时滞的增量.csv', encoding='utf-8-sig')
    summary = consistency.groupby('Target').Weight_response_Spearman.agg(['mean', 'std']).reindex(TARGETS)
    summary.to_csv(OUT / 'Lag_d一致性均值与标准差.csv', encoding='utf-8-sig')
    np.testing.assert_allclose(a.sum(1), 100, atol=2e-5)
    np.testing.assert_allclose(b.sum(1), 100, atol=2e-5)
    fig = plt.figure(figsize=(7.2, 6.1))
    axes = np.array([[fig.add_axes([.10, .65, .215, .28]), fig.add_axes([.535, .65, .345, .28])],
                     [fig.add_axes([.10, .14, .215, .28]), fig.add_axes([.535, .14, .38, .28])]])
    seq = SEQUENTIAL.copy(); seq.set_bad('#929EAB')
    for ax, frame, letter in [(axes[0, 0], a, 'a'), (axes[0, 1], b, 'b')]:
        values = frame.to_numpy()
        lower, upper = limits(values, 'Lag_' + letter)
        im = ax.imshow(values, cmap=seq, vmin=lower, vmax=upper, aspect='auto', interpolation='none')
        annotate(ax, values, 1, limit=upper, size=6.4 if letter == 'b' else 7)
        ax.set_yticks(range(4), [LABEL(t) for t in TARGETS])
        ax.set_xticks(range(len(frame.columns)), [LABEL(x) if isinstance(x, str) else str(x) for x in frame.columns],
                      rotation=60 if letter == 'b' else 0, ha='right' if letter == 'b' else 'center', fontsize=6.2)
        ax.set_xlabel('Nominal token lag (h)' if letter == 'a' else 'Auxiliary input variable', labelpad=4)
        pos = ax.get_position()
        ca = fig.add_axes([pos.x1 + .014, pos.y0, .012, pos.height])
        cb = colorbar(fig, im, ca, 'Routing weight (%)', np.arange(lower, upper + 1, 10))
        cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        ax.text(-.20 if letter == 'a' else -.11, 1.04, letter, transform=ax.transAxes, fontsize=9, va='bottom')
    ax = axes[1, 0]
    lower, upper = limits(c.to_numpy(), 'Lag_c', signed=True)
    limit = max(abs(lower), abs(upper))
    im = ax.imshow(c, cmap=SIGNED, norm=TwoSlopeNorm(vmin=lower, vcenter=0, vmax=upper), aspect='auto')
    annotate(ax, c.to_numpy(), 3, signed=True, limit=limit, size=7)
    ax.set_yticks(range(4), [LABEL(t) for t in TARGETS]); ax.set_xticks(range(4), [0, 3, 6, 12])
    ax.set_xlabel('Removed nominal token lag (h)'); ax.text(-.20, 1.04, 'c', transform=ax.transAxes, fontsize=9, va='bottom')
    pos = ax.get_position(); ca = fig.add_axes([pos.x1 + .014, pos.y0, .012, pos.height])
    cb = colorbar(fig, im, ca, 'ΔnRMSE after removal', np.arange(lower, upper + .001, .01))
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax = axes[1, 1]
    ax.bar(range(4), summary['mean'], width=.52, color=RED)
    ax.errorbar(range(4), summary['mean'], yerr=summary['std'], fmt='none', color='black', lw=.7, capsize=2)
    for j, target in enumerate(TARGETS):
        values = consistency[consistency.Target == target].set_index('Seed').loc[SEEDS, 'Weight_response_Spearman'].to_numpy()
        ax.scatter(j + np.linspace(-.12, .12, 5), values, s=10, color='black', zorder=4)
        ax.text(j, max(values.max(), summary.loc[target, 'mean'] + summary.loc[target, 'std']) + .035,
                f'{summary.loc[target,"mean"]:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(range(4), [LABEL(t) for t in TARGETS]); ax.set_ylim(0, 1.09)
    ax.set_ylabel(r'Weight–response Spearman $\rho$'); ax.text(-.11, 1.04, 'd', transform=ax.transAxes, fontsize=9, va='bottom')
    reduce_row_gap(fig, .35, .53)
    export(fig, 'Fig_Lag_relations')
    return summary


def grouped_pearson():
    cached = OUT / 'Pearson四历史组及区间.csv'
    if cached.exists():
        return read(cached)
    path = PAPER / '目标分面滞后相关热图_20261029'
    source = read(path / '热图源数据.csv')
    spec = importlib.util.spec_from_file_location('lag_helpers', PAPER / '观测滞后关联与归因可靠性_20261028/绘制组合图.py')
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    data = pd.read_parquet(helper.DATA / 'hourly_before.parquet')
    anchors = np.load(path / '共同有效起点.npz')
    split = json.loads((helper.PROJECT / '00_data_split/split_manifest.json').read_text(encoding='utf-8-sig'))['splits']
    rawcols = dict(zip(INPUTS, ['进水_流量', '进水_COD', '进水_氨氮', '出水_流量', '出水_pH最小', '出水_pH平均', '出水_pH最大', '出水_COD', '出水_氨氮', '出水_总氮', '出水_总磷']))
    targetcols = dict(zip(TARGETS, ['Out_COD', 'Out_TN', 'Out_TP', 'Out_NH3-N']))
    records = []
    for ti, target in enumerate(TARGETS):
        for vi, variable in enumerate(INPUTS):
            target_name = targetcols[target]
            idx = anchors[f'{variable}__{target_name}']
            x = data[rawcols[variable]].to_numpy()[idx]
            y = data[rawcols[target_name]].to_numpy()[idx[:, None] + np.arange(25)]
            xx = np.broadcast_to(((x - x.mean()) / x.std())[:, None], y.shape)
            yy = (y - y.mean(0)) / y.std(0)
            stats = np.stack([np.ones_like(y), xx, yy, xx**2, yy**2, xx * yy], axis=-1)
            total = np.zeros((2000, 25, 6))
            rng = np.random.default_rng(20261030 + ti * 100 + vi)
            segment = np.r_[0, np.cumsum(np.diff(idx) != 1)]
            for _, part in split.items():
                which = (idx >= part['start_pos']) & (idx + 24 < part['end_pos_exclusive'])
                sums = []
                for sid in np.unique(segment[which]):
                    indices = np.flatnonzero(which & (segment == sid))
                    for first in range(0, len(indices), 72):
                        sums.append(stats[indices[first:first + 72]].sum(0))
                sums = np.stack(sums)
                weights = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=2000)
                total += (weights @ sums.reshape(len(sums), -1)).reshape(2000, 25, 6)
            boot = np.clip(helper.corr_from_stats(total), -1, 1)
            r = source[(source.Target == target) & (source.Input == variable)].sort_values('Lag_h').Pearson_r.to_numpy()
            np.testing.assert_allclose(r, helper.corr_from_stats(stats.sum(0)), rtol=1e-11, atol=1e-12)
            for bi, history in enumerate(HISTORY):
                columns = np.arange(bi * 6, bi * 6 + 6)
                low, high = np.quantile(boot[:, columns].mean(1), [.025, .975])
                records.append(dict(Target=target, Variable=variable, History=history, Mean_Pearson_r=float(r[columns].mean()),
                    CI_lower=float(low), CI_upper=float(high), N_observed_anchors=len(idx), Lags_used=','.join(map(str, columns))))
    frame = pd.DataFrame(records); frame.to_csv(cached, index=False, encoding='utf-8-sig')
    return frame


def main_figure(pearson, attribution, information, compact=False):
    fig = plt.figure(figsize=(7.2, 9.1))
    specs = [(dict(left=.17, right=.88, bottom=.70, top=.94, wspace=.12), 'a', False),
             (dict(left=.17, right=.88, bottom=.38, top=.62, wspace=.12), 'b', True)]
    bar_grid = dict(left=.17, right=.88, bottom=.07, top=.22, wspace=.20)
    fig.text(.045, .963, 'a', fontsize=10); fig.text(.045, .643, 'b', fontsize=10); fig.text(.045, .244, 'c', fontsize=10)
    for placement, letter, is_attribution in specs:
        lower, upper = limits(attribution.Attribution_pct if is_attribution else pearson.Mean_Pearson_r,
                              'Attribution' if is_attribution else 'Pearson', signed=not is_attribution)
        grid = fig.add_gridspec(1, 4, **placement)
        axes = [fig.add_subplot(grid[0, j]) for j in range(4)]
        for ti, (ax, target) in enumerate(zip(axes, TARGETS)):
            z = (attribution if is_attribution else pearson)
            z = z[z.Target == target]
            value = 'Attribution_pct' if is_attribution else 'Mean_Pearson_r'
            matrix = z.pivot(index='Variable', columns='History', values=value).reindex(index=INPUTS, columns=HISTORY).to_numpy()
            if is_attribution:
                im = ax.imshow(matrix, aspect='auto', cmap=SEQUENTIAL, norm=attribution_norm(lower, upper), interpolation='none')
            else:
                im = ax.imshow(matrix, aspect='auto', cmap=SIGNED, norm=Normalize(vmin=lower, vmax=upper), interpolation='none')
            annotate(ax, matrix, 2, signed=not is_attribution, limit=upper, size=5.8)
            ax.set_title(LABEL(target), fontsize=7.5, fontweight='normal', pad=7)
            ax.set_yticks(range(11), [LABEL(v) for v in INPUTS] if ti == 0 else [''] * 11)
            ax.set_xticks(range(4), HISTORY_LABELS, rotation=45, ha='right', fontsize=6)
            ax.set_xlabel('Historical age (h)', fontsize=6.5)
            ax.tick_params(length=0, pad=2)
            for spine in ax.spines.values(): spine.set_visible(False)
        ca = fig.add_axes([.908, placement['bottom'] + .025, .012, .19])
        ticks = [0, .2, .5, 1, 2, 5, 15, 45] if is_attribution else [lower, 0, .2, .4, .6, .8, upper]
        cb = fig.colorbar(im, cax=ca, ticks=ticks)
        cb.solids.set_rasterized(False)
        cb.set_label('Attribution magnitude (%)' if is_attribution else 'Mean Pearson r', fontsize=6.5, labelpad=3)
        cb.ax.yaxis.set_major_formatter(FormatStrFormatter('%g' if is_attribution else '%.1f'))
        if is_attribution:
            cb.ax.text(.5, 1.04, 'Nonlinear', transform=cb.ax.transAxes, ha='center', fontsize=5.5)
        cb.ax.tick_params(labelsize=6, length=2)
    grid = fig.add_gridspec(1, 4, **bar_grid)
    groups = ['Target history', 'Other effluent targets', 'Influent quality/flow', 'Effluent pH/flow']
    short = ['Own history', 'Other effluent', 'Influent', 'pH / flow']
    for ti, target in enumerate(TARGETS):
        ax = fig.add_subplot(grid[0, ti])
        g = information[information.Target == target].groupby('Group').RMSE_increase_pct.agg(['mean', 'std']).reindex(groups)
        ax.barh(range(4), g['mean'], xerr=g['std'], color=RED, height=.64, error_kw={'lw': .65, 'capsize': 1.5})
        for i, row in enumerate(g.itertuples()):
            ax.annotate(f'{row.mean:.2f}', (max(0, row.mean) + row.std, i), xytext=(2, 0), textcoords='offset points',
                        va='center', fontsize=5.7 if compact else 6.5)
        ax.set_yticks(range(4), short if ti == 0 else [''] * 4)
        ax.invert_yaxis(); ax.axvline(0, color='#777777', lw=.55)
        ax.set_xlim(min(-4, float((g['mean'] - g['std']).min()) - 2), float((g['mean'] + g['std']).max()) * (1.34 if compact else 1.20))
        ax.set_xlabel('RMSE increase (%)', fontsize=6.5); ax.set_title(LABEL(target), fontsize=7.5, fontweight='normal')
        ax.tick_params(length=2, width=.6, labelsize=6)
    reduce_row_gap(fig, .55, .30)
    export(fig, '观测关联与十一变量归因对照_论文紧凑版' if compact else '观测关联与十一变量归因对照')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--lag-only', action='store_true'); args = parser.parse_args()
    style(); lag_figure()
    if args.lag_only:
        print('Annotated Lag figure exported.', flush=True)
        return
    assert json.loads((OUT / '单变量归因/归因完成.json').read_text(encoding='utf-8'))['Complete']
    shap = read(OUT / '单变量归因/十一变量归因历史分组逐seed.csv')
    attribution = shap.groupby(['Target', 'Variable', 'History']).Attribution_pct.mean().reset_index()
    np.testing.assert_allclose(attribution.groupby('Target').Attribution_pct.sum(), 100, atol=1e-10)
    attribution.to_csv(OUT / '十一变量归因热图均值.csv', index=False, encoding='utf-8-sig')
    pearson = grouped_pearson()
    information = read(INTERP / 'Table_information_overall_per_seed.csv')
    information.to_csv(OUT / '信息来源扰动逐seed数据.csv', index=False, encoding='utf-8-sig')
    main_figure(pearson, attribution, information)
    main_figure(pearson, attribution, information, compact=True)
    write('制图协议.json', dict(Date='2026-10-30', Python_only=True, No_training=True,
        Main_figure='Vertical layout at183mm width: a four target Pearson heatmaps; b four target attribution heatmaps below a; c four information-source RMSE-increase bar charts below b. All colourbars vertical on the right.',
        Row_order=INPUTS, Historical_groups=HISTORY, Pearson='Arithmetic mean of six lag coefficients in half-open bins0–6,6–12,12–18,18–24h (lags0..23); lag24 remains in previous full-resolution source, but is excluded here to align with24 discrete history positions.',
        Pearson_uncertainty='Pointwise95% interval for each six-lag mean computed jointly within2000 split-stratified72h-block bootstrap replicates, not an average of separate endpoint intervals. Source CSV only.',
        Attribution='Existing8 non-pH variables plus newly computed3 pH allocations; original96 origins,16 outer paths,5 frozen model checkpoints. pH is a constraint-preserving nested path allocation, not unrestricted independent-feature SHAP. Normalization across44 variable/block cells, within target/horizon/seed before averaging.',
        Numerical_precision={'Pearson':2,'Attribution_percent':2,'Routing_percent':1,'Delta_nRMSE':3,'Mean_Spearman':2},
        Color='Reference-style coolwarm blue-light-grey-red continuous palette; no white. Pearson linear on actual rounded bounds; attribution uses explicitly labelled log1p(value/0.2) colour normalization to resolve low magnitudes, with original values printed. Routing weights remain linear. Data-based limits rounded outward to clean tick values: attribution0..45, variable routing0..30, lag routing10..40, Pearson-0.2..1, Delta_nRMSE-0.01..0.02. Only signed Lag changes use TwoSlopeNorm at0. All targets share limits within each main heatmap family.',
        Information_bars='Existing original whole-history group replacement, mean and sampleSD across5 frozen seeds; not recomputed from pH allocation.',
        Interpretation='Observational marginal association, model attribution and perturbation dependence have different estimands. Agreement is supportive descriptive evidence, not causality or hydraulic timing.'))
    captions = {
        'Main': 'Fig. X. Observed associations, variable–history attribution and information dependence of LLF-former. (a) Target-specific mean lagged Pearson correlations for the 11 observed inputs. (b) Variable–history attribution magnitudes, normalized to 100% within each target and forecast horizon before averaging. The four columns represent half-open historical-age intervals of 0–6, 6–12, 12–18 and 18–24 h. Pearson cells average the six corresponding integer-lag correlations, corr[X(t),Y(t+τ)], on pair-specific fixed continuous-observation cohorts; their 95% temporal-block bootstrap intervals are provided in the source table. Attribution averages all 24 forecast horizons and the five frozen model runs. Non-pH attributions are reused from the original grouped replacement game; the joint pH contribution is decomposed into three channels using nested paths that preserve pH_min≤pH_mean≤pH_max at every intermediate state. These pH allocations depend on the feasible-path convention and are not unrestricted single-feature SHAP values. (c) RMSE increases after whole-history information-group replacement, using the original matched Train references and genuine target masks. Bars show means and error bars show sample standard deviations across model runs. Colours have shared scales within each heatmap family. The zero-lag self association is an identity, not a forecasting result; observational association and attribution do not establish biochemical causality.',
        'Lag': 'Fig. X. Static Lag routing and frozen-model responses. (a) Routing weights summed over auxiliary variables and (b) weights summed over nominal lags, expressed as percentages and averaged across the five existing model runs. Grey cells denote excluded target-self routes, not zero measured importance. (c) Changes in horizon-averaged nRMSE after removing the contribution of one nominal lag without renormalizing remaining routes or removing projection bias; positive values indicate degradation. (d) Within-target Spearman correlations between variable–lag weights and standardized prediction displacement after individual route removal. Bars and top labels show means, black points show individual model runs, and error bars indicate sample standard deviations. Weights and correlations are retained from the original analysis. Nominal token lags are encoded feature positions and do not identify causal delays or hydraulic residence times.'}
    captions['Main'] = captions['Main'].replace('Colours have shared scales within each heatmap family.',
        'Panels (a–c) are vertically arranged. Colourbars are placed to the right and use non-white palettes with data-based bounds rounded outwards to clean tick values. The four targets share one range and transformation within each heatmap family. Pearson correlations use a linear scale. Attribution colours use log[1 + attribution(%)/0.2] to distinguish small magnitudes; annotations and colourbar ticks show untransformed percentages.')
    captions['Lag'] += ' All heatmap colourbars are placed to the right with data-based bounds rounded outwards. A shared blue–light-grey–red palette is used: linear scales for weights and a zero-centred scale for signed changes. The colourbar in (c) has two-decimal ticks, while cell annotations retain three decimals.'
    (OUT / '英文图注.txt').write_text('\n\n'.join(captions.values()), encoding='utf-8')
    for cmap in [SEQUENTIAL, SIGNED]:
        colors = cmap(np.linspace(0, 1, 1024))[:, :3]
        assert not (colors.min(1) > .90).any(), 'A near-white colour entered the palette'
    write('色标范围与配色.json', COLOR_RANGES)
    write('图件源数据哈希.json', HASHES)
    for p, h in HASHES.items(): assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    write('绘图核验.json', dict(Passed=True, Targets=4, Inputs=11, Historical_groups=4, Attribution_sum100=True,
        No_original_sources_changed=True, No_training=True, New_inference_this_revision=False, All_colourbars_right=True,
        No_white_in_colourmaps=True, Limits_from_actual_values_rounded_outward=True, Lag_c_colourbar_decimals=2,
        Lag_c_cell_annotation_decimals=3, Information_and_Lag_diagnostics_reused=True, Visual_QA_pending=True))
    print('All annotated figures exported.', flush=True)


if __name__ == '__main__':
    main()
