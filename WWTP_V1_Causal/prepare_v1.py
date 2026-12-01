"""V1 causal data preparation. This script does not train or evaluate a model.

It reuses the audited 14-variable source copy and anomaly labels. Source files are
read-only; all products are written below WWTP_V1_Causal/output.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
V0 = PROJECT / 'WWTP_V0_Baseline'
SOURCE = PROJECT / 'data' / 'main'
sys.path.insert(0, str(V0))
from src.data import VARIABLES, TEMPERATURE, make_hourly  # noqa: E402

KEY = ['源文件', '工作表', 'Excel行号', '站点']
HORIZONS = (1, 3, 6, 12, 24)
TARGETS = ('出水_COD', '出水_氨氮', '出水_总氮', '出水_总磷')
LOOKBACK = 24
MANUAL_TN_HOURS = {'2022-03-10 16:00:00', '2022-03-10 17:00:00'}
MANUAL_TP_LIMIT = 1.0


def read_and_mark() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    original = pd.read_csv(SOURCE / '14变量原始数据副本.csv', dtype=object,
                           encoding='utf-8-sig', keep_default_na=False)
    labels = pd.read_csv(SOURCE / '异常标签表.csv', dtype=object,
                         encoding='utf-8-sig', keep_default_na=False)
    assert not original.duplicated(KEY).any(), 'Source cell keys are not unique'
    original['Excel行号'] = pd.to_numeric(original['Excel行号']).astype('int64')
    labels['Excel行号'] = pd.to_numeric(labels['Excel行号']).astype('int64')
    index = {key: i for i, key in enumerate(original[KEY].itertuples(index=False, name=None))}
    marked = original.copy()
    for col in VARIABLES:
        marked[col] = pd.to_numeric(marked[col], errors='coerce')
    cell_rules: dict[tuple[int, str], set[str]] = {}
    for source, sheet, excel_row, site, metric, rule in labels[
            KEY + ['指标', '规则ID']].itertuples(index=False, name=None):
        row = index.get((source, sheet, excel_row, site))
        col = f'{site}_{metric}'
        if row is None or col not in VARIABLES:
            raise ValueError(f'Unmatched anomaly label: {source}/{sheet}/{excel_row}/{col}')
        cell_rules.setdefault((row, col), set()).add(rule)
    manual = []
    tn_count = 0
    tp_count = 0
    for row in range(len(original)):
        if original.at[row, '站点'] != '出水':
            continue
        tn = pd.to_numeric(original.at[row, '出水_总氮'], errors='coerce')
        tp = pd.to_numeric(original.at[row, '出水_总磷'], errors='coerce')
        when = str(original.at[row, '时间'])
        if when in MANUAL_TN_HOURS and pd.notna(tn):
            col, rule = '出水_总氮', '人工复核_TN尖峰'
            already_marked = (row, col) in cell_rules or pd.isna(marked.at[row, col])
            cell_rules.setdefault((row, col), set()).add(rule)
            tn_count += 1
            manual.append({**{k: original.at[row, k] for k in KEY}, '时间': when,
                           '变量': col, '原始值': tn, '规则ID': rule,
                           '原已置空': already_marked})
        if pd.notna(tp) and tp > MANUAL_TP_LIMIT:
            col, rule = '出水_总磷', '人工复核_TP大于1'
            already_marked = (row, col) in cell_rules or pd.isna(marked.at[row, col])
            cell_rules.setdefault((row, col), set()).add(rule)
            tp_count += 1
            manual.append({**{k: original.at[row, k] for k in KEY}, '时间': when,
                           '变量': col, '原始值': tp, '规则ID': rule,
                           '原已置空': already_marked})
    assert tn_count == 2 and tp_count == 34, (tn_count, tp_count)
    # Every identified cell, including previous "only marked" candidates, is NaN.
    for row, col in cell_rules:
        marked.at[row, col] = np.nan
    assert len(marked) == len(original)
    action = []
    for (row, col), rules in cell_rules.items():
        action.append({'源文件': original.at[row, '源文件'],
                       '工作表': original.at[row, '工作表'],
                       'Excel行号': original.at[row, 'Excel行号'],
                       '站点': original.at[row, '站点'], '时间': original.at[row, '时间'],
                       '变量': col, '规则ID集合': ';'.join(sorted(rules)),
                       '原始值': original.at[row, col], 'V1处理': 'NaN'})
    return original, marked, labels, pd.DataFrame(action), pd.DataFrame(manual)


def causal_fill(before: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """At t, inspect only real observations with timestamps <= t-1 h."""
    filled = before.copy()
    method = pd.DataFrame('original', index=before.index, columns=before.columns)
    run_age = pd.DataFrame(index=before.index, columns=before.columns, dtype='int32')
    for col in before:
        real = before[col]
        absent = real.isna()
        age = absent.groupby((~absent).cumsum()).cumsum().astype('int32')
        # ffill is applied to the immutable real series, not to previous imputations.
        last_real = real.ffill()
        past_median = real.shift(1).rolling(window=24, min_periods=1).median()
        short = absent & age.le(3) & last_real.notna()
        medium = absent & age.ge(4) & age.le(12) & past_median.notna()
        filled.loc[short, col] = last_real.loc[short]
        filled.loc[medium, col] = past_median.loc[medium]
        method.loc[short, col] = 'ffill_original_1_3h'
        method.loc[medium, col] = 'median_original_past_24h_4_12h'
        method.loc[absent & filled[col].isna(), col] = 'unfilled'
        run_age[col] = age
        assert filled.loc[real.notna(), col].equals(real.loc[real.notna()])
        assert filled.loc[age.ge(13), col].isna().all()
    return filled, method, run_age


def split_of(index: pd.DatetimeIndex, config: dict) -> np.ndarray:
    result = np.full(len(index), '', dtype=object)
    for name in ('train', 'validation', 'test'):
        start, end = config['split'][name]
        left, right = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23)
        result[(index >= left) & (index <= right)] = name
    assert all(result), 'Every hour must belong to one split'
    return result


def sample_summary(before: pd.DataFrame, after: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Eligibility is by label time; input history may cross an earlier split boundary."""
    index = before.index
    split = split_of(index, config)
    rows = []
    for version, cols in [('14vars', VARIABLES),
                          ('11vars', [c for c in VARIABLES if c not in TEMPERATURE])]:
        hourly_ok = after[cols].notna().all(axis=1)
        window_ok = hourly_ok.rolling(LOOKBACK, min_periods=LOOKBACK).sum().eq(LOOKBACK).to_numpy()
        for horizon in HORIZONS:
            input_ok = np.r_[np.zeros(horizon, dtype=bool), window_ok[:-horizon]]
            positions = np.arange(len(index))
            input_ok[positions < LOOKBACK + horizon - 1] = False
            for target in TARGETS:
                true_label = before[target].notna().to_numpy()
                for part in ('train', 'validation', 'test'):
                    in_part = split == part
                    rows.append({'数据集': version, '目标': target, '预测时长h': horizon,
                                 '划分': part, '候选标签小时': int(in_part.sum()),
                                 '原始目标有效小时': int((in_part & true_label).sum()),
                                 '输入窗口完整且目标真实有效': int((in_part & true_label & input_ok).sum()),
                                 '目标缺失而跳过': int((in_part & ~true_label).sum()),
                                 '目标有效但输入仍缺失而跳过': int((in_part & true_label & ~input_ok).sum())})
    return pd.DataFrame(rows)


def make_causal_windows(before: pd.DataFrame, after: pd.DataFrame, config: dict,
                        columns: list[str], target: str, horizon: int,
                        lookback: int = LOOKBACK) -> dict[str, dict]:
    """Reusable V1 sample builder. Never uses a filled target as a label.

    The split is assigned to the label timestamp. Validation/Test windows may
    reach back into an earlier split, but never beyond the input end t-H.
    """
    if horizon < 1 or lookback < 1:
        raise ValueError('horizon and lookback must be positive')
    if not before.index.equals(after.index):
        raise ValueError('before and after time axes differ')
    index = before.index
    finite_hour = after[columns].notna().all(axis=1)
    finite_window = finite_hour.rolling(lookback, min_periods=lookback).sum().eq(lookback).to_numpy()
    original_count = before[columns].notna().sum(axis=1).rolling(
        lookback, min_periods=lookback).sum().to_numpy()
    input_ok = np.r_[np.zeros(horizon, dtype=bool), finite_window[:-horizon]]
    input_ok[:lookback + horizon - 1] = False
    accepted = input_ok & before[target].notna().to_numpy()
    values = after[columns].to_numpy(dtype=np.float32)
    label = before[target].to_numpy(dtype=np.float32)
    parts = split_of(index, config)
    result = {}
    for part in ('train', 'validation', 'test'):
        pos = np.flatnonzero(accepted & (parts == part))
        offsets = pos[:, None] - horizon - lookback + 1 + np.arange(lookback)
        x = values[offsets]
        y = label[pos]
        assert np.isfinite(x).all() and np.isfinite(y).all()
        result[part] = {'x': x, 'y': y,
                        'timestamp': index[pos], 'input_end_timestamp': index[pos - horizon],
                        'valid': np.ones(len(pos), dtype=bool),
                        'ratio': (1 - original_count[pos - horizon] /
                                  (lookback * len(columns))).astype(np.float32)}
    return result


def plot_all(raw: pd.DataFrame, before: pd.DataFrame, after: pd.DataFrame,
             method: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    for col in VARIABLES:
        original = raw[col]
        removed = original.notna() & before[col].isna()
        added = method[col].isin(['ffill_original_1_3h', 'median_original_past_24h_4_12h'])
        fig, ax = plt.subplots(figsize=(18, 5.5), dpi=120)
        ax.plot(raw.index, original, color='#a8a8a8', lw=.45, alpha=.55, label='原始数值')
        ax.plot(after.index, after[col], color='#17639a', lw=.55, alpha=.82,
                label='V1 因果处理后')
        ax.scatter(raw.index[removed], original[removed], s=5, c='#de5b42',
                   alpha=.65, rasterized=True, label=f'异常置空 ({int(removed.sum())})')
        ax.scatter(after.index[added], after.loc[added, col], s=4, c='#1e9b73',
                   alpha=.8, rasterized=True, label=f'因果填补 ({int(added.sum())})')
        ax.set(title=f'{col} | 2022–2024 完整小时轴', xlabel='时间', ylabel=col)
        ax.grid(alpha=.18)
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(out / f'{col}_完整时间序列.png')
        plt.close(fig)
    fig, axes = plt.subplots(4, 1, figsize=(18, 12), dpi=140, sharex=True)
    for ax, col in zip(axes, TARGETS):
        original = raw[col]
        removed = original.notna() & before[col].isna()
        added = method[col].isin(['ffill_original_1_3h', 'median_original_past_24h_4_12h'])
        ax.plot(raw.index, original, color='#aaa', lw=.4, alpha=.45)
        ax.plot(after.index, after[col], color='#17639a', lw=.55)
        ax.scatter(raw.index[removed], original[removed], s=3, c='#de5b42',
                   alpha=.6, rasterized=True)
        ax.scatter(after.index[added], after.loc[added, col], s=3, c='#1e9b73',
                   alpha=.65, rasterized=True)
        ax.set_ylabel(col)
        ax.grid(alpha=.18)
    axes[0].set_title('V1 因果处理 | 出水四指标 | 灰:原始 蓝:处理后 红:异常置空 绿:因果填补')
    axes[-1].set_xlabel('时间')
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / '出水四指标_处理后总览.png')
    plt.close(fig)


def write_report(summary: pd.DataFrame, samples: pd.DataFrame, out: Path) -> None:
    lines = ['# V1 简单因果版数据处理报告', '',
             '原始工作簿和既有异常标签均未修改。V1 对 14 个变量所有已标记单元格置 NaN，',
             '包括此前仅标记的 B01 和 Q04 候选；Q04-shift 的已标记过渡小时也置空，',
             '未自动延伸到未标记的新水平。此操作按用户本轮要求执行，',
             '无法仅凭标签确认每个中置信候选都是真实传感器错误。', '',
             '已有 Q04 事件分类来自离线双向历史审核，可能用到事件后的数据。',
             '因此本版的填补和预测窗口是因果的，但异常掩码不是严格实时识别结果。', '',
             '人工复核补充：出水总氮 2022-03-10 16:00、17:00 两个小时；',
             '出水总磷所有原始监测值 >1 的 34 个小时（其中一部分已由原规则置空）。',
             '每个原值、时间和是否原已置空见 `人工复核追加标签.csv`。', '',
             '填补在完整 2022–2024 小时轴上顺序进行：缺口第 1–3 h 用最近原始有效值，',
             '第 4–12 h 用当前时刻之前 24 h 原始有效值的中位数，第 13 h 起保持 NaN。',
             '若历史原始有效值不足则保持 NaN。生成的填补值从不参与后续中位数。',
             'Train/Validation/Test 按目标时间划分；后两段允许引用更早时刻的真实历史。',
              '只有输入窗口全部有限且目标时刻在异常置空后仍有真实观测的样本才可训练或评价。',
             '当前仅准备数据和绘图，未训练模型，也未用 Test 拟合标准化参数。', '',
             '## 逐变量处理概览', '',
             '|变量|原始有效|异常新增置空|前向填补|过去24h中位数|剩余缺失|',
             '|---|---:|---:|---:|---:|---:|']
    for r in summary.itertuples(index=False):
        lines.append(f'|{r.变量}|{r.原始有效}|{r.异常新增置空}|{r.前向填补}|{r.过去24h中位数}|{r.剩余缺失}|')
    lines += ['', '## 后续建模约束', '',
              '输入看板使用 `hourly_after.parquet`，真实标签来自 `hourly_before.parquet`，',
              '并依据 `sample_eligibility.csv` 所述的相同窗口规则筛选。',
              '标准化器只能在合格 Train 样本的输入上拟合；Validation/Test 只调用 transform。',
              '这一步没有启动模型训练。', '',
              '完整 14 变量时间序列图见 `output/figures`；灰线为原始值，',
              '蓝线为 V1 结果，红点为置空的异常原值，绿点为因果填补值。', '']
    (out / 'V1处理报告.md').write_text('\n'.join(lines), encoding='utf-8')


def self_test() -> None:
    idx = pd.date_range('2022-01-01', periods=50, freq='h')
    x = pd.DataFrame({'x': [10.] * 50}, index=idx)
    x.loc[idx[5:17], 'x'] = np.nan
    x.loc[idx[30:44], 'x'] = np.nan
    result, method, age = causal_fill(x)
    assert result.loc[idx[5:8], 'x'].tolist() == [10.] * 3
    assert result.loc[idx[8:17], 'x'].tolist() == [10.] * 9
    assert result.loc[idx[30:42], 'x'].notna().all()
    assert result.loc[idx[42:44], 'x'].isna().all()
    assert (method.loc[idx[8:17], 'x'] == 'median_original_past_24h_4_12h').all()
    assert age.loc[idx[42], 'x'] == 13
    # A filled value must not become a new "original" for the next median.
    isolated = pd.DataFrame({'x': [2.] + [np.nan] * 12}, index=idx[:13])
    got, _, _ = causal_fill(isolated)
    assert got.iloc[1:13, 0].eq(2).all()
    # A later observation cannot change already filled earlier hours.
    changed = x.copy()
    changed.loc[idx[44:], 'x'] = 999.
    later, _, _ = causal_fill(changed)
    pd.testing.assert_series_equal(result.loc[:idx[43], 'x'], later.loc[:idx[43], 'x'])
    print('V1 causal fill self-test passed')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    config = yaml.safe_load((V0 / 'config.yaml').read_text(encoding='utf-8'))
    out = ROOT / 'output'
    out.mkdir(parents=True, exist_ok=True)
    original, marked, labels, actions, manual = read_and_mark()
    raw_numeric = original.copy()
    for col in VARIABLES:
        raw_numeric[col] = pd.to_numeric(raw_numeric[col], errors='coerce')
    raw_hourly, _, _ = make_hourly(raw_numeric, config)
    before, observed_mask, facts = make_hourly(marked, config)
    after, method, age = causal_fill(before)
    assert before.index.equals(raw_hourly.index)
    assert after.index.equals(before.index)
    assert not (after.notna() & before.notna() & after.ne(before)).any().any()
    raw_hourly.to_parquet(out / 'hourly_original_numeric.parquet')
    before.to_parquet(out / 'hourly_before.parquet')
    after.to_parquet(out / 'hourly_after.parquet')
    before.to_csv(out / 'hourly_before.csv', encoding='utf-8-sig', na_rep='NaN')
    after.to_csv(out / 'hourly_after.csv', encoding='utf-8-sig', na_rep='NaN')
    observed_mask.to_parquet(out / 'original_observation_mask.parquet')
    method.to_parquet(out / 'fill_method.parquet')
    age.to_parquet(out / 'missing_run_age.parquet')
    actions.to_csv(out / 'V1置空单元格审计.csv', index=False, encoding='utf-8-sig')
    labels.to_csv(out / '异常标签原样副本.csv', index=False, encoding='utf-8-sig')
    manual.to_csv(out / '人工复核追加标签.csv', index=False, encoding='utf-8-sig')
    summary = []
    for col in VARIABLES:
        m = method[col]
        summary.append({'变量': col, '原始有效': int(raw_hourly[col].notna().sum()),
                        '异常新增置空': int((raw_hourly[col].notna() & before[col].isna()).sum()),
                        '前向填补': int(m.eq('ffill_original_1_3h').sum()),
                        '过去24h中位数': int(m.eq('median_original_past_24h_4_12h').sum()),
                        '剩余缺失': int(after[col].isna().sum())})
    overview = pd.DataFrame(summary)
    overview.to_csv(out / '逐变量V1处理统计.csv', index=False, encoding='utf-8-sig')
    samples = sample_summary(before, after, config)
    samples.to_csv(out / '样本可用性统计_24h输入.csv', index=False, encoding='utf-8-sig')
    (out / 'V1参数配置.json').write_text(json.dumps({
        'mode': 'causal_fill_with_offline_audit_anomaly_labels', 'source': str(SOURCE),
        'anomaly_action': 'all cells in anomaly label table -> NaN',
        'manual_TN_hours': sorted(MANUAL_TN_HOURS),
        'manual_TP_rule': 'original outflow TP > 1.0 -> NaN',
        'short_gap': '1-3h: latest original valid observation',
        'medium_gap': '4-12h: median of original valid observations in [t-24h,t-1h]',
        'long_gap': '13h onward: NaN', 'lookback_hours': LOOKBACK,
        'horizons_hours': HORIZONS, 'split': config['split'],
        'source_hourly_facts': facts}, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    write_report(overview, samples, out)
    plot_all(raw_hourly, before, after, method, out / 'figures')
    shutil.make_archive(str(out / 'V1时间序列图_全部14变量'), 'zip', out / 'figures')
    print(json.dumps({'hours': len(before), 'variables': len(VARIABLES),
                      'label_rows': len(labels), 'unique_labeled_cells': len(actions),
                      'newly_nan_cells': int(overview['异常新增置空'].sum()),
                      'manual_TN_cells': 2, 'manual_TP_cells': 34,
                      'ffill_cells': int(overview['前向填补'].sum()),
                      'median_cells': int(overview['过去24h中位数'].sum()),
                      'remaining_nan_cells': int(overview['剩余缺失'].sum()),
                      'figures': len(VARIABLES), 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
