"""Read the marked copies, restore shift-only cells, audit and prepare V0 splits."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


VARIABLES = [
    '进水_COD', '进水_氨氮', '进水_流量', '出水_COD', '出水_氨氮', '出水_总氮',
    '出水_总磷', '出水_pH平均', '出水_pH最大', '出水_pH最小', '出水_流量',
    '出水_水温平均', '出水_水温最大', '出水_水温最小',
]
TEMPERATURE = {'出水_水温平均', '出水_水温最大', '出水_水温最小'}
META = ['源文件', '工作表', 'Excel行号', '站点', '时间']
KEY = ['源文件', '工作表', 'Excel行号', '站点']
BUCKETS = [('1 h', 1, 1), ('2 h', 2, 2), ('3 h', 3, 3), ('4–6 h', 4, 6),
           ('7–12 h', 7, 12), ('13–24 h', 13, 24), ('>24 h', 25, 10**9)]


def norm(text: str) -> str:
    return re.sub(r'[\s_\-－—（）()]', '', str(text)).lower()


def locate(columns: list[str]) -> dict[str, str]:
    """Map actual workbook headers to canonical names without changing source."""
    candidates = {norm(c): c for c in columns}
    mapping = {}
    for target in VARIABLES:
        source = candidates.get(norm(target))
        if source is None:
            raise ValueError(f'找不到变量 {target}; 现有列: {columns}')
        mapping[target] = source
    return mapping


def read_inputs(root: Path, cfg: dict):
    def path(name):
        return (root / cfg['input'][name]).resolve()
    cleaned = pd.read_excel(path('cleaned'), sheet_name='置空后副本', dtype=object)
    original = pd.read_excel(path('original'), sheet_name='原始数据副本', dtype=object)
    labels = pd.read_excel(path('labels'), sheet_name='异常标签', dtype=object)
    mapping = locate(list(cleaned.columns))
    assert len(cleaned) == len(original)
    assert cleaned[KEY].equals(original[KEY])
    cleaned = cleaned.rename(columns={v: k for k, v in mapping.items()})
    original = original.rename(columns={v: k for k, v in mapping.items()})
    for col in VARIABLES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce')
        original[col] = pd.to_numeric(original[col], errors='coerce')
    return cleaned, original, labels, mapping


def restore_shift_only(cleaned: pd.DataFrame, original: pd.DataFrame,
                       labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Only restore a cell when Q04-shift was its sole actionable label."""
    actionable = labels[labels['处理动作'].isin(['置NaN', '保持NaN'])].copy()
    grouped = actionable.groupby(KEY + ['指标'], dropna=False)['规则ID'].agg(lambda x: set(x))
    only = grouped[grouped.map(lambda x: x == {'Q04-shift'})].reset_index()
    row_lookup = {tuple(x): i for i, x in enumerate(cleaned[KEY].itertuples(index=False, name=None))}
    restored = []
    for row in only.itertuples(index=False):
        source, sheet, excel_row, site, metric, _ = row
        key = (source, sheet, excel_row, site)
        idx = row_lookup.get(key)
        col = f'{site}_{metric}'
        if idx is None or col not in VARIABLES:
            continue
        raw = original.at[idx, col]
        if pd.notna(raw) and pd.isna(cleaned.at[idx, col]):
            cleaned.at[idx, col] = raw
            restored.append({'源文件': source, '工作表': sheet, 'Excel行号': excel_row,
                             '站点': site, '指标': metric, '恢复原始值': raw,
                             '依据': '唯一置空规则为Q04-shift；从原始数据副本恢复'})
    return cleaned, pd.DataFrame(restored, columns=['源文件', '工作表', 'Excel行号', '站点', '指标', '恢复原始值', '依据'])


def make_hourly(cleaned: pd.DataFrame, cfg: dict):
    cleaned = cleaned.copy()
    cleaned['时间'] = pd.to_datetime(cleaned['时间'], errors='coerce')
    problems = {'时间列名称': '时间',
                '解析后时间表示': 'YYYY-MM-DD HH:MM:SS',
                '时间无法解析': int(cleaned['时间'].isna().sum()),
                '原表是否严格排序': bool(cleaned['时间'].is_monotonic_increasing)}
    first = min(pd.Timestamp(cfg['split'][x][0]) for x in ('train', 'validation', 'test'))
    last = max(pd.Timestamp(cfg['split'][x][1]) for x in ('train', 'validation', 'test')) + pd.Timedelta(hours=23)
    timeline = pd.date_range(first, last, freq='h', name='timestamp')
    chunks = []
    for site in ['进水', '出水']:
        cols = [x for x in VARIABLES if x.startswith(site + '_')]
        part = cleaned[cleaned['站点'] == site].copy()
        problems[f'{site}重复时间'] = int(part['时间'].duplicated().sum())
        if part['时间'].isna().any() or part['时间'].duplicated().any():
            raise ValueError(f'{site} 时间不可唯一对齐，需人工核查')
        part = part.sort_values('时间').set_index('时间')[cols]
        problems[f'{site}源记录小时'] = len(part)
        problems[f'{site}无源记录小时'] = len(timeline.difference(part.index))
        problems[f'{site}源记录时间范围'] = f'{part.index.min()} 至 {part.index.max()}'
        problems[f'{site}相邻记录恰好1小时比例'] = float(
            part.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).mean())
        chunks.append(part)
    full = pd.concat([part.reindex(timeline) for part in chunks], axis=1)[VARIABLES]
    mask = full.notna().astype('int8')
    problems['统计轴开始'] = str(timeline[0]); problems['统计轴结束'] = str(timeline[-1])
    problems['统计轴小时'] = len(timeline); problems['源记录行数'] = len(cleaned)
    problems['源记录唯一时间数'] = int(cleaned['时间'].nunique())
    problems['按小时完整统计轴缺失'] = int(len(timeline) - cleaned['时间'].nunique())
    return full, mask, problems


def gap_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in frame:
        absent = frame[col].isna().to_numpy()
        changes = np.diff(np.r_[False, absent, False].astype('int8'))
        lengths = np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1)
        for name, low, high in BUCKETS:
            subset = lengths[(lengths >= low) & (lengths <= high)]
            rows.append({'变量': col, '连续缺失长度': name, '缺失段数': len(subset),
                         '缺失点数': int(subset.sum())})
    return pd.DataFrame(rows)


def split_and_interpolate(full: pd.DataFrame, mask: pd.DataFrame, cfg: dict,
                          out: Path):
    out.mkdir(parents=True, exist_ok=True)
    splits = {}
    summary = []
    for name in ('train', 'validation', 'test'):
        start, end = cfg['split'][name]
        before = full.loc[str(start):str(end) + ' 23:00:00'].copy()
        source_mask = mask.loc[before.index].copy()
        # Time interpolation uses only the current split. This is intentionally offline.
        inside = before.interpolate(method='time', limit_area='inside')
        method = pd.DataFrame('original', index=before.index, columns=before.columns)
        method[before.isna() & inside.notna()] = 'linear_interpolation'
        after = inside.ffill().bfill()
        method[inside.isna() & after.notna()] = 'boundary_fill'
        if after.isna().any().any():
            bad = list(after.columns[after.isna().any()])
            raise ValueError(f'{name} 内变量完全无有效值，不能插值: {bad}')
        if not after.loc[source_mask.eq(1).any(axis=1)].empty:
            assert np.allclose(after.where(source_mask.eq(1)).fillna(0),
                               before.where(source_mask.eq(1)).fillna(0))
        before.to_parquet(out / f'{name}_before.parquet')
        after.to_parquet(out / f'{name}_after.parquet')
        source_mask.to_parquet(out / f'{name}_mask.parquet')
        method.to_parquet(out / f'{name}_fill_method.parquet')
        splits[name] = {'before': before, 'after': after, 'mask': source_mask, 'method': method}
        summary.append({'Dataset': name, 'Start time': str(before.index[0]),
                        'End time': str(before.index[-1]), 'Rows': len(before),
                        'Valid rows': int(before.notna().all(axis=1).sum()),
                        'Missing counts': int(before.isna().sum().sum()),
                        'Linear interpolation': int(method.eq('linear_interpolation').sum().sum()),
                        'Boundary fill': int(method.eq('boundary_fill').sum().sum())})
    return splits, pd.DataFrame(summary)


def save_versions(splits: dict, out: Path):
    for version, cols in [('14vars', VARIABLES),
                          ('11vars', [x for x in VARIABLES if x not in TEMPERATURE])]:
        folder = out / f'dataset_{version}'
        folder.mkdir(parents=True, exist_ok=True)
        for split, objects in splits.items():
            for key in ('before', 'after', 'mask', 'method'):
                objects[key][cols].to_parquet(folder / f'{split}_{key}.parquet')


def make_windows(splits: dict, columns: list[str], target: str, lookback: int,
                 horizon: int = 1):
    """Direct H-step forecast: a window ending at t is labelled with y[t+H]."""
    if lookback < 1 or horizon < 1:
        raise ValueError('lookback and horizon must be positive integers')
    data = {}
    for name, objects in splits.items():
        x = objects['after'][columns].to_numpy(dtype='float32')
        y = objects['before'][target].to_numpy(dtype='float32')
        valid = objects['mask'][target].to_numpy(dtype=bool)
        input_mask = objects['mask'][columns].to_numpy(dtype='float32')
        label_positions = np.arange(lookback + horizon - 1, len(x))
        input_ends = label_positions - horizon
        windows = np.lib.stride_tricks.sliding_window_view(x, lookback, axis=0)
        windows = windows[:len(label_positions)].transpose(0, 2, 1).copy()
        mask_windows = np.lib.stride_tricks.sliding_window_view(input_mask, lookback, axis=0)
        ratio = 1 - mask_windows[:len(label_positions)].mean(axis=(1, 2))
        index = objects['after'].index
        data[name] = {'x': windows, 'y': y[label_positions],
                      'valid': valid[label_positions],
                      'ratio': ratio.astype('float32'),
                      'timestamp': index[label_positions],
                      'input_end_timestamp': index[input_ends]}
        assert data[name]['x'].shape[1:] == (lookback, len(columns))
        assert len(data[name]['x']) == len(data[name]['y'])
        assert (data[name]['timestamp'] - data[name]['input_end_timestamp'] ==
                pd.Timedelta(hours=horizon)).all()
    return data


def fit_scalers(splits: dict, cols: list[str], target: str, out: Path):
    import joblib
    x_scaler = StandardScaler().fit(splits['train']['after'][cols].to_numpy())
    y_valid = splits['train']['before'][target].dropna().to_numpy().reshape(-1, 1)
    y_scaler = StandardScaler().fit(y_valid)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({'x': x_scaler, 'y': y_scaler, 'columns': cols, 'target': target},
                out / 'scalers.joblib')
    return x_scaler, y_scaler
