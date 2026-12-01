"""先按完整小时轴分割，再顺序做 V2 因果填补与 24→24 窗口。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import INPUTS, LOOKBACK, PRED_LEN, ROOT, SOURCE, TARGETS, V1

sys.path.insert(0, str(V1))
from prepare_v1 import causal_fill  # noqa: E402

PARTS = ('train', 'validation', 'test')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def split_index(index: pd.DatetimeIndex) -> dict:
    n = len(index)
    cut_train = int(np.floor(n * .72))
    cut_validation = int(np.floor(n * .80))
    if n != 26304 or cut_train <= 0 or cut_validation <= cut_train:
        raise AssertionError('完整时间轴长度或比例异常')
    intervals = ((0, cut_train), (cut_train, cut_validation), (cut_validation, n))
    result = {}
    for part, (left, right) in zip(PARTS, intervals):
        result[part] = {
            'start': str(index[left]), 'end': str(index[right - 1]),
            'hours': int(right - left), 'ratio_realized': (right - left) / n,
            'start_pos': left, 'end_pos_exclusive': right,
        }
    assert sum(v['hours'] for v in result.values()) == n
    return result


def make_windows(before: pd.DataFrame, after: pd.DataFrame,
                 split: dict, target: str, lookback: int = LOOKBACK) -> dict:
    """全 24 个目标小时归属同一 split；历史输入可跨上一边界。"""
    index = before.index
    values = after.loc[:, INPUTS].to_numpy(dtype=np.float32)
    truth = before[target].to_numpy(dtype=np.float32)
    valid_input = np.isfinite(values).all(axis=1)
    input_window_ok = pd.Series(valid_input).rolling(
        lookback, min_periods=lookback).sum().eq(lookback).to_numpy()
    anchors = np.flatnonzero(input_window_ok)
    anchors = anchors[anchors + PRED_LEN < len(index)]
    result = {}
    for part in PARTS:
        left = split[part]['start_pos']
        right = split[part]['end_pos_exclusive']
        use = anchors[(anchors + 1 >= left) & (anchors + PRED_LEN < right)]
        x_pos = use[:, None] - lookback + 1 + np.arange(lookback)
        y_pos = use[:, None] + 1 + np.arange(PRED_LEN)
        y = truth[y_pos]
        mask = np.isfinite(y)
        keep = mask.any(axis=1)
        use, y, mask = use[keep], y[keep], mask[keep]
        x = values[x_pos[keep]]
        if not len(use) or not np.isfinite(x).all():
            raise AssertionError(f'{target} {part} 没有有效输入窗口')
        if not mask.any(axis=1).all():
            raise AssertionError('全缺失标签样本未跳过')
        if (use + 1 < left).any() or (use + PRED_LEN >= right).any():
            raise AssertionError('未来标签跨 split')
        if not ((index[use + 1] - index[use]) == pd.Timedelta(hours=1)).all():
            raise AssertionError('H1 标签错位')
        if not ((index[use + PRED_LEN] - index[use]) == pd.Timedelta(hours=PRED_LEN)).all():
            raise AssertionError('H24 标签错位')
        result[part] = {
            'x': x, 'y': y, 'mask': mask,
            'anchor_pos': use, 'hour': index[use + 1].hour.to_numpy(dtype=np.int64),
        }
    return result


def save_windows(target: str, data: dict, index: pd.DatetimeIndex, directory: Path,
                 lookback: int = LOOKBACK) -> dict:
    out = {}
    audit = []
    rng = np.random.default_rng(42)
    for part, block in data.items():
        out[f'{part}_x'] = block['x']
        out[f'{part}_y'] = block['y']
        out[f'{part}_mask'] = block['mask']
        out[f'{part}_hour'] = block['hour']
        out[f'{part}_anchor_pos'] = block['anchor_pos']
        picks = rng.choice(len(block['x']), size=min(25, len(block['x'])), replace=False)
        for i in sorted(picks):
            pos = int(block['anchor_pos'][i])
            audit.append({
                'Target': target, 'Split': part, 'Forecast_origin': str(index[pos]),
                'Input_start': str(index[pos - lookback + 1]),
                'Input_end': str(index[pos]), 'H1_time': str(index[pos + 1]),
                'H24_time': str(index[pos + PRED_LEN]),
                'H1_offset_h': (index[pos + 1] - index[pos]).total_seconds() / 3600,
                'H24_offset_h': (index[pos + PRED_LEN] - index[pos]).total_seconds() / 3600,
                'Target_mask_valid_count': int(block['mask'][i].sum()),
            })
    np.savez(directory / f'{target}.npz', **out)
    return {'Target': target,
            **{f'{part}_origins': len(block['x']) for part, block in data.items()},
            **{f'{part}_true_labels': int(block['mask'].sum()) for part, block in data.items()},
            'audit': audit}


def main() -> None:
    for folder in ('00_data_split', '01_causal_processing', '02_window_audit',
                   '03_all_model_tuning', '04_model_ranking', '05_lookback_search',
                   '06_final_baseline', '07_predictions', 'windows'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    before = pd.read_parquet(SOURCE / 'hourly_before.parquet')
    v1_after = pd.read_parquet(SOURCE / 'hourly_after.parquet')
    index = before.index
    if len(before) != 26304 or not index.equals(v1_after.index):
        raise AssertionError('V1 异常置空数据或时间轴已变化')
    if index[0] != pd.Timestamp('2022-01-01') or index[-1] != pd.Timestamp('2024-12-31 23:00'):
        raise AssertionError('必须从完整 2022--2024 小时轴开始')
    if not index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise AssertionError('原始轴不连续')
    split = split_index(index)  # 切分在填补和建窗之前完成。
    manifest = {
        'version': 'WWTP_V2_72_8_20_Causal', 'total_hours': len(index),
        'split_rule': 'floor(0.72*N), floor(0.80*N) on full hourly axis',
        'splits': split, 'source_before_sha256': sha256(SOURCE / 'hourly_before.parquet'),
        'source_v1_after_sha256': sha256(SOURCE / 'hourly_after.parquet'),
        'lookback': LOOKBACK, 'pred_len': PRED_LEN,
        'inputs': INPUTS, 'targets': TARGETS,
        'test_role': 'model_and_hyperparameter_selection',
        'anomaly_label_provenance': 'V1 manually reviewed plus offline historical audit',
    }
    path = ROOT / '00_data_split' / 'split_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != json.loads(json.dumps(manifest)):
        raise RuntimeError('已有 V2 划分与当前数据不一致')
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    pd.DataFrame([{'Split': k, **v} for k, v in split.items()]).to_csv(
        ROOT / '00_data_split' / 'split_manifest.csv', index=False, encoding='utf-8-sig')

    after, method, age = causal_fill(before)
    # V1 使用同一因果规则；独立重算后逐值校验，防止版本漂移。
    if not after.equals(v1_after):
        diff = ~(after.eq(v1_after) | (after.isna() & v1_after.isna()))
        raise AssertionError(f'V2 重算与已审核的 V1 因果值不同：{int(diff.to_numpy().sum())}格')
    after.to_parquet(ROOT / '01_causal_processing' / 'hourly_after_v2.parquet')
    method.to_parquet(ROOT / '01_causal_processing' / 'fill_method_v2.parquet')
    summary = []
    for col in before.columns:
        for part, bounds in split.items():
            sl = slice(bounds['start'], bounds['end'])
            m = method.loc[sl, col]
            summary.append({
                'Variable': col, 'Split': part, 'Hours': bounds['hours'],
                'Original_true': int(before.loc[sl, col].notna().sum()),
                'Original_missing_or_invalid': int(before.loc[sl, col].isna().sum()),
                'Ffill_1_3h': int(m.eq('ffill_original_1_3h').sum()),
                'Past24h_median_4_12h': int(m.eq('median_original_past_24h_4_12h').sum()),
                'Unfilled': int(m.eq('unfilled').sum()),
                'Run_age_ge13_and_unfilled': int((age.loc[sl, col].ge(13) & after.loc[sl, col].isna()).sum()),
            })
    pd.DataFrame(summary).to_csv(
        ROOT / '01_causal_processing' / 'causal_imputation_summary.csv',
        index=False, encoding='utf-8-sig')

    rows, audits = [], []
    for target in TARGETS:
        data = make_windows(before, after, split, target)
        item = save_windows(target, data, index, ROOT / 'windows')
        rows.append({k: v for k, v in item.items() if k != 'audit'})
        audits.extend(item['audit'])
    pd.DataFrame(rows).to_csv(ROOT / '02_window_audit' / 'forecast_origin_counts.csv',
                              index=False, encoding='utf-8-sig')
    pd.DataFrame(audits).to_csv(ROOT / '02_window_audit' / 'random_window_audit.csv',
                                index=False, encoding='utf-8-sig')
    print(pd.DataFrame([{'Split': k, **v} for k,v in split.items()]).to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))
    print('V2 时间划分、因果处理和 24→24 窗口完成。', flush=True)


if __name__ == '__main__':
    main()
