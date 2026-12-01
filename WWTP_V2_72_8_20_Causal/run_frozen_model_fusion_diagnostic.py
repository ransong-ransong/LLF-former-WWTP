"""No training: frozen DLinear/ModernTCN complementarity on paired V2 windows."""
from __future__ import annotations

import json
import importlib
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import joblib
import numpy as np
import pandas as pd
import torch

from config import INPUTS, KEY_HORIZONS, ROOT, TARGETS, V0, V1
import run_v2_tuning as training


OUT = ROOT / '11_frozen_model_fusion_diagnostic'
STAGE = ROOT / '06_final_baseline'
SEEDS = (42, 43, 44, 45, 46)
MODELS = ('DLinear', 'ModernTCN')
ALPHAS = np.linspace(0.0, 1.0, 11, dtype=np.float64)


def source_dir(frozen, seed, model, target):
    item = frozen[model][target]
    return STAGE / 'five_seeds' / f'Seed{seed}' / 'runs' / model / target / f'Trial{item["Selected_trial"]:02d}'


def load_data(target, model, item):
    lb = item['Lookback']
    with np.load(ROOT / '05_lookback_search' / f'L{lb:03d}' / 'windows' / f'{target}.npz') as f:
        parts = {split: {key: f[f'{split}_{key}'] for key in ('x', 'y', 'mask', 'hour', 'anchor_pos')}
                 for split in ('validation', 'test')}
    scalers = joblib.load(STAGE / 'scalers' / f'L{lb:03d}' / f'{target}_train_scalers.joblib')
    xs, ys = scalers['input_scaler'], scalers['target_scaler']
    val = parts['validation']
    scaled_x = xs.transform(val['x'].reshape(-1, len(INPUTS))).reshape(val['x'].shape).astype(np.float32)
    assert val['x'].shape == (1187, lb, 11)
    assert parts['test']['x'].shape == (3171, lb, 11)
    assert np.isfinite(scaled_x).all()
    return parts, scaled_x, xs, ys


def val_inference(source, model, target, item, x, hours, ys, device):
    # The two official repositories both use top-level packages named models/layers.
    # Remove the previous repository's import cache before switching architectures.
    for key in list(sys.modules):
        if key in ('models', 'layers') or key.startswith(('models.', 'layers.')):
            del sys.modules[key]
    roots = [str(V0 / 'third_party' / 'TSLib_official'),
             str(V1 / 'third_party' / 'ModernTCN_official' / 'ModernTCN-Long-term-forecasting')]
    sys.path[:] = [entry for entry in sys.path if entry not in roots]
    sys.path.insert(0, roots[0 if model == 'DLinear' else 1])
    importlib.invalidate_caches()
    training.LOOKBACK = item['Lookback']
    net = training.Forecast24(model, target, item['Hyperparameters']).to(device)
    cp = torch.load(source / 'best_checkpoint.pt', map_location=device, weights_only=False)
    assert cp['Config'] == item['Hyperparameters']
    assert cp['Lookback'] == item['Lookback'] and cp['Target'] == target
    net.load_state_dict(cp['state_dict'])
    net.eval()
    with torch.no_grad():
        pred = training.predict_batches(net, torch.from_numpy(x).to(device),
                                        torch.from_numpy(hours).to(device))
    pred = pred * ys.scale_[0] + ys.mean_[0]
    assert pred.shape == (len(x), 24) and np.isfinite(pred).all()
    del net
    if device.type == 'cuda': torch.cuda.empty_cache()
    return pred


def metrics(y, mask, pred, persistence_rmse):
    return training.metrics_by_step(y, pred, mask, persistence_rmse)


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def csv(df, name):
    df.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig', float_format='%.15g')


def main():
    OUT.mkdir(exist_ok=True)
    frozen_path = STAGE / 'frozen_final_configurations.json'
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))['configurations']
    manifest = {'model_names': MODELS, 'targets': TARGETS, 'seeds': SEEDS,
        'alpha_grid': ALPHAS.tolist(), 'weights': 'one alpha per Target×Horizon, shared across five seeds',
        'alpha_selection': 'pooled five-seed Validation masked MSE; tie picks smaller alpha',
        'validation_caveat': 'Validation had already selected checkpoint by early stopping',
        'test_role': 'V2 development evaluation; Test was used earlier for baseline configuration selection',
        'oracle_rule': 'at each Test sample/horizon choose smaller absolute error; illustrative unattainable upper bound',
        'lookbacks': {m: {t: frozen[m][t]['Lookback'] for t in TARGETS} for m in MODELS},
        'frozen_config_sha256': training.sha256(frozen_path),
        'training_code_sha256': training.sha256(ROOT / 'run_v2_tuning.py'),
        'retraining': False}
    path = OUT / 'experiment_manifest.json'
    if path.exists(): assert json.loads(path.read_text(encoding='utf-8')) == json.loads(json.dumps(manifest))
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Inference device: {device}', flush=True)
    rows, weight_rows, correlation_rows, seed_correlation_rows, reproduction = [], [], [], [], []
    per_seed_mean = []
    for target in TARGETS:
        data = {}
        for model in MODELS:
            item = frozen[model][target]
            parts, scaled_x, _, ys = load_data(target, model, item)
            data[model] = {'item': item, 'parts': parts, 'x': scaled_x, 'ys': ys}
        ref = data['ModernTCN']['parts']
        other = data['DLinear']['parts']
        for split in ('validation', 'test'):
            for key in ('anchor_pos', 'hour', 'mask'):
                np.testing.assert_array_equal(ref[split][key], other[split][key])
            np.testing.assert_array_equal(ref[split]['y'], other[split]['y'])
        val_y, val_mask = ref['validation']['y'], ref['validation']['mask']
        test_y, test_mask = ref['test']['y'], ref['test']['mask']
        valid_test = ref['test']
        persistence = np.repeat(valid_test['x'][:, -1, INPUTS.index(target), None], 24, axis=1)
        baseline_rmse = training.metrics_by_step(test_y, persistence, test_mask).RMSE.to_numpy()
        val_preds, test_preds = {}, {}
        for model in MODELS:
            part = data[model]
            vp, tp = [], []
            for seed in SEEDS:
                source = source_dir(frozen, seed, model, target)
                meta = json.loads((source / 'metrics.json').read_text(encoding='utf-8'))
                assert meta['Seed'] == seed and meta['Hyperparameters'] == part['item']['Hyperparameters']
                assert meta['Lookback'] == part['item']['Lookback']
                assert meta['Test_windows'] == 3171 and meta['Test_true_labels'] == int(test_mask.sum())
                cached = OUT / 'validation_predictions' / model / target / f'Seed{seed}.npy'
                if cached.exists():
                    pred = np.load(cached)
                else:
                    pred = val_inference(source, model, target, part['item'], part['x'],
                        part['parts']['validation']['hour'], part['ys'], device)
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cached, pred)
                vp.append(pred)
                test_pred = np.load(source / 'test_prediction.npy')
                assert test_pred.shape == test_y.shape and np.isfinite(test_pred).all()
                tp.append(test_pred)
                h = metrics(test_y, test_mask, test_pred, baseline_rmse)
                assert abs(h.RMSE_skill.mean() - meta['Test_mean_skill']) < 1e-10
                print(f'{target} {model} seed{seed}: val ready, frozen Test skill {h.RMSE_skill.mean():.4%}', flush=True)
            val_preds[model] = np.stack(vp).astype(np.float64)
            test_preds[model] = np.stack(tp).astype(np.float64)
        np.savez_compressed(OUT / f'{target}_validation_alignment.npz',
            anchor_pos=ref['validation']['anchor_pos'], y=val_y, mask=val_mask)
        vl = val_preds['DLinear']; vt = val_preds['ModernTCN']
        dl = test_preds['DLinear']; tc = test_preds['ModernTCN']
        assert vl.shape == vt.shape == (5, 1187, 24)
        assert dl.shape == tc.shape == (5, 3171, 24)
        alpha = np.empty(24, dtype=np.float64)
        alpha_hindsight = np.empty(24, dtype=np.float64)
        for h in range(24):
            vm = val_mask[:, h]
            yv = val_y[vm, h][None, :]
            val_mse = [float(np.mean((a * vl[:, vm, h] + (1-a) * vt[:, vm, h] - yv)**2)) for a in ALPHAS]
            ix = int(np.argmin(val_mse)); alpha[h] = ALPHAS[ix]
            tm = test_mask[:, h]
            yt = test_y[tm, h][None, :]
            test_mse = [float(np.mean((a * dl[:, tm, h] + (1-a) * tc[:, tm, h] - yt)**2)) for a in ALPHAS]
            jx = int(np.argmin(test_mse)); alpha_hindsight[h] = ALPHAS[jx]
            weight_rows.append({'Target': target, 'Horizon': h+1, 'Alpha_DLinear_Validation': alpha[h],
                'Alpha_DLinear_Test_hindsight': alpha_hindsight[h], 'Validation_MSE_selected': val_mse[ix],
                'Validation_MSE_ModernTCN': val_mse[0], 'Validation_MSE_DLinear': val_mse[-1],
                'Test_MSE_hindsight': test_mse[jx]})
            a = (dl[:, tm, h] - yt).ravel()
            b = (tc[:, tm, h] - yt).ravel()
            seed_corr = [pearson(dl[s, tm, h]-yt[0], tc[s, tm, h]-yt[0]) for s in range(5)]
            correlation_rows.append({'Target': target, 'Horizon': h+1,
                'Pearson_error_corr_pooled': pearson(a, b),
                'Pearson_error_corr_seed_mean': float(np.mean(seed_corr)),
                'Pearson_error_corr_seed_std': float(np.std(seed_corr, ddof=1)),
                'N_masked_pairs_pooled': int(a.size),
                'DLinear_lower_abs_error_fraction': float(np.mean(np.abs(a) < np.abs(b)))})
            for seed, corr in zip(SEEDS, seed_corr):
                seed_correlation_rows.append({'Target': target, 'Horizon': h+1, 'Seed': seed,
                    'Pearson_error_corr': corr, 'N_true_labels': int(tm.sum())})
        fusion = alpha[None, None, :] * dl + (1-alpha[None, None, :]) * tc
        half = .5 * dl + .5 * tc
        hindsight = alpha_hindsight[None, None, :] * dl + (1-alpha_hindsight[None, None, :]) * tc
        oracle = np.where(np.abs(dl - test_y[None]) < np.abs(tc - test_y[None]), dl, tc)
        predictions = {'DLinear': dl, 'ModernTCN': tc, 'EqualBlend': half,
                       'ValidationSelectedFusion': fusion,
                       'TestHindsightGrid_UpperBound': hindsight,
                       'PerSampleOracle_UpperBound': oracle}
        for model in ('EqualBlend','ValidationSelectedFusion',
                      'TestHindsightGrid_UpperBound','PerSampleOracle_UpperBound'):
            dest = OUT/'fused_predictions'/target
            dest.mkdir(parents=True, exist_ok=True)
            for seed_ix, seed in enumerate(SEEDS):
                np.save(dest/f'{model}_Seed{seed}.npy', predictions[model][seed_ix])
        for seed_ix, seed in enumerate(SEEDS):
            for model, arr in predictions.items():
                hframe = metrics(test_y, test_mask, arr[seed_ix], baseline_rmse)
                for metric in hframe.to_dict('records'):
                    rows.append({'Target': target, 'Seed': seed, 'Model': model,
                                 'Lookback_DLinear': data['DLinear']['item']['Lookback'],
                                 'Lookback_ModernTCN': data['ModernTCN']['item']['Lookback'], **metric})
                per_seed_mean.append({'Target': target, 'Seed': seed, 'Model': model,
                    'Mean_MAE': float(hframe.MAE.mean()), 'Mean_RMSE': float(hframe.RMSE.mean()),
                    'Mean_R2': float(hframe.R2.mean()), 'Mean_skill': float(hframe.RMSE_skill.mean()),
                    'Horizon_wins_Persistence': int((hframe.RMSE_skill > 0).sum())})
    horizon = pd.DataFrame(rows)
    seed_means = pd.DataFrame(per_seed_mean)
    assert len(horizon) == 4*5*6*24 and len(seed_means) == 4*5*6
    corr = pd.DataFrame(correlation_rows)
    weights = pd.DataFrame(weight_rows)
    seed_corr = pd.DataFrame(seed_correlation_rows)
    csv(horizon, '各模型逐seed完整H1-H24指标')
    csv(seed_means, '各模型逐seed逐目标24步均值')
    csv(weights, '各目标各Horizon融合权重')
    csv(corr, '逐目标逐Horizon误差Pearson相关')
    csv(seed_corr, '逐seed误差Pearson相关')
    by_h = horizon.groupby(['Target','Model','Horizon'],sort=False).agg(
        MAE_mean=('MAE','mean'),MAE_std=('MAE','std'),RMSE_mean=('RMSE','mean'),RMSE_std=('RMSE','std'),
        R2_mean=('R2','mean'),R2_std=('R2','std'),Skill_mean=('RMSE_skill','mean'),Skill_std=('RMSE_skill','std')).reset_index()
    csv(by_h, '五seed完整H1-H24汇总')
    csv(by_h[by_h.Horizon.isin(KEY_HORIZONS)], '五seed重点时长汇总')
    target_sum = seed_means.groupby(['Target','Model'],sort=False).agg(
        Skill_mean=('Mean_skill','mean'),Skill_std=('Mean_skill','std'),
        MAE_mean=('Mean_MAE','mean'),MAE_std=('Mean_MAE','std'),
        RMSE_mean=('Mean_RMSE','mean'),RMSE_std=('Mean_RMSE','std'),
        R2_mean=('Mean_R2','mean'),R2_std=('Mean_R2','std')).reset_index()
    csv(target_sum, '各目标五seed结果')
    overall_seed = seed_means.groupby(['Seed','Model'],sort=False).agg(
        Overall_skill=('Mean_skill','mean'),Overall_R2=('Mean_R2','mean'),
        Wins_Persistence_96=('Horizon_wins_Persistence','sum')).reset_index()
    csv(overall_seed, '逐seed整体结果')
    overall = overall_seed.groupby('Model',sort=False).agg(
        Overall_skill_mean=('Overall_skill','mean'),Overall_skill_std=('Overall_skill','std'),
        Overall_R2_mean=('Overall_R2','mean'),Wins_Persistence_mean=('Wins_Persistence_96','mean')).reset_index()
    csv(overall, '整体五seed结果')
    base = overall_seed[overall_seed.Model == 'ModernTCN'].set_index('Seed').Overall_skill
    fusion_result = overall_seed[overall_seed.Model == 'ValidationSelectedFusion'].set_index('Seed').Overall_skill
    gain = fusion_result - base
    assert len(gain) == 5
    csv(pd.DataFrame({'Seed': list(SEEDS), 'Fusion_minus_ModernTCN_Overall_skill': gain.loc[list(SEEDS)].to_numpy()}), '逐seed融合增益')
    corr_mean = float(corr.Pearson_error_corr_seed_mean.mean())
    val_selected = float(overall.loc[overall.Model=='ValidationSelectedFusion','Overall_skill_mean'].iloc[0])
    tcn = float(overall.loc[overall.Model=='ModernTCN','Overall_skill_mean'].iloc[0])
    hindsight = float(overall.loc[overall.Model=='TestHindsightGrid_UpperBound','Overall_skill_mean'].iloc[0])
    oracle_score = float(overall.loc[overall.Model=='PerSampleOracle_UpperBound','Overall_skill_mean'].iloc[0])
    decision = {'validation_selected_gain_over_ModernTCN': val_selected-tcn,
        'fusion_positive_seeds': int((gain>0).sum()),
        'test_hindsight_grid_gain_over_ModernTCN': hindsight-tcn,
        'per_sample_oracle_gain_over_ModernTCN': oracle_score-tcn,
        'error_correlation_mean_of_96_target_horizons': corr_mean,
        'alpha_0_1_fraction': float(np.mean((weights.Alpha_DLinear_Validation==0)|(weights.Alpha_DLinear_Validation==1))),
        'no_training': True, 'validation_weights_shared_across_seeds': True}
    (OUT/'decision_diagnostics.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    for r in overall.itertuples():
        print(f'{r.Model}: Overall skill {r.Overall_skill_mean:.4%}±{r.Overall_skill_std:.4%}',flush=True)
    print(decision,flush=True)


if __name__ == '__main__': main()
