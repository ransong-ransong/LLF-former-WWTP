"""Fill only14 missing early-stop results; reuse26 baseline/Combined results.

Frozen V2/configs. Existing stage76 train_epoch and inference are reused.
Maximum100, patience10, min_delta1e-5; strict minimum Val MSE checkpoint.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import run_universal_lag_fredf as V

ROOT = V.ROOT
OUT = ROOT / '79_baseline_earlystop100_comparison'
REVIEW = ROOT / '78_baseline_five_seed_completion/early_stop100_review'
FAMILIES = ['TimeEmb', 'DLinear_shared', 'PatchTST', 'CMamba', 'TimeMixer', 'ModernTCN', 'iTransformer']
SEEDS = [2, 12, 22, 32, 42]
MODELS = FAMILIES + ['Combined']
RECORDS = []
INVENTORY = []
CODE = ''


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(name, obj):
    V.E.write_json(OUT / name, obj)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv(name, rows):
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def replay(frame):
    best = reference = float('inf')
    selected = wait = 0
    for r in frame.iloc[:100].itertuples():
        value = r.Validation_masked_MSE
        if value < best:
            best, selected = value, r.Epoch
        if value < reference - 1e-5:
            reference, wait = value, 0
        else:
            wait += 1
        if wait >= 10:
            return int(r.Epoch), int(selected), float(best)
    assert len(frame) >= 100
    return 100, int(selected), float(best)


def check_hashes():
    manifest = read(OUT / 'manifest.json')
    for section in ['Source_hashes', 'Reference_hashes']:
        for p, expected in manifest[section].items():
            assert sha(p) == expected, 'Frozen hash mismatch: ' + p


def setup():
    global RECORDS, INVENTORY, CODE
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    INVENTORY = read(REVIEW / 'inventory.json')
    checks = read(REVIEW / 'checkpoint_verification.json')
    V.REFS = {r['Model']: r for r in read(ROOT / '29_innovation_research/retained_models.json')['Retained_models']}
    V.OUT = OUT
    old = read(ROOT / '78_baseline_five_seed_completion/manifest.json')
    sources = dict(old['Source_hashes'])
    sources[str(Path(__file__).resolve())] = sha(__file__)
    refs = dict(old['Reference_hashes'])
    refs.update(read(REVIEW / 'source_hashes.json'))
    refs.update(read(ROOT / '77_combined_ablation_sensitivity/Combined_100epoch_earlystop_replay_audit.json')['Source_hashes'])
    for p in [REVIEW / f for f in ['inventory.json', 'checkpoint_verification.json', 'audit.json', 'review_complete.json']]:
        refs[str(p)] = sha(p)
    reuse = []
    for check in checks:
        row = next(r for r in INVENTORY if (r['Family'], r['Seed']) == (check['Family'], check['Seed']))
        legacy = check['Historical_same_config']
        metric = check['Metric']
        path = Path(row['Legacy_metric_path']).parent if legacy else Path(metric['Path'])
        timing = 'historical_actual_earlystop_fit' if legacy else 'observed_prefix_of_fixed200_fit'
        elapsed = metric['Training_time_s'] if legacy else row['Prefix_elapsed_s']
        reuse.append(dict(Model=row['Family'], Seed=row['Seed'], Selected_epoch=row['Selected_epoch'],
                          Stop_epoch=row['Stop_epoch'], Validation_MSE=row['Selected_Val_MSE'],
                          Path=str(path), Checkpoint=row['Checkpoint'], Reused=True, Legacy=legacy,
                          Timing_kind=timing, Training_s=elapsed, From_fixed200=True,
                          Validation_prediction=str(REVIEW / 'readonly_forward' / f'{row["Family"]}__s{row["Seed"]}' / 'validation_prediction.npy') if legacy else str(path / 'validation_prediction.npy')))
    combined = read(ROOT / '77_combined_ablation_sensitivity/results.json')
    combo_stops = read(ROOT / '77_combined_ablation_sensitivity/Combined_100epoch_earlystop_replay_audit.json')['Results']
    for row in combo_stops:
        r = next(r for r in combined if r['Variant'] == 'Lag_FreDF' and r['Seed'] == row['Seed'] and r['Criterion'] == 'best_val_mse')
        assert r['Epoch'] == row['Selected_epoch']
        reuse.append(dict(Model='Combined', Seed=row['Seed'], Selected_epoch=row['Selected_epoch'],
                          Stop_epoch=row['Stop_epoch'], Validation_MSE=row['Selected_Validation_MSE'],
                          Path=r['Path'], Checkpoint=row['Checkpoint_path'], Reused=True, Legacy=False,
                          Timing_kind='observed_prefix_of_fixed200_fit', Training_s=row['Prefix_elapsed_s'], From_fixed200=True,
                          Validation_prediction=str(Path(r['Path']) / 'validation_prediction.npy')))
    assert len(reuse) == 26
    for r in reuse:
        for p in [Path(r['Checkpoint']), Path(r['Validation_prediction']), *[Path(r['Path']) / f for f in ['prediction.npy', 'horizon_metrics.csv']]]:
            refs[str(p)] = sha(p)
    pending = [r for r in INVENTORY if r['Status'] in ['epoch_only_weight_missing', 'no_trajectory']]
    assert len(pending) == 14 and sum(r['Status'] == 'no_trajectory' for r in pending) == 4
    plan = dict(Models=MODELS, Seeds=SEEDS, Max_epochs=100, Patience=10, Min_delta=1e-5,
                Checkpoint='strict minimum original standardized four-target Validation masked MSE sum; earliest tie',
                Early_stopping='reset patience only below stop_reference-min_delta; stop at10 or maximum100',
                New_fits=14, Missing_weight_reconstructions=10, Previously_untrained_CMamba=4,
                Reused_baselines=21, Reused_Combined=5, Total_final_results=40,
                Schedule=[dict(Model=r['Family'], Seed=r['Seed'], Reason=r['Status'],
                               Expected_selected_epoch=r['Selected_epoch'], Expected_stop_epoch=r['Stop_epoch']) for r in pending],
                Configurations={f: dict(Lookback=r['Lookback'], Backbone=r['Config']) for f, r in V.REFS.items()},
                Data='frozen V2/11 monitoring inputs/4 joint outputs/H24/72-8-20/true masks/Train scalers; original family lookbacks and Train cohorts, common Val1187 Test3171',
                Loss='seven original baselines: original joint masked MSE only; reused Combined: original MSE+0.3FreDF',
                Execution='reuse stage76 train_epoch/predict/val_metrics/create; CPU index loader/GPU input cache, unchanged Adam lr/wd/batch/shuffle/RNG, no AMP/scheduler',
                Reconstruction='10 missing-weight trajectories retrain only because selected epoch weights were overwritten; compare every TrainMSE/ValMSE/ValSkill to saved prefix at rtol1e-8 atol1e-9; same selected/stop epochs mandatory',
                Reuse='existing21 baseline checkpoints+5 Combined checkpoints never retrained; legacy DLinear42 real earlystop fit separately labeled, not asserted bitwise current state',
                Timing='new actual earlystop fits separate from observed fixed200 prefix elapsed; do not claim the latter are newly measured earlystop runs',
                Test_role='historical development set; never selects epoch/seed/parameters',
                No_tuning=True, No_new_modules=True, No_extra_seeds=True, No_TimesNet=True,
                Old_stage78='remain paused; never finish or restart old fixed200 queue',
                Statistics='five seeds all reported; sampleSD ddof1; per-target horizon averaging then equal target macro; overlapping horizons/windows not independent; n5 signflip minp.0625; no cross-plant claim')
    CODE = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = dict(Source_hashes=sources, Reference_hashes=refs, Code_hash=CODE, Plan=plan)
    for name, obj in [('plan.json', plan), ('manifest.json', manifest), ('reuse_map.json', reuse)]:
        if (OUT / name).exists():
            assert read(OUT / name) == obj, 'Frozen mismatch: ' + name
        else:
            write(name, obj)
    check_hashes()
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    if not (snapshot / Path(__file__).name).exists():
        shutil.copy2(__file__, snapshot / Path(__file__).name)
    RECORDS = read(OUT / 'results.json') if (OUT / 'results.json').exists() else reuse
    write('results.json', RECORDS)
    before, _, splits = V.E.hourly()
    V.S.J.FULL_TRUTH = before[list(V.E.TARGETS)].to_numpy(np.float64)
    V.S.J.THRESHOLDS = V.S.J.V.fit_thresholds(V.S.J.FULL_TRUTH, splits['train']['end_pos_exclusive'])


def preflight():
    checks = []
    for family in FAMILIES:
        V.activate(family)
        V.E.seed_all(42)
        net = V.create('Original')
        assert sum(p.numel() for p in net.parameters()) == V.REFS[family]['Parameters']
        checks.append(dict(Family=family, Cohorts={k: len(b['x']) for k, b in V.RAW.items()},
                           Native_parameters=sum(p.numel() for p in net.parameters()), Cohorts_truth_mask_verified=True))
        del net
        gc.collect()
        torch.cuda.empty_cache()
    for r in read(OUT / 'reuse_map.json'):
        cp = torch.load(r['Checkpoint'], map_location='cpu', weights_only=False)
        assert cp.get('Epoch', cp.get('Best_epoch')) == r['Selected_epoch']
        identity = cp['Config'] if r['Legacy'] else cp['Identity']
        assert identity['Seed'] == r['Seed']
        del cp
    write('preflight.json', dict(Passed=True, Data_and_native_checks=checks, Reused_checkpoints=26,
                                Before_any_new_training=True, Old_fixed200_queue_stays_paused=True))


def fit(row):
    family, seed = row['Family'], row['Seed']
    folder = OUT / 'runs' / f'{family}__s{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(Model=family, Seed=seed, Lookback=V.REFS[family]['Lookback'],
                    Config=V.REFS[family]['Config'], Code_hash=CODE, Max_epochs=100, Patience=10, Min_delta=1e-5)
    if (folder / 'config.json').exists():
        assert read(folder / 'config.json') == identity
    else:
        V.E.write_json(folder / 'config.json', identity)
    if (folder / 'training_complete.json').exists():
        return
    cfg = identity['Config']
    torch.cuda.synchronize()
    tic = time.perf_counter()
    V.E.seed_all(seed)
    net = V.create('Original')
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 0.))
    torch.cuda.reset_peak_memory_stats()
    gpu = [torch.from_numpy(V.RAW['train'][k]).cuda() for k in ['x_scaled', 'y_scaled', 'mask']]
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.arange(len(V.RAW['train']['x_scaled']))), batch_size=cfg['batch_size'], shuffle=True, generator=generator)
    logs, resumes = [], []
    first, prior, best, reference, wait, selected = 1, 0., float('inf'), float('inf'), 0, 0
    latest = folder / 'latest_resume.pt'
    if latest.exists():
        cp = torch.load(latest, map_location='cpu', weights_only=False)
        assert cp['Identity'] == identity
        net.load_state_dict(cp['state_dict'])
        opt.load_state_dict(cp['optimizer'])
        logs, first, prior = cp['Logs'], cp['Epoch'] + 1, cp['Elapsed_s']
        best, reference, wait, selected = cp['Best_mse'], cp['Stop_reference'], cp['Wait'], cp['Selected_epoch']
        resumes = cp['Resume_events'] + [dict(After_epoch=cp['Epoch'], Exact_optimizer_and_all_RNG=True)]
        V.B.restore_rng(cp['RNG'], generator)
        del cp
    else:
        assert not (folder / 'best_val_mse.pt').exists(), 'Missing exact resume snapshot'
    expected = pd.read_csv(row['Log_path']) if row.get('Log_path') else None
    prefix_max = 0.
    print('START', family, seed, 'epoch', first, flush=True)
    for epoch in range(first, 101):
        if wait >= 10:
            break
        train_mse, terms = V.train_epoch(net, opt, loader, gpu, 0.)
        vp = V.predict(net, V.RAW['validation'])
        mse, skill, _, targets = V.val_metrics(vp)
        if expected is not None:
            old = expected.iloc[epoch - 1]
            actual = [train_mse, mse, skill]
            wanted = [old.Train_masked_MSE, old.Validation_masked_MSE, old.Validation_mean_skill]
            np.testing.assert_allclose(actual, wanted, rtol=1e-8, atol=1e-9)
            prefix_max = max(prefix_max, float(np.max(np.abs(np.array(actual) - wanted))))
        cp = dict(state_dict=net.state_dict(), Identity=identity, Epoch=epoch, Validation_MSE=mse, Validation_skill=skill)
        if mse < best:
            best, selected = mse, epoch
            V.B.atomic_save(cp, folder / 'best_val_mse.pt')
        if mse < reference - 1e-5:
            reference, wait = mse, 0
        else:
            wait += 1
        torch.cuda.synchronize()
        elapsed = prior + time.perf_counter() - tic
        logs.append(dict(Epoch=epoch, Train_masked_MSE=train_mse, Validation_masked_MSE=mse,
                         Validation_mean_skill=skill, Selected_epoch=selected, Patience_count=wait,
                         Stop_reference=reference, Elapsed_s=elapsed, Prefix_max_difference=prefix_max,
                         **{'Validation_' + t + '_skill': float(targets[j]) for j, t in enumerate(V.E.TARGETS)}))
        pd.DataFrame(logs).to_csv(folder / 'training_log.csv', index=False, encoding='utf-8-sig')
        V.B.atomic_save(dict(cp, optimizer=opt.state_dict(), Logs=logs, Elapsed_s=elapsed,
                             Best_mse=best, Stop_reference=reference, Wait=wait, Selected_epoch=selected,
                             RNG=V.B.rng_state(generator), Resume_events=resumes), latest)
        write('queue.json', dict(Status='training', Model=family, Seed=seed, Epoch=epoch, Selected_epoch=selected,
                                 Patience_count=wait, Completed_new_fits=len(list((OUT / 'runs').glob('*/training_complete.json'))),
                                 Planned_new_fits=14, Reused=26, Max_epochs=100, Early_stopping=True))
        if epoch % 10 == 0:
            print(family, seed, 'E', epoch, 'best', selected, 'wait', wait, 'elapsed', round(elapsed, 2), flush=True)
    stop = logs[-1]['Epoch']
    actual_stop, actual_selected, _ = replay(pd.DataFrame(logs))
    assert (stop, selected) == (actual_stop, actual_selected)
    if expected is not None:
        assert (stop, selected) == (row['Stop_epoch'], row['Selected_epoch'])
    torch.cuda.synchronize()
    elapsed = prior + time.perf_counter() - tic
    V.E.write_json(folder / 'training_complete.json', dict(Complete=True, Actual_epochs=stop, Selected_epoch=selected,
                    Full_training_s=elapsed, Stop_reason='patience10' if wait >= 10 else 'maximum100',
                    Prefix_reproduced=expected is not None, Prefix_max_difference=prefix_max,
                    Parameters=sum(p.numel() for p in net.parameters()), Peak_GPU_GB=torch.cuda.max_memory_allocated() / 1024 ** 3,
                    Resume_events=resumes))
    print('FIT COMPLETE', family, seed, 'stop', stop, 'selected', selected, flush=True)
    del net, opt, loader, gpu
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_new(row):
    family, seed = row['Family'], row['Seed']
    if any((r['Model'], r['Seed']) == (family, seed) for r in RECORDS):
        return
    folder = OUT / 'runs' / f'{family}__s{seed}'
    done = read(folder / 'training_complete.json')
    cp = torch.load(folder / 'best_val_mse.pt', map_location='cuda', weights_only=False)
    net = V.create('Original').eval()
    net.load_state_dict(cp['state_dict'])
    ss, mu = V.scales()
    vp = V.predict(net, V.RAW['validation'])
    np.testing.assert_allclose(V.val_metrics(vp)[0], cp['Validation_MSE'], rtol=1e-12, atol=1e-12)
    pred = V.predict(net, V.RAW['test']) * ss + mu
    dest = folder / 'best_val_mse'
    dest.mkdir(exist_ok=True)
    np.save(dest / 'prediction.npy', pred)
    np.save(dest / 'validation_prediction.npy', vp * ss + mu)
    V.E.horizon_metrics(V.RAW['test'], pred).to_csv(dest / 'horizon_metrics.csv', index=False, encoding='utf-8-sig')
    r = dict(Model=family, Seed=seed, Selected_epoch=cp['Epoch'], Stop_epoch=done['Actual_epochs'],
             Validation_MSE=cp['Validation_MSE'], Path=str(dest), Checkpoint=str(folder / 'best_val_mse.pt'),
             Reused=False, Legacy=False, Timing_kind='new_actual_earlystop_fit', Training_s=done['Full_training_s'], From_fixed200=False)
    RECORDS.append(r)
    write('results.json', RECORDS)
    del net, cp
    gc.collect()
    torch.cuda.empty_cache()


def aggregate(frame, keys, metrics):
    result = frame.groupby(keys, sort=False)[metrics].agg(['mean', 'std', 'count'])
    result.columns = ['_'.join(c) for c in result.columns]
    return result.reset_index()


def finish():
    assert len(RECORDS) == 40
    assert {(r['Model'], r['Seed']) for r in RECORDS} == {(m, s) for m in MODELS for s in SEEDS}
    write('queue.json', dict(Status='final_audit', Results=40, Completed_new_fits=14, Reused=26))
    summaries, horizons, audits, events = [], [], [], []
    for family in FAMILIES:
        V.activate(family)
        ss, mu = V.scales()
        group = [r for r in RECORDS if r['Model'] == family or (family == 'PatchTST' and r['Model'] == 'Combined')]
        for r in group:
            cp = torch.load(r['Checkpoint'], map_location='cuda', weights_only=False)
            assert cp.get('Epoch', cp.get('Best_epoch')) == r['Selected_epoch']
            net = V.create('Lag_FreDF' if r['Model'] == 'Combined' else 'Original', cp['state_dict'] if r['Legacy'] else None).eval()
            if not r['Legacy']:
                net.load_state_dict(cp['state_dict'])
            dest = Path(r['Path'])
            for split, name in [('validation', 'validation_prediction.npy'), ('test', 'prediction.npy')]:
                actual = V.predict(net, V.RAW[split]) * ss + mu
                saved = np.load(r.get('Validation_prediction', str(dest / name)) if split == 'validation' else dest / name)
                if r['Legacy']:
                    np.testing.assert_allclose(actual, saved, rtol=5e-5, atol=5e-5)
                else:
                    np.testing.assert_array_equal(actual, saved)
            h = V.E.horizon_metrics(V.RAW['test'], np.load(dest / 'prediction.npy'))
            assert len(h) == 96
            old = pd.read_csv(dest / 'horizon_metrics.csv')
            for c in ['MAE', 'RMSE', 'R2', 'RMSE_skill']:
                np.testing.assert_allclose(h[c], old[c], rtol=1e-10, atol=1e-10)
            val = V.val_metrics((np.load(r.get('Validation_prediction', str(dest / 'validation_prediction.npy'))) - mu) / ss)[0]
            np.testing.assert_allclose(val, r['Validation_MSE'], rtol=1e-7 if r['Legacy'] else 1e-12, atol=1e-9 if r['Legacy'] else 1e-12)
            if not r['Reused']:
                log = pd.read_csv(dest.parent / 'training_log.csv')
                assert replay(log)[:2] == (r['Stop_epoch'], r['Selected_epoch'])
            else:
                original = next(x for x in INVENTORY if x['Family'] == family and x['Seed'] == r['Seed']) if r['Model'] != 'Combined' else None
                lp = Path(original['Log_path']) if original else dest.parent / 'training_log.csv'
                assert replay(pd.read_csv(lp))[:2] == (r['Stop_epoch'], r['Selected_epoch'])
            summary = dict(Model=r['Model'], Seed=r['Seed'], Selected_epoch=r['Selected_epoch'], Stop_epoch=r['Stop_epoch'],
                           Overall_skill=float(h.groupby('Target').RMSE_skill.mean().mean()),
                           Lookback=V.REFS[family]['Lookback'], Parameters=sum(p.numel() for p in net.parameters()),
                           Training_s=r['Training_s'], Timing_kind=r['Timing_kind'], Reused=r['Reused'])
            summary.update({t: float(h[h.Target == t].RMSE_skill.mean()) for t in V.E.TARGETS})
            summaries.append(summary)
            h['Model'], h['Seed'] = r['Model'], r['Seed']
            horizons.append(h)
            event_folder = OUT / 'event_analysis' / f'{r["Model"]}__s{r["Seed"]}'
            event_folder.mkdir(parents=True, exist_ok=True)
            summary.update(V.S.J.event_metrics(V.RAW['test'], np.load(dest / 'prediction.npy'), event_folder))
            ef = pd.read_csv(event_folder / 'event_horizon_metrics.csv')
            ef['Model'], ef['Seed'] = r['Model'], r['Seed']
            events.append(ef)
            audits.append(dict(Model=r['Model'], Seed=r['Seed'], Epoch=r['Selected_epoch'], Passed=True,
                               Full_Val_Test_replay=True, Legacy_numeric_tolerance=r['Legacy']))
            del net, cp
            gc.collect()
            torch.cuda.empty_cache()
        print('AUDITED', family, flush=True)
    check_hashes()
    summary = pd.DataFrame(summaries)
    full = pd.concat(horizons, ignore_index=True)
    assert len(full) == 3840
    csv('summary.csv', summary)
    csv('full_H1_H24.csv', full)
    csv('key_horizons.csv', full[full.Horizon.isin([1, 3, 6, 12, 24])])
    metrics = ['Overall_skill', *V.E.TARGETS, 'Event_skill', 'Before_onset_skill', 'After_onset_skill', 'Training_s']
    means = aggregate(summary, ['Model'], metrics).sort_values('Overall_skill_mean', ascending=False)
    csv('five_seed_summary.csv', means)
    csv('five_seed_H1_H24_mean_std.csv', aggregate(full, ['Model', 'Target', 'Horizon'], ['MAE', 'RMSE', 'R2', 'RMSE_skill']))
    paired = []
    combo = summary[summary.Model == 'Combined'].set_index('Seed')
    for family in FAMILIES:
        base = summary[summary.Model == family].set_index('Seed')
        for seed in SEEDS:
            row = dict(Baseline=family, Seed=seed)
            for metric in ['Overall_skill', *V.E.TARGETS]:
                row[metric + '_gain_pp'] = 100 * (combo.loc[seed, metric] - base.loc[seed, metric])
            paired.append(row)
    paired = pd.DataFrame(paired)
    csv('paired_gain_by_seed.csv', paired)
    gaincols = [c for c in paired if c.endswith('_gain_pp')]
    gains = aggregate(paired, ['Baseline'], gaincols)
    for c in gaincols:
        gains[c + '_wins'] = gains.Baseline.map(paired.groupby('Baseline')[c].apply(lambda x: int((x > 0).sum())))
    csv('paired_gain_mean_std.csv', gains)
    combo_h = full[full.Model == 'Combined'].drop(columns='Model')
    joined = full[full.Model != 'Combined'].merge(combo_h, on=['Seed', 'Target', 'Horizon'], suffixes=('_base', '_Combined'))
    for c in ['MAE', 'RMSE', 'R2', 'RMSE_skill']:
        joined[c + '_Combined_minus_base'] = joined[c + '_Combined'] - joined[c + '_base']
    csv('paired_H1_H24.csv', joined)
    csv('event_H1_H24.csv', pd.concat(events, ignore_index=True))
    write('audit.json', dict(Passed=True, Results=40, Checks=audits, Full_rows=len(full),
                             Frozen_hashes_unchanged=True, New_fits=14, Reused=26,
                             Cohorts='native ownTrain; shared Val1187 Test3171 truth/mask verified in activate',
                             Earlystop_rule_verified=True, Test_not_used_for_epoch_selection=True,
                             All_seed_results_reported=True, Legacy_DLinear42_separately_labeled=True))
    display = means[['Model', 'Overall_skill_mean', 'Overall_skill_std', *[t + '_mean' for t in V.E.TARGETS]]].copy()
    for c in display.columns[1:]:
        display[c] *= 100
    report = '# 七基线与Combined：100轮上限早停五seed统一比较\n\n'
    report += 'V2冻结，seeds2/12/22/32/42；最多100轮、patience10、min_delta1e-5、严格最低Val MSE。14项补跑、26项复用，无新调参。\n\n'
    report += display.to_markdown(index=False, floatfmt='.3f') + '\n\n'
    report += '每目标先平均H1–H24，再四目标等权。SD为五seed样本SD(ddof1)。不同目标物理单位RMSE不混合。\n\n'
    report += '新14fit的训练耗时是实际早停完整fit；复用项多为已训练200轮轨迹到早停轮的已观测前缀耗时，不能声称重新实际早停计时。DLinear42为历史同配置真实早停权重，非当前不可取得第28轮状态的bitwise证明。\n\n'
    report += '旧78的200轮队列保持暂停，ModernTCN32未续跑。所有五seed全报；Test参与历史开发筛选，非独立外厂泛化。重叠窗口/时距非独立事件；n5双侧signflip最小p=.0625，不宣称p<.05。\n'
    (OUT / '实验报告.md').write_text(report, encoding='utf-8')
    write('analysis_complete.json', dict(Complete=True, Results=40, New_fits=14, Reused=26, Audit_passed=True))
    write('queue.json', dict(Status='analysis_complete', Results=40, New_fits=14, Reused=26))
    print('ANALYSIS COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    setup()
    if args.preflight:
        preflight()
        return
    assert read(OUT / 'preflight.json')['Passed']
    for row in INVENTORY:
        if row['Status'] not in ['epoch_only_weight_missing', 'no_trajectory']:
            continue
        V.activate(row['Family'])
        fit(row)
        evaluate_new(row)
    write('training_complete.json', dict(Complete=True, New_fits=14, Reused=26, Total=40))
    finish()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        if OUT.exists():
            write('failure.json', dict(Traceback=traceback.format_exc(), Queue=read(OUT / 'queue.json') if (OUT / 'queue.json').exists() else None))
        raise
