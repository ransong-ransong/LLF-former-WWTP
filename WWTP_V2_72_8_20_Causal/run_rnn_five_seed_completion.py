"""Complete only missing tuned LSTM/GRU seeds; reuse original seed42 read-only."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import run_multi_target_tuning as T

E = T.E
ROOT = E.ROOT
OUT = ROOT / '86_rnn_five_seed_earlystop100'
MODELS = ['LSTM', 'GRU']
SEEDS = [2, 12, 22, 32, 42]
REFS = {}
REUSE = {}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(name, value):
    E.write_json(OUT / name, value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(name, obj):
    if (OUT / name).exists():
        assert read(OUT / name) == obj, 'Frozen mismatch: ' + name
    else:
        write(name, obj)


def verify_hashes():
    for section in ['Source_hashes', 'Reference_hashes']:
        for path, expected in read(OUT / 'manifest.json')[section].items():
            assert sha(path) == expected, 'Frozen hash mismatch: ' + path


def replay(log):
    best = reference = float('inf')
    selected = wait = 0
    for r in log.iloc[:100].itertuples():
        if r.Validation_masked_MSE < best:
            best, selected = r.Validation_masked_MSE, int(r.Epoch)
        if r.Validation_masked_MSE < reference - 1e-5:
            reference, wait = r.Validation_masked_MSE, 0
        else:
            wait += 1
        if wait >= 10:
            return int(r.Epoch), selected, best
    assert len(log) >= 100
    return 100, selected, best


def activate(model):
    E.LOOKBACK = REFS[model]['Lookback']
    T.joint_data.cache_clear()
    return T.joint_data()


def setup():
    global REFS, REUSE
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    ranking = pd.read_csv(ROOT / '28_additional_joint_models/best_model_rank.csv')
    REFS = {m: read(Path(ranking.loc[ranking.Model == m, 'Path'].iloc[0]) / 'metrics.json') for m in MODELS}
    for m in MODELS:
        REFS[m]['Path'] = str(Path(ranking.loc[ranking.Model == m, 'Path'].iloc[0]))
    # Inventory actual model/seed/config identities before scheduling any fit.
    inventory = []
    for m in MODELS:
        for f in ROOT.glob('**/runs/' + m + '/Seed*/metrics.json'):
            r = read(f)
            if r.get('Seed') in SEEDS and r.get('Config') == REFS[m]['Config'] and r.get('Lookback') == REFS[m]['Lookback']:
                if not (f.parent / 'checkpoint.pt').exists():
                    continue
                cp = torch.load(f.parent / 'checkpoint.pt', map_location='cpu', weights_only=False)
                assert cp['Config']['Seed'] == r['Seed'] and cp['Config']['Config'] == REFS[m]['Config']
                stop, epoch, mse = replay(pd.read_csv(f.parent / 'training_log.csv'))
                assert stop == r['Actual_epochs'] and epoch == r['Best_epoch']
                np.testing.assert_allclose(mse, r['Validation_best_MSE'], rtol=1e-12, atol=1e-12)
                inventory.append(dict(Model=m, Seed=r['Seed'], Path=str(f.parent), Selected_epoch=epoch, Stop_epoch=stop))
    for m in MODELS:
        for s in SEEDS:
            matches = [r for r in inventory if (r['Model'], r['Seed']) == (m, s)]
            if matches:
                REUSE[(m, s)] = next((r for r in matches if r['Path'] == REFS[m]['Path']), matches[0])
    assert all((m, 42) in REUSE for m in MODELS)
    schedule = [dict(Model=m, Seed=s) for s in SEEDS if s != 42 for m in MODELS if (m, s) not in REUSE]
    plan = dict(Models=MODELS, Seeds=SEEDS, Schedule=schedule, New_fits=len(schedule),
        Reuse=list(REUSE.values()), Configurations={m: dict(Config=REFS[m]['Config'], Lookback=REFS[m]['Lookback']) for m in MODELS},
        Max_epochs=100, Patience=10, Min_delta=1e-5, Checkpoint='strict lowest Validation standardized masked MSE sum; earliest tie',
        Loss='original sum of four per-target masked MSE', Optimizer='unchanged Adam; no AMP/scheduler/gradient clipping',
        Training='original phase26/27 JointModel, CPU tensor DataLoader, batch/order/RNG; no tuning',
        Data='V2 frozen 11 measured inputs, joint four targets H24, original lookback, true masks, original Train scalers, 72/8/20',
        Test='historical development data, evaluate only after selecting Validation checkpoint; never select seed or epoch',
        Statistics='all five seeds, sample SD ddof1, equal horizon average within each target; do not average physical-unit errors across targets',
        Timing='new actual earlystop fits and original seed42 historical actual fit; full fit includes Validation and logs/resume overhead',
        Old_stages='read-only; do not restart any previous queue')
    freeze('plan.json', plan)
    sources = E.fingerprint()
    sources[str(Path(__file__).resolve())] = sha(__file__)
    sources[str(ROOT / 'run_multi_target_tuning.py')] = sha(ROOT / 'run_multi_target_tuning.py')
    refs = {str(ROOT / '28_additional_joint_models/best_model_rank.csv'): sha(ROOT / '28_additional_joint_models/best_model_rank.csv')}
    for r in REUSE.values():
        for f in Path(r['Path']).iterdir():
            if f.is_file():
                refs[str(f)] = sha(f)
    freeze('manifest.json', dict(Source_hashes=sources, Reference_hashes=refs, Plan=plan))
    freeze('reuse_map.json', list(REUSE.values()))
    snapshot = OUT / 'source_snapshot'
    snapshot.mkdir(exist_ok=True)
    for path in [Path(__file__), ROOT / 'run_multi_target_baselines.py', ROOT / 'run_multi_target_tuning.py']:
        if not (snapshot / path.name).exists():
            shutil.copy2(path, snapshot / path.name)
    verify_hashes()


def raw_prediction(net, block, ys):
    return E.predict(net, block).astype(np.float64) * np.array([s.scale_[0] for s in ys]) + np.array([s.mean_[0] for s in ys])


def validation(net, raw):
    b = raw['validation']
    pred = E.predict(net, b)
    err = np.where(b['mask'], pred - b['y_scaled'], 0.).astype(np.float64)
    return float((np.square(err).sum((0, 1)) / b['mask'].sum((0, 1))).sum())


def preflight():
    checks = []
    for m in MODELS:
        raw, xs, ys = activate(m)
        path = Path(REFS[m]['Path'])
        np.testing.assert_array_equal(raw['train']['anchor_pos'], np.load(path / 'train_origins.npy'))
        for field, fname in [('anchor_pos', 'origins'), ('y', 'truth'), ('mask', 'mask')]:
            np.testing.assert_array_equal(raw['test'][field], np.load(path / (fname + '.npy')))
        common = ROOT / '65_fixed200_checkpoint_comparison/runs/Native/best_val_mse'
        for split, prefix in [('validation', 'validation_'), ('test', '')]:
            for field, fname in [('anchor_pos', 'origins'), ('y', 'truth'), ('mask', 'mask')]:
                np.testing.assert_array_equal(raw[split][field], np.load(common / (prefix + fname + '.npy')))
        for r in [r for r in REUSE.values() if r['Model'] == m]:
            cp = torch.load(Path(r['Path']) / 'checkpoint.pt', map_location='cuda', weights_only=False)
            E.seed_all(r['Seed'])
            net = E.JointModel(m, REFS[m]['Config'], xs, ys).cuda()
            net.load_state_dict(cp['state_dict'])
            np.testing.assert_array_equal(raw_prediction(net, raw['test'], ys), np.load(Path(r['Path']) / 'prediction.npy'))
            np.testing.assert_allclose(validation(net, raw), cp['Validation_masked_MSE'], rtol=1e-12, atol=1e-12)
            assert sum(p.numel() for p in net.parameters()) == REFS[m]['Parameters']
            dest = OUT / 'reused_replay' / (m + '__s' + str(r['Seed']))
            dest.mkdir(parents=True, exist_ok=True)
            np.save(dest / 'validation_prediction.npy', raw_prediction(net, raw['validation'], ys))
            del net, cp
        folder = OUT / 'cohorts' / m
        folder.mkdir(parents=True, exist_ok=True)
        for split, block in raw.items():
            for field, fname in [('anchor_pos', 'origins'), ('y', 'truth'), ('mask', 'mask')]:
                np.save(folder / (split + '_' + fname + '.npy'), block[field])
        checks.append(dict(Model=m, Cohorts={s: len(b['x']) for s,b in raw.items()}, Parameters=REFS[m]['Parameters'],
                           Seed42_full_Val_Test_exact_replay=True, Frozen_configuration_verified=True))
        gc.collect(); torch.cuda.empty_cache()
    verify_hashes()
    write('preflight.json', dict(Passed=True, Checks=checks, Reused=len(REUSE), Before_new_training=True))
    print('PREFLIGHT PASSED', checks, flush=True)


def fit(m, seed):
    raw, xs, ys = activate(m)
    cfg = REFS[m]['Config']
    folder = OUT / 'runs' / m / ('Seed' + str(seed))
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(Model=m, Seed=seed, Config=cfg, Lookback=REFS[m]['Lookback'], Max_epochs=100, Patience=10, Min_delta=1e-5)
    if (folder / 'config.json').exists():
        assert read(folder / 'config.json') == identity
    else:
        E.write_json(folder / 'config.json', identity)
    if (folder / 'training_complete.json').exists():
        return
    E.seed_all(seed)
    torch.cuda.synchronize(); tic = time.perf_counter()
    net = E.JointModel(m, cfg, xs, ys).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 0.))
    fields = [torch.from_numpy(raw['train'][k]) for k in ['x_scaled', 'y_scaled', 'mask']]
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(*fields), batch_size=cfg['batch_size'], shuffle=True, generator=generator)
    logs = []; first = 1; prior = 0.; best = reference = float('inf'); wait = selected = 0
    latest = folder / 'latest_resume.pt'
    if latest.exists():
        cp = torch.load(latest, map_location='cpu', weights_only=False)
        assert cp['Identity'] == identity
        net.load_state_dict(cp['state_dict']); opt.load_state_dict(cp['optimizer'])
        logs=cp['Logs']; first=cp['Epoch']+1; prior=cp['Elapsed_s']
        best=cp['Best_mse']; reference=cp['Stop_reference']; wait=cp['Wait']; selected=cp['Selected_epoch']
        rng=cp['RNG']; random.setstate(rng['Python']); np.random.set_state(rng['Numpy']); torch.set_rng_state(rng['Torch'])
        torch.cuda.set_rng_state_all(rng['CUDA']); generator.set_state(rng['Loader'])
        del cp
    else:
        assert not (folder / 'checkpoint.pt').exists(), 'Cannot retrain a partial fit without exact resume'
    print('START', m, seed, first, flush=True)
    for epoch in range(first, 101):
        if wait >= 10: break
        net.train(); sse=np.zeros(4,np.float64); counts=np.zeros(4,np.int64)
        for bx,by,bm in loader:
            bx,by,bm=bx.cuda(),by.cuda(),bm.cuda(); opt.zero_grad(set_to_none=True)
            pred=net(bx); loss=E.masked_loss(pred,by,bm)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()): raise FloatingPointError('nonfinite gradient')
            opt.step()
            sse+=torch.where(bm,pred.detach()-by,torch.zeros_like(pred)).square().sum((0,1)).cpu().numpy()
            counts+=bm.sum((0,1)).cpu().numpy()
        mse=validation(net,raw)
        assert np.isfinite(mse)
        state=dict(state_dict=net.state_dict(),Config=identity,Best_epoch=epoch,Validation_masked_MSE=mse)
        if mse < best:
            best,selected=mse,epoch
            temp=folder/'checkpoint.pt.tmp'; torch.save(state,temp); os.replace(temp,folder/'checkpoint.pt')
        if mse < reference-1e-5: reference,wait=mse,0
        else: wait+=1
        torch.cuda.synchronize(); elapsed=prior+time.perf_counter()-tic
        logs.append(dict(Epoch=epoch,Train_masked_MSE=float((sse/counts).sum()),Validation_masked_MSE=mse,
                         Best_epoch=selected,Patience_count=wait,Elapsed_s=elapsed))
        pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False,encoding='utf-8-sig')
        rng=dict(Python=random.getstate(),Numpy=np.random.get_state(),Torch=torch.get_rng_state(),CUDA=torch.cuda.get_rng_state_all(),Loader=generator.get_state())
        temp=folder/'latest_resume.pt.tmp'
        torch.save(dict(Identity=identity,state_dict=net.state_dict(),optimizer=opt.state_dict(),Logs=logs,Epoch=epoch,
                        Elapsed_s=elapsed,Best_mse=best,Stop_reference=reference,Wait=wait,Selected_epoch=selected,RNG=rng),temp)
        os.replace(temp,latest)
        write('queue.json',dict(Status='training',Model=m,Seed=seed,Epoch=epoch,Selected_epoch=selected,Patience_count=wait))
    torch.cuda.synchronize(); elapsed=prior+time.perf_counter()-tic
    assert replay(pd.DataFrame(logs))[:2] == (logs[-1]['Epoch'],selected)
    E.write_json(folder/'training_complete.json',dict(Complete=True,Model=m,Seed=seed,Actual_epochs=logs[-1]['Epoch'],
        Best_epoch=selected,Training_time_s=elapsed,Validation_best_MSE=best,Parameters=sum(p.numel() for p in net.parameters())))
    print('FIT COMPLETE',m,seed,logs[-1]['Epoch'],selected,round(elapsed,2),flush=True)
    del net,opt,loader,fields; gc.collect(); torch.cuda.empty_cache()


def aggregate(frame, keys, metrics):
    result=frame.groupby(keys,sort=False)[metrics].agg(['mean','std','count'])
    result.columns=['_'.join(c) for c in result.columns]
    return result.reset_index()


def finish():
    write('queue.json',dict(Status='final_audit'))
    summaries=[]; full=[]; audits=[]
    for m in MODELS:
        raw,xs,ys=activate(m)
        for seed in SEEDS:
            reused=(m,seed) in REUSE
            folder=Path(REUSE[(m,seed)]['Path']) if reused else OUT/'runs'/m/('Seed'+str(seed))
            timing=read(folder/('metrics.json' if reused else 'training_complete.json'))
            log=pd.read_csv(folder/'training_log.csv'); stop,selected,mse=replay(log)
            cp=torch.load(folder/'checkpoint.pt',map_location='cuda',weights_only=False)
            assert cp['Best_epoch']==selected and cp['Config']['Seed']==seed and cp['Config']['Config']==REFS[m]['Config']
            assert timing['Actual_epochs']==stop and timing['Best_epoch']==selected
            E.seed_all(seed); net=E.JointModel(m,REFS[m]['Config'],xs,ys).cuda();net.load_state_dict(cp['state_dict'])
            np.testing.assert_allclose(validation(net,raw),mse,rtol=1e-12,atol=1e-12)
            torch.cuda.synchronize();tic=time.perf_counter();pred=raw_prediction(net,raw['test'],ys);torch.cuda.synchronize();inference=time.perf_counter()-tic
            dest=OUT/'evaluation'/(m+'__s'+str(seed));dest.mkdir(parents=True,exist_ok=True)
            if reused: np.testing.assert_array_equal(pred,np.load(folder/'prediction.npy'))
            for name,a in [('prediction',pred),('validation_prediction',raw_prediction(net,raw['validation'],ys))]:
                file=dest/(name+'.npy')
                if file.exists():np.testing.assert_array_equal(a,np.load(file))
                else:np.save(file,a)
            h=E.horizon_metrics(raw['test'],pred)
            if reused:
                old=pd.read_csv(folder/'horizon_metrics.csv')
                np.testing.assert_allclose(h[['R2','MAE','RMSE','RMSE_skill']],old[['R2','MAE','RMSE','RMSE_skill']],rtol=1e-10,atol=1e-10)
            for j,target in enumerate(E.TARGETS):
                y=raw['test']['y'][:,:,j];mask=raw['test']['mask'][:,:,j]
                mean=np.where(mask,y,0.).sum(0)/mask.sum(0)
                ix=h.Target==target
                h.loc[ix,'RMAE_pct']=100*h.loc[ix,'MAE'].to_numpy()/mean
                h.loc[ix,'RRMSE_pct']=100*h.loc[ix,'RMSE'].to_numpy()/mean
            h['Model']=m;h['Seed']=seed;full.append(h)
            h.to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
            summaries.append(dict(Model=m,Seed=seed,Selected_epoch=selected,Stop_epoch=stop,Lookback=REFS[m]['Lookback'],
                Parameters=REFS[m]['Parameters'],Training_s=timing['Training_time_s'],Inference_s=inference,Reused=reused,Checkpoint=str(folder/'checkpoint.pt')))
            audits.append(dict(Model=m,Seed=seed,Passed=True,Selected_epoch=selected,Stop_epoch=stop,Full_Val_Test_replay=True))
            del net,cp;gc.collect();torch.cuda.empty_cache()
    summary=pd.DataFrame(summaries);h=pd.concat(full,ignore_index=True)
    assert len(summary)==10 and len(h)==960
    metrics=['R2','MAE','RMSE','RMAE_pct','RRMSE_pct']
    per=h.groupby(['Model','Seed','Target'],sort=False)[metrics].mean().reset_index()
    exports={'summary.csv':summary,'full_H1_H24.csv':h,'key_horizons.csv':h[h.Horizon.isin([1,3,6,12,24])],
        'target24_per_seed.csv':per,'target24_five_seed.csv':aggregate(per,['Model','Target'],metrics),
        'five_seed_H1_H24.csv':aggregate(h,['Model','Target','Horizon'],metrics),
        'training_time_five_seed.csv':aggregate(summary,['Model'],['Training_s','Inference_s','Parameters'])}
    for name,frame in exports.items():frame.to_csv(OUT/name,index=False,encoding='utf-8-sig')
    verify_hashes()
    write('audit.json',dict(Passed=True,Checks=audits,Results=10,Full_rows=960,New_fits=len(read(OUT/'plan.json')['Schedule']),
        Reused=len(REUSE),Frozen_source_data_reference_hashes_unchanged=True,Test_not_used_for_selection=True))
    report='# LSTM/GRU调参配置五种子补齐\n\nV2，seeds2/12/22/32/42；最多100轮、patience10、min_delta1e-5仅控制等待计数，严格最低Validation masked MSE选checkpoint。原Adam、结构、lookback、dropout、batch和损失不变；无调参。seed42复用原权重。\n\n'
    report+=summary.drop(columns='Checkpoint').to_markdown(index=False,floatfmt='.3f')+'\n\n'
    report+='## 四目标H1–H24平均指标（每seed先24步等权平均，再五seed样本SD）\n\n'+exports['target24_five_seed.csv'].to_markdown(index=False,floatfmt='.5f')+'\n\n'
    report+='RMAE/RRMSE按对应目标各时距真实标签均值归一化，百分数；不同物理单位的MAE/RMSE不混为总体误差。Test是历史开发集，原参数曾据此筛选；本阶段只按Val选epoch，不据Test另选种子或改参。新增fit完整耗时含每轮Validation及日志/精确续跑开销；seed42为历史实际耗时，非同一时点统一测速。\n'
    (OUT/'实验报告.md').write_text(report,encoding='utf-8')
    write('analysis_complete.json',dict(Complete=True,Results=10,New_fits=len(read(OUT/'plan.json')['Schedule']),Reused=len(REUSE),Audit_passed=True))
    write('queue.json',dict(Status='analysis_complete',Results=10))
    print('ANALYSIS COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    setup()
    if args.preflight:preflight();return
    if (OUT/'analysis_complete.json').exists():verify_hashes();print('ALREADY COMPLETE');return
    assert read(OUT/'preflight.json')['Passed']
    for r in read(OUT/'plan.json')['Schedule']:fit(r['Model'],r['Seed'])
    write('training_complete.json',dict(Complete=True,New_fits=len(read(OUT/'plan.json')['Schedule']),Reused=len(REUSE)))
    finish()


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():write('failure.json',dict(Traceback=traceback.format_exc()))
        raise
