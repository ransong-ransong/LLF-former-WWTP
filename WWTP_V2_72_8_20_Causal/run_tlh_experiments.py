"""User-authorized TLH: seed42 search, complete factorial, conditional five seeds.

Reuses the audited V2 data loader, Adam loop, masked loss, Validation checkpoint
selection and original event evaluation. No probability prediction or new data.
"""
import argparse
import copy
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
import run_repaired_innovation as J
import run_multi_target_baselines as BASE
import tlh_transformer as M

E = J.E
ROOT = E.ROOT
OUT = ROOT/'54_tlh_experiments'
RAW = XS = YS = None
OLD = json.loads((ROOT/'34_patchtst_fredf_confirmation/results.json').read_text(encoding='utf-8'))
REF = {(r['Case'], r['Seed']): r for r in OLD}
BASE_LOSS = BASE.masked_loss
SOURCE_NAMES = ['tlh_transformer.py', 'run_tlh_experiments.py', 'run_repaired_innovation.py',
    'repaired_event_evaluation.py', 'run_multi_target_tuning.py', 'run_multi_target_baselines.py',
    'joint_innovation_engine.py', 'config.py']


def write(name, value):
    J.write(OUT/name, value)


def canonical(cfg):
    return json.dumps(cfg, sort_keys=True)


def configuration(**changes):
    cfg = dict(variant='TLH', architecture='tlh', input_channels=11, output_indices=list(E.INDEX),
        prediction_length=24, d_model=64, n_heads=4, d_ff=128, e_layers=2, decoder_layers=1,
        patch_len=6, dropout=.1, lr=.002, weight_decay=.0001, batch_size=128,
        clip_norm=None, m1_lag=True, m2_query=True, m3_routing=True, max_lag=12, prior_gain=2.)
    cfg.update(changes)
    if cfg['architecture'] == 'tlh':
        cfg['variant'] = 'TLH_' + ''.join(str(int(cfg[k])) for k in ['m1_lag','m2_query','m3_routing'])
    else:
        cfg['variant'] = cfg['architecture']
    return cfg


def setup():
    global RAW, XS, YS
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    RAW, XS, YS = J.data(24)
    J.data = lambda length: (RAW, XS, YS) if length == 24 else (_ for _ in ()).throw(ValueError('Frozen L24'))
    J.OUT = OUT
    J.R.RepairedModel = M.TLHModel
    E.masked_loss = BASE_LOSS
    # The existing trainer checks the identical evaluation cohort via this ref.
    J.REFS = [dict(REF['Native',42], Model='TLH')]
    before, _, splits = E.hourly()
    J.FULL_TRUTH = before[list(E.TARGETS)].to_numpy(np.float64)
    J.THRESHOLDS = J.V.fit_thresholds(J.FULL_TRUTH, splits['train']['end_pos_exclusive'])
    files = [ROOT/n for n in SOURCE_NAMES]
    tslib = E.V0/'third_party/TSLib_official'
    files += [tslib/'models/TimeXer.py', tslib/'layers/Embed.py', tslib/'layers/SelfAttention_Family.py']
    hashes = {str(p): E.training.sha256(p) for p in files}
    J.HASH = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    J.RECORDS[:] = json.loads((OUT/'results.json').read_text(encoding='utf-8')) if (OUT/'results.json').exists() else []
    reused_files = ['checkpoint.pt','config.json','training_log.csv','prediction.npy','truth.npy','mask.npy',
        'origins.npy','train_origins.npy','validation_prediction.npy','validation_truth.npy','validation_mask.npy','validation_origins.npy']
    reused = {str(Path(r['Path'])/f): E.training.sha256(Path(r['Path'])/f)
        for r in OLD if r['Case'] in ['Native','Combined'] for f in reused_files}
    manifest = dict(Code_hash=J.HASH, Source_hashes=hashes, Data_hashes=E.fingerprint(),
        Reused_artifact_hashes=reused, Inputs=list(E.INPUTS), Targets=list(E.TARGETS),
        Lookback=24, Pred_len=24, Seeds=[42,43,44,45,46],
        Cohorts={s: dict(Windows=len(b['x']), True_labels=b['mask'].sum((0,1)).tolist()) for s,b in RAW.items()},
        Optimizer='Adam', Loss='sum of four per-target masked MSE; no FreDF',
        Max_epochs=100, Patience=10, Min_delta=1e-5,
        Checkpoint='strict minimum Validation masked MSE; min_delta controls patience only',
        Test_role='historically reused development selection set; not independent test',
        Data_or_scaler_changes=False, Probability_work=False)
    previous = json.loads((OUT/'manifest.json').read_text(encoding='utf-8')) if (OUT/'manifest.json').exists() else None
    if previous is not None and previous != manifest:
        assert not J.RECORDS and not list((OUT/'runs').glob('*/checkpoint.pt')), 'Trained source/data/ref changed'
        assert previous['Data_hashes']==manifest['Data_hashes'] and previous['Reused_artifact_hashes']==reused
        write('preflight_manifest_'+previous['Code_hash'][:12]+'.json',previous)
        previous = None
    if previous is None:
        write('manifest.json', manifest)
        sources = OUT/'source_snapshot'
        sources.mkdir(exist_ok=True)
        for p in files:
            name = p.name if p.parent == ROOT else 'official_'+p.name
            shutil.copy2(p, sources/name)
    for s,b in RAW.items():
        p = Path(REF['Native',42]['Path'])
        prefix = '' if s == 'test' else 'validation_' if s == 'validation' else 'train_'
        np.testing.assert_array_equal(b['anchor_pos'], np.load(p/(prefix+'origins.npy')))
        if s != 'train':
            np.testing.assert_array_equal(b['mask'], np.load(p/(prefix+'mask.npy')))
            np.testing.assert_array_equal(b['y'], np.load(p/(prefix+'truth.npy')))
    write('event_thresholds.json', dict(Thresholds=dict(zip(E.TARGETS, J.THRESHOLDS.tolist())),
        Source='Train genuine observations only; frozen original event metric', Post_hours=6))


def model(cfg):
    return M.TLHModel('TLH', cfg, 24, XS, YS).cuda()


def preflight():
    from torch.utils.data import DataLoader
    checks = []
    configs = [configuration(m1_lag=a,m2_query=b,m3_routing=c) for a,b,c in itertools.product([False,True],repeat=3)]
    configs += [configuration(architecture=a) for a in ['plain','official_timexer','official_timexer_cats']]
    x,y,mask = [torch.from_numpy(RAW['train'][k][:4]).cuda() for k in ['x_scaled','y_scaled','mask']]
    for cfg in configs:
        E.seed_all(42)
        net = model(cfg).eval()
        original = x.clone()
        with torch.no_grad():
            out = net(x)
            assert out.shape == (4,24,4) and torch.isfinite(out).all()
            torch.testing.assert_close(x, original, rtol=0, atol=0)
            single = torch.cat([net(v[None]) for v in x])
            fp32_batch_difference = float((out-single).abs().max())
            torch.testing.assert_close(out, single, rtol=2e-4, atol=6e-5)
            # Verify mathematical batch independence separately in FP64; FP32
            # GEMM/attention kernels have small batch-shape rounding differences.
            net.double(); xd=x.double()
            torch.testing.assert_close(net(xd), torch.cat([net(v[None]) for v in xd]), rtol=1e-8, atol=1e-9)
            net.float()
            changed = y.clone(); m = mask.clone(); m[:,:,2] = False; m[0,0,0] = False
            changed[~m] = float('nan')
            torch.testing.assert_close(BASE_LOSS(out,y,m),BASE_LOSS(out,changed,m),rtol=0,atol=0)
            if cfg['architecture'] == 'tlh' and cfg['m3_routing']:
                # Zero correction preserves this model's self branch exactly.
                altered = x.clone()
                aux = [v for v in range(11) if v != E.INDEX[0]]
                altered[:,:,aux] += 3.
                torch.testing.assert_close(net(altered)[:,:,0], out[:,:,0], rtol=5e-6, atol=5e-6)
                np.testing.assert_allclose(net.last['Gate'].cpu().numpy(), .1, atol=1e-6)
        opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
        active = set()
        net.train()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            BASE_LOSS(net(x), y, mask).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            active.update(n for n,p in net.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0)
            opt.step()
        if cfg['architecture'] == 'tlh' and cfg['m3_routing']:
            assert any(n.startswith('aux_decoder.') for n in active), 'Dead auxiliary branch'
            assert any(n.startswith('gate.') for n in active), 'Dead gate'
        clone = model(cfg).eval(); clone.load_state_dict(net.state_dict()); net.eval()
        with torch.no_grad():
            torch.testing.assert_close(net(x),clone(x),rtol=0,atol=0)
        checks.append(dict(Variant=cfg['variant'],Parameters=sum(p.numel() for p in net.parameters()),
            Passed=True, Mask_invariant=True, Batch_independent_FP64=True, FP32_batch_max_difference=fp32_batch_difference, Input_unchanged=True,
            Finite_backward=True, Checkpoint_reload=True, Active_parameters=sum(p.numel() for n,p in net.named_parameters() if n in active)))
        del net,clone,opt; gc.collect(); torch.cuda.empty_cache()
    # An asymmetric synthetic shift catches circular-shift and lag-sign errors.
    p = M.HistoricalLagPrior(24,[0],12).cuda()
    torch.manual_seed(42)
    source = torch.randn(8,24,device='cuda')
    target = torch.cat((torch.randn(8,3,device='cuda'), source[:,:-3]),1)
    prior,_ = p(torch.stack((target,source),-1))
    assert (prior[:,0,1,:13].argmax(-1) == 3).all()
    constant,_ = p(torch.ones(3,24,2,device='cuda'))
    assert torch.equal(constant,torch.zeros_like(constant))
    # Data chronology is verified from explicit index arithmetic, not future masks.
    for split,b in RAW.items():
        origin = b['anchor_pos']; ix = origin[:,None]-23+np.arange(24)
        assert (ix <= origin[:,None]).all()
    cfg = configuration(); net = model(cfg).train()
    bx,by,bm = [torch.from_numpy(RAW['train'][k][:128]).cuda() for k in ['x_scaled','y_scaled','mask']]
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    def step():
        opt.zero_grad(set_to_none=True); BASE_LOSS(net(bx),by,bm).backward(); opt.step()
    for _ in range(3): step()
    torch.cuda.synchronize(); tic=time.perf_counter()
    for _ in range(5): step()
    torch.cuda.synchronize(); elapsed=(time.perf_counter()-tic)/5
    write('preflight.json',dict(Passed=True,Models=checks,Synthetic_lag_orientation=True,
        Constant_prior_safe=True,Same_cohorts=True,History_only=True,Step_128_seconds=elapsed,
        Estimated_train_only_epoch_seconds=elapsed*int(np.ceil(len(RAW['train']['x'])/128)),
        Timing_note='profile excludes validation/logging/gradient finite checks; actual full fits recorded separately'))
    del net,opt;gc.collect();torch.cuda.empty_cache()


def fit(cfg, stage, seed=42):
    name,_ = J.identity('TLH', cfg, 24, 'A', seed)
    J.PHASE = stage
    print('START',stage,name,flush=True)
    r = J.trial('TLH', copy.deepcopy(cfg), 24, 'A', seed)
    gc.collect();torch.cuda.empty_cache()
    export_progress()
    return r


def thresholds():
    # Freeze before observing any candidate scores. Strict target protection is
    # symmetrical across target roles. No pollutant-specific fallback selection.
    return dict(Overall_min_gain_vs_Combined=.003,
        Target_min_gain_vs_Combined=-.002, Target_min_gain_vs_Native=-.002,
        Short_min_gain_vs_Combined=-.002, Event_min_gain_vs_Combined=0.,
        Maximum_training_seconds=300.,
        Rationale='>=0.3pp overall, event nondecrease, each target within 0.2pp of both references, fit <=5min',
        Mechanism_rule='full model exceeds direct TimeXer+CATS and removing each selected module decreases Overall or event skill; none of the three may hurt both')


def promotion(r, direct, factorial):
    b,n = REF['Combined',42], REF['Native',42]
    t=thresholds()
    gates = dict(Overall=r['Overall_skill'] >= b['Overall_skill']+t['Overall_min_gain_vs_Combined'],
        Each_target=all(r['Target_skills'][k]>=max(b['Target_skills'][k],n['Target_skills'][k])-.002 for k in E.TARGETS),
        Short=r['Short_skill']>=b['Short_skill']-.002,
        Event=r['Event_skill']>=b['Event_skill'], Cost=r['Training_time_s']<=300,
        Beats_direct_combination=r['Overall_skill']>direct['Overall_skill'])
    controls={}
    for key in ['m1_lag','m2_query','m3_routing']:
        control=next(v for v in factorial if not v['Config'][key] and sum(bool(v['Config'][k]) for k in ['m1_lag','m2_query','m3_routing'])==2)
        controls[key]=dict(Overall_gain_pp=100*(r['Overall_skill']-control['Overall_skill']),
            Event_gain_pp=100*(r['Event_skill']-control['Event_skill']))
    gates['Each_module_has_evidence']=all(v['Overall_gain_pp']>0 or v['Event_gain_pp']>0 for v in controls.values())
    return dict(Passed=all(gates.values()),Gates=gates,Module_comparisons=controls,Thresholds=t)


def export_progress():
    refs=[dict(REF[k,42],Variant='Reference_'+k) for k in ['Native','Combined']]
    rows=[]
    for r in refs+J.RECORDS:
        row={k:r.get(k) for k in ['Model','Variant','Seed','Stage','Overall_skill','Short_skill','Long_skill',
            'Event_skill','Parameters','Training_time_s','Inference_time_s','Actual_epochs','Best_epoch','Path']}
        row.update(r['Target_skills'])
        rows.append(row)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'ranking.csv',index=False,encoding='utf-8-sig')
    if (frame.Seed==42).any():
        frame[frame.Seed==42].sort_values('Overall_skill',ascending=False).to_csv(OUT/'seed42_ranking.csv',index=False,encoding='utf-8-sig')


def extended_events(r):
    """Add R2 and normal/high-change strata without changing old metrics."""
    p=Path(r['Path']);pred=np.load(p/'prediction.npy');b=RAW['test']
    jumps,onsets=J.V.events(J.FULL_TRUTH,J.THRESHOLDS)
    iy=b['anchor_pos'][:,None]+1+np.arange(24)
    active=onsets[iy]>=0
    rows=[]
    for j,t in enumerate(E.TARGETS):
        for subset in ['normal','change_segment']:
            for h in range(24):
                take=b['mask'][:,h,j] & (active[:,h,j] if subset=='change_segment' else ~active[:,h,j])
                y=b['y'][take,h,j].astype(np.float64);q=pred[take,h,j];ref=b['x'][take,-1,E.INDEX[j]]
                if len(y)==0: continue
                err=q-y; den=np.square(y-y.mean()).sum(); rmse=np.sqrt(np.square(err).mean());pr=np.sqrt(np.square(ref-y).mean())
                rows.append(dict(Target=t,Horizon=h+1,Subset=subset,N=len(y),MAE=np.abs(err).mean(),RMSE=rmse,
                    R2=1-np.square(err).sum()/den if den>0 else np.nan,RMSE_skill=1-rmse/pr if pr>0 else np.nan))
    return pd.DataFrame(rows)


def export_tables():
    all_records=[('Native',r) for r in OLD if r['Case']=='Native']+[('Combined',r) for r in OLD if r['Case']=='Combined']
    all_records += [(r['Variant'],r) for r in J.RECORDS]
    hs=[];es=[];peaks=[];jumps=[];task=[]
    for label,r in all_records:
        p=Path(r['Path'])
        h=pd.read_csv(p/'horizon_metrics.csv');h.insert(0,'Seed',r['Seed']);h.insert(0,'Model',r['Model']);h.insert(0,'Variant',label);hs.append(h)
        for t,g in h.groupby('Target',sort=False):
            task.append(dict(Model=r['Model'],Variant=label,Seed=r['Seed'],Target=t,
                **{m:float(g[m].mean()) for m in ['MAE','RMSE','R2','RMSE_skill']},Wins=int((g.RMSE_skill>0).sum())))
        e=extended_events(r);e.insert(0,'Seed',r['Seed']);e.insert(0,'Model',r['Model']);e.insert(0,'Variant',label);es.append(e)
        for filename,dest in [('peak_trough_metrics.json',peaks),('jump_metrics.json',jumps)]:
            for row in json.loads((p/filename).read_text(encoding='utf-8')):
                dest.append(dict(Model=r['Model'],Variant=label,Seed=r['Seed'],**row))
    h=pd.concat(hs,ignore_index=True);e=pd.concat(es,ignore_index=True)
    h.to_csv(OUT/'full_H1_H24_metrics.csv',index=False,encoding='utf-8-sig')
    h[h.Horizon.isin([1,3,6,12,24])].to_csv(OUT/'important_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    e.to_csv(OUT/'normal_change_full_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(task).to_csv(OUT/'target_mean_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(peaks).to_csv(OUT/'peak_trough_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(jumps).to_csv(OUT/'jump_detection_metrics.csv',index=False,encoding='utf-8-sig')
    comparisons=[]
    for r in J.RECORDS:
        a=h[h.Model==r['Model']]
        for ref in ['Native','Combined']:
            q=h[(h.Variant==ref)&(h.Seed==r['Seed'])]
            z=a.merge(q,on=['Target','Horizon'],suffixes=('','_ref'),validate='one_to_one')
            for row in z.itertuples():
                comparisons.append(dict(Model=r['Model'],Variant=r['Variant'],Seed=r['Seed'],Reference=ref,
                    Target=row.Target,Horizon=row.Horizon,**{m+'_gain':getattr(row,m)-getattr(row,m+'_ref') for m in ['MAE','RMSE','R2','RMSE_skill']}))
    pd.DataFrame(comparisons).to_csv(OUT/'paired_full_horizon_gains.csv',index=False,encoding='utf-8-sig')
    return h,e


def audit(records):
    checks=[]
    for r in records:
        p=Path(r['Path'])
        for field,key in [('origins','anchor_pos'),('truth','y'),('mask','mask')]:
            np.testing.assert_array_equal(np.load(p/(field+'.npy')),RAW['test'][key])
        for field,key in [('validation_origins','anchor_pos'),('validation_truth','y'),('validation_mask','mask')]:
            np.testing.assert_array_equal(np.load(p/(field+'.npy')),RAW['validation'][key])
        np.testing.assert_array_equal(np.load(p/'train_origins.npy'),RAW['train']['anchor_pos'])
        saved=pd.read_csv(p/'horizon_metrics.csv');actual=E.horizon_metrics(RAW['test'],np.load(p/'prediction.npy'))
        for metric in ['MAE','RMSE','R2','RMSE_skill']:
            np.testing.assert_allclose(saved[metric],actual[metric],rtol=1e-10,atol=1e-10)
        log=pd.read_csv(p/'training_log.csv')
        assert int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch'])==r['Best_epoch']
        net=model(r['Config']).eval()
        assert sum(q.numel() for q in net.parameters())==r['Parameters']
        cp=torch.load(p/'checkpoint.pt',map_location='cuda',weights_only=False)
        assert cp['Best_epoch']==r['Best_epoch']
        net.load_state_dict(cp['state_dict'])
        replay=J.predict(net,RAW['test'])*np.array([s.scale_[0] for s in YS])+np.array([s.mean_[0] for s in YS])
        np.testing.assert_allclose(replay,np.load(p/'prediction.npy'),rtol=3e-5,atol=3e-6)
        checks.append(dict(Model=r['Model'],Passed=True,Metrics96=True,Best_Validation_checkpoint=True,Full_checkpoint_replay=True,Same_cohorts=True))
        del net,cp;gc.collect();torch.cuda.empty_cache()
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    assert E.fingerprint()==manifest['Data_hashes']
    for field in ['Source_hashes','Reused_artifact_hashes']:
        for p,digest in manifest[field].items():assert E.training.sha256(Path(p))==digest,p
    write('audit.json',dict(Passed=True,Checks=checks,Data_and_references_unchanged=True,Metrics_per_run=96))


def mechanism_statistics(r):
    net=model(r['Config']).eval()
    net.load_state_dict(torch.load(Path(r['Path'])/'checkpoint.pt',map_location='cuda',weights_only=False)['state_dict'])
    sums=None;n=0
    with torch.no_grad():
        for first in range(0,len(RAW['test']['x_scaled']),64):
            x=torch.from_numpy(RAW['test']['x_scaled'][first:first+64]).cuda();net(x)
            if 'Gate' in net.last:
                s=net.last['Gate'].sum(0).cpu().numpy();sums=s if sums is None else sums+s;n+=len(x)
    if sums is not None:
        pd.DataFrame([dict(Target=t,Horizon=h+1,Mean_gate=float(sums[j,h]/n)) for j,t in enumerate(E.TARGETS) for h in range(24)]).to_csv(OUT/'selected_gate_statistics.csv',index=False,encoding='utf-8-sig')
    del net;gc.collect();torch.cuda.empty_cache()


def report(h,e,selected,decision):
    rank=pd.read_csv(OUT/'seed42_ranking.csv')
    cols=['Variant','Overall_skill',*E.TARGETS,'Short_skill','Long_skill','Event_skill','Parameters','Training_time_s']
    text='# TLH-Former：seed42调参与完整消融\n\n## Material Passport\n\n'
    text+='用户授权实现与运行。冻结V2数据、11输入、四目标联合输出、L24/H24、同3171个Test起点、scaler和真实mask。Train训练，Validation最低masked MSE选checkpoint；Test历史上已用于开发筛选，不是独立泛化测试。无概率预测。\n\n'
    text+='## 1. 全部seed42结果\n\nskill为比例；差值乘100后为百分点。各目标物理MAE/RMSE不直接混合平均。\n\n'+rank[cols].to_markdown(index=False,floatfmt='.5f')+'\n\n'
    text+='## 2. 选定完整结构及参数\n\n```json\n'+json.dumps(selected['Config'],ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='## 3. 关键时距：原版 / 旧Combined / 选定TLH\n\n'
    for target in E.TARGETS:
        rows=[]
        for hh in [1,3,6,12,24]:
            row=dict(H=hh)
            for label,r in [('PatchTST',REF['Native',42]),('Combined',REF['Combined',42]),('TLH',selected)]:
                q=h[(h.Model==r['Model'])&(h.Seed==42)&(h.Target==target)&(h.Horizon==hh)].iloc[0]
                for metric in ['R2','RMSE','MAE','RMSE_skill']:row[label+'_'+metric]=q[metric]
            row['R2_gain_vs_Combined']=row['TLH_R2']-row['Combined_R2'];rows.append(row)
        text+='### '+target+'\n\n'+pd.DataFrame(rows).to_markdown(index=False,floatfmt='.5f')+'\n\n'
    text+='## 4. 晋级判定\n\n```json\n'+json.dumps(decision,ensure_ascii=False,indent=2)+'\n```\n\n'
    text+='阈值在新实验开始前写入plan.json：Overall相对Combined至少+0.3pp，突变段不下降，每目标相对两个参照最多下降0.2pp，短期最多下降0.2pp，单次完整训练≤300秒；完整结构超过成熟直接组合，三个模块均有Overall或事件消融证据。未通过时不降低门槛、不补五seed。\n\n'
    text+='## 5. 事件及解释边界\n\n事件阈值仅用Train真实一阶差分确定；Test标签只用于事后评价分层。change_segment沿用原定义：超过阈值后含起点的7个小时，并合并重叠区间；它不是人工确认的传感器异常。输出normal/change逐目标逐时距R²、RMSE/MAE/skill，以及峰谷幅值/时刻误差、突变precision/recall。相邻重叠预测窗口不是独立事件，不把窗口数量当作独立重复。\n\n'
    text+='训练时间来自完整原训练循环，包含关系估计、validation、梯度检查与日志；preflight、导出、数据读取另列queue_wall_time。参照模型时间为历史记录，非同期速度benchmark。机制的注意力/lag/gate仅表示预测关联，不解释为生化因果或物理停留时间。\n\n'
    text+='实现边界：TimeXer参照为官方MS网络四目标共享权重适配，use_norm=False保持冻结scaler；CATS为完整cross-attention/FFN的逐小时query适配，无作者QAM训练技巧；lag prior是窗口内非循环相关估计，不是完整LIFT插件。TLH各消融共同使用最后有效历史值的残差锚点；该锚点是标准预测参数化，非新增数据处理或单独创新。\n\n'
    text+='完整96任务、配对变化、事件分层、参数/时间、配置、checkpoint、训练曲线和预测数组均另存。五seed只用于固定候选，不是五次重新调参。\n'
    (OUT/'实验报告.md').write_text(text,encoding='utf-8')


def five_seed_tables(selected):
    records=[r for r in J.RECORDS if r['Config']==selected['Config']]
    assert {r['Seed'] for r in records}==set(range(42,47))
    rows=[];hrows=[]
    for r in records:
        seed=r['Seed']
        for target in ['Overall',*E.TARGETS]:
            skill=r['Overall_skill'] if target=='Overall' else r['Target_skills'][target]
            row=dict(Seed=seed,Target=target,TLH_skill=skill)
            for label in ['Native','Combined']:
                ref=REF[label,seed];v=ref['Overall_skill'] if target=='Overall' else ref['Target_skills'][target]
                row[label+'_skill']=v;row['Gain_vs_'+label+'_pp']=100*(skill-v)
            rows.append(row)
        a=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv')
        for label in ['Native','Combined']:
            ref=pd.read_csv(Path(REF[label,seed]['Path'])/'horizon_metrics.csv')
            z=a.merge(ref,on=['Target','Horizon'],suffixes=('','_ref'),validate='one_to_one')
            for q in z.itertuples():
                hrows.append(dict(Seed=seed,Reference=label,Target=q.Target,Horizon=q.Horizon,
                    **{m+'_gain':getattr(q,m)-getattr(q,m+'_ref') for m in ['MAE','RMSE','R2','RMSE_skill']}))
    f=pd.DataFrame(rows);h=pd.DataFrame(hrows)
    f.to_csv(OUT/'five_seed_paired_target.csv',index=False,encoding='utf-8-sig')
    summary=f.groupby('Target',sort=False).agg({k:['mean','std'] for k in ['TLH_skill','Native_skill','Combined_skill','Gain_vs_Native_pp','Gain_vs_Combined_pp']})
    summary.columns=['_'.join(k) for k in summary.columns];summary.to_csv(OUT/'five_seed_target_mean_std.csv',encoding='utf-8-sig')
    h.to_csv(OUT/'five_seed_paired_full_horizon.csv',index=False,encoding='utf-8-sig')
    hs=h.groupby(['Reference','Target','Horizon'],sort=False).agg({k:['mean','std'] for k in ['MAE_gain','RMSE_gain','R2_gain','RMSE_skill_gain']})
    hs.columns=['_'.join(k) for k in hs.columns];hs.to_csv(OUT/'five_seed_horizon_mean_std.csv',encoding='utf-8-sig')


def figures(selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    records=[('PatchTST',REF['Native',42]),('Combined',REF['Combined',42]),('TLH',selected)]
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for target,ax in zip(E.TARGETS,axes.flat):
        for label,r in records:
            h=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv');h=h[h.Target==target]
            ax.plot(h.Horizon,h.R2,label=label)
        ax.set_title(target);ax.set_ylabel('R²');ax.set_xlabel('Horizon (h)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'四目标_H1_H24_R2.png',dpi=160);plt.close(fig)
    # Compare the same observed event windows, chosen by REAL Train-scaled change
    # magnitude alone, without looking at any model's prediction error.
    block=RAW['test'];origin=block['anchor_pos'];truth=block['y'];valid=block['mask']
    pp=block['x'][:,-1,E.INDEX][:,None];dy=np.abs(np.diff(np.concatenate((pp,truth),axis=1),axis=1))
    for j,target in enumerate(E.TARGETS):
        strength=np.where(valid[:,:,j],np.nan_to_num(dy[:,:,j],nan=0.)/J.THRESHOLDS[j],0.).max(1)
        candidates=np.argsort(-strength);chosen=[]
        for ix in candidates:
            if strength[ix]<=1:break
            if all(abs(int(origin[ix])-int(origin[k]))>48 for k in chosen):chosen.append(int(ix))
            if len(chosen)==3:break
        fig,axes=plt.subplots(max(1,len(chosen)),1,figsize=(11,3.3*max(1,len(chosen))),squeeze=False)
        for ix,ax in zip(chosen,axes.flat):
            ax.plot(np.arange(-23,1),block['x'][ix,:,E.INDEX[j]],color='.65',lw=1,label='历史输入')
            ax.plot(np.arange(1,25),np.where(valid[ix,:,j],truth[ix,:,j],np.nan),'k.-',label='真实标签')
            for label,r in records:
                pred=np.load(Path(r['Path'])/'prediction.npy',mmap_mode='r')
                ax.plot(np.arange(1,25),pred[ix,:,j],label=label)
            ax.axvline(0,color='.7',ls='--');ax.set_title(target+' | origin row '+str(int(origin[ix])))
            ax.set_xlabel('相对forecast origin小时');ax.legend(ncol=3);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(OUT/(target+'_突变段预测.png'),dpi=150);plt.close(fig)


def run(preflight_only=False):
    tic=time.perf_counter();setup()
    plan=dict(Seed42=True,Lookback=24,Horizon=24,Probability=False,Promotion=thresholds(),
        Search='full111 default + lr[0.0005,0.001,0.003]; best-lr center OAT dropout[0,0.2], width[96,128], patch[4,8], prior_gain[0.5,4]',
        Factorial='8 combinations at frozen best full111 hyperparameters; no per-ablation tuning',
        Controls=['plain Transformer at default and selected config','official TimeXer shared four-target adaptation',
                  'official TimeXer + hourly CATS decoder, each lr[0.0005,0.001,0.002]',
                  'closest-parameter plain Transformer at selected training config'],
        Five_seed='Only unique eligible full111 config; freeze parameters then new seeds43-46; old Native/Combined reused',
        No_epoch_selection_from_Test=True)
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text(encoding='utf-8'))==plan
    else:write('plan.json',plan)
    if not (OUT/'preflight.json').exists():preflight()
    if preflight_only:return
    # One default baseline before searching, for a direct cost/performance check.
    fit(configuration(architecture='plain'),'default_plain_control')
    first=[fit(configuration(lr=lr),'full111_lr_search') for lr in [.002,.0005,.001,.003]]
    center=copy.deepcopy(max(first,key=lambda r:r['Overall_skill'])['Config'])
    write('search_lr_center.json',center)
    candidates=first[:]
    for change in [dict(dropout=0.),dict(dropout=.2),dict(d_model=96,d_ff=192),dict(d_model=128,d_ff=256),
                   dict(patch_len=4),dict(patch_len=8),dict(prior_gain=.5),dict(prior_gain=4.)]:
        cfg=copy.deepcopy(center);cfg.update(change)
        candidates.append(fit(cfg,'full111_local_search'))
    # Prespecified development-test objective, no future labels in fitting.
    selected=max(candidates,key=lambda r:r['Overall_skill'])
    write('selected_full111.json',selected)
    frozen=copy.deepcopy(selected['Config'])
    factorial=[]
    for a,b,c in itertools.product([False,True],repeat=3):
        cfg=copy.deepcopy(frozen);cfg.update(m1_lag=a,m2_query=b,m3_routing=c)
        cfg['variant']='TLH_'+''.join(str(int(k)) for k in [a,b,c])
        factorial.append(fit(cfg,'complete_factorial'))
    write('factorial.json',factorial)
    controls=[]
    for architecture in ['official_timexer','official_timexer_cats']:
        for lr in [.0005,.001,.002]:
            cfg=copy.deepcopy(frozen);cfg.update(architecture=architecture,variant=architecture,lr=lr)
            controls.append(fit(cfg,'official_mechanism_control'))
    direct=max([r for r in controls if r['Config']['architecture']=='official_timexer_cats'],key=lambda r:r['Overall_skill'])
    cfg=copy.deepcopy(frozen);cfg.update(architecture='plain',variant='plain')
    fit(cfg,'matched_plain_control')
    # Match parameter count with FFN width, keeping tokenization and depth fixed.
    matches=[]
    for ff in range(64,1025,32):
        test=copy.deepcopy(cfg);test['d_ff']=ff;net=M.TLHModel('TLH',test,24,XS,YS)
        matches.append((abs(sum(p.numel() for p in net.parameters())-selected['Parameters']),ff))
        del net
    cfg['d_ff']=min(matches)[1]
    fit(cfg,'parameter_matched_control')
    decision=promotion(selected,direct,factorial)
    write('promotion_decision.json',decision)
    write('frozen_selection.json',dict(Record=selected,Decision=decision,No_reselection_in_five_seed=True))
    if decision['Passed']:
        for seed in [43,44,45,46]:fit(frozen,'frozen_five_seed',seed)
        five_seed_tables(selected)
    audit(J.RECORDS)
    h,e=export_tables();mechanism_statistics(selected);report(h,e,selected,decision);figures(selected)
    write('completion.json',dict(Complete=True,Seed42_fits=sum(r['Seed']==42 for r in J.RECORDS),
        New_fits=len(J.RECORDS),Full_factorial_combinations=8,Five_seed=decision['Passed'],
        Queue_wall_seconds=time.perf_counter()-tic,Probability=False,Audit_passed=True))
    write('queue.json',dict(Status='complete',New_fits=len(J.RECORDS),Five_seed=decision['Passed'],Audit_passed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    try:run(args.preflight)
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        write('failure.json',dict(Traceback=traceback.format_exc()))
        raise
