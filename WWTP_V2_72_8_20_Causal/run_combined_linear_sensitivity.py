"""Stage82: complete 3x3x3 grid, five seeds; exact-resume max100 early stop.

Only linear weight decay, existing FreDF weight, and existing lag set vary.
Original data/model/training sources stay read-only; default five fits reused.
"""
import argparse
import gc
import hashlib
import itertools
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import run_combined_linear_shortcut as S
from universal_lag_fredf import LagFeatureInteraction, masked_fredf

V=S.V
ROOT=S.ROOT
OUT=ROOT/'82_combined_linear_sensitivity'
SEEDS=[2,12,22,32,42]
GRIDS=dict(Linear_weight_decay=[1e-5,1e-4,1e-3],Frequency_lambda=[.1,.3,.5],Max_lag_hours=[6,12,18])
LAGS={6:[0,3,6],12:[0,3,6,12],18:[0,3,6,12,18]}
SPECS={}
for wd,freq,lag in itertools.product(*GRIDS.values()):
    key=f'W{wd:.0e}_F{str(freq).replace(".","p")}_L{lag}'
    SPECS[key]=dict(Linear_weight_decay=wd,Frequency_lambda=freq,Max_lag_hours=lag,Lag_hours=LAGS[lag])
DEFAULT=next(k for k,v in SPECS.items() if (v['Linear_weight_decay'],v['Frequency_lambda'],v['Max_lag_hours'])==(1e-4,.3,12))
RECORDS=[]
CODE=''
LOG=logging.getLogger('stage82')


def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return S.read(p)
def write(name,obj):V.E.write_json(OUT/name,obj)
def csv(name,frame):pd.DataFrame(frame).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def tags(key,seed):return dict(Config_id=key,Seed=seed,**{k:v for k,v in SPECS[key].items() if k!='Lag_hours'})


def verify():
    m=read(OUT/'manifest.json')
    for section in ['Source_hashes','Reference_hashes']:
        for p,expected in m[section].items():assert S.sha(p)==expected,'Frozen hash mismatch: '+p


def create(key):
    net=S.create('Combined_Linear')
    if SPECS[key]['Max_lag_hours']!=12:
        state=torch.get_rng_state()
        net.combined.base.core.head[0].interaction=LagFeatureInteraction(64,11,V.E.INDEX,SPECS[key]['Lag_hours']).cuda()
        torch.set_rng_state(state)
    return net


def optimizer(net,key):
    wd=SPECS[key]['Linear_weight_decay'];cfg=V.REFS['PatchTST']['Config']
    if wd==cfg['weight_decay']:
        return torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    return torch.optim.Adam([dict(params=list(net.combined.parameters()),weight_decay=cfg['weight_decay']),
                             dict(params=list(net.temporal.parameters()),weight_decay=wd)],lr=cfg['lr'],weight_decay=cfg['weight_decay'])


def setup():
    global RECORDS,CODE
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    V.OUT=OUT
    V.REFS={r['Model']:r for r in read(ROOT/'29_innovation_research/retained_models.json')['Retained_models']}
    V.activate('PatchTST')
    old=ROOT/'81_combined_linear_five_seed'
    assert read(old/'completion.json')['Complete'] and read(old/'audit.json')['Passed']
    previous=read(old/'manifest.json');sources=dict(previous['Source_hashes']);refs=dict(previous['Reference_hashes'])
    sources[str(Path(__file__).resolve())]=S.sha(__file__)
    for name in ['manifest.json','plan.json','results.json','audit.json','completion.json']:
        refs[str(old/name)]=S.sha(old/name)
    reuse=[]
    for r in read(old/'results.json'):
        if r['Variant']!='Combined_Linear':continue
        reuse.append(dict(r,**tags(DEFAULT,r['Seed']),Reused=True,Reuse_source='stage80/81 exact default trained checkpoints'))
        folder=Path(r['Path'])
        for p in [Path(r['Checkpoint']),folder.parent/'training_log.csv',folder.parent/'config.json',folder.parent/'training_complete.json',*[folder/f for f in ['prediction.npy','validation_prediction.npy','horizon_metrics.csv']]]:
            refs[str(p)]=S.sha(p)
    assert sorted(r['Seed'] for r in reuse)==SEEDS
    CODE=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    plan=dict(Material_passport=dict(Client_date='2026-10-20',Mode='run',Data='frozen V2',Scope='Combined_Linear full factorial sensitivity'),
        Grid=GRIDS,Specifications=SPECS,Default_config_id=DEFAULT,Design='full Cartesian product; all interactions observable; not one-factor-only',
        Configurations=27,Seeds=SEEDS,Total_fits=135,New_fits=130,Reused_default_fits=5,
        Schedule=[tags(k,s) for s in SEEDS for k in SPECS if k!=DEFAULT],
        Lookback=dict(Combined=24,Linear=24),Horizon=24,Linear='shared Linear24to24 with bias, zero initialization; fixed sum coefficient1; no target gates',
        Backbone=V.REFS['PatchTST']['Config'],Temperature=1.,Main_weight_decay=.0001,Linear_weight_decay_scope='temporal.weight and temporal.bias only; Adam coupled weight_decay, not AdamW',
        Parameters_by_max_lag={'6':84648,'12':84688,'18':84728},
        Max_epochs=100,Patience=10,Min_delta=1e-5,Checkpoint='strict minimum Validation sum of four standardized masked MSEs; min_delta only controls patience; earliest tie',
        Loss='original four-target masked MSE + grid_lambda * original complete-real-label complex-rFFT L1 of FINAL summed prediction',
        Training='unchanged stage76 train_epoch/predict/val_metrics, Adam lr.002 batch128, CPU index loader+GPU input cache, original shuffle and all RNG; no AMP/scheduler/gradient clipping',
        Data='V2,11 inputs,4 joint targets,72/8/20,Train12330 Val1187 Test3171,original true masks and Train scalers; no input/data changes',
        Preflight='all27 finite/masked/active-gradient/zero-initialization checks; default first epoch reproduces stage80; five reused default full Val/Test replay',
        Resume='exact model,Adam,Python,Numpy,Torch,CUDA,Loader RNG; no restart of completed/partial fits; one GPU queue only',
        No_timeout_truncation=True,No_new_module=True,No_extra_seed_or_search=True,Old_stages_readonly=True,
        Analysis='five-seed means/sampleSD ddof1; marginalize other grid levels INSIDE each seed first; matched-seed default differences; 2way DiD and3way descriptive interactions; target24/key/full,bands,events,peak/trough,cost',
        Lag_set_confound='changing predefined lag set changes both extent and number of lag weights; report actual parameters; do not call it isolated span-only effect',
        Selection='no automatic replacement of main configuration; parameter ranking only descriptive Validation macro; never select epoch/config/seed from Test',
        Limits='Test is historical development set; n5 training randomness only, no cross-plant claim; overlapping windows/horizons/grid cells not independent replicates; two-sided signflip minimum p=.0625')
    m=dict(Source_hashes=sources,Reference_hashes=refs,Code_hash=CODE,Plan=plan)
    for name,obj in [('plan.json',plan),('manifest.json',m),('reuse_map.json',reuse)]:
        if (OUT/name).exists():assert read(OUT/name)==obj,'Frozen mismatch '+name
        else:write(name,obj)
    verify()
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    if not (snap/Path(__file__).name).exists():shutil.copy2(__file__,snap/Path(__file__).name)
    RECORDS=read(OUT/'results.json') if (OUT/'results.json').exists() else reuse
    write('results.json',RECORDS)
    before,_,splits=V.E.hourly()
    V.S.J.FULL_TRUTH=before[list(V.E.TARGETS)].to_numpy(np.float64)
    V.S.J.THRESHOLDS=V.S.J.V.fit_thresholds(V.S.J.FULL_TRUTH,splits['train']['end_pos_exclusive'])
    assert {k:len(b['x']) for k,b in V.RAW.items()}==dict(train=12330,validation=1187,test=3171)
    (OUT/'设计与执行协议.md').write_text('# Combined＋线性三参数全因子敏感性\n\n'+
        '三个适中取值：线性weight decay=1e-5/1e-4/1e-3；FreDF λ=.1/.3/.5；滞后集合[0,3,6]/[0,3,6,12]/[0,3,6,12,18]。27配置×5seed=135结果，复用默认5组，新增130组。\n\n'+
        '两条分支L24固定，四目标联合。最多100轮、patience10、min_delta1e-5，严格最低Val masked MSE选点。除三参数外所有训练/数据/输入/真实mask/Train scaler固定；温度1。weight decay只在线性分支变化。使用原train_epoch，不换loss、优化器或数据加载。\n\n'+
        '每个组合全部五seed预声明运行；不按Test扩搜索或筛seed，不自动替换主模型。先seed内平均其他参数组合再算五seed SD；输出条件效应、边际效应和交互，不能把网格格点当独立重复。滞后集合同时改变跨度和项数，成本与参数量如实报告。Test历史开发集，不宣称外厂泛化。\n',encoding='utf-8')


def preflight():
    checks=[];idx=np.flatnonzero(V.RAW['train']['mask'].all((1,2)))[:8]
    x,y,mask=[torch.from_numpy(V.RAW['train'][k][idx]).cuda() for k in ['x_scaled','y_scaled','mask']]
    V.E.seed_all(42);reference=create(DEFAULT).eval();initial=reference(x).detach();del reference
    for key,spec in SPECS.items():
        V.E.seed_all(42);net=create(key).eval();before=x.clone()
        pred=net(x);torch.testing.assert_close(pred,initial,rtol=0,atol=0)
        assert sum(p.numel() for p in net.parameters())=={6:84648,12:84688,18:84728}[spec['Max_lag_hours']]
        take=mask.clone();take[0,0,0]=False
        a=masked_fredf(pred,y,take,spec['Frequency_lambda'])[0]
        b=masked_fredf(pred,torch.where(take,y,torch.full_like(y,float('nan'))),take,spec['Frequency_lambda'])[0]
        torch.testing.assert_close(a,b,rtol=0,atol=0);a.backward()
        assert bool(net.temporal.weight.grad.abs().sum()>0)
        assert bool(net.combined.base.core.head[0].interaction.projection.weight.grad.abs().sum()>0)
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())
        opt=optimizer(net,key)
        seen=set()
        for group in opt.param_groups:
            for p in group['params']:
                assert id(p) not in seen;seen.add(id(p))
                is_linear=any(p is q for q in net.temporal.parameters())
                assert group['weight_decay']==(spec['Linear_weight_decay'] if is_linear else .0001)
        assert seen=={id(p) for p in net.parameters()}
        torch.testing.assert_close(x,before,rtol=0,atol=0)
        # All declared lags must be actually active in the native 8-token bank.
        assert all(h/3<=7 for h in spec['Lag_hours'])
        checks.append(dict(Config_id=key,Passed=True,Active_linear_and_lag_gradients=True,Masked_NaN_invariance=True,Zero_initial_output_exact=True,Only_declared_optimizer_groups_change=True))
        del net,opt;gc.collect();torch.cuda.empty_cache()
    ss,mu=V.scales()
    for r in RECORDS:
        net=create(DEFAULT).eval();cp=torch.load(r['Checkpoint'],map_location='cuda',weights_only=False)
        assert cp['Identity']['Seed']==r['Seed'] and cp['Epoch']==r['Selected_epoch']
        net.load_state_dict(cp['state_dict'])
        for split,name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
            np.testing.assert_array_equal(V.predict(net,V.RAW[split])*ss+mu,np.load(Path(r['Path'])/name))
        del net,cp;gc.collect();torch.cuda.empty_cache()
    # One original default epoch proves this execution path reproduces the old trajectory.
    V.E.seed_all(42);net=create(DEFAULT);opt=optimizer(net,DEFAULT)
    generator=torch.Generator().manual_seed(42)
    loader=DataLoader(TensorDataset(torch.arange(len(V.RAW['train']['x_scaled']))),batch_size=128,shuffle=True,generator=generator)
    gpu=[torch.from_numpy(V.RAW['train'][k]).cuda() for k in ['x_scaled','y_scaled','mask']]
    tm,terms=V.train_epoch(net,opt,loader,gpu,.3)
    vm,vs,_,_=V.val_metrics(V.predict(net,V.RAW['validation']))
    ref=next(r for r in RECORDS if r['Seed']==42)
    old=pd.read_csv(Path(ref['Path']).parent/'training_log.csv').iloc[0]
    cols=['Train_masked_MSE','Mean_batch_loss','Mean_batch_time_loss','Mean_batch_frequency_loss','Validation_masked_MSE','Validation_mean_skill']
    got=[tm,*terms,vm,vs]
    np.testing.assert_allclose(got,old[cols].to_numpy(float),rtol=1e-9,atol=1e-10)
    difference=float(np.max(np.abs(np.array(got)-old[cols].to_numpy(float))))
    del net,opt,loader,gpu;gc.collect();torch.cuda.empty_cache()
    verify()
    write('preflight.json',dict(Passed=True,Checks=checks,Default_five_checkpoint_full_replay=True,Default_epoch1_reproduced=True,Default_epoch1_max_roundtrip_difference=difference,Epoch1_tolerance=dict(rtol=1e-9,atol=1e-10),No_extra_fit='one epoch numerical verification only; discarded, not a screened experiment'))
    LOG.info('PREFLIGHT PASS all27 configurations; reused5 exact replay; original default first epoch reproduced')


def fit(key,seed):
    folder=OUT/'runs'/f'{key}__s{seed}';folder.mkdir(parents=True,exist_ok=True)
    spec=SPECS[key];cfg=V.REFS['PatchTST']['Config']
    identity=dict(**tags(key,seed),Lag_hours=spec['Lag_hours'],Code_hash=CODE,Max_epochs=100,Patience=10,Min_delta=1e-5,Backbone=cfg,Main_weight_decay=.0001,Temperature=1.)
    if (folder/'config.json').exists():assert read(folder/'config.json')==identity
    else:V.E.write_json(folder/'config.json',identity)
    if (folder/'training_complete.json').exists():return
    torch.cuda.synchronize();tic=time.perf_counter();V.E.seed_all(seed)
    net=create(key);opt=optimizer(net,key);torch.cuda.reset_peak_memory_stats()
    gpu=[torch.from_numpy(V.RAW['train'][k]).cuda() for k in ['x_scaled','y_scaled','mask']]
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.arange(len(V.RAW['train']['x_scaled']))),batch_size=cfg['batch_size'],shuffle=True,generator=generator)
    logs=[];first=1;prior=0.;best=reference=float('inf');wait=selected=0;resumes=[]
    latest=folder/'latest_resume.pt'
    if latest.exists():
        cp=torch.load(latest,map_location='cpu',weights_only=False);assert cp['Identity']==identity
        net.load_state_dict(cp['state_dict']);opt.load_state_dict(cp['optimizer'])
        logs=cp['Logs'];first=cp['Epoch']+1;prior=cp['Elapsed_s'];best=cp['Best_mse'];reference=cp['Stop_reference'];wait=cp['Wait'];selected=cp['Selected_epoch']
        resumes=cp['Resume_events']+[dict(After_epoch=cp['Epoch'],Exact_all_RNG=True)]
        V.B.restore_rng(cp['RNG'],generator);del cp
    else:assert not (folder/'best_val_mse.pt').exists(),'Missing exact resume'
    LOG.info('START %s seed%s epoch%s',key,seed,first)
    for epoch in range(first,101):
        if wait>=10:break
        tm,terms=V.train_epoch(net,opt,loader,gpu,spec['Frequency_lambda'])
        vp=V.predict(net,V.RAW['validation']);mse,skill,_,targets=V.val_metrics(vp)
        cp=dict(state_dict=net.state_dict(),Identity=identity,Epoch=epoch,Validation_MSE=mse,Validation_skill=skill)
        if mse<best:best=mse;selected=epoch;V.B.atomic_save(cp,folder/'best_val_mse.pt')
        if mse<reference-1e-5:reference=mse;wait=0
        else:wait+=1
        torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
        logs.append(dict(Epoch=epoch,Train_masked_MSE=tm,Mean_batch_loss=terms[0],Mean_batch_time_loss=terms[1],Mean_batch_frequency_loss=terms[2],Validation_masked_MSE=mse,Validation_mean_skill=skill,Selected_epoch=selected,Patience_count=wait,Stop_reference=reference,Elapsed_s=elapsed,**{'Validation_'+t+'_skill':float(targets[j]) for j,t in enumerate(V.E.TARGETS)}))
        pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False,encoding='utf-8-sig')
        V.B.atomic_save(dict(cp,optimizer=opt.state_dict(),Logs=logs,Elapsed_s=elapsed,Best_mse=best,Stop_reference=reference,Wait=wait,Selected_epoch=selected,RNG=V.B.rng_state(generator),Resume_events=resumes),latest)
        write('queue.json',dict(Status='training',**tags(key,seed),Epoch=epoch,Selected_epoch=selected,Patience_count=wait,Completed_new_fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Required_new_fits=130,Total_results=135,Time_UTC=utc()))
        if epoch%10==0:LOG.info('%s seed%s E%s best%s wait%s',key,seed,epoch,selected,wait)
    torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
    V.E.write_json(folder/'training_complete.json',dict(Complete=True,Actual_epochs=logs[-1]['Epoch'],Selected_epoch=selected,Full_training_s=elapsed,Seconds_per_epoch=elapsed/len(logs),Parameters=sum(p.numel() for p in net.parameters()),Peak_GPU_GB=torch.cuda.max_memory_allocated()/1024**3,Stop_reason='patience10' if wait>=10 else 'maximum100',Resume_events=resumes,From_scratch=True,**tags(key,seed)))
    LOG.info('FIT COMPLETE %s seed%s stop%s selected%s full_s%.3f',key,seed,logs[-1]['Epoch'],selected,elapsed)
    del net,opt,loader,gpu;gc.collect();torch.cuda.empty_cache()


def evaluate(key,seed):
    if any((r['Config_id'],r['Seed'])==(key,seed) for r in RECORDS):return
    folder=OUT/'runs'/f'{key}__s{seed}';done=read(folder/'training_complete.json')
    cp=torch.load(folder/'best_val_mse.pt',map_location='cuda',weights_only=False)
    net=create(key).eval();net.load_state_dict(cp['state_dict']);ss,mu=V.scales()
    vp=V.predict(net,V.RAW['validation']);mse,skill,_,_=V.val_metrics(vp)
    np.testing.assert_allclose(mse,cp['Validation_MSE'],rtol=1e-12,atol=1e-12)
    torch.cuda.synchronize();tic=time.perf_counter();pred=V.predict(net,V.RAW['test'])*ss+mu;torch.cuda.synchronize();infer=time.perf_counter()-tic
    dest=folder/'best_val_mse';dest.mkdir(exist_ok=True)
    np.save(dest/'prediction.npy',pred);np.save(dest/'validation_prediction.npy',vp*ss+mu)
    V.E.horizon_metrics(V.RAW['test'],pred).to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
    RECORDS.append(dict(**tags(key,seed),Variant='Combined_Linear',Path=str(dest),Checkpoint=str(folder/'best_val_mse.pt'),Selected_epoch=cp['Epoch'],Stop_epoch=done['Actual_epochs'],Reused=False,Training_s=done['Full_training_s'],Timing_kind='new_actual_earlystop_fit',Parameters=done['Parameters'],Inference3171_s=infer))
    write('results.json',RECORDS)
    del net,cp;gc.collect();torch.cuda.empty_cache()


def audit_export():
    assert len(RECORDS)==135 and {(r['Config_id'],r['Seed']) for r in RECORDS}==set(itertools.product(SPECS,SEEDS))
    write('queue.json',dict(Status='final_audit',Results=135,Time_UTC=utc()))
    LOG.info('FINAL AUDIT START 135 checkpoints')
    ss,mu=V.scales();rows=[];frames=[];checks=[];event_frames=[];jump_rows=[];peak_rows=[]
    for r in RECORDS:
        key,seed=r['Config_id'],r['Seed'];cp=torch.load(r['Checkpoint'],map_location='cuda',weights_only=False)
        assert cp['Epoch']==r['Selected_epoch'] and cp['Identity']['Seed']==seed
        if not r['Reused']:
            for k,v in tags(key,seed).items():assert cp['Identity'][k]==v
        net=create(key).eval();net.load_state_dict(cp['state_dict']);physical={}
        for split,name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
            physical[split]=V.predict(net,V.RAW[split])*ss+mu
            np.testing.assert_array_equal(physical[split],np.load(Path(r['Path'])/name))
        log=pd.read_csv(Path(r['Path']).parent/'training_log.csv')
        reference=best=float('inf');wait=selected=stop=0
        assert log.Epoch.tolist()==list(range(1,r['Stop_epoch']+1))
        for q in log.to_dict('records')[:100]:
            stop=int(q['Epoch']);mse=q['Validation_masked_MSE']
            if mse<best:best=mse;selected=stop
            if mse<reference-1e-5:reference=mse;wait=0
            else:wait+=1
            if wait>=10:break
        assert (selected,stop)==(r['Selected_epoch'],r['Stop_epoch'])
        h=V.E.horizon_metrics(V.RAW['test'],physical['test']);saved=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv')
        assert len(h)==96
        for c in ['MAE','RMSE','R2','RMSE_skill']:np.testing.assert_allclose(h[c],saved[c],rtol=1e-10,atol=1e-10)
        vh=V.E.horizon_metrics(V.RAW['validation'],physical['validation'])
        row=dict(**tags(key,seed),**{k:r[k] for k in ['Selected_epoch','Stop_epoch','Reused','Training_s','Timing_kind']},Parameters=sum(p.numel() for p in net.parameters()),Inference3171_s=r.get('Inference3171_s'),Validation_MSE=float(cp['Validation_MSE']),Validation_Overall_skill=float(vh.groupby('Target').RMSE_skill.mean().mean()),Overall_skill=float(h.groupby('Target').RMSE_skill.mean().mean()))
        for t in V.E.TARGETS:
            row[t]=float(h[h.Target==t].RMSE_skill.mean());row['Validation_'+t]=float(vh[vh.Target==t].RMSE_skill.mean())
        rows.append(row)
        for k,v in tags(key,seed).items():h[k]=v
        frames.append(h)
        ef,jumps,extremes=V.S.J.V.score_events(V.RAW['test'],physical['test'],V.S.J.FULL_TRUTH,V.S.J.THRESHOLDS,V.E.TARGETS,V.E.INDEX)
        # Complementary normal rows derive exactly from genuine-label all/change SSE and SAE.
        allrow=ef[ef.Subset=='all'];change=ef[ef.Subset=='change_segment']
        n=allrow.merge(change,on=['Target','Horizon'],suffixes=('_all','_change'))
        normal=pd.DataFrame(dict(Target=n.Target,Horizon=n.Horizon,Subset='normal_segment',N=n.N_all-n.N_change))
        normal['MAE']=(n.MAE_all*n.N_all-n.MAE_change*n.N_change)/normal.N
        normal['RMSE']=np.sqrt(np.maximum(0,(n.RMSE_all**2*n.N_all-n.RMSE_change**2*n.N_change)/normal.N))
        ef=pd.concat([ef,normal],ignore_index=True)
        for k,v in tags(key,seed).items():ef[k]=v
        event_frames.append(ef)
        jump_rows.extend([dict(q,**tags(key,seed)) for q in jumps]);peak_rows.extend([dict(q,**tags(key,seed)) for q in extremes])
        checks.append(dict(**tags(key,seed),Passed=True,Full_Val_Test_bitwise_replay=True,Early_stop_replay=True,Metrics96_match=True))
        LOG.info('AUDIT %s seed%s PASS',key,seed)
        del net,cp;gc.collect();torch.cuda.empty_cache()
    verify();full=pd.concat(frames,ignore_index=True)
    assert len(full)==12960
    csv('summary.csv',rows);csv('full_H1_H24.csv',full);csv('key_horizons.csv',full[full.Horizon.isin([1,3,6,12,24])])
    csv('event_H1_H24.csv',pd.concat(event_frames,ignore_index=True));csv('jump_per_seed.csv',jump_rows);csv('peak_trough_per_seed.csv',peak_rows)
    write('audit.json',dict(Passed=True,Checkpoints=135,Checks=checks,Full_horizon_rows=12960,Key_horizon_rows=2700,Frozen_source_data_reference_hashes_unchanged=True,Same_Train12330_Val1187_Test3171_origins_truth_masks=True,All_selected_by_Val_MSE=True))
    write('analysis_inputs_complete.json',dict(Complete=True,New_fits=130,Reused_default=5,Audited_checkpoints=135))
    write('queue.json',dict(Status='postprocessing',Results=135,Time_UTC=utc()))
    LOG.info('MODEL AUDIT COMPLETE; CPU postprocessing follows')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');parser.add_argument('--finalize-only',action='store_true');args=parser.parse_args()
    setup()
    if not (OUT/'preflight.json').exists():preflight()
    assert read(OUT/'preflight.json')['Passed']
    if args.preflight:return
    if not (OUT/'analysis_inputs_complete.json').exists():
        if args.finalize_only:assert len(RECORDS)==135,'Incomplete training; finalize-only will not train'
        else:
            started=utc();wall=read(OUT/'orchestration_wall_times.json') if (OUT/'orchestration_wall_times.json').exists() else dict(Sessions=[])
            session=dict(Start_UTC=started,Fit_results_before=len(RECORDS));wall['Sessions'].append(session);write('orchestration_wall_times.json',wall)
            tic=time.perf_counter()
            for seed in SEEDS:
                verify()
                for key in SPECS:
                    if key==DEFAULT:continue
                    fit(key,seed);evaluate(key,seed)
                LOG.info('SEED COMPLETE %s 27 combinations',seed)
                write('tracking_state.json',dict(Status='training',Last_complete_seed=seed,Results=len(RECORDS),Completed_new_fits=len(RECORDS)-5,Required_new_fits=130,Time_UTC=utc()))
            session.update(End_UTC=utc(),Session_wall_s=time.perf_counter()-tic,Fit_results_after=len(RECORDS));write('orchestration_wall_times.json',wall)
            write('training_complete.json',dict(Complete=True,New_fits=130,Reused_default_fits=5,Total_results=135,Time_UTC=utc()))
        audit_export()
    post=OUT/'summarize_sensitivity.py'
    assert post.exists(),'CPU postprocessing source not yet available; all training/audit retained'
    subprocess.run([sys.executable,str(post)],cwd=str(ROOT),check=True)
    write('analysis_complete.json',dict(Complete=True,Audited_checkpoints=135,Requires_visual_final_review=True,Time_UTC=utc()))
    write('queue.json',dict(Status='analysis_complete',Results=135,Time_UTC=utc()))
    LOG.info('ANALYSIS COMPLETE 135 results; final visual review pending')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    formatter=logging.Formatter('%(asctime)s UTC %(message)s');formatter.converter=time.gmtime
    for handler in [logging.FileHandler(OUT/'training.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)]:
        handler.setFormatter(formatter);LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    try:main()
    except Exception:
        error=traceback.format_exc();write('failure.json',dict(At_UTC=utc(),Traceback=error))
        with (OUT/'error.log').open('a',encoding='utf-8') as f:f.write(utc()+'\n'+error+'\n')
        LOG.exception('FAILURE retained; no silent retraining')
        raise
