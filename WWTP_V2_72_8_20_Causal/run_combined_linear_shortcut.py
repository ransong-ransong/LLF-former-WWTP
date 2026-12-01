"""Four-control, seed42/32 screen; conditionally complete one fixed five-seed model.

Reuse Combined. Only three new variants; max100/patience10/min_delta1e-5.
Unchanged stage76 train_epoch, Adam, MSE+.3FreDF, V2 and common L24 cohorts.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import run_universal_lag_fredf as V
from combined_linear_shortcut import LinearShortcutForecast
from universal_lag_fredf import masked_fredf

ROOT = V.ROOT
OUT = ROOT / '80_combined_linear_shortcut'
VARIANTS = ['Linear_FreDF', 'Combined_Linear', 'Combined_Linear_Gated']
SCREEN = [42, 32]
EXTRA = [2, 12, 22]
SEEDS = [2, 12, 22, 32, 42]
RECORDS = []
REFS = {}
CODE = ''


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(name, data):
    V.E.write_json(OUT / name, data)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def csv(name, data):
    pd.DataFrame(data).to_csv(OUT / name, index=False, encoding='utf-8-sig')


def create(variant):
    return LinearShortcutForecast(variant, V.REFS['PatchTST']['Config'], V.XS, V.YS).cuda()


def fingerprint_check():
    manifest = read(OUT / 'manifest.json')
    for section in ['Source_hashes', 'Reference_hashes']:
        for p, expected in manifest[section].items():
            assert sha(p) == expected, 'Frozen hash mismatch: ' + p


def setup():
    global REFS, RECORDS, CODE
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    V.OUT = OUT
    V.REFS = {r['Model']: r for r in read(ROOT / '29_innovation_research/retained_models.json')['Retained_models']}
    V.activate('PatchTST')
    old = read(ROOT / '79_baseline_earlystop100_comparison/manifest.json')
    sources = dict(old['Source_hashes'])
    for p in [Path(__file__).resolve(), ROOT / 'combined_linear_shortcut.py']:
        sources[str(p)] = sha(p)
    references = dict(old['Reference_hashes'])
    REFS = {r['Seed']: r for r in read(ROOT / '79_baseline_earlystop100_comparison/results.json') if r['Model'] == 'Combined'}
    assert sorted(REFS) == SEEDS
    for p in [ROOT / '79_baseline_earlystop100_comparison/results.json', ROOT / '79_baseline_earlystop100_comparison/completion.json']:
        references[str(p)] = sha(p)
    reuse = []
    for seed, r in REFS.items():
        folder = Path(r['Path'])
        for p in [Path(r['Checkpoint']), folder.parent / 'training_log.csv', *[folder / f for f in ['prediction.npy', 'validation_prediction.npy', 'horizon_metrics.csv']]]:
            references[str(p)] = sha(p)
        reuse.append(dict(Variant='Combined', Seed=seed, Path=r['Path'], Checkpoint=r['Checkpoint'],
                          Selected_epoch=r['Selected_epoch'], Stop_epoch=r['Stop_epoch'], Reused=True,
                          Training_s=r['Training_s'], Timing_kind=r['Timing_kind']))
    CODE = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    plan = dict(Variants=['Combined', *VARIANTS], Screen_seeds=SCREEN, New_screen_fits=6,
                Reused_Combined_seeds=SEEDS, Max_epochs=100, Patience=10, Min_delta=1e-5,
                Checkpoint='strict minimum sum of four standardized target-wise Validation masked MSEs; earliest tie; min_delta for patience only',
                Backbone=V.REFS['PatchTST']['Config'], Adam='lr.002 wd.0001 batch128 unchanged',
                Loss='original four-target masked MSE + .3 original complete-real-label complex-rFFT L1 on final predictions',
                Shortcut='one shared Linear24to24 in frozen Train target-standardized coordinates; fixed coefficient1 or4 trainable sigmoid target coefficients',
                Initialization='Combined variants from scratch; same backbone/dropout RNG as original Combined; shortcut zero; gated logits0=>.5; linear-only standard Linear initialization',
                Expected_parameters={'Combined':84088,'Linear_FreDF':600,'Combined_Linear':84688,'Combined_Linear_Gated':84692},
                Data='V2,11inputs,4 joint targets,L24,H24,72/8/20,Train scalers,true masks; Train12330 Val1187 Test3171 unchanged',
                Execution='reuse unchanged76 train_epoch/predict/val_metrics,CPU index loader+GPU input cache,Adam/shuffle/allRNG; no AMP/scheduler/new regularizers',
                Promotion=dict(Eligible=['Combined_Linear','Combined_Linear_Gated'],
                  Validation='both seeds: each COD/TN/TP mean24 RMSE_skill strictly better; AN and Overall nondecreasing; checkpoint still chosen only by minimum ValMSE',
                  Rank='among Validation-qualified choose highest worst-seed Overall Val skill gain, then mean gain, then fewer parameters, then variant name; no Test ranking',
                  Development_confirmation='only the Validation-ranked winner: both seeds COD/TN/TP Test mean24 skill strictly better, AN and Overall nondecreasing',
                  Conditional_extra_seeds=EXTRA,No_threshold_relaxation=True,No_fallback_selection_on_Test=True),
                No_time_cutoff=True, Full_fit_and_inference_cost=True,
                Test_role='historically reused development set; no Test epoch choice or parameter tuning; development confirmation transparently gates extra replication',
                No_extra_modules_or_search=True,Old_stages_readonly=True,
                Statistics='all seeds reported; five seed sampleSD ddof1; per-target horizon averaging then equal macro; no pooling raw-unit target RMSE; n5 signflip minimum.0625; no cross-plant generalization')
    manifest = dict(Source_hashes=sources, Reference_hashes=references, Code_hash=CODE, Plan=plan)
    for name, obj in [('plan.json',plan),('manifest.json',manifest),('reuse_map.json',reuse)]:
        if (OUT / name).exists():
            assert read(OUT / name) == obj, 'Frozen mismatch ' + name
        else:
            write(name,obj)
    fingerprint_check()
    snap=OUT/'source_snapshot'
    snap.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'combined_linear_shortcut.py']:
        if not (snap/p.name).exists():shutil.copy2(p,snap/p.name)
    RECORDS=read(OUT/'results.json') if (OUT/'results.json').exists() else reuse
    write('results.json',RECORDS)
    before,_,splits=V.E.hourly()
    V.S.J.FULL_TRUTH=before[list(V.E.TARGETS)].to_numpy(np.float64)
    V.S.J.THRESHOLDS=V.S.J.V.fit_thresholds(V.S.J.FULL_TRUTH,splits['train']['end_pos_exclusive'])


def preflight():
    checks=[]
    idx=np.flatnonzero(V.RAW['train']['mask'].all((1,2)))[:8]
    x,y,mask=[torch.from_numpy(V.RAW['train'][k][idx]).cuda() for k in ['x_scaled','y_scaled','mask']]
    ss,mu=V.scales()
    for seed in SCREEN:
        V.E.seed_all(seed)
        base=V.create('Lag_FreDF').eval()
        base_rng=torch.get_rng_state().clone()
        expected=base(x)
        for variant in VARIANTS:
            V.E.seed_all(seed)
            net=create(variant).eval()
            assert sum(p.numel() for p in net.parameters())==read(OUT/'plan.json')['Expected_parameters'][variant]
            if variant!='Linear_FreDF':
                assert torch.equal(torch.get_rng_state(),base_rng)
                torch.testing.assert_close(net(x),expected,rtol=0,atol=0)
                for key,value in base.state_dict().items():
                    torch.testing.assert_close(net.combined.state_dict()[key],value,rtol=0,atol=0)
            original=x.clone()
            changed=mask.clone();changed[0,0,0]=False
            pred=net(x)
            a=masked_fredf(pred,y,changed,.3)[0]
            b=masked_fredf(pred,torch.where(changed,y,torch.full_like(y,float('nan'))),changed,.3)[0]
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            a.backward()
            assert net.temporal.weight.grad is not None and bool(net.temporal.weight.grad.abs().sum()>0)
            assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())
            torch.testing.assert_close(x,original,rtol=0,atol=0)
            if hasattr(net,'target_logits'):
                with torch.no_grad():net.temporal.weight.fill_(.001)
                net.zero_grad(set_to_none=True)
                masked_fredf(net(x),y,mask,.3)[0].backward()
                assert bool(net.target_logits.grad.abs().sum()>0)
            checks.append(dict(Seed=seed,Variant=variant,Parameters=sum(p.numel() for p in net.parameters()),Zero_correction_exact=variant!='Linear_FreDF',Active_linear_gradient=True,Mask_NaN_invariance=True))
            del net
        cp=torch.load(REFS[seed]['Checkpoint'],map_location='cuda',weights_only=False)
        base.load_state_dict(cp['state_dict'])
        for split,name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
            np.testing.assert_array_equal(V.predict(base,V.RAW[split])*ss+mu,np.load(Path(REFS[seed]['Path'])/name))
        del base,cp
        gc.collect();torch.cuda.empty_cache()
    assert {k:len(b['x']) for k,b in V.RAW.items()}==dict(train=12330,validation=1187,test=3171)
    write('preflight.json',dict(Passed=True,Checks=checks,Exact_full_Val_Test_reference_replay=True,
                              Shared_cohorts_truth_masks_verified=True,No_scaler_refit=True,Before_training=True))


def fit(variant,seed):
    folder=OUT/'runs'/f'{variant}__s{seed}';folder.mkdir(parents=True,exist_ok=True)
    identity=dict(Variant=variant,Seed=seed,Code_hash=CODE,Max_epochs=100,Patience=10,Min_delta=1e-5,Backbone=V.REFS['PatchTST']['Config'],Frequency_lambda=.3)
    if (folder/'config.json').exists():assert read(folder/'config.json')==identity
    else:V.E.write_json(folder/'config.json',identity)
    if (folder/'training_complete.json').exists():return
    cfg=V.REFS['PatchTST']['Config']
    torch.cuda.synchronize();tic=time.perf_counter();V.E.seed_all(seed)
    net=create(variant);opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    torch.cuda.reset_peak_memory_stats()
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
    print('START',variant,seed,'epoch',first,flush=True)
    for epoch in range(first,101):
        if wait>=10:break
        tm,terms=V.train_epoch(net,opt,loader,gpu,.3)
        vp=V.predict(net,V.RAW['validation']);mse,skill,_,targets=V.val_metrics(vp)
        cp=dict(state_dict=net.state_dict(),Identity=identity,Epoch=epoch,Validation_MSE=mse,Validation_skill=skill)
        if mse<best:best=mse;selected=epoch;V.B.atomic_save(cp,folder/'best_val_mse.pt')
        if mse<reference-1e-5:reference=mse;wait=0
        else:wait+=1
        torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
        logs.append(dict(Epoch=epoch,Train_masked_MSE=tm,Mean_batch_loss=terms[0],Mean_batch_time_loss=terms[1],Mean_batch_frequency_loss=terms[2],Validation_masked_MSE=mse,Validation_mean_skill=skill,Selected_epoch=selected,Patience_count=wait,Stop_reference=reference,Elapsed_s=elapsed,**{'Validation_'+t+'_skill':float(targets[j]) for j,t in enumerate(V.E.TARGETS)}))
        pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False,encoding='utf-8-sig')
        V.B.atomic_save(dict(cp,optimizer=opt.state_dict(),Logs=logs,Elapsed_s=elapsed,Best_mse=best,Stop_reference=reference,Wait=wait,Selected_epoch=selected,RNG=V.B.rng_state(generator),Resume_events=resumes),latest)
        write('queue.json',dict(Status='training',Variant=variant,Seed=seed,Epoch=epoch,Selected_epoch=selected,Patience_count=wait,Max_epochs=100,Completed_new_fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Screen_fits=6))
        if epoch%10==0:print(variant,seed,'E',epoch,'best',selected,'wait',wait,flush=True)
    torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
    V.E.write_json(folder/'training_complete.json',dict(Complete=True,Actual_epochs=logs[-1]['Epoch'],Selected_epoch=selected,Full_training_s=elapsed,Seconds_per_epoch=elapsed/len(logs),Parameters=sum(p.numel() for p in net.parameters()),Peak_GPU_GB=torch.cuda.max_memory_allocated()/1024**3,Stop_reason='patience10' if wait>=10 else 'maximum100',Resume_events=resumes,From_scratch=True))
    print('FIT COMPLETE',variant,seed,'stop',logs[-1]['Epoch'],'selected',selected,flush=True)
    del net,opt,loader,gpu;gc.collect();torch.cuda.empty_cache()


def evaluate(variant,seed):
    if any((r['Variant'],r['Seed'])==(variant,seed) for r in RECORDS):return
    folder=OUT/'runs'/f'{variant}__s{seed}';done=read(folder/'training_complete.json')
    cp=torch.load(folder/'best_val_mse.pt',map_location='cuda',weights_only=False)
    net=create(variant).eval();net.load_state_dict(cp['state_dict']);ss,mu=V.scales()
    vp=V.predict(net,V.RAW['validation']);mse,skill,_,vs=V.val_metrics(vp)
    np.testing.assert_allclose(mse,cp['Validation_MSE'],rtol=1e-12,atol=1e-12)
    torch.cuda.synchronize();tic=time.perf_counter();pred=V.predict(net,V.RAW['test'])*ss+mu;torch.cuda.synchronize();infer=time.perf_counter()-tic
    dest=folder/'best_val_mse';dest.mkdir(exist_ok=True)
    np.save(dest/'prediction.npy',pred);np.save(dest/'validation_prediction.npy',vp*ss+mu)
    V.E.horizon_metrics(V.RAW['test'],pred).to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
    RECORDS.append(dict(Variant=variant,Seed=seed,Path=str(dest),Checkpoint=str(folder/'best_val_mse.pt'),Selected_epoch=cp['Epoch'],Stop_epoch=done['Actual_epochs'],Reused=False,Training_s=done['Full_training_s'],Timing_kind='new_actual_earlystop_fit',Parameters=done['Parameters'],Inference3171_s=infer))
    write('results.json',RECORDS)
    del net,cp;gc.collect();torch.cuda.empty_cache()


def scores(record,split):
    p=Path(record['Path'])/('validation_prediction.npy' if split=='validation' else 'prediction.npy')
    pred=np.load(p);b=V.RAW[split]
    h=V.E.horizon_metrics(b,pred)
    return dict(Overall=float(h.groupby('Target').RMSE_skill.mean().mean()),**{t:float(h[h.Target==t].RMSE_skill.mean()) for t in V.E.TARGETS})


def promote():
    checks=[];ranked=[]
    for variant in VARIANTS[1:]:
        vg=[];qualifies=True
        for seed in SCREEN:
            r=next(r for r in RECORDS if r['Variant']==variant and r['Seed']==seed)
            base=next(r for r in RECORDS if r['Variant']=='Combined' and r['Seed']==seed)
            current,ref=scores(r,'validation'),scores(base,'validation')
            gains={k:current[k]-ref[k] for k in current}
            ok=all(gains[t]>0 for t in V.E.TARGETS[:3]) and gains[V.E.TARGETS[3]]>=0 and gains['Overall']>=0
            checks.append(dict(Variant=variant,Seed=seed,Split='validation',Gains=gains,Passed=bool(ok)))
            qualifies=qualifies and ok;vg.append(gains['Overall'])
        if qualifies:
            params=next(r['Parameters'] for r in RECORDS if r['Variant']==variant)
            ranked.append((min(vg),float(np.mean(vg)),-params,variant))
    selected=max(ranked)[3] if ranked else None
    validation_winner=selected
    if selected:
        for seed in SCREEN:
            r=next(r for r in RECORDS if r['Variant']==validation_winner and r['Seed']==seed)
            base=next(r for r in RECORDS if r['Variant']=='Combined' and r['Seed']==seed)
            current,ref=scores(r,'test'),scores(base,'test')
            gains={k:current[k]-ref[k] for k in current}
            ok=all(gains[t]>0 for t in V.E.TARGETS[:3]) and gains[V.E.TARGETS[3]]>=0 and gains['Overall']>=0
            checks.append(dict(Variant=validation_winner,Seed=seed,Split='development_test',Gains=gains,Passed=bool(ok)))
            if not ok:selected=None
    decision=dict(Checks=checks,Validation_winner=validation_winner,Selected_for_five_seed=selected,No_relaxation=True,No_Test_ranking=True)
    if (OUT/'promotion_decision.json').exists():assert read(OUT/'promotion_decision.json')==decision
    else:write('promotion_decision.json',decision)
    if selected:write('frozen_selection.json',dict(Variant=selected,Extra_seeds=EXTRA,Selection_source='predefined Validation rank plus historical development confirmation'))
    return selected


def audit_export(selected):
    relevant=[r for r in RECORDS if r['Seed'] in SCREEN or (selected and r['Variant'] in ['Combined',selected])]
    write('queue.json',dict(Status='final_audit',Results=len(relevant),Promoted=selected))
    ss,mu=V.scales();checks=[];summary=[];horizons=[]
    for r in relevant:
        cp=torch.load(r['Checkpoint'],map_location='cuda',weights_only=False)
        net=V.create('Lag_FreDF').eval() if r['Variant']=='Combined' else create(r['Variant']).eval()
        net.load_state_dict(cp['state_dict']);assert cp['Epoch']==r['Selected_epoch'] and cp['Identity']['Seed']==r['Seed']
        for split,name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
            np.testing.assert_array_equal(V.predict(net,V.RAW[split])*ss+mu,np.load(Path(r['Path'])/name))
        if not r['Reused']:
            log=pd.read_csv(Path(r['Path']).parent/'training_log.csv')
            assert log.Epoch.tolist()==list(range(1,r['Stop_epoch']+1))
            assert int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch'])==r['Selected_epoch']
            assert r['Stop_epoch']<=100 and (r['Stop_epoch']==100 or log.Patience_count.iloc[-1]==10)
        h=V.E.horizon_metrics(V.RAW['test'],np.load(Path(r['Path'])/'prediction.npy'))
        saved=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv')
        for c in ['MAE','RMSE','R2','RMSE_skill']:np.testing.assert_allclose(h[c],saved[c],rtol=1e-10,atol=1e-10)
        h['Variant'],h['Seed']=r['Variant'],r['Seed'];horizons.append(h)
        row={k:r[k] for k in ['Variant','Seed','Selected_epoch','Stop_epoch','Reused','Training_s','Timing_kind']}
        row.update(Parameters=sum(p.numel() for p in net.parameters()),Overall_skill=float(h.groupby('Target').RMSE_skill.mean().mean()),**{t:float(h[h.Target==t].RMSE_skill.mean()) for t in V.E.TARGETS})
        vs=scores(r,'validation');row['Validation_Overall_skill']=vs['Overall']
        for t in V.E.TARGETS:row['Validation_'+t]=vs[t]
        if hasattr(net,'target_logits'):row['Target_gates']=json.dumps(net.target_logits.sigmoid().detach().cpu().tolist())
        summary.append(row);checks.append(dict(Variant=r['Variant'],Seed=r['Seed'],Passed=True,Full_Val_Test_replay=True))
        del net,cp;gc.collect();torch.cuda.empty_cache()
    fingerprint_check()
    full=pd.concat(horizons,ignore_index=True);summary=pd.DataFrame(summary)
    csv('summary.csv',summary);csv('full_H1_H24.csv',full);csv('key_horizons.csv',full[full.Horizon.isin([1,3,6,12,24])])
    pair=[]
    for r in summary[summary.Variant!='Combined'].to_dict('records'):
        base=summary[(summary.Variant=='Combined')&(summary.Seed==r['Seed'])].iloc[0]
        pair.append(dict(Variant=r['Variant'],Seed=r['Seed'],**{k+'_gain_pp':100*(r[k]-base[k]) for k in ['Overall_skill',*V.E.TARGETS]}))
    csv('paired_gains.csv',pair)
    if selected:
        take=summary[summary.Variant.isin(['Combined',selected])]
        means=take.groupby('Variant')[['Overall_skill',*V.E.TARGETS,'Training_s']].agg(['mean','std','count'])
        means.columns=['_'.join(c) for c in means.columns];csv('five_seed_mean_std.csv',means.reset_index())
    write('audit.json',dict(Passed=True,Checks=checks,Full_horizon_rows=len(full),Key_rows=int(full.Horizon.isin([1,3,6,12,24]).sum()),Frozen_hashes_unchanged=True,Same_cohorts_truth_mask=True,All_selected_by_Val_MSE=True))
    display=summary[summary.Seed.isin(SCREEN)][['Variant','Seed','Selected_epoch','Stop_epoch','Parameters','Training_s','Overall_skill',*V.E.TARGETS]].copy()
    for c in ['Overall_skill',*V.E.TARGETS]:display[c]*=100
    report='# Combined24小时线性捷径：四组对照\n\n'
    report+='V2冻结；最多100轮、patience10、min_delta1e-5；严格最低Val MSE。新变体从头训练，原Combined原路径复用。\n\n'
    report+=display.to_markdown(index=False,floatfmt='.4f')+'\n\n'
    report+='晋级结果：'+(selected if selected else '无候选通过预设条件，未补额外seed')+'。详见promotion_decision.json。所有正负结果均保留。\n\n'
    report+='Training_s新变体为实际完整早停fit；Combined为旧200轮轨迹至早停轮的观测前缀，不伪称新测早停成本。参数含完整模型；线性路径不带第二backbone。\n\n'
    report+='Test是历史开发集；Val排名后仅对唯一候选作预声明开发确认，无Test调参/选epoch。两seed只能诊断，不代表五seed稳定或跨厂泛化。\n'
    (OUT/'实验报告.md').write_text(report,encoding='utf-8')
    write('training_analysis_complete.json',dict(Complete=True,Selected=selected,New_fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Audited_results=len(relevant)))
    write('queue.json',dict(Status='analysis_complete',Selected=selected,Results=len(relevant)))
    print('ANALYSIS COMPLETE',selected,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    setup()
    if args.preflight:preflight();return
    assert read(OUT/'preflight.json')['Passed']
    for seed in SCREEN:
        for variant in VARIANTS:fit(variant,seed);evaluate(variant,seed)
    write('screen_training_complete.json',dict(Complete=True,New_fits=6))
    selected=promote()
    if selected:
        for seed in EXTRA:fit(selected,seed);evaluate(selected,seed)
    audit_export(selected)


if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():write('failure.json',dict(Traceback=traceback.format_exc()))
        raise
