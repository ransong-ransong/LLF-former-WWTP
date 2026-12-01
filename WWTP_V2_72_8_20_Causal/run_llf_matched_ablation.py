"""Three leave-one-component-out LLF ablations; ten authorized new fits only."""
import gc
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
import run_combined_linear_sensitivity as A

S, V, ROOT = A.S, A.V, A.ROOT
OUT = ROOT / '87_llf_matched_ablation'
SEEDS = [2, 12, 22, 32, 42]
SPEC = {
    'wo_Lag': dict(Linear_weight_decay=1e-5, Frequency_lambda=.5, Max_lag_hours=12, Lag_hours=[0,3,6,12]),
    'wo_FreDF': dict(Linear_weight_decay=1e-5, Frequency_lambda=0., Max_lag_hours=12, Lag_hours=[0,3,6,12]),
}
PARAMS = {'LLF-former':84688, 'wo_Lag':80368, 'wo_FreDF':84688, 'wo_Linear':84088}
PAPER = Path(r'C:/Users/71863/Documents/Playground/LLF_former_manuscript_20261020')
REUSE = []


def write(name, obj):
    if name == 'queue.json':
        obj.update(Required_new_fits=10, Total_results=20)
    V.E.write_json(OUT / name, obj)


def create(key):
    if key == 'wo_Linear':
        return V.create('Lag_FreDF')
    net = S.create('Combined_Linear')
    if key == 'wo_Lag':
        head = net.combined.base.core.head
        assert len(head) == 2 and hasattr(head[0], 'interaction')
        net.combined.base.core.head = head[1]
        net.combined.lag_enabled = False
        assert not any('interaction' in n for n, _ in net.named_parameters())
    return net


def early_stop(log):
    best = reference = float('inf')
    selected = wait = stop = 0
    for row in log.iloc[:100].itertuples(index=False):
        value = float(row.Validation_masked_MSE)
        stop = int(row.Epoch)
        if value < best:
            best, selected = value, stop
        if value < reference - 1e-5:
            reference, wait = value, 0
        else:
            wait += 1
        if wait >= 10:
            break
    return selected, stop


def setup():
    global REUSE
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    V.OUT = A.OUT = OUT
    A.SPECS, A.create, A.write = SPEC, create, write
    V.REFS = {r['Model']:r for r in S.read(ROOT/'29_innovation_research/retained_models.json')['Retained_models']}
    old = S.read(ROOT/'82_combined_linear_sensitivity/manifest.json')
    sources = dict(old['Source_hashes'])
    sources[str(Path(__file__).resolve())] = S.sha(__file__)
    refs = {}
    selected = S.read(ROOT/'83_saved_combined_linear_comparison/selected_configuration.json')
    records = S.read(ROOT/'82_combined_linear_sensitivity/results.json')
    for c in selected['Checkpoints']:
        seed = c['Seed']
        r = next(r for r in records if r['Config_id']=='W1e-05_F0p5_L12' and r['Seed']==seed)
        assert r['Checkpoint'] == c['Checkpoint'] and S.sha(c['Checkpoint']) == c['Checkpoint_SHA256']
        REUSE.append(dict(r, Ablation='LLF-former', Reused=True))
    for seed in SEEDS:
        run = ROOT/'77_combined_ablation_sensitivity/runs'/f'PatchTST__Lambda_0p5__s{seed}'
        log = pd.read_csv(run/'training_log.csv')
        best, stop = early_stop(log)
        m = S.read(run/'best_val_mse/metrics.json')
        assert m['Epoch'] == best
        assert m['Component_config'] == dict(Lag=True,Frequency_lambda=.5,Lag_hours=[0,3,6,12],Temperature=1.)
        REUSE.append(dict(Ablation='wo_Linear',Seed=seed,Path=str(run/'best_val_mse'),Checkpoint=str(run/'best_val_mse.pt'),Selected_epoch=best,Stop_epoch=stop,Reused=True,Training_s=float(log.loc[log.Epoch==stop,'Elapsed_s'].iloc[0]),Timing_kind='observed fixed200 prefix through simulated early stop; not a new fit',Original_full200_s=S.read(run/'training_complete.json')['Full_training_s'],Parameters=84088))
    for r in REUSE:
        folder = Path(r['Path'])
        for p in [Path(r['Checkpoint']), folder.parent/'training_log.csv', folder.parent/'training_complete.json', *[folder/f for f in ['prediction.npy','validation_prediction.npy','horizon_metrics.csv']]]:
            refs[str(p)] = S.sha(p)
    for p in [ROOT/'83_saved_combined_linear_comparison/selected_configuration.json',ROOT/'29_innovation_research/retained_models.json',ROOT/'83_saved_combined_linear_comparison/full_H1_H24.csv']:
        refs[str(p)] = S.sha(p)
    plan = dict(Models=['LLF-former','wo_Lag','wo_FreDF','wo_Linear'],Seeds=SEEDS,New_fits=10,Reused_fits=10,
        Schedule=[dict(Config_id=k,Seed=s) for s in [42,32,2,12,22] for k in SPEC],Specifications=SPEC,
        Removal=dict(wo_Lag='remove native-feature lag adapter, keep PatchTST, linear path and frequency lambda.5',wo_FreDF='same full architecture, frequency lambda0, keep Lag and linear path',wo_Linear='reuse lag-enabled PatchTST lambda.5; no linear path'),
        Parameters=PARAMS,Main_weight_decay=1e-4,Linear_weight_decay=1e-5,Frequency_lambda=.5,Lag_hours=[0,3,6,12],Temperature=1.,
        Max_epochs=100,Patience=10,Min_delta=1e-5,Checkpoint='strict minimum Validation masked MSE; earliest tie; min_delta controls patience only',
        Training='unchanged stage82 fit/evaluate/optimizer and stage76 train_epoch/predict/val_metrics; Adam lr.002 batch128; exact model/Adam/Python/Numpy/Torch/CUDA/Loader RNG resume; no AMP/scheduler',
        Data='frozen V2; 11 monitoring inputs, four joint targets; L24 H24; 72/8/20; Train12330 Val1187 Test3171; true masks and Train scalers unchanged',
        Statistics='within-seed equal-horizon mean per band, then all5 seed mean and sampleSD ddof1; nRMSE=RMSE/Train target SD, dimensionless',
        No_Test_selection=True,No_retuning=True,No_extra_seeds=True,No_time_cutoff=True,Single_GPU_queue=True,
        Test_role='historical development set; final LLF parameters previously Test-selected, not independent generalization')
    code = hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    manifest = dict(Source_hashes=sources,Reference_hashes=refs,Code_hash=code,Plan=plan)
    for name, obj in [('plan.json',plan),('manifest.json',manifest),('reuse_map.json',REUSE)]:
        if (OUT/name).exists():
            assert S.read(OUT/name)==obj, 'Frozen mismatch '+name
        else:
            write(name,obj)
    A.CODE = code
    A.verify()
    snap = OUT/'source_snapshot'; snap.mkdir(exist_ok=True)
    if not (snap/Path(__file__).name).exists():
        shutil.copy2(__file__,snap/Path(__file__).name)
    A.RECORDS = S.read(OUT/'results.json') if (OUT/'results.json').exists() else []
    V.activate('PatchTST')
    assert {k:len(v['x']) for k,v in V.RAW.items()}==dict(train=12330,validation=1187,test=3171)
    write('results.json',A.RECORDS)


def replay(r):
    key = r.get('Ablation',r.get('Config_id'))
    net = create(key).eval()
    cp = torch.load(r['Checkpoint'],map_location='cuda',weights_only=False)
    assert cp['Epoch']==r['Selected_epoch'] and cp['Identity']['Seed']==r['Seed']
    net.load_state_dict(cp['state_dict'])
    assert sum(p.numel() for p in net.parameters())==PARAMS[key]
    ss, mu = V.scales()
    for split, name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
        got = V.predict(net,V.RAW[split])*ss+mu
        np.testing.assert_array_equal(got,np.load(Path(r['Path'])/name))
    del net, cp
    gc.collect(); torch.cuda.empty_cache()


def preflight():
    for r in REUSE:
        replay(r)
    idx = np.flatnonzero(V.RAW['train']['mask'].all((1,2)))[:8]
    x,y,mask = [torch.from_numpy(V.RAW['train'][k][idx]).cuda() for k in ['x_scaled','y_scaled','mask']]
    checks=[]
    for key in SPEC:
        V.E.seed_all(42); net=create(key).eval(); initial=x.clone()
        V.E.seed_all(42); base=V.create('Original' if key=='wo_Lag' else 'Lag_FreDF').eval()
        torch.testing.assert_close(net(x),base(x),rtol=0,atol=0)
        assert sum(p.numel() for p in net.parameters())==PARAMS[key]
        take=mask.clone();take[0,0,0]=False; pred=net(x);freq=SPEC[key]['Frequency_lambda']
        a=A.masked_fredf(pred,y,take,freq)[0]
        b=A.masked_fredf(pred,torch.where(take,y,torch.full_like(y,float('nan'))),take,freq)[0]
        torch.testing.assert_close(a,b,rtol=0,atol=0);a.backward()
        assert bool(net.temporal.weight.grad.abs().sum()>0)
        assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in net.parameters())
        if key=='wo_FreDF':
            assert bool(net.combined.base.core.head[0].interaction.projection.weight.grad.abs().sum()>0)
        torch.testing.assert_close(x,initial,rtol=0,atol=0)
        opt=A.optimizer(net,key)
        for group in opt.param_groups:
            for p in group['params']:
                linear=any(p is q for q in net.temporal.parameters())
                assert group['weight_decay']==(1e-5 if linear else 1e-4)
        checks.append(dict(Ablation=key,Passed=True,Parameters=PARAMS[key],Zero_correction_exact=True,Mask_NaN_invariance=True,Active_gradients=True))
        del net,base,opt
    # The unchanged training path must reproduce the selected full-model first epoch.
    V.E.seed_all(42);net=create('LLF-former')
    opt=A.optimizer(net,'wo_Lag') # identical .0001 main/.00001 linear groups
    generator=torch.Generator().manual_seed(42)
    loader=DataLoader(TensorDataset(torch.arange(len(V.RAW['train']['x_scaled']))),batch_size=128,shuffle=True,generator=generator)
    gpu=[torch.from_numpy(V.RAW['train'][k]).cuda() for k in ['x_scaled','y_scaled','mask']]
    tm,terms=V.train_epoch(net,opt,loader,gpu,.5)
    vm,vs,_,_=V.val_metrics(V.predict(net,V.RAW['validation']))
    ref=next(r for r in REUSE if r['Ablation']=='LLF-former' and r['Seed']==42)
    old=pd.read_csv(Path(ref['Path']).parent/'training_log.csv').iloc[0]
    cols=['Train_masked_MSE','Mean_batch_loss','Mean_batch_time_loss','Mean_batch_frequency_loss','Validation_masked_MSE','Validation_mean_skill']
    np.testing.assert_allclose([tm,*terms,vm,vs],old[cols].to_numpy(float),rtol=1e-9,atol=1e-10)
    del net,opt,loader,gpu
    gc.collect();torch.cuda.empty_cache();A.verify()
    write('preflight.json',dict(Passed=True,Checks=checks,All10_reused_Val_Test_bitwise_replay=True,Selected_full_epoch1_reproduced=True,Common_cohorts_truth_masks=True))
    A.LOG.info('PREFLIGHT PASS: reuse10 exact Val/Test; both removals; full epoch1 reproduced')


def audit_export():
    assert {(r['Config_id'],r['Seed']) for r in A.RECORDS}=={(k,s) for k in SPEC for s in SEEDS}
    records=[*REUSE,*[dict(r,Ablation=r['Config_id']) for r in A.RECORDS]]
    write('queue.json',dict(Status='final_audit',Results=len(records)))
    frames=[]; checks=[]
    for r in records:
        replay(r)
        log=pd.read_csv(Path(r['Path']).parent/'training_log.csv')
        best,stop=early_stop(log)
        assert (best,stop)==(r['Selected_epoch'],r['Stop_epoch'])
        h=V.E.horizon_metrics(V.RAW['test'],np.load(Path(r['Path'])/'prediction.npy'))
        old=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv')
        for c in ['R2','MAE','RMSE']:
            np.testing.assert_allclose(h[c],old[c],rtol=1e-10,atol=1e-10)
        h['Model'],h['Seed']=r['Ablation'],r['Seed']
        scales={t:float(V.YS[i].scale_[0]) for i,t in enumerate(V.E.TARGETS)}
        h['Train_scale']=h.Target.map(scales)
        h['nRMSE']=h.RMSE/h.Train_scale
        frames.append(h)
        checks.append(dict(Model=r['Ablation'],Seed=r['Seed'],Selected_epoch=best,Stop_epoch=stop,Passed=True,Val_Test_bitwise_replay=True))
    full=pd.concat(frames,ignore_index=True)
    assert len(full)==1920
    assert full.groupby(['Target','Horizon']).N.nunique().eq(1).all()
    full.to_csv(OUT/'full_H1_H24.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(records).to_csv(OUT/'runtime_and_sources.csv',index=False,encoding='utf-8-sig')
    A.verify()
    write('audit.json',dict(Passed=True,Checks=checks,Source_data_reference_hashes_unchanged=True,Same_cohort_truth_mask=True,Full_horizon_rows=len(full),N_RMSE_normalization='Train standard deviation; dimensionless'))
    write('analysis_complete.json',dict(Complete=True,New_fits=10,Reused_fits=10,Audited_results=20))
    write('queue.json',dict(Status='analysis_complete',Results=20))


def main():
    OUT.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(OUT/'training.log',encoding='utf-8')])
    setup()
    if not (OUT/'preflight.json').exists():preflight()
    assert S.read(OUT/'preflight.json')['Passed']
    if not (OUT/'analysis_complete.json').exists():
        for seed in [42,32,2,12,22]:
            for key in SPEC:
                A.verify();A.fit(key,seed);A.evaluate(key,seed)
        audit_export()
    subprocess.run([sys.executable,str(PAPER/'build_matched_ablation.py')],check=True)
    write('completion.json',dict(Complete=True,New_fits=10,Reused_fits=10,Table_and_figure_exported=True))


if __name__=='__main__':
    try:main()
    except BaseException:
        OUT.mkdir(exist_ok=True)
        (OUT/'failure.json').write_text(json.dumps(dict(Traceback=traceback.format_exc()),ensure_ascii=False,indent=2),encoding='utf-8')
        raise
