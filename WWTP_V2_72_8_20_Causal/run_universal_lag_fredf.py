"""Stage76: seven retained native backbones x four joint-target ablations.

All new seed42 fits use exactly200 epochs with no early stopping and a common
execution loop. Model-specific frozen lookbacks/optimizers remain unchanged.
Conditional paired seeds2/12/22/32 use one frozen effective variant per family.
"""
import argparse,copy,gc,hashlib,json,time,traceback,shutil
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
import run_fixed200_checkpoint_comparison as B
import full_innovation_models as M
import universal_backbone_adapters as A
from universal_lag_fredf import LagFeatureInteraction,masked_fredf

S=B.S;E=M.E;ROOT=E.ROOT;OUT=ROOT/'76_universal_lag_fredf'
VARIANTS=['Original','Lag','FreDF','Lag_FreDF'];EXTRA=[2,12,22,32]
CRITERIA=['best_val_mse','best_val_skill','epoch200']
REFS={};RAW=XS=YS=DENOM=None;FAMILY=None;CODE='';RECORDS=[]
read=B.read;sha=B.sha


def write(name,value):E.write_json(OUT/name,value)
def csv(path,frame):pd.DataFrame(frame).to_csv(path,index=False,encoding='utf-8-sig')
def create(variant,qa_state=None):
    ref=REFS[FAMILY]
    return A.UniversalForecast(FAMILY,ref['Config'],ref['Lookback'],XS,YS,variant in ['Lag','Lag_FreDF'],qa_state).cuda()
def weight(variant):return .3 if variant in ['FreDF','Lag_FreDF'] else 0.
def scales():return np.array([s.scale_[0] for s in YS]),np.array([s.mean_[0] for s in YS])


def activate(family):
    global FAMILY,RAW,XS,YS,DENOM
    FAMILY=family;ref=REFS[family];RAW,XS,YS=S.J.data(ref['Lookback'])
    p=Path(ref['Path'])
    np.testing.assert_array_equal(RAW['train']['anchor_pos'],np.load(p/'train_origins.npy'))
    np.testing.assert_array_equal(RAW['test']['anchor_pos'],np.load(p/'origins.npy'))
    np.testing.assert_array_equal(RAW['test']['y'],np.load(p/'truth.npy'));np.testing.assert_array_equal(RAW['test']['mask'],np.load(p/'mask.npy'))
    common=ROOT/'65_fixed200_checkpoint_comparison/runs/Native/best_val_skill'
    for split,prefix in [('validation','validation_'),('test','')]:
        b=RAW[split]
        for k,f in [('anchor_pos','origins'),('y','truth'),('mask','mask')]:np.testing.assert_array_equal(b[k],np.load(common/(prefix+f+'.npy')))
    va=RAW['validation']
    DENOM=np.stack([E.training.metrics_by_step(va['y'][:,:,j],np.repeat(va['x'][:,-1,E.INDEX[j],None],24,1),va['mask'][:,:,j]).RMSE.to_numpy() for j in range(4)],1)
    folder=OUT/'cohorts'/family;folder.mkdir(parents=True,exist_ok=True)
    for split,b in RAW.items():
        for name,arr in [('origins',b['anchor_pos']),('truth',b['y']),('mask',b['mask'])]:
            dest=folder/(split+'_'+name+'.npy')
            if dest.exists():np.testing.assert_array_equal(arr,np.load(dest))
            else:np.save(dest,arr)
    if (folder/'validation_persistence_rmse.npy').exists():np.testing.assert_array_equal(DENOM,np.load(folder/'validation_persistence_rmse.npy'))
    else:np.save(folder/'validation_persistence_rmse.npy',DENOM)


def predict(net,block):
    net.eval();out=[]
    with torch.no_grad():
        for first in range(0,len(block['x_scaled']),64):out.append(net(torch.from_numpy(block['x_scaled'][first:first+64]).cuda()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def val_metrics(pred):
    b=RAW['validation'];ss,mu=scales();mask=b['mask']
    error=np.where(mask,pred-b['y_scaled'],0.)
    per=np.square(error).sum((0,1))/mask.sum((0,1))
    raw=pred*ss+mu;error=np.where(mask,raw-b['y'],0.)
    skill=1-np.sqrt(np.square(error).sum(0)/mask.sum(0))/DENOM
    return float(per.sum()),float(skill.mean()),per,skill.mean(0)


def verify_manifest():
    m=read(OUT/'manifest.json')
    for section in ['Source_hashes','Reference_hashes']:
        for p,h in m[section].items():assert sha(p)==h,p


def setup():
    global REFS,CODE,RECORDS
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    retained=ROOT/'29_innovation_research/retained_models.json'
    REFS={r['Model']:r for r in read(retained)['Retained_models']}
    assert list(REFS)==['TimeEmb','DLinear_shared','PatchTST','CMamba','TimeMixer','ModernTCN','iTransformer']
    fingerprints=dict(read(ROOT/'32_budget_innovation/manifest.json')['Source_hashes'])
    for p,h in fingerprints.items():assert sha(p)==h,p
    for p in [Path(__file__).resolve(),ROOT/'universal_lag_fredf.py',ROOT/'universal_backbone_adapters.py',ROOT/'run_fixed200_checkpoint_comparison.py']:
        fingerprints[str(p)]=sha(p)
    source_snapshot=OUT/'source_snapshot';source_snapshot.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'universal_lag_fredf.py',ROOT/'universal_backbone_adapters.py']:
        if not (source_snapshot/p.name).exists():shutil.copy2(p,source_snapshot/p.name)
    references={str(retained):sha(retained)}
    for r in REFS.values():
        p=Path(r['Path'])
        for f in ['checkpoint.pt','config.json','training_log.csv','prediction.npy','truth.npy','mask.npy','origins.npy','train_origins.npy']:
            q=p/f
            if q.exists():references[str(q)]=sha(q)
    CODE=hashlib.sha256(json.dumps(fingerprints,sort_keys=True).encode()).hexdigest()
    plan=dict(Families=list(REFS),Variants=VARIANTS,Seed42_fits=28,Screen_seed=42,Fixed_epochs=200,Early_stopping=False,
        Configurations={f:dict(Lookback=r['Lookback'],Backbone=r['Config']) for f,r in REFS.items()},
        Training='four-target joint standardized masked MSE; FreDF variants add0.3 original complete-sequence complex-rFFT absolute loss',
        Native_preserved='original frozen family-specific lookback,width,depth,heads,normalization,readout,Adam lr/wd/batch; no new search',
        Lag='one generic static target/auxiliary/lag interaction with zero full-width projection; nominal hours[0,3,6,12]',
        Native_binding={'PatchTST':'encoder output before flatten head','CMamba':'encoder output before flatten head',
            'ModernTCN':'forward_feature output before native target heads','TimeMixer':'native encoded multiscale channel features before future mixing; shared adapter',
            'DLinear_shared':'native seasonal/trend scalar history features before their linear maps; shared adapter',
            'TimeEmb':'native time Linear hidden features and shared native Linear on internally masked lag views',
            'iTransformer':'native inverted Linear embedding and shared native Linear on internally masked lag views; native dropout once'},
        Alignment='native token grids use fixed linear interpolation for fractional offsets; global-token older views are internal zero-masked prefixes. No data filling edits or process-cause claims',
        Primary_checkpoint='best_val_skill using Validation Persistence; retain best_val_mse and epoch200 separately',
        Test='historically reused development set; never Test epoch selection',
        Promotion='per-family candidate primary checkpoint: Overall gain>=0.003 and all4 target mean skills>=own Original; freeze one max Overall variant, then fewer parameters then lexical tie',
        Five_seed='for each eligible family only: Original plus frozen selected variant, extra seeds[2,12,22,32]; all5 reported paired; do not expand others',
        Module_evidence='report full2x2 effects and conditional marginals; negative marginal is not an effective innovation',
        Execution='same CPU index DataLoader generator/shuffle with GPU resident input tensors and combined finite check; no AMP/scheduler/clip changes',
        Cost='full200 construction/optimizer/data transfer,Train+Validation,checkpoint/log/resume time; no hard timeout; Params and true inference recorded',
        Data='unchanged V2,11 monitoring variables,joint4,H24,72/8/20,Train scalers,genuine target mask',
        No_TimesNet=True,No_other_modules=True,No_probability=True)
    manifest=dict(Source_hashes=fingerprints,Reference_hashes=references,Code_hash=CODE,Plan=plan,Retained=REFS)
    for n,v in [('manifest.json',manifest),('plan.json',plan)]:
        if (OUT/n).exists():assert read(OUT/n)==v,'Frozen mismatch '+n
        else:write(n,v)
    before,_,splits=E.hourly();S.J.FULL_TRUTH=before[list(E.TARGETS)].to_numpy(np.float64)
    S.J.THRESHOLDS=S.J.V.fit_thresholds(S.J.FULL_TRUTH,splits['train']['end_pos_exclusive'])
    RECORDS=read(OUT/'results.json') if (OUT/'results.json').exists() else []


def train_epoch(net,opt,loader,gpu,frequency):
    net.train();sse=torch.zeros(4,device='cuda',dtype=torch.float64);counts=torch.zeros(4,device='cuda',dtype=torch.long)
    terms=torch.zeros(3,device='cuda',dtype=torch.float64);batches=0
    for (index,) in loader:
        index=index.cuda();x,y,mask=[v[index] for v in gpu];opt.zero_grad(set_to_none=True)
        pred=net(x);loss,t,f=masked_fredf(pred,y,mask,frequency);loss.backward()
        assert bool(torch.isfinite(torch.cat([loss.detach().reshape(1),*[p.grad.reshape(-1) for p in net.parameters() if p.grad is not None]])).all())
        opt.step();error=torch.where(mask,pred.detach()-y,0.)
        sse+=error.square().sum((0,1));counts+=mask.sum((0,1));terms+=torch.stack([loss.detach(),t.detach(),f.detach()]);batches+=1
    return float((sse/counts.clamp_min(1)).sum()),(terms/batches).cpu().tolist()


def preflight():
    checks=[]
    # Exact active-kernel equivalence to the old Combined, beyond zero init.
    from patchtst_research_models import StaticContextRouter,loss_terms
    from universal_lag_fredf import masked_fredf
    cfg=dict(lags=[0,1,2,4],temperature=1.,interaction_gain=1.,profile='ramp')
    old=StaticContextRouter(64,cfg).cuda();new=LagFeatureInteraction(64,11,E.INDEX).cuda()
    with torch.no_grad():
        old.bias.normal_();old.projection.weight.normal_();old.projection.bias.normal_()
        new.bias.copy_(old.bias);new.projection.load_state_dict(old.projection.state_dict())
        features=torch.randn(3,11,64,8,device='cuda')
        torch.testing.assert_close(old(features),new(features.transpose(2,3),3).transpose(2,3),rtol=0,atol=0)
    del old,new
    for family,ref in REFS.items():
        activate(family);idx=np.flatnonzero(RAW['train']['mask'].all((1,2)))[:8];assert len(idx)==8
        x,y,mask=[torch.from_numpy(RAW['train'][k][idx]).cuda() for k in ['x_scaled','y_scaled','mask']]
        x_copy=x.clone();mask=mask.clone();mask[0,0,0]=False
        E.seed_all(42);base=create('Original').eval()
        with torch.no_grad():expected=base(x)
        assert sum(p.numel() for p in base.parameters())==ref['Parameters']
        E.seed_all(42);lag=create('Lag').eval()
        with torch.no_grad():torch.testing.assert_close(lag(x),expected,rtol=0,atol=0)
        torch.testing.assert_close(x,x_copy,rtol=0,atol=0)
        opt=torch.optim.Adam(lag.parameters(),lr=ref['Config']['lr'],weight_decay=ref['Config'].get('weight_decay',0.))
        for _ in range(3):
            lag.train();opt.zero_grad(set_to_none=True);pred=lag(x)
            changed=torch.where(mask,y,torch.full_like(y,float('nan')))
            loss=masked_fredf(pred,y,mask,.3)[0]
            torch.testing.assert_close(loss,masked_fredf(pred,changed,mask,.3)[0],rtol=0,atol=0)
            legacy=loss_terms(SimpleNamespace(cfg={'frequency_lambda':.3,'fan_lambda':0}),pred,y,mask)[0]
            torch.testing.assert_close(loss,legacy,rtol=0,atol=0)
            loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in lag.parameters());opt.step()
        adapters=[m for m in lag.modules() if isinstance(m,LagFeatureInteraction)]
        assert adapters and all(a.projection.weight.grad is not None and bool(a.projection.weight.grad.abs().sum()>0) for a in adapters)
        assert all(a.bias.grad is not None and bool(a.bias.grad.abs().sum()>0) for a in adapters)
        lag.eval();clone=create('Lag').eval();clone.load_state_dict(lag.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(clone(x),lag(x),rtol=0,atol=0)
            batched=lag(x);single=torch.cat([lag(v[None]) for v in x]);batch_fp32_difference=float((batched-single).abs().max())
            if family=='iTransformer':
                # This family amplifies FP32 batch-shaped GEMM rounding. Prove
                # sample independence in FP64 instead of widening an FP32 gate.
                lag.double();xd=x.double()
                double_batch=lag(xd);double_single=torch.cat([lag(v[None]) for v in xd])
                torch.testing.assert_close(double_batch,double_single,rtol=1e-8,atol=1e-9)
                batch_fp64_difference=float((double_batch-double_single).abs().max());lag.float()
            else:
                torch.testing.assert_close(batched,single,rtol=2e-4,atol=6e-5);batch_fp64_difference=None
        cp=torch.load(Path(ref['Path'])/'checkpoint.pt',map_location='cpu',weights_only=False)
        qa=create('Original',cp['state_dict']).eval();ss,mu=scales()
        got=predict(qa,RAW['test'])*ss+mu;want=np.load(Path(ref['Path'])/'prediction.npy')
        np.testing.assert_allclose(got,want,rtol=5e-5,atol=5e-5)
        checks.append(dict(Family=family,Lookback=ref['Lookback'],Native_parameters=ref['Parameters'],Lag_parameters=sum(p.numel() for p in lag.parameters()),
            Added_parameters=sum(p.numel() for p in lag.parameters())-ref['Parameters'],Native_reference_replay_max_difference=float(np.max(np.abs(got-want))),
            Zero_initialization_exact=True,Active_lag_gradients=True,Checkpoint_rebuild_exact=True,True_mask_nan_invariance=True,
            Frequency_loss_matches_Combined=True,Same_Val_Test_cohorts=True,Batch_FP32_difference=batch_fp32_difference,
            Batch_FP64_difference=batch_fp64_difference,Fixed_evaluation_batch64=True,Windows={k:len(v['x']) for k,v in RAW.items()}))
        print('PREFLIGHT',family,'PASS',checks[-1],flush=True)
        del base,lag,clone,qa,opt,cp,x,y,mask;gc.collect();torch.cuda.empty_cache()
    write('preflight.json',dict(Passed=True,Checks=checks,Old_Combined_active_kernel_exact=True,Before_any_trial=True))


def fit(variant,seed):
    folder=OUT/'runs'/(FAMILY+'__'+variant+'__s'+str(seed));folder.mkdir(parents=True,exist_ok=True)
    if (folder/'training_complete.json').exists():return
    ref=REFS[FAMILY];cfg=ref['Config'];identity=dict(Family=FAMILY,Variant=variant,Seed=seed,Lookback=ref['Lookback'],Backbone=cfg,
        Code_hash=CODE,Epochs=200,Early_stopping=False,Frequency_lambda=weight(variant),Lag_hours=[0,3,6,12])
    if (folder/'config.json').exists():assert read(folder/'config.json')==identity
    else:E.write_json(folder/'config.json',identity)
    torch.cuda.synchronize();tic=time.perf_counter();E.seed_all(seed);net=create(variant)
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg.get('weight_decay',0.))
    torch.cuda.reset_peak_memory_stats()
    gpu=[torch.from_numpy(RAW['train'][k]).cuda() for k in ['x_scaled','y_scaled','mask']]
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.arange(len(RAW['train']['x_scaled']))),batch_size=cfg['batch_size'],shuffle=True,generator=generator)
    logs=[];first=1;prior=0.;bm=float('inf');bs=-float('inf');resumes=[];latest=folder/'latest_resume.pt'
    if latest.exists():
        cp=torch.load(latest,map_location='cpu',weights_only=False);assert cp['Identity']==identity
        net.load_state_dict(cp['state_dict']);opt.load_state_dict(cp['optimizer']);logs=cp['Logs'];first=cp['Epoch']+1;prior=cp['Elapsed_s'];bm=cp['Best_mse'];bs=cp['Best_skill'];resumes=cp['Resume_events']
        resumes.append(dict(After_epoch=cp['Epoch'],Reason='saved exact model/Adam/all RNG epoch-boundary resume'));B.restore_rng(cp['RNG'],generator);del cp
    else:assert not list(folder.glob('best*.pt')),'Partial run has no exact resume'
    print('START',FAMILY,variant,'seed',seed,'epoch',first,flush=True)
    for epoch in range(first,201):
        train_mse,terms=train_epoch(net,opt,loader,gpu,weight(variant))
        vp=predict(net,RAW['validation']);mse,skill,per,tsk=val_metrics(vp)
        # The two previously completed exact PatchTST configurations are
        # re-executed for a fair common-loop cost measurement. Preserve their
        # historical numerical trajectory as an additional regression gate.
        if FAMILY=='PatchTST' and seed==42 and variant in ['Original','Lag_FreDF']:
            previous=ROOT/'65_fixed200_checkpoint_comparison/runs'/('Native' if variant=='Original' else 'Combined')/'training_log.csv'
            historical=pd.read_csv(previous).iloc[epoch-1]
            np.testing.assert_allclose([mse,skill],[historical.Validation_masked_MSE,historical.Validation_mean_skill],rtol=1e-8,atol=1e-9)
        cp=dict(state_dict=net.state_dict(),Identity=identity,Epoch=epoch,Validation_MSE=mse,Validation_skill=skill)
        if mse<bm:bm=mse;B.atomic_save(dict(cp,Criterion='best_val_mse'),folder/'best_val_mse.pt')
        if skill>bs:bs=skill;B.atomic_save(dict(cp,Criterion='best_val_skill'),folder/'best_val_skill.pt')
        if epoch==200:B.atomic_save(dict(cp,Criterion='epoch200'),folder/'epoch200.pt')
        torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
        logs.append(dict(Epoch=epoch,Train_masked_MSE=train_mse,Mean_batch_loss=terms[0],Mean_batch_time_loss=terms[1],Mean_batch_frequency_loss=terms[2],
            Validation_masked_MSE=mse,Validation_mean_skill=skill,Elapsed_s=elapsed,
            **{'Validation_'+t+'_skill':float(tsk[j]) for j,t in enumerate(E.TARGETS)}))
        csv(folder/'training_log.csv',logs)
        B.atomic_save(dict(cp,optimizer=opt.state_dict(),Logs=logs,Best_mse=bm,Best_skill=bs,Elapsed_s=elapsed,RNG=B.rng_state(generator),Resume_events=resumes),latest)
        write('queue.json',dict(Status='training',Family=FAMILY,Variant=variant,Seed=seed,Epoch=epoch,Epochs=200,Early_stopping=False,
            Completed_fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Seed42_screen_fits=28,Validation_MSE=mse,Validation_skill=skill))
        if epoch%10==0:print(FAMILY,variant,'seed',seed,'E',epoch,'ValSkill',round(skill,6),'elapsed',round(elapsed,2),flush=True)
    torch.cuda.synchronize();elapsed=prior+time.perf_counter()-tic
    assert len(logs)==200 and [r['Epoch'] for r in logs]==list(range(1,201))
    E.write_json(folder/'training_complete.json',dict(Complete=True,Epochs=200,Early_stopping=False,Full_training_s=elapsed,Seconds_per_epoch=elapsed/200,
        Parameters=sum(p.numel() for p in net.parameters()),Added_parameters=sum(p.numel() for p in net.parameters())-ref['Parameters'],
        Peak_GPU_GB=torch.cuda.max_memory_allocated()/1024**3,Resume_events=resumes,From_scratch=True))
    print('FIT COMPLETE',FAMILY,variant,seed,elapsed,flush=True)
    del net,opt,loader,gpu;gc.collect();torch.cuda.empty_cache()


def evaluate(variant,seed):
    folder=OUT/'runs'/(FAMILY+'__'+variant+'__s'+str(seed));timing=read(folder/'training_complete.json');log=pd.read_csv(folder/'training_log.csv')
    net=create(variant).eval();ss,mu=scales()
    for criterion in CRITERIA:
        dest=folder/criterion;dest.mkdir(exist_ok=True)
        if (dest/'metrics.json').exists():
            r=read(dest/'metrics.json')
            if not any((v['Family'],v['Variant'],v['Seed'],v['Criterion'])==(FAMILY,variant,seed,criterion) for v in RECORDS):RECORDS.append(r)
            continue
        cp=torch.load(folder/(criterion+'.pt'),map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict'])
        epoch=int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch']) if criterion=='best_val_mse' else int(log.loc[log.Validation_mean_skill.idxmax(),'Epoch']) if criterion=='best_val_skill' else 200
        assert cp['Epoch']==epoch
        vp=predict(net,RAW['validation']);mse,skill,_,_=val_metrics(vp)
        np.testing.assert_allclose([mse,skill],[cp['Validation_MSE'],cp['Validation_skill']],rtol=1e-12,atol=1e-12)
        torch.cuda.synchronize();tic=time.perf_counter();pred=predict(net,RAW['test'])*ss+mu;torch.cuda.synchronize();infer=time.perf_counter()-tic
        h=E.horizon_metrics(RAW['test'],pred);assert len(h)==96;csv(dest/'horizon_metrics.csv',h)
        for f,a in [('prediction',pred),('validation_prediction',vp*ss+mu)]:np.save(dest/(f+'.npy'),a)
        r=dict(Family=FAMILY,Variant=variant,Seed=seed,Criterion=criterion,Epoch=epoch,Lookback=REFS[FAMILY]['Lookback'],Path=str(dest),Config=REFS[FAMILY]['Config'],
            Overall_skill=float(h.RMSE_skill.mean()),Target_skills={t:float(h[h.Target==t].RMSE_skill.mean()) for t in E.TARGETS},
            Short_skill=float(h[h.Horizon<=6].RMSE_skill.mean()),Long_skill=float(h[h.Horizon>=12].RMSE_skill.mean()),
            Wins_Persistence=int((h.RMSE_skill>0).sum()),Parameters=timing['Parameters'],Added_parameters=timing['Added_parameters'],
            Full_training_s=timing['Full_training_s'],Seconds_per_epoch=timing['Seconds_per_epoch'],Inference3171_s=infer,
            **S.J.event_metrics(RAW['test'],pred,dest))
        E.write_json(dest/'metrics.json',r);RECORDS.append(r);write('results.json',RECORDS)
        print('RESULT',FAMILY,variant,seed,criterion,'Overall',r['Overall_skill'],r['Target_skills'],flush=True)
    write('results.json',RECORDS);del net;gc.collect();torch.cuda.empty_cache()


def promotion():
    checks=[];selected={};marginals=[]
    for family in REFS:
        r={x['Variant']:x for x in RECORDS if x['Family']==family and x['Seed']==42 and x['Criterion']=='best_val_skill'}
        assert set(r)==set(VARIANTS);base=r['Original'];eligible=[]
        for variant in VARIANTS[1:]:
            gains={t:r[variant]['Target_skills'][t]-base['Target_skills'][t] for t in E.TARGETS}
            overall=r[variant]['Overall_skill']-base['Overall_skill'];passed=overall>=.003 and min(gains.values())>=0
            checks.append(dict(Family=family,Variant=variant,Overall_gain=overall,Target_gains=gains,Passed=passed))
            if passed:eligible.append(variant)
        for module,a,b in [('Lag','Original','Lag'),('Lag|FreDF','FreDF','Lag_FreDF'),('FreDF','Original','FreDF'),('FreDF|Lag','Lag','Lag_FreDF')]:
            marginals.append(dict(Family=family,Module=module,Overall_gain=r[b]['Overall_skill']-r[a]['Overall_skill'],Target_gains={t:r[b]['Target_skills'][t]-r[a]['Target_skills'][t] for t in E.TARGETS}))
        if eligible:selected[family]=sorted(eligible,key=lambda v:(-r[v]['Overall_skill'],r[v]['Parameters'],v))[0]
    decision=dict(Checks=checks,Selected=selected,No_posthoc_relaxation=True,Criterion='best_val_skill',Full_factorial_marginals=marginals)
    if (OUT/'promotion_decision.json').exists():assert read(OUT/'promotion_decision.json')==decision
    else:write('promotion_decision.json',decision)
    write('frozen_selection.json',dict(Selected=selected,Extra_seeds=EXTRA,Same_backbone_and_component_settings=True))
    return selected


def final_audit():
    frames=[];checks=[];summary=[]
    for family in REFS:
        activate(family);ss,mu=scales()
        for r in [v for v in RECORDS if v['Family']==family]:
            folder=Path(r['Path']);run=folder.parent;log=pd.read_csv(run/'training_log.csv');assert len(log)==200 and log.Epoch.tolist()==list(range(1,201))
            cp=torch.load(run/(r['Criterion']+'.pt'),map_location='cuda',weights_only=False);net=create(r['Variant']).eval();net.load_state_dict(cp['state_dict'])
            epoch=int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch']) if r['Criterion']=='best_val_mse' else int(log.loc[log.Validation_mean_skill.idxmax(),'Epoch']) if r['Criterion']=='best_val_skill' else 200
            assert cp['Epoch']==epoch==r['Epoch'] and cp['Identity']['Seed']==r['Seed']
            for split,prefix in [('validation','validation_'),('test','')]:np.testing.assert_array_equal(predict(net,RAW[split])*ss+mu,np.load(folder/(prefix+'prediction.npy')))
            h=E.horizon_metrics(RAW['test'],np.load(folder/'prediction.npy'));saved=pd.read_csv(folder/'horizon_metrics.csv')
            for col in ['MAE','RMSE','R2','RMSE_skill']:np.testing.assert_allclose(h[col],saved[col],rtol=1e-10,atol=1e-10)
            for col in ['Family','Variant','Seed','Criterion']:h[col]=r[col]
            frames.append(h);checks.append(dict(Family=family,Variant=r['Variant'],Seed=r['Seed'],Criterion=r['Criterion'],Passed=True,Full_replay=True))
            summary.append({**{k:r[k] for k in ['Family','Variant','Seed','Criterion','Epoch','Lookback','Overall_skill','Short_skill','Long_skill','Event_skill','Parameters','Added_parameters','Full_training_s','Seconds_per_epoch','Inference3171_s']},**r['Target_skills']})
            del net,cp;gc.collect();torch.cuda.empty_cache()
    full=pd.concat(frames,ignore_index=True);csv(OUT/'full_H1_H24.csv',full);csv(OUT/'key_horizons.csv',full[full.Horizon.isin([1,3,6,12,24])])
    df=pd.DataFrame(summary);csv(OUT/'summary.csv',df);primary=df[(df.Seed==42)&(df.Criterion=='best_val_skill')].sort_values('Overall_skill',ascending=False)
    csv(OUT/'seed42_ranking.csv',primary)
    selected=read(OUT/'promotion_decision.json')['Selected'];paired=[];averages=[]
    for family,variant in selected.items():
        for mode in ['Original',variant]:
            part=df[(df.Family==family)&(df.Variant==mode)&(df.Criterion=='best_val_skill')];assert len(part)==5
            for metric in ['Overall_skill',*E.TARGETS,'Short_skill','Long_skill','Event_skill','Full_training_s']:
                averages.append(dict(Family=family,Variant=mode,Metric=metric,Mean=part[metric].mean(),Std=part[metric].std(ddof=1)))
        a=df[(df.Family==family)&(df.Variant=='Original')&(df.Criterion=='best_val_skill')].set_index('Seed')
        b=df[(df.Family==family)&(df.Variant==variant)&(df.Criterion=='best_val_skill')].set_index('Seed')
        for metric in ['Overall_skill',*E.TARGETS,'Short_skill','Long_skill','Event_skill']:
            diff=b[metric]-a[metric];paired.append(dict(Family=family,Variant=variant,Metric=metric,Mean_gain=diff.mean(),Std_gain=diff.std(ddof=1),Wins=int((diff>0).sum()),Per_seed=diff.to_dict()))
    csv(OUT/'five_seed_mean_std.csv',averages);write('five_seed_paired_gains.json',paired)
    display=primary.copy()
    for k in ['Overall_skill',*E.TARGETS,'Short_skill','Long_skill','Event_skill']:display[k]*=100
    report='# 七模型通用滞后交互与FreDF四组消融\n\nV2冻结，11输入、四目标联合H24、各模型冻结Lookback与超参数，seed42全部固定200轮不早停。主checkpoint为最佳Validation平均skill（Validation Persistence），另保留最低MSE和epoch200。Test是开发筛选集，不能声称独立泛化。\n\n'+display.to_markdown(index=False)+'\n\n'
    report+='## 五seed晋级\n\n```json\n'+json.dumps(selected,ensure_ascii=False,indent=2)+'\n```\n\n'
    report+='通用算子在不同原生特征接口接入；全窗口token需要原时间投影的历史视图，不能当成与patch模型完全相同的接入位置。FreDF为已有方法。负边际收益不算有效创新，必须结合2×2消融解释。所有实际完整训练时间均含200轮与Validation/checkpoint/log，不以最佳epoch耗时代替。\n'
    (OUT/'实验报告.md').write_text(report,encoding='utf-8');plot_primary(full)
    verify_manifest();write('audit.json',dict(Passed=True,Checks=checks,Source_data_references_unchanged=True))
    write('analysis_complete.json',dict(Complete=True,Fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Checkpoints=len(RECORDS),Audit_passed=True,Requires_visual_review=True,Selected=selected))
    write('queue.json',dict(Status='analysis_complete',Completed_fits=len(list((OUT/'runs').glob('*/training_complete.json'))),Checkpoints=len(RECORDS),Selected=selected))


def plot_primary(full):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels=['COD','TN','TP','AN']
    for family in REFS:
        fig,axes=plt.subplots(1,4,figsize=(15,3.5),sharex=True)
        for j,t in enumerate(E.TARGETS):
            for variant in VARIANTS:
                h=full[(full.Family==family)&(full.Variant==variant)&(full.Seed==42)&(full.Criterion=='best_val_skill')&(full.Target==t)]
                axes[j].plot(h.Horizon,h.R2,label=variant)
            axes[j].set_title(family+' / '+labels[j]);axes[j].set_xlabel('Horizon(h)');axes[j].set_ylabel('R2');axes[j].grid(alpha=.2)
        axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/(family+'_R2.png'),dpi=150);plt.close(fig)


def main():
    import msvcrt
    p=argparse.ArgumentParser();p.add_argument('--preflight-only',action='store_true');args=p.parse_args();OUT.mkdir(exist_ok=True)
    with (OUT/'runner.lock').open('a+b') as lock:
        lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        setup()
        if not (OUT/'preflight.json').exists():preflight()
        else:assert read(OUT/'preflight.json')['Passed']
        if args.preflight_only:return
        for family in REFS:
            activate(family)
            for variant in VARIANTS:verify_manifest();fit(variant,42);evaluate(variant,42)
            write('family_screen_complete.json',dict(Family=family,All4_seed42_fits_complete=True))
        selected=promotion();print('SCREEN COMPLETE; selected',selected,flush=True)
        for family,variant in selected.items():
            activate(family)
            for seed in EXTRA:
                for mode in ['Original',variant]:verify_manifest();fit(mode,seed);evaluate(mode,seed)
        final_audit();print('ALL COMPLETE',flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write('failure.json',dict(Traceback=traceback.format_exc()));raise
