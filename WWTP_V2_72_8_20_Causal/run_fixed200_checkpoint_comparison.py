"""Four frozen models, one seed42 trajectory each, exactly 200 epochs.

No early stopping/tuning. Compare minimum Val MSE, maximum macro Val skill
(Val Persistence denominators), and epoch200. Existing architectures/losses,
Adam, CPU loader, masks, scalers and cohorts are preserved.
"""
import copy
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
from torch.utils.data import DataLoader,TensorDataset
import run_tlh_experiments as S
import patchtst_research_models as C
import prior_conditioned_patchtst as G

ROOT=S.ROOT;OUT=ROOT/'65_fixed200_checkpoint_comparison';SPECS={};CODE=None;RECORDS=[]
CRITERIA=['best_val_mse','best_val_skill','epoch200'];EPOCHS=200

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(n,o):S.J.write(OUT/n,o)
def sha(p):return S.E.training.sha256(Path(p))
def scales():return np.array([s.scale_[0] for s in S.YS]),np.array([s.mean_[0] for s in S.YS])
def create(name):
    c=copy.deepcopy(SPECS[name]['Config'])
    if name=='TLH111':return S.model(c)
    cls=G.GeneralPatchModel if name=='HorizonGate' else C.PatchResearchModel
    return cls('PatchTST',c,24,S.XS,S.YS).cuda()
def loss_for(name,net,pred,y,mask):
    return S.BASE_LOSS(pred,y,mask) if name=='TLH111' else C.training_loss(pred,y,mask)
def atomic_save(obj,path):
    temp=Path(str(path)+'.tmp');torch.save(obj,temp);os.replace(temp,path)
def rng_state(generator):
    return dict(Python=random.getstate(),Numpy=np.random.get_state(),Torch=torch.get_rng_state(),
                CUDA=torch.cuda.get_rng_state_all(),Loader=generator.get_state())
def restore_rng(d,generator):
    random.setstate(d['Python']);np.random.set_state(d['Numpy']);torch.set_rng_state(d['Torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in d['CUDA']]);generator.set_state(d['Loader'].cpu())

def validation_metrics(pred):
    va=S.RAW['validation'];ss,mu=scales();mask=va['mask'];count=mask.sum(0)
    assert (count>0).all()
    e=np.where(mask,pred-va['y_scaled'],0.)
    per_target=np.square(e).sum((0,1))/mask.sum((0,1));mse=float(per_target.sum())
    raw=pred*ss+mu;error=np.where(mask,raw-va['y'],0.)
    rmse=np.sqrt(np.square(error).sum(0)/count)
    reference=np.load(OUT/'validation_persistence_rmse.npy')
    skill=1-rmse/reference
    assert skill.shape==(24,4) and np.isfinite(skill).all()
    return mse,float(skill.mean()),per_target,skill.mean(0)

def setup():
    global SPECS,CODE
    tic=time.perf_counter();S.setup();OUT.mkdir(exist_ok=True)
    refs=read(ROOT/'34_patchtst_fredf_confirmation/results.json')
    SPECS={label:next(r for r in refs if r['Case']==label and r['Seed']==42) for label in ['Native','Combined']}
    SPECS['HorizonGate']=next(r for r in read(ROOT/'52_horizon_gate_five_seed/results.json') if r['Seed']==42)
    SPECS['TLH111']=read(ROOT/'54_tlh_experiments/selected_full111.json')
    gate=SPECS['HorizonGate'];assert gate['Parameters']==94160 and gate['Config']['variant']=='HorizonControl_FreDF'
    requested=[.17125,.10418,.13011,.05114,.39955]
    np.testing.assert_allclose([gate['Overall_skill'],*gate['Target_skills'].values()],requested,atol=5.1e-6,rtol=0)
    sources={}
    for file in ['61_original_tlh_five_seed/manifest.json','52_horizon_gate_five_seed/manifest.json','34_patchtst_fredf_confirmation/manifest.json']:
        for p,h in read(ROOT/file)['Source_hashes'].items():
            assert sha(p)==h,p
            if p in sources:assert sources[p]==h,p
            sources[p]=h
    sources[str(Path(__file__).resolve())]=sha(__file__)
    # Include named official block snapshots loaded by the model adapters.
    for p in (ROOT/'33_patchtst_research/sources').rglob('*.py'):sources[str(p)]=sha(p)
    CODE=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()
    files=['config.json','checkpoint.pt','training_log.csv','prediction.npy','validation_prediction.npy','truth.npy','mask.npy','origins.npy',
           'train_origins.npy','validation_truth.npy','validation_mask.npy','validation_origins.npy','horizon_metrics.csv']
    reused={str(Path(r['Path'])/f):sha(Path(r['Path'])/f) for r in SPECS.values() for f in files}
    manifest=dict(Source_hashes=sources,Data_hashes=S.E.fingerprint(),Reused_artifact_hashes=reused,Code_hash=CODE,Specifications=SPECS,
        Seed=42,Epochs=EPOCHS,Early_stopping=False,Optimizer='unchanged Adam fixed lr/wd/batch, no new scheduler/AMP/clipping',
        Training_losses={'Native':'original masked MSE','Combined':'original masked MSE + 0.3 FreDF',
                         'HorizonGate':'original masked MSE + 0.3 FreDF','TLH111':'original masked MSE'},
        Validation_MSE='original four target masked standardized MSE sum',
        Validation_skill='mean of 4x24 (1-raw Val RMSE / raw Val Persistence RMSE), genuine masks identical',
        Criteria=CRITERIA,Metric_ties='strict improvement, earliest tied epoch',Data='frozen V2 11 inputs joint4 L24 H24 72/8/20 Train scalers',
        Cohorts={s:len(b['x']) for s,b in S.RAW.items()},Test_role='only evaluate selected checkpoints after training; historically reused development set',
        Timer='model+optimizer+loader construction, all200 epochs, Validation, all checkpoints including resume snapshots and logs; common setup/inference separately',
        New_fits=4,New_seeds=[42],No_tuning=True,No_new_model_modules=True,No_probability=True,No_time_limit_stopping=True)
    plan=dict(Models=list(SPECS),Seed=42,Fixed_epochs=200,Early_stopping=False,Checkpoint_criteria=CRITERIA,
        Checkpoint_skill_denominator='Validation Persistence, not Train Persistence of historical protocol B',
        Validation_every_epoch=True,Test_every_epoch=False,No_posthoc_checkpoint_selection=True,
        Outputs=['full H1-H24 MAE/RMSE/R2/skill','key H1/3/6/12/24','per-target and Overall skill','complete fit and inference timing',
                 'three checkpoint epochs and Val values','same data/mask/cohort and checkpoint replay audits','normal/change evaluation'],
        Resume='epoch-boundary optimizer/model/Python/Numpy/Torch/CUDA/loader RNG snapshots; never silently restart a partial fit',
        No_extra_seeds=True,No_extra_configs=True,No_mutation_of_old_sources=True)
    for name,obj in [('manifest.json',manifest),('plan.json',plan)]:
        if (OUT/name).exists():assert read(OUT/name)==obj,'Frozen manifest/plan mismatch: '+name
        else:write(name,obj)
    snap=OUT/'source_snapshot';snap.mkdir(exist_ok=True)
    for p in sources:
        q=Path(p)
        if q.parent==ROOT and not (snap/q.name).exists():shutil.copy2(q,snap/q.name)
    # Use exactly the existing evaluation reducer/dtype, rather than the
    # historical protocol-B train_reference float64 accumulator. They can differ
    # slightly when raw truths are float32; checkpoint and report must agree.
    va=S.RAW['validation']
    val_reference=np.stack([S.E.training.metrics_by_step(va['y'][:,:,j],
        np.repeat(va['x'][:,-1,S.E.INDEX[j],None],24,axis=1),va['mask'][:,:,j]).RMSE.to_numpy()
        for j in range(4)],axis=1)
    if (OUT/'validation_persistence_rmse.npy').exists():np.testing.assert_array_equal(val_reference,np.load(OUT/'validation_persistence_rmse.npy'))
    else:np.save(OUT/'validation_persistence_rmse.npy',val_reference)
    write('validation_denominator_audit.json',dict(Source='Validation raw truth and last input observation, genuine target mask',
        Shape=list(val_reference.shape),Minimum=float(val_reference.min()),Positive_finite=bool(np.isfinite(val_reference).all() and (val_reference>0).all()),
        Train_scalers_unchanged=True,No_Test_information=True))
    RECORDS[:]=read(OUT/'results.json') if (OUT/'results.json').exists() else []
    if not (OUT/'shared_setup.json').exists():write('shared_setup.json',dict(Seconds=time.perf_counter()-tic))

def preflight():
    checks=[];ss,mu=scales();va=S.RAW['validation'];tr=S.RAW['train']
    x,y,m=[torch.from_numpy(tr[k][:8]).cuda() for k in ['x_scaled','y_scaled','mask']]
    for name,ref in SPECS.items():
        S.E.seed_all(42);net=create(name).eval();params=sum(p.numel() for p in net.parameters());assert params==ref['Parameters']
        cp=torch.load(Path(ref['Path'])/'checkpoint.pt',map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict']);diffs={}
        for split,prefix in [('train','train_'),('validation','validation_'),('test','')]:
            b=S.RAW[split];p=Path(ref['Path']);np.testing.assert_array_equal(b['anchor_pos'],np.load(p/(prefix+'origins.npy')))
            if split=='train':continue
            np.testing.assert_array_equal(b['mask'],np.load(p/(prefix+'mask.npy')));np.testing.assert_array_equal(b['y'],np.load(p/(prefix+'truth.npy')))
            pred=S.J.predict(net,b);np.testing.assert_array_equal(pred*ss+mu,np.load(p/(prefix+'prediction.npy')))
            diffs[split]=float(np.max(np.abs(pred*ss+mu-np.load(p/(prefix+'prediction.npy')))))
            if split=='validation':
                mse,skill,_,_=validation_metrics(pred);hh=S.E.horizon_metrics(va,pred*ss+mu)
                np.testing.assert_allclose(skill,hh.RMSE_skill.mean(),rtol=1e-12,atol=1e-12)
                old_mse,_,_=S.J.objective(va,pred,ss,S.J.train_reference(tr),'A');assert mse==old_mse
        # Check existing loss mask contract, including declared complete-sequence FFT.
        net.train();yp=net(x);changed=torch.where(m,y,1e8)
        a=loss_for(name,net,yp,y,m);b=loss_for(name,net,yp,changed,m)
        torch.testing.assert_close(a,b,rtol=0,atol=0);a.backward()
        assert torch.isfinite(a) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        checks.append(dict(Model=name,Parameters=params,Replay=diffs,Passed=True,Original_loss_mask_invariance=True,Validation_skill_matches_metrics=True))
        del net,cp;C.CURRENT=None;gc.collect();torch.cuda.empty_cache()
    write('preflight.json',dict(Passed=True,Checks=checks,Original_checkpoints_only_for_QA=True,All_new_fits_from_scratch=True))
    print('PREFLIGHT PASSED',flush=True)

def train(name):
    folder=OUT/'runs'/name;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'training_complete.json').exists():
        assert read(folder/'training_complete.json')['Epochs']==200;return
    ref=SPECS[name];cfg=copy.deepcopy(ref['Config']);latest=folder/'latest_resume.pt'
    info=dict(Model=name,Seed=42,Config=cfg,Code_hash=CODE,Epochs=200,Early_stopping=False)
    if (folder/'config.json').exists():assert read(folder/'config.json')==info
    else:write(str(folder.relative_to(OUT)/'config.json'),info)
    torch.cuda.synchronize();start=time.perf_counter();S.E.seed_all(42);net=create(name)
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    generator=torch.Generator().manual_seed(42);tr=S.RAW['train']
    loader=DataLoader(TensorDataset(*[torch.from_numpy(tr[k]) for k in ['x_scaled','y_scaled','mask']]),
        batch_size=cfg['batch_size'],shuffle=True,generator=generator)
    logs=[];best_mse=float('inf');best_skill=-float('inf');first_epoch=1;prior_elapsed=0.;resumes=[]
    if latest.exists():
        cp=torch.load(latest,map_location='cpu',weights_only=False);assert cp['Identity']==info
        net.load_state_dict(cp['state_dict']);opt.load_state_dict(cp['optimizer']);logs=cp['Logs']
        best_mse=cp['Best_mse'];best_skill=cp['Best_skill'];first_epoch=cp['Epoch']+1;prior_elapsed=cp['Elapsed_s']
        resumes=cp['Resume_events'];resumes.append(dict(After_epoch=cp['Epoch'],Reason='process restart; exact saved RNG/optimizer restored'))
        restore_rng(cp['RNG'],generator);del cp
    else:assert not list(folder.glob('best_*.pt')),'Partial fit has no resume state; manual recovery required'
    prefix=pd.read_csv(Path(ref['Path'])/'training_log.csv');prefix_diffs=[]
    if (folder/'prefix_reproduction.json').exists():prefix_diffs=read(folder/'prefix_reproduction.json')['Checks']
    print('START',name,'epoch',first_epoch,'to200',flush=True)
    for epoch in range(first_epoch,201):
        net.train();sse=np.zeros(4);count=np.zeros(4);net.loss_stats=[]
        for bx,by,bm in loader:
            bx,by,bm=bx.cuda(),by.cuda(),bm.cuda();opt.zero_grad(set_to_none=True)
            yp=net(bx);loss=loss_for(name,net,yp,by,bm);assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            if cfg.get('clip_norm') is not None:torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_norm'])
            opt.step();sse+=torch.where(bm,yp.detach()-by,0.).square().sum((0,1)).cpu().numpy();count+=bm.sum((0,1)).cpu().numpy()
        vp=S.J.predict(net,S.RAW['validation']);mse,skill,per,task_skill=validation_metrics(vp)
        checkpoint=dict(state_dict=net.state_dict(),Identity=info,Epoch=epoch,Validation_MSE=mse,Validation_skill=skill)
        if mse<best_mse:
            best_mse=mse;atomic_save(dict(checkpoint,Criterion='best_val_mse'),folder/'best_val_mse.pt')
        if skill>best_skill:
            best_skill=skill;atomic_save(dict(checkpoint,Criterion='best_val_skill'),folder/'best_val_skill.pt')
        if epoch==200:atomic_save(dict(checkpoint,Criterion='epoch200'),folder/'epoch200.pt')
        row=dict(Epoch=epoch,Train_masked_MSE=float((sse/count).sum()),Validation_masked_MSE=mse,
            Validation_mean_skill=skill,Best_Validation_MSE=best_mse,Best_Validation_skill=best_skill,
            **{'Validation_'+t+'_MSE':float(per[j]) for j,t in enumerate(S.E.TARGETS)},
            **{'Validation_'+t+'_skill':float(task_skill[j]) for j,t in enumerate(S.E.TARGETS)})
        if net.loss_stats:
            aux=np.array(net.loss_stats);row.update(Mean_batch_total_loss=float(aux[:,3].mean()),
                Mean_batch_time_loss=float(aux[:,0].mean()),Mean_batch_frequency_loss=float(aux[:,1].mean()))
        # Same initial seed, loader and update sequence must reproduce historical prefix.
        if epoch<=len(prefix):
            old=float(prefix.loc[prefix.Epoch==epoch,'Validation_masked_MSE'].iloc[0]);delta=abs(mse-old)
            assert delta<=max(1e-9,abs(old)*1e-8),f'Historical trajectory changed: {name} epoch{epoch} delta{delta}'
            prefix_diffs.append(dict(Epoch=epoch,Absolute_validation_MSE_difference=delta))
            write(str(folder.relative_to(OUT)/'prefix_reproduction.json'),dict(Passed=True,Checks=prefix_diffs))
        torch.cuda.synchronize();elapsed=prior_elapsed+time.perf_counter()-start;row['Elapsed_s']=elapsed;logs.append(row)
        pd.DataFrame(logs).to_csv(folder/'training_log.csv',index=False,encoding='utf-8-sig')
        write('queue.json',dict(Status='training',Current=name,Epoch=epoch,Total_epochs=200,Completed_models=len(list((OUT/'runs').glob('*/training_complete.json'))),
            Validation_MSE=mse,Validation_skill=skill,Early_stopping=False))
        atomic_save(dict(state_dict=net.state_dict(),optimizer=opt.state_dict(),Identity=info,Epoch=epoch,
            Best_mse=best_mse,Best_skill=best_skill,Logs=logs,Elapsed_s=elapsed,RNG=rng_state(generator),Resume_events=resumes),latest)
        print(name,'E',epoch,'ValMSE',round(mse,7),'ValSkill',round(skill,7),'elapsed',round(elapsed,2),flush=True)
    torch.cuda.synchronize();elapsed=prior_elapsed+time.perf_counter()-start
    assert len(logs)==200 and list(pd.DataFrame(logs).Epoch)==list(range(1,201))
    write(str(folder.relative_to(OUT)/'training_complete.json'),dict(Complete=True,Epochs=200,Training_time_s=elapsed,
        Seconds_per_epoch=elapsed/200,Parameters=sum(p.numel() for p in net.parameters()),Resume_events=resumes,
        Historical_prefix_epochs=len(prefix_diffs),Historical_prefix_max_difference=max([x['Absolute_validation_MSE_difference'] for x in prefix_diffs] or [0.])))
    del net,opt,loader;C.CURRENT=None;gc.collect();torch.cuda.empty_cache();print('TRAINING COMPLETE',name,elapsed,flush=True)

def evaluate(name):
    folder=OUT/'runs'/name;timing=read(folder/'training_complete.json');ss,mu=scales();te=S.RAW['test'];va=S.RAW['validation']
    net=create(name).eval();log=pd.read_csv(folder/'training_log.csv')
    for criterion in CRITERIA:
        dest=folder/criterion;dest.mkdir(exist_ok=True)
        if (dest/'metrics.json').exists():
            r=read(dest/'metrics.json')
            if not any(v['Model']==name and v['Criterion']==criterion for v in RECORDS):RECORDS.append(r)
            continue
        cp=torch.load(folder/(criterion+'.pt'),map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict'])
        expected=int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch']) if criterion=='best_val_mse' else int(log.loc[log.Validation_mean_skill.idxmax(),'Epoch']) if criterion=='best_val_skill' else 200
        assert cp['Epoch']==expected
        vp=S.J.predict(net,va);mse,skill,_,_=validation_metrics(vp)
        np.testing.assert_allclose([mse,skill],[cp['Validation_MSE'],cp['Validation_skill']],rtol=1e-12,atol=1e-12)
        torch.cuda.synchronize();tic=time.perf_counter();pred=S.J.predict(net,te)*ss+mu;torch.cuda.synchronize();infer=time.perf_counter()-tic
        h=S.E.horizon_metrics(te,pred);assert len(h)==96;h.to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
        for f,a in [('prediction',pred),('truth',te['y']),('mask',te['mask']),('origins',te['anchor_pos']),('train_origins',S.RAW['train']['anchor_pos']),
            ('validation_prediction',vp*ss+mu),('validation_truth',va['y']),('validation_mask',va['mask']),('validation_origins',va['anchor_pos'])]:np.save(dest/(f+'.npy'),a)
        r=dict(Model=name,Criterion=criterion,Seed=42,Selected_epoch=cp['Epoch'],Validation_MSE=mse,Validation_skill=skill,
            Path=str(dest),Config=SPECS[name]['Config'],Parameters=timing['Parameters'],Training_time_s=timing['Training_time_s'],
            Seconds_per_epoch=timing['Seconds_per_epoch'],Inference_time_s=infer,Overall_skill=float(h.RMSE_skill.mean()),
            Target_skills={t:float(h[h.Target==t].RMSE_skill.mean()) for t in S.E.TARGETS},
            Wins_Persistence=int((h.RMSE_skill>0).sum()),Minimum_horizon_skill=float(h.RMSE_skill.min()),
            Short_skill=float(h[h.Horizon<=6].RMSE_skill.mean()),Long_skill=float(h[h.Horizon>=12].RMSE_skill.mean()),
            **S.J.event_metrics(te,pred,dest))
        write(str(dest.relative_to(OUT)/'metrics.json'),r);RECORDS.append(r);write('results.json',RECORDS)
        print('EVALUATED',name,criterion,'epoch',r['Selected_epoch'],'Overall',r['Overall_skill'],r['Target_skills'],flush=True)
    del net;C.CURRENT=None;gc.collect();torch.cuda.empty_cache()

def finish():
    assert len(RECORDS)==12;ss,mu=scales();checks=[];frames=[];events=[];targets=[]
    for name in SPECS:
        timing=read(OUT/'runs'/name/'training_complete.json');log=pd.read_csv(OUT/'runs'/name/'training_log.csv')
        assert len(log)==200 and timing['Epochs']==200
        net=create(name).eval()
        for r in [v for v in RECORDS if v['Model']==name]:
            p=Path(r['Path']);cp=torch.load(OUT/'runs'/name/(r['Criterion']+'.pt'),map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict'])
            for split,prefix in [('train','train_'),('validation','validation_'),('test','')]:
                b=S.RAW[split];np.testing.assert_array_equal(b['anchor_pos'],np.load(p/(prefix+'origins.npy')))
                if split=='train':continue
                np.testing.assert_array_equal(b['y'],np.load(p/(prefix+'truth.npy')));np.testing.assert_array_equal(b['mask'],np.load(p/(prefix+'mask.npy')))
                yp=S.J.predict(net,b)*ss+mu;np.testing.assert_array_equal(yp,np.load(p/(prefix+'prediction.npy')))
            actual=S.E.horizon_metrics(S.RAW['test'],np.load(p/'prediction.npy'));saved=pd.read_csv(p/'horizon_metrics.csv')
            for k in ['MAE','RMSE','R2','RMSE_skill']:np.testing.assert_allclose(actual[k],saved[k],rtol=1e-10,atol=1e-10)
            h=saved.copy();h.insert(0,'Model',name);h.insert(1,'Criterion',r['Criterion']);h.insert(2,'Selected_epoch',r['Selected_epoch']);frames.append(h)
            e=pd.read_csv(p/'event_horizon_metrics.csv');e.insert(0,'Model',name);e.insert(1,'Criterion',r['Criterion']);events.append(e)
            for t in S.E.TARGETS:
                z=h[h.Target==t];targets.append(dict(Model=name,Criterion=r['Criterion'],Target=t,
                    Mean_skill=float(z.RMSE_skill.mean()),Mean_R2=float(z.R2.mean()),Mean_RMSE=float(z.RMSE.mean()),Mean_MAE=float(z.MAE.mean()),
                    Wins_Persistence=int((z.RMSE_skill>0).sum()),Minimum_skill=float(z.RMSE_skill.min())))
            checks.append(dict(Model=name,Criterion=r['Criterion'],Passed=True,Replay_max_difference=0.,Metrics96=True,Same_cohorts=True))
        del net;C.CURRENT=None;gc.collect();torch.cuda.empty_cache()
    full=pd.concat(frames,ignore_index=True);full.to_csv(OUT/'full_H1_H24_metrics.csv',index=False,encoding='utf-8-sig')
    key=full[full.Horizon.isin([1,3,6,12,24])];assert len(key)==240;key.to_csv(OUT/'key_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(targets).to_csv(OUT/'target_checkpoint_summary.csv',index=False,encoding='utf-8-sig')
    pd.concat(events,ignore_index=True).to_csv(OUT/'normal_change_metrics.csv',index=False,encoding='utf-8-sig')
    summary=pd.DataFrame([dict(Model=r['Model'],Criterion=r['Criterion'],Selected_epoch=r['Selected_epoch'],Validation_MSE=r['Validation_MSE'],
        Validation_skill=r['Validation_skill'],Overall_skill=r['Overall_skill'],**r['Target_skills'],Training_time_s=r['Training_time_s'],
        Seconds_per_epoch=r['Seconds_per_epoch'],Parameters=r['Parameters'],Inference_time_s=r['Inference_time_s'],Event_skill=r['Event_skill']) for r in RECORDS])
    summary.to_csv(OUT/'checkpoint_comparison.csv',index=False,encoding='utf-8-sig')
    differences=[]
    for name in SPECS:
        base=summary[(summary.Model==name)&(summary.Criterion=='best_val_mse')].iloc[0]
        for criterion in ['best_val_skill','epoch200']:
            r=summary[(summary.Model==name)&(summary.Criterion==criterion)].iloc[0]
            differences.append(dict(Model=name,Criterion=criterion,Overall_gain_pp=100*(r.Overall_skill-base.Overall_skill),
                **{t:100*(r[t]-base[t]) for t in S.E.TARGETS}))
    pd.DataFrame(differences).to_csv(OUT/'gains_vs_best_val_mse.csv',index=False,encoding='utf-8-sig')
    historical=[]
    for name,ref in SPECS.items():
        for r in [v for v in RECORDS if v['Model']==name]:
            historical.append(dict(Model=name,Criterion=r['Criterion'],Old_best_epoch=ref['Best_epoch'],New_selected_epoch=r['Selected_epoch'],
                Old_skill=ref['Overall_skill'],New_skill=r['Overall_skill'],Gain_pp=100*(r['Overall_skill']-ref['Overall_skill']),
                **{t:100*(r['Target_skills'][t]-ref['Target_skills'][t]) for t in S.E.TARGETS}))
    pd.DataFrame(historical).to_csv(OUT/'comparison_with_historical_early_stop.csv',index=False,encoding='utf-8-sig')
    manifest=read(OUT/'manifest.json')
    for section in ['Source_hashes','Data_hashes','Reused_artifact_hashes']:
        for p,h in manifest[section].items():assert sha(p)==h,p
    write('audit.json',dict(Passed=True,Checks=checks,All_four_fixed200=True,All12_checkpoints_replayed=True,
        Source_data_old_artifacts_unchanged=True,Validation_denominators_from_Validation=True,No_early_stopping=True))
    shown=summary.copy()
    for k in ['Validation_skill','Overall_skill',*S.E.TARGETS,'Event_skill']:shown[k]*=100
    text='# 固定200轮：checkpoint选择机制受控比较\n\n## Material Passport\n\n2026-10-18。四个冻结模型各一条seed42训练轨迹，完整200轮、不早停、不调参，不是三种准则各训练一次。保留V2、11输入、联合四目标、L24/H24、72/8/20、真实target mask、Train scaler以及各模型原loss。Test为历史开发集，仅在训练结束后评价预设checkpoint。\n\n'
    text+='## 汇总（skill以百分数表示）\n\n'+shown.to_markdown(index=False,floatfmt='.5f')+'\n\n'
    text+='## 相对同一训练轨迹最佳Validation MSE（百分点）\n\n'+pd.DataFrame(differences).to_markdown(index=False,floatfmt='.5f')+'\n\n'
    text+='Val skill的分母是Validation Persistence，按真实mask分别计算96项RMSE后等权平均，与历史协议B的Train分母不同。MSE使用原四目标标准化masked MSE之和。两准则均全局选择同一个checkpoint，不拼接任务各自最优轮次。\n\n'
    text+='完整训练时间在同模型三个checkpoint行中重复展示，因为它们来自同一fit，不能加总三次。计时含构建、optimizer、全部训练/Validation、best/epoch200/resume快照、日志，不以150秒硬截断；公共数据准备和推理单列。\n\n'
    text+='Combined和时距门控保留masked MSE+0.3 FreDF；原版和TLH111保留masked MSE。无新scheduler、loss或模块。所有历史checkpoint仅用于预检，不作warm-start。历史前缀轨迹与原训练日志逐epoch核验。\n\n'
    text+='## 重要时距\n\n'
    for t in S.E.TARGETS:
        text+='### '+t+'\n\n'+key[key.Target==t][['Model','Criterion','Horizon','MAE','RMSE','R2','RMSE_skill']].to_markdown(index=False,floatfmt='.5f')+'\n\n'
    text+='单seed不能证明稳定提升；没有补其他seed，没有用Test重新选择epoch，也不能据此宣称跨厂泛化。\n'
    (OUT/'实验报告.md').write_text(text,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    for criterion in CRITERIA:
        fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
        for ax,t in zip(axes.flat,S.E.TARGETS):
            for name in SPECS:
                z=full[(full.Model==name)&(full.Criterion==criterion)&(full.Target==t)];ax.plot(z.Horizon,z.R2,label=name)
            ax.set_title(t);ax.set_xlabel('预测时距(h)');ax.set_ylabel('R²');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.suptitle(criterion);fig.tight_layout();fig.savefig(OUT/(criterion+'_R2.png'),dpi=150);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(12,13))
    for i,name in enumerate(SPECS):
        log=pd.read_csv(OUT/'runs'/name/'training_log.csv')
        axes[i,0].plot(log.Epoch,log.Validation_masked_MSE);axes[i,0].set_title(name+' Validation MSE')
        axes[i,1].plot(log.Epoch,log.Validation_mean_skill*100);axes[i,1].set_title(name+' Validation平均skill (%)')
        for ax in axes[i]:ax.set_xlabel('Epoch');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'200轮验证曲线.png',dpi=150);plt.close(fig)
    write('completion.json',dict(Complete=True,Training_fits=4,Epochs_per_fit=200,Seed=42,Checkpoints=12,Horizon_metric_rows=len(full),
        Key_horizon_rows=len(key),Audit_passed=True,No_additional_seeds=True,Requires_visual_review=True))
    write('queue.json',dict(Status='complete',Training_fits=4,Checkpoints=12,Audited=True))
    print('ALL FOUR FIXED200 COMPLETE',flush=True)

def main():
    setup()
    if not (OUT/'preflight.json').exists():preflight()
    for name in SPECS:train(name);evaluate(name)
    finish()

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);write('failure.json',dict(Traceback=traceback.format_exc()));raise
