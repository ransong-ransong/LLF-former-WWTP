"""Bounded seven-family repair, tuning, balanced-checkpoint and paired-seed queue."""
import copy,gc,hashlib,json,sys,time,subprocess
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
import repaired_innovation_models as R
import repaired_event_evaluation as V

E=R.E;T=R.M.T;ROOT=E.ROOT;OUT=ROOT/'31_repaired_innovation'
REFS=json.loads((ROOT/'29_innovation_research/retained_models.json').read_text(encoding='utf-8'))['Retained_models']
MODEL_FILES=[ROOT/n for n in ('repaired_innovation_models.py','repaired_event_evaluation.py','run_repaired_innovation.py')]
HASH=hashlib.sha256(''.join(E.training.sha256(p) for p in MODEL_FILES).encode()).hexdigest()
RECORDS=[];PHASE='preflight'


def write(path,obj):E.write_json(path,obj)


def config(ref,variant='Repaired'):
    b=copy.deepcopy(ref['Config'])
    return dict(backbone=b,variant=variant,lr=b['lr'],weight_decay=b.get('weight_decay',0.),
                batch_size=b['batch_size'],module_dropout=.1,initialization='zero',clip_norm=None)


def data(length):
    E.LOOKBACK=length;T.joint_data.cache_clear();return T.joint_data()


def identity(family,cfg,length,protocol,seed):
    info=dict(Family=family,Config=cfg,Lookback=length,Protocol=protocol,Seed=seed,Code_hash=HASH)
    rid=hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:12]
    return family+'_'+cfg['variant']+'_'+protocol+'_s'+str(seed)+'_'+rid,info


def predict(net,b):
    net.eval();out=[]
    with torch.no_grad():
        for k in range(0,len(b['x_scaled']),64):out.append(net(torch.from_numpy(b['x_scaled'][k:k+64]).cuda()).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def train_reference(b):
    p=np.repeat(b['x'][:,-1,E.INDEX][:,None,:],24,axis=1)
    err=p-b['y'];m=b['mask'];rmse=np.sqrt(np.where(m,err,0.).astype(np.float64).__pow__(2).sum(0)/m.sum(0))
    assert np.isfinite(rmse).all() and (rmse>0).all(),'Nonpositive Train persistence denominator; stop for review'
    return rmse


def objective(b,pred,scales,reference,protocol):
    err=np.where(b['mask'],pred-b['y_scaled'],0.);mse=(err*err).sum((0,1))/b['mask'].sum((0,1))
    per_h=(err*err).sum(0)/b['mask'].sum(0)
    balanced=float((np.sqrt(per_h)*scales/reference).mean())
    return float(mse.sum()),balanced,mse


def event_metrics(b,pred,folder):
    frame,jumps,extremes=V.score_events(b,pred,FULL_TRUTH,THRESHOLDS,E.TARGETS,E.INDEX)
    frame.to_csv(folder/'event_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    write(folder/'jump_metrics.json',jumps);write(folder/'peak_trough_metrics.json',extremes)
    return dict(Event_skill=V.macro_skill(frame,'change_segment'),Before_onset_skill=V.macro_skill(frame,'before_onset'),
                After_onset_skill=V.macro_skill(frame,'after_onset'))


def register(record):
    if not any(x['Model']==record['Model'] for x in RECORDS):RECORDS.append(record)
    write(OUT/'results.json',RECORDS)
    pd.DataFrame([{k:v for k,v in x.items() if k not in ('Config','Target_skills')} for x in RECORDS]).to_csv(OUT/'progress.csv',index=False,encoding='utf-8-sig')


def trial(family,cfg,length,protocol='A',seed=42):
    name,info=identity(family,cfg,length,protocol,seed);dest=OUT/'runs'/name;dest.mkdir(parents=True,exist_ok=True)
    raw,xs,ys=data(length);b=raw['test'];scales=np.array([s.scale_[0] for s in ys]);means=np.array([s.mean_[0] for s in ys])
    ref=next(x for x in REFS if x['Model']==family)
    for field,key in [('origins','anchor_pos'),('truth','y'),('mask','mask')]:np.testing.assert_array_equal(b[key],np.load(Path(ref['Path'])/(field+'.npy')))
    # A documented TimeMixer-only module wiring correction does not invalidate
    # completed runs of unchanged families. Keep their original config/provenance.
    migration=OUT/'source_migration.json'
    if migration.exists() and family!='TimeMixer':
        history=json.loads(migration.read_text(encoding='utf-8'))
        for old in RECORDS:
            if old['Family']==family and old['Config']==cfg and old['Lookback']==length and old['Protocol']==protocol and old['Seed']==seed and old['Stage']!='reference':
                saved=json.loads((Path(old['Path'])/'config.json').read_text(encoding='utf-8'))
                if saved['Code_hash']==history['Previous_code_hash']:
                    return old
    if (dest/'metrics.json').exists():
        saved=json.loads((dest/'config.json').read_text(encoding='utf-8'));assert saved==info
        m=json.loads((dest/'metrics.json').read_text(encoding='utf-8'));register(m);return m
    write(OUT/'queue.json',dict(Status='running',Stage=PHASE,Completed_runs=len(RECORDS),Current=name,Epoch=0))
    E.seed_all(seed);torch.set_num_threads(4);net=R.RepairedModel(family,cfg,length,xs,ys).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    tr,va=raw['train'],raw['validation'];reference=train_reference(tr)
    fields=[torch.from_numpy(tr[k]) for k in ('x_scaled','y_scaled','mask')]
    loader=DataLoader(TensorDataset(*fields),batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed))
    write(dest/'config.json',info);np.save(dest/'train_reference_rmse.npy',reference)
    best=stop_ref=float('inf');best_epoch=wait=0;logs=[];tic=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,101):
        net.train();sse=np.zeros(4);count=np.zeros(4);max_grad=0.
        for bx,by,bm in loader:
            bx,by,bm=bx.cuda(),by.cuda(),bm.cuda();opt.zero_grad(set_to_none=True)
            yp=net(bx);loss=E.masked_loss(yp,by,bm);assert torch.isfinite(loss)
            loss.backward()
            if cfg['clip_norm'] is not None:
                norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_norm']);assert torch.isfinite(norm)
                max_grad=max(max_grad,float(norm))
            else:
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
            opt.step();sse+=torch.where(bm,yp.detach()-by,torch.zeros_like(yp)).square().sum((0,1)).cpu().numpy();count+=bm.sum((0,1)).cpu().numpy()
        vp=predict(net,va);vmse,vbalanced,per=objective(va,vp,scales,reference,protocol)
        selected=vmse if protocol=='A' else vbalanced
        assert np.isfinite(selected)
        if selected<best:
            best=selected;best_epoch=epoch
            torch.save(dict(state_dict=net.state_dict(),Config=info,Best_epoch=epoch,Selection_score=best),dest/'checkpoint.pt')
        if selected<stop_ref-1e-5:stop_ref=selected;wait=0
        else:wait+=1
        row=dict(Epoch=epoch,Train_masked_MSE=float((sse/count).sum()),Validation_masked_MSE=vmse,
                 Validation_balanced_RMSE=vbalanced,Selection_score=selected,Best_epoch=best_epoch,Patience_count=wait,
                 Elapsed_s=time.perf_counter()-tic,Maximum_preclip_gradient_norm=max_grad,
                 **{'Validation_'+t+'_MSE':float(per[j]) for j,t in enumerate(E.TARGETS)})
        logs.append(row);pd.DataFrame(logs).to_csv(dest/'training_log.csv',index=False,encoding='utf-8-sig')
        write(OUT/'queue.json',dict(Status='running',Stage=PHASE,Completed_runs=len(RECORDS),Current=name,Epoch=epoch,Best_epoch=best_epoch))
        print(name,'E',epoch,'train',round(row['Train_masked_MSE'],6),'val',round(selected,6),'best',best_epoch,'wait',wait,flush=True)
        if wait>=10:break
    fit=time.perf_counter()-tic
    cp=torch.load(dest/'checkpoint.pt',map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict']);del cp
    vp=predict(net,va);torch.cuda.synchronize();t0=time.perf_counter();yp=predict(net,b);torch.cuda.synchronize();infer=time.perf_counter()-t0
    pred=yp*scales+means;assert pred.shape==(3171,24,4) and np.isfinite(pred).all()
    h=E.horizon_metrics(b,pred);h.to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
    for f,v in [('prediction',pred),('truth',b['y']),('mask',b['mask']),('origins',b['anchor_pos']),('train_origins',tr['anchor_pos']),('validation_prediction',vp*scales+means),('validation_truth',va['y']),('validation_mask',va['mask']),('validation_origins',va['anchor_pos'])]:np.save(dest/(f+'.npy'),v)
    score={t:float(h[h.Target==t].RMSE_skill.mean()) for t in E.TARGETS}
    m=dict(Model=name,Family=family,Variant=cfg['variant'],Protocol=protocol,Seed=seed,Config=cfg,Lookback=length,
        Path=str(dest),Stage=PHASE,Overall_skill=float(np.mean(list(score.values()))),Target_skills=score,
        Short_skill=float(h[h.Horizon<=6].RMSE_skill.mean()),Long_skill=float(h[h.Horizon>=12].RMSE_skill.mean()),
        Parameters=sum(p.numel() for p in net.parameters()),Training_time_s=fit,Inference_time_s=infer,
        Actual_epochs=epoch,Best_epoch=best_epoch,Stop_reason='early_stopping' if wait>=10 else 'max_epoch_100',
        Training_cost_class='preferred_under_5min' if fit<=300 else 'over_5min',Peak_GPU_GB=torch.cuda.max_memory_allocated()/1024**3,
        Wins_Persistence=int((h.RMSE_skill>0).sum()),**event_metrics(b,pred,dest))
    write(dest/'metrics.json',m);register(m);print('DONE',name,'skill',m['Overall_skill'],'event',m['Event_skill'],'fit',fit,flush=True)
    del net,opt,fields,loader;gc.collect();torch.cuda.empty_cache();return m


def reuse(ref):
    raw,_,_=data(ref['Lookback']);folder=OUT/'references'/ref['Model'];folder.mkdir(parents=True,exist_ok=True)
    m=dict(ref,Model=ref['Model']+'_Baseline_A',Family=ref['Model'],Variant='Baseline',Protocol='A',Stage='reference',Seed=42)
    m.update(event_metrics(raw['test'],np.load(Path(ref['Path'])/'prediction.npy'),folder));register(m);return m


def candidates(ref,variant):
    b=config(ref,variant)
    yield ('initial',None,[None])
    yield ('lr','lr',[ref['Config']['lr']*.25,ref['Config']['lr']*.5])
    yield ('dropout','module_dropout',[.2,.3])
    yield ('decay','weight_decay',[.0001,.001])
    yield ('initialization','initialization',['small'])
    yield ('clip','clip_norm',[1.])
    yield ('lr_refine','lr',[ref['Config']['lr']*.75])
    yield ('dropout_refine','module_dropout',[.05,.15])


def choose(records,base):
    # Preserve both global accuracy and observed-change performance when possible.
    eligible=[x for x in records if x['Event_skill']>=base['Event_skill']-.01
              and min(x['Target_skills'][t]-base['Target_skills'][t] for t in E.TARGETS)>=-.01]
    group=eligible or records
    affordable=[x for x in group if x['Training_time_s']<=300]
    return max(affordable or group,key=lambda x:x['Overall_skill'])


def promote(x,base):
    return x['Overall_skill']-base['Overall_skill']>=.003 and x['Event_skill']>base['Event_skill'] and x['Training_time_s']<=300 and min(x['Target_skills'][t]-base['Target_skills'][t] for t in E.TARGETS)>=-.01


def preflight():
    OUT.mkdir(parents=True,exist_ok=True);checks=[];torch.set_num_threads(2)
    for ref in REFS:
        raw,xs,ys=data(ref['Lookback']);x=torch.from_numpy(raw['train']['x_scaled'][:2]);saved=x.clone()
        variants=['Local','Lag'] if ref['Model']=='iTransformer' else ['Repaired']
        for variant in variants:
            cfg=config(ref,variant);E.seed_all(42);base=R.M.Native(ref['Model'],ref['Config'],ref['Lookback'],xs,ys);base.eval()
            with torch.no_grad():expected=base(x)
            E.seed_all(42);net=R.RepairedModel(ref['Model'],cfg,ref['Lookback'],xs,ys);net.eval()
            with torch.no_grad():yp=net(x)
            torch.testing.assert_close(yp,expected,rtol=1e-5,atol=1e-6);torch.testing.assert_close(x,saved)
            opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
            for _ in range(2):
                opt.zero_grad();loss=E.masked_loss(net(x),torch.from_numpy(raw['train']['y_scaled'][:2]),torch.from_numpy(raw['train']['mask'][:2]));loss.backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters());opt.step()
            with torch.no_grad():
                net.eval();torch.testing.assert_close(net(x),torch.cat([net(x[i:i+1]) for i in range(2)]),rtol=3e-5,atol=3e-5)
            checks.append(dict(Family=ref['Model'],Variant=variant,Identity_initialization=True,Two_masked_steps=True,Evaluation_batch_independent=True,Parameters=sum(p.numel() for p in net.parameters())))
            print('PREFLIGHT',ref['Model'],variant,'PASS',flush=True);del net,base,opt;gc.collect()
    fingerprints=E.fingerprint()
    for p in MODEL_FILES+[ROOT/'full_innovation_models.py',ROOT/'run_multi_target_tuning.py',ROOT/'run_additional_joint_tuning.py']:fingerprints[str(p)]=E.training.sha256(p)
    write(OUT/'manifest.json',dict(Source_hashes=fingerprints,Code_hash=HASH,References=REFS))
    write(OUT/'preflight.json',dict(Passed=True,Checks=checks))
    write(OUT/'plan.json',dict(Models=[r['Model'] for r in REFS],Measured_inputs=11,Joint_targets=4,Pred_len=24,
        Frozen_data=True,Max_epochs=100,Patience=10,Seed42_screen=True,Train_loss='original masked MSE',
        Protocol_A='Validation minimum masked MSE',Protocol_B='Validation mean 96 RMSEs normalized by Train Persistence RMSE',
        Stage1='eight repair singles, no search',Stage2='at most 12 configs per family, including initial trial',
        Stage3='only positive singles combine; at most two families search up to two feasible adjacent lookbacks',
        Stage4='seven native baselines and seven selected structures retrain under protocol B',
        Stage5='up to two qualifying families, paired native/repaired seeds43-46',
        Five_seed_gate='Overall gain >=0.3pp, positive event gain, each target gain >=-1pp, fit <=300s',
        Training_time='prefer final fits <=5min; do not silently cancel a family',Test_role='development selection, never checkpoint selection',
        Events='Train P95 absolute first difference plus robust-scale floor; six hours after onset; not quality-anomaly labels'))


def run():
    global PHASE
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['Code_hash']==HASH
    for p,h in manifest['Source_hashes'].items():assert E.training.sha256(Path(p))==h,p
    if (OUT/'results.json').exists():RECORDS.extend(json.loads((OUT/'results.json').read_text(encoding='utf-8')))
    PHASE='repair_single';bases={r['Model']:reuse(r) for r in REFS};selections={}
    for ref in REFS:
        variants=['Local','Lag'] if ref['Model']=='iTransformer' else ['Repaired']
        singles=[trial(ref['Model'],config(ref,v),ref['Lookback']) for v in variants]
        selections[ref['Model']]=choose(singles,bases[ref['Model']])
    PHASE='bounded_training_search'
    for ref in REFS:
        family=ref['Model'];best=selections[family];seen=set();tested=[]
        for stage,key,values in candidates(ref,best['Variant']):
            for value in values:
                cfg=copy.deepcopy(best['Config'])
                if key is not None:cfg[key]=value
                signature=json.dumps(cfg,sort_keys=True)
                if signature in seen:continue
                seen.add(signature);tested.append(trial(family,cfg,ref['Lookback']));best=choose(tested,bases[family])
                if len(tested)>=12:break
            if len(tested)>=12:break
        selections[family]=best
    # A second iTransformer module is tested only if its repaired single has evidence.
    PHASE='conditional_combination'
    it=[x for x in RECORDS if x['Family']=='iTransformer' and x['Protocol']=='A' and x['Stage']=='repair_single']
    if len({x['Variant'] for x in it if promote(x,bases['iTransformer'])})==2:
        best=selections['iTransformer'];cfg=copy.deepcopy(best['Config']);cfg['variant']='Combined'
        combined=trial('iTransformer',cfg,best['Lookback']);selections['iTransformer']=choose([best,combined],bases['iTransformer'])
    PHASE='conditional_lookback'
    worthy=sorted([x for f,x in selections.items() if promote(x,bases[f])],key=lambda x:x['Overall_skill'],reverse=True)[:2]
    catalog=[12,24,36,48,72,84,96]
    for x in worthy:
        i=catalog.index(x['Lookback']);lengths=catalog[max(0,i-1):i]+catalog[i+1:i+2]
        tested=[x]
        for length in lengths:
            feasible=T.cohort_checks(length)
            write(OUT/('lookback_'+x['Family']+'_'+str(length)+'.json'),feasible)
            if any(z['Invalid_windows'] for z in feasible.values()):continue
            tested.append(trial(x['Family'],copy.deepcopy(x['Config']),length))
        selections[x['Family']]=choose(tested,bases[x['Family']])
    write(OUT/'selected_protocol_A.json',selections)
    PHASE='balanced_protocol_B';b_pairs={};b_struct={}
    for ref in REFS:
        family=ref['Model'];chosen=selections[family]
        # Same lookback/specification/optimizer as the repaired candidate, module disabled.
        bc=copy.deepcopy(chosen['Config']);bc['variant']='Baseline'
        b_pairs[family]=trial(family,bc,chosen['Lookback'],'B')
        b_struct[family]=trial(family,copy.deepcopy(chosen['Config']),chosen['Lookback'],'B')
        # Keep the frozen optimized-lookback native reference under the new protocol as well.
        frozen=config(ref,'Baseline')
        trial(family,frozen,ref['Lookback'],'B')
    write(OUT/'selected_protocol_B.json',dict(Baselines=b_pairs,Structures=b_struct))
    PHASE='paired_five_seed'
    chosen=sorted([x for f,x in b_struct.items() if promote(x,b_pairs[f])],key=lambda x:x['Overall_skill'],reverse=True)[:2]
    for x in chosen:
        bc=copy.deepcopy(x['Config']);bc['variant']='Baseline'
        for seed in [43,44,45,46]:
            trial(x['Family'],bc,x['Lookback'],'B',seed);trial(x['Family'],copy.deepcopy(x['Config']),x['Lookback'],'B',seed)
    write(OUT/'five_seed_selection.json',[x['Family'] for x in chosen])
    PHASE='audit_export'
    subprocess.run([sys.executable,str(ROOT/'finalize_repaired_innovation.py')],check=True,cwd=ROOT)
    write(OUT/'queue.json',dict(Status='complete',Stage=PHASE,Completed_runs=len(RECORDS),Current=None,Audited=True))


if __name__=='__main__':
    before,after,splits=E.hourly();FULL_TRUTH=before[list(E.TARGETS)].to_numpy(np.float64)
    THRESHOLDS=V.fit_thresholds(FULL_TRUTH,splits['train']['end_pos_exclusive'])
    OUT.mkdir(parents=True,exist_ok=True);write(OUT/'event_thresholds.json',dict(Thresholds=dict(zip(E.TARGETS,THRESHOLDS.tolist())),Source='Train genuine observations only',Post_onset_hours=6))
    if '--preflight' in sys.argv:preflight()
    else:run()
