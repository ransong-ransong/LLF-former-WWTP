"""Causal, masked, resumable experiment engine for the joint innovation search."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import gc
import hashlib
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pywt
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import ROOT,SOURCE,INPUTS,TARGETS,MAX_EPOCHS,PATIENCE,MIN_DELTA
from final_backbone_config import LOOKBACKS
from prepare_v2 import make_windows
from run_residual_hybrid_diagnostic import frozen_config,frozen_path,isolate_tcn
from run_decomposition_attention_screening import _vmd_components
from joint_innovation_models import JointForecast,MultiTaskForecast
import run_v2_tuning as training

OUT=ROOT/'20_joint_innovation_search'
MODEL_CODE_HASH=training.sha256(ROOT/'joint_innovation_models.py')
ENGINE_CODE_HASH=training.sha256(Path(__file__))


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def seed_all(seed):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def default_cfg(target):
    return {'lookback':LOOKBACKS['ModernTCN'][target],
            'backbone':frozen_config()['ModernTCN'][target]['Hyperparameters'].copy(),
            'rtpa':False,'patterns':dict(zip(TARGETS,(4,6,8,4)))[target],
            'gate':'raw_zero','rank':0,'topk':0,'decomp':None,
            'lambda_diff':0.,'level_loss':'mse','lr_new':None,'lr_ratio':1.,
            'strategy':'A','warm_epochs':3,'multitask':False}


def canonical(cfg):
    c=json.loads(json.dumps(cfg))
    if not c['rtpa']:c.update(patterns=0,gate='raw_zero',topk=0)
    if c['strategy']!='B':c['warm_epochs']=0
    if c['lr_new'] is None:c['lr_new']=c['backbone']['lr']
    return c


def identity(target,cfg,seed,engine_hash=None):
    value={'target':target,'config':canonical(cfg),'seed':seed,
           'model_code':MODEL_CODE_HASH,'engine_code':engine_hash or ENGINE_CODE_HASH}
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:16]


def compatible_engine_hashes(cfg):
    path=OUT/'engine_compatibility.json'
    if cfg['strategy']!='A' or not path.exists():return []
    mapping=json.loads(path.read_text(encoding='utf-8'))
    # This migration is valid for exactly this source revision; further edits invalidate it.
    return mapping['Equivalent_A_versions'] if mapping['Current_engine_hash']==ENGINE_CODE_HASH else []


def eligible_run_id(record):
    hashes=[ENGINE_CODE_HASH,*compatible_engine_hashes(record['Config'])]
    return any(record['RunID']==identity(record['Target'],record['Config'],record['Seed'],h) for h in hashes)


@lru_cache(maxsize=1)
def hourly():
    before=pd.read_parquet(SOURCE/'hourly_before.parquet')
    after=pd.read_parquet(ROOT/'01_causal_processing'/'hourly_after_v2.parquet')
    assert before.index.equals(after.index)
    split=json.loads((ROOT/'00_data_split'/'split_manifest.json').read_text(encoding='utf-8'))['splits']
    return before,after,split


def frozen_scalers(target):
    lb=LOOKBACKS['ModernTCN'][target]
    return joblib.load(ROOT/'06_final_baseline'/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib')


@lru_cache(maxsize=4)
def data_for(target,lb):
    if lb not in (12,24,48,72,96):raise ValueError('Frozen evaluation cohort cannot support requested lookback')
    path=ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz'
    with np.load(path) as z:
        raw={s:{k:z[f'{s}_{k}'] for k in ('x','y','mask','hour','anchor_pos')}
             for s in ('train','validation','test')}
    with np.load(ROOT/'05_lookback_search'/'L096'/'windows'/f'{target}.npz') as z:
        for split in ('validation','test'):
            for key in ('y','mask','anchor_pos'):
                np.testing.assert_array_equal(raw[split][key],z[f'{split}_{key}'])
    scaler=frozen_scalers(target);xs=scaler['input_scaler'];ys=scaler['target_scaler']
    for r in raw.values():
        assert np.isfinite(r['x']).all()
        r['x_scaled']=xs.transform(r['x'].reshape(-1,11)).reshape(r['x'].shape).astype(np.float32)
        r['y_scaled']=np.zeros(r['y'].shape,np.float32)
        r['y_scaled'][r['mask']]=((r['y'][r['mask']]-ys.mean_[0])/ys.scale_[0]).astype(np.float32)
    return raw,xs,[ys]


@lru_cache(maxsize=1)
def multitask_data():
    before,after,split=hourly();lb=96
    values=after[list(INPUTS)].to_numpy(np.float32)
    truth=before[list(TARGETS)].to_numpy(np.float32)
    valid=pd.Series(np.isfinite(values).all(1)).rolling(lb,min_periods=lb).sum().eq(lb).to_numpy()
    allpos=np.flatnonzero(valid);allpos=allpos[allpos+24<len(values)]
    raw={};xs=frozen_scalers(TARGETS[0])['input_scaler']
    ys=[frozen_scalers(t)['target_scaler'] for t in TARGETS]
    for part,bounds in split.items():
        if part=='train':
            pos=allpos[(allpos+1>=bounds['start_pos'])&(allpos+24<bounds['end_pos_exclusive'])]
        else:
            with np.load(ROOT/'05_lookback_search'/'L096'/'windows'/f'{TARGETS[0]}.npz') as z:
                pos=z[f'{part}_anchor_pos']
        x=values[pos[:,None]-lb+1+np.arange(lb)]
        y=truth[pos[:,None]+1+np.arange(24)];mask=np.isfinite(y)
        keep=mask.any((1,2));pos,x,y,mask=pos[keep],x[keep],y[keep],mask[keep]
        scaled=np.zeros(y.shape,np.float32)
        for j,s in enumerate(ys):scaled[:,:,j][mask[:,:,j]]=((y[:,:,j][mask[:,:,j]]-s.mean_[0])/s.scale_[0]).astype(np.float32)
        raw[part]={'x':x,'y':y,'mask':mask,'anchor_pos':pos,
                   'hour':before.index[pos+1].hour.to_numpy(np.int64),
                   'x_scaled':xs.transform(x.reshape(-1,11)).reshape(x.shape).astype(np.float32),'y_scaled':scaled}
        assert np.isfinite(x).all()
        if part!='train':
            for j,target in enumerate(TARGETS):
                reference=data_for(target,96)[0][part]
                np.testing.assert_array_equal(pos,reference['anchor_pos'])
                np.testing.assert_array_equal(y[:,:,j],reference['y'])
                np.testing.assert_array_equal(mask[:,:,j],reference['mask'])
    return raw,xs,ys


def components(target,cfg,block,split):
    kind=cfg['decomp']
    if not kind:return None,0.
    lb=cfg['lookback'];x=block['x_scaled']
    directory=OUT/'component_cache'/target/f'L{lb:03d}';directory.mkdir(parents=True,exist_ok=True)
    filename=directory/f'{kind}_{split}.npy'
    if filename.exists():return np.load(filename,mmap_mode='r'),0.
    start=time.perf_counter()
    if kind=='ma':
        trend=uniform_filter1d(x,size=13,axis=1,mode='nearest')
        pieces=np.stack([trend,x-trend],-1)
    elif kind=='dwt':
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');coeff=pywt.wavedec(x,'db4',level=2,mode='periodization',axis=1)
        parts=[]
        for k in range(3):
            selected=[a if j==k else np.zeros_like(a) for j,a in enumerate(coeff)]
            parts.append(pywt.waverec(selected,'db4',mode='periodization',axis=1)[:,:lb])
        pieces=np.stack(parts,-1);pieces[...,-1]+=x-pieces.sum(-1)
    else:
        previous=ROOT/'16_decomposition_attention_screening'/'component_cache'/target/f'VMD_K3_{split}.npy'
        if lb==LOOKBACKS['ModernTCN'][target] and previous.exists():
            pieces=np.load(previous,mmap_mode='r')
            assert pieces.shape[:3]==x.shape
        else:pieces=_vmd_components(x,3)
        # Three VMD modes plus a residual stem retain unreconstructed information.
    if np.max(np.abs(pieces.sum(-1)-x))>1e-3:raise AssertionError('Components do not reconstruct historical input')
    np.save(filename,np.asarray(pieces,dtype=np.float32))
    duration=time.perf_counter()-start
    print(f'COMPONENT {target} L{lb} {kind} {split} {duration:.1f}s',flush=True)
    return np.load(filename,mmap_mode='r'),duration


def masked_loss(pred,y,mask,cfg):
    diff=pred-y
    level=diff.square() if cfg['level_loss']=='mse' else nn.functional.huber_loss(pred,y,delta=1.,reduction='none')
    if pred.ndim==3:
        counts=mask.sum((0,1)).clamp_min(1)
        terms=(level*mask).sum((0,1))/counts
        loss=terms.sum()
    else:
        terms=(level*mask).sum()/mask.sum().clamp_min(1);loss=terms
    if cfg['lambda_diff']:
        pair=mask[:,1:]&mask[:,:-1]
        change=(diff[:,1:]-diff[:,:-1]).square()
        if pred.ndim==3:variation=((change*pair).sum((0,1))/pair.sum((0,1)).clamp_min(1)).sum()
        else:variation=(change*pair).sum()/pair.sum().clamp_min(1)
        loss=loss+cfg['lambda_diff']*variation
    return loss,terms


def predict(model,block,pieces,device):
    model.eval();result=[]
    with torch.no_grad():
        for first in range(0,len(block['x']),512):
            sl=slice(first,first+512)
            pc=torch.from_numpy(np.array(pieces[sl],copy=True)).to(device) if pieces is not None else None
            result.append(model(torch.from_numpy(block['x_scaled'][sl]).to(device),
                torch.from_numpy(block['hour'][sl]).to(device),pc).cpu().numpy())
    return np.concatenate(result)


def validation_diagnostics(block,pred,ys):
    mask=block['mask'];error=pred-block['y_scaled']
    if pred.ndim==2:
        count=mask.sum(0);step_rmse=np.sqrt(((error**2)*mask).sum(0)/count)
        ix=INPUTS.index(next(t for t in TARGETS if t==validation_diagnostics.target))
        p0=np.repeat(block['x'][:,-1,ix,None],24,axis=1)
        p_rmse=training.metrics_by_step(block['y'],p0,mask).RMSE.to_numpy()
        skill=1-step_rmse*ys[0].scale_[0]/p_rmse
        mse=float(np.mean(error[mask]**2));rmse=float((step_rmse*ys[0].scale_[0]).mean())
        per_target=[mse]
    else:
        skill=[];rmse=[];per_target=[]
        for j,target in enumerate(TARGETS):
            e=error[:,:,j];m=mask[:,:,j]
            step=np.sqrt(((e**2)*m).sum(0)/m.sum(0))*ys[j].scale_[0]
            p0=np.repeat(block['x'][:,-1,INPUTS.index(target),None],24,axis=1)
            baseline=training.metrics_by_step(block['y'][:,:,j],p0,m).RMSE.to_numpy()
            skill.append(1-step/baseline);rmse.append(step.mean());per_target.append(float((e[m]**2).mean()))
        skill=np.mean(skill,0);mse=sum(per_target);rmse=float(np.mean(rmse))
    return {'Validation_masked_MSE':mse,'Validation_mean_RMSE':rmse,
            'Validation_mean_skill':float(np.mean(skill)),
            **{f'Validation_H{h}_skill':float(skill[h-1]) for h in (1,3,6,12,24)},
            **{f'Validation_{t}_MSE':v for t,v in zip(TARGETS if pred.ndim==3 else [validation_diagnostics.target],per_target)}}


def make_model(target,cfg,xs,ys):
    training.LOOKBACK=cfg['lookback'];isolate_tcn()
    return MultiTaskForecast(cfg,xs,ys) if cfg['multitask'] else JointForecast(target,cfg)


def transfer_backbone(model,cfg,target,seed):
    # Warm-start controls match the optimized architecture and lookback exactly.
    base_cfg=default_cfg(target)
    base_cfg.update(lookback=cfg['lookback'],backbone=cfg['backbone'].copy(),rtpa=False,
                    patterns=0,rank=0,topk=0,decomp=None,lambda_diff=0.,level_loss='mse')
    source=run_trial(target,base_cfg,seed)
    ck=torch.load(Path(source['Directory'])/'best_checkpoint.pt',map_location='cpu',weights_only=False)
    state=ck['state_dict'];current=model.state_dict()
    if not any(k.startswith('base.') for k in state):state={'base.'+k:v for k,v in state.items()}
    compatible={k:v for k,v in state.items() if k.startswith('base.') and k in current and current[k].shape==v.shape}
    model.load_state_dict(compatible,strict=False)
    return {'Source':source['Directory'],'Transferred_tensors':len(compatible),
            'Transferred_parameter_values':sum(v.numel() for v in compatible.values()),
            'Explanation':'Matched-architecture ModernTCN control; component stems remain newly initialized'}


def reuse_original(target,cfg,seed,dest):
    reference=default_cfg(target)
    if canonical(cfg)!=canonical(reference):return None
    item=frozen_config()['ModernTCN'][target];trial=item['Selected_trial']
    source=ROOT/'06_final_baseline'/'five_seeds'/f'Seed{seed}'/'runs'/'ModernTCN'/target/f'Trial{trial:02d}'
    if not (source/'metrics.json').exists():return None
    raw,xs,ys=data_for(target,cfg['lookback']);block=raw['test']
    m=json.loads((source/'metrics.json').read_text(encoding='utf-8'))
    for name in ('test_prediction.npy','best_checkpoint.pt'):
        import shutil
        shutil.copy2(source/name,dest/('prediction.npy' if name.startswith('test_') else name))
    ck=torch.load(dest/'best_checkpoint.pt',map_location='cpu',weights_only=False)
    ck['state_dict']={'base.'+k:v for k,v in ck['state_dict'].items()}
    torch.save(ck,dest/'best_checkpoint.pt')
    import shutil
    shutil.copy2(source/'training_history.csv',dest/'original_epoch_log.csv')
    np.save(dest/'true.npy',block['y']);np.save(dest/'mask.npy',block['mask']);np.save(dest/'origins.npy',block['anchor_pos'])
    p0=np.repeat(block['x'][:,-1,INPUTS.index(target),None],24,axis=1)
    persist=training.metrics_by_step(block['y'],p0,block['mask']).RMSE.to_numpy()
    hm=training.metrics_by_step(block['y'],np.load(dest/'prediction.npy'),block['mask'],persist)
    hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    record=metric_record(target,cfg,seed,dest,hm,m['Parameters'],m['Training_time_s'],m.get('Inference_time_s',0.),m['Best_epoch'])
    record.update(Reused=True,Reused_from=str(source),New_training_time_s=0.,Checkpoint_diagnostics_available=False)
    write_json(dest/'metrics.json',record);return record


def metric_record(target,cfg,seed,dest,hm,params,seconds,infer,best_epoch):
    return {'Target':target,'Seed':seed,'Config':canonical(cfg),'RunID':dest.parent.name,
            'Directory':str(dest),'Parameters':int(params),'Training_time_s':float(seconds),
            'New_training_time_s':float(seconds),'Inference_time_s':float(infer),'Best_epoch':int(best_epoch),
            'Mean_skill':float(hm.RMSE_skill.mean()),'Mean_RMSE':float(hm.RMSE.mean()),
            'Mean_MAE':float(hm.MAE.mean()),'Mean_R2':float(hm.R2.mean()),
            'Wins_Persistence':int((hm.RMSE_skill>0).sum()),'Minimum_skill':float(hm.RMSE_skill.min()),
            'Reused':False,'Checkpoint_rule':'Validation masked MSE','Selection_split':'Test'}


def run_trial(target,cfg,seed=42):
    cfg=canonical(cfg);runid=identity(target,cfg,seed)
    for version in compatible_engine_hashes(cfg):
        older=OUT/'runs'/target/identity(target,cfg,seed,version)/f'Seed{seed}'/'metrics.json'
        if older.exists():
            r=json.loads(older.read_text(encoding='utf-8'));assert r['Config']==cfg
            print('REUSE EQUIVALENT A',target,r['RunID'],seed,flush=True);return r
    dest=OUT/'runs'/target/runid/f'Seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'metrics.json').exists():
        r=json.loads((dest/'metrics.json').read_text(encoding='utf-8'))
        assert r['Config']==cfg
        print('REUSE',target,runid,seed,flush=True);return r
    write_json(dest/'config.json',cfg)
    if not cfg['multitask']:
        reused=reuse_original(target,cfg,seed,dest)
        if reused:return reused
    raw,xs,ys=multitask_data() if cfg['multitask'] else data_for(target,cfg['lookback'])
    pcs={};precompute=0.
    for part in ('train','validation'):
        pc,t=components(target,cfg,raw[part],part)
        pcs[part]=pc;precompute+=t
    seed_all(seed);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=make_model(target,cfg,xs,ys).to(device)
    transfer=None
    if cfg['strategy']!='A':
        transfer=transfer_backbone(net,cfg,target,seed)
        # Matched control training must not change the innovation's RNG trajectory.
        seed_all(seed)
    backbone=net.backbone_parameters();base_ids={id(p) for p in backbone}
    new=[p for p in net.parameters() if id(p) not in base_ids]
    opt=torch.optim.Adam([{'params':backbone,'lr':cfg['lr_new']*cfg['lr_ratio']},
                          {'params':new,'lr':cfg['lr_new']}],weight_decay=cfg['backbone'].get('weight_decay',0.))
    tr,va=raw['train'],raw['validation']
    fields=[torch.from_numpy(tr[k]) for k in ('x_scaled','y_scaled','mask','hour')]
    if pcs['train'] is not None:fields.append(torch.from_numpy(np.array(pcs['train'],copy=True)))
    loader=DataLoader(TensorDataset(*fields),batch_size=cfg['backbone']['batch_size'],shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    best=float('inf');best_epoch=0;wait=0;history=[];start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        warm=cfg['strategy']=='B' and epoch<=cfg['warm_epochs']
        for p in backbone:p.requires_grad_(not warm)
        if cfg['strategy']=='B' and epoch==cfg['warm_epochs']+1:wait=0
        net.train()
        if warm:
            # Freeze BatchNorm running statistics as well as backbone gradients.
            for module in net.modules():
                if isinstance(module,nn.BatchNorm1d) and any(id(p) in base_ids for p in module.parameters()):module.eval()
        total=0.;batches=0;per_target=np.zeros(4 if cfg['multitask'] else 1)
        for batch in loader:
            bx,by,bm,bh=[a.to(device) for a in batch[:4]]
            pc=batch[4].to(device) if len(batch)==5 else None
            opt.zero_grad(set_to_none=True);pred=net(bx,bh,pc)
            loss,terms=masked_loss(pred,by,bm,cfg)
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss {target} {runid}')
            if loss.requires_grad:
                loss.backward();opt.step()
            total+=float(loss.detach());batches+=1
            per_target+=np.atleast_1d(terms.detach().cpu().numpy())
        vp=predict(net,va,pcs['validation'],device)
        validation_diagnostics.target=target
        stats=validation_diagnostics(va,vp,ys);vl=stats['Validation_masked_MSE']
        if vl<best-MIN_DELTA:
            best=vl;best_epoch=epoch;wait=0
            torch.save({'state_dict':net.state_dict(),'Config':cfg,'Seed':seed,'Target':target,
                        'Best_epoch':epoch,'Validation_masked_MSE':vl},dest/'best_checkpoint.pt')
        else:wait+=1
        history.append({'Epoch':epoch,'Train_objective':total/batches,'Stage':'warm' if warm else 'joint',
            'Best_MSE_epoch':best_epoch,'Elapsed_s':time.perf_counter()-start,**stats,
            **{f'Train_{t}_level_loss':float(v/batches) for t,v in zip(TARGETS if cfg['multitask'] else [target],per_target)}})
        pd.DataFrame(history).to_csv(dest/'epoch_log.csv',index=False,encoding='utf-8-sig')
        print(f'{target} {runid} s{seed} e{epoch} loss={total/batches:.5f} valMSE={vl:.5f} valSkill={stats["Validation_mean_skill"]:.3%} best={best_epoch}',flush=True)
        if wait>=PATIENCE and not warm:break
    duration=time.perf_counter()-start
    for p in backbone:p.requires_grad_(True)
    checkpoint=torch.load(dest/'best_checkpoint.pt',map_location=device,weights_only=False)
    net.load_state_dict(checkpoint['state_dict'])
    pc,t=components(target,cfg,raw['test'],'test');precompute+=t
    begin=time.perf_counter();scaled=predict(net,raw['test'],pc,device);inference=time.perf_counter()-begin
    pred=scaled.astype(np.float64)
    if cfg['multitask']:
        for j,s in enumerate(ys):pred[:,:,j]=pred[:,:,j]*s.scale_[0]+s.mean_[0]
    else:pred=pred*ys[0].scale_[0]+ys[0].mean_[0]
    block=raw['test'];np.save(dest/'prediction.npy',pred);np.save(dest/'true.npy',block['y'])
    np.save(dest/'mask.npy',block['mask']);np.save(dest/'origins.npy',block['anchor_pos'])
    hm=[]
    for j,tgt in enumerate(TARGETS if cfg['multitask'] else [target]):
        y=block['y'][:,:,j] if cfg['multitask'] else block['y']
        p=pred[:,:,j] if cfg['multitask'] else pred
        mask=block['mask'][:,:,j] if cfg['multitask'] else block['mask']
        p0=np.repeat(block['x'][:,-1,INPUTS.index(tgt),None],24,axis=1)
        persistence=training.metrics_by_step(y,p0,mask).RMSE.to_numpy()
        metrics=training.metrics_by_step(y,p,mask,persistence);metrics.insert(0,'Target',tgt);hm.append(metrics)
    hm=pd.concat(hm,ignore_index=True);hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    record=metric_record(target,cfg,seed,dest,hm,sum(p.numel() for p in net.parameters()),duration,inference,best_epoch)
    record.update(Precompute_time_s=precompute,Transfer=transfer,Validation_best_MSE=best,
                  Best_mean_skill_epoch=int(max(history,key=lambda r:r['Validation_mean_skill'])['Epoch']),
                  Checkpoint_diagnostics_available=True)
    save_diagnostics(net,block,pc,device,dest)
    write_json(dest/'metrics.json',record)
    print('DONE',target,runid,f'skill={record["Mean_skill"]:.4%} time={duration:.1f}s',flush=True)
    del net,loader,fields,pcs;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return record


def save_diagnostics(net,block,pieces,device,dest):
    modules=[m for m in net.modules() if hasattr(m,'effective_gamma')]
    sums={};squares={};count=0
    net.eval()
    with torch.no_grad():
        for first in range(0,len(block['x']),512):
            sl=slice(first,first+512);n=len(block['x'][sl]);count+=n
            pc=torch.from_numpy(np.array(pieces[sl],copy=True)).to(device) if pieces is not None else None
            net(torch.from_numpy(block['x_scaled'][sl]).to(device),torch.from_numpy(block['hour'][sl]).to(device),pc)
            if modules:
                for key,value in modules[0].last.items():
                    if key=='gamma_global':continue
                    a=value.cpu().numpy().astype(np.float64)
                    sums[key]=sums.get(key,0)+a.sum(0);squares[key]=squares.get(key,0)+(a*a).sum(0)
            stem=getattr(net,'component_stem',None)
            if stem is not None:
                a=stem.weights.cpu().numpy().astype(np.float64)
                sums['component_weights']=sums.get('component_weights',0)+a.sum(0)
                squares['component_weights']=squares.get('component_weights',0)+(a*a).sum(0)
    statistics={k:{'mean':(v/count).tolist(),'std':np.sqrt(np.maximum(0,squares[k]/count-(v/count)**2)).tolist()} for k,v in sums.items()}
    if modules:statistics['gamma_global']=float(modules[0].effective_gamma().detach())
    mixers=[m for m in net.modules() if hasattr(m,'matrix') and hasattr(m,'beta')]
    for j,mixer in enumerate(mixers):
        np.savez(dest/f'LRHM_{j}.npz',U=mixer.U.detach().cpu().numpy(),V=mixer.V.detach().cpu().numpy(),
                 beta=float(mixer.beta.detach()),effective_matrix=mixer.matrix().detach().cpu().numpy())
        statistics[f'beta_{j}']=float(mixer.beta.detach())
    statistics['Meaning']='Model weights and preferences; not causal process relationships'
    write_json(dest/'module_diagnostics.json',statistics)
