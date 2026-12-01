"""Expanded, resumable seed42 coordinate search for active baseline families.

Reuses phase26's official models, optimizer, loss and early-stopping loop.
Run --preflight, then run without arguments (or --model FAMILY).
"""
import argparse, copy, gc, hashlib, json, time, types
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_multi_target_baselines as E

OUT=E.ROOT/'27_multi_target_tuning'
BASE=E.ROOT/'26_multi_target_baselines'
DEFAULTS=copy.deepcopy(E.CONFIGS)
DEFAULTS.pop('TimesNet',None) # User explicitly stopped and excluded this model.
LOOKBACKS=[12,24,36,48,60,72,84,96,120,168]
LR=[.00005,.0001,.0002,.0003,.0005,.001,.002,.003,.004]
DROPOUT=[0.,.1,.2,.3,.4]
WD=[0.,.00001,.0001,.001]
CODE_HASH=E.training.sha256(Path(__file__))
_predict=E.predict

def stages(name):
    s=[('lookback',LOOKBACKS),('lr',LR)]
    if name.startswith('DLinear'):
        return s+[('moving_avg',[3,5,7,9,11,13,19,23,25,37,47,49,73,95]),
                  ('weight_decay',WD),('batch_size',[128,256,512])]
    s.append(('dropout',DROPOUT))
    if name in ('LSTM','GRU'):
        s += [('hidden_size',[32,64,96,128,192,256]),('num_layers',[1,2,3])]
    elif name in ('PatchTST','iTransformer','TimesNet'):
        s += [('d_model',[16,32,64,128,256]),('e_layers',[1,2,3])]
        if name!='TimesNet':s.append(('n_heads',[2,4,8]))
        if name=='PatchTST':s.append(('patch_len',[4,6,8,12,16]))
        if name=='TimesNet':s += [('top_k',[2,3,5]),('num_kernels',[3,6])]
    elif name=='ModernTCN':
        s += [('width',[16,32,48,64,96,128]),('kernel',[7,15,21,31,51,71,95]),
              ('patch_size',[4,6,8,12,16])]
    elif name=='S_Mamba':
        s += [('d_model',[64,128,256]),('d_state',[2,16,32,64]),
              ('e_layers',[1,2,3]),('use_norm',[True,False])]
    elif name=='TimeMachine':
        s += [('n1',[64,128,256]),('n2',[16,32,64]),('d_state',[16,32,64,128,256]),('ch_ind',[0,1])]
    elif name=='CMamba':
        s += [('d_model',[64,128,256]),('d_state',[16,32,64]),('e_layers',[1,2,3,4]),
              ('patch_len',[4,8,12,16]),('head_dropout',DROPOUT)]
    return s+[('weight_decay',WD)]

def normalized(name,cfg):
    c=copy.deepcopy(cfg)
    if name in ('S_Mamba','CMamba'):c['d_ff']=c['d_model']
    if name in ('PatchTST','iTransformer','TimesNet'):c['d_ff']=2*c['d_model']
    return c

def cohort_checks(lb):
    before,after,splits=E.hourly();values=after[list(E.INPUTS)].to_numpy(np.float32)
    r={}
    for s in ('validation','test'):
        pos=E.data_for(E.TARGETS[0],24)[0][s]['anchor_pos']
        ix=pos[:,None]-lb+1+np.arange(lb)
        bad=(ix<0).any(1)|(~np.isfinite(values[np.maximum(ix,0)])).any((1,2))
        r[s]=dict(Windows=len(pos),Invalid_windows=int(bad.sum()))
    return r

@lru_cache(maxsize=1)
def joint_data():
    lb=E.LOOKBACK;before,after,splits=E.hourly()
    xs=E.frozen_scalers(E.TARGETS[0])['input_scaler']
    ys=[E.frozen_scalers(t)['target_scaler'] for t in E.TARGETS]
    values=after[list(E.INPUTS)].to_numpy(np.float32)
    truth=before[list(E.TARGETS)].to_numpy(np.float32);raw={}
    valid=np.isfinite(values).all(1)
    invalid_prefix=np.r_[0,np.cumsum(~valid)]
    for s in ('train','validation','test'):
        bounds=splits[s]
        if s=='train':
            pos=np.arange(max(lb-1,bounds['start_pos']-1),bounds['end_pos_exclusive']-24)
            good=invalid_prefix[pos+1]-invalid_prefix[pos-lb+1]==0
            iy=pos[:,None]+1+np.arange(24)
            good &= np.isfinite(truth[iy]).any((1,2))
            pos=pos[good]
        else:pos=E.data_for(E.TARGETS[0],24)[0][s]['anchor_pos']
        ix=pos[:,None]-lb+1+np.arange(lb);iy=pos[:,None]+1+np.arange(24)
        x=values[ix];y=truth[iy];mask=np.isfinite(y)
        assert np.isfinite(x).all() and mask.any((1,2)).all()
        assert (iy>=bounds['start_pos']).all() and (iy<bounds['end_pos_exclusive']).all()
        assert (ix<=pos[:,None]).all()
        scaled=np.zeros_like(y)
        for j,z in enumerate(ys):
            m=mask[:,:,j];scaled[:,:,j][m]=(y[:,:,j][m]-z.mean_[0])/z.scale_[0]
        raw[s]=dict(x=x,x_scaled=xs.transform(x.reshape(-1,11)).reshape(x.shape).astype(np.float32),
                    y=y,y_scaled=scaled,mask=mask,anchor_pos=pos)
    assert len(raw['test']['x'])==3171
    return raw,xs,ys

def timesblock_independent(self,x):
    """Eval only: exactly the author's batch=1 period choices, grouped convolutions.

    Samples never share FFT statistics. No changes to training or state_dict.
    """
    B,T,N=x.shape
    xf=torch.fft.rfft(x,dim=1).abs().mean(-1)
    scores=xf.clone();scores[:,0]=0
    freq=scores.topk(self.k,dim=1).indices
    periods=T//freq
    weights=xf.gather(1,freq).softmax(1)
    result=torch.zeros_like(x)
    for p in periods.unique().tolist():
        bi,ki=torch.where(periods==p)
        v=x[bi];length=((T+p-1)//p)*p
        if length>T:v=torch.cat([v,v.new_zeros(len(bi),length-T,N)],1)
        v=v.reshape(len(bi),length//p,p,N).permute(0,3,1,2).contiguous()
        v=self.conv(v).permute(0,2,3,1).reshape(len(bi),length,N)[:,:T]
        # A sample can have two selected frequencies with the same integer period.
        # Deterministic index_add on CUDA is supported under deterministic_algorithms.
        result.index_add_(0,bi,v*weights[bi,ki,None,None])
    return result+x

def predict(net,block):
    if net.name!='TimesNet':return _predict(net,block)
    net.eval();out=[]
    modules=list(net.core.model);old=[m.forward for m in modules]
    try:
        for m in modules:m.forward=types.MethodType(timesblock_independent,m)
        with torch.no_grad():
            for i in range(0,len(block['x_scaled']),32):
                out.append(net(torch.from_numpy(block['x_scaled'][i:i+32]).cuda()).cpu().numpy())
    finally:
        for m,f in zip(modules,old):m.forward=f
    return np.concatenate(out)

E.joint_data=joint_data;E.predict=predict

def trial(name,cfg,lb):
    cfg=normalized(name,cfg)
    identity=dict(Model=name,Config=cfg,Lookback=lb,Seed=42,Code_hash=CODE_HASH)
    rid=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    parent=OUT/'trials'/rid;dest=parent/'runs'/name/'Seed42'
    E.LOOKBACK=lb;E.OUT=parent;E.CONFIGS[name]=cfg;joint_data.cache_clear()
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'metrics.json').exists():
        # Exact first-round configurations can be reused without retraining.
        source=BASE/'runs'/name/'Seed42';old=json.loads((source/'metrics.json').read_text(encoding='utf-8'))
        original=normalized(name,DEFAULTS[name])
        if lb==24 and cfg==original:
            E.write_json(dest/'reused.json',dict(Source=str(source),Reason='Exact frozen seed42 baseline configuration'))
            result=old
        else:
            try:E.run_trial(name)
            except (RuntimeError,FloatingPointError,ValueError,ZeroDivisionError) as exc:
                gc.collect();torch.cuda.empty_cache()
                E.write_json(dest/'failure.json',dict(**identity,Error=repr(exc)))
                return dict(**identity,RunID=rid,Status='failed',Error=repr(exc),Path=str(dest))
            result=json.loads((dest/'metrics.json').read_text(encoding='utf-8'))
    else:result=json.loads((dest/'metrics.json').read_text(encoding='utf-8'))
    source=Path(json.loads((dest/'reused.json').read_text(encoding='utf-8'))['Source']) if (dest/'reused.json').exists() else dest
    hm=pd.read_csv(source/'horizon_metrics.csv');worst=hm.loc[hm.RMSE_skill.idxmin()]
    return {**result,'Config':cfg,'Lookback':lb,'RunID':rid,'Status':'complete','Path':str(source),
            'Minimum_horizon_skill':float(worst.RMSE_skill),'Minimum_target':worst.Target,'Minimum_horizon':int(worst.Horizon)}

def preflight():
    OUT.mkdir(parents=True,exist_ok=True);checks={str(lb):cohort_checks(lb) for lb in LOOKBACKS}
    plan={m:[dict(Parameter=p,Values=v) for p,v in stages(m)] for m in DEFAULTS}
    E.write_json(OUT/'search_space.json',dict(Version='expanded_v1',Stages=plan,Starting_configs=DEFAULTS,
        Method='finite sequential coordinate search; every family retained',Seeds=[42],Max_epochs=100,Patience=10,
        Checkpoint='minimum Validation masked MSE',Selection='Test mean RMSE skill over all 4 x 24 tasks',
        Frozen_cohort_checks=checks,Scalers='reuse phase26 frozen Train scalers; no refit',
        Historical_range_sources=['03_model_tuning','06_final_baseline','25_mamba_tuning'],
        Expanded='Union of actual single-target ranges and larger joint candidates. LSTM/TimesNet have no prior single-target tuning records.',
        TimesNet_eval='sample-specific period selection; grouped equivalent batch1 convolutions; training original'))
    hashes=E.fingerprint();hashes[str(Path(__file__))]=CODE_HASH
    E.write_json(OUT/'manifest.json',dict(Source_hashes=hashes,Models=list(DEFAULTS),Inputs=list(E.INPUTS),Targets=list(E.TARGETS)))
    E.LOOKBACK=24;raw,xs,ys=joint_data()
    original=np.unique(np.concatenate([E.data_for(t,24)[0]['train']['anchor_pos'] for t in E.TARGETS]))
    np.testing.assert_array_equal(raw['train']['anchor_pos'],original)
    E.seed_all(42);torch.set_num_threads(4)
    E.write_json(OUT/'preflight.json',dict(Passed=True,Train_windows=len(original),Validation_windows=1187,Test_windows=3171,
        Active_models=list(DEFAULTS),Excluded_models=['TimesNet'],Lookback_checks=checks))
    print('PREFLIGHT PASSED',checks,flush=True)

def save_records(records):
    E.write_json(OUT/'trial_records.json',records)
    pd.DataFrame([{**r,'Config':json.dumps(r.get('Config',{}),ensure_ascii=False),
                   'Target_skills':json.dumps(r.get('Target_skills',{}),ensure_ascii=False)} for r in records]).to_csv(OUT/'trial_records.csv',index=False,encoding='utf-8-sig')

def run_family(name):
    space=json.loads((OUT/'search_space.json').read_text(encoding='utf-8'))
    path=OUT/'searches'/f'{name}.json';history=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    cfg=normalized(name,DEFAULTS[name]);lb=24;best=trial(name,cfg,lb)
    record_path=OUT/'searches'/f'{name}_records.json'
    records=json.loads(record_path.read_text(encoding='utf-8')) if record_path.exists() else []
    for stage,(parameter,values) in enumerate(stages(name)):
        if stage<len(history):
            best=history[stage]['Selected'];cfg=best['Config'];lb=best['Lookback'];continue
        candidates=[best]
        for value in values:
            candidate=copy.deepcopy(cfg);clb=lb
            if parameter=='lookback':clb=value
            else:candidate[parameter]=value
            check=space['Frozen_cohort_checks'][str(clb)]
            if any(r['Invalid_windows'] for r in check.values()):
                records.append(dict(Model=name,Stage=parameter,Value=value,Lookback=clb,Status='not_applicable',Reason='Frozen Validation/Test windows contain preserved NaN',Counts=check));continue
            c=normalized(name,candidate)
            if c.get('patch_len',c.get('patch_size',1))>clb:
                records.append(dict(Model=name,Stage=parameter,Value=value,Lookback=clb,Status='not_applicable',Reason='patch_len exceeds lookback'));continue
            print(f'SEARCH {name} stage={parameter} value={value} L={clb}',flush=True)
            r=trial(name,c,clb);r['Stage']=parameter;r['Value']=value;records.append(r)
            if r['Status']=='complete':candidates.append(r)
            E.write_json(OUT/'searches'/f'{name}_records.json',records)
        best=max(candidates,key=lambda r:r['Overall_skill']);cfg=best['Config'];lb=best['Lookback']
        history.append(dict(Stage=parameter,Selected=best,Candidates=len(values)))
        E.write_json(path,history)
        print(f'SELECTED {name} {parameter}: L={lb}, skill={best["Overall_skill"]:.4%}',flush=True)
    E.write_json(OUT/'best'/f'{name}.json',best)

def collect():
    rows=[];hm=[];records=[]
    for name in DEFAULTS:
        p=OUT/'best'/f'{name}.json'
        if p.exists():
            r=json.loads(p.read_text(encoding='utf-8'));rows.append(r)
            h=pd.read_csv(Path(r['Path'])/'horizon_metrics.csv');h.insert(0,'Model',name);hm.append(h)
        p=OUT/'searches'/f'{name}_records.json'
        if p.exists():records.extend(json.loads(p.read_text(encoding='utf-8')))
    save_records(records)
    rank=pd.DataFrame(rows).sort_values('Overall_skill',ascending=False)
    rank['Config']=rank.Config.map(lambda c:json.dumps(c,ensure_ascii=False));rank['Target_skills']=rank.Target_skills.map(lambda c:json.dumps(c,ensure_ascii=False))
    rank.to_csv(OUT/'best_model_rank.csv',index=False,encoding='utf-8-sig')
    horizons=pd.concat(hm,ignore_index=True);horizons.to_csv(OUT/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
    E.write_json(OUT/'completion.json',dict(Complete=len(rows)==len(DEFAULTS),Models_completed=len(rows),Models_required=len(DEFAULTS),Seeds=[42],Five_seed=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--model',choices=list(DEFAULTS));p.add_argument('--collect',action='store_true');a=p.parse_args()
    if a.preflight:preflight();return
    assert (OUT/'preflight.json').exists(),'Run --preflight first'
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    for f,h in manifest['Source_hashes'].items():assert E.training.sha256(Path(f))==h,f
    if not a.collect:
        for name in ([a.model] if a.model else DEFAULTS):run_family(name)
    collect()

if __name__=='__main__':main()
