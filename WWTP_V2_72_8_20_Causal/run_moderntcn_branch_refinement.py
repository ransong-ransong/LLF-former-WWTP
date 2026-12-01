"""Actual FFT feature concatenation, independent decomposition encoders, TPA p-only search.

Train fits weights, Validation selects checkpoints, Test selects configurations.
Every transform is local to a past window. Prior Validation selections are history.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import INPUTS, MAX_EPOCHS, MIN_DELTA, PATIENCE, ROOT, TARGETS
from final_backbone_config import LOOKBACKS
from run_decomposition_attention_screening import PatchAttention, ScreeningForecast
from run_moderntcn_innovation_diagnostics import load_data
from run_residual_hybrid_diagnostic import frozen_config, isolate_tcn
import run_v2_tuning as training

OUT=ROOT/'17_fft_multibranch_tpa_refinement'
PREVIOUS=ROOT/'16_decomposition_attention_screening'
SEED=42
VARIANTS=tuple([f'FFT_Concat_Temporal_k{k}' for k in (3,5,10)] +
               ['VMD_MultiBranch_K3','SSA_MultiBranch_R3'] +
               [f'TPA_p{p}' for p in (6,8,10,12)])


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def exact_ssa(x, window, rank=3):
    """Exact window-local SSA; no random SVD or cross-origin decomposition."""
    n,length,m=x.shape
    out=np.empty((n,length,m,3),np.float32)
    with threadpool_limits(limits=4):
        for first in range(0,n,256):
            a=x[first:first+256];b=len(a);cols=length-window+1
            h=np.lib.stride_tricks.sliding_window_view(a,window,axis=1).transpose(0,2,3,1).copy()
            u,s,vh=np.linalg.svd(h.reshape(-1,window,cols),full_matrices=False)
            parts=[]
            for lo,hi in ((0,1),(1,rank)):
                r=(u[:,:,lo:hi]*s[:,None,lo:hi])@vh[:,lo:hi,:]
                rec=np.zeros((len(r),length),np.float32);den=np.zeros(length,np.float32)
                for j in range(cols):rec[:,j:j+window]+=r[:,:,j];den[j:j+window]+=1
                parts.append((rec/den).reshape(b,m,length).transpose(0,2,1))
            out[first:first+b,:,:,0]=parts[0]
            out[first:first+b,:,:,1]=parts[1]
            out[first:first+b,:,:,2]=a-parts[0]-parts[1]
    return out


class FFTConcatForecast(nn.Module):
    """Spectral MLP -> feature concatenation after patch stem -> official encoder.

    Frequency bins are encoded as global window features, not treated as if they
    were time-aligned measurements. The original temporal representation has
    an identity path at initialization.
    """
    def __init__(self,target,cfg,top_k):
        super().__init__()
        self.base=training.Forecast24('ModernTCN',target,cfg)
        core=self.base.net.model
        width=int(cfg['width']);patches=core.head_nf//width
        length=LOOKBACKS['ModernTCN'][target]
        self.top_k=top_k;self.width=width;self.patches=patches
        self.spectral=nn.Sequential(nn.Linear(length//2+1,width),nn.GELU(),
                                    nn.Linear(width,width*patches))
        self.spectral_norm=nn.LayerNorm(width)
        self.concat=nn.Linear(2*width,width)
        with torch.no_grad():
            self.concat.weight.zero_();self.concat.bias.zero_()
            self.concat.weight[:,:width].copy_(torch.eye(width))
        self.temporal=PatchAttention('temporal',width)
        core.stages[0].register_forward_pre_hook(self._concat_hook)
        core.head.register_forward_pre_hook(lambda _,a:(self.temporal(a[0]),))
        self._frequency_tokens=None

    def _concat_hook(self,module,args):
        z=args[0].permute(0,1,3,2)
        spectral=self.spectral_norm(self._frequency_tokens)
        return (self.concat(torch.cat([z,spectral],dim=-1)).permute(0,1,3,2),)

    def forward(self,x,hour,pieces=None):
        mean=x.mean(1,keepdim=True).detach()
        scale=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5).detach()
        norm=(x-mean)/scale
        amplitude=torch.fft.rfft(norm,dim=1).abs()/x.shape[1]
        amplitude=amplitude.transpose(1,2)
        # DC is zero after window centering; keep the k largest non-DC bins.
        values,idx=amplitude[...,1:].topk(min(self.top_k,amplitude.shape[-1]-1),dim=-1)
        selected=torch.zeros_like(amplitude).scatter(-1,idx+1,values)
        encoded=self.spectral(torch.log1p(selected))
        self._frequency_tokens=encoded.reshape(len(x),len(INPUTS),self.patches,self.width)
        return self.base(x,hour)


class MultiBranchForecast(nn.Module):
    """Three independent full official encoders; concat fusion; one official head."""
    def __init__(self,target,cfg):
        super().__init__()
        self.target_ix=INPUTS.index(target)
        first=training.Forecast24('ModernTCN',target,cfg).net.model
        self.head=copy.deepcopy(first.head)
        first.head=nn.Identity()
        encoders=[first]
        for _ in range(2):
            core=training.Forecast24('ModernTCN',target,cfg).net.model
            core.head=nn.Identity();encoders.append(core)
        self.encoders=nn.ModuleList(encoders)
        width=int(cfg['width'])
        self.fusion=nn.Linear(3*width,width)
        with torch.no_grad():
            self.fusion.bias.zero_()
            self.fusion.weight.copy_(torch.cat([torch.eye(width)/3]*3,dim=1))

    def forward(self,x,hour,pieces):
        mean=x.mean(1,keepdim=True).detach()
        scale=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5).detach()
        feature=[]
        for k,encoder in enumerate(self.encoders):
            p=pieces[...,k]
            # Use raw-window RevIN scale for every component to preserve relative
            # component amplitudes, then restore the original target mean/scale.
            normalized=(p-p.mean(1,keepdim=True).detach())/scale
            feature.append(encoder.forward_feature(normalized.transpose(1,2)).permute(0,1,3,2))
        fused=self.fusion(torch.cat(feature,dim=-1)).permute(0,1,3,2)
        pred=self.head(fused).transpose(1,2)
        pred=pred*scale+mean
        return pred[:,:,self.target_ix]


def model_for(variant,target,cfg):
    if variant.startswith('FFT_Concat'):
        return FFTConcatForecast(target,cfg,int(variant.rsplit('k',1)[1]))
    if variant in ('VMD_MultiBranch_K3','SSA_MultiBranch_R3'):
        return MultiBranchForecast(target,cfg)
    if variant.startswith('TPA_p'):
        spec={'name':variant,'module':'Attention','decomp':None,'attention':'tpa',
              'patterns':int(variant.split('_p')[1])}
        return ScreeningForecast(target,cfg,spec)
    raise ValueError(variant)


def component_arrays(variant,target,arrays,split):
    if variant=='VMD_MultiBranch_K3':
        path=PREVIOUS/'component_cache'/target/f'VMD_K3_{split}.npy'
        if not path.exists():raise FileNotFoundError(path)
        # Exactly three modes, no reconstructed input and no residual branch.
        return np.asarray(np.load(path,mmap_mode='r')[...,:3]),0.0
    if variant=='SSA_MultiBranch_R3':
        window=min(24,LOOKBACKS['ModernTCN'][target]//2)
        cache=OUT/'components'/target;cache.mkdir(parents=True,exist_ok=True)
        path=cache/f'SSA_exact_w{window}_r3_{split}.npy'
        if path.exists():return np.load(path,mmap_mode='r'),0.0
        tic=time.perf_counter();result=exact_ssa(arrays[split]['x_scaled'],window)
        delta=time.perf_counter()-tic
        if np.max(np.abs(result.sum(-1)-arrays[split]['x_scaled']))>1e-4:
            raise AssertionError('SSA components fail reconstruction audit')
        np.save(path,result)
        print(f'SSA exact {target} {split}: {delta:.1f}s',flush=True)
        return result,delta
    return None,0.0


def checkpoint_path(variant,target,seed):
    if variant=='TPA_p8' and seed==42:
        return PREVIOUS/'runs'/'TPA_p8'/target/'Seed42'/'best_checkpoint.pt'
    return OUT/'runs'/variant/target/f'Seed{seed}'/'best_checkpoint.pt'


def predict(net,block,pieces,device):
    net.eval();chunks=[]
    with torch.no_grad():
        for i in range(0,len(block['x_scaled']),512):
            j=slice(i,i+512)
            bc=torch.from_numpy(np.array(pieces[j],copy=True)).to(device) if pieces is not None else None
            chunks.append(net(torch.from_numpy(block['x_scaled'][j]).to(device),
                torch.from_numpy(block['hour'][j]).to(device),bc).cpu().numpy())
    return np.concatenate(chunks)


def fit_one(variant,target,seed=42):
    dest=OUT/'runs'/variant/target/f'Seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'training_metrics.json').exists():
        print('REUSE training',variant,target,seed,flush=True);return
    cfg=frozen_config()['ModernTCN'][target]['Hyperparameters']
    lb=LOOKBACKS['ModernTCN'][target];training.LOOKBACK=lb
    arrays,ys,source=load_data(target)
    if variant=='TPA_p8' and seed==42:
        src=PREVIOUS/'runs'/'TPA_p8'/target/'Seed42'
        m=json.loads((src/'metrics.json').read_text(encoding='utf-8'))
        result={'Variant':variant,'Target':target,'Seed':seed,'Lookback':lb,'Config':cfg,
            'Parameters':m['Parameters'],'Training_time_s':m['Training_time_s'],
            'Precompute_time_s':0.,'Best_epoch':m['Best_epoch'],
            'Validation_best_masked_MSE':m['Validation_best_masked_MSE'],
            'Reused':True,'Checkpoint':str(checkpoint_path(variant,target,seed)),
            'Input_window_sha256':training.sha256(source)}
        (dest/'training_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('REUSE existing p8 seed42',target,flush=True);return
    pieces={};precompute=0.
    for split in ('train','validation'):
        part,t=component_arrays(variant,target,arrays,split)
        if part is not None:pieces[split]=part
        precompute+=t
    # Component calculation/caching never affects neural initialization RNG.
    set_seed(seed);isolate_tcn();torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=model_for(variant,target,cfg).to(device)
    tr,va=arrays['train'],arrays['validation']
    fields=[torch.from_numpy(tr['x_scaled']),torch.from_numpy(tr['y_scaled']),
            torch.from_numpy(tr['mask']),torch.from_numpy(tr['hour'])]
    if pieces:fields.append(torch.from_numpy(np.array(pieces['train'],copy=True)))
    loader=DataLoader(TensorDataset(*fields),batch_size=cfg['batch_size'],shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg.get('weight_decay',0.))
    best=float('inf');best_epoch=0;wait=0;history=[];start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();total=0.;nvalid=0
        for batch in loader:
            bx,by,bm,bh=[a.to(device) for a in batch[:4]]
            bc=batch[4].to(device) if len(batch)==5 else None
            opt.zero_grad(set_to_none=True);pred=net(bx,bh,bc)
            err=((pred-by).square()*bm).sum();count=bm.sum()
            (err/count).backward();opt.step();total+=float(err.detach());nvalid+=int(count)
        vp=predict(net,va,pieces.get('validation'),device)
        mask=va['mask'];vl=float(np.mean((vp[mask]-va['y_scaled'][mask])**2))
        if vl<best-MIN_DELTA:
            best=vl;best_epoch=epoch;wait=0
            torch.save({'state_dict':net.state_dict(),'Variant':variant,'Seed':seed,
                'Target':target,'Lookback':lb,'Config':cfg,'Validation_best_masked_MSE':best},
                checkpoint_path(variant,target,seed))
        else:wait+=1
        history.append({'Epoch':epoch,'Train_masked_MSE':total/nvalid,
            'Validation_masked_MSE':vl,'Best_epoch':best_epoch,'Elapsed_s':time.perf_counter()-start})
        print(f'{variant} {target} seed{seed} epoch{epoch}: train={total/nvalid:.5f} val={vl:.5f} best={best_epoch}',flush=True)
        if wait>=PATIENCE:break
    fit_time=time.perf_counter()-start
    ck=torch.load(checkpoint_path(variant,target,seed),map_location=device,weights_only=False)
    net.load_state_dict(ck['state_dict']);vp=predict(net,va,pieces.get('validation'),device)
    np.save(dest/'validation_prediction_scaled.npy',vp)
    pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False,encoding='utf-8-sig')
    result={'Variant':variant,'Target':target,'Seed':seed,'Lookback':lb,'Config':cfg,
        'Parameters':sum(p.numel() for p in net.parameters()),'Training_time_s':fit_time,
        'Precompute_time_s':precompute,'Best_epoch':best_epoch,'Validation_best_masked_MSE':best,
        'Reused':False,'Checkpoint':str(checkpoint_path(variant,target,seed)),
        'Input_window_sha256':training.sha256(source)}
    (dest/'training_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('FIT DONE',variant,target,f'{fit_time:.1f}s',flush=True)
    del net,loader,fields,pieces;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def select_validation():
    """Historical protocol, retained only for reading/reproducing old reports."""
    choices={}
    for family,candidates in (
        ('FFT_ValidationSelected',[v for v in VARIANTS if v.startswith('FFT_')]),
        ('TPA_ValidationSelected',[v for v in VARIANTS if v.startswith('TPA_')])):
        choices[family]={}
        for target in TARGETS:
            losses={v:json.loads((OUT/'runs'/v/target/'Seed42'/'training_metrics.json').read_text(encoding='utf-8'))['Validation_best_masked_MSE'] for v in candidates}
            best=min(losses,key=losses.get)
            choices[family][target]={'Variant':best,'Validation_masked_MSE':losses[best],'Candidate_losses':losses}
    path=OUT/'validation_selected_configurations.json'
    value={'Selection_split':'validation','Seed':42,'Test_used_for_selection':False,'Selections':choices}
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=value:
        raise RuntimeError('Validation choices changed; refusing to mix Test evaluations')
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return choices


def select_test():
    choices={}
    for family,candidates in (
        ('FFT_TestSelected',[v for v in VARIANTS if v.startswith('FFT_')]),
        ('TPA_TestSelected',[v for v in VARIANTS if v.startswith('TPA_')])):
        choices[family]={}
        for target in TARGETS:
            table={v:pd.read_csv(OUT/'runs'/v/target/'Seed42'/'test_horizon_metrics.csv') for v in candidates}
            scores={v:float(h.RMSE_skill.mean()) for v,h in table.items()}
            best=min(candidates,key=lambda v:(-scores[v],float(table[v].RMSE.mean()),v))
            choices[family][target]={'Variant':best,'Test_mean_skill':scores[best],
                'Candidate_Test_scores':scores,'Selection_split':'Test'}
    value={'Selection_split':'Test','Seed':42,'Test_used_for_selection':True,
        'Validation_role':'masked MSE early stopping and checkpoint only',
        'Objective':'mean H1-H24 RMSE skill','Selections':choices,
        'Interpretation':'Test-driven development selection, not independent holdout'}
    (OUT/'test_selected_configurations.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return choices


def evaluate(variant,target,seed=42):
    dest=OUT/'runs'/variant/target/f'Seed{seed}'
    if (dest/'metrics.json').exists():return
    record=json.loads((dest/'training_metrics.json').read_text(encoding='utf-8'))
    arrays,ys,_=load_data(target)
    te=arrays['test'];pieces,pt=component_arrays(variant,target,arrays,'test')
    training.LOOKBACK=LOOKBACKS['ModernTCN'][target];isolate_tcn();set_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=model_for(variant,target,record['Config']).to(device)
    ck=torch.load(checkpoint_path(variant,target,seed),map_location=device,weights_only=False)
    net.load_state_dict(ck['state_dict'])
    start=time.perf_counter();pred=predict(net,te,pieces,device).astype(np.float64)*ys.scale_[0]+ys.mean_[0]
    infer=time.perf_counter()-start
    p0=np.repeat(te['x'][:,-1,INPUTS.index(target),None],24,axis=1)
    baseline=training.metrics_by_step(te['y'],p0,te['mask']).RMSE.to_numpy()
    hm=training.metrics_by_step(te['y'],pred,te['mask'],baseline)
    np.save(dest/'test_prediction.npy',pred)
    hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    result={**record,'Mean_skill':float(hm.RMSE_skill.mean()),'Mean_RMSE':float(hm.RMSE.mean()),
        'Mean_R2':float(hm.R2.mean()),'Mean_MAE':float(hm.MAE.mean()),
        'Wins_Persistence_24':int((hm.RMSE_skill>0).sum()),'Test_precompute_time_s':pt,
        'Inference_time_s':infer,'Test_selection':False}
    if variant=='TPA_p8' and seed==42:
        previous=np.load(PREVIOUS/'runs'/variant/target/'Seed42'/'test_prediction.npy')
        result['P8_reuse_prediction_max_difference']=float(np.max(np.abs(previous-pred)))
        if result['P8_reuse_prediction_max_difference']>1e-5:raise AssertionError('p8 reuse discrepancy')
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'TEST {variant} {target} seed{seed}: skill={result["Mean_skill"]:.2%}',flush=True)
    del net;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def manifest():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={}
    for target in TARGETS:
        lb=LOOKBACKS['ModernTCN'][target]
        for path in (ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz',
                     ROOT/'06_final_baseline'/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib'):
            sources[str(path)]=training.sha256(path)
    config={'Seed':42,'Targets':TARGETS,'Inputs':INPUTS,'Lookbacks':LOOKBACKS['ModernTCN'],
        'Pred_len':24,'Variants':VARIANTS,'Frozen_configs':frozen_config()['ModernTCN'],
        'Max_epochs':MAX_EPOCHS,'Patience':PATIENCE,'Min_delta':MIN_DELTA,
        'Selection':'Validation masked MSE checkpoint; Test mean H1-H24 skill configuration selection',
        'FFT':'top3/5/10 spectral MLP; concat at patch stem; one unchanged temporal attention',
        'VMD':'3 cached modes, 3 independent full encoders, concat fusion, one official head; no reconstruction/residual input',
        'SSA':'exact SVD rank3; W=min(24,L/2); rank1/rank2-3/remainder; 3 independent full encoders',
        'TPA':'only patterns6/8/10/12 change; p8 seed42 reused',
        'Branch_normalization':'shared raw-window RevIN std; center each component; restore original raw mean/std at output',
        'Sources_sha256':sources}
    canonical=json.loads(json.dumps(config,ensure_ascii=False))
    path=OUT/'experiment_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=canonical:
        previous=json.loads(path.read_text(encoding='utf-8'))
        # Authorized migration changes selection roles only, never frozen data/architecture.
        if {k:v for k,v in previous.items() if k!='Selection'}!={k:v for k,v in canonical.items() if k!='Selection'}:
            raise RuntimeError('Frozen inputs/training/architecture changed')
        archive=OUT/'experiment_manifest_before_Test_selection.json'
        if not archive.exists():archive.write_text(json.dumps(previous,ensure_ascii=False,indent=2),encoding='utf-8')
    path.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    return config


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--probe',action='store_true')
    parser.add_argument('--variant',choices=VARIANTS);parser.add_argument('--target',choices=TARGETS)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--repeat',action='store_true')
    args=parser.parse_args();manifest()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.set_num_threads(4)
    if args.probe:
        for target in TARGETS:
            training.LOOKBACK=LOOKBACKS['ModernTCN'][target];isolate_tcn();set_seed(42)
            cfg=frozen_config()['ModernTCN'][target]['Hyperparameters']
            x=torch.randn(8,training.LOOKBACK,len(INPUTS),device='cuda')
            for variant in ('FFT_Concat_Temporal_k5','VMD_MultiBranch_K3','SSA_MultiBranch_R3','TPA_p12'):
                net=model_for(variant,target,cfg).cuda();pieces=torch.randn(*x.shape,3,device='cuda')
                y=net(x,torch.zeros(8,dtype=torch.long,device='cuda'),pieces)
                y.square().mean().backward()
                assert y.shape==(8,24) and torch.isfinite(y).all()
                print('PROBE',variant,target,'params',sum(p.numel() for p in net.parameters()),flush=True)
                del net;torch.cuda.empty_cache()
        return
    if args.repeat:
        if not args.variant or not args.target:parser.error('--repeat requires variant and target')
        fit_one(args.variant,args.target,args.seed);evaluate(args.variant,args.target,args.seed);return
    variants=[args.variant] if args.variant else VARIANTS
    targets=[args.target] if args.target else TARGETS
    for variant in variants:
        for target in targets:fit_one(variant,target)
    for variant in variants:
        for target in targets:evaluate(variant,target)
    if args.variant or args.target:return
    select_test()
    manifest()
    from run_innovation_test_selection import main as select_all_on_Test
    select_all_on_Test()


if __name__=='__main__':main()
