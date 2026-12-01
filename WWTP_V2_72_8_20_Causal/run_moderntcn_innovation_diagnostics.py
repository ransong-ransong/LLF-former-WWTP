"""Seed-42, one-factor ModernTCN module diagnostics on frozen V2 data.

This is a research adaptation, not an implementation of SOFTS/FACT/CCM/etc.
The FreDF arm uses the official repository's complex-FFT L1 objective, applied
only to windows whose entire 24-hour label vector is truly observed.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import INPUTS, MAX_EPOCHS, MIN_DELTA, PATIENCE, ROOT, TARGETS
from final_backbone_config import LOOKBACKS
from run_residual_hybrid_diagnostic import frozen_config, frozen_path, isolate_tcn
import run_v2_tuning as training

OUT = ROOT/'13_moderntcn_innovation_diagnostics'
BASE = ROOT/'06_final_baseline'
VARIANTS = ('TargetSparse','AdaptiveMultiKernel','HorizonHeads','FreDF',
            'DynamicKernel','SparseBottleneck','ChannelClustering')
SEED = 42


def sparsemax(scores: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Euclidean projection onto the probability simplex; exact sparse weights."""
    shifted = scores - scores.max(dim=dim, keepdim=True).values
    ordered = shifted.sort(dim=dim, descending=True).values
    ranks = torch.arange(1, scores.size(dim)+1, device=scores.device, dtype=scores.dtype)
    shape = [1]*scores.ndim
    shape[dim] = -1
    ranks = ranks.reshape(shape)
    support = (1 + ranks*ordered) > ordered.cumsum(dim)
    k = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (ordered.cumsum(dim).gather(dim, k-1)-1)/k
    return (shifted-tau).clamp_min(0)


class TargetSparseInteraction(nn.Module):
    """Target-query, auxiliary-key/value sparse patch interaction."""
    def __init__(self, width: int, target_index: int):
        super().__init__()
        self.target_index = target_index
        self.aux = [i for i in range(len(INPUTS)) if i != target_index]
        self.query = nn.Linear(width,width)
        self.key = nn.Linear(width,width)
        self.value = nn.Linear(width,width)
        self.fuse = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))
        self.norm = nn.LayerNorm(width)
        self.strength = nn.Parameter(torch.tensor(0.0))
        self.last_weight = None

    def forward(self, x):
        # x: B, variable, feature, patch
        z = x.permute(0,3,1,2)
        target = z[:,:,self.target_index]
        aux = z[:,:,self.aux]
        score = (self.query(target).unsqueeze(2)*self.key(aux)).sum(-1)/(target.shape[-1]**0.5)
        weight = sparsemax(score,dim=-1)
        merged = (weight.unsqueeze(-1)*self.value(aux)).sum(2)
        update = self.fuse(self.norm(merged))
        target_new = target + torch.tanh(self.strength)*update
        channels = [target_new if i==self.target_index else z[:,:,i] for i in range(len(INPUTS))]
        self.last_weight = weight.detach().mean((0,1))
        return torch.stack(channels,dim=2).permute(0,2,3,1)


class SparseBottleneck(nn.Module):
    """All-channel sparse routing with a strict top-3 communication budget."""
    def __init__(self,width: int, top_k: int = 3):
        super().__init__()
        self.q = nn.Linear(width,width)
        self.k = nn.Linear(width,width)
        self.v = nn.Linear(width,width)
        self.out = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))
        self.norm = nn.LayerNorm(width)
        self.strength = nn.Parameter(torch.tensor(0.0))
        self.top_k=top_k
        self.last_weight=None

    def forward(self,x):
        z=x.permute(0,3,1,2)  # B, patch, variable, width
        q,k=self.q(z),self.k(z)
        score=torch.einsum('bnid,bnjd->bnij',q,k)/(q.shape[-1]**0.5)
        eye=torch.eye(len(INPUTS),device=x.device,dtype=torch.bool).view(1,1,len(INPUTS),len(INPUTS))
        score=score.masked_fill(eye,float('-inf'))
        top=score.topk(self.top_k,dim=-1)
        keep=torch.zeros_like(score,dtype=torch.bool).scatter_(-1,top.indices,True)
        routed=sparsemax(score.masked_fill(~keep,-1e6),dim=-1)
        update=self.out(self.norm(torch.einsum('bnij,bnjd->bnid',routed,self.v(z))))
        self.last_weight=routed.detach().mean((0,1))
        return (z+torch.tanh(self.strength)*update).permute(0,2,3,1)


class ChannelClustering(nn.Module):
    """Sample-conditioned soft cluster assignment and prototype redistribution."""
    def __init__(self,width: int, clusters: int = 4):
        super().__init__()
        self.assignment=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,clusters))
        self.value=nn.Linear(width,width)
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,width))
        self.strength=nn.Parameter(torch.tensor(0.0))
        self.last_weight=None

    def forward(self,x):
        z=x.permute(0,3,1,2)  # B,N,M,D
        assignment=self.assignment(z.mean(1)).softmax(-1)  # B,M,K
        v=self.value(z)
        proto=torch.einsum('bmk,bnmd->bnkd',assignment,v)
        proto=proto/assignment.sum(1).clamp_min(1e-6)[:,None,:,None]
        update=torch.einsum('bmk,bnkd->bnmd',assignment,proto)
        self.last_weight=assignment.detach().mean(0)
        return (z+torch.tanh(self.strength)*self.out(update)).permute(0,2,3,1)


class KernelExperts(nn.Module):
    """Three complete official reparameterizable convolution experts."""
    def __init__(self,block,variant: str,width: int,base_kernel: int):
        super().__init__()
        from models.ModernTCN import ReparamLargeKernelConv
        channels=len(INPUTS)*width
        def fresh(kernel):
            return ReparamLargeKernelConv(channels,channels,kernel_size=kernel,stride=1,
                groups=channels,small_kernel=min(5,kernel),small_kernel_merged=False,nvars=len(INPUTS))
        self.variant=variant
        if variant=='AdaptiveMultiKernel':
            self.kernels=(3,7,base_kernel)
            self.experts=nn.ModuleList([fresh(3),fresh(7),block.dw])
        else:
            self.kernels=(base_kernel,)*3
            self.experts=nn.ModuleList([block.dw,copy.deepcopy(block.dw),copy.deepcopy(block.dw)])
        self.gate=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width),nn.GELU(),nn.Linear(width,3))
        self.width=width
        self.last_weight=None

    def forward(self,x):
        b,c,n=x.shape
        context=x.reshape(b,len(INPUTS),self.width,n).mean((1,3))
        weight=self.gate(context).softmax(-1)
        branches=torch.stack([conv(x) for conv in self.experts],dim=1)
        self.last_weight=weight.detach().mean(0)
        return (weight[:,:,None,None]*branches).sum(1)


class HorizonHeads(nn.Module):
    """Three full heads for H1-4, H5-12, H13-24, same encoder features."""
    def __init__(self,nf: int):
        super().__init__()
        self.heads=nn.ModuleList([nn.Sequential(nn.LayerNorm(nf),nn.Linear(nf,nf),
            nn.GELU(),nn.Linear(nf,h)) for h in (4,8,12)])

    def forward(self,x):
        flat=x.flatten(-2)
        return torch.cat([head(flat) for head in self.heads],dim=-1)


class InnovationForecast(nn.Module):
    def __init__(self,target: str,cfg: dict,variant: str):
        super().__init__()
        self.variant=variant
        self.base=training.Forecast24('ModernTCN',target,cfg)
        core=self.base.net.model
        width=int(cfg['width'])
        if variant in ('TargetSparse','SparseBottleneck','ChannelClustering'):
            self.module={'TargetSparse':lambda:TargetSparseInteraction(width,INPUTS.index(target)),
                         'SparseBottleneck':lambda:SparseBottleneck(width),
                         'ChannelClustering':lambda:ChannelClustering(width)}[variant]()
            # This hook receives B,M,D,N immediately after the official patch stem.
            core.stages[0].register_forward_pre_hook(lambda stage,args:(self.module(args[0]),))
        elif variant in ('AdaptiveMultiKernel','DynamicKernel'):
            block=core.stages[0].blocks[0]
            block.dw=KernelExperts(block,variant,width,int(cfg['kernel']))
            self.module=block.dw
        elif variant=='HorizonHeads':
            core.head=HorizonHeads(core.head_nf)
            self.module=core.head
        elif variant=='FreDF':
            self.module=nn.Identity()
        else:
            raise ValueError(variant)

    def forward(self,x,hour):
        return self.base(x,hour)


def load_data(target: str):
    lb=LOOKBACKS['ModernTCN'][target]
    path=ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz'
    with np.load(path) as z:
        raw={s:{k:z[f'{s}_{k}'] for k in ('x','y','mask','hour','anchor_pos')}
             for s in ('train','validation','test')}
    scaler=joblib.load(BASE/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib')
    xs,ys=scaler['input_scaler'],scaler['target_scaler']
    arrays={}
    for split,r in raw.items():
        x=xs.transform(r['x'].reshape(-1,len(INPUTS))).reshape(r['x'].shape).astype(np.float32)
        y=np.zeros(r['y'].shape,dtype=np.float32)
        y[r['mask']]=((r['y'][r['mask']]-ys.mean_[0])/ys.scale_[0]).astype(np.float32)
        arrays[split]={**r,'x_scaled':x,'y_scaled':y}
    return arrays,ys,path


def manifest():
    frozen=frozen_config()['ModernTCN']
    sources=[BASE/'frozen_final_configurations.json',ROOT/'config.py',ROOT/'run_v2_tuning.py',
             ROOT/'run_moderntcn_innovation_diagnostics.py',
             ROOT.parent/'WWTP_V1_Causal'/'third_party'/'ModernTCN_official'/'ModernTCN-Long-term-forecasting'/'models'/'ModernTCN.py']
    for target in TARGETS:
        lb=LOOKBACKS['ModernTCN'][target]
        assert frozen[target]['Lookback']==lb
        sources += [ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz',
                    BASE/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib',
                    frozen_path('ModernTCN',target)/'best_checkpoint.pt',
                    frozen_path('ModernTCN',target)/'test_prediction.npy']
    value={'seed':SEED,'variants':VARIANTS,'targets':TARGETS,'inputs':INPUTS,
           'lookbacks':LOOKBACKS['ModernTCN'],'pred_len':24,
           'hyperparameters':{t:frozen[t]['Hyperparameters'] for t in TARGETS},
           'training':'same frozen Adam learning rate/batch/weight decay, epochs/patience; no search',
           'selection':'validation original-mask scaled time-MSE; Test evaluation only',
           'FreDF':'official complex rFFT L1 added to masked time MSE; complete-label rows only; lambda=1; validation unchanged',
           'multikernel':'three full reparameterizable experts at original large-kernel location; 3,7,frozen kernel; frozen patch size',
           'dynamic_kernel':'three full same-size reparameterizable experts with input-conditioned weights',
           'target_sparse':'target-query patch-level sparsemax over 10 auxiliaries after patch embedding',
           'sparse_bottleneck':'all-channel patch-level top3 sparsemax routing',
           'channel_clustering':'sample-conditioned 4 soft clusters after patch embedding',
           'sources':{str(p):training.sha256(p) for p in sources}}
    OUT.mkdir(exist_ok=True)
    file=OUT/'experiment_manifest.json'
    if file.exists() and json.loads(file.read_text(encoding='utf-8'))!=json.loads(json.dumps(value)):
        raise RuntimeError('Frozen data, baseline, source or protocol changed; refusing mixed results')
    file.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return value


def batches_predict(net,x,hour,device):
    net.eval();chunks=[]
    with torch.no_grad():
        for i in range(0,len(x),512):
            chunks.append(net(torch.from_numpy(x[i:i+512]).to(device),
                              torch.from_numpy(hour[i:i+512]).to(device)).cpu().numpy())
    return np.concatenate(chunks)


def run_one(variant: str,target: str):
    dest=OUT/'runs'/variant/target
    if (dest/'metrics.json').exists():
        print(f'SKIP {variant} {target}',flush=True);return
    dest.mkdir(parents=True,exist_ok=True)
    frozen=frozen_config()['ModernTCN'][target]
    cfg=frozen['Hyperparameters'];lb=LOOKBACKS['ModernTCN'][target]
    arrays,ys,window_path=load_data(target)
    training.LOOKBACK=lb
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED);torch.set_num_threads(4)
    isolate_tcn()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=InnovationForecast(target,cfg,variant).to(device)
    tr,va,te=(arrays[s] for s in ('train','validation','test'))
    gen=torch.Generator().manual_seed(SEED)
    loader=DataLoader(TensorDataset(torch.from_numpy(tr['x_scaled']),torch.from_numpy(tr['y_scaled']),
        torch.from_numpy(tr['mask']),torch.from_numpy(tr['hour'])),batch_size=int(cfg['batch_size']),
        shuffle=True,generator=gen)
    opt=torch.optim.Adam(net.parameters(),lr=float(cfg['lr']),weight_decay=float(cfg.get('weight_decay',0.)))
    v={k:torch.from_numpy(va[k]).to(device) for k in ('x_scaled','y_scaled','mask','hour')}
    history=[];best=float('inf');best_epoch=0;wait=0;start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();err_sum=0.;count_sum=0;fft_sum=0.;fft_rows=0
        for bx,by,bm,bh in loader:
            bx,by,bm,bh=(z.to(device) for z in (bx,by,bm,bh))
            opt.zero_grad(set_to_none=True)
            pred=net(bx,bh)
            err=((pred-by).square()*bm).sum();count=bm.sum()
            loss=err/count
            if variant=='FreDF':
                complete=bm.all(dim=1)
                if complete.any():
                    freq=(torch.fft.rfft(pred[complete],dim=1)-torch.fft.rfft(by[complete],dim=1)).abs().mean()
                    loss=loss+freq
                    fft_sum+=float(freq.detach())*int(complete.sum());fft_rows+=int(complete.sum())
            loss.backward();opt.step()
            err_sum+=float(err.detach());count_sum+=int(count)
        net.eval();val_sum=0.;val_count=0
        with torch.no_grad():
            for i in range(0,len(v['x_scaled']),512):
                j=slice(i,i+512);pred=net(v['x_scaled'][j],v['hour'][j])
                mask=v['mask'][j]
                val_sum+=float((((pred-v['y_scaled'][j]).square())*mask).sum())
                val_count+=int(mask.sum())
        val_loss=val_sum/val_count
        if val_loss<best-MIN_DELTA:
            best=val_loss;best_epoch=epoch;wait=0
            torch.save({'state_dict':net.state_dict(),'Target':target,'Variant':variant,'Seed':SEED,
                'Lookback':lb,'Hyperparameters':cfg,'Validation_best_masked_MSE':best,
                'Input_window_sha256':training.sha256(window_path)},dest/'best_checkpoint.pt')
        else:wait+=1
        history.append({'Epoch':epoch,'Train_masked_time_MSE':err_sum/count_sum,
            'Train_frequency_L1':fft_sum/max(fft_rows,1) if variant=='FreDF' else np.nan,
            'Validation_masked_time_MSE':val_loss,'Best_epoch':best_epoch,
            'Elapsed_s':time.perf_counter()-start})
        print(f'{variant} {target} epoch {epoch}: Train={err_sum/count_sum:.5f} Val={val_loss:.5f} Best={best_epoch}',flush=True)
        if wait>=PATIENCE:break
    train_time=time.perf_counter()-start
    ck=torch.load(dest/'best_checkpoint.pt',map_location=device,weights_only=False)
    net.load_state_dict(ck['state_dict'])
    start=time.perf_counter()
    scaled_pred=batches_predict(net,te['x_scaled'],te['hour'],device)
    infer_time=time.perf_counter()-start
    raw_pred=scaled_pred.astype(np.float64)*ys.scale_[0]+ys.mean_[0]
    np.save(dest/'test_prediction.npy',raw_pred)
    baseline=np.repeat(te['x'][:,-1,INPUTS.index(target),None],24,axis=1)
    persist=training.metrics_by_step(te['y'],baseline,te['mask']).RMSE.to_numpy()
    hm=training.metrics_by_step(te['y'],raw_pred,te['mask'],persist)
    hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False,encoding='utf-8-sig')
    weights=net.module.last_weight.cpu().numpy().tolist() if hasattr(net.module,'last_weight') and net.module.last_weight is not None else None
    result={'Variant':variant,'Target':target,'Seed':SEED,'Lookback':lb,'Hyperparameters':cfg,
        'Parameters':sum(p.numel() for p in net.parameters()),'Trainable_parameters':sum(p.numel() for p in net.parameters() if p.requires_grad),
        'Train_windows':len(tr['x']),'Validation_windows':len(va['x']),'Test_windows':len(te['x']),
        'Best_epoch':best_epoch,'Validation_best_masked_MSE':best,'Training_time_s':train_time,
        'Inference_time_s':infer_time,'Test_mean_skill':float(hm.RMSE_skill.mean()),
        'Test_mean_MAE':float(hm.MAE.mean()),'Test_mean_RMSE':float(hm.RMSE.mean()),
        'Test_mean_R2':float(hm.R2.mean()),'Wins_Persistence_24':int((hm.RMSE_skill>0).sum()),
        'Interaction_weight_mean':weights,'Test_selection':False}
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'DONE {variant} {target}: skill={result["Test_mean_skill"]:.2%}, time={train_time:.1f}s',flush=True)
    del net
    if device.type=='cuda':torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=VARIANTS)
    parser.add_argument('--target',choices=TARGETS)
    parser.add_argument('--manifest-only',action='store_true')
    args=parser.parse_args()
    manifest()
    if args.manifest_only:return
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    for variant in ([args.variant] if args.variant else VARIANTS):
        for target in ([args.target] if args.target else TARGETS):
            run_one(variant,target)
    manifest()


if __name__=='__main__':main()
