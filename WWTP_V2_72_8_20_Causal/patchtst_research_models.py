"""Research-backed extensions of the retained native PatchTST.

Official computational blocks are loaded from pinned source snapshots, without
running their CLI/training pipelines. Adapters preserve the native forecasting
interface, frozen scalers, and true-label mask. See the literature/design report
for deviations from each original method and limits on novelty claims.
"""
import ast,math,types,weakref
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import full_innovation_models as M
from budget_innovation_models import zero

ROOT=M.E.ROOT;SOURCES=ROOT/'33_patchtst_research/sources';INDEX=M.INDEX
CURRENT=None


def official(relative,names,extra=None):
    """Import named definitions only; never execute vendor experiment scripts."""
    path=SOURCES/relative;tree=ast.parse(path.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names),(path,names)
    scope=dict(torch=torch,nn=nn,F=F,np=np,trunc_normal_=nn.init.trunc_normal_,
        args=types.SimpleNamespace(adaptive_filter=True),L=types.SimpleNamespace(LightningModule=nn.Module))
    if extra:scope.update(extra)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope


ASBClass=official('emadeldeen24_TSLANet/Forecasting/TSLANet_Forecasting.py',
    ['Adaptive_Spectral_Block'])['Adaptive_Spectral_Block']
ICBClass=official('emadeldeen24_TSLANet/Forecasting/TSLANet_Forecasting.py',['ICB'])['ICB']
FITSClass=official('VEWOXIC_FITS/models/FITS.py',['Model'])['Model']
FANObjects=official('wayne155_FAN/torch_timeseries/normalizations/FAN.py',['main_freq_part','MLPfreq'])


class StableASB(ASBClass):
    def create_adaptive_high_freq_mask(self,spectrum):
        energy=spectrum.abs().square().sum(-1)
        # Same lower median as the official block; deterministic CUDA sort.
        median=energy.sort(dim=1,stable=True).values[:,(energy.shape[1]-1)//2:((energy.shape[1]-1)//2)+1]
        normalized=energy/(median+1e-6)
        mask=((normalized>self.threshold_param).float()-self.threshold_param).detach()+self.threshold_param
        return mask.unsqueeze(-1)


class StaticContextRouter(nn.Module):
    """The successful static context mechanism, with explicit tuning controls."""
    def __init__(self,width,cfg):
        super().__init__();self.lags=cfg['lags'];self.temperature=cfg['temperature']
        self.strength=cfg['interaction_gain'];self.profile=cfg['profile']
        self.bias=nn.Parameter(torch.zeros(4,10,len(self.lags)))
        self.projection=zero(nn.Linear(width,width))
        self.register_buffer('aux',torch.tensor([[j for j in range(11) if j!=i] for i in INDEX]))
    def forward(self,f):
        b,v,d,p=f.shape;features=f.transpose(2,3)
        pos=p-1-torch.tensor(self.lags,device=f.device);valid=pos>=0
        values=features[:,self.aux][:,:,:,pos.clamp_min(0),:]
        query=features[:,INDEX,-1,None,None,:]
        logits=(self.bias/self.temperature).masked_fill(~valid[None,None,:],float('-inf'))
        weights=logits.flatten(-2).softmax(-1).reshape(4,10,-1)
        mixed=(weights[None,...,None]*(values-query)).sum((2,3))
        profile=torch.arange(1,p+1,device=f.device,dtype=f.dtype)/p if self.profile=='ramp' else f.new_ones(p)
        out=features.clone();out[:,INDEX]=out[:,INDEX]+self.strength*self.projection(mixed)[:,:,None,:]*profile[None,None,:,None]
        return out.transpose(2,3)


class LocalDetailBranch(nn.Module):
    """Complete official ICB + temporal residual decoder, bypassing patching.

    This is an adapter, not a reproduction of the whole TSLANet model. It gives
    the joint forecast access to hourly historical detail without another encoder.
    """
    def __init__(self,length,dropout,gate):
        super().__init__();self.icb=ICBClass(11,22,drop=dropout)
        self.head=zero(nn.Linear(length,24))
        self.gate=nn.Parameter(torch.full((24,4),math.log(gate/(1-gate))))
    def forward(self,x):
        centered=x-x[:,-1:]
        detail=self.icb(centered)[:,:,INDEX].transpose(1,2)
        return self.head(detail).transpose(1,2)*self.gate.sigmoid()


class FITSResidual(nn.Module):
    def __init__(self,length,cutoff):
        super().__init__();self.length=length
        assert int(cutoff*(length+24)/length)<=(length+24)//2+1
        self.core=FITSClass(types.SimpleNamespace(seq_len=length,pred_len=24,individual=False,enc_in=4,cut_freq=cutoff))
        self.gain=nn.Parameter(torch.zeros(24,4))
    def forward(self,x):
        forecast,_=self.core(x[:,:,INDEX])
        return self.gain.tanh()*(forecast[:,-24:]-x[:,-1:,INDEX])


class FANAdapter(nn.Module):
    """Official top-k normalization and full 64/128 frequency MLP.

    Loss is adapted only for masked four-target supervision. The unused original
    FAN.weight parameter is omitted; no hidden width reduction is introduced.
    """
    def __init__(self,length,topk):
        super().__init__();self.topk=topk
        self.model_freq=FANObjects['MLPfreq'](length,24,11)
    def forward(self,x):
        residual,main=FANObjects['main_freq_part'](x,self.topk,True)
        predicted=self.model_freq(main.transpose(1,2),x.transpose(1,2)).transpose(1,2)
        return residual,predicted


class PatchResearchModel(nn.Module):
    def __init__(self,family,cfg,length,xs,ys):
        global CURRENT
        super().__init__();assert family=='PatchTST';self.cfg=cfg;self.length=length
        self.base=M.Native(family,cfg['backbone'],length,xs,ys)
        state=torch.get_rng_state();mods=set(cfg['modules'])
        self.register_buffer('ratio',torch.tensor(xs.scale_[INDEX]/[s.scale_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('offset',torch.tensor((xs.mean_[INDEX]-[s.mean_[0] for s in ys])/[s.scale_[0] for s in ys],dtype=torch.float32))
        if 'Lag' in mods:
            class Transform(nn.Module):
                def __init__(self):
                    super().__init__();self.router=StaticContextRouter(cfg['backbone']['d_model'],cfg['router'])
                def forward(self,f):return self.router(f)
            self.base.core.head=nn.Sequential(Transform(),self.base.core.head)
        if 'ASB' in mods:
            self.asb=StableASB(11);self.asb_gain=nn.Parameter(torch.zeros(11))
            if cfg['asb_threshold'] is not None:
                with torch.no_grad():self.asb.threshold_param.fill_(cfg['asb_threshold'])
        if 'Local' in mods:self.local=LocalDetailBranch(length,cfg['local_dropout'],cfg['local_gate'])
        if 'FITS' in mods:self.fits=FITSResidual(length,cfg['cutoff'])
        if 'FAN' in mods:self.fan=FANAdapter(length,cfg['fan_topk'])
        torch.set_rng_state(state);self.aux_log=[];self.loss_stats=[]
        CURRENT=weakref.ref(self)

    def forward(self,x):
        assert x.shape[1:]==(self.length,11)
        z=x
        if hasattr(self,'asb'):z=z+self.asb_gain.tanh()*self.asb(z)
        if hasattr(self,'fan'):
            residual,main=self.fan(z);yres=self.base(residual)
            y=yres+main[:,:,INDEX]*self.ratio
            self.fan_components=(yres,main[:,:,INDEX]*self.ratio)
        else:y=self.base(z)
        if hasattr(self,'local'):y=y+self.local(x)*self.ratio
        if hasattr(self,'fits'):y=y+self.fits(x)*self.ratio
        return y


def loss_terms(net,pred,true,mask):
    """Original time loss + explicitly declared literature-derived auxiliaries."""
    # Keep the audited target-wise masked mean convention even for empty targets.
    count=mask.sum((0,1)).clamp_min(1)
    time_loss=(torch.where(mask,pred-true,torch.zeros_like(pred)).square().sum((0,1))/count).sum()
    frequency=pred.new_zeros(());fan_aux=pred.new_zeros(())
    complete=mask.all(1)
    if net.cfg['frequency_lambda']>0:
        for j in range(4):
            take=complete[:,j]
            if bool(take.any()):
                # Official FreDF complex absolute error, unnormalized rFFT.
                # Select true complete sequences BEFORE FFT; no zero-filled labels.
                difference=torch.fft.rfft(pred[take,:,j],dim=1)-torch.fft.rfft(true[take,:,j],dim=1)
                frequency=frequency+difference.abs().mean()
    if hasattr(net,'fan') and net.cfg['fan_lambda']>0:
        residual_pred,main_pred=net.fan_components
        for j in range(4):
            take=complete[:,j]
            if bool(take.any()):
                physical_input_space=(true[take,:,j]-net.offset[j])/net.ratio[j]
                _,main=FANObjects['main_freq_part'](physical_input_space[:,:,None],net.cfg['fan_topk'],True)
                main_target_space=main[:,:,0]*net.ratio[j]
                fan_aux=fan_aux+F.mse_loss(main_pred[take,:,j],main_target_space)+F.mse_loss(residual_pred[take,:,j],true[take,:,j]-main_target_space)
    total=time_loss+net.cfg['frequency_lambda']*frequency+net.cfg['fan_lambda']*fan_aux
    return total,time_loss,frequency,fan_aux,complete


def training_loss(pred,true,mask):
    net=CURRENT() if CURRENT else None
    assert net is not None,'Missing active model for declared auxiliary losses'
    total,t,f,a,complete=loss_terms(net,pred,true,mask)
    net.loss_stats.append([float(t.detach()),float(f.detach()),float(a.detach()),float(total.detach()),*complete.sum(0).tolist(),len(mask)])
    return total
