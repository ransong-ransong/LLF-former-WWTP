"""Forecast-origin-causal additions to the seven retained native backbones.

The native normalization, encoder, head and output units are retained. New
residuals are zero initialized. A is family-specific; B is a short-horizon
calibrator. S is a separate Train-only sampling strategy in the runner.
"""
import math
import types
import torch
from torch import nn
from torch.nn import functional as F
import full_innovation_models as M

INDEX=M.INDEX


def zero(module):
    nn.init.zeros_(module.weight)
    if module.bias is not None:nn.init.zeros_(module.bias)
    return module


def history_stats(x):
    """[B,L,4] -> six causal, target-wise local level/change descriptors."""
    dx=x[:,1:]-x[:,:-1]
    return torch.stack((x[:,-1]-x.mean(1),x[:,-1]-stable_median(x[:,-3:]),
                        x[:,-3:].std(1,unbiased=False),x.std(1,unbiased=False),
                        stable_median(dx[:,-3:]),stable_median(dx[:,-6:])), -1)


def stable_median(x):
    # torch.median(dim=...) CUDA backward is not deterministic. Stable sorting
    # retains the lower-median convention without changing the frozen RNG policy.
    return x.sort(dim=1,stable=True).values[:,(x.shape[1]-1)//2]


class ShortChangeCalibration(nn.Module):
    """108 parameters; only H1-H3 get a direct bounded residual correction."""
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(6,8),nn.Tanh(),nn.Linear(8,3))
        self.target_bias=nn.Parameter(torch.zeros(4,3))
        self.slope=nn.Parameter(torch.zeros(4,3))
        self.strength=nn.Parameter(torch.zeros(()))

    def forward(self,history,y):
        stat=history_stats(history)
        gate=(self.gate(stat)+self.target_bias).sigmoid().transpose(1,2)
        local=history[:,-1,None,:]+torch.arange(1,4,device=y.device)[None,:,None]*self.slope.tanh().T*stat[:,:,4][:,None]
        delta=.25*self.strength.tanh()*gate*(local-y[:,:3])
        return torch.cat((y[:,:3]+delta,y[:,3:]),1)


class TargetLagRouter(nn.Module):
    """Route existing target/auxiliary patch features, without a second encoder.

    Input [B,11,P,D]. Values come from same/past *historical* patches. Native
    patch encoders may already mix the full historical window; no claim of
    autoregressive causality inside that window is made.
    """
    def __init__(self,width,step,mode='dynamic'):
        super().__init__();self.step=max(1,step);self.mode=mode
        self.lags=sorted({math.ceil(h/self.step) for h in (0,1,3,6,12)})
        self.bias=nn.Parameter(torch.zeros(4,10,len(self.lags)))
        self.projection=zero(nn.Linear(width,width))
        self.register_buffer('aux',torch.tensor([[j for j in range(11) if j!=i] for i in INDEX]))

    def forward(self,f):
        b,v,p,d=f.shape
        lag=torch.tensor(self.lags,device=f.device)
        pos=p-1-lag
        valid=pos>=0
        if self.mode=='no_lag':valid=valid & (lag==0)
        # Reuse K existing historical tokens. Avoid the much larger P*K*11
        # repeated key tensor and extra per-patch projection/backward work.
        values=f[:,self.aux][:,:,:,pos.clamp_min(0),:]
        query=f[:,INDEX,-1,None,None,:]
        similarity=(F.normalize(query,dim=-1)*F.normalize(values,dim=-1)).sum(-1)
        if self.mode=='static':similarity=similarity*0
        logits=similarity+self.bias[None]
        logits=logits.masked_fill(~valid[None,None,None,:],float('-inf'))
        weights=logits.flatten(-2).softmax(-1).reshape(b,4,10,-1)
        mixed=(weights[...,None]*(values-query)).sum((2,3))
        profile=torch.arange(1,p+1,device=f.device,dtype=f.dtype)/p
        result=f.clone();result[:,INDEX]=f[:,INDEX]+self.projection(mixed)[:,:,None,:]*profile[None,None,:,None]
        return result


class InvertedLagEmbedding(nn.Module):
    """Lag-conditioned routing of the original whole-window variable tokens."""
    def __init__(self,original,width,length,mode='dynamic'):
        super().__init__();self.original=original;self.mode=mode
        self.lags=[h for h in (0,1,3,6,12) if h<length]
        self.bias=nn.Parameter(torch.zeros(4,10,len(self.lags)))
        self.projection=zero(nn.Linear(width,width))
        self.register_buffer('aux',torch.tensor([[j for j in range(11) if j!=i] for i in INDEX]))

    def forward(self,x,mark):
        f=self.original(x,mark);scores=[]
        for lag in self.lags:
            target=x[:,lag:,INDEX].transpose(1,2)
            auxiliary=x[:,:x.shape[1]-lag,self.aux].permute(0,2,3,1)
            target=F.normalize(target-target.mean(-1,keepdim=True),dim=-1)
            auxiliary=F.normalize(auxiliary-auxiliary.mean(-1,keepdim=True),dim=-1)
            scores.append((target[:,:,None]*auxiliary).sum(-1))
        similarity=torch.stack(scores,-1)
        if self.mode=='static':similarity=similarity*0
        logits=similarity+self.bias
        if self.mode=='no_lag':logits=logits.masked_fill(torch.tensor(self.lags,device=x.device)[None,None,None]!=0,float('-inf'))
        weights=logits.flatten(-2).softmax(-1).reshape(len(x),4,10,-1)
        # Lag determines routing; values remain the existing whole-window tokens.
        mixed=(weights.sum(-1)[...,None]*(f[:,self.aux]-f[:,INDEX,None])).sum(2)
        result=f.clone();result[:,INDEX]=f[:,INDEX]+self.projection(mixed)
        return result


class SpectralConditioner(nn.Module):
    """Three complex band adjustments, conditioned on each target's past state."""
    def __init__(self,length,mode):
        super().__init__();self.mode=mode
        self.weight=nn.Parameter(torch.zeros(4,3,6))
        self.bias=nn.Parameter(torch.zeros(4,6))
        band=torch.arange(length//2+1)*3//(length//2+1)
        self.register_buffer('basis',F.one_hot(band.clamp_max(2),3).float().T)

    def forward(self,x):
        stat=history_stats(x[:,:,INDEX])[:,:,[0,3,4]]
        if self.mode=='static':stat=stat*0
        coef=(torch.einsum('bvi,vij->bvj',stat,self.weight)+self.bias).reshape(-1,4,3,2).tanh()*.1
        return torch.einsum('bvk,kf->bvf',torch.complex(coef[...,0],coef[...,1]),self.basis.to(torch.complex64))


class ExistingScaleRouter(nn.Module):
    """Route the native scale predictions; initial softmax*S equals native sum."""
    def __init__(self,n,mode):
        super().__init__();self.n=n;self.mode=mode
        self.bias=nn.Parameter(torch.zeros(24,4,n))
        self.weight=nn.Parameter(torch.zeros(4,3,n))

    def forward(self,x):
        stat=history_stats(x[:,:,INDEX])[:,:,[0,3,4]]
        if self.mode=='static':stat=stat*0
        adjustment=torch.einsum('bvi,vis->bvs',stat,self.weight)
        return (self.bias[None]+adjustment[:,None]).softmax(-1)*self.n


class MomentumCorrection(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.zeros(4,24,3))
    def forward(self,h):
        dx=h[:,1:]-h[:,:-1]
        features=torch.stack((dx[:,-1],stable_median(dx[:,-3:]),stable_median(dx[:,-6:])), -1)
        return torch.einsum('bvk,vhk->bhv',features,self.weight)


class CapacityControl(nn.Module):
    """Exactly matched active coefficients on fixed historical features.

    Plain linear residual control, not another mechanism or an unused parameter
    padding trick. Every coefficient affects one output via a deterministic
    fixed projection of the historical inputs. The buffer is not learned.
    """
    def __init__(self,length,count):
        super().__init__();self.count=count;rank=math.ceil(count/96)
        g=torch.Generator().manual_seed(20261015)
        self.register_buffer('features',torch.randn(length*11,rank,generator=g)/math.sqrt(length*11))
        self.weight=nn.Parameter(torch.zeros(count))
    def forward(self,x):
        f=torch.tanh(x.flatten(1)@self.features)
        # Padding is fixed zero, never a parameter. One GEMM replaces a Python
        # loop over random features and every learned coefficient stays active.
        weights=F.pad(self.weight,(0,self.features.shape[1]*96-self.count)).reshape(-1,96)
        return (f@weights).reshape(-1,24,4)


class BudgetModel(nn.Module):
    def __init__(self,family,cfg,length,xs,ys):
        super().__init__();self.family=family;self.length=length
        self.base=M.Native(family,cfg['backbone'],length,xs,ys)
        state=torch.get_rng_state()
        self.register_buffer('ratio',torch.tensor(xs.scale_[INDEX]/[s.scale_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('offset',torch.tensor((xs.mean_[INDEX]-[s.mean_[0] for s in ys])/[s.scale_[0] for s in ys],dtype=torch.float32))
        variant=cfg['variant'];flags=variant.split('_')[0]
        a=flags in ('A','AB');b=flags in ('B','AB')
        mode='no_lag' if 'NoLag' in variant else 'static' if 'Static' in variant else 'dynamic'
        if variant=='Capacity':
            self.control=CapacityControl(length,cfg['capacity_parameters']);a=b=False
        if b:self.short=ShortChangeCalibration()
        core=self.base.core;bp=cfg['backbone']
        if a and family in ('PatchTST','ModernTCN','CMamba'):
            width=bp.get('d_model',bp.get('width'))
            step=max(1,bp.get('patch_len',bp.get('patch_size'))//2)
            if family=='PatchTST':
                class Transform(nn.Module):
                    def __init__(self):
                        super().__init__();self.router=TargetLagRouter(width,step,mode)
                    def forward(self,f):return self.router(f.transpose(2,3)).transpose(2,3)
                core.head=nn.Sequential(Transform(),core.head)
            elif family=='ModernTCN':
                enc=core.encoder;enc.target_router=TargetLagRouter(width,step,mode);original=enc.forward_feature
                def feature(this,x):return this.target_router(original(x).transpose(2,3)).transpose(2,3)
                enc.forward_feature=types.MethodType(feature,enc)
            else:
                last=core.encoder.layers[-1]
                last.GDDMLP=nn.Sequential(last.GDDMLP,TargetLagRouter(width,step,mode))
        elif a and family=='iTransformer':
            core.enc_embedding=InvertedLagEmbedding(core.enc_embedding,bp['d_model'],length,mode)
        elif a and family=='TimeEmb':
            assert not core.use_revin and not core.use_hour_index and not core.use_day_index
            core.conditioner=SpectralConditioner(length,mode)
            def forward(this,x,hour,day=None):
                spectrum=torch.fft.rfft(x.transpose(1,2),dim=-1,norm='ortho')
                filtered=spectrum*torch.fft.rfft(this.w,dim=-1,norm='ortho')
                filtered=filtered.clone();filtered[:,INDEX]=filtered[:,INDEX]+spectrum[:,INDEX]*this.conditioner(x)
                return this.model(torch.fft.irfft(filtered,n=length,dim=-1,norm='ortho')).transpose(1,2)
            core.forward=types.MethodType(forward,core)
        elif a and family=='TimeMixer':
            core.scale_router=ExistingScaleRouter(bp['down_sampling_layers']+1,mode)
            original=core.future_multi_mixing
            def future(this,batch,enc,xlist):
                values=original(batch,enc,xlist);weights=this.scale_router(this.historical_input)
                result=[]
                for i,value in enumerate(values):
                    z=value.clone();z[:,:,INDEX]=z[:,:,INDEX]*weights[:,:,:,i];result.append(z)
                return result
            core.future_multi_mixing=types.MethodType(future,core)
        elif a and family=='DLinear_shared':self.momentum=MomentumCorrection()
        torch.set_rng_state(state)

    def forward(self,x):
        assert x.shape[1:]==(self.length,11)
        if self.family=='TimeMixer' and hasattr(self.base.core,'scale_router'):self.base.core.historical_input=x
        y=self.base(x)
        history=x[:,:,INDEX]*self.ratio+self.offset
        if hasattr(self,'momentum'):y=y+self.momentum(history)
        if hasattr(self,'short'):y=self.short(history,y)
        if hasattr(self,'control'):y=y+self.control(x)
        return y
