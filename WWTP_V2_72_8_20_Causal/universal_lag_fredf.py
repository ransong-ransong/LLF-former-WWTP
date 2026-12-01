"""Backbone-independent target/lag interaction and genuinely masked FreDF.

The interaction kernel generalizes the existing Combined static router. It
accepts retained historical features or native linear lag-view embeddings.
Nominal lag hours describe positions within a past window, not process causes.
"""
import math
import torch
from torch import nn


class LagFeatureInteraction(nn.Module):
    def __init__(self,width,channels,targets,lag_hours=(0,3,6,12)):
        super().__init__();self.width=width;self.channels=channels;self.lag_hours=tuple(lag_hours)
        self.register_buffer('targets',torch.tensor(targets,dtype=torch.long))
        self.register_buffer('aux',torch.tensor([[j for j in range(channels) if j!=i] for i in targets],dtype=torch.long))
        self.bias=nn.Parameter(torch.zeros(len(targets),channels-1,len(lag_hours)))
        self.projection=nn.Linear(width,width)
        nn.init.zeros_(self.projection.weight);nn.init.zeros_(self.projection.bias)

    def delta(self,query,values,valid):
        # query [B,T,D], values [B,T,C-1,K,D]. Same static softmax as Combined.
        logits=self.bias.masked_fill(~valid[None,None,:],float('-inf'))
        weights=logits.flatten(-2).softmax(-1).reshape(len(self.targets),self.channels-1,-1)
        mixed=(weights[None,...,None]*(values-query[:,:,None,None,:])).sum((2,3))
        return self.projection(mixed)

    def forward(self,features,step_hours=1.):
        # Canonical features [B,C,P,D]; fractional positions interpolate native
        # past feature tokens. No input rows, missing values or masks are edited.
        b,c,p,d=features.shape;assert c==self.channels and d==self.width
        offsets=[h/step_hours for h in self.lag_hours]
        valid=torch.tensor([k<=p-1 for k in offsets],device=features.device)
        low=torch.tensor([min(p-1,int(math.floor(k))) for k in offsets],device=features.device)
        high=torch.tensor([min(p-1,int(math.ceil(k))) for k in offsets],device=features.device)
        v0=features[:,self.aux][:,:,:,p-1-low,:]
        if low.equal(high):values=v0
        else:
            fraction=features.new_tensor([k-math.floor(k) for k in offsets])
            v1=features[:,self.aux][:,:,:,p-1-high,:]
            values=v0+(v1-v0)*fraction[None,None,None,:,None]
        query=features[:,self.targets,-1]
        update=self.delta(query,values,valid)
        profile=torch.arange(1,p+1,device=features.device,dtype=features.dtype)/p
        result=features.clone();result[:,self.targets]=result[:,self.targets]+update[:,:,None,:]*profile[None,None,:,None]
        return result

    def variable_tokens(self,features,bank):
        # features [B,C,D]; bank [B,C,K,D] produced with the same native Linear
        # on zero-masked older-history views. Native dropout is applied once.
        assert bank.shape[2]==len(self.lag_hours)
        valid=torch.ones(len(self.lag_hours),device=features.device,dtype=torch.bool)
        update=self.delta(features[:,self.targets],bank[:,self.aux],valid)
        result=features.clone();result[:,self.targets]=result[:,self.targets]+update
        return result


def past_views(history,lag_hours=(0,3,6,12)):
    """[B,C,L] -> [B,C,K,L], zero masks are internal features, not filled data.

    View0 is the full history. For older cutoffs, the available prefix is right
    aligned and missing feature positions are zero. No forecast labels enter.
    """
    views=[]
    for lag in lag_hours:
        assert 0<=lag<history.shape[-1]
        views.append(history if lag==0 else torch.nn.functional.pad(history[...,:-lag],(lag,0)))
    return torch.stack(views,2)


def masked_fredf(pred,true,mask,weight=0.):
    """Original sum of per-target masked MSE + weight*complex rFFT L1.

    FFT uses only complete real-labelled horizons for each target. No fabricated
    labels, new learnable parameters, or inference-time FFT are introduced.
    """
    error=torch.where(mask,pred-true,torch.zeros_like(pred))
    temporal=(error.square().sum((0,1))/mask.sum((0,1)).clamp_min(1)).sum()
    frequency=pred.new_zeros(())
    if weight:
        complete=mask.all(1)
        for j in range(pred.shape[-1]):
            take=complete[:,j]
            if bool(take.any()):
                difference=torch.fft.rfft(pred[take,:,j],dim=1)-torch.fft.rfft(true[take,:,j],dim=1)
                frequency=frequency+difference.abs().mean()
    return temporal+weight*frequency,temporal,frequency
