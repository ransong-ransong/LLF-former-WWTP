"""Residual pattern modelling, low-rank output interaction and component stems.

Uses the existing official ModernTCN and existing convolutional TPA pattern bank
design. A TPA update is a context delta, not F+delta: residual injection never
adds the identity twice. Every transform is local to a past input window.
"""
import math
import numpy as np
import torch
from torch import nn
import run_v2_tuning as training
from config import INPUTS, TARGETS


class ResidualTPA(nn.Module):
    def __init__(self, width, patterns, gate='raw_zero', topk=0):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.patterns=nn.Conv1d(width,width*patterns,3,padding=1)
        self.query=nn.Linear(width,width)
        self.out=nn.Linear(width,width)
        self.count=patterns;self.topk=topk;self.gate_kind=gate
        initial=math.log(.075/.925) if gate=='sigmoid_small' else 0.
        self.gamma=nn.Parameter(torch.tensor(initial))
        if topk:
            self.frequency_gate=nn.Sequential(nn.Linear(6+2*topk,max(16,width//2)),
                nn.GELU(),nn.Linear(max(16,width//2),1))
            nn.init.zeros_(self.frequency_gate[-1].weight)
            nn.init.zeros_(self.frequency_gate[-1].bias)
        self.spectral_descriptor=None;self.last={}

    def effective_gamma(self):
        if self.gate_kind=='sigmoid_small':return self.gamma.sigmoid()
        if self.gate_kind=='existing_tanh':return self.gamma.tanh()
        return self.gamma

    def condition(self,x):
        if not self.topk:return
        n=x.shape[1];spectrum=torch.fft.rfft(x,dim=1).abs()/n
        non_dc=spectrum[:,1:].transpose(1,2)
        power=non_dc.square();total=power.sum(-1,keepdim=True).clamp_min(1e-8)
        k=min(self.topk,non_dc.shape[-1])
        values,indices=non_dc.topk(k,dim=-1)
        if k<self.topk:
            values=nn.functional.pad(values,(0,self.topk-k))
            indices=nn.functional.pad(indices,(0,self.topk-k))
        low=power[...,:min(3,power.shape[-1])].sum(-1,keepdim=True)
        dominant=non_dc.argmax(-1,keepdim=True)+1
        dc=spectrum[:,0].unsqueeze(-1)
        self.spectral_descriptor=torch.cat([
            torch.log1p(dc),torch.log1p(low),torch.log1p(values),values.square()/total,
            low/total,dominant/non_dc.shape[-1],dominant/n,torch.log1p(total)],dim=-1)

    def forward(self,x):
        b,m,d,n=x.shape
        z=x.permute(0,1,3,2).reshape(b*m,n,d);zn=self.norm(z)
        bank=self.patterns(zn.transpose(1,2)).mean(-1).reshape(b*m,self.count,d)
        weight=(bank*self.query(zn[:,-1])[:,None]).sum(-1).softmax(-1)
        delta=self.out((weight[...,None]*bank).sum(1))[:,None]
        gamma=self.effective_gamma()
        self.last={'pattern_weights':weight.detach().reshape(b,m,self.count),
                   'gamma_global':gamma.detach().reshape(1)}
        if self.topk:
            sample=self.frequency_gate(self.spectral_descriptor).sigmoid().reshape(b*m,1,1)
            delta=sample*delta
            self.last.update(gamma_sample=sample.detach().reshape(b,m),
                             spectral_features=self.spectral_descriptor.detach())
        z=z+gamma*delta
        return z.reshape(b,m,n,d).permute(0,1,3,2)


class LowRankHorizonMixer(nn.Module):
    def __init__(self,rank):
        super().__init__()
        self.U=nn.Parameter(torch.empty(24,rank));self.V=nn.Parameter(torch.empty(24,rank))
        nn.init.xavier_uniform_(self.U);nn.init.xavier_uniform_(self.V)
        self.beta=nn.Parameter(torch.tensor(0.))

    def forward(self,y):
        return y+self.beta*((y@self.U)@self.V.T)

    def matrix(self):return self.beta*(self.U@self.V.T)


class ComponentPatchStem(nn.Module):
    """Independent nonlinear patch stems fused as features before one trunk."""
    def __init__(self,width,patch,components):
        super().__init__()
        small=max(8,min(16,width//4));self.patch=patch;self.stride=patch//2
        self.stems=nn.ModuleList([nn.Sequential(
            nn.Conv1d(1,small,patch,stride=self.stride),nn.GELU(),
            nn.Conv1d(small,small,3,padding=1,groups=small),nn.GELU(),
            nn.Conv1d(small,width,1),nn.BatchNorm1d(width)) for _ in range(components)])
        self.gate=nn.Sequential(nn.Linear(components,width//2),nn.GELU(),nn.Linear(width//2,components))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
        self.pieces=None;self.weights=None

    def forward(self,unused):
        if self.pieces is None:raise RuntimeError('Component windows were not supplied')
        b,l,m,k=self.pieces.shape
        energy=self.pieces.square().mean(1).sqrt()
        weight=self.gate(energy).softmax(-1)
        features=[]
        for i,stem in enumerate(self.stems):
            z=self.pieces[...,i].transpose(1,2).reshape(b*m,1,l)
            z=nn.functional.pad(z,(0,self.patch-self.stride),mode='replicate')
            features.append(stem(z))
        stack=torch.stack(features,dim=1)
        self.weights=weight.detach()
        return (stack*weight.reshape(b*m,k,1,1)).sum(1)


class JointForecast(nn.Module):
    def __init__(self,target,cfg):
        super().__init__();self.cfg=cfg
        self.base=training.Forecast24('ModernTCN',target,cfg['backbone'])
        width=cfg['backbone']['width'];core=self.base.net.model
        self.tpa=None;self.mixer=None;self.component_stem=None
        if cfg.get('rtpa'):
            self.tpa=ResidualTPA(width,cfg['patterns'],cfg['gate'],cfg.get('topk',0))
            core.head.register_forward_pre_hook(lambda _,a:(self.tpa(a[0]),))
        if cfg.get('rank'):self.mixer=LowRankHorizonMixer(cfg['rank'])
        if cfg.get('decomp'):
            components={'ma':2,'dwt':3,'vmd':4}[cfg['decomp']]
            self.component_stem=ComponentPatchStem(width,cfg['backbone']['patch_size'],components)
            core.downsample_layers[0]=self.component_stem

    def forward(self,x,hour,pieces=None):
        if self.tpa:self.tpa.condition(x)
        if self.component_stem:
            mean=x.mean(1,keepdim=True).detach()
            scale=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5).detach()
            # Pieces sum to x. Remove the original mean in only the low component.
            normalized=pieces/scale.unsqueeze(-1)
            first=(pieces[...,0]-mean)/scale
            self.component_stem.pieces=torch.cat([first.unsqueeze(-1),normalized[...,1:]],dim=-1)
        y=self.base(x,hour)
        return self.mixer(y) if self.mixer else y

    def backbone_parameters(self):
        new_ids={id(p) for module in (self.tpa,self.mixer,self.component_stem)
                 if module is not None for p in module.parameters()}
        return [p for p in self.parameters() if id(p) not in new_ids]


class MultiTaskForecast(nn.Module):
    """One official encoder; four channel-specific direct forecast heads."""
    def __init__(self,cfg,input_scaler,target_scalers):
        super().__init__();self.cfg=cfg
        first=training.Forecast24('ModernTCN',TARGETS[0],cfg['backbone'])
        self.encoder=first.net.model
        self.encoder.head=nn.Identity()
        width=cfg['backbone']['width']
        self.heads=nn.ModuleList([nn.Linear(self.encoder.head_nf,24) for _ in TARGETS])
        self.tpa=ResidualTPA(width,cfg['patterns'],cfg['gate']) if cfg.get('rtpa') else None
        self.mixers=nn.ModuleList([LowRankHorizonMixer(cfg['rank']) for _ in TARGETS]) if cfg.get('rank') else None
        ix=[INPUTS.index(t) for t in TARGETS];self.target_ix=ix
        self.register_buffer('input_mean',torch.tensor(input_scaler.mean_[ix],dtype=torch.float32))
        self.register_buffer('input_scale',torch.tensor(input_scaler.scale_[ix],dtype=torch.float32))
        self.register_buffer('target_mean',torch.tensor([s.mean_[0] for s in target_scalers],dtype=torch.float32))
        self.register_buffer('target_scale',torch.tensor([s.scale_[0] for s in target_scalers],dtype=torch.float32))

    def forward(self,x,hour,pieces=None):
        mean=x.mean(1,keepdim=True).detach()
        scale=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5).detach()
        feature=self.encoder.forward_feature(((x-mean)/scale).transpose(1,2))
        if self.tpa:feature=self.tpa(feature)
        output=[]
        for j,(ix,head) in enumerate(zip(self.target_ix,self.heads)):
            pred=head(feature[:,ix].flatten(1))*scale[:,0,ix,None]+mean[:,0,ix,None]
            pred=(pred*self.input_scale[j]+self.input_mean[j]-self.target_mean[j])/self.target_scale[j]
            if self.mixers:pred=self.mixers[j](pred)
            output.append(pred)
        return torch.stack(output,dim=-1)

    def backbone_parameters(self):
        return list(self.encoder.parameters())
