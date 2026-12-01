"""Full modules for seven frozen joint baselines; historical windows only.

Native backbones are imported from the existing, fingerprinted project copies.
No low-rank substitute, scalar-only surrogate, new loss, or fabricated labels.
"""
import copy
import math
import sys
import types
import torch
from torch import nn
from torch.nn import functional as F
import run_multi_target_tuning as T

E = T.E
NativeJoint = E.JointModel
joint_data = T.joint_data
native_predict = E.predict
import run_additional_joint_tuning as A
# Importing the old queue changes globals; restore the original frozen interface.
E.JointModel = NativeJoint
E.joint_data = joint_data
E.predict = native_predict
INDEX = E.INDEX


class Native(nn.Module):
    def __init__(self, family, cfg, length, xs, ys):
        super().__init__()
        old = E.LOOKBACK
        E.LOOKBACK = length
        try:
            if family=='ModernTCN':
                # Its models directory is a namespace package; unrelated vendor
                # regular packages must not shadow it after a family switch.
                sys.path[:]=[p for p in sys.path if 'third_party' not in p.replace('\\','/')]
            self.extra = family in ('TimeEmb', 'TimeMixer')
            cls = A.AdditionalJointModel if self.extra else NativeJoint
            self.net = cls(family, copy.deepcopy(cfg), xs, ys)
        finally:
            E.LOOKBACK = old
        self.family = family

    @property
    def core(self):
        return self.net.core

    def forward(self, x):
        if self.extra:
            # Native transport field only; the retained TimeEmb disables clocks.
            x = torch.cat((x, x.new_zeros(*x.shape[:2], 1)), -1)
        return self.net(x.clone())


class StateEncoder(nn.Module):
    """Two-layer 128-state GRU with a convolutional stem and statistics encoder."""
    def __init__(self, dropout=.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(22,128,3,padding=1), nn.GELU(),
                                  nn.Conv1d(128,128,3,padding=1), nn.GELU())
        self.gru = nn.GRU(128,128,2,batch_first=True,dropout=dropout)
        self.stats = nn.Sequential(nn.Linear(55,128),nn.GELU(),nn.Linear(128,128))
        self.fuse = nn.Sequential(nn.Linear(256,256),nn.GELU(),nn.Linear(256,128),nn.LayerNorm(128))

    def forward(self, x):
        dx = torch.cat((torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]),1)
        z = self.stem(torch.cat((x,dx),-1).transpose(1,2)).transpose(1,2)
        h = self.gru(z)[1][-1]
        stats = torch.cat((x[:,-1],x.mean(1),x.std(1,unbiased=False),dx.abs().mean(1),x[:,-1]-x[:,0]),-1)
        return self.fuse(torch.cat((h,self.stats(stats)),-1))


class CrossBlock(nn.Module):
    def __init__(self, width, dropout=.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(width,4,dropout=dropout,batch_first=True)
        self.n1 = nn.LayerNorm(width);self.n2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*width,width))

    def forward(self, q, kv, mask=None):
        value,w = self.attn(q,kv,kv,attn_mask=mask,need_weights=True)
        q = self.n1(q+value)
        return self.n2(q+self.ff(q)),w


class LagResidual(nn.Module):
    """Complete auxiliary encoder, lag tokens and target/horizon cross decoder."""
    def __init__(self, length, dropout=.1):
        super().__init__();d=128
        self.lags=[k for k in (0,1,2,3,6,12,24,48) if k<length]
        self.encoder=nn.GRU(2,d,2,batch_first=True,dropout=dropout)
        self.variable=nn.Parameter(torch.randn(11,d)*.02)
        self.lag=nn.Parameter(torch.randn(len(self.lags),d)*.02)
        self.query=nn.Parameter(torch.randn(4,24,d)*.02)
        self.blocks=nn.ModuleList([CrossBlock(d,dropout) for _ in range(2)])
        self.output=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.Linear(256,1))
        self.gain=nn.Parameter(torch.full((4,24),-2.197224577))
        key_var=torch.arange(11).repeat_interleave(len(self.lags))
        mask=key_var[None,:]==torch.tensor(INDEX).repeat_interleave(24)[:,None]
        self.register_buffer('exclude_self',mask);self.last={}

    def forward(self,x):
        b,l,v=x.shape
        dx=torch.cat((torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]),1)
        z=torch.stack((x,dx),-1).permute(0,2,1,3).reshape(b*v,l,2)
        h=self.encoder(z)[0].reshape(b,v,l,128)
        keys=h[:,:,torch.tensor([l-1-k for k in self.lags],device=x.device)]
        keys=keys+self.variable[None,:,None]+self.lag[None,None]
        q=h[:,INDEX,-1,None]+self.query[None]
        q=q.reshape(b,96,128);keys=keys.reshape(b,-1,128)
        for block in self.blocks:q,w=block(q,keys,self.exclude_self)
        self.last={'lag_variable_weights':w.detach().reshape(b,4,24,11,len(self.lags))}
        delta=self.output(q).reshape(b,4,24)*self.gain.sigmoid()
        return delta.transpose(1,2)


class LagFeatureMixer(nn.Module):
    """Two full cross-attention blocks on same/past patch variable tokens."""
    def __init__(self,width,step=1,dropout=.1):
        super().__init__();self.step=step;self.width=width
        self.blocks=nn.ModuleList([CrossBlock(width,dropout) for _ in range(2)])
        self.var=nn.Parameter(torch.randn(11,width)*.02)
        self.gain=nn.Parameter(torch.tensor(-2.197224577));self.last={}

    def forward(self,f):
        # Native layout [B,variable,patch,feature].
        b,v,p,d=f.shape
        lags=sorted({math.ceil(k/self.step) for k in (0,1,3,6,12,24) if math.ceil(k/self.step)<p})
        z=f.permute(0,2,1,3)+self.var[None,None]
        indices=torch.arange(p,device=f.device)[:,None]-torch.tensor(lags,device=f.device)[None]
        keys=z[:,indices.clamp_min(0)].reshape(b*p,-1,d)
        # MHA batch mask has one row per historical patch and head.
        invalid=(indices<0)[:,:,None].expand(p,len(lags),v).reshape(p,-1)
        mask=invalid[None,:,None,:].expand(b,p,v,-1).reshape(b*p,v,-1).repeat_interleave(4,0)
        q=z.reshape(b*p,v,d)
        for block in self.blocks:q,w=block(q,keys,mask)
        self.last={'feature_relation_weights':w.detach().mean(0)}
        return f+self.gain.sigmoid()*q.reshape(b,p,v,d).permute(0,2,1,3)


class PatternHead(nn.Module):
    """Full two-block horizon-query decoder over native historical features."""
    def __init__(self,width,patches,variables=11,dropout=.1):
        super().__init__();self.width=width;self.patches=patches;self.variables=variables
        self.position=nn.Parameter(torch.randn(patches,width)*.02)
        self.query=nn.Parameter(torch.randn(variables,24,width)*.02)
        self.blocks=nn.ModuleList([CrossBlock(width,dropout) for _ in range(2)])
        self.output=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,1))

    def forward(self,f):
        if f.ndim==2:f=f.reshape(len(f),1,self.width,self.patches)
        b,v,d,p=f.shape
        keys=f.transpose(2,3).reshape(b*v,p,d)+self.position[None]
        q=self.query[:v][None].expand(b,-1,-1,-1).reshape(b*v,24,d)
        for block in self.blocks:q,_=block(q,keys)
        result=self.output(q).reshape(b,v,24)
        return result[:,0] if self.variables==1 else result


class TargetSpecificHead(nn.Module):
    def __init__(self,nf,dropout):
        super().__init__()
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(nf,256),nn.GELU(),nn.Dropout(dropout),
                        nn.Linear(256,128),nn.GELU(),nn.Linear(128,24)) for _ in INDEX])
    def forward(self,f):
        outputs=[head(f[:,ix].flatten(1)) for head,ix in zip(self.heads,INDEX)]
        z=f.new_zeros(len(f),11,24)
        for ix,y in zip(INDEX,outputs):z[:,ix]=y
        return z


class LocalInvertedEmbedding(nn.Module):
    def __init__(self,original,length,width,dropout):
        super().__init__();self.original=original;self.patch=min(4,length)
        self.embed=nn.Linear(self.patch,width)
        self.position=nn.Parameter(torch.randn(math.ceil(length/self.patch),width)*.02)
        layer=nn.TransformerEncoderLayer(width,4,4*width,dropout=dropout,batch_first=True,activation='gelu')
        self.temporal=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.fusion=nn.Sequential(nn.Linear(2*width,4*width),nn.GELU(),nn.Linear(4*width,width),nn.LayerNorm(width))
    def forward(self,x,mark):
        global_token=self.original(x,mark)
        b,l,v=x.shape;z=x.transpose(1,2);pad=(-l)%self.patch
        if pad:z=F.pad(z,(0,pad),mode='replicate')
        patches=z.unfold(-1,self.patch,self.patch).reshape(b*v,-1,self.patch)
        local=self.temporal(self.embed(patches)+self.position[None]).mean(1).reshape(b,v,-1)
        return self.fusion(torch.cat((global_token,local),-1))


class VariableHorizonHead(nn.Module):
    def __init__(self,width,dropout):
        super().__init__();self.query=nn.Parameter(torch.randn(11,24,width)*.02)
        self.blocks=nn.ModuleList([CrossBlock(width,dropout) for _ in range(2)])
        self.output=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,1))
    def forward(self,x):
        b,v,d=x.shape;q=(x[:,:,None]+self.query[None]).reshape(b,v*24,d)
        for block in self.blocks:q,_=block(q,x)
        return self.output(q).reshape(b,v,24)


class PrototypeBank(nn.Module):
    def __init__(self,length,dynamic,multiscale):
        super().__init__();self.length=length;self.dynamic=dynamic
        self.banks=nn.ParameterList([nn.Parameter(torch.randn(8,11,max(3,math.ceil(length/s)))*.02)
                                    for s in ((1,2,4) if multiscale else (1,))])
        # Fixed interpolation matrices reproduce align_corners=False linear
        # upsampling while keeping CUDA backward deterministic via GEMM.
        for i,bank in enumerate(self.banks):
            n=bank.shape[-1];pos=((torch.arange(length)+.5)*n/length-.5).clamp(0,n-1)
            left=pos.floor().long();right=(left+1).clamp_max(n-1);weight=pos-left
            matrix=torch.zeros(n,length);cols=torch.arange(length)
            matrix[left,cols]+=1-weight;matrix[right,cols]+=weight
            self.register_buffer('resample_'+str(i),matrix)
        if dynamic:self.state=StateEncoder();self.router=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,8*len(self.banks)))
        else:self.weights=nn.Parameter(torch.zeros(8*len(self.banks)))
        self.last={}
    def forward(self,x):
        templates=torch.cat([bank@getattr(self,'resample_'+str(i)) for i,bank in enumerate(self.banks)],0)
        logits=self.router(self.state(x)) if self.dynamic else self.weights[None].expand(len(x),-1)
        w=logits.softmax(-1);self.last={'prototype_weights':w.detach()}
        time=torch.einsum('bk,kvl->bvl',w,templates)
        return torch.fft.rfft(time,dim=-1,norm='ortho')


class TimeEmbFull(nn.Module):
    def __init__(self,base,flags,length):
        super().__init__();self.base=base;self.flags=flags;self.length=length;self.last={}
        if flags.intersection({'A','B'}):self.bank=PrototypeBank(length,'B' in flags,'A' in flags)
        if 'C' in flags:
            self.state=StateEncoder();f=length//2+1
            self.spectral_experts=nn.Parameter(torch.randn(4,4,f,2)*.02)
            self.horizon=nn.Parameter(torch.randn(4,24,128)*.02)
            self.router=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,4))
            self.time_path=nn.Sequential(nn.Linear(length,256),nn.GELU(),nn.Linear(256,24))
            self.mix=nn.Parameter(torch.full((4,24),-2.197224577))
    def forward(self,x):
        core=self.base.core;freq=torch.fft.rfft(x.transpose(1,2),dim=-1,norm='ortho')
        proto=self.bank(x) if hasattr(self,'bank') else torch.zeros_like(freq)
        w=torch.fft.rfft(core.w,dim=-1,norm='ortho')
        if 'C' not in self.flags:
            filtered=(freq-proto)*w+proto
            y=core.model(torch.fft.irfft(filtered,n=self.length,dim=-1,norm='ortho')).transpose(1,2)
        else:
            routing=self.router(self.state(x)[:,None,None]+self.horizon[None]).softmax(-1)
            experts=torch.view_as_complex(self.spectral_experts.contiguous())
            modulation=torch.einsum('bvhk,vkf->bvhf',routing.to(experts.dtype),experts)
            target=(freq-proto)[:,INDEX,None]*(w[:,None]+modulation)+proto[:,INDEX,None]
            past=torch.fft.irfft(target,n=self.length,dim=-1,norm='ortho')
            all_h=core.model(past);ix=torch.arange(24,device=x.device)
            forecast=all_h[:,:,ix,ix]
            time=self.time_path(x[:,:,INDEX].transpose(1,2))
            forecast=(1-self.mix.sigmoid())*forecast+self.mix.sigmoid()*time
            y=x.new_zeros(len(x),24,11);y[:,:,INDEX]=forecast.transpose(1,2)
            self.last={'spectral_route':routing.detach()}
        net=self.base.net
        if hasattr(self,'bank'):self.last.update(self.bank.last)
        return (y[:,:,INDEX]*net.input_scale+net.im-net.tm)/net.ts


class ScaleRouter(nn.Module):
    def __init__(self,n):
        super().__init__();self.n=n;self.state=StateEncoder()
        self.output=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,4*24*n));self.last={}
    def forward(self,x):
        w=self.output(self.state(x)).reshape(len(x),24,4,self.n).softmax(-1)
        self.last={'branch_scale_weights':w.detach()};return w


class AnchoredDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.state=StateEncoder()
        self.change=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,256),nn.GELU(),nn.Linear(256,96))
        self.gate=nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,96))
        nn.init.zeros_(self.change[-1].weight);nn.init.zeros_(self.change[-1].bias)
    def forward(self,x,base,anchor):
        s=self.state(x);g=self.gate(s).reshape(-1,24,4).sigmoid()
        return anchor[:,None]+g*(base-anchor[:,None])+self.change(s).reshape(-1,24,4)


def lowpass(x):
    kernel=x.new_tensor([1.,2.,1.]).reshape(1,1,3)/4
    z=F.conv1d(F.pad(x.transpose(1,2),(2,0),mode='replicate'),kernel.expand(11,-1,-1),groups=11)
    return z.transpose(1,2)


class FullInnovation(nn.Module):
    def __init__(self,name,cfg,xs,ys):
        super().__init__();self.name=name;self.family=cfg['family'];self.variant=cfg['variant'];self.last={}
        family=self.family;bp=cfg['backbone'];lb=cfg['lookback'];self.length=lb;flags=set(self.variant) if self.variant!='Capacity' else set()
        self.base=Native(family,bp,lb,xs,ys)
        self.register_buffer('im',torch.tensor(xs.mean_[INDEX],dtype=torch.float32))
        self.register_buffer('isc',torch.tensor(xs.scale_[INDEX],dtype=torch.float32))
        self.register_buffer('tm',torch.tensor([s.mean_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('ts',torch.tensor([s.scale_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('ratio',self.isc/self.ts)
        if self.variant=='Capacity':
            width=cfg['capacity_width'];self.control=nn.Sequential(nn.Flatten(),nn.Linear(lb*11,width),nn.GELU(),
                                nn.Linear(width,width),nn.GELU(),nn.Linear(width,96))
            nn.init.zeros_(self.control[-1].weight);nn.init.zeros_(self.control[-1].bias)
            return
        if family=='TimeEmb':
            self.special=TimeEmbFull(self.base,flags,lb);return
        if (family=='DLinear_shared' and 'B' in flags) or (family=='iTransformer' and 'B' in flags):self.lag=LagResidual(lb,bp.get('dropout',.1))
        if family=='DLinear_shared':
            if 'A' in flags:
                self.experts=nn.ModuleList([Native(family,bp,lb,xs,ys) for _ in range(3)]);self.router=ScaleRouter(4)
            if 'C' in flags:self.anchor=AnchoredDecoder()
        elif family=='PatchTST':
            if 'A' in flags:
                self.base.core.head=nn.Sequential(LagHeadTransform(bp['d_model'],max(1,bp['patch_len']//2),bp['dropout']),self.base.core.head)
            if 'B' in flags:
                self.lengths=[min(lb,12),min(lb,24)]
                self.branches=nn.ModuleList([Native(family,dict(bp,patch_len=k),l,xs,ys) for l,k in zip(self.lengths,(2,4))])
                self.router=ScaleRouter(3)
            if 'C' in flags:
                old=self.base.core.head;nf=self.base.core.head_nf
                replacement=TargetSpecificHead(nf,bp['dropout'])
                self.base.core.head=nn.Sequential(old[0],replacement) if isinstance(old,nn.Sequential) else replacement
        elif family=='CMamba':
            if 'A' in flags:
                for layer in self.base.core.encoder.layers:
                    layer.GDDMLP=nn.Sequential(layer.GDDMLP,LagFeatureMixer(bp['d_model'],max(1,bp['patch_len']//2),bp['dropout']))
            if 'B' in flags:
                self.lengths=[min(lb,24)]
                self.branches=nn.ModuleList([Native(family,dict(bp,patch_len=4),self.lengths[0],xs,ys)])
                self.router=ScaleRouter(2)
            if 'C' in flags:
                nf=self.base.core.head_nf;d=bp['d_model'];self.base.core.head=PatternHead(d,nf//d,dropout=bp['dropout'])
        elif family=='ModernTCN':
            if 'A' in flags:
                self.experts=nn.ModuleList([Native(family,bp,lb,xs,ys) for _ in range(3)]);self.router=ScaleRouter(4)
            if 'B' in flags:
                encoder=self.base.core.encoder;encoder.lag_interaction=LagFeatureMixer(bp['width'],max(1,bp['patch_size']//2),bp['dropout'])
                original=encoder.forward_feature
                def feature(this,x):return this.lag_interaction(original(x).transpose(2,3)).transpose(2,3)
                encoder.forward_feature=types.MethodType(feature,encoder)
            if 'C' in flags:
                d=bp['width'];nf=self.base.core.encoder.head_nf
                self.base.core.heads=nn.ModuleList([PatternHead(d,nf//d,1,bp['dropout']) for _ in INDEX])
                self.lengths=[min(lb,12)]
                self.branches=nn.ModuleList([Native(family,dict(bp,patch_size=2),self.lengths[0],xs,ys)])
                self.router=ScaleRouter(2)
        elif family=='iTransformer':
            d=bp['d_model']
            if 'A' in flags:self.base.core.enc_embedding=LocalInvertedEmbedding(self.base.core.enc_embedding,lb,d,bp['dropout'])
            if 'C' in flags:self.base.core.projection=VariableHorizonHead(d,bp['dropout'])
        elif family=='TimeMixer':
            core=self.base.core
            if 'A' in flags:
                core.scale_router=ScaleRouter(bp['down_sampling_layers']+1)
                original=core.future_multi_mixing
                def future(this,b,enc,xlist):
                    outputs=original(b,enc,xlist);weights=this.scale_router(this.historical_input)
                    factors=weights.new_ones(b,24,11,len(outputs));factors[:,:,INDEX]=weights*len(outputs)
                    return [value*factors[:,:,:,i] for i,value in enumerate(outputs)]
                core.future_multi_mixing=types.MethodType(future,core)
            if 'B' in flags:
                # Official seasonal/trend mixing requires at least two scales.
                # Keep a complete native PDM/FMM branch for historical details.
                self.detail=Native(family,bp,lb,xs,ys)
                self.detail_gain=nn.Parameter(torch.full((24,4),-2.197224577))
                def scales(this,x,mark):
                    pieces=[x];z=x
                    for _ in range(this.configs.down_sampling_layers):
                        z=lowpass(z)[:,1::2];pieces.append(z)
                    return pieces,None
                core._Model__multi_scale_process_inputs=types.MethodType(scales,core)
            if 'C' in flags:
                for block in core.pdm_blocks:
                    block.lag_mixers=nn.ModuleList([LagFeatureMixer(bp['d_model'],2**i,bp['dropout']) for i in range(bp['down_sampling_layers']+1)])
                    original=block.forward
                    def mixing(this,xlist,original=original):
                        outputs=original(xlist);result=[]
                        for value,mixer in zip(outputs,this.lag_mixers):
                            b11,p,d=value.shape
                            z=value.reshape(-1,11,p,d);result.append(mixer(z).reshape(b11,p,d))
                        return result
                    block.forward=types.MethodType(mixing,block)
        else:raise ValueError(family)

    def forward(self,x):
        assert x.shape[1:]==(self.length,11),'Only the declared historical window and 11 inputs are accepted'
        if hasattr(self,'special'):
            out=self.special(x);self.last=self.special.last;return out
        if self.family=='TimeMixer':self.base.core.historical_input=x
        y=self.base(x)
        if hasattr(self,'experts'):
            weights=self.router(x);values=[y]+[expert(x) for expert in self.experts]
            y=(torch.stack(values,-1)*weights).sum(-1);self.last.update(self.router.last)
        if hasattr(self,'branches'):
            weights=self.router(x);values=[y]+[branch(x[:,-l:]) for branch,l in zip(self.branches,self.lengths)]
            y=(torch.stack(values,-1)*weights).sum(-1);self.last.update(self.router.last)
        if hasattr(self,'lag'):
            y=y+self.lag(x)*self.ratio;self.last.update(self.lag.last)
        if hasattr(self,'anchor'):
            anchor=(x[:,-1,INDEX]*self.isc+self.im-self.tm)/self.ts
            y=self.anchor(x,y,anchor)
        if hasattr(self,'detail'):
            detail=x-lowpass(x)
            correction=self.detail(detail)
            # Native wrapper returns centered absolute predictions; remove its
            # affine level offset to obtain a correction in target-scaled space.
            correction=correction-(self.im-self.tm)/self.ts
            y=y+self.detail_gain.sigmoid()*correction
        if hasattr(self,'control'):y=y+self.control(x).reshape(-1,24,4)
        return y


class LagHeadTransform(nn.Module):
    def __init__(self,width,step,dropout):
        super().__init__();self.mixer=LagFeatureMixer(width,step,dropout)
    def forward(self,f):return self.mixer(f.transpose(2,3)).transpose(2,3)
