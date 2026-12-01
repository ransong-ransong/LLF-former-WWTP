"""Complete historical modules with an explicit native prediction bypass."""
import math
import types
import torch
from torch import nn
from torch.nn import functional as F
import full_innovation_models as M

E=M.E
INDEX=M.INDEX


def zero_last(module):
    linears=[m for m in module.modules() if isinstance(m,nn.Linear)]
    nn.init.zeros_(linears[-1].weight)
    if linears[-1].bias is not None:nn.init.zeros_(linears[-1].bias)


class SafeLagMixer(M.LagFeatureMixer):
    def __init__(self,width,step,dropout,initialization):
        super().__init__(width,step,dropout)
        self.projection=nn.Linear(width,width)
        if initialization=='zero':zero_last(self.projection)
        else:
            nn.init.normal_(self.projection.weight,std=.001)
            nn.init.zeros_(self.projection.bias)
    def forward(self,f):
        # Retain both complete cross blocks; project only their residual.
        transformed=super().forward(f)
        delta=transformed-f
        return f+self.projection(delta)


class SafeLocalEmbedding(M.LocalInvertedEmbedding):
    def __init__(self,original,length,width,dropout,initialization):
        super().__init__(original,length,width,dropout)
        # Keep the global token unchanged; the full local Transformer is a residual.
        self.fusion=nn.Sequential(nn.Linear(2*width,4*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*width,width))
        if initialization=='zero':zero_last(self.fusion)
        else:
            nn.init.normal_(self.fusion[-1].weight,std=.001)
            nn.init.zeros_(self.fusion[-1].bias)
    def forward(self,x,mark):
        global_token=self.original(x,mark)
        b,l,v=x.shape;z=x.transpose(1,2);pad=(-l)%self.patch
        if pad:z=F.pad(z,(0,pad),mode='replicate')
        patches=z.unfold(-1,self.patch,self.patch).reshape(b*v,-1,self.patch)
        local=self.temporal(self.embed(patches)+self.position[None]).mean(1).reshape(b,v,-1)
        return global_token+self.fusion(torch.cat((global_token,local),-1))


class AddPatternHead(nn.Module):
    def __init__(self,original,width,patches,dropout,initialization):
        super().__init__();self.original=original
        self.correction=M.PatternHead(width,patches,dropout=dropout)
        if initialization=='zero':zero_last(self.correction.output)
        else:
            nn.init.normal_(self.correction.output[-1].weight,std=.001)
            nn.init.zeros_(self.correction.output[-1].bias)
    def forward(self,f):return self.original(f)+.1*self.correction(f)


class RepairedModel(nn.Module):
    def __init__(self,family,cfg,length,xs,ys):
        super().__init__();self.family=family;self.length=length;self.last={}
        self.variant=cfg.get('variant','Repaired');bp=cfg['backbone']
        self.base=M.Native(family,bp,length,xs,ys)
        self.register_buffer('ratio',torch.tensor(xs.scale_[INDEX]/[s.scale_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('offset',torch.tensor((xs.mean_[INDEX]-[s.mean_[0] for s in ys])/[s.scale_[0] for s in ys],dtype=torch.float32))
        if self.variant=='Baseline':return
        d=cfg['module_dropout'];init=cfg['initialization']
        if family=='TimeEmb':
            self.bank=M.PrototypeBank(length,True,True)
            self.proto_head=nn.Sequential(nn.Linear(length,256),nn.GELU(),nn.Dropout(d),nn.Linear(256,24))
            if init=='zero':zero_last(self.proto_head)
            else:
                nn.init.normal_(self.proto_head[-1].weight,std=.001)
                nn.init.zeros_(self.proto_head[-1].bias)
        elif family=='DLinear_shared' or family=='iTransformer' and self.variant in ('Lag','Combined'):
            self.lag=M.LagResidual(length,d)
            if init=='zero':zero_last(self.lag.output)
            else:
                nn.init.normal_(self.lag.output[-1].weight,std=.001)
                nn.init.zeros_(self.lag.output[-1].bias)
        if family=='iTransformer' and self.variant in ('Local','Combined'):
            self.base.core.enc_embedding=SafeLocalEmbedding(self.base.core.enc_embedding,length,bp['d_model'],d,init)
        elif family=='PatchTST':
            old=self.base.core.head
            class Transform(nn.Module):
                def __init__(self):
                    super().__init__();self.mixer=SafeLagMixer(bp['d_model'],max(1,bp['patch_len']//2),d,init)
                def forward(self,f):return self.mixer(f.transpose(2,3)).transpose(2,3)
            self.base.core.head=nn.Sequential(Transform(),old)
        elif family=='ModernTCN':
            enc=self.base.core.encoder
            enc.safe_mixer=SafeLagMixer(bp['width'],max(1,bp['patch_size']//2),d,init)
            original=enc.forward_feature
            def forward(this,x):return this.safe_mixer(original(x).transpose(2,3)).transpose(2,3)
            enc.forward_feature=types.MethodType(forward,enc)
        elif family=='CMamba':
            core=self.base.core
            core.head=AddPatternHead(core.head,bp['d_model'],core.head_nf//bp['d_model'],d,init)
        elif family=='TimeMixer':
            self.detail=M.Native(family,dict(bp,dropout=d),length,xs,ys)
            # Only the detail branch uses causal anti-alias resampling.
            def scales(this,x,mark):
                pieces=[x];z=x
                for _ in range(this.configs.down_sampling_layers):
                    z=M.lowpass(z)[:,1::2];pieces.append(z)
                return pieces,None
            self.detail.core._Model__multi_scale_process_inputs=types.MethodType(scales,self.detail.core)
            self.detail_gain=nn.Parameter(torch.full((24,4),0. if init=='zero' else .03))
        elif family not in ('TimeEmb','DLinear_shared','iTransformer'):raise ValueError(family)
        # Apply module dropout only; the native backbone remains frozen in specification.
        if hasattr(self,'bank'):
            for m in self.bank.modules():
                if isinstance(m,nn.Dropout):m.p=d
                if isinstance(m,nn.GRU):m.dropout=d

    def forward(self,x):
        assert x.shape[1:]==(self.length,11)
        y=self.base(x)
        if hasattr(self,'lag'):
            y=y+self.lag(x)*self.ratio;self.last.update(self.lag.last)
        if hasattr(self,'bank'):
            proto=torch.fft.irfft(self.bank(x),n=self.length,dim=-1,norm='ortho')
            delta=self.proto_head(proto[:,INDEX]).transpose(1,2)
            y=y+.1*delta*self.ratio;self.last.update(self.bank.last)
        if hasattr(self,'detail'):
            delta=self.detail(x-M.lowpass(x))-self.offset
            y=y+self.detail_gain.tanh()*delta
        return y
