"""Thin native-feature bindings for the seven retained frozen backbones.

One interaction equation, full native feature widths, original native heads.
Adapters neither substitute another backbone nor add output-forecast branches.
"""
import copy,types
import torch
from torch import nn
import full_innovation_models as M
from universal_lag_fredf import LagFeatureInteraction,past_views


class PatchHeadInput(nn.Module):
    def __init__(self,width,step):
        super().__init__();self.interaction=LagFeatureInteraction(width,11,M.INDEX);self.step=step
    def forward(self,x):return self.interaction(x.transpose(2,3),self.step).transpose(2,3)


class InvertedInput(nn.Module):
    def __init__(self,original,width):
        super().__init__();self.original=original;self.interaction=LagFeatureInteraction(width,11,M.INDEX)
    def forward(self,x,mark):
        assert mark is None,'Frozen monitoring-input-only interface'
        h=x.transpose(1,2);features=self.original.value_embedding(h)
        bank=self.original.value_embedding(past_views(h,self.interaction.lag_hours))
        features=self.interaction.variable_tokens(features,bank)
        return self.original.dropout(features)


class TimeMLPInput(nn.Module):
    def __init__(self,original,width):
        super().__init__();self.original=original;self.interaction=LagFeatureInteraction(width,11,M.INDEX)
    def forward(self,x):
        features=self.original[0](x)
        bank=self.original[0](past_views(x,self.interaction.lag_hours))
        features=self.interaction.variable_tokens(features,bank)
        for layer in list(self.original)[1:]:features=layer(features)
        return features


class UniversalForecast(nn.Module):
    def __init__(self,family,backbone,length,xs,ys,lag=False,qa_native_state=None):
        super().__init__();self.family=family;self.length=length;self.lag_enabled=lag
        self.base=M.Native(family,copy.deepcopy(backbone),length,xs,ys)
        if qa_native_state is not None:self.base.net.load_state_dict(qa_native_state)
        # These native scalar conversions also retain compatibility with the
        # existing PatchResearchModel checkpoint representation.
        self.register_buffer('ratio',torch.tensor(xs.scale_[M.INDEX]/[s.scale_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('offset',torch.tensor((xs.mean_[M.INDEX]-[s.mean_[0] for s in ys])/[s.scale_[0] for s in ys],dtype=torch.float32))
        if not lag:return
        state=torch.get_rng_state();core=self.base.core
        if family in ('PatchTST','CMamba'):
            core.head=nn.Sequential(PatchHeadInput(backbone['d_model'],backbone['patch_len']/2),core.head)
        elif family=='ModernTCN':
            enc=core.encoder;enc.universal_lag=LagFeatureInteraction(backbone['width'],11,M.INDEX)
            original=enc.forward_feature;step=backbone['patch_size']/2
            def feature(this,x):return this.universal_lag(original(x).transpose(2,3),step).transpose(2,3)
            enc.forward_feature=types.MethodType(feature,enc)
        elif family=='DLinear_shared':
            core.universal_lag=LagFeatureInteraction(1,11,M.INDEX)
            def components(module,args,output):
                return tuple(core.universal_lag(v.transpose(1,2).unsqueeze(-1)).squeeze(-1).transpose(1,2) for v in output)
            core.decompsition.register_forward_hook(components)
        elif family=='TimeEmb':
            assert not core.use_revin and not core.use_hour_index and not core.use_day_index
            core.model=TimeMLPInput(core.model,backbone['d_model'])
        elif family=='iTransformer':core.enc_embedding=InvertedInput(core.enc_embedding,backbone['d_model'])
        elif family=='TimeMixer':
            assert backbone['channel_independence']==1
            core.universal_lag=LagFeatureInteraction(backbone['d_model'],11,M.INDEX)
            original=core.future_multi_mixing
            def future(this,batch,encoded,x_list):
                routed=[]
                for scale,z in enumerate(encoded):
                    shape=z.shape;features=z.reshape(batch,11,shape[1],shape[2])
                    routed.append(this.universal_lag(features,2**scale).reshape(shape))
                return original(batch,routed,x_list)
            core.future_multi_mixing=types.MethodType(future,core)
        else:raise ValueError(family)
        # Adapter initialization must not alter the native dropout RNG path.
        torch.set_rng_state(state)

    def forward(self,x):
        assert x.shape[1:]==(self.length,11)
        return self.base(x)
