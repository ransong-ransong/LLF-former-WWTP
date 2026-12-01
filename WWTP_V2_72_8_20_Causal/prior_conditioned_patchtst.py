"""Matched extensions of the successful lag router, without chemical rules.

Learned variable-pair priors are normal model parameters, not handcoded plant
relationships. Channel count and output indices are constructor arguments.
"""
import math
import torch
from torch import nn
import patchtst_research_models as C
from budget_innovation_models import zero


class PriorConditionedRouter(nn.Module):
    def __init__(self, width, channels, targets, cfg, dynamic):
        super().__init__()
        self.lags = list(cfg['lags']); self.temperature = cfg['temperature']
        self.strength = cfg['interaction_gain']; self.profile = cfg['profile']
        self.register_buffer('targets', torch.tensor(targets, dtype=torch.long))
        self.register_buffer('aux', torch.tensor([[j for j in range(channels) if j != i]
                                                for i in targets], dtype=torch.long))
        self.bias = nn.Parameter(torch.zeros(len(targets), channels-1, len(self.lags)))
        self.projection = zero(nn.Linear(width, width))
        self.dynamic = dynamic
        if dynamic:
            self.norm = nn.LayerNorm(width)
            self.query = zero(nn.Linear(width, width, bias=False))
            self.key = nn.Linear(width, width, bias=False)
        self.last = {}; self.context = None

    def forward(self, f):
        b, c, d, p = f.shape; z = f.transpose(2, 3)
        query = z[:, self.targets, -1]
        if c == 1:
            self.context = (query, torch.zeros_like(query)); self.last = {}
            return f
        pos = p-1-torch.tensor(self.lags, device=f.device); valid = pos >= 0
        values = z[:, self.aux][:, :, :, pos.clamp_min(0), :]
        logits = (self.bias/self.temperature).expand(b, -1, -1, -1)
        delta = torch.zeros_like(logits)
        if self.dynamic:
            q = self.query(self.norm(query))
            k = self.key(self.norm(values))
            # A bounded logit correction preserves the static relation prior as
            # an explicit special case. Bound 2 is fixed before this screening.
            delta = 2*torch.tanh((q[:, :, None, None]*k).sum(-1)/math.sqrt(d))
            logits = logits+delta
        logits = logits.masked_fill(~valid[None, None, None], float('-inf'))
        weights = logits.flatten(-2).softmax(-1).reshape(b, len(self.targets), c-1, -1)
        mixed = (weights[..., None]*(values-query[:, :, None, None])).sum((2, 3))
        profile = torch.arange(1, p+1, device=f.device, dtype=f.dtype)/p if self.profile == 'ramp' else f.new_ones(p)
        out = z.clone()
        out[:, self.targets] = out[:, self.targets]+self.strength*self.projection(mixed)[:, :, None]*profile[None, None, :, None]
        self.context = (query, mixed)
        self.last = dict(Weight_mean=weights.detach().mean(0), Dynamic_logit_abs_mean=delta.detach().abs().mean(0))
        return out.transpose(2, 3)


class HorizonInteractionHead(nn.Module):
    """Shared input-conditioned horizon control of the SAME head's lag effect.

No second encoder or forecast head. Dropout is applied once, after routing,
so the two linear evaluations never receive independent dropout masks.
"""
    def __init__(self, router, native, width, horizon):
        super().__init__(); self.router = router; self.native = native
        self.gate = nn.Sequential(nn.LayerNorm(2*width), nn.Linear(2*width, width),
                                  nn.GELU(), zero(nn.Linear(width, horizon)))
        self.last = {}

    def forward(self, f):
        interacted = self.router(f)
        plain = self.native.linear(self.native.flatten(f))
        augmented = self.native.linear(self.native.flatten(interacted))
        query, mixed = self.router.context
        gate = 2*self.gate(torch.cat((query, mixed), -1)).sigmoid()
        result = augmented.clone(); idx = self.router.targets
        # At neutral gate=1 this is exactly the previous augmented forecast.
        result[:, idx] = augmented[:, idx]+(gate-1)*(augmented[:, idx]-plain[:, idx])
        self.last = dict(Horizon_gate=gate.detach())
        return self.native.dropout(result)


class GeneralPatchModel(C.PatchResearchModel):
    def __init__(self, family, cfg, length, xs, ys):
        super().__init__(family, cfg, length, xs, ys)
        state = torch.get_rng_state()
        old = self.base.core.head[0].router; native = self.base.core.head[-1]
        width = cfg['backbone']['d_model']
        router = PriorConditionedRouter(width, cfg['input_channels'], cfg['output_indices'],
                                        cfg['router'], cfg['dynamic_prior'])
        with torch.no_grad():
            router.bias.copy_(old.bias); router.projection.load_state_dict(old.projection.state_dict())
        assert torch.equal(router.aux, old.aux)
        self.base.core.head = (HorizonInteractionHead(router, native, width, cfg['prediction_length'])
                               if cfg['horizon_control'] else nn.Sequential(router, native))
        torch.set_rng_state(state)

    @property
    def router(self):
        head = self.base.core.head
        return head.router if isinstance(head, HorizonInteractionHead) else head[0]


training_loss = C.training_loss
