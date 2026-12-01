"""Complete target/lag/horizon Transformer; no pollutant-specific operators.

Mechanism adaptations, not claimed official reproductions: TimeXer endogenous
patch/global-token organization, LIFT historical leading correlation, and CATS
cross-attention queries. All decoder keys are forecast-origin history.
"""
import importlib
import math
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F


class CrossLayer(nn.Module):
    """Full multi-head cross attention, residual norms and feed-forward block."""
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.d = d
        self.heads = heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)
        self.p = dropout

    def forward(self, q, memory, bias=None):
        b, n, d = q.shape
        def split(x):
            return x.reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
        z = F.scaled_dot_product_attention(split(self.q(q)), split(self.k(memory)),
                split(self.v(memory)), attn_mask=bias,
                dropout_p=self.p if self.training else 0.)
        z = z.transpose(1, 2).reshape(b, n, d)
        z = self.norm1(q + self.drop(self.out(z)))
        return self.norm2(z + self.drop(self.ff(z)))


class HistoricalLagPrior(nn.Module):
    """Within-window correlations at observed lags, no circular/future shifts.

    For lag k, correlate target[k:] with source[:-k]. Absolute association is
    used as a soft prior; value embeddings retain source signs. Reliability is
    reduced with fewer pairs and zero for a constant segment. This is an
    explicit short-window adaptation, NOT the complete LIFT refinement module.
    """
    def __init__(self, length, targets, max_lag):
        super().__init__()
        self.length = length
        self.max_lag = max_lag
        self.register_buffer('targets', torch.tensor(targets))
        lag = torch.arange(max_lag + 1)[:, None]
        time = torch.arange(length)[None, :]
        self.register_buffer('valid', (time + lag < length).float())
        self.register_buffer('future_index', (time + lag).clamp_max(length - 1))

    @torch.no_grad()
    def forward(self, x):
        # x [B,L,V]; all observations belong to the same historical window.
        z = x.transpose(1, 2)
        source = z[:, :, None, :]  # [B,V,1,L]
        target = z[:, self.targets][:, :, self.future_index]  # [B,J,K,L]
        valid = self.valid
        count = valid.sum(-1)
        sm = (source * valid).sum(-1) / count
        tm = (target * valid).sum(-1) / count
        sc = (source - sm[..., None]) * valid
        tc = (target - tm[..., None]) * valid
        numerator = torch.einsum('bjkl,bvkl->bjvk', tc, sc)
        ss = sc.square().sum(-1)
        ts = tc.square().sum(-1)
        denom = (ts[:, :, None, :] * ss[:, None, :, :]).sqrt()
        corr = numerator / denom.clamp_min(1e-6)
        score = corr.abs().clamp_max(1.) * (count / self.length).sqrt()
        score = torch.where(denom > 1e-6, score, torch.zeros_like(score))
        # The prior indexes age relative to origin, not a claimed physical HRT.
        score = score - score.mean((-1, -2), keepdim=True)
        neutral = torch.zeros(*score.shape[:-1], self.length - self.max_lag - 1, device=x.device)
        ages = torch.cat((score, neutral), -1)
        reliability = (corr.abs() * (denom > 1e-6)).mean((-1, -2))
        return ages, reliability


class TLHModel(nn.Module):
    def __init__(self, family, cfg, length, xs, ys):
        super().__init__()
        self.cfg = cfg
        self.length = length
        self.channels = cfg['input_channels']
        indices = cfg['output_indices']
        self.j = len(indices)
        self.h = cfg['prediction_length']
        self.register_buffer('targets', torch.tensor(indices))
        self.register_buffer('ratio', torch.tensor(xs.scale_[indices] / [s.scale_[0] for s in ys], dtype=torch.float32))
        self.register_buffer('offset', torch.tensor((xs.mean_[indices] - [s.mean_[0] for s in ys]) / [s.scale_[0] for s in ys], dtype=torch.float32))
        self.mode = cfg.get('architecture', 'tlh')
        d, heads, ff = cfg['d_model'], cfg['n_heads'], cfg['d_ff']
        dropout = cfg['dropout']
        self.last = {}
        if self.mode == 'plain':
            self.core = PlainTransformer(cfg, length)
            return
        if self.mode.startswith('official_timexer'):
            # Actual project copy of author's model. Four views share ONE model.
            import run_multi_target_baselines as E
            E.isolate_tslib()
            module = importlib.import_module('models.TimeXer')
            config = SimpleNamespace(task_name='long_term_forecast', features='MS', seq_len=length,
                pred_len=self.h, use_norm=False, patch_len=cfg['patch_len'], enc_in=self.channels,
                d_model=d, n_heads=heads, e_layers=cfg['e_layers'], d_ff=ff,
                dropout=dropout, embed='timeF', freq='h', factor=1, activation='gelu')
            self.core = module.Model(config)
            order = [[v for v in range(self.channels) if v != t] + [t] for t in indices]
            self.register_buffer('view_order', torch.tensor(order))
            if self.mode.endswith('cats'):
                self.core.head = OfficialQueryHead(d, heads, ff, dropout, self.h)
            return

        self.m1, self.m2, self.m3 = cfg['m1_lag'], cfg['m2_query'], cfg['m3_routing']
        patch = cfg['patch_len']
        assert length % patch == 0 and d % heads == 0
        self.patch = patch
        self.p = length // patch + 1
        self.embed = nn.Linear(patch, d, bias=False)
        self.global_token = nn.Parameter(torch.randn(1, 1, d) * .02)
        self.position = nn.Parameter(torch.randn(1, self.p, d) * .02)
        self.variable = nn.Parameter(torch.randn(self.channels, d) * .02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg['e_layers'], norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.exogenous_embed = nn.Linear(length, d)
        self.context = CrossLayer(d, heads, ff, dropout)
        self.hour_embed = nn.Linear(1, d)
        self.age = nn.Parameter(torch.randn(length, d) * .02)
        self.aux_decoder = nn.ModuleList([CrossLayer(d, heads, ff, dropout) for _ in range(cfg['decoder_layers'])])
        if self.m2:
            self.horizon = nn.Parameter(torch.randn(self.h, d) * .02)
            self.self_context = nn.Linear(d, d)
            self.relative = nn.Embedding(length + self.h, heads)
            self.output = nn.Linear(d, 1)
            qlen = self.h
        else:
            self.output = nn.Linear(self.p * d, self.h)
            qlen = self.p
        if self.m1:
            self.lag = HistoricalLagPrior(length, indices, cfg['max_lag'])
            self.prior_logits = nn.Parameter(torch.zeros(self.j, qlen))
        if self.m3:
            self.self_decoder = nn.ModuleList([CrossLayer(d, heads, ff, dropout) for _ in range(cfg['decoder_layers'])])
            self.correction = nn.Linear(d, 1) if self.m2 else nn.Linear(self.p * d, self.h)
            nn.init.zeros_(self.correction.weight)
            nn.init.zeros_(self.correction.bias)
            self.gate = nn.Sequential(nn.Linear(2*d+1, d), nn.GELU(), nn.Linear(d, 1 if self.m2 else self.h))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.constant_(self.gate[-1].bias, math.log(.1 / .9))
        # Auxiliary keys exclude the same target, for all target roles.
        aux_mask = torch.arange(self.channels)[None, :] == self.targets[:, None]
        self.register_buffer('exclude', aux_mask[:, :, None].expand(-1, -1, length).reshape(self.j, -1))
        context_mask = torch.zeros(self.j, self.channels).masked_fill(aux_mask, float('-inf'))
        self.register_buffer('context_mask', context_mask[None, None])

    def _readout(self, feature, head):
        if self.m2:
            return head(feature).squeeze(-1).reshape(-1, self.j, self.h)
        return head(feature.flatten(1)).reshape(-1, self.j, self.h)

    def forward(self, x):
        b, length, v = x.shape
        assert (length, v) == (self.length, self.channels)
        if self.mode == 'plain':
            return self.core(x) * self.ratio + self.offset
        if self.mode.startswith('official_timexer'):
            z = x[:, :, self.view_order].permute(0, 2, 1, 3).reshape(b * self.j, length, v)
            out = self.core(z.clone(), None, None, None).reshape(b, self.j, self.h).transpose(1, 2)
            return out * self.ratio + self.offset
        d = self.variable.shape[-1]
        z = self.embed(x.transpose(1, 2).unfold(-1, self.patch, self.patch)).reshape(b*v, -1, d)
        z = torch.cat((z, self.global_token.expand(b*v, -1, -1)), 1)
        z = self.dropout(z + self.position + self.variable[None, :, None].expand(b, -1, self.p, -1).reshape(b*v, self.p, d))
        z = self.encoder(z).reshape(b, v, self.p, d)
        own = z[:, self.targets]
        ex = self.exogenous_embed(x.transpose(1, 2)) + self.variable
        context = self.context(own[:, :, -1], ex, self.context_mask)
        # Hour memory has explicit variable identity and origin-relative age.
        hour = self.hour_embed(x.transpose(1, 2).flip(-1)[..., None]) + self.variable[None, :, None] + self.age
        aux = hour.reshape(b, v*length, d)[:, None].expand(-1, self.j, -1, -1).reshape(b*self.j, v*length, d)
        own = own.reshape(b*self.j, self.p, d)
        if self.m2:
            q = self.self_context(own[:, -1, None]) + self.horizon[None]
        else:
            q = own
        n = q.shape[1]
        bias = x.new_zeros(b, self.j, self.cfg['n_heads'], n, v*length)
        reliability = x.new_zeros(b, self.j)
        if self.m1:
            prior, reliability = self.lag(x)
            beta = self.cfg['prior_gain'] * self.prior_logits.sigmoid()
            bias = bias + (prior.flatten(-2)[:, :, None, None] * beta[None, :, None, :, None])
        if self.m2:
            separation = torch.arange(1, self.h+1, device=x.device)[:, None] + torch.arange(length, device=x.device)[None]
            relative = self.relative(separation).permute(2, 0, 1)
            bias = bias + relative[None, None, :, :, None, :].expand(b, self.j, -1, -1, v, -1).reshape_as(bias)
        bias = bias.masked_fill(self.exclude[None, :, None, None], float('-inf'))
        bias = bias.reshape(b*self.j, self.cfg['n_heads'], n, v*length)
        aq = q + context.reshape(b*self.j, 1, d)
        if self.m3:
            sf = q
            for layer in self.self_decoder:
                sf = layer(sf, own)
            rf = aq
            for layer in self.aux_decoder:
                rf = layer(rf, aux, bias)
            if self.m2:
                r = reliability.reshape(-1, 1, 1).expand(-1, n, -1)
                gate = self.gate(torch.cat((sf, rf, r), -1)).sigmoid().squeeze(-1).reshape(b, self.j, self.h)
            else:
                gate = self.gate(torch.cat((sf.mean(1), rf.mean(1), reliability.reshape(-1, 1)), -1)).sigmoid().reshape(b, self.j, self.h)
            out = self._readout(sf, self.output) + gate * self._readout(rf, self.correction)
            if not self.training:
                self.last = dict(Gate=gate.detach(), Reliability=reliability.detach())
        else:
            # M3-off merges both memories and uses one full decoder/readout.
            memory = torch.cat((own, aux), 1)
            zero = x.new_zeros(b*self.j, self.cfg['n_heads'], n, self.p)
            merged_bias = torch.cat((zero, bias), -1)
            rf = aq
            for layer in self.aux_decoder:
                rf = layer(rf, memory, merged_bias)
            out = self._readout(rf, self.output)
        # Shared persistence residual anchor for all TLH factorial controls.
        out = out.transpose(1, 2) + x[:, -1, self.targets][:, None]
        return out * self.ratio + self.offset


class OfficialQueryHead(nn.Module):
    """CATS-style hourly future queries replacing TimeXer's FlattenHead.

    Adaptation intentionally does not copy QAM training hyperparameters or
    pretend hourly queries are the author's original future-patch queries.
    """
    def __init__(self, d, heads, ff, dropout, horizon):
        super().__init__()
        self.query = nn.Parameter(torch.randn(horizon, d) * .02)
        self.block = CrossLayer(d, heads, ff, dropout)
        self.output = nn.Linear(d, 1)

    def forward(self, x):
        b, n, d, p = x.shape
        memory = x.permute(0, 1, 3, 2).reshape(b*n, p, d)
        query = self.query[None] + memory[:, -1, None]
        return self.output(self.block(query, memory)).squeeze(-1).reshape(b, n, -1)


class PlainTransformer(nn.Module):
    """Standard patch-token multivariate Transformer and shared flatten head."""
    def __init__(self, cfg, length):
        super().__init__()
        d = cfg['d_model']
        self.patch = cfg['patch_len']
        self.channels = cfg['input_channels']
        self.p = length // self.patch
        self.register_buffer('targets', torch.tensor(cfg['output_indices']))
        self.embed = nn.Linear(self.patch, d, bias=False)
        self.position = nn.Parameter(torch.randn(self.channels, self.p, d) * .02)
        layer = nn.TransformerEncoderLayer(d, cfg['n_heads'], cfg['d_ff'], cfg['dropout'],
                    activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg['e_layers'], norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.output = nn.Linear(self.p*d, cfg['prediction_length'])

    def forward(self, x):
        b, _, _ = x.shape
        z = self.embed(x.transpose(1, 2).unfold(-1, self.patch, self.patch)) + self.position
        z = self.encoder(z.flatten(1, 2)).reshape(b, self.channels, self.p, -1)
        out = self.output(z[:, self.targets].flatten(2)).transpose(1, 2)
        return out + x[:, -1, self.targets][:, None]
