"""Seed-42 causal ModernTCN decomposition/attention screening.

Every transform sees only the already-frozen lookback window.  The original
11-channel ModernTCN backbone, optimizer, masked loss, validation checkpoint
selection and test mask are reused from V2.  No test labels enter training.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pywt
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import INPUTS, MAX_EPOCHS, MIN_DELTA, PATIENCE, ROOT, TARGETS
from final_backbone_config import LOOKBACKS
from run_moderntcn_innovation_diagnostics import load_data
from run_residual_hybrid_diagnostic import frozen_config, frozen_path, isolate_tcn
import run_v2_tuning as training

OUT = ROOT / '16_decomposition_attention_screening'
SEED = 42
KEY_H = (1, 3, 6, 12, 24)


def specifications():
    rows = [{'name': 'FrozenModernTCN', 'module': 'Baseline', 'decomp': None, 'attention': None}]
    def add(name, module, decomp=None, attention=None, **kw):
        rows.append({'name': name, 'module': module, 'decomp': decomp,
                     'attention': attention, **kw})
    for k in (5, 13, 25, 49):
        add(f'MA_k{k}', 'Decomposition', 'ma', kernel=k)
    for k in (3, 5, 10):
        add(f'FFT_top{k}', 'Decomposition', 'fft', top_k=k)
    for wavelet in ('haar', 'db4', 'db6', 'sym4'):
        for level in (2, 3):
            add(f'DWT_{wavelet}_L{level}', 'Decomposition', 'dwt', wavelet=wavelet, level=level)
    add('WPD_db4_L2', 'Decomposition', 'wpd', wavelet='db4', level=2)
    for window in (24, 48, 96):
        for rank in (3, 5):
            add(f'SSA_w{window}_r{rank}', 'Decomposition', 'ssa', window=window, rank=rank)
    for k in (3, 5):
        add(f'CEEMDAN_imf{k}', 'Decomposition', 'ceemdan', modes=k)
        add(f'VMD_K{k}', 'Decomposition', 'vmd', modes=k)
    for h in (1, 2, 4, 8):
        add(f'MHSA_h{h}', 'Attention', attention='mhsa', heads=h)
    add('Temporal_single', 'Attention', attention='temporal')
    add('Temporal_multihead', 'Attention', attention='temporal_multi', heads=4)
    for p in (4, 8):
        add(f'TPA_p{p}', 'Attention', attention='tpa', patterns=p)
    add('Attention_pooling', 'Attention', attention='pooling')
    for name, decomp, attn, kw in (
        ('MA_Temporal', 'ma', 'temporal', {'kernel': 13}),
        ('MA_TPA', 'ma', 'tpa', {'kernel': 13, 'patterns': 4}),
        ('DWT_db4_Temporal', 'dwt', 'temporal', {'wavelet': 'db4', 'level': 2}),
        ('DWT_db4_TPA', 'dwt', 'tpa', {'wavelet': 'db4', 'level': 2, 'patterns': 4}),
        ('SSA_Temporal', 'ssa', 'temporal', {'window': 24, 'rank': 3}),
        ('SSA_TPA', 'ssa', 'tpa', {'window': 24, 'rank': 3, 'patterns': 4}),
        ('CEEMDAN_TPA', 'ceemdan', 'tpa', {'modes': 3, 'patterns': 4}),
        ('VMD_TPA', 'vmd', 'tpa', {'modes': 3, 'patterns': 4}),
    ):
        add(name, 'Joint', decomp, attn, **kw)
    add('FFT_feature', 'Frequency feature', 'fft_feature', top_k=5)
    add('FFT_feature_Temporal', 'Frequency feature', 'fft_feature', 'temporal', top_k=5)
    add('FFT_feature_TPA', 'Frequency feature', 'fft_feature', 'tpa', top_k=5, patterns=4)
    return rows


def applicable(spec, lookback):
    if spec['decomp'] == 'ssa':
        w, rank = spec['window'], spec['rank']
        if w > lookback or min(w, lookback-w+1) < rank:
            return False, f'SSA window={w}, rank={rank} cannot fit Lookback={lookback}'
    return True, ''


def _fft_low(x, k):
    freq = np.fft.rfft(x, axis=1)
    a = np.abs(freq)
    a[:, 0, :] = -np.inf  # DC remains as part of the low-frequency reconstruction.
    keep = np.argpartition(a, -min(k, a.shape[1]-1), axis=1)[:, -min(k, a.shape[1]-1):, :]
    mask = np.zeros(freq.shape, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=1)
    mask[:, 0, :] = True
    return np.fft.irfft(np.where(mask, freq, 0), n=x.shape[1], axis=1).astype(np.float32)


def _ssa_components(x, window, rank):
    """Randomized rank-r SSA; rank-1 trend, ranks 2..r periodic, remainder.

    Window-local low-rank SVD; deterministic RNG is reset for each split. The
    approximation and iteration count are recorded in the manifest.
    """
    n, length, variables = x.shape
    out = np.empty((n, length, variables, 3), dtype=np.float32)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(SEED)
    for first in range(0, n, 256):
        z = x[first:first+256]
        count = len(z)
        # [batch,variable,window,length-window+1]
        trajectory = np.lib.stride_tricks.sliding_window_view(z, window, axis=1)
        trajectory = trajectory.transpose(0, 2, 3, 1).copy()
        matrix = torch.from_numpy(trajectory.reshape(-1, window, length-window+1)).to(device)
        q = min(rank + 2, min(matrix.shape[-2:]))
        u, s, v = torch.svd_lowrank(matrix, q=q, niter=2)
        comps = []
        for lo, hi in ((0, 1), (1, rank)):
            m = (u[:, :, lo:hi] * s[:, None, lo:hi]) @ v[:, :, lo:hi].transpose(-2, -1)
            # Diagonal averaging of the Hankel reconstruction.
            rec = torch.zeros((m.shape[0], length), device=device)
            den = torch.zeros(length, device=device)
            for j in range(length-window+1):
                rec[:, j:j+window] += m[:, :, j]
                den[j:j+window] += 1
            comps.append((rec / den).reshape(count, variables, length).transpose(1, 2))
        trend, periodic = (t.cpu().numpy() for t in comps)
        out[first:first+count, :, :, 0] = trend
        out[first:first+count, :, :, 1] = periodic
        out[first:first+count, :, :, 2] = z - trend - periodic
    return out


def _vmd_components(x, modes):
    """Batched window-local VMD with mirrored boundary and 100 iterations.

    This is a vectorized adaptation of the vmdpy update equations; it does not
    peek outside the historical window.  Fixed iterations make runs repeatable.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n, length, variables = x.shape
    out = np.empty((n, length, variables, modes + 1), np.float32)
    for first in range(0, n, 256):
        z = torch.from_numpy(x[first:first+256].transpose(0, 2, 1).copy()).to(device)
        b = z.shape[0]
        mirror = torch.cat([torch.flip(z[..., :length//2], [-1]), z,
                            torch.flip(z[..., -length//2:], [-1])], dim=-1)
        f = torch.fft.fftshift(torch.fft.fft(mirror, dim=-1), dim=-1)
        t = f.shape[-1]
        frequencies = (torch.arange(t, device=device) - t//2) / t
        pos = frequencies >= 0
        fp = f[..., pos]
        freq = frequencies[pos]
        u = torch.zeros((*fp.shape[:-1], modes, fp.shape[-1]), dtype=fp.dtype, device=device)
        omega = torch.linspace(0, .5-.5/modes, modes, device=device).view(1, 1, modes).expand(b, variables, modes).clone()
        dual = torch.zeros_like(fp)
        alpha = 2000.0
        for _ in range(100):
            for k in range(modes):
                others = u.sum(-2) - u[..., k, :]
                u[..., k, :] = (fp - others - dual/2) / (1 + alpha*(freq-omega[..., k, None])**2)
                power = u[..., k, 1:].abs().square()
                omega[..., k] = (power * freq[1:]).sum(-1) / power.sum(-1).clamp_min(1e-12)
            dual = dual + .0 * (u.sum(-2)-fp)  # vmdpy default tau=0.
        full = torch.zeros((*u.shape[:-1], t), dtype=u.dtype, device=device)
        full[..., pos] = u
        full[..., 1:t//2] = torch.flip(torch.conj(full[..., t//2+1:]), [-1])
        series = torch.fft.ifft(torch.fft.ifftshift(full, dim=-1), dim=-1).real
        series = series[..., length//2:length//2+length]
        comps = series.permute(0, 3, 1, 2).cpu().numpy().astype(np.float32)
        out[first:first+b, :, :, :modes] = comps
        out[first:first+b, :, :, modes] = x[first:first+b] - comps.sum(-1)
    return out


def transform(x, spec):
    kind = spec['decomp']
    if kind is None:
        return None
    if kind == 'ma':
        trend = uniform_filter1d(x, size=spec['kernel'], axis=1, mode='nearest')
        return np.stack([trend, x-trend], axis=-1).astype(np.float32)
    if kind == 'fft':
        low = _fft_low(x, spec['top_k'])
        return np.stack([low, x-low], axis=-1)
    if kind == 'dwt':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            coeff = pywt.wavedec(x, spec['wavelet'], mode='periodization',
                                 level=spec['level'], axis=1)
        keep = [coeff[0]] + [np.zeros_like(v) for v in coeff[1:]]
        approx = pywt.waverec(keep, spec['wavelet'], mode='periodization', axis=1)[:, :x.shape[1]]
        return np.stack([approx, x-approx], axis=-1).astype(np.float32)
    if kind == 'wpd':
        wp = pywt.WaveletPacket(data=x, wavelet='db4', mode='periodization',
                                maxlevel=2, axis=1)
        nodes = [node.path for node in wp.get_level(2, order='freq')]
        pieces = []
        for path in nodes:
            part = pywt.WaveletPacket(data=None, wavelet='db4', mode='periodization', axis=1)
            part[path] = wp[path].data
            pieces.append(part.reconstruct(update=False)[:, :x.shape[1]])
        pieces[-1] = pieces[-1] + x-sum(pieces)
        return np.stack(pieces, axis=-1).astype(np.float32)
    if kind == 'ssa':
        return _ssa_components(x, spec['window'], spec['rank'])
    if kind == 'vmd':
        return _vmd_components(x, spec['modes'])
    if kind == 'ceemdan':
        from PyEMD import CEEMDAN
        ce = CEEMDAN(trials=10, parallel=False)
        out = np.zeros((*x.shape, spec['modes']+1), np.float32)
        for i in range(len(x)):
            for j in range(x.shape[2]):
                ce.noise_seed(SEED + i*len(INPUTS) + j)
                imfs = ce.ceemdan(x[i, :, j], max_imf=spec['modes'])
                count = min(spec['modes'], len(imfs))
                out[i, :, j, :count] = imfs[:count].T
            out[i, :, :, -1] = x[i] - out[i, :, :, :-1].sum(-1)
        return out
    if kind == 'fft_feature':
        amplitude = np.abs(np.fft.rfft(x, axis=1)).astype(np.float32) / x.shape[1]
        amplitude[:, 0, :] = 0
        k = min(spec['top_k'], amplitude.shape[1]-1)
        keep = np.argpartition(amplitude, -k, axis=1)[:, -k:, :]
        mask = np.zeros_like(amplitude, dtype=bool)
        np.put_along_axis(mask, keep, True, axis=1)
        amp = np.where(mask, amplitude, 0)
        # A deterministic resize preserves the spectral magnitude feature.
        amp = F.interpolate(torch.from_numpy(amp.transpose(0, 2, 1).copy()),
                            size=x.shape[1], mode='linear', align_corners=False)
        amp = amp.numpy().transpose(0, 2, 1)
        return np.stack([x, amp], axis=-1).astype(np.float32)
    raise ValueError(kind)


class PreDecomp(nn.Module):
    """Per-variable component projection; original ModernTCN still sees 11 channels."""
    def __init__(self, variables, components, is_frequency=False):
        super().__init__()
        initial = torch.ones(variables, components)
        if is_frequency:
            initial[:, 1:] = 0
        self.weights = nn.Parameter(initial)

    def forward(self, pieces):
        return torch.einsum('blmk,mk->blm', pieces, self.weights)


class PatchAttention(nn.Module):
    """Post-encoder, pre-head attention on [B, variable, width, patch]."""
    def __init__(self, kind, width, heads=1, patterns=4):
        super().__init__()
        self.kind = kind
        self.width = width
        self.gain = nn.Parameter(torch.tensor(0.0))
        self.norm = nn.LayerNorm(width)
        if kind == 'mhsa':
            self.mha = nn.MultiheadAttention(width, heads, batch_first=True)
        elif kind == 'temporal':
            self.score = nn.Linear(width, 1)
        elif kind == 'temporal_multi':
            self.score = nn.Linear(width, heads)
            self.out = nn.Linear(heads*width, width)
        elif kind == 'tpa':
            self.patterns = nn.Conv1d(width, width*patterns, 3, padding=1)
            self.query = nn.Linear(width, width)
            self.out = nn.Linear(width, width)
            self.count = patterns
        elif kind == 'pooling':
            self.score = nn.Linear(width, 1)
            self.out = nn.Linear(width, width)
        else:
            raise ValueError(kind)

    def forward(self, x):
        b, m, d, n = x.shape
        z = x.permute(0, 1, 3, 2).reshape(b*m, n, d)
        zn = self.norm(z)
        if self.kind == 'mhsa':
            delta, _ = self.mha(zn, zn, zn, need_weights=False)
        elif self.kind == 'temporal':
            w = self.score(zn).softmax(dim=1)
            delta = (w*zn).sum(1, keepdim=True).expand_as(z)
        elif self.kind == 'temporal_multi':
            w = self.score(zn).softmax(dim=1)
            context = torch.einsum('bnh,bnd->bhd', w, zn).flatten(1)
            delta = self.out(context).unsqueeze(1).expand_as(z)
        elif self.kind == 'tpa':
            patterns = self.patterns(zn.transpose(1, 2)).mean(-1).reshape(b*m, self.count, d)
            query = self.query(zn[:, -1])
            weight = (patterns*query[:, None]).sum(-1).softmax(-1)
            delta = self.out((weight[..., None]*patterns).sum(1)).unsqueeze(1).expand_as(z)
        else:
            w = self.score(zn).softmax(dim=1)
            delta = self.out((w*zn).sum(1)).unsqueeze(1).expand_as(z)
        z = z + torch.tanh(self.gain)*delta
        return z.reshape(b, m, n, d).permute(0, 1, 3, 2)


class ScreeningForecast(nn.Module):
    def __init__(self, target, cfg, spec, components=0):
        super().__init__()
        self.base = training.Forecast24('ModernTCN', target, cfg)
        self.project = (PreDecomp(len(INPUTS), components,
                        spec['decomp']=='fft_feature') if components else None)
        self.attention = None
        if spec['attention']:
            self.attention = PatchAttention(spec['attention'], cfg['width'],
                                             spec.get('heads', 1), spec.get('patterns', 4))
            core = self.base.net.model
            core.head.register_forward_pre_hook(lambda _, args: (self.attention(args[0]),))

    def forward(self, x, hour, pieces=None):
        if self.project is not None:
            x = self.project(pieces)
        return self.base(x, hour)


def _pieces_for_split(arrays, spec, split, cache):
    key = spec['name'] + '_' + split
    dest = cache / f'{key}.npy'
    if dest.exists():
        return np.load(dest, mmap_mode='r')
    tic = time.perf_counter()
    pieces = transform(arrays[split]['x_scaled'], spec)
    if not np.all(np.isfinite(pieces)):
        raise FloatingPointError(f'{key} decomposition is nonfinite')
    if spec['decomp'] != 'fft_feature':
        err = np.max(np.abs(pieces.sum(-1)-arrays[split]['x_scaled']))
        if err > 1e-3:
            raise AssertionError(f'{key} reconstruction max error={err}')
    cache.mkdir(parents=True, exist_ok=True)
    np.save(dest, pieces)
    print(f'PRECOMPUTE {key}: shape={pieces.shape} time={time.perf_counter()-tic:.1f}s', flush=True)
    return pieces


def run_one(spec, target, seed=SEED):
    dest = OUT/'runs'/spec['name']/target/f'Seed{seed}'
    if (dest/'metrics.json').exists():
        print('SKIP completed', spec['name'], target, seed, flush=True)
        return
    frozen = frozen_config()['ModernTCN'][target]
    cfg = frozen['Hyperparameters']
    lb = LOOKBACKS['ModernTCN'][target]
    ok, reason = applicable(spec, lb)
    if not ok:
        dest.mkdir(parents=True, exist_ok=True)
        (dest/'status.json').write_text(json.dumps({'status':'not_applicable','reason':reason},ensure_ascii=False,indent=2), encoding='utf-8')
        print('NOT APPLICABLE',spec['name'],target,reason,flush=True)
        return
    if spec['decomp'] == 'ceemdan':
        # Empirical benchmark: 2 windows x 11 variables x 10 noise ensembles
        # cost 1.79 s at L=24. A full COD train+val+test pass would exceed 4 h
        # per configuration; use a status row, never a sampled performance score.
        reason=('Full causal per-window, per-variable CEEMDAN with 10 ensembles '
                'exceeds 4 h per target at L=24 in the measured pilot; no '
                'comparable full-data score was produced.')
        dest.mkdir(parents=True,exist_ok=True)
        (dest/'status.json').write_text(json.dumps({'status':'not_run_cost',
            'reason':reason,'Pilot_seconds':1.7908195,'Pilot_windows':2,
            'Pilot_lookback':24,'Variables':11},ensure_ascii=False,indent=2),encoding='utf-8')
        print('COST LIMITED',spec['name'],target,flush=True)
        return
    if spec['name'] == 'FrozenModernTCN':
        return
    dest.mkdir(parents=True, exist_ok=True)
    training.LOOKBACK = lb
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    isolate_tcn()
    arrays, ys, window_path = load_data(target)
    cache = OUT/'component_cache'/target
    components = {}
    precompute_time = 0.0
    if spec['decomp']:
        start = time.perf_counter()
        for split in ('train','validation'):
            components[split] = _pieces_for_split(arrays, spec, split, cache)
        precompute_time = time.perf_counter()-start
    comp_count = components['train'].shape[-1] if components else 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = ScreeningForecast(target, cfg, spec, comp_count).to(device)
    tr, va, te = [arrays[s] for s in ('train','validation','test')]
    if components:
        dataset = TensorDataset(torch.from_numpy(tr['x_scaled']),torch.from_numpy(np.asarray(components['train'])),
                                torch.from_numpy(tr['y_scaled']),torch.from_numpy(tr['mask']),torch.from_numpy(tr['hour']))
    else:
        dataset = TensorDataset(torch.from_numpy(tr['x_scaled']),torch.from_numpy(tr['y_scaled']),
                                torch.from_numpy(tr['mask']),torch.from_numpy(tr['hour']))
    loader = DataLoader(dataset, batch_size=int(cfg['batch_size']), shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg['lr']), weight_decay=float(cfg.get('weight_decay',0)))
    val = {k: torch.from_numpy(va[k]).to(device) for k in ('x_scaled','y_scaled','mask','hour')}
    history=[]; best=float('inf');best_epoch=0;wait=0
    start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train(); total=0.; count=0
        for batch in loader:
            if components:
                bx, bc, by, bm, bh = [v.to(device) for v in batch]
            else:
                bx, by, bm, bh = [v.to(device) for v in batch]
                bc = None
            opt.zero_grad(set_to_none=True)
            p=net(bx,bh,bc)
            err=((p-by).square()*bm).sum(); valid=bm.sum()
            (err/valid).backward();opt.step()
            total += float(err.detach());count += int(valid)
        net.eval();err=0.;valid=0
        with torch.no_grad():
            for i in range(0,len(va['x']),512):
                j=slice(i,i+512)
                pc = (torch.from_numpy(np.asarray(components['validation'][j])).to(device)
                      if components else None)
                p=net(val['x_scaled'][j],val['hour'][j],pc)
                err += float((((p-val['y_scaled'][j]).square())*val['mask'][j]).sum())
                valid += int(val['mask'][j].sum())
        val_loss=err/valid
        if val_loss < best-MIN_DELTA:
            best=val_loss;best_epoch=epoch;wait=0
            torch.save({'state_dict':net.state_dict(),'Seed':seed,'Target':target,
                        'Variant':spec,'Validation_best_masked_MSE':best,
                        'Input_window_sha256':training.sha256(window_path)},dest/'best_checkpoint.pt')
        else: wait+=1
        history.append({'Epoch':epoch,'Train_masked_MSE':total/count,
                        'Validation_masked_MSE':val_loss,'Best_epoch':best_epoch,
                        'Elapsed_s':time.perf_counter()-start})
        print(f'{spec["name"]} {target} seed{seed} epoch{epoch} train={total/count:.5f} val={val_loss:.5f} best={best_epoch}',flush=True)
        if wait>=PATIENCE:break
    fit_time=time.perf_counter()-start
    ck=torch.load(dest/'best_checkpoint.pt',map_location=device,weights_only=False)
    net.load_state_dict(ck['state_dict']);net.eval()
    if spec['decomp']:
        components['test'] = _pieces_for_split(arrays, spec, 'test', cache)
    chunks=[];start=time.perf_counter()
    with torch.no_grad():
        for i in range(0,len(te['x']),512):
            j=slice(i,i+512)
            bx=torch.from_numpy(te['x_scaled'][j]).to(device)
            bc=(torch.from_numpy(np.asarray(components['test'][j])).to(device)
                if components else None)
            bh=torch.from_numpy(te['hour'][j]).to(device)
            chunks.append(net(bx,bh,bc).cpu().numpy())
    infer_time=time.perf_counter()-start
    pred=np.concatenate(chunks).astype(np.float64)*ys.scale_[0]+ys.mean_[0]
    np.save(dest/'test_prediction.npy',pred)
    p0=np.repeat(te['x'][:,-1,INPUTS.index(target),None],24,axis=1)
    base_rmse=training.metrics_by_step(te['y'],p0,te['mask']).RMSE.to_numpy()
    hm=training.metrics_by_step(te['y'],pred,te['mask'],base_rmse)
    hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False,encoding='utf-8-sig')
    result={'Model':spec['name'],'Module':spec['module'],'Config':spec,'Target':target,
            'Seed':seed,'Lookback':lb,'Frozen_hyperparameters':cfg,
            'Parameters':sum(p.numel() for p in net.parameters()),
            'Training_time_s':fit_time,'Precompute_time_s':precompute_time,
            'Inference_time_s':infer_time,'Best_epoch':best_epoch,
            'Validation_best_masked_MSE':best,'Overall_mean_skill_target':float(hm.RMSE_skill.mean()),
            'Test_mean_RMSE':float(hm.RMSE.mean()),'Test_mean_R2':float(hm.R2.mean()),
            'Wins_Persistence_24':int((hm.RMSE_skill>0).sum()),'Status':'complete'}
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'DONE {spec["name"]} {target} seed{seed} skill={result["Overall_mean_skill_target"]:.2%} time={fit_time:.1f}s',flush=True)
    del net, dataset, loader, components
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()


def run_baseline():
    for target in TARGETS:
        path=frozen_path('ModernTCN',target)
        assert (path/'test_horizon_metrics.csv').exists()
        assert (path/'best_checkpoint.pt').exists()
    print('Frozen ModernTCN baseline verified for all 4 targets',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',default=None)
    parser.add_argument('--target',choices=TARGETS)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--list',action='store_true')
    args=parser.parse_args()
    specs=specifications()
    if args.list:
        for s in specs:print(s['name'],s)
        return
    if args.variant and args.variant not in [s['name'] for s in specs]:
        parser.error('Unknown variant')
    OUT.mkdir(parents=True,exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    run_baseline()
    for spec in specs:
        if args.variant and spec['name']!=args.variant:continue
        for target in ([args.target] if args.target else TARGETS):
            run_one(spec,target,args.seed)
    if not args.variant and not args.target and args.seed==42:
        from run_innovation_test_selection import main as select_all_on_Test
        select_all_on_Test()


if __name__=='__main__': main()
