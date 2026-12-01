"""Official forecasting architectures; Windows-compatible exact Mamba1 scan."""
import ast
import importlib.util
import sys
import types
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat
from config import ROOT, INPUTS

SOURCES = ROOT / '25_mamba_tuning' / 'third_party'

def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

pscan = load_file('_official_cmamba_pscan', SOURCES/'CMamba/layers/Pscan.py').pscan
tree = ast.parse((SOURCES/'mamba_core/mamba_ssm/ops/selective_scan_interface.py').read_text(encoding='utf-8'))
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'selective_scan_ref')
ns = dict(torch=torch, F=F, rearrange=rearrange, repeat=repeat)
exec(compile(ast.Module(body=[node], type_ignores=[]), 'official_selective_scan_ref', 'exec'), ns)
selective_scan_ref = ns['selective_scan_ref']

def selective_scan_parallel(u, delta, A, B, C, D=None, z=None,
                            delta_bias=None, delta_softplus=False, return_last_state=False):
    if B.ndim != 3 or C.ndim != 3 or A.is_complex():
        return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)
    dtype = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None: delta = delta + delta_bias.float()[None, :, None]
    if delta_softplus: delta = F.softplus(delta)
    dt = delta.transpose(1, 2)
    aa = torch.exp(dt.unsqueeze(-1) * A.float())
    bx = dt.unsqueeze(-1) * B.float().transpose(1, 2).unsqueeze(2) * u.transpose(1, 2).unsqueeze(-1)
    states = pscan(aa, bx)
    y = (states * C.float().transpose(1, 2).unsqueeze(2)).sum(-1).transpose(1, 2)
    if D is not None: y = y + u * D.float()[None, :, None]
    if z is not None: y = y * F.silu(z)
    y = y.to(dtype)
    return (y, states[:, -1]) if return_last_state else y

def install_backend():
    if getattr(sys.modules.get('mamba_ssm'), '_wwtp_official', False): return
    package = types.ModuleType('mamba_ssm'); package.__path__ = []
    ops = types.ModuleType('mamba_ssm.ops'); ops.__path__ = []
    interface = types.ModuleType('mamba_ssm.ops.selective_scan_interface')
    interface.selective_scan_fn = selective_scan_parallel
    def unavailable(*args, **kwargs): raise RuntimeError('CUDA fused Mamba kernel unavailable; use official PyTorch path')
    interface.mamba_inner_fn = unavailable
    sys.modules.update({'mamba_ssm': package, 'mamba_ssm.ops': ops,
                        'mamba_ssm.ops.selective_scan_interface': interface})
    package.Mamba = load_file('_official_mamba_simple', SOURCES/'mamba_core/mamba_ssm/modules/mamba_simple.py').Mamba
    package._wwtp_official = True

def official_class(family):
    install_backend()
    for name in list(sys.modules):
        if name.split('.')[0] in ('layers', 'model', 'models', 'utils', 'RevIN'):
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if str(SOURCES) not in p]
    paths = {'S_Mamba': ('S_Mamba', 'model/S_Mamba.py'),
             'TimeMachine': ('TimeMachine/TimeMachine_supervised', 'models/TimeMachine.py'),
             'CMamba': ('CMamba', 'models/CMamba.py')}
    directory, file = paths[family]
    base = SOURCES/directory
    sys.path.insert(0, str(base))
    return load_file('_official_' + family, base/file).Model

class DeterministicGlobalMax1d(nn.Module):
    """Identical output/first-index tie gradient to AdaptiveMaxPool1d(1)."""
    def forward(self, x): return x.max(dim=-1, keepdim=True).values

class OfficialForecast(nn.Module):
    def __init__(self, family, target, lookback, cfg):
        super().__init__()
        self.family, self.target_index = family, INPUTS.index(target)
        c = dict(seq_len=lookback, pred_len=24, enc_in=11, c_out=11,
                 task_name='long_term_forecast', output_attention=False, use_norm=True,
                 embed='timeF', freq='h', class_strategy='projection', activation='gelu',
                 revin=1, residual=1, dconv=2, e_fact=1,
                 dt_rank=32, dt_min=.001, dt_max=.1, dt_init='random', dt_scale=1.,
                 dt_init_floor=1e-4, bias=True, conv_bias=True, pscan=True,
                 reduction=2, avg=True, max=True, gddmlp=True)
        c.update(cfg)
        c.setdefault('d_ff', c.get('d_model', 128))
        c.setdefault('head_dropout', c['dropout'])
        model = official_class(family)
        args = types.SimpleNamespace(**c)
        self.core = model(args, patch_len=c['patch_len'], stride=c['patch_len']//2) if family=='CMamba' else model(args)
        if family=='CMamba':
            for module in self.core.modules():
                if hasattr(module, 'max_pool') and isinstance(module.max_pool, nn.AdaptiveMaxPool1d):
                    assert module.max_pool.output_size == 1
                    module.max_pool = DeterministicGlobalMax1d()
    def forward(self, x):
        # Clone guards against official in-place instance normalization of input views.
        x = x.clone()
        y = self.core(x) if self.family=='TimeMachine' else self.core(x, None, None, None)
        return y[:, :, self.target_index]
