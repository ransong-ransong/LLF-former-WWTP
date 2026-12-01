"""Shared24-to24 time-axis correction for the frozen Combined architecture."""
import torch
from torch import nn
from universal_backbone_adapters import UniversalForecast
from full_innovation_models import INDEX


class LinearShortcutForecast(nn.Module):
    def __init__(self, variant, backbone, xs, ys):
        super().__init__()
        assert variant in ['Linear_FreDF', 'Combined_Linear', 'Combined_Linear_Gated']
        self.variant = variant
        if variant != 'Linear_FreDF':
            self.combined = UniversalForecast('PatchTST', backbone, 24, xs, ys, True)
        # Creating the extra path must not consume the backbone's dropout RNG.
        state = torch.get_rng_state()
        self.temporal = nn.Linear(24, 24)
        if variant != 'Linear_FreDF':
            nn.init.zeros_(self.temporal.weight)
            nn.init.zeros_(self.temporal.bias)
            torch.set_rng_state(state)
        if variant == 'Combined_Linear_Gated':
            # sigmoid(0)=.5: the zero correction is exact without two dead gates.
            self.target_logits = nn.Parameter(torch.zeros(4))
        self.register_buffer('indices', torch.tensor(INDEX))
        self.register_buffer('target_ratio', torch.tensor(xs.scale_[INDEX] / [s.scale_[0] for s in ys], dtype=torch.float32))
        self.register_buffer('target_offset', torch.tensor((xs.mean_[INDEX] - [s.mean_[0] for s in ys]) / [s.scale_[0] for s in ys], dtype=torch.float32))

    def forward(self, x):
        assert x.shape[1:] == (24, 11)
        z = x[:, :, self.indices] * self.target_ratio + self.target_offset
        correction = self.temporal(z.transpose(1, 2)).transpose(1, 2)
        if self.variant == 'Linear_FreDF':
            return correction
        if hasattr(self, 'target_logits'):
            correction = correction * self.target_logits.sigmoid()[None, None, :]
        return self.combined(x) + correction
