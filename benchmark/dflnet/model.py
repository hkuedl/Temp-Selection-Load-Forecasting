"""DflNet-T: temperature-only, single-point adaptation of Niu et al. (2026).

External channels: [load, observed temperature]. No calendar/future inputs.
Core operations follow Section II, equations (1)-(15). Tensor-axis choices
and single-point head adaptations are documented in DFLNET_T_REPRODUCTION.txt.
"""
import torch
from torch import nn
from torch.nn import functional as F


class DynamicForwardLag(nn.Module):
    def __init__(self, max_lag=5, hidden_dim=128):
        super().__init__()
        self.max_lag = max_lag
        self.weight_net = nn.Sequential(nn.Linear(2, hidden_dim), nn.ReLU(),
                                        nn.Linear(hidden_dim, 2))

    def lag_features(self, x):
        """[B,L,2] -> [B,L,2,Q+1]; x[s,load] becomes x[s+q,load]."""
        return torch.stack([
            torch.stack((F.pad(x[:, q:, 0], (0, q)), x[:, :, 1]), dim=-1)
            for q in range(self.max_lag + 1)
        ], dim=-1)

    def forward(self, x, return_weights=False):
        lags = self.lag_features(x)
        # Eq. (2): score EACH shifted feature vector with the shared network.
        weights = self.weight_net(lags.transpose(-1, -2)).transpose(-1, -2).softmax(dim=-1)
        fused = (weights * lags).sum(dim=-1)
        return (fused, weights) if return_weights else fused


class TurningPointAttention(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(),
                                       nn.Linear(hidden_dim, 2), nn.Sigmoid())

    @staticmethod
    def turning_mask(x):
        """Strict negative-to-positive slope change in fused LOAD, endpoints false.

        The hard detector is piecewise constant; learned sigmoid weights still
        receive gradients, as does the DFLM via the residual feature path.
        """
        delta = x[:, 1:, 0] - x[:, :-1, 0]
        middle = (delta[:, :-1] < 0) & (delta[:, 1:] > 0)
        return F.pad(middle, (1, 1)).unsqueeze(-1)  # [B,L,1], broadcast channels

    def forward(self, x):
        return x + self.turning_mask(x).to(x.dtype) * self.attention(x)


class TimeAxisLayerNorm(nn.Module):
    """Normalize time independently for each channel in [B,L,C].

    Affine parameters have shape [L] and are shared across channels, matching
    the standard LayerNorm(L) used in the Yueyang axis experiment.
    """
    def __init__(self, input_length):
        super().__init__()
        self.norm = nn.LayerNorm(input_length)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class TemporalChannelMixing(nn.Module):
    """Eq. (8)-(15): temporal MLP -> Add/Norm -> channel MLP -> Add/Norm.

    Both LayerNorms normalize time per channel. This is an implementation
    choice: Fs in Eq. 12 does not explicitly identify tensor axes. The joint
    option exists only to restore historical v1 checkpoints.
    """
    def __init__(self, input_length=168, hidden_dim=128, normalization_axis='time'):
        super().__init__()
        if normalization_axis not in ('time', 'joint'):
            raise ValueError('normalization_axis must be time or joint')
        def make_norm():
            return (TimeAxisLayerNorm(input_length) if normalization_axis == 'time'
                    else nn.LayerNorm((input_length, 2)))
        self.temporal_norm = make_norm()
        self.temporal_mlp = nn.Sequential(nn.Linear(input_length, hidden_dim), nn.GELU(),
                                          nn.Linear(hidden_dim, input_length))
        self.channel_norm = make_norm()
        self.channel_mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 2))

    def forward(self, x):
        xt = x.transpose(1, 2)  # [B,2,L]; Linear operates on L
        x = self.temporal_norm(x + self.temporal_mlp(xt).transpose(1, 2))
        return self.channel_norm(x + self.channel_mlp(x))


class DflNetT(nn.Module):
    BACKEND = 'torch'

    def __init__(self, input_length=168, max_lag=5, hidden_dim=128, output_length=1,
                 *, normalization_axis='time'):
        super().__init__()
        if input_length < 3 or not 0 <= max_lag < input_length or hidden_dim < 1:
            raise ValueError('invalid DflNet-T dimensions')
        if output_length != 1:
            raise ValueError('DflNet-T is a direct single-point benchmark; output_length must be 1')
        self.input_length = input_length
        self.dflm = DynamicForwardLag(max_lag, hidden_dim)
        self.tpa = TurningPointAttention(hidden_dim)
        self.tcmix = TemporalChannelMixing(input_length, hidden_dim, normalization_axis)
        # Task adaptation: 2L+1 parameters, direct target t, no recursive rollout.
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(input_length * 2, 1))

    def forward(self, x):
        if isinstance(x, dict):
            x = x['history']  # Adapter for the existing Trainer only.
        return self.head(self.tcmix(self.tpa(self.dflm(x))))
