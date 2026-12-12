import numpy as np
import torch
import torch.nn as nn
from typing import Any, Mapping


def _f32(x) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.float()
    return torch.as_tensor(np.asarray(x, dtype=np.float32))


def _infer_pred_cal_dims(seq: Mapping[str, Any]) -> tuple[int, int]:
    cal = np.asarray(seq["cal_input"])
    if cal.ndim == 3:
        return int(cal.shape[1]), int(cal.shape[2])
    if cal.ndim == 2:
        return 1, int(cal.shape[1])
    raise ValueError(f"cal_input must be 2D or 3D; got shape={cal.shape}")


def build_hist_seq(seq: Mapping[str, Any], *, use_his_temp: bool = True) -> torch.Tensor:
    """Build history channels with shape (N, T, C)."""
    load = _f32(seq["load_input"]).unsqueeze(-1)
    parts = [load]
    if use_his_temp:
        parts.append(_f32(seq["temp_his"]).unsqueeze(-1))
    return torch.cat(parts, dim=-1)


def build_fut_vec(seq: Mapping[str, Any], *, temp_input=None) -> torch.Tensor:
    """Flatten forecast calendar and optional temperature features to (N, fut_dim)."""
    cal = _f32(seq["cal_input"])
    n = cal.shape[0]
    parts = [cal.reshape(n, -1)]
    if temp_input is not None:
        parts.append(_f32(temp_input).reshape(n, -1))
    return torch.cat(parts, dim=1)


def _build_mlp_stack(
    in_dim: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = int(in_dim)
    for _ in range(int(num_layers)):
        layers.append(nn.Linear(d, int(hidden_size)))
        layers.append(nn.ReLU(inplace=True))
        if float(dropout) > 0:
            layers.append(nn.Dropout(float(dropout)))
        d = int(hidden_size)
    return nn.Sequential(*layers)


class SequenceCNN(nn.Module):
    """1D-CNN history encoder and MLP forecast decoder."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_fut_temp: bool = False,
        hidden_size: int = 256,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pred_len = int(pred_len)
        self.use_fut_temp = bool(use_fut_temp)
        fut_dim = self.pred_len * int(cal_dim) + int(self.use_fut_temp) * self.pred_len
        dec_in = int(hidden_size) + fut_dim

        conv_layers: list[nn.Module] = []
        in_ch = int(hist_in_dim)
        for _ in range(int(encoder_layers)):
            conv_layers.append(nn.Conv1d(in_ch, int(hidden_size), kernel_size=3, padding=1))
            conv_layers.append(nn.ReLU(inplace=True))
            if float(dropout) > 0:
                conv_layers.append(nn.Dropout(float(dropout)))
            in_ch = int(hidden_size)
        conv_layers.append(nn.AdaptiveAvgPool1d(1))
        self.encoder = nn.Sequential(*conv_layers)

        self.decoder = _build_mlp_stack(dec_in, hidden_size, decoder_layers, dropout)
        self.head = nn.Linear(int(hidden_size), self.pred_len)

    def _encode_hist(self, seq: Mapping[str, Any], *, use_his_temp: bool) -> torch.Tensor:
        x = build_hist_seq(seq, use_his_temp=use_his_temp).transpose(1, 2)
        return self.encoder(x).squeeze(-1)

    def forward(self, seq: Mapping[str, Any], *, use_his_temp: bool = True, temp_input=None) -> torch.Tensor:
        hist = self._encode_hist(seq, use_his_temp=use_his_temp)
        fut = build_fut_vec(seq, temp_input=temp_input if self.use_fut_temp else None)
        return self.head(self.decoder(torch.cat([hist, fut], dim=1)))


class RestrictedSequenceCNN(nn.Module):
    """Encode history with a CNN and decode calendar features."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        hidden_size: int = 256,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.cnn = SequenceCNN(
            hist_in_dim,
            pred_len,
            cal_dim,
            use_fut_temp=False,
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
        )

    @classmethod
    def from_seq(cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **cnn_kw) -> "RestrictedSequenceCNN":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        hist_in_dim = 1 + int(use_his_temp)
        return cls(hist_in_dim, pred_len, cal_dim, use_his_temp=use_his_temp, **cnn_kw)

    def forward(self, seq: Mapping[str, Any]) -> torch.Tensor:
        return self.cnn(seq, use_his_temp=self.use_his_temp)


class UnrestrictedSequenceCNN(nn.Module):
    """Encode history with a CNN and decode calendar and future temperature."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        hidden_size: int = 256,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.cnn = SequenceCNN(
            hist_in_dim,
            pred_len,
            cal_dim,
            use_fut_temp=True,
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
        )

    @classmethod
    def from_seq(cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **cnn_kw) -> "UnrestrictedSequenceCNN":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        hist_in_dim = 1 + int(use_his_temp)
        return cls(hist_in_dim, pred_len, cal_dim, use_his_temp=use_his_temp, **cnn_kw)

    def flatten_base(self, seq: Mapping[str, Any]) -> torch.Tensor:
        hist = build_hist_seq(seq, use_his_temp=self.use_his_temp)
        fut = build_fut_vec(seq)
        return torch.cat([hist.reshape(hist.shape[0], -1), fut], dim=1)

    def forward(self, seq: Mapping[str, Any], temp_input) -> torch.Tensor:
        return self.cnn(seq, use_his_temp=self.use_his_temp, temp_input=temp_input)


RestrictedModel = RestrictedSequenceCNN
UnrestrictedModel = UnrestrictedSequenceCNN
