"""Transformer load forecasting with restricted and unrestricted interfaces.

A Transformer encoder summarizes history; an MLP decodes calendar and
optional future temperature features. Select with --model transformer."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn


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


def _resolve_nhead(d_model: int, nhead: int) -> int:
    d_model = int(d_model)
    nhead = int(nhead)
    if d_model % nhead == 0:
        return nhead
    for h in (8, 4, 2, 1):
        if d_model % h == 0:
            return h
    return 1


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(float(dropout))
        pe = torch.zeros(int(max_len), int(d_model))
        position = torch.arange(0, int(max_len), dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, int(d_model), 2, dtype=torch.float32)
            * (-math.log(10000.0) / float(d_model))
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if int(d_model) % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, D)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class SequenceTransformer(nn.Module):
    """Transformer history encoder and MLP forecast decoder."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_fut_temp: bool = False,
        hidden_size: int = 128,
        encoder_layers: int = 2,
        decoder_layers: int = 1,
        dropout: float = 0.1,
        nhead: int = 8,
        dim_feedforward: int | None = None,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.pred_len = int(pred_len)
        self.use_fut_temp = bool(use_fut_temp)
        d_model = int(hidden_size)
        nhead = _resolve_nhead(d_model, nhead)
        ffn = int(dim_feedforward) if dim_feedforward is not None else 4 * d_model

        fut_dim = self.pred_len * int(cal_dim) + int(self.use_fut_temp) * self.pred_len
        dec_in = d_model + fut_dim

        self.input_proj = nn.Linear(int(hist_in_dim), d_model)
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model, max_len=max_seq_len, dropout=dropout
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn,
            dropout=float(dropout),
            batch_first=True,
            activation="relu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=max(1, int(encoder_layers))
        )
        self.decoder = _build_mlp_stack(dec_in, d_model, decoder_layers, dropout)
        self.head = nn.Linear(d_model, self.pred_len)

    def forward(
        self,
        seq: Mapping[str, Any],
        *,
        use_his_temp: bool = True,
        temp_input=None,
    ) -> torch.Tensor:
        x = build_hist_seq(seq, use_his_temp=use_his_temp)  # (N, T, C)
        x = self.pos_encoding(self.input_proj(x))
        h = self.encoder(x)  # (N, T, D)

        last = h[:, -1, :]
        fut = build_fut_vec(seq, temp_input=temp_input if self.use_fut_temp else None)
        return self.head(self.decoder(torch.cat([last, fut], dim=1)))


class RestrictedSequenceTransformer(nn.Module):
    """Encode history with a Transformer and decode calendar features."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        hidden_size: int = 128,
        encoder_layers: int = 2,
        decoder_layers: int = 1,
        dropout: float = 0.1,
        **tf_kw,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.transformer = SequenceTransformer(
            hist_in_dim,
            pred_len,
            cal_dim,
            use_fut_temp=False,
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
            **tf_kw,
        )

    @classmethod
    def from_seq(
        cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **kw
    ) -> "RestrictedSequenceTransformer":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        hist_in_dim = 1 + int(use_his_temp)
        return cls(hist_in_dim, pred_len, cal_dim, use_his_temp=use_his_temp, **kw)

    def forward(self, seq: Mapping[str, Any]) -> torch.Tensor:
        return self.transformer(seq, use_his_temp=self.use_his_temp)


class UnrestrictedSequenceTransformer(nn.Module):
    """Encode history with a Transformer and decode calendar and future temperature."""

    def __init__(
        self,
        hist_in_dim: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        hidden_size: int = 128,
        encoder_layers: int = 2,
        decoder_layers: int = 1,
        dropout: float = 0.1,
        **tf_kw,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.transformer = SequenceTransformer(
            hist_in_dim,
            pred_len,
            cal_dim,
            use_fut_temp=True,
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
            **tf_kw,
        )

    @classmethod
    def from_seq(
        cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **kw
    ) -> "UnrestrictedSequenceTransformer":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        hist_in_dim = 1 + int(use_his_temp)
        return cls(hist_in_dim, pred_len, cal_dim, use_his_temp=use_his_temp, **kw)

    def flatten_base(self, seq: Mapping[str, Any]) -> torch.Tensor:
        hist = build_hist_seq(seq, use_his_temp=self.use_his_temp)
        fut = build_fut_vec(seq)
        return torch.cat([hist.reshape(hist.shape[0], -1), fut], dim=1)

    def forward(self, seq: Mapping[str, Any], temp_input) -> torch.Tensor:
        return self.transformer(
            seq, use_his_temp=self.use_his_temp, temp_input=temp_input
        )


RestrictedModel = RestrictedSequenceTransformer
UnrestrictedModel = UnrestrictedSequenceTransformer
