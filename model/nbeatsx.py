"""N-BEATSx load forecasting with restricted and unrestricted interfaces.

The restricted model uses load history, optional temperature history, and
calendar covariates. The unrestricted model also uses future temperature."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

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


def _infer_seq_len(seq: Mapping[str, Any]) -> int:
    load = np.asarray(seq["load_input"])
    if load.ndim >= 2:
        return int(load.shape[1])
    raise ValueError(f"load_input must have at least two dimensions [N, seq_len]; got shape={load.shape}")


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


# Basis


class IdentityBasis(nn.Module):
    def __init__(self, backcast_size: int, forecast_size: int, out_features: int = 1):
        super().__init__()
        self.out_features = out_features
        self.forecast_size = forecast_size
        self.backcast_size = backcast_size

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        backcast = theta[:, : self.backcast_size]
        forecast = theta[:, self.backcast_size :]
        forecast = forecast.reshape(len(forecast), -1, self.out_features)
        return backcast, forecast


class TrendBasis(nn.Module):
    def __init__(
        self,
        degree_of_polynomial: int,
        backcast_size: int,
        forecast_size: int,
        out_features: int = 1,
    ):
        super().__init__()
        self.out_features = out_features
        polynomial_size = degree_of_polynomial + 1
        self.backcast_basis = nn.Parameter(
            torch.tensor(
                np.concatenate(
                    [
                        np.power(
                            np.arange(backcast_size, dtype=float) / backcast_size, i
                        )[None, :]
                        for i in range(polynomial_size)
                    ]
                ),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        self.forecast_basis = nn.Parameter(
            torch.tensor(
                np.concatenate(
                    [
                        np.power(
                            np.arange(forecast_size, dtype=float) / forecast_size, i
                        )[None, :]
                        for i in range(polynomial_size)
                    ]
                ),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        polynomial_size = self.forecast_basis.shape[0]
        backcast_theta = theta[:, :polynomial_size]
        forecast_theta = theta[:, polynomial_size:]
        forecast_theta = forecast_theta.reshape(
            len(forecast_theta), polynomial_size, -1
        )
        backcast = torch.einsum("bp,pt->bt", backcast_theta, self.backcast_basis)
        forecast = torch.einsum("bpq,pt->btq", forecast_theta, self.forecast_basis)
        return backcast, forecast


class SeasonalityBasis(nn.Module):
    def __init__(
        self,
        harmonics: int,
        backcast_size: int,
        forecast_size: int,
        out_features: int = 1,
    ):
        super().__init__()
        self.out_features = out_features
        frequency = np.append(
            np.zeros(1, dtype=float),
            np.arange(harmonics, harmonics / 2 * forecast_size, dtype=float)
            / harmonics,
        )[None, :]
        backcast_grid = (
            -2
            * np.pi
            * (np.arange(backcast_size, dtype=float)[:, None] / forecast_size)
            * frequency
        )
        forecast_grid = (
            2
            * np.pi
            * (np.arange(forecast_size, dtype=float)[:, None] / forecast_size)
            * frequency
        )

        backcast_cos_template = torch.tensor(
            np.transpose(np.cos(backcast_grid)), dtype=torch.float32
        )
        backcast_sin_template = torch.tensor(
            np.transpose(np.sin(backcast_grid)), dtype=torch.float32
        )
        backcast_template = torch.cat(
            [backcast_cos_template, backcast_sin_template], dim=0
        )

        forecast_cos_template = torch.tensor(
            np.transpose(np.cos(forecast_grid)), dtype=torch.float32
        )
        forecast_sin_template = torch.tensor(
            np.transpose(np.sin(forecast_grid)), dtype=torch.float32
        )
        forecast_template = torch.cat(
            [forecast_cos_template, forecast_sin_template], dim=0
        )

        self.backcast_basis = nn.Parameter(backcast_template, requires_grad=False)
        self.forecast_basis = nn.Parameter(forecast_template, requires_grad=False)

    def forward(self, theta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        harmonic_size = self.forecast_basis.shape[0]
        backcast_theta = theta[:, :harmonic_size]
        forecast_theta = theta[:, harmonic_size:]
        forecast_theta = forecast_theta.reshape(len(forecast_theta), harmonic_size, -1)
        backcast = torch.einsum("bp,pt->bt", backcast_theta, self.backcast_basis)
        forecast = torch.einsum("bpq,pt->btq", forecast_theta, self.forecast_basis)
        return backcast, forecast


class ExogenousBasis(nn.Module):
    def __init__(self, forecast_size: int):
        super().__init__()
        self.forecast_size = forecast_size

    def forward(
        self, theta: torch.Tensor, futr_exog: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        backcast_basis = futr_exog[:, : -self.forecast_size, :].permute(0, 2, 1)
        forecast_basis = futr_exog[:, -self.forecast_size :, :].permute(0, 2, 1)
        cut_point = forecast_basis.shape[1]
        backcast_theta = theta[:, cut_point:]
        forecast_theta = theta[:, :cut_point].reshape(len(theta), cut_point, -1)

        backcast = torch.einsum("bp,bpt->bt", backcast_theta, backcast_basis)
        forecast = torch.einsum("bpq,bpt->btq", forecast_theta, forecast_basis)
        return backcast, forecast


class NBEATSxBlock(nn.Module):
    def __init__(
        self,
        input_size: int,
        h: int,
        futr_input_size: int,
        hist_input_size: int,
        stat_input_size: int,
        n_theta: int,
        mlp_units: List[List[int]],
        basis: nn.Module,
        dropout_prob: float,
        activation: str,
    ):
        super().__init__()
        self.h = h
        self.dropout_prob = dropout_prob
        self.input_size = input_size
        self.futr_input_size = futr_input_size
        self.hist_input_size = hist_input_size
        self.stat_input_size = stat_input_size

        activ = getattr(nn, activation)()

        mlp_in = (
            input_size
            + hist_input_size * input_size
            + futr_input_size * (input_size + h)
            + stat_input_size
        )

        hidden_layers: List[nn.Module] = [
            nn.Linear(in_features=mlp_in, out_features=mlp_units[0][0])
        ]
        for layer in mlp_units:
            hidden_layers.append(nn.Linear(in_features=layer[0], out_features=layer[1]))
            hidden_layers.append(activ)
            if self.dropout_prob > 0:
                hidden_layers.append(nn.Dropout(p=self.dropout_prob))

        hidden_layers.append(
            nn.Linear(in_features=mlp_units[-1][1], out_features=n_theta)
        )
        self.layers = nn.Sequential(*hidden_layers)
        self.basis = basis

    def forward(
        self,
        insample_y: torch.Tensor,
        futr_exog: torch.Tensor,
        hist_exog: torch.Tensor,
        stat_exog: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = insample_y.shape[0]
        x = insample_y
        if self.hist_input_size > 0:
            x = torch.cat((x, hist_exog.reshape(batch_size, -1)), dim=1)
        if self.futr_input_size > 0:
            x = torch.cat((x, futr_exog.reshape(batch_size, -1)), dim=1)
        if self.stat_input_size > 0:
            x = torch.cat((x, stat_exog.reshape(batch_size, -1)), dim=1)

        theta = self.layers(x)

        if isinstance(self.basis, ExogenousBasis):
            fe = futr_exog
            if self.futr_input_size > 0 and self.stat_input_size > 0:
                fe = torch.cat(
                    (fe, stat_exog.unsqueeze(1).expand(-1, fe.shape[1], -1)),
                    dim=2,
                )
            elif self.futr_input_size > 0:
                fe = futr_exog
            elif self.stat_input_size > 0:
                fe = stat_exog.unsqueeze(1).expand(
                    -1, self.input_size + self.h, -1
                )
            else:
                raise ValueError("ExogenousBasis requires future or static covariates")
            return self.basis(theta, fe)

        return self.basis(theta)


# Core N-BEATSx


class SequenceNBEATSx(nn.Module):
    """Stack N-BEATSx blocks behind the shared forecasting interface."""

    _OUT = 1

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_fut_temp: bool = False,
        use_his_temp: bool = True,
        hidden_size: int = 256,
        num_layers: int = 2,
        n_blocks_per_stack: int = 1,
        dropout: float = 0.1,
        stack_types: Optional[List[str]] = None,
        n_blocks: Optional[List[int]] = None,
        n_harmonics: int = 2,
        n_polynomials: int = 2,
        shared_weights: bool = False,
        activation: str = "ReLU",
        mlp_units: Optional[List[List[int]]] = None,
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.cal_dim = int(cal_dim)
        self.use_fut_temp = bool(use_fut_temp)
        self.use_his_temp = bool(use_his_temp)

        self.futr_input_size = int(self.use_fut_temp) + self.cal_dim
        self.hist_input_size = int(self.use_his_temp)
        self.stat_input_size = 0

        h = self.pred_len
        if stack_types is None:

            if h == 1:
                stack_types = ["identity", "exogenous"]
            else:
                stack_types = ["identity", "trend", "seasonality", "exogenous"]
        self.stack_types = list(stack_types)

        if n_blocks is None:
            n_blocks = [max(1, int(n_blocks_per_stack))] * len(self.stack_types)
        self.n_blocks = list(n_blocks)
        if len(self.n_blocks) != len(self.stack_types):
            raise ValueError("n_blocks and stack_types must have matching lengths")

        if h == 1 and (
            "seasonality" in self.stack_types or "trend" in self.stack_types
        ):
            raise ValueError(
                "Trend and seasonality stacks require pred_len > 1; "
                "change stack_types or increase pred_len"
            )
        if "exogenous" in self.stack_types and self.futr_input_size == 0:
            raise ValueError("Exogenous stacks require at least one known future temperature or calendar channel")

        self.n_harmonics = int(n_harmonics)
        self.n_polynomials = int(n_polynomials)
        self.shared_weights = bool(shared_weights)
        self.activation = str(activation)

        if mlp_units is None:
            mlp_units = [[int(hidden_size), int(hidden_size)]] * max(1, int(num_layers))

        blocks = self._create_stack(
            h=h,
            input_size=self.seq_len,
            futr_input_size=self.futr_input_size,
            hist_input_size=self.hist_input_size,
            stat_input_size=self.stat_input_size,
            stack_types=self.stack_types,
            n_blocks=self.n_blocks,
            mlp_units=mlp_units,
            dropout_prob_theta=float(dropout),
            activation=self.activation,
            shared_weights=self.shared_weights,
            n_polynomials=self.n_polynomials,
            n_harmonics=self.n_harmonics,
        )
        self.blocks = nn.ModuleList(blocks)

    def _create_stack(
        self,
        h: int,
        input_size: int,
        futr_input_size: int,
        hist_input_size: int,
        stat_input_size: int,
        stack_types: List[str],
        n_blocks: List[int],
        mlp_units: List[List[int]],
        dropout_prob_theta: float,
        activation: str,
        shared_weights: bool,
        n_polynomials: int,
        n_harmonics: int,
    ) -> List[nn.Module]:
        block_list: List[nn.Module] = []
        for i, st in enumerate(stack_types):
            for block_id in range(n_blocks[i]):
                if shared_weights and block_id > 0:
                    nbeats_block = block_list[-1]
                else:
                    if st == "seasonality":
                        n_theta = (
                            2
                            * (self._OUT + 1)
                            * int(np.ceil(n_harmonics / 2 * h) - (n_harmonics - 1))
                        )
                        basis: nn.Module = SeasonalityBasis(
                            harmonics=n_harmonics,
                            backcast_size=input_size,
                            forecast_size=h,
                            out_features=self._OUT,
                        )
                    elif st == "trend":
                        n_theta = (self._OUT + 1) * (n_polynomials + 1)
                        basis = TrendBasis(
                            degree_of_polynomial=n_polynomials,
                            backcast_size=input_size,
                            forecast_size=h,
                            out_features=self._OUT,
                        )
                    elif st == "identity":
                        n_theta = input_size + self._OUT * h
                        basis = IdentityBasis(
                            backcast_size=input_size,
                            forecast_size=h,
                            out_features=self._OUT,
                        )
                    elif st == "exogenous":
                        n_theta = 2 * (futr_input_size + stat_input_size)
                        basis = ExogenousBasis(forecast_size=h)
                    else:
                        raise ValueError(f"Unknown stack type: {st!r}")

                    nbeats_block = NBEATSxBlock(
                        input_size=input_size,
                        h=h,
                        futr_input_size=futr_input_size,
                        hist_input_size=hist_input_size,
                        stat_input_size=stat_input_size,
                        n_theta=n_theta,
                        mlp_units=mlp_units,
                        basis=basis,
                        dropout_prob=dropout_prob_theta,
                        activation=activation,
                    )
                block_list.append(nbeats_block)
        return block_list

    def _futr_exog(
        self,
        seq: Mapping[str, Any],
        *,
        temp_input=None,
    ) -> torch.Tensor:
        """Build known exogenous inputs of shape (B, seq_len + pred_len, C)."""
        load = _f32(seq["load_input"])
        B = load.shape[0]
        L, H = self.seq_len, self.pred_len
        T = L + H
        device, dtype = load.device, load.dtype

        cal = _f32(seq["cal_input"]).to(device=device, dtype=dtype)
        if cal.dim() == 2:

            cal = cal.unsqueeze(1)
        cal_len = cal.shape[1]
        cal_dim = cal.shape[2]

        if cal_len == T:
            cal_full = cal
        elif cal_len == H:
            zcal = torch.zeros(B, L, cal_dim, device=device, dtype=dtype)
            cal_full = torch.cat([zcal, cal], dim=1)
        else:
            raise ValueError(
                f"cal_input time dimension must be pred_len={H} or seq_len+pred_len={T}; got {cal_len}"
            )

        if not self.use_fut_temp:
            return cal_full

        if temp_input is None:
            raise ValueError("temp_input is required when use_fut_temp=True")

        tf = _f32(temp_input).to(device=device, dtype=dtype)
        if tf.dim() == 1:
            tf = tf.unsqueeze(-1)
        if tf.shape[0] != B or tf.shape[1] != H:

            if H == 1 and tf.numel() == B:
                tf = tf.reshape(B, 1)
            else:
                raise ValueError(
                    f"temp_input must have shape [B, pred_len], B={B}, pred_len={H}; got {tuple(tf.shape)}"
                )
        tf = tf.unsqueeze(-1)

        if self.use_his_temp:
            th = _f32(seq["temp_his"]).to(device=device, dtype=dtype).unsqueeze(-1)
            t_full = torch.cat([th, tf], dim=1)
        else:
            zt = torch.zeros(B, L, 1, device=device, dtype=dtype)
            t_full = torch.cat([zt, tf], dim=1)

        return torch.cat([t_full, cal_full], dim=-1)

    def forward(
        self,
        seq: Mapping[str, Any],
        *,
        use_his_temp: bool = True,
        temp_input=None,
    ) -> torch.Tensor:
        insample_y = _f32(seq["load_input"])
        B, L = insample_y.shape
        device, dtype = insample_y.device, insample_y.dtype

        futr_exog = self._futr_exog(
            seq, temp_input=temp_input if self.use_fut_temp else None
        )
        if self.hist_input_size > 0 and use_his_temp:
            hist_exog = _f32(seq["temp_his"]).unsqueeze(-1)
        else:
            hist_exog = torch.zeros(B, L, 0, device=device, dtype=dtype)
        stat_exog = torch.zeros(B, 0, device=device, dtype=dtype)

        residuals = insample_y.flip(dims=(-1,))
        insample_mask = torch.ones_like(residuals)

        forecast = insample_y[:, -1:].unsqueeze(-1)
        for block in self.blocks:
            backcast, block_forecast = block(
                insample_y=residuals,
                futr_exog=futr_exog,
                hist_exog=hist_exog,
                stat_exog=stat_exog,
            )
            residuals = (residuals - backcast) * insample_mask
            forecast = forecast + block_forecast

        return forecast.squeeze(-1)



class RestrictedSequenceNBEATSx(nn.Module):
    """N-BEATSx with calendar covariates and no future temperature."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        **nbeats_kw,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.nbeats = SequenceNBEATSx(
            seq_len,
            pred_len,
            cal_dim,
            use_fut_temp=False,
            use_his_temp=use_his_temp,
            **nbeats_kw,
        )

    @classmethod
    def from_seq(
        cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **kw
    ) -> "RestrictedSequenceNBEATSx":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        seq_len = _infer_seq_len(seq)
        return cls(seq_len, pred_len, cal_dim, use_his_temp=use_his_temp, **kw)

    def forward(self, seq: Mapping[str, Any]) -> torch.Tensor:
        return self.nbeats(seq, use_his_temp=self.use_his_temp)


class UnrestrictedSequenceNBEATSx(nn.Module):
    """N-BEATSx with calendar and future temperature covariates."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        cal_dim: int,
        *,
        use_his_temp: bool = True,
        **nbeats_kw,
    ) -> None:
        super().__init__()
        self.use_his_temp = use_his_temp
        self.nbeats = SequenceNBEATSx(
            seq_len,
            pred_len,
            cal_dim,
            use_fut_temp=True,
            use_his_temp=use_his_temp,
            **nbeats_kw,
        )

    @classmethod
    def from_seq(
        cls, seq: Mapping[str, Any], *, use_his_temp: bool = True, **kw
    ) -> "UnrestrictedSequenceNBEATSx":
        pred_len, cal_dim = _infer_pred_cal_dims(seq)
        seq_len = _infer_seq_len(seq)
        return cls(seq_len, pred_len, cal_dim, use_his_temp=use_his_temp, **kw)

    def flatten_base(self, seq: Mapping[str, Any]) -> torch.Tensor:
        hist = build_hist_seq(seq, use_his_temp=self.use_his_temp)
        fut = build_fut_vec(seq)
        return torch.cat([hist.reshape(hist.shape[0], -1), fut], dim=1)

    def forward(self, seq: Mapping[str, Any], temp_input) -> torch.Tensor:
        return self.nbeats(
            seq, use_his_temp=self.use_his_temp, temp_input=temp_input
        )


RestrictedModel = RestrictedSequenceNBEATSx
UnrestrictedModel = UnrestrictedSequenceNBEATSx
