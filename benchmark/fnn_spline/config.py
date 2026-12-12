"""Isolated FNN3 benchmark options (never added to other model identities)."""
from dataclasses import dataclass, fields, asdict
from pathlib import Path
import hashlib
import json
import math

PROTOCOL = 'fnn_spline_project_aligned_v1'


@dataclass(frozen=True)
class FNNSplineConfig:
    temperature_threshold: float = 15.5556  # Celsius
    train_ratio: float = 0.8
    hidden_dim: str = 'auto'
    optimizer: str = 'lbfgs'
    epochs: int = 50
    patience: int = 20
    learning_rate: float = 1.0  # LBFGS; specify .001 for Adam
    batch_size: int = 64  # Adam only; LBFGS uses full batch
    lbfgs_max_iter: int = 20

    def validate(self):
        if not math.isfinite(self.temperature_threshold):
            raise ValueError('temperature_threshold must be finite Celsius')
        if not 0 < self.train_ratio < 1:
            raise ValueError('train_ratio must be in (0, 1)')
        if str(self.hidden_dim) != 'auto':
            if str(int(self.hidden_dim)) != str(self.hidden_dim) or int(self.hidden_dim) < 1:
                raise ValueError('hidden_dim must be auto or a positive integer')
        if self.optimizer not in ('lbfgs', 'adam'):
            raise ValueError('optimizer must be lbfgs or adam')
        for name in ('epochs', 'patience', 'batch_size', 'lbfgs_max_iter'):
            if int(getattr(self, name)) != getattr(self, name) or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 0 < self.learning_rate < float('inf'):
            raise ValueError('learning_rate must be positive and finite')
        return self


def config_from_args(args):
    values = {}
    for f in fields(FNNSplineConfig):
        value = getattr(args, 'fnn_spline_' + f.name, f.default)
        converted = type(f.default)(value)
        if isinstance(f.default, int) and float(value) != converted:
            raise ValueError(f'{f.name} must be an integer')
        values[f.name] = converted
    return FNNSplineConfig(**values).validate()


def validate_task(args):
    config_from_args(args)
    if (args.forecast_horizon, args.pred_len) != (24, 1):
        raise ValueError('fnn_spline requires forecast_horizon=24 and pred_len=1')
    if args.model_temperature_mode != 'synthetic_forecast':
        raise ValueError('fnn_spline requires the shared synthetic_forecast temperature; true/forecast are not this benchmark')
    if not 0 <= float(args.error_variance) < float('inf'):
        raise ValueError('error_variance must be finite and nonnegative')


def add_fnn_spline_arguments(parser, *, batch=False):
    for f in fields(FNNSplineConfig):
        flag = '--fnn-spline-' + f.name.replace('_', '-') if batch else '--fnn_spline_' + f.name
        parser.add_argument(flag, dest='fnn_spline_' + f.name, type=type(f.default),
                            default=None if batch else f.default, help=f'fnn_spline only; default {f.default}')


def output_identity(args):
    keys = ('data_dir', 'sub_data_file', 'start_date', 'end_date', 'test_start', 'test_end',
            'look_back_wins', 'step_hours', 'calendar_encoding', 'use_holiday', 'holiday_country',
            'error_variance', 'model_temperature_mode', 'forecast_horizon', 'pred_len')
    return {'protocol': PROTOCOL, 'config': asdict(config_from_args(args)),
            'data': {key: getattr(args, key) for key in keys}}


def fnn_spline_output_dir(args, seed):
    c = config_from_args(args)
    token = hashlib.sha256(json.dumps(output_identity(args), sort_keys=True).encode()).hexdigest()[:16]
    setting = (f'{PROTOCOL}_T{c.temperature_threshold:g}_train{c.train_ratio:g}'
               f'_h{c.hidden_dim}_{c.optimizer}_e{c.epochs}_{token}')
    return (Path(args.save_dir).resolve() / 'benchmark' / 'fnn_spline' / Path(args.data_dir).name
            / Path(args.sub_data_file).stem / setting / f'-seed{seed}')
