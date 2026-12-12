"""TFT-only protocol; shared benchmark defaults and identities stay untouched."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json

PROTOCOL = 'tft_enc168_dec24_targettemp_only_train80_val20_v1'


@dataclass(frozen=True)
class TFTDirect24Config:
    encoder_length: int = 168
    decoder_length: int = 24
    hidden_size: int = 64
    attention_heads: int = 4
    lstm_layers: int = 1
    attention_layers: int = 1
    dropout: float = 0.1
    batch_size: int = 64
    learning_rate: float = 0.001
    optimizer: str = 'Adam'
    loss: str = 'MSE'
    epochs: int = 50
    patience: int = 20
    gradient_clip_norm: float = 1.0
    forecast_horizon: int = 24
    output_dimension: int = 1
    train_ratio: float = 0.8
    weight_decay: float = 1e-4
    warmup_epochs: int = 1


def config_from_args(args):
    # Only runtime and explicit missing-history policy are exposed, no HPO grid.
    return TFTDirect24Config()


def add_tft_arguments(parser, *, batch=False):
    flag = '--tft-missing-history' if batch else '--tft_missing_history'
    parser.add_argument(flag, dest='tft_missing_history', choices=('error', 'exclude'),
                        default=None if batch else 'exclude',
                        help='TFT only: default exclude with full timeline audit (same as recency_l48/FNN spline); error enforces full coverage')


def validate_task(args):
    if (args.forecast_horizon, args.pred_len) != (24, 1):
        raise ValueError('tft requires forecast_horizon=24, pred_len=1')
    if args.model_temperature_mode != 'synthetic_forecast' or float(args.error_variance) != 1.0:
        raise ValueError('tft requires shared synthetic_forecast with error_variance=1.0')
    if not args.use_holiday:
        raise ValueError('tft requires Holiday calendar input')
    if getattr(args, 'tft_missing_history', 'exclude') not in ('error', 'exclude'):
        raise ValueError('missing history policy must be error or exclude')


def output_identity(args):
    keys = ('data_dir', 'sub_data_file', 'start_date', 'end_date', 'test_start', 'test_end',
            'look_back_wins', 'step_hours', 'holiday_country', 'tv_r_train', 'tv_r_val')
    return {'protocol': PROTOCOL, 'config': asdict(config_from_args(args)),
            'missing_history': getattr(args, 'tft_missing_history', 'exclude'),
            'reference_data': {k: getattr(args, k) for k in keys}}


def tft_output_dir(args, seed):
    token = hashlib.sha256(json.dumps(output_identity(args), sort_keys=True).encode()).hexdigest()[:16]
    return (Path(args.save_dir).resolve() / 'benchmark' / 'tft' / Path(args.data_dir).name
            / Path(args.sub_data_file).stem / f'{PROTOCOL}_{token}' / f'-seed{seed}')
