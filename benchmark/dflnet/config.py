"""Independent DflNet-T configuration; no changes to other model defaults."""
from dataclasses import dataclass, fields
from decimal import Decimal
from urllib.parse import quote
from pathlib import Path

LEGACY_PROTOCOL = 'dflnet_postnorm_jointaxes_v1'
PROTOCOL = 'dflnet_postnorm_timeaxis_v2'


@dataclass(frozen=True)
class DflNetTConfig:
    input_length: int = 168
    forecast_horizon: int = 24
    output_length: int = 1
    train_ratio: float = 0.8
    max_lag: int = 5
    hidden_dim: int = 128
    batch_size: int = 96
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    patience: int = 20
    test_policy: str = 'project'  # project-aligned rows, or last full calendar year

    def validate(self):
        for name in ('input_length', 'forecast_horizon', 'hidden_dim', 'batch_size', 'epochs', 'patience'):
            if getattr(self, name) < 1:
                raise ValueError(f'dflnet_{name} must be positive')
        if self.input_length < 3 or not 0 <= self.max_lag < self.input_length:
            raise ValueError('require input_length >= 3 and 0 <= max_lag < input_length')
        if self.output_length != 1:
            raise ValueError('dflnet_output_length must be 1 (direct single-point task)')
        if not 0 < self.train_ratio < 1:
            raise ValueError('dflnet_train_ratio must be between 0 and 1')
        if not 0 < self.learning_rate < float('inf') or not 0 <= self.weight_decay < float('inf'):
            raise ValueError('invalid learning_rate/weight_decay')
        if self.test_policy not in ('project', 'calendar'):
            raise ValueError('test_policy must be project or calendar')
        return self


def config_from_args(args):
    return DflNetTConfig(**{f.name: getattr(args, 'dflnet_' + f.name, f.default)
                           for f in fields(DflNetTConfig)}).validate()


def add_dflnet_arguments(parser, *, batch=False):
    for f in fields(DflNetTConfig):
        flag = '--dflnet-' + f.name.replace('_', '-') if batch else '--dflnet_' + f.name
        parser.add_argument(flag, dest='dflnet_' + f.name, type=type(f.default),
                            default=None if batch else f.default,
                            help=f'DflNet-T only; default {f.default}')


def dflnet_config_label(config, protocol=PROTOCOL):
    """Readable complete model identity; no digest in directory/display names."""
    config.validate()
    val_ratio = Decimal('1') - Decimal(str(config.train_ratio))
    return (f'{protocol}_train{config.train_ratio}_val{val_ratio}'
            f'_L{config.input_length}_H{config.forecast_horizon}_O{config.output_length}'
            f'_lag{config.max_lag}_h{config.hidden_dim}_b{config.batch_size}'
            f'_lr{config.learning_rate}_wd{config.weight_decay}'
            f'_e{config.epochs}_p{config.patience}_{config.test_policy}')


def dflnet_setting(args):
    config = config_from_args(args)

    def date_token(name):
        # Keep dates explicit too: changing the data period must not overwrite
        # a run with the same model parameters. Percent escaping is reversible.
        return quote(str(getattr(args, name, 'unspecified')), safe='-_.')

    setting = (dflnet_config_label(config)
               + f'_data{date_token("start_date")}~{date_token("end_date")}'
               + f'_test{date_token("test_start")}~{date_token("test_end")}'
               + f'_lb{getattr(args, "look_back_wins", "unspecified")}'
               + f'_step{getattr(args, "step_hours", "unspecified")}')
    return setting


def dflnet_output_dir(args, seed):
    return (Path(args.save_dir).resolve() / 'benchmark' / 'dflnet'
            / Path(args.data_dir).name / Path(args.sub_data_file).stem
            / dflnet_setting(args) / '-historical_observed_temperature' / f'-seed{seed}')
