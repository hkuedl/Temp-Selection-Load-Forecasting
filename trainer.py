import copy
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dataset import DataModule
from model_registry import (
    forecast_model_backend,
    is_unrestricted_model,
    load_model_classes,
)
from torch.optim.lr_scheduler import _LRScheduler
from torch.utils.data import DataLoader
from torchmetrics import MeanMetric
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError
from tqdm import tqdm
from utils import (
    MeanAbsolutePercentageError,
    get_active_seed,
    reproducible_dataloader_kwargs,
    set_seed,
)


def _repro_loader(dataset, **kwargs):
    """Use a fixed generator and worker initialization for reproducible shuffling."""
    kwargs = dict(kwargs)
    kwargs.update(reproducible_dataloader_kwargs())
    return DataLoader(dataset, **kwargs)


class CosineWarmupScheduler(_LRScheduler):
    # https://pytorch-lightning.readthedocs.io/en/latest/notebooks/course_UvA-DL/05-transformers-and-MH-attention.html
    def __init__(self, optimizer, warmup, max_iters):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_iters))
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor


class Trainer:
    def __init__(
        self,
        args,
        model,
        setting,
        device='cuda',
        results_root='./results',
        checkpoint_dir=None,
    ):
        self.args = args
        self.setting = setting
        self.results_root = results_root
        self.checkpoint_dir = checkpoint_dir
        self.model = model.to(device)   
        self.device = device  
        self.criterion = nn.MSELoss() 
        self.metrics_config = args.metrics_config
        self._setup_metrics()
        self.num_epochs = args.num_epochs
        self.patience = args.patience
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=args.lr,
            weight_decay=args.weight_decay
        )

        self.scheduler = CosineWarmupScheduler(
            optimizer=self.optimizer,
            warmup=args.warmup_epochs,
            max_iters=args.num_epochs
        )

    def _save_checkpoint(self, state_dict, epoch, val_loss, tag='best'):
        if not self.checkpoint_dir:
            return
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, f'{tag}.pt')
        torch.save(
            {
                'model_state_dict': state_dict,
                'epoch': int(epoch),
                'val_loss': float(val_loss),
                'setting': self.setting,
            },
            path,
        )
        print(f"  Checkpoint written to {path}")

    @staticmethod
    def load_state_dict_from_checkpoint(model, checkpoint_path, map_location='cpu'):
        ckpt = torch.load(checkpoint_path, map_location=map_location)
        model.load_state_dict(ckpt['model_state_dict'])

    def _build_metrics(self, metric_keys: list) -> nn.ModuleDict:
        metrics_map = {
            'mae':  MeanAbsoluteError,
            'mse':  MeanSquaredError,
            'mape': MeanAbsolutePercentageError,
        }
        return nn.ModuleDict({
            key: metrics_map[key]().to(self.device)
            for key in metric_keys if key in metrics_map
        })

    def _setup_metrics(self):
        self.train_metrics = self._build_metrics(self.metrics_config.get('train', []))
        self.val_metrics   = self._build_metrics(self.metrics_config.get('val',   []))
        self.test_metrics  = self._build_metrics(self.metrics_config.get('test',  self.metrics_config.get('val', [])))

    def prepare_batch(self, batch):
        batch = dict(batch)
        datetime_pred = batch["datetime_pred"]
        # Timestamp strings stay on CPU and are not consumed by model.forward.
        batch = {
            k: (v.to(self.device) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }
        load_input = batch['load_input'].float() 
        temp_his = batch['temp_his'].float() 
        temp_fut = batch['temp_fut'].float() 
        cal_input = batch['cal_input'].float() 
        load_target = batch['load_target'].float()

        return batch, load_input, temp_his, temp_fut, cal_input, load_target, datetime_pred
    
    def train(self, train_loader, val_loader):
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state_dict = None
        train_losses = []
        val_losses = []
        self.history = []

        print(f"Starting training for {self.num_epochs} epochs on {self.device}...")
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\n--- Epoch {epoch}/{self.num_epochs} ---")
            
            self.model.train()
            train_epoch_loss = MeanMetric().to(self.device)
            for metric in self.train_metrics.values():
                metric.reset()
                
            train_progress_bar = tqdm(train_loader, desc="[Train]")
            for batch_idx, batch in enumerate(train_progress_bar):
                batch, load_input, temp_his, temp_fut, cal_input, load_target, _ = self.prepare_batch(batch)
                pred = self.model(batch)
                loss = self.criterion(pred, load_target)

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                train_epoch_loss.update(loss, weight=len(load_target) if getattr(self.args, 'sample_weighted_loss', False) else 1.0)
                train_progress_bar.set_postfix(loss=loss.item())
                # torchmetrics uses view internally, so tensors must be contiguous.
                pred_for_metric = pred.contiguous()
                target_for_metric = load_target.contiguous()
                for metric in self.train_metrics.values():
                    metric.update(pred_for_metric, target_for_metric)
                
                train_progress_bar.set_postfix(loss=train_epoch_loss.compute().item())

            self.model.eval()
            val_epoch_loss = MeanMetric().to(self.device)
            for metric in self.val_metrics.values():
                metric.reset()

            val_progress_bar = tqdm(val_loader, desc="[Validate]")
            with torch.no_grad():
                for batch in val_progress_bar:
                    batch, load_input, temp_his, temp_fut, cal_input, load_target, _ = self.prepare_batch(batch)
                    pred = self.model(batch)
                    loss = self.criterion(pred, load_target)

                    val_epoch_loss.update(loss, weight=len(load_target) if getattr(self.args, 'sample_weighted_loss', False) else 1.0)
                    pred_for_metric = pred.contiguous()
                    target_for_metric = load_target.contiguous()
                    for metric in self.val_metrics.values():
                        metric.update(pred_for_metric, target_for_metric)
                    val_progress_bar.set_postfix(loss=val_epoch_loss.compute().item())

            final_train_loss = train_epoch_loss.compute()
            final_val_loss = val_epoch_loss.compute()
            train_losses.append(final_train_loss.item())
            val_losses.append(final_val_loss.item())
            self.history.append({'epoch': epoch, 'train_loss': final_train_loss.item(),
                                 'val_loss': final_val_loss.item(),
                                 'learning_rate': self.optimizer.param_groups[0]['lr']})
            train_metrics_results = {key: metric.compute() for key, metric in self.train_metrics.items()}
            val_metrics_results = {key: metric.compute() for key, metric in self.val_metrics.items()}

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(final_val_loss)
            else:
                self.scheduler.step()

            print(f"Epoch {epoch} Summary:")
            print(f"  Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}")
            for key, value in val_metrics_results.items():
                print(f"  Val {key.upper()}: {value:.4f}")
            print(f"  Current LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            if final_val_loss < best_val_loss:
                best_val_loss = final_val_loss
                patience_counter = 0
                best_model_state_dict = copy.deepcopy(self.model.state_dict())
                print(f"  Validation loss improved to {best_val_loss:.4f}. Saving model state.")
                self._save_checkpoint(
                    best_model_state_dict,
                    epoch,
                    best_val_loss.item(),
                    tag='best',
                )
            else:
                patience_counter += 1
                print(f"  No improvement in validation loss for {patience_counter} epoch(s).")

            if patience_counter >= self.patience:
                print(f"\nEarly stopping triggered after {patience_counter} epochs without improvement.")
                break
        
        if best_model_state_dict:
            print("\nRestoring model to the best state based on validation loss.")
            self.model.load_state_dict(best_model_state_dict)
        
        print("Training finished.")

        if train_losses and val_losses:
            epochs_range = range(1, len(train_losses) + 1)
            plt.figure(figsize=(8, 5))
            plt.plot(epochs_range, train_losses, 'b-', label='Train Loss')
            plt.plot(epochs_range, val_losses, 'r-', label='Val Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title(f'Training and Validation Loss ({self.setting})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            loss_plot_path = os.path.join(self.results_root, self.setting, 'train_val_loss.png')
            loss_dir = os.path.dirname(loss_plot_path)
            if loss_dir and not os.path.exists(loss_dir):
                os.makedirs(loss_dir)
            plt.savefig(loss_plot_path, dpi=150)
            plt.show()
            print(f"Loss curve saved to {loss_plot_path}")

    def test(self, test_loader):
        self.model.eval()
        test_loss = MeanMetric().to(self.device)
        for metric in self.test_metrics.values():
            metric.reset()
        temp_out_dict = {'preds': [], 'targets': [], 'forecast_time': []}

        print("\nStarting testing with the best model...")
        progress_bar = tqdm(test_loader, desc="[Test]")
        with torch.no_grad():
            for batch in progress_bar:
                batch, load_input, temp_his, temp_fut, cal_input, load_target, pred_datetime = self.prepare_batch(batch)
                pred = self.model(batch)
                loss = self.criterion(pred, load_target)

                test_loss.update(loss)
                pred_for_metric = pred.contiguous()
                target_for_metric = load_target.contiguous()
                for metric in self.test_metrics.values():
                    metric.update(pred_for_metric, target_for_metric)
                
                temp_out_dict['preds'].append(pred.cpu().numpy())
                temp_out_dict['targets'].append(load_target.cpu().numpy())
                temp_out_dict['forecast_time'].append(np.asarray(pred_datetime))

        final_loss = test_loss.compute()
        final_metrics = {key: metric.compute() for key, metric in self.test_metrics.items()}

        self.out_dict = {
            key: np.concatenate(value, axis=0) for key, value in temp_out_dict.items()
        }

        data_to_save = self.out_dict.copy() 
        for key, value in final_metrics.items():
            data_to_save[key] = np.array(value.cpu())
            
        file_path = os.path.join(self.results_root, self.setting, 'prediction_and_metrics.npz')
        dir_path = os.path.dirname(file_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)

        print(f"Test results and metrics saved to {file_path}")
        
        print("\n--- Test Summary ---")
        print(f"Test Loss: {final_loss:.4f}")
        for key, value in final_metrics.items():
            print(f"Test {key.upper()}: {value:.4f}")
        print("--------------------\n")
        
        return final_loss, final_metrics, self.out_dict




def _to_tensor(x, device):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


class _SequenceTensorDataset(torch.utils.data.Dataset):
    """Keep sequences unflattened until the model forward pass."""

    def __init__(self, seq, *, target_key: str = "load_target", temp_input=None):
        self.load_input = torch.from_numpy(np.asarray(seq["load_input"], dtype=np.float32))
        self.cal_input = torch.from_numpy(np.asarray(seq["cal_input"], dtype=np.float32))
        self.temp_his = torch.from_numpy(np.asarray(seq["temp_his"], dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(seq[target_key], dtype=np.float32))
        self.temp_input = (
            None
            if temp_input is None
            else torch.from_numpy(np.asarray(temp_input, dtype=np.float32))
        )

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        seq_i = {
            "load_input": self.load_input[idx],
            "cal_input": self.cal_input[idx],
            "temp_his": self.temp_his[idx],
        }
        if self.temp_input is not None:
            seq_i["temp_input"] = self.temp_input[idx]
        return seq_i, self.y[idx]


def _collate_sequence_batch(batch):
    seqs, ys = zip(*batch)
    collated = {k: torch.stack([s[k] for s in seqs], dim=0) for k in seqs[0]}
    return collated, torch.stack(ys, dim=0)


def _forward_model(model, seq_batch, *, unrestricted: bool):
    if unrestricted:
        temp_input = seq_batch.pop("temp_input")
        return model(seq_batch, temp_input)
    return model(seq_batch)

def _build_model(seq_train, *, model_name: str, unrestricted: bool, use_his_temp: bool, model_kw):
    restricted_cls, unrestricted_cls = load_model_classes(model_name)
    cls = unrestricted_cls if unrestricted else restricted_cls
    return cls.from_seq(seq_train, use_his_temp=use_his_temp, **model_kw)


def _train_tabular_model(
    model,
    seq_train,
    seq_val,
    *,
    target_key: str,
    unrestricted: bool,
    temp_input_train,
    temp_input_val,
    patience: int,
    early_stopping: bool,
    desc: str,
):
    """Delegate fitting and validation reporting to the sklearn-compatible model."""
    metrics = model.fit(
        seq_train,
        seq_train[target_key],
        temp_input_train=temp_input_train if unrestricted else None,
        seq_val=seq_val if early_stopping else None,
        y_val=seq_val[target_key] if early_stopping else None,
        temp_input_val=temp_input_val if (early_stopping and unrestricted) else None,
        early_stopping=early_stopping,
        patience=patience,
        desc=desc,
    )
    history = pd.DataFrame(
        [
            {
                "epoch": 1,
                "train_loss": metrics["train_loss"],
                "val_loss": metrics["val_loss"],
            }
        ]
    )
    return model, history


def train_model(
    seq_train,
    seq_val=None,
    *,
    model_name: str = "mlp",
    target_key: str = "load_target",
    unrestricted: bool = False,
    temp_input_train=None,
    temp_input_val=None,
    use_his_temp: bool = True,
    model_kw: dict | None = None,
    # With model_kw, architecture comes from that dictionary; optimizer/loop options remain shared.
    hidden_size: int = 128,
    encoder_layers: int = 2,
    decoder_layers: int = 1,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    num_epochs: int = 50,
    patience: int = 20,
    early_stopping: bool = False,
    device: torch.device,
    desc: str,
):
    if model_kw is None and forecast_model_backend(model_name) == "sklearn":
        model_kw = {}
    elif model_kw is None:
        model_kw = dict(
            hidden_size=hidden_size,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            dropout=dropout,
        )
    else:
        model_kw = dict(model_kw)

    # Offset R/U seeds so skipping one cached side cannot shift the other model's RNG.
    set_seed(get_active_seed() + (1 if unrestricted else 0))

    model = _build_model(
        seq_train,
        model_name=model_name,
        unrestricted=unrestricted,
        use_his_temp=use_his_temp,
        model_kw=model_kw,
    )

    if forecast_model_backend(model) == "sklearn":
        return _train_tabular_model(
            model,
            seq_train,
            seq_val,
            target_key=target_key,
            unrestricted=unrestricted,
            temp_input_train=temp_input_train,
            temp_input_val=temp_input_val,
            patience=patience,
            early_stopping=early_stopping,
            desc=desc,
        )

    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    train_ds = _SequenceTensorDataset(
        seq_train,
        target_key=target_key,
        temp_input=temp_input_train if unrestricted else None,
    )
    train_loader = _repro_loader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=_collate_sequence_batch,
    )

    val_tensors = None
    y_val_t = None
    if early_stopping:
        val_tensors = {
            "load_input": _to_tensor(seq_val["load_input"], device),
            "cal_input": _to_tensor(seq_val["cal_input"], device),
            "temp_his": _to_tensor(seq_val["temp_his"], device),
        }
        if unrestricted:
            val_tensors["temp_input"] = _to_tensor(temp_input_val, device)
        y_val_t = _to_tensor(seq_val[target_key], device)

    best_state = None
    best_val = float('inf')
    bad_epochs = 0
    history = []
    pbar = tqdm(range(1, num_epochs + 1), desc=desc)
    for epoch in pbar:
        model.train()
        train_losses = []
        for seq_b, yb in train_loader:
            seq_b = {k: v.to(device) for k, v in seq_b.items()}
            yb = yb.to(device)
            pred = _forward_model(model, seq_b, unrestricted=unrestricted)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(train_losses)) if train_losses else np.nan
        val_loss = np.nan
        if early_stopping:
            model.eval()
            with torch.no_grad():
                val_batch = dict(val_tensors)
                val_pred = _forward_model(model, val_batch, unrestricted=unrestricted)
                val_loss = float(criterion(val_pred, y_val_t).detach().cpu())
            pbar.set_postfix(train_loss=f'{train_loss:.4f}', val_loss=f'{val_loss:.4f}')
            if val_loss < best_val:
                best_val = val_loss
                bad_epochs = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break
        else:
            pbar.set_postfix(train_loss=f'{train_loss:.4f}')

        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})

    if early_stopping and best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def enable_mc_dropout(model: nn.Module):
    """Enable Dropout at inference while leaving other layers in evaluation mode."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


@torch.no_grad()
def predict_model(
    model,
    seq,
    *,
    temp_input=None,
    device,
    batch_size=4096,
    mc_samples=1,
    enable_dropout=False,
):
    unrestricted = is_unrestricted_model(model)
    if unrestricted and temp_input is None:
        raise ValueError(f"Unrestricted 模型 ({type(model).__name__}) 预测时需要 temp_input")

    if forecast_model_backend(model) == "sklearn":
        if unrestricted:
            mean = np.asarray(model(seq, temp_input), dtype=np.float32)
        else:
            mean = np.asarray(model(seq), dtype=np.float32)
        if mean.ndim == 1:
            mean = mean.reshape(-1, 1)
        var = np.zeros_like(mean, dtype=np.float32)
        stack = mean[None, ...]
        return mean, var, stack

    n = int(np.asarray(seq["load_target"]).shape[0])
    preds = []
    for _ in range(int(mc_samples)):
        if enable_dropout:
            enable_mc_dropout(model)
        else:
            model.eval()
        out = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            seq_b = {
                "load_input": _to_tensor(seq["load_input"][start:end], device),
                "cal_input": _to_tensor(seq["cal_input"][start:end], device),
                "temp_his": _to_tensor(seq["temp_his"][start:end], device),
            }
            if unrestricted:
                seq_b["temp_input"] = _to_tensor(temp_input[start:end], device)
            pred = _forward_model(model, seq_b, unrestricted=unrestricted)
            out.append(pred.detach().cpu().numpy())
        preds.append(np.concatenate(out, axis=0))
    stack = np.stack(preds, axis=0)
    mean = stack.mean(axis=0).astype(np.float32)
    var = stack.var(axis=0, ddof=1).astype(np.float32) if stack.shape[0] > 1 else np.zeros_like(mean, dtype=np.float32)
    return mean, var, stack


def save_forecast_model(model, path: str) -> None:
    """Save torch state dictionaries or joblib artifacts according to the backend."""
    if forecast_model_backend(model) == "sklearn":
        model.save(path)
        return
    torch.save(model.state_dict(), path)


def train_model_ensemble(
    seq_train,
    seq_val,
    *,
    model_name: str = "mlp",
    ensemble_size: int,
    base_seed: int,
    unrestricted: bool = True,
    target_key: str = "load_target",
    temp_input_train=None,
    temp_input_val=None,
    use_his_temp: bool = True,
    model_kw: dict | None = None,
    hidden_size: int = 128,
    encoder_layers: int = 2,
    decoder_layers: int = 1,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    num_epochs: int = 50,
    patience: int = 20,
    device: torch.device,
    desc: str = "Train model ensemble",
):
    """Train independent R or U ensemble members with distinct initialization seeds."""
    if ensemble_size < 1:
        raise ValueError(f"ensemble_size 须 >= 1，当前 {ensemble_size}")

    models = []
    histories = []
    train_kwargs = dict(
        seq_train=seq_train,
        seq_val=seq_val,
        model_name=model_name,
        target_key=target_key,
        unrestricted=unrestricted,
        temp_input_train=temp_input_train if unrestricted else None,
        temp_input_val=temp_input_val if unrestricted else None,
        use_his_temp=use_his_temp,
        model_kw=model_kw,
        hidden_size=hidden_size,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        num_epochs=num_epochs,
        patience=patience,
        device=device,
    )
    for member_idx in range(int(ensemble_size)):
        set_seed(int(base_seed) + member_idx)
        model, history = train_model(
            **train_kwargs,
            desc=f"{desc} [{member_idx + 1}/{ensemble_size}]",
        )
        models.append(model)
        histories.append(history)
    return models, histories


@torch.no_grad()
def predict_model_ensemble(
    models,
    seq,
    *,
    temp_input=None,
    unrestricted: bool = True,
    device,
    batch_size=4096,
):
    """Use the ensemble mean as the plug-in forecast and member variance as tau_U^2."""
    if not models:
        raise ValueError("predict_mlp_ensemble 需要至少 1 个模型")
    preds = []
    for model in models:
        mean, _, _ = predict_model(
            model,
            seq,
            temp_input=temp_input if unrestricted else None,
            device=device,
            batch_size=batch_size,
            mc_samples=1,
            enable_dropout=False,
        )
        preds.append(mean)
    stack = np.stack(preds, axis=0)
    mean = stack.mean(axis=0).astype(np.float32)
    var = stack.var(axis=0, ddof=1).astype(np.float32) if stack.shape[0] > 1 else np.zeros_like(mean, dtype=np.float32)
    return mean, var, stack


def _standardize_fit(features, eps=1e-6):
    x = np.asarray(features, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True).astype(np.float32)
    scale = x.std(axis=0, keepdims=True).astype(np.float32)
    scale = np.where(scale < eps, 1.0, scale).astype(np.float32)
    return (x - mean) / scale, mean, scale


def _standardize_apply(features, mean, scale):
    return (
        (np.asarray(features, dtype=np.float32) - np.asarray(mean, dtype=np.float32))
        / np.asarray(scale, dtype=np.float32)
    ).astype(np.float32)


def build_discriminator_features(                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
    seq,
    temp_input,
    *,
    pred_r,
    pred_u,
    use_his_temp: bool = True,
):
    """Combine load history, optional temperature history, calendar, future temperature, and U-minus-R predictions."""
    n = int(np.asarray(seq["load_target"]).shape[0])
    load_input = np.asarray(seq["load_input"], dtype=np.float32).reshape(n, -1)
    cal_input = np.asarray(seq["cal_input"], dtype=np.float32).reshape(n, -1)
    temp = np.asarray(temp_input, dtype=np.float32).reshape(n, -1)
    pr = np.asarray(pred_r, dtype=np.float32).reshape(n, -1)
    pu = np.asarray(pred_u, dtype=np.float32).reshape(n, -1)
    delta = pu - pr
    parts = [load_input]
    if use_his_temp:
        temp_his = np.asarray(seq["temp_his"], dtype=np.float32).reshape(n, -1)
        parts.append(temp_his)
    parts.extend([cal_input, temp, delta])
    return np.concatenate(parts, axis=1).astype(np.float32)


def _calendar_feature_base_names(calendar_encoding: str, use_holiday: bool = True) -> list:
    from dataset import normalize_calendar_encoding

    enc = normalize_calendar_encoding(calendar_encoding)
    if enc == "numeric":
        names = ["hour", "weekday"]
    elif enc == "onehot":
        names = [f"hour_{h:02d}" for h in range(24)] + [f"weekday_{d}" for d in range(7)]
    else:
        names = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
    if use_holiday:
        names.append("is_holiday")
    return names


def build_discriminator_feature_names(
    seq,
    *,
    use_his_temp: bool = True,
    calendar_encoding: str = "onehot",
    use_holiday: bool = True,
) -> list:
    """Match the column order of build_discriminator_features."""
    load_input = np.asarray(seq["load_input"])
    cal_input = np.asarray(seq["cal_input"])
    load_target = np.asarray(seq["load_target"])
    hist_len = int(load_input.shape[-1])
    pred_len = int(load_target.shape[-1])
    cal_dim = int(cal_input.shape[-1])

    names: list = [f"load_hist_{i}" for i in range(hist_len)]
    if use_his_temp:
        names.extend(f"temp_hist_{i}" for i in range(hist_len))

    cal_base = _calendar_feature_base_names(calendar_encoding, use_holiday=use_holiday)
    if len(cal_base) != cal_dim:
        cal_base = [f"cal_{j}" for j in range(cal_dim)]
    for k in range(pred_len):
        prefix = f"cal_t{k}_" if pred_len > 1 else "cal_"
        names.extend(f"{prefix}{c}" for c in cal_base)

    if pred_len == 1:
        names.append("temp_fut")
        names.append("pred_delta_u_minus_r")
    else:
        names.extend(f"temp_fut_{k}" for k in range(pred_len))
        names.extend(f"pred_delta_u_minus_r_{k}" for k in range(pred_len))

    expected = hist_len + (hist_len if use_his_temp else 0) + pred_len * cal_dim + pred_len + pred_len
    if len(names) != expected:
        raise ValueError(f"特征名数量 {len(names)} 与期望维数 {expected} 不一致")
    return names


def resolve_test_point_indices(
    forecast_times,
    *,
    indices=None,
    times=None,
) -> np.ndarray:
    """Resolve indices or timestamps to unique integer test indices in input order."""
    ft = pd.to_datetime(np.asarray(forecast_times).reshape(-1))
    n = int(len(ft))
    selected: list = []

    if indices is not None:
        for i in np.atleast_1d(indices).tolist():
            i = int(i)
            if i < 0:
                i = n + i
            if not (0 <= i < n):
                raise IndexError(f"测试点索引 {i} 越界，有效范围 [0, {n})")
            selected.append(i)

    if times is not None:
        for t in np.atleast_1d(times).tolist():
            ts = pd.Timestamp(t)
            hits = np.flatnonzero(ft == ts)
            if hits.size == 0:
                diffs = np.abs(ft.asi8 - ts.value)
                nearest = int(np.argmin(diffs))
                print(f"Warning: no exact match for {ts}; using nearest sample index={nearest}, time={ft[nearest]}")
                selected.append(nearest)
            else:
                selected.extend(int(h) for h in hits.tolist())

    if not selected:
        raise ValueError("请至少通过 indices 或 times 指定一个测试点")

    out = []
    seen = set()
    for i in selected:
        if i not in seen:
            out.append(i)
            seen.add(i)
    return np.asarray(out, dtype=np.int64)


def build_oracle_use_temperature_labels(pred_r, pred_u, targets):
    """Label 1 when unrestricted squared error is smaller; ties receive 0."""
    y = np.asarray(targets, dtype=np.float32)
    pr = np.asarray(pred_r, dtype=np.float32)
    pu = np.asarray(pred_u, dtype=np.float32)
    mse_r = (y - pr) ** 2
    mse_u = (y - pu) ** 2
    return (mse_u < mse_r).astype(np.float32)


def build_log_sample_weights(pred_r, pred_u, targets, *, alpha: float = 1.0):
    """Weights w_i = 1 + alpha * log(1 + |e_R - e_U|), with pointwise squared errors.
    Log compression limits the influence of extreme error differences."""
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    pr = np.asarray(pred_r, dtype=np.float64).reshape(-1)
    pu = np.asarray(pred_u, dtype=np.float64).reshape(-1)
    if y.shape != pr.shape or y.shape != pu.shape:
        raise ValueError(
            f"pred_r/pred_u/targets 形状须一致，得到 {pr.shape}, {pu.shape}, {y.shape}"
        )
    alpha = float(alpha)
    if alpha < 0:
        raise ValueError(f"alpha 须 >= 0，当前 {alpha}")
    mse_r = (y - pr) ** 2
    mse_u = (y - pu) ** 2
    abs_delta = np.abs(mse_r - mse_u)
    weights = 1.0 + alpha * np.log1p(abs_delta)
    return weights.astype(np.float32)


def build_oracle_error_delta_labels(pred_r, pred_u, targets):
    """Return delta = MSE_R - MSE_U; positive values favor the temperature model."""
    y = np.asarray(targets, dtype=np.float32).reshape(-1)
    pr = np.asarray(pred_r, dtype=np.float32).reshape(-1)
    pu = np.asarray(pred_u, dtype=np.float32).reshape(-1)
    if y.shape != pr.shape or y.shape != pu.shape:
        raise ValueError(
            f"pred_r/pred_u/targets 形状须一致，得到 {pr.shape}, {pu.shape}, {y.shape}"
        )
    mse_r = (y - pr) ** 2
    mse_u = (y - pu) ** 2
    return (mse_r - mse_u).astype(np.float32)


def build_oracle_cost_sensitive_labels(pred_r, pred_u, targets, *, eps: float = 1e-8):
    """Return labels z = (MSE_R - MSE_U > 0) and normalized error-cost weights.
    For delta = MSE_R - MSE_U, weights are |delta| / (mean(|delta|) + eps)."""
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    pr = np.asarray(pred_r, dtype=np.float64).reshape(-1)
    pu = np.asarray(pred_u, dtype=np.float64).reshape(-1)
    if y.shape != pr.shape or y.shape != pu.shape:
        raise ValueError(
            f"pred_r/pred_u/targets 形状须一致，得到 {pr.shape}, {pu.shape}, {y.shape}"
        )
    eps = float(eps)
    if eps < 0:
        raise ValueError(f"eps 须 >= 0，当前 {eps}")
    mse_r = (y - pr) ** 2
    mse_u = (y - pu) ** 2
    delta = mse_r - mse_u
    abs_delta = np.abs(delta)
    labels = (delta > 0.0).astype(np.float32)
    mean_abs = float(np.mean(abs_delta))
    weights = (abs_delta / (mean_abs + eps)).astype(np.float32)
    return {
        "labels": labels,
        "delta": delta.astype(np.float32),
        "abs_delta": abs_delta.astype(np.float32),
        "sample_weight": weights,
        "mean_abs_delta": mean_abs,
        "eps": eps,
        "positive_ratio": float(labels.mean()),
    }


def build_oracle_ternary_temperature_labels(
    pred_r,
    pred_u,
    targets,
    *,
    quantile: float = 0.20,
):
    """Three-class oracle using delta = |y - pred_u| - |y - pred_r|.
    With tau = quantile_q(|delta|), label +1 for delta < -tau, -1 for delta > tau,
    and 0 otherwise. The default q is 0.20."""
    y = np.asarray(targets, dtype=np.float64).reshape(-1)
    pr = np.asarray(pred_r, dtype=np.float64).reshape(-1)
    pu = np.asarray(pred_u, dtype=np.float64).reshape(-1)
    if y.shape != pr.shape or y.shape != pu.shape:
        raise ValueError(
            f"pred_r/pred_u/targets 形状须一致，得到 {pr.shape}, {pu.shape}, {y.shape}"
        )
    rmse_r = np.abs(y - pr)
    rmse_u = np.abs(y - pu)
    delta = rmse_u - rmse_r
    abs_delta = np.abs(delta)
    q = float(quantile)
    if not (0.0 < q < 1.0):
        raise ValueError(f"quantile 须在 (0,1) 内，当前 {quantile}")
    tau = float(np.quantile(abs_delta, q))
    labels = np.zeros(delta.shape[0], dtype=np.int64)
    labels[delta < -tau] = 1
    labels[delta > tau] = -1
    return {
        "labels": labels,
        "delta_rmse_u_minus_r": delta.astype(np.float64),
        "rmse_r": rmse_r.astype(np.float64),
        "rmse_u": rmse_u.astype(np.float64),
        "tau": tau,
        "quantile": q,
        "label_counts": {
            "-1": int((labels == -1).sum()),
            "0": int((labels == 0).sum()),
            "1": int((labels == 1).sum()),
        },
    }


def train_discriminator_ternary(
    features,
    labels,
    *,
    discriminator_name: str = "xgboost",
    xgb_n_estimators: int = 100,
    xgb_max_depth: int = 6,
    xgb_learning_rate: float = 0.1,
    xgb_subsample: float = 0.8,
    xgb_colsample_bytree: float = 0.8,
    xgb_reg_lambda: float = 1.0,
    random_state: int = 42,
    device,
    desc: str = "Train ternary discriminator",
):
    """Train a discriminator with labels in {-1, 0, 1}."""
    x_std, x_mean, x_scale = _standardize_fit(features)
    y_raw = np.asarray(labels).reshape(-1)
    n = int(x_std.shape[0])
    if n < 1:
        raise ValueError(f"训练判别器至少需要 1 个样本，当前 {n}")
    uniq = np.unique(y_raw.astype(np.int64))
    expected = {-1, 0, 1}
    if not set(uniq.tolist()).issubset(expected):
        raise ValueError(f"三分类标签须属于 {{-1,0,1}}，当前 unique={uniq.tolist()}")
    ordered = [c for c in (-1, 0, 1) if c in set(uniq.tolist())]
    label_to_class = {lab: i for i, lab in enumerate(ordered)}
    class_to_label = {i: lab for lab, i in label_to_class.items()}
    y_cls = np.asarray([label_to_class[int(v)] for v in y_raw], dtype=np.int64)
    num_classes = len(ordered)
    history = []
    name = str(discriminator_name).lower()
    if name == "xgboost":
        model = _build_discriminator_model(
            discriminator_name,
            x_std.shape[1],
            xgb_n_estimators=xgb_n_estimators,
            xgb_max_depth=xgb_max_depth,
            xgb_learning_rate=xgb_learning_rate,
            xgb_subsample=xgb_subsample,
            xgb_colsample_bytree=xgb_colsample_bytree,
            xgb_reg_lambda=xgb_reg_lambda,
            random_state=random_state,
            device=device,
        )
        model.fit(x_std, y_raw.astype(np.int64))
        pred = model.predict_labels(x_std)
        train_acc = float((pred == y_raw.astype(np.int64)).mean())
        history.append({"epoch": 1, "train_acc": train_acc})
        print(f"{desc}: XGBoost three-class training completed, train acc={train_acc:.4f}, classes={ordered}")
    else:
        raise ValueError("This discriminator task requires xgboost")
    return {
        "model": model,
        "feature_mean": x_mean,
        "feature_scale": x_scale,
        "history": pd.DataFrame(history),
        "backend": _discriminator_backend(model),
        "task": "ternary",
        "label_to_class": label_to_class,
        "class_to_label": class_to_label,
        "num_classes": num_classes,
    }


@torch.no_grad()
def predict_discriminator_ternary(disc_pack, features, *, device, batch_size=4096):
    """Return labels in {-1, 0, 1} and probabilities for each class."""
    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    model = disc_pack["model"]
    class_to_label = disc_pack.get("class_to_label") or getattr(model, "class_to_label", None)
    if class_to_label is None:
        raise RuntimeError("三分类判别器缺少 class_to_label 映射")
    labels = model.predict_labels(x).astype(np.int64)
    proba = model.predict_proba(x)
    proba_ord = np.zeros((proba.shape[0], 3), dtype=np.float32)
    for cls_id, lab in class_to_label.items():
        col = {-1: 0, 0: 1, 1: 2}[int(lab)]
        proba_ord[:, col] = proba[:, int(cls_id)]
    return {
        "labels": labels,
        "proba_neg1": proba_ord[:, 0],
        "proba_0": proba_ord[:, 1],
        "proba_pos1": proba_ord[:, 2],
        "proba": proba_ord,
    }


def apply_discriminator_ternary_gate(
    *,
    pred_r,
    pred_u,
    label_pack,
    random_state: int = 42,
):
    """Use U for labels +1 and 0, and R for label -1."""
    _ = random_state  # Retained for compatibility with existing callers.
    pr = np.asarray(pred_r, dtype=np.float32)
    pu = np.asarray(pred_u, dtype=np.float32)
    labels = np.asarray(label_pack["labels"], dtype=np.int64).reshape(-1)
    if labels.shape[0] != pr.shape[0]:
        raise ValueError(
            f"labels 样本数 {labels.shape[0]} 与 pred 样本数 {pr.shape[0]} 不一致"
        )

    use_temperature = labels != -1
    uncertain = labels == 0
    n_unc = int(uncertain.sum())

    gate_for_where = use_temperature
    if pr.ndim == 2:
        gate_for_where = use_temperature.reshape(-1, *([1] * (pr.ndim - 1)))
    prediction = np.where(gate_for_where, pu, pr)

    return {
        "prediction": prediction.astype(np.float32),
        "restricted_prediction": pr.astype(np.float32),
        "unrestricted_prediction": pu.astype(np.float32),
        "use_temperature": use_temperature,
        "ternary_labels": labels,
        "prediction_diff": (pr - pu).astype(np.float32),
        "n_uncertain": n_unc,
        "n_uncertain_random": n_unc,  # Legacy output field name.
        "uncertain_use_temp_ratio": 1.0 if n_unc > 0 else float("nan"),
    }


def _discriminator_backend(model) -> str:
    return getattr(model, "BACKEND", "torch")


def _build_discriminator_model(
    discriminator_name: str,
    in_dim: int,
    *,
    xgb_n_estimators: int,
    xgb_max_depth: int,
    xgb_learning_rate: float,
    xgb_subsample: float,
    xgb_colsample_bytree: float,
    xgb_reg_lambda: float,
    random_state: int,
    device,
    rf_n_estimators: int = 300,
    rf_max_depth: int = -1,
    rf_min_samples_split: int = 2,
    rf_min_samples_leaf: int = 1,
    rf_max_features: str = "sqrt",
    rf_bootstrap: bool = True,
    rf_max_samples: float = -1,
    rf_n_jobs: int = 1,
    rf_class_weight: str | None = None
):
    from model_registry import load_discriminator_class

    disc_cls = load_discriminator_class(discriminator_name)
    backend = getattr(disc_cls, "BACKEND", "torch")
    if backend == "xgboost":
        model = disc_cls.from_feature_dim(
            in_dim,
            n_estimators=xgb_n_estimators,
            max_depth=xgb_max_depth,
            learning_rate=xgb_learning_rate,
            subsample=xgb_subsample,
            colsample_bytree=xgb_colsample_bytree,
            reg_lambda=xgb_reg_lambda,
            random_state=random_state,
            n_jobs=1,
        )
    elif backend in ("sklearn", "random_forest"):
        model = disc_cls.from_feature_dim(
            in_dim,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_split=rf_min_samples_split,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
            bootstrap=rf_bootstrap,
            max_samples=rf_max_samples,
            n_jobs=rf_n_jobs,
            class_weight=rf_class_weight,
            random_state=random_state,
        )
    return model


def train_discriminator(
    features,
    labels,
    *,
    discriminator_name: str = "xgboost",
    xgb_n_estimators: int = 100,
    xgb_max_depth: int = 6,
    xgb_learning_rate: float = 0.1,
    xgb_subsample: float = 0.8,
    xgb_colsample_bytree: float = 0.8,
    xgb_reg_lambda: float = 1.0,
    rf_n_estimators: int = 300,
    rf_max_depth: int = -1,
    rf_min_samples_split: int = 2,
    rf_min_samples_leaf: int = 1,
    rf_max_features: str = "sqrt",
    rf_bootstrap: bool = True,
    rf_max_samples: float = -1,
    rf_n_jobs: int = 1,
    rf_class_weight: str | None = None,
    random_state: int = 42,
    device,
    sample_weight=None,
    desc: str = "Train discriminator",
):
    """Fit the binary discriminator on the full validation set.
    Pass sample weights to RF/XGBoost fit; omitted weights give equal sample weight."""
    set_seed(int(random_state) + 200)
    x_std, x_mean, x_scale = _standardize_fit(features)
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    n = int(x_std.shape[0])
    if n < 1:
        raise ValueError(f"训练判别器至少需要 1 个样本，当前 {n}")
    w = None
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
    model = _build_discriminator_model(
        discriminator_name,
        x_std.shape[1],
        xgb_n_estimators=xgb_n_estimators,
        xgb_max_depth=xgb_max_depth,
        xgb_learning_rate=xgb_learning_rate,
        xgb_subsample=xgb_subsample,
        xgb_colsample_bytree=xgb_colsample_bytree,
        xgb_reg_lambda=xgb_reg_lambda,
        random_state=random_state,
        device=device,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
        rf_min_samples_split=rf_min_samples_split,
        rf_min_samples_leaf=rf_min_samples_leaf,
        rf_max_features=rf_max_features,
        rf_bootstrap=rf_bootstrap,
        rf_max_samples=rf_max_samples,
        rf_n_jobs=rf_n_jobs,
        rf_class_weight=rf_class_weight,
    )
    history = []
    if w is not None:
        model.fit(x_std, y, sample_weight=w)
    else:
        model.fit(x_std, y)
    prob = model.predict_proba_positive(x_std)
    bce = -(y * np.log(prob + 1e-08) + (1.0 - y) * np.log(1.0 - prob + 1e-08))
    if w is not None:
        w_sum = float(np.sum(w))
        train_loss = float(np.sum(w * bce) / w_sum) if w_sum > 0 else float(np.mean(bce))
    else:
        train_loss = float(np.mean(bce))
    history.append({"epoch": 1, "train_loss": train_loss})
    backend_name = _discriminator_backend(model)
    loss_desc = "train weighted BCE" if w is not None else "train BCE"
    print(f"{desc}: {backend_name} training completed, {loss_desc}={train_loss:.6f}")
    result = {
        "model": model,
        "feature_mean": x_mean,
        "feature_scale": x_scale,
        "history": pd.DataFrame(history),
        "backend": _discriminator_backend(model),
    }
    if w is not None:
        result["sample_weight"] = w
    return result


def save_discriminator_pack(disc_pack, path: str, *, discriminator_name: str, disc_config: dict):
    model = disc_pack["model"]
    payload = {
        "discriminator_model": discriminator_name,
        "backend": disc_pack.get("backend", _discriminator_backend(model)),
        "feature_mean": disc_pack["feature_mean"],
        "feature_scale": disc_pack["feature_scale"],
        "disc_config": disc_config,
        "task": disc_pack.get("task", "binary"),
        "label_to_class": disc_pack.get("label_to_class"),
        "class_to_label": disc_pack.get("class_to_label"),
        "num_classes": disc_pack.get("num_classes"),
    }
    if payload["backend"] == "xgboost":
        xgb_path = path.replace(".pt", ".xgb.json") if path.endswith(".pt") else f"{path}.xgb.json"
        model.save(xgb_path)
        payload["xgb_model_path"] = xgb_path
        payload["label_to_class"] = payload["label_to_class"] or getattr(
            model, "label_to_class", None
        )
        payload["class_to_label"] = payload["class_to_label"] or getattr(
            model, "class_to_label", None
        )
        payload["num_classes"] = payload["num_classes"] or getattr(model, "num_classes", None)
    elif payload["backend"] in ("sklearn", "random_forest"):
        suffix = ".rf.joblib"
        rf_path = path.removesuffix(".pt") + suffix
        model.save(rf_path)
        payload["sklearn_model_path"] = rf_path
        payload["label_to_class"] = payload["label_to_class"] or getattr(
            model, "label_to_class", None
        )
        payload["class_to_label"] = payload["class_to_label"] or getattr(
            model, "class_to_label", None
        )
        payload["num_classes"] = payload["num_classes"] or getattr(model, "num_classes", None)
    torch.save(payload, path)


@torch.no_grad()
def predict_discriminator(disc_pack, features, *, device, batch_size=4096, threshold=0.5):
    """Return the binary gate, temperature-use probability, and logit."""
    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    model = disc_pack["model"]
    prob = model.predict_proba_positive(x)
    logits = model.predict_logits(x)
    use_temperature = prob >= float(threshold)
    return {
        "use_temperature": use_temperature,
        "prob_use_temperature": prob.astype(np.float32),
        "logits": logits.astype(np.float32),
    }


def apply_discriminator_gate(*, pred_r, pred_u, gate_pack):
    """Select pointwise between pretrained R/U predictions using the binary gate."""
    pr = np.asarray(pred_r, dtype=np.float32)
    pu = np.asarray(pred_u, dtype=np.float32)
    use_temperature = np.asarray(gate_pack["use_temperature"], dtype=bool)
    # Avoid broadcasting (N,) with (N, 1) into an (N, N) prediction array.
    if pr.ndim == 2:
        use_temperature = use_temperature.reshape(-1, *([1] * (pr.ndim - 1)))
    else:
        use_temperature = use_temperature.reshape(-1)
    prediction = np.where(use_temperature, pu, pr)
    prob = np.asarray(gate_pack["prob_use_temperature"], dtype=np.float32)
    logits = np.asarray(gate_pack["logits"], dtype=np.float32)
    if pr.ndim == 2:
        prob = prob.reshape(-1, *([1] * (pr.ndim - 1)))
        logits = logits.reshape(-1, *([1] * (pr.ndim - 1)))
    return {
        "prediction": prediction.astype(np.float32),
        "restricted_prediction": pr.astype(np.float32),
        "unrestricted_prediction": pu.astype(np.float32),
        "use_temperature": use_temperature,
        "prob_use_temperature": prob.astype(np.float32),
        "logits": logits.astype(np.float32),
        "prediction_diff": (pr - pu).astype(np.float32),
    }


class _DiscriminatorXGBoostRegressor:
    """Dedicated XGBoost regressor for error-difference prediction."""

    BACKEND = "xgboost"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        from xgboost import XGBRegressor

        self._xgb_regressor_cls = XGBRegressor
        self.params = dict(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=float(subsample),
            colsample_bytree=float(colsample_bytree),
            reg_lambda=float(reg_lambda),
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
        self.model = None

    def fit(self, x, y):
        x_arr = np.asarray(x, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
        self.model = self._xgb_regressor_cls(
            objective="reg:squarederror",
            eval_metric="rmse",
            **self.params,
        )
        self.model.fit(x_arr, y_arr)
        return self

    def predict_value(self, x):
        x_arr = np.asarray(x, dtype=np.float32)
        return np.asarray(self.model.predict(x_arr), dtype=np.float32).reshape(-1)

    def save(self, path: str) -> None:
        self.model.save_model(path)


def train_discriminator_regression(
    features,
    labels,
    *,
    discriminator_name: str = "xgboost",
    xgb_n_estimators: int = 100,
    xgb_max_depth: int = 6,
    xgb_learning_rate: float = 0.1,
    xgb_subsample: float = 0.8,
    xgb_colsample_bytree: float = 0.8,
    xgb_reg_lambda: float = 1.0,
    random_state: int = 42,
    device,
    desc: str = "Train regression discriminator",
):
    """Fit delta = MSE_R - MSE_U; positive predictions favor the temperature model."""
    x_std, x_mean, x_scale = _standardize_fit(features)
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    n = int(x_std.shape[0])
    if n < 1:
        raise ValueError(f"训练回归判别器至少需要 1 个样本，当前 {n}")
    name = str(discriminator_name).lower()
    if name == "xgboost":
        model = _DiscriminatorXGBoostRegressor(
            n_estimators=xgb_n_estimators,
            max_depth=xgb_max_depth,
            learning_rate=xgb_learning_rate,
            subsample=xgb_subsample,
            colsample_bytree=xgb_colsample_bytree,
            reg_lambda=xgb_reg_lambda,
            random_state=random_state,
        )
    else:
        raise ValueError("This discriminator task requires xgboost")
    history = []
    model.fit(x_std, y)
    pred = model.predict_value(x_std)
    train_loss = float(np.mean((pred - y) ** 2))
    history.append({"epoch": 1, "train_loss": train_loss})
    print(f"{desc}: XGBoost training completed, train MSE={train_loss:.6f}")
    return {
        "model": model,
        "feature_mean": x_mean,
        "feature_scale": x_scale,
        "history": pd.DataFrame(history),
        "backend": _discriminator_backend(model),
        "task": "regression",
    }


@torch.no_grad()
def predict_discriminator_regression(
    disc_pack, features, *, device, batch_size=4096, threshold=0.0
):
    """Return predicted error differences and a gate based on their threshold."""
    x = _standardize_apply(features, disc_pack["feature_mean"], disc_pack["feature_scale"])
    model = disc_pack["model"]
    pred_delta = model.predict_value(x)
    pred_delta = np.asarray(pred_delta, dtype=np.float32).reshape(-1)
    use_temperature = pred_delta > float(threshold)
    return {
        "use_temperature": use_temperature,
        "pred_error_delta": pred_delta,
        "logits": pred_delta,
        "task": "regression",
    }


def apply_discriminator_regression_gate(*, pred_r, pred_u, gate_pack):
    """Select R/U predictions according to the predicted error-difference gate."""
    pr = np.asarray(pred_r, dtype=np.float32)
    pu = np.asarray(pred_u, dtype=np.float32)
    use_temperature = np.asarray(gate_pack["use_temperature"], dtype=bool)
    if pr.ndim == 2:
        use_temperature = use_temperature.reshape(-1, *([1] * (pr.ndim - 1)))
    else:
        use_temperature = use_temperature.reshape(-1)
    prediction = np.where(use_temperature, pu, pr)

    def _reshape_like_pred(arr):
        val = np.asarray(arr, dtype=np.float32).reshape(-1)
        if pr.ndim == 2:
            return val.reshape(-1, *([1] * (pr.ndim - 1)))
        return val

    pred_delta = _reshape_like_pred(gate_pack["pred_error_delta"])
    return {
        "prediction": prediction.astype(np.float32),
        "restricted_prediction": pr.astype(np.float32),
        "unrestricted_prediction": pu.astype(np.float32),
        "use_temperature": use_temperature,
        "pred_error_delta": pred_delta.astype(np.float32),
        "logits": pred_delta.astype(np.float32),
        "prediction_diff": (pr - pu).astype(np.float32),
        "task": "regression",
    }


class _DiscriminatorXGBoostCostSensitive:
    """Dedicated XGBoost binary classifier fitted with sample weights."""

    BACKEND = "xgboost"

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        from xgboost import XGBClassifier

        self._xgb_cls = XGBClassifier
        self.params = dict(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=float(subsample),
            colsample_bytree=float(colsample_bytree),
            reg_lambda=float(reg_lambda),
            random_state=int(random_state),
            n_jobs=int(n_jobs),
        )
        self.model = None
        self.num_classes = 2
        self.label_to_class = {0: 0, 1: 1}
        self.class_to_label = {0: 0, 1: 1}

    def fit(self, x, y, sample_weight):
        x_arr = np.asarray(x, dtype=np.float32)
        y_cls = np.asarray(y, dtype=np.int32).reshape(-1)
        w = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
        self.model = self._xgb_cls(
            objective="binary:logistic",
            eval_metric="logloss",
            **self.params,
        )
        self.model.fit(x_arr, y_cls, sample_weight=w)
        return self

    def predict_proba_positive(self, x):
        x_arr = np.asarray(x, dtype=np.float32)
        return self.model.predict_proba(x_arr)[:, 1].astype(np.float32)

    def predict_logits(self, x):
        prob = np.clip(self.predict_proba_positive(x), 1e-6, 1.0 - 1e-6)
        return np.log(prob / (1.0 - prob)).astype(np.float32)

    def save(self, path: str) -> None:
        self.model.save_model(path)


def train_discriminator_cost_sensitive(
    features,
    labels,
    sample_weight,
    *,
    discriminator_name: str = "xgboost",
    xgb_n_estimators: int = 100,
    xgb_max_depth: int = 6,
    xgb_learning_rate: float = 0.1,
    xgb_subsample: float = 0.8,
    xgb_colsample_bytree: float = 0.8,
    xgb_reg_lambda: float = 1.0,
    random_state: int = 42,
    device,
    desc: str = "Train cost-sensitive discriminator",
):
    """Fit weighted binary cross-entropy using normalized |MSE_R - MSE_U| costs."""
    x_std, x_mean, x_scale = _standardize_fit(features)
    y = np.asarray(labels, dtype=np.float32).reshape(-1)
    w = np.asarray(sample_weight, dtype=np.float32).reshape(-1)
    n = int(x_std.shape[0])
    if n < 1:
        raise ValueError(f"训练判别器至少需要 1 个样本，当前 {n}")
    name = str(discriminator_name).lower()
    if name == "xgboost":
        model = _DiscriminatorXGBoostCostSensitive(
            n_estimators=xgb_n_estimators,
            max_depth=xgb_max_depth,
            learning_rate=xgb_learning_rate,
            subsample=xgb_subsample,
            colsample_bytree=xgb_colsample_bytree,
            reg_lambda=xgb_reg_lambda,
            random_state=random_state,
        )
    else:
        raise ValueError("This discriminator task requires xgboost")
    history = []
    model.fit(x_std, y, sample_weight=w)
    prob = model.predict_proba_positive(x_std)
    bce = -(y * np.log(prob + 1e-08) + (1.0 - y) * np.log(1.0 - prob + 1e-08))
    w_sum = float(np.sum(w))
    train_loss = float(np.sum(w * bce) / w_sum) if w_sum > 0 else float(np.mean(bce))
    history.append({"epoch": 1, "train_loss": train_loss})
    print(f"{desc}: XGBoost training completed, train weighted BCE={train_loss:.6f}")
    return {
        "model": model,
        "feature_mean": x_mean,
        "feature_scale": x_scale,
        "history": pd.DataFrame(history),
        "backend": _discriminator_backend(model),
        "task": "cost_sensitive_binary",
        "sample_weight": w,
    }


def gate_precision_use_temperature(use_temperature, true_delta):
    """Precision among selected temperature-model predictions: P(true_delta > 0 | gate=1).
    Here true_delta = MSE_R - MSE_U, so positive values favor unrestricted forecasts."""
    gate = np.asarray(use_temperature, dtype=bool).reshape(-1)
    better = np.asarray(true_delta, dtype=np.float64).reshape(-1) > 0.0
    n_gate = int(gate.sum())
    if n_gate == 0:
        return float("nan"), 0, 0
    n_hit = int((gate & better).sum())
    return float(n_hit / n_gate), n_gate, n_hit

