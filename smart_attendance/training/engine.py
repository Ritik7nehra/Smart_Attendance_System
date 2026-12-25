"""One training loop for every model here.

Convention: ``model(*batch)`` returns the scalar loss. Keeping the loss inside
``forward`` is what lets DistributedDataParallel synchronise every parameter.
"""
from __future__ import annotations

import copy
import math
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .distributed import Context


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 64  # per process, per micro-batch
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_fraction: float = 0.1
    accumulate: int = 1  # micro-batches per optimizer step
    clip_norm: float = 1.0
    ema_decay: float = 0.0  # 0 disables the exponential moving average
    amp: bool = False  # mixed precision (fp16 on CUDA/MPS, bf16 on CPU)
    seed: int = 0


class _EpochSampler(torch.utils.data.Sampler):
    """A shuffle that depends only on (seed, epoch), so resuming replays the same order."""

    def __init__(self, length: int, seed: int):
        self.length, self.seed, self.epoch = length, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        return iter(torch.randperm(self.length, generator=generator).tolist())

    def __len__(self) -> int:
        return self.length


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for average, value in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if average.dtype.is_floating_point:
                average.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
            else:
                average.copy_(value)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        dataset: Dataset,
        config: TrainConfig,
        device: torch.device | str = "cpu",
        context: Context = Context(),
        tracker=None,
        checkpoint: Path | None = None,
    ):
        torch.manual_seed(config.seed + context.rank)
        self.config = config
        self.device = torch.device(device)
        self.context = context
        self.tracker = tracker
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.module = model.to(self.device)

        if context.distributed:
            self.model = nn.parallel.DistributedDataParallel(
                self.module,
                device_ids=[context.local_rank] if self.device.type == "cuda" else None,
            )
            self.sampler = DistributedSampler(
                dataset, context.world_size, context.rank, shuffle=True, seed=config.seed,
                drop_last=True,
            )
        else:
            self.model = self.module
            self.sampler = _EpochSampler(len(dataset), config.seed)
        self.loader = DataLoader(
            dataset, batch_size=config.batch_size, sampler=self.sampler, drop_last=True
        )
        if not len(self.loader):
            raise ValueError("Dataset is smaller than one batch.")

        decay, no_decay = [], []
        for parameter in self.module.parameters():
            if parameter.requires_grad:
                (decay if parameter.ndim > 1 else no_decay).append(parameter)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": config.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=config.lr,
        )
        updates = max(1, len(self.loader) // config.accumulate)
        total = updates * config.epochs
        warmup = int(total * config.warmup_fraction)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: cosine_with_warmup(step, total, warmup)
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=config.amp and self.device.type == "cuda"
        )
        self.ema = ModelEMA(self.module, config.ema_decay) if config.ema_decay else None
        self.epoch = 0
        self.history: list[float] = []
        if self.checkpoint and self.checkpoint.exists():
            self.load()

    def _autocast(self):
        if not self.config.amp:
            return nullcontext()
        dtype = torch.bfloat16 if self.device.type == "cpu" else torch.float16
        return torch.autocast(self.device.type, dtype=dtype)

    def train_epoch(self) -> float:
        self.model.train()
        self.sampler.set_epoch(self.epoch)
        total_loss, batches = 0.0, 0
        accumulate = self.config.accumulate
        usable = (len(self.loader) // accumulate) * accumulate or len(self.loader)
        self.optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(self.loader):
            if index >= usable:
                break
            batch = [item.to(self.device) for item in batch]
            boundary = (index + 1) % accumulate == 0 or index + 1 == usable
            # Skip the all-reduce on micro-batches that do not end in an optimizer step.
            sync = nullcontext() if boundary or not self.context.distributed \
                else self.model.no_sync()
            with sync:
                with self._autocast():
                    loss = self.model(*batch)
                self.scaler.scale(loss / min(accumulate, usable)).backward()
            total_loss += loss.item()
            batches += 1
            if boundary:
                self.scaler.unscale_(self.optimizer)
                if self.config.clip_norm:
                    nn.utils.clip_grad_norm_(self.module.parameters(), self.config.clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                if self.ema:
                    self.ema.update(self.module)
        return total_loss / max(1, batches)

    def fit(self, epochs: int | None = None, verbose: bool = False) -> list[float]:
        """Train up to ``config.epochs`` (or ``epochs`` more, for staged runs)."""
        stop = self.config.epochs
        if epochs is not None:
            stop = min(stop, self.epoch + epochs)
        while self.epoch < stop:
            loss = self.train_epoch()
            if not math.isfinite(loss):
                raise RuntimeError(f"Loss became {loss} in epoch {self.epoch + 1}.")
            self.history.append(loss)
            self.epoch += 1
            if self.context.is_main:
                if verbose:
                    print(f"epoch {self.epoch}/{self.config.epochs}  loss {loss:.4f}", flush=True)
                if self.tracker:
                    self.tracker.log({"train_loss": loss}, step=self.epoch)
                if self.checkpoint:
                    self.save()
        return self.history

    @property
    def best_weights(self) -> nn.Module:
        """The module to evaluate: the moving average when enabled."""
        return self.ema.shadow if self.ema else self.module

    def _device_rng(self):
        """The accelerator's own generator (dropout draws from it), if there is one."""
        return {"cuda": torch.cuda, "mps": torch.mps}.get(self.device.type)

    def save(self) -> None:
        state = {
            "model": self.module.state_dict(),
            "ema": self.ema.shadow.state_dict() if self.ema else None,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "epoch": self.epoch,
            "history": self.history,
            "rng": torch.get_rng_state(),
            "device_rng": self._device_rng().get_rng_state() if self._device_rng() else None,
            "config": asdict(self.config),
        }
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.checkpoint.with_suffix(self.checkpoint.suffix + ".tmp")
        torch.save(state, temporary)
        os.replace(temporary, self.checkpoint)  # never leave a half-written checkpoint

    def load(self) -> None:
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        self.module.load_state_dict(state["model"])
        if self.ema and state["ema"]:
            self.ema.shadow.load_state_dict(state["ema"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch = state["epoch"]
        self.history = list(state["history"])
        torch.set_rng_state(state["rng"].cpu())
        if self._device_rng() and state.get("device_rng") is not None:
            self._device_rng().set_rng_state(state["device_rng"].cpu())
