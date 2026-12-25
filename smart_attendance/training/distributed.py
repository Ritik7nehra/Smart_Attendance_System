"""Data-parallel setup that also works on a single machine without a GPU.

Launch with ``torchrun --nproc_per_node=2 scripts/train_recognition.py ...``. CUDA uses
NCCL; CPU processes use Gloo. Without ``torchrun`` everything runs in one process.

On macOS, ``torchrun --standalone`` can hang while resolving ``::1``; pass
``--master-addr=127.0.0.1 --master-port=29500`` instead.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Context:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def distributed(self) -> bool:
        return self.world_size > 1


def setup() -> Context:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return Context()
    context = Context(
        int(os.environ["RANK"]), world_size, int(os.environ.get("LOCAL_RANK", "0"))
    )
    if not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(context.local_rank)
            dist.init_process_group("nccl")
        else:
            dist.init_process_group("gloo")
    return context


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def pick_device(context: Context, requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda", context.local_rank)
    if torch.backends.mps.is_available() and not context.distributed:
        return torch.device("mps")  # MPS has no multi-process collective backend
    return torch.device("cpu")
