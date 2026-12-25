"""Data-parallel throughput: the same global batch split over 1, 2 or 4 processes.

    python scripts/distributed_demo.py
    torchrun --nproc_per_node=2 --master-addr=127.0.0.1 --master-port=29500 \
        scripts/distributed_demo.py

Each process gets the same number of threads (SA_THREADS, default 2), so more processes
means more cores in use plus the cost of synchronising gradients. Without a GPU this runs
on the Gloo backend; with several CUDA GPUs the same code uses NCCL.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("SA_THREADS", "2")

import common  # noqa: E402, I001
import torch  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402

from smart_attendance.models.backbones import build_backbone  # noqa: E402
from smart_attendance.models.heads import MarginHead, RecognitionNet  # noqa: E402
from smart_attendance.training.engine import TrainConfig, Trainer  # noqa: E402

GLOBAL_BATCH = 128


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    args.device = "cpu" if args.device == "auto" else args.device
    experiment = common.Experiment("distributed", args)
    context = experiment.context
    images, labels = common.faces(16 if args.quick else 64, 8 if args.quick else 16,
                                  seed=args.seed)[:2]
    torch.manual_seed(args.seed)
    model = RecognitionNet(build_backbone("resnet_nano"),
                           MarginHead(128, int(labels.max()) + 1, "cosface"))
    config = TrainConfig(epochs=2, batch_size=GLOBAL_BATCH // context.world_size, lr=1e-3,
                         seed=args.seed)
    trainer = Trainer(model, TensorDataset(images, labels), config, experiment.device, context)
    trainer.fit(epochs=1)  # warm-up: thread pools, allocations, first all-reduce
    start = time.perf_counter()
    history = trainer.fit()
    seconds = time.perf_counter() - start
    seen = len(trainer.loader) * config.batch_size * context.world_size
    result = {
        "processes": context.world_size,
        "threads_per_process": torch.get_num_threads(),
        "global_batch": GLOBAL_BATCH,
        "images_per_second": round(seen / seconds, 1),
        "final_loss_on_rank_0": round(history[-1], 4),
    }
    experiment.say(result)
    experiment.save(f"{context.world_size}_processes", result)


if __name__ == "__main__":
    try:
        main()
    finally:
        common.distributed.cleanup()
