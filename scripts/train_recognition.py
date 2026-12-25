"""Compare from-scratch backbones, loss heads and normalisation layers.

The protocol is open-set verification: test identities never appear in training, and two
images match by cosine similarity of their embeddings, which is how the app decides.

    python scripts/train_recognition.py                      # everything
    python scripts/train_recognition.py --only norms
    torchrun --nproc_per_node=2 --master-addr=127.0.0.1 --master-port=29500 \
        scripts/train_recognition.py --only backbones --device cpu
"""
from __future__ import annotations

import time

import common  # noqa: I001  (puts the repository on sys.path)
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from smart_attendance.mlops.evaluate import verification_report
from smart_attendance.mlops.registry import ModelRegistry
from smart_attendance.mlops.tracking import Run
from smart_attendance.models.backbones import build_backbone, count_parameters
from smart_attendance.models.heads import MarginHead, RecognitionNet
from smart_attendance.models.receptive_field import measure
from smart_attendance.optimize.benchmark import measure as latency
from smart_attendance.training.engine import TrainConfig, Trainer
from smart_attendance.vision.embedders import save_torch_checkpoint

NAMES = ("resnet_nano", "efficientnet_nano", "convnext_nano", "vit_nano")


class Augmented(nn.Module):
    """Random mirroring and a few pixels of shift, applied on the training device."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, images, labels):
        if self.training:
            flip = torch.rand(len(images), 1, 1, 1, device=images.device) < 0.5
            images = torch.where(flip, images.flip(-1), images)
            side = images.shape[-1]
            padded = F.pad(images, (4, 4, 4, 4), mode="replicate")
            dx, dy = torch.randint(0, 9, (2,)).tolist()
            images = padded[..., dy : dy + side, dx : dx + side]
        return self.net(images, labels)


def fit(experiment, backbone, train, test, *, head="arcface", epochs, batch_size, lr=1.5e-3,
        label="") -> dict:
    """Train on the training identities, then verify on unseen ones."""
    images, labels = train
    classes = int(labels.max()) + 1
    model = Augmented(RecognitionNet(backbone, MarginHead(backbone.embedding_dim, classes, head)))
    config = TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr, seed=experiment.args.seed)
    with Run("recognition", {"label": label, "head": head, "epochs": epochs,
                             "batch_size": batch_size, "lr": lr},
             root=experiment.artifacts / "runs") as run:
        trainer = Trainer(model, TensorDataset(images, labels), config, experiment.device,
                          experiment.context, tracker=run)
        start = time.perf_counter()
        history = trainer.fit()
        seconds = time.perf_counter() - start
        backbone.eval()
        embeddings = common.in_batches(backbone, test[0], experiment.device)
        report = verification_report(embeddings.numpy(), test[1].numpy())
        run.log(report, step=epochs)
    result = {
        "auc": round(report["auc"], 4),
        "eer": round(report["eer"], 4),
        "tar@far=1e-2": round(report["tar@far=1e-2"], 4),
        "tar@far=1e-3": round(report["tar@far=1e-3"], 4),
        "final_train_loss": round(history[-1], 4),
        "train_seconds": round(seconds, 1),
        "pairs": report["pairs"],
        "genuine_pairs": report["genuine_pairs"],
    }
    experiment.say(f"{label:28s} EER {result['eer']:.4f}  AUC {result['auc']:.4f}  "
                   f"TAR@1e-3 {result['tar@far=1e-3']:.3f}  ({seconds:.0f}s)")
    return result


def backbones(experiment, train, test, epochs, batch_size) -> None:
    registry = ModelRegistry(experiment.artifacts / "registry")
    data = f"synthetic faces: {int(test[1].max()) + 1} unseen identities, {len(test[1])} images"
    rows, decisions = {}, []
    for name in NAMES:
        torch.manual_seed(experiment.args.seed)
        backbone = build_backbone(name)
        untrained = measure(backbone.eval().features, 128)
        row = fit(experiment, backbone, train, test, epochs=epochs, batch_size=batch_size,
                  label=name)
        if not experiment.context.is_main:
            continue
        backbone = backbone.cpu().eval()
        example = torch.randn(1, 3, 64, 64)
        with torch.inference_mode():
            speed = latency(lambda b=backbone, x=example: b(x), runs=60)
        row.update(
            parameters=count_parameters(backbone),
            cpu_latency_ms_p50=speed["p50_ms"],
            receptive_field={"input": 128, "untrained": untrained,
                             "trained": measure(backbone.features, 128)},
        )
        rows[name] = row
        weights = experiment.artifacts / f"{name}.pt"
        save_torch_checkpoint(weights, backbone, name, backbone.embedding_dim, 64)
        version = registry.register("recognition", weights,
                                    {"eer": row["eer"], "auc": row["auc"]},
                                    {"backbone": name, "epochs": epochs}, data=data)
        _, message = registry.promote("recognition", version, "eer", higher_is_better=False)
        decisions.append(f"{name}: {message}")
    if experiment.context.is_main:
        rows_out = {"train_images": len(train[1]), "train_identities": int(train[1].max()) + 1,
                    "test": data, "epochs": epochs, "batch_size": batch_size,
                    "processes": experiment.context.world_size, "models": rows,
                    "promotion_gate": decisions}
        experiment.save("backbones", rows_out)


def heads(experiment, train, test, epochs, batch_size) -> None:
    rows = {}
    for head in ("softmax", "cosface", "arcface"):
        torch.manual_seed(experiment.args.seed)
        rows[head] = fit(experiment, build_backbone("resnet_nano"), train, test, head=head,
                         epochs=epochs, batch_size=batch_size, label=f"head={head}")
    experiment.save("heads", {"backbone": "resnet_nano", "epochs": epochs,
                              "batch_size": batch_size, "models": rows})


def norms(experiment, train, test, epochs, batch_sizes) -> None:
    """BatchNorm needs a reasonable batch; Group and Layer norm do not depend on it."""
    rows = {}
    for batch_size in batch_sizes:
        for norm in ("batch", "group", "layer", "none"):
            torch.manual_seed(experiment.args.seed)
            try:
                row = fit(experiment, build_backbone("resnet_nano", norm=norm), train, test,
                          head="cosface", epochs=epochs, batch_size=batch_size,
                          lr=1.5e-3 * min(1.0, batch_size / 64) ** 0.5,
                          label=f"norm={norm} batch={batch_size}")
            except RuntimeError as error:  # a diverged loss is a result worth recording
                if "Loss became" not in str(error):
                    raise
                row = {"diverged": str(error)}
                experiment.say(f"norm={norm} batch={batch_size}: {error}")
            rows[f"{norm} @ batch {batch_size}"] = row
    experiment.save("norms", {"backbone": "resnet_nano", "head": "cosface", "epochs": epochs,
                              "train_images": len(train[1]),
                              "lr_rule": "1.5e-3 * sqrt(min(1, batch/64))", "models": rows})


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("backbones", "heads", "norms"))
    args = parser.parse_args()
    experiment = common.Experiment("recognition", args)

    identities, per_identity, epochs = (16, 6, 1) if args.quick else (400, 24, 15)
    train = common.faces(identities, per_identity, seed=args.seed)[:2]
    test = common.faces(8 if args.quick else 100, 4 if args.quick else 10,
                        seed=args.seed + 1, first_identity=100_000)[:2]
    experiment.say(f"{len(train[1])} training images, {len(test[1])} test images, "
                   f"device {experiment.device}")

    batch = 32 if args.quick else 128
    if args.only in (None, "backbones"):
        backbones(experiment, train, test, epochs, batch)
    if args.only in (None, "heads") and not experiment.context.distributed:
        heads(experiment, train, test, epochs, batch)
    if args.only in (None, "norms") and not experiment.context.distributed:
        count = 16 * 6 if args.quick else 100 * 24
        subset = (train[0][:count], train[1][:count])
        norms(experiment, subset, test, 1 if args.quick else 8,
              (16, 4) if args.quick else (64, 4))


if __name__ == "__main__":
    try:
        main()
    finally:
        common.distributed.cleanup()
