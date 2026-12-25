"""Forecast who will be absent: baselines, sequence models and graph networks.

The split is by time (train on earlier days, choose the epoch on the next block, report on
the last), because a random split would leak the future into training.

    python scripts/train_sequences.py
"""
from __future__ import annotations

import copy

import common  # noqa: I001
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from smart_attendance.datasets.synthetic_attendance import (
    graph_batch,
    sequence_batch,
    simulate_attendance,
)
from smart_attendance.mlops.evaluate import auc
from smart_attendance.models.graph import NodeClassifier
from smart_attendance.models.sequence import LSTMClassifier, TransformerClassifier
from smart_attendance.training.engine import TrainConfig, Trainer

WINDOW = 30


class Binary(nn.Module):
    """Loss wrapper: ``model(x, y)`` for any network that maps x to logits."""

    def __init__(self, net: nn.Module, edge_index: torch.Tensor | None = None):
        super().__init__()
        self.net = net
        self.register_buffer("edge_index", edge_index)

    def logits(self, x):
        return self.net(x) if self.edge_index is None else self.net(x, self.edge_index)

    def forward(self, x, y):
        return F.binary_cross_entropy_with_logits(self.logits(x), y)


class Flat(nn.Module):
    """Logistic regression or an MLP on one feature vector per (student, day)."""

    def __init__(self, inputs: int, hidden: int = 0):
        super().__init__()
        self.net = nn.Linear(inputs, 1) if not hidden else nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def score(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    p = np.clip(probabilities.ravel(), 1e-6, 1 - 1e-6)
    y = labels.ravel()
    return {
        "auc": float(auc(p, y)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def train_select(model: Binary, train, validation, epochs: int, lr: float, batch: int,
                 seed: int) -> Binary:
    """Keep the weights of the epoch with the lowest validation loss."""
    config = TrainConfig(epochs=epochs, batch_size=batch, lr=lr, weight_decay=0.01, seed=seed)
    trainer = Trainer(model, TensorDataset(*train), config)
    best, best_loss = None, float("inf")
    for _ in range(epochs):
        trainer.fit(epochs=1)
        model.eval()
        with torch.inference_mode():
            loss = float(model(*validation))
        if loss < best_loss:
            best, best_loss = copy.deepcopy(model.state_dict()), loss
    model.load_state_dict(best)
    return model.eval()


def baselines(history, splits) -> dict:
    absent = 1.0 - history.present.astype(np.float64)
    days = splits["test"]
    labels = np.stack([absent[:, d] for d in days])
    base = absent[:, splits["train"]].mean()
    rows = {
        "everyone's average rate": np.full_like(labels, base),
        "own rate so far": np.stack(
            [(absent[:, :d].sum(1) + 20 * base) / (d + 20) for d in days]),
        "absent yesterday?": np.stack(
            [np.where(absent[:, d - 1] > 0, 0.5, base) for d in days]),
    }
    return {name: score(p, labels) for name, p in rows.items()}


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    args.device = "cpu" if args.device == "auto" else args.device  # tiny models
    experiment = common.Experiment("sequences", args)

    students, seeds = (80, 1) if args.quick else (240, args.seeds)
    epochs = 2 if args.quick else 25
    splits = {"train": range(WINDOW, 105), "validation": range(105, 125),
              "test": range(125, 150)}
    runs: dict[str, list[dict]] = {}
    for seed in range(args.seed, args.seed + seeds):
        history = simulate_attendance(students=students, days=150, seed=seed)
        for name, row in baselines(history, splits).items():
            runs.setdefault(name, []).append(row)

        graphs = {k: graph_batch(history, v) for k, v in splits.items()}
        sequences = {k: sequence_batch(history, v, WINDOW) for k, v in splits.items()}
        flat = {k: (x.flatten(0, 1), y.flatten()) for k, (x, y) in graphs.items()}
        edges = torch.from_numpy(history.edge_index)

        # name: (network factory, data, learning rate, batch size, edges)
        zoo = {
            "logistic regression": (lambda: Flat(9), flat, 3e-2, 256, None),
            "MLP": (lambda: Flat(9, 32), flat, 3e-3, 256, None),
            "LSTM (30 days)": (lambda: LSTMClassifier(11, 32), sequences, 3e-3, 256, None),
            "Transformer (30 days)": (
                lambda: TransformerClassifier(11, context=WINDOW), sequences, 3e-3, 256, None),
            **{
                label: (lambda kind=kind: NodeClassifier(kind, 9), graphs, 1e-2, 4, edges)
                for kind, label in (("mlp", "graph control: no edges"), ("gcn", "GCN"),
                                    ("sage", "GraphSAGE"), ("gat", "GAT"))
            },
        }
        for name, (build, data, lr, batch, edge_index) in zoo.items():
            torch.manual_seed(seed)
            model = train_select(Binary(build(), edge_index), data["train"], data["validation"],
                                 epochs, lr, batch, seed)
            x, y = data["test"]
            with torch.inference_mode():
                probabilities = torch.sigmoid(common.in_batches(model.logits, x, "cpu", 512))
            row = score(probabilities.numpy(), y.numpy())
            row["parameters"] = sum(p.numel() for p in model.parameters())
            runs.setdefault(name, []).append(row)
            experiment.say(f"seed {seed}  {name:24s} AUC {row['auc']:.4f}  "
                           f"log loss {row['log_loss']:.4f}")

    table = {}
    for name, rows in runs.items():
        table[name] = {
            metric: {"mean": round(float(np.mean([r[metric] for r in rows])), 4),
                     "std": round(float(np.std([r[metric] for r in rows])), 4)}
            for metric in ("auc", "log_loss")
        }
        if "parameters" in rows[0]:
            table[name]["parameters"] = rows[0]["parameters"]
    experiment.save("forecasting", {
        "data": f"simulated: {students} students, 150 days, friend groups of 8, {seeds} seeds",
        "split_by_day": {k: [v.start, v.stop] for k, v in splits.items()},
        "models": table,
    })


if __name__ == "__main__":
    main()
