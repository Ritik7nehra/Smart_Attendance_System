"""Train LSTM and Transformer liveness classifiers on simulated head motion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from ..mlops.evaluate import accuracy, auc
from ..models.sequence import LSTMClassifier, TransformerClassifier
from ..vision.liveness import FEATURE_DIM, features, geometric_score, simulate_dataset
from .engine import TrainConfig, Trainer


class _WithLoss(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.loss = nn.BCEWithLogitsLoss()

    def forward(self, x, y):
        return self.loss(self.model(x), y)


def _noisy_copy(clips: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return clips + rng.normal(0, sigma, clips.shape)


def train_liveness(
    out_path: Path | None = None,
    epochs: int = 30,
    train_size: int = 6000,
    test_size: int = 2000,
    seed: int = 0,
) -> dict:
    """Returns test metrics for geometry alone, the LSTM and the Transformer."""
    x_train, y_train, _ = simulate_dataset(train_size, seed=seed)
    x_test, y_test, clips = simulate_dataset(test_size, seed=seed + 1)
    hard_clips = _noisy_copy(clips, 1.2, seed + 2)  # noisier landmarks than seen in training
    x_hard = np.stack([features(c) for c in hard_clips])
    data = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))

    geometric = np.array([geometric_score(c) for c in clips])
    report: dict = {"data": "simulated 3D heads vs flat/curled photos", "test_clips": test_size,
                    "geometry_auc": round(auc(geometric, y_test), 4),
                    "geometry_auc_noisier_landmarks": round(
                        auc([geometric_score(c) for c in hard_clips], y_test), 4)}

    torch.manual_seed(seed)
    models = {
        "lstm": LSTMClassifier(FEATURE_DIM),
        "transformer": TransformerClassifier(FEATURE_DIM),
    }
    for name, model in models.items():
        trainer = Trainer(
            _WithLoss(model), data,
            TrainConfig(epochs=epochs, batch_size=128, lr=1e-2 if name == "lstm" else 3e-3,
                        weight_decay=0.01, seed=seed),
        )
        trainer.fit()
        model.eval()
        with torch.inference_mode():
            p = torch.sigmoid(model(torch.from_numpy(x_test))).numpy()
            p_hard = torch.sigmoid(model(torch.from_numpy(x_hard))).numpy()
        report[f"{name}_auc"] = round(auc(p, y_test), 4)
        report[f"{name}_accuracy"] = round(accuracy(p, y_test, 0.5), 4)
        report[f"{name}_auc_noisier_landmarks"] = round(auc(p_hard, y_test), 4)
        report[f"{name}_parameters"] = sum(q.numel() for q in model.parameters())

    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(models["lstm"].state_dict(), out_path)
        report["saved"] = str(out_path)
    return report
