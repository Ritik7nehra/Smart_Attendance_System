"""Run by tests/test_training.py under torchrun: one optimizer step on the whole dataset."""
import sys

import torch
from torch import nn
from torch.utils.data import TensorDataset

from smart_attendance.training import distributed
from smart_attendance.training.engine import TrainConfig, Trainer


class Regression(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))

    def forward(self, x, y):
        return nn.functional.mse_loss(self.net(x), y)


def data():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(16, 4, generator=generator)
    return TensorDataset(x, x.sum(1, keepdim=True))


def train(context, batch_size):
    model = Regression()
    config = TrainConfig(epochs=3, batch_size=batch_size, lr=0.05, warmup_fraction=0.0)
    Trainer(model, data(), config, "cpu", context).fit()
    return model


if __name__ == "__main__":
    context = distributed.setup()
    model = train(context, batch_size=16 // context.world_size)
    if context.is_main:
        torch.save(model.state_dict(), sys.argv[1])
    distributed.cleanup()
