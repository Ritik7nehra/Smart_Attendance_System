import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from smart_attendance.models.backbones import build_backbone
from smart_attendance.optimize.benchmark import measure
from smart_attendance.optimize.compress import Distiller, global_prune, sparsity
from smart_attendance.optimize.export import export_onnx, onnx_session, parity, run_onnx
from smart_attendance.optimize.quantize import quantize_dynamic_int8, quantize_static_int8
from smart_attendance.training.distributed import Context
from smart_attendance.training.engine import TrainConfig, Trainer, cosine_with_warmup

from .ddp_worker import Regression, data, train

REPO = Path(__file__).resolve().parent.parent


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_loss_goes_down():
    history = Trainer(Regression(), data(), TrainConfig(epochs=20, batch_size=8, lr=0.05)).fit()
    assert history[-1] < history[0] / 4


def test_gradient_accumulation_equals_a_bigger_batch():
    results = []
    for batch, accumulate in ((16, 1), (4, 4)):
        model = Regression()
        config = TrainConfig(epochs=3, batch_size=batch, accumulate=accumulate, lr=0.05)
        Trainer(model, data(), config).fit()
        results.append(weights(model))
    torch.testing.assert_close(results[0], results[1])


def test_resume_is_exact(tmp_path):
    class Noisy(Regression):
        def __init__(self):
            super().__init__()
            self.drop = nn.Dropout(0.5)

        def forward(self, x, y):
            return nn.functional.mse_loss(self.net(self.drop(x)), y)

    config = TrainConfig(epochs=4, batch_size=4, lr=0.05, ema_decay=0.9)
    straight = Noisy()
    Trainer(straight, data(), config).fit()

    first = Trainer(Noisy(), data(), config, checkpoint=tmp_path / "c.pt")
    first.fit(epochs=2)
    torch.rand(100)  # disturb the random state, as a new process would
    resumed_model = Noisy()
    resumed = Trainer(resumed_model, data(), config, checkpoint=tmp_path / "c.pt")
    assert resumed.epoch == 2
    resumed.fit()
    torch.testing.assert_close(weights(resumed_model), weights(straight))
    assert not torch.equal(weights(resumed.best_weights), weights(resumed_model))  # EMA lags


def test_warmup_then_cosine():
    assert cosine_with_warmup(0, 100, 10) == pytest.approx(0.1)
    assert cosine_with_warmup(10, 100, 10) == pytest.approx(1.0)
    assert cosine_with_warmup(100, 100, 10) == pytest.approx(0.0)


def test_mixed_precision_runs():
    config = TrainConfig(epochs=2, batch_size=8, amp=True)
    assert np.isfinite(Trainer(Regression(), data(), config).fit()).all()


@pytest.mark.skipif(sys.platform == "win32", reason="Gloo launch differs on Windows")
def test_two_process_ddp_matches_one_process(tmp_path):
    out = tmp_path / "ddp.pt"
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    # An explicit loopback address: --standalone can hang on macOS resolving ::1.
    command = [sys.executable, "-m", "torch.distributed.run", "--master-addr=127.0.0.1",
               f"--master-port={port}", "--nproc_per_node=2", "-m", "tests.ddp_worker", str(out)]
    # Its own process group, so a hang cannot leave worker processes behind.
    process = subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _, errors = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        pytest.fail("two-process training did not finish within 120 s")
    assert process.returncode == 0, errors[-2000:]
    model = Regression()
    model.load_state_dict(torch.load(out, weights_only=True))
    torch.testing.assert_close(weights(model), weights(train(Context(), 16)))


# ---------------------------------------------------------------- inference optimisation
@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = build_backbone("resnet_nano", embedding_dim=32).eval()
    path = export_onnx(model, torch.randn(1, 3, 64, 64),
                       tmp_path_factory.mktemp("onnx") / "model.onnx")
    return model, path


def test_onnx_matches_pytorch_at_any_batch_size(exported):
    model, path = exported
    for batch in (1, 5):
        assert parity(model, path, torch.randn(batch, 3, 64, 64)) < 1e-4


def test_static_int8_is_smaller_and_close(exported, tmp_path):
    _, path = exported
    rng = np.random.default_rng(0)
    inputs = [rng.uniform(-1, 1, (4, 3, 64, 64)).astype(np.float32) for _ in range(4)]
    small = quantize_static_int8(path, tmp_path / "int8.onnx", inputs)
    assert small.stat().st_size < path.stat().st_size / 2.5
    a = run_onnx(onnx_session(path), inputs[0])
    b = run_onnx(onnx_session(small), inputs[0])
    cosine = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    assert cosine.mean() > 0.95


def test_dynamic_int8_on_a_transformer(tmp_path):
    model = build_backbone("vit_nano", embedding_dim=16).eval()
    path = export_onnx(model, torch.randn(2, 3, 64, 64), tmp_path / "vit.onnx")
    small = quantize_dynamic_int8(path, tmp_path / "vit8.onnx")
    assert small.stat().st_size < path.stat().st_size
    assert run_onnx(onnx_session(small), np.zeros((3, 3, 64, 64))).shape == (3, 16)


def test_pruning_reaches_the_requested_sparsity():
    model = build_backbone("resnet_nano", embedding_dim=8)
    assert global_prune(model, 0.5) == pytest.approx(0.5, abs=0.01)
    assert sparsity(model) == pytest.approx(0.5, abs=0.01)
    assert not any("weight_orig" in name for name, _ in model.named_parameters())


def test_distillation_pulls_student_towards_teacher():
    torch.manual_seed(0)
    teacher, student = nn.Linear(6, 4), nn.Linear(6, 4)
    model = Distiller(student, teacher)
    x, labels = torch.randn(32, 6), torch.zeros(32, dtype=torch.long)
    before = teacher.weight.clone()
    history = Trainer(model, TensorDataset(x, labels),
                      TrainConfig(epochs=30, batch_size=16, lr=0.05)).fit()
    assert history[-1] < history[0] / 5
    assert torch.equal(teacher.weight, before) and not teacher.training


def test_benchmark_reports_percentiles():
    result = measure(lambda: time.sleep(0.002), runs=10, warmup=1, batch=4)
    assert 2 <= result["p50_ms"] <= result["p95_ms"]
    assert 0 < result["items_per_second"] <= 2000
