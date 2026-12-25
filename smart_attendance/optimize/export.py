"""Export to ONNX and prove the exported file computes the same thing."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn


def export_onnx(model: nn.Module, example: torch.Tensor, path: Path) -> Path:
    """Single-file ONNX with a dynamic batch dimension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = copy.deepcopy(model).cpu().eval()
    if example.shape[0] < 2:  # a batch of 1 would be baked in as a constant
        example = example.repeat(2, *([1] * (example.ndim - 1)))
    torch.onnx.export(
        model,
        (example.cpu(),),
        str(path),
        input_names=["input"],
        output_names=["output"],
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        external_data=False,
        verbose=False,
    )
    return path


def onnx_session(path: Path, providers: list[str] | None = None, threads: int = 0):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    if threads:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(path), options, providers=providers or ["CPUExecutionProvider"]
    )


def run_onnx(session, batch: np.ndarray) -> np.ndarray:
    name = session.get_inputs()[0].name
    return session.run(None, {name: np.asarray(batch, dtype=np.float32)})[0]


def parity(model: nn.Module, path: Path, inputs: torch.Tensor) -> float:
    """Largest absolute difference between PyTorch and ONNX Runtime outputs."""
    model = copy.deepcopy(model).cpu().eval()
    with torch.inference_mode():
        expected = model(inputs.cpu()).numpy()
    actual = run_onnx(onnx_session(path), inputs.cpu().numpy())
    return float(np.abs(actual - expected).max())
