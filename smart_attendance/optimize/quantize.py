"""Post-training INT8 quantisation with ONNX Runtime.

Static quantisation calibrates activation ranges on sample inputs and suits CNNs.
Dynamic quantisation computes them at run time and suits MatMul-heavy Transformers.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np


def _prepare(source: Path, directory: Path) -> Path:
    """Shape inference and constant folding, which the quantiser expects."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = directory / "prepared.onnx"
    try:
        quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    except Exception:  # some published graphs cannot be re-inferred; quantise as they are
        return source
    return prepared


def quantize_static_int8(source: Path, target: Path, calibration: Iterable[np.ndarray]) -> Path:
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    name = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]) \
        .get_inputs()[0].name

    class Reader(CalibrationDataReader):
        def __init__(self):
            self._batches = iter(
                [{name: np.asarray(b, dtype=np.float32)} for b in calibration]
            )

        def get_next(self):
            return next(self._batches, None)

    with tempfile.TemporaryDirectory() as directory:
        quantize_static(
            str(_prepare(source, Path(directory))),
            str(target),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    return Path(target)


def quantize_dynamic_int8(source: Path, target: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    with tempfile.TemporaryDirectory() as directory:
        quantize_dynamic(
            str(_prepare(source, Path(directory))),
            str(target),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
    return Path(target)
