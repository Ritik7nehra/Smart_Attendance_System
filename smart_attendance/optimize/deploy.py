"""Turn a trained checkpoint into the model the app runs.

Optionally distil and prune, export to ONNX, quantise to INT8, then measure every variant
on the same held-out people. The smallest variant whose error rate is within
``tolerance`` of the original is registered and offered to the promotion gate.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from ..models.backbones import BasicBlock, ResNet, build_backbone, count_parameters
from ..models.heads import MarginHead
from ..training import distributed
from ..training.engine import TrainConfig, Trainer
from ..training.recognizer import (
    REGISTRY_NAME,
    Augmented,
    FaceData,
    as_input,
    evaluate,
    offer,
)
from .benchmark import measure
from .compress import Distiller, global_prune
from .export import export_onnx, onnx_session, parity, run_onnx
from .quantize import quantize_static_int8


def default_checkpoint(registry) -> Path:
    """The trained model worth optimising: production if it is a PyTorch checkpoint, else
    the one with the lowest recorded error rate. Not simply the latest run."""
    checkpoints = [v for v in registry.versions(REGISTRY_NAME) if v["file"].endswith(".pt")]
    if not checkpoints:
        raise ValueError("No trained checkpoint yet. Run: python app.py finetune")
    best = min(checkpoints,
               key=lambda v: (v["stage"] != "production", v["metrics"].get("eer", 1.0)))
    return registry.path(REGISTRY_NAME, best["version"])


def load_checkpoint(path: Path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "config" not in state or "model" not in state:
        raise ValueError(f"{path} is not a recognizer checkpoint.")
    config = state["config"]
    model = build_backbone(config["backbone"], embedding_dim=config["embedding_dim"])
    model.load_state_dict(state["model"])
    return model.eval(), config


def distil_student(teacher, data: FaceData, epochs: int, seed: int = 0):
    """A network a fraction of the size, taught to reproduce the teacher's embeddings."""
    torch.manual_seed(seed)
    embedding_dim = teacher.embedding_dim
    student = ResNet(BasicBlock, (1, 1, 1, 1), widths=(8, 16, 32, 64), small_input=True,
                     embedding_dim=embedding_dim)
    head = MarginHead(embedding_dim, int(data.train_labels.max()) + 1, "arcface")
    dataset = TensorDataset(as_input(data.train_images), torch.from_numpy(data.train_labels))
    config = TrainConfig(epochs=epochs, batch_size=min(128, len(data.train_labels)), lr=3e-3,
                         seed=seed)
    device = distributed.pick_device(distributed.Context())
    Trainer(Augmented(Distiller(student, copy.deepcopy(teacher), head)), dataset, config,
            device).fit()
    return student.cpu().eval()


def add_metadata(path: Path, properties: dict) -> None:
    import onnx

    model = onnx.load(str(path))
    del model.metadata_props[:]
    for key, value in properties.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = key, str(value)
    onnx.save(model, str(path))


def optimize(checkpoint: Path, data: FaceData, directory: Path, registry,
             prune: float = 0.0, distill: bool = False, int8: bool = True,
             distill_epochs: int = 15, tolerance: float = 0.001,
             latency_runs: int = 100) -> dict:
    model, config = load_checkpoint(checkpoint)
    size = int(config["image_size"])
    if size != data.train_images.shape[1]:
        raise ValueError(f"The checkpoint expects {size}px faces; the data is "
                         f"{data.train_images.shape[1]}px.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original = evaluate(model, data.test_images, data.test_labels)

    steps = []
    if distill:
        model = distil_student(model, data, distill_epochs)
        steps.append("distilled")
    if prune:
        steps.append(f"pruned {global_prune(model, prune):.0%}")
        model.eval()

    example = torch.randn(2, 3, size, size)
    exported = {"onnx-fp32": export_onnx(model, example, directory / "embedder_fp32.onnx")}
    difference = parity(model, exported["onnx-fp32"], as_input(data.test_images[:8]))
    if difference > 1e-3:
        raise RuntimeError(f"ONNX export differs from PyTorch by {difference:.4f}.")
    if int8:
        order = np.random.default_rng(0).permutation(len(data.train_labels))[:208]
        calibration = [as_input(data.train_images[order[i : i + 16]]).numpy()
                       for i in range(0, len(order), 16)]
        exported["onnx-int8"] = quantize_static_int8(
            exported["onnx-fp32"], directory / "embedder_int8.onnx", calibration)

    rows = {}
    probe = as_input(data.test_images[:1]).numpy()
    for name, path in exported.items():
        session = onnx_session(path, threads=4)
        result = evaluate(lambda x, s=session: run_onnx(s, x.numpy()),
                          data.test_images, data.test_labels)
        rows[name] = {
            **result,
            "file_mb": round(path.stat().st_size / 1e6, 2),
            "cpu_ms_p50": measure(lambda s=session: run_onnx(s, probe),
                                  runs=latency_runs)["p50_ms"],
        }

    limit = original["eer"] + tolerance
    acceptable = [name for name in rows if rows[name]["eer"] <= limit]
    report = {"original_eer": original["eer"], "steps": steps, "variants": rows,
              "parameters": count_parameters(model), "onnx_parity": difference}
    if not acceptable:
        report.update(chosen=None, message="No variant kept the error rate within "
                      f"{tolerance * 100:g} points of {original['eer']:.2%}; nothing was "
                      "registered.")
        return report
    chosen = min(acceptable, key=lambda name: rows[name]["file_mb"])
    path = exported[chosen]
    add_metadata(path, {"threshold": rows[chosen]["threshold"], "image_size": size,
                        "synthetic": data.synthetic, "steps": ", ".join(steps) or "none"})
    version = registry.register(
        REGISTRY_NAME, path,
        {"eer": rows[chosen]["eer"], "tar@far=1e-3": rows[chosen]["tar@far=1e-3"],
         "file_mb": rows[chosen]["file_mb"], "cpu_ms_p50": rows[chosen]["cpu_ms_p50"]},
        {"variant": chosen, "steps": steps, "source": str(Path(checkpoint).name)},
        data=data.description,
    )
    # Equal accuracy in a smaller file is worth having, so allow up to the tolerance.
    promoted, message = offer(registry, version, rows[chosen]["eer"], data,
                              min_gain=-(tolerance + 1e-9))  # a loss of exactly that is fine
    report.update(chosen=chosen, version=version, promoted=promoted, message=message)
    return report
