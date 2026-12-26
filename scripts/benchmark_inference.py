"""Inference optimisation: runtimes, INT8, pruning and distillation, each with its accuracy.

Latency is p50 / p95 on this machine; accuracy is the verification equal error rate on
unseen synthetic identities, the same test set as train_recognition.py.

    python scripts/benchmark_inference.py     # after train_recognition.py
"""
from __future__ import annotations

import copy
import gzip
import io

import common  # noqa: I001
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from smart_attendance import zoo
from smart_attendance.config import Settings
from smart_attendance.mlops.evaluate import verification_report
from smart_attendance.models.backbones import BasicBlock, ResNet, build_backbone, count_parameters
from smart_attendance.models.heads import MarginHead, RecognitionNet
from smart_attendance.optimize.benchmark import measure
from smart_attendance.optimize.compress import Distiller, global_prune
from smart_attendance.optimize.export import export_onnx, onnx_session, parity, run_onnx
from smart_attendance.optimize.quantize import quantize_dynamic_int8, quantize_static_int8
from smart_attendance.training.engine import TrainConfig, Trainer
from smart_attendance.training.recognizer import Augmented


def error_rate(call, images: torch.Tensor, labels: torch.Tensor, batch: int = 250) -> float:
    with torch.inference_mode():
        embeddings = np.concatenate(
            [np.asarray(call(images[i : i + batch])) for i in range(0, len(images), batch)])
    return round(verification_report(embeddings, labels.numpy())["eer"], 4)


def compressed_kb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return round(len(gzip.compress(buffer.getvalue(), 6)) / 1024, 1)


def torch_speed(model, device: str, batch: int, runs: int, threads: int = 4) -> dict:
    torch.set_num_threads(threads)
    model = copy.deepcopy(model).to(device).eval()
    example = torch.randn(batch, 3, 64, 64, device=device)

    def call():
        with torch.inference_mode():
            model(example)
        if device == "mps":
            torch.mps.synchronize()  # wait for the GPU, or only the queueing is timed

    result = measure(call, runs=runs, batch=batch)
    torch.set_num_threads(4)
    return result


def onnx_speed(path, batch: int, runs: int, threads: int = 4, providers=None) -> dict:
    session = onnx_session(path, providers=providers, threads=threads)
    example = np.random.default_rng(0).uniform(-1, 1, (batch, 3, 64, 64)).astype(np.float32)
    return measure(lambda: run_onnx(session, example), runs=runs, batch=batch)


def runtimes(experiment, model, test, train_images, runs: int) -> None:
    directory = experiment.artifacts
    fp32 = export_onnx(model, torch.randn(2, 3, 64, 64), directory / "resnet_nano.onnx")
    calibration = [train_images[i : i + 16].numpy() for i in range(0, 208, 16)]
    int8 = quantize_static_int8(fp32, directory / "resnet_nano_int8.onnx", calibration)
    rows = {}

    def add(name, size_path, eer, speed):
        rows[name] = {
            "file_mb": None if size_path is None else round(size_path.stat().st_size / 1e6, 2),
            "eer": eer,
            "batch_1": speed(1),
            "batch_32": speed(32),
        }
        experiment.say(name, rows[name])

    cpu = copy.deepcopy(model).cpu().eval()
    add("PyTorch CPU, 1 thread", None, error_rate(cpu, *test),
        lambda b: torch_speed(model, "cpu", b, runs, threads=1))
    add("PyTorch CPU, 4 threads", None, error_rate(cpu, *test),
        lambda b: torch_speed(model, "cpu", b, runs))
    if torch.backends.mps.is_available():
        gpu = copy.deepcopy(model).to("mps").eval()
        add("PyTorch MPS (GPU)", None,
            error_rate(lambda x: gpu(x.to("mps")).cpu(), *test),
            lambda b: torch_speed(model, "mps", b, runs))
    for name, path, providers in (
        ("ONNX Runtime CPU, FP32", fp32, None),
        ("ONNX Runtime CPU, INT8 static", int8, None),
        ("ONNX Runtime CoreML, FP32", fp32,
         ["CoreMLExecutionProvider", "CPUExecutionProvider"]),
    ):
        import onnxruntime

        if providers and providers[0] not in onnxruntime.get_available_providers():
            continue
        session = onnx_session(path, providers=providers)
        add(name, path, error_rate(lambda x, s=session: run_onnx(s, x.numpy()), *test),
            lambda b, p=path, pr=providers: onnx_speed(p, b, runs, providers=pr))
    experiment.save("runtimes", {
        "model": "resnet_nano", "onnx_parity_max_abs_difference":
            parity(model, fp32, test[0][:8]), "int8_calibration_images": 208, "rows": rows,
    })

    vit_weights = experiment.artifacts.parent / "recognition" / "vit_nano.pt"
    if vit_weights.exists():
        vit = build_backbone("vit_nano")
        vit.load_state_dict(torch.load(vit_weights, weights_only=True)["model"])
        vit_fp32 = export_onnx(vit, torch.randn(2, 3, 64, 64), directory / "vit_nano.onnx")
        vit_int8 = quantize_dynamic_int8(vit_fp32, directory / "vit_nano_int8.onnx")
        table = {}
        for name, path in (("FP32", vit_fp32), ("INT8 dynamic", vit_int8)):
            session = onnx_session(path)
            table[name] = {
                "file_mb": round(path.stat().st_size / 1e6, 2),
                "eer": error_rate(lambda x, s=session: run_onnx(s, x.numpy()), *test),
                "batch_1": onnx_speed(path, 1, runs),
                "batch_32": onnx_speed(path, 32, runs),
            }
        experiment.say("vit dynamic int8", table)
        experiment.save("vit_dynamic_int8", table)


def pruning(experiment, model, test) -> None:
    rows = {"0%": {"eer": error_rate(copy.deepcopy(model).cpu().eval(), *test),
                   "gzip_kb": compressed_kb(model)}}
    for amount in (0.3, 0.5, 0.7, 0.9):
        pruned = copy.deepcopy(model).cpu()
        achieved = global_prune(pruned, amount)
        rows[f"{achieved:.0%}"] = {"eer": error_rate(pruned.eval(), *test),
                                   "gzip_kb": compressed_kb(pruned)}
    experiment.say("pruning", rows)
    experiment.save("pruning", {"model": "resnet_nano", "method": "global L1, no fine-tuning",
                                "rows_by_sparsity": rows})


def distillation(experiment, teacher, train, test, epochs: int) -> None:
    classes = int(train[1].max()) + 1

    def student():
        torch.manual_seed(experiment.args.seed)
        return ResNet(BasicBlock, (1, 1, 1, 1), widths=(8, 16, 32, 64), small_input=True)

    rows = {}
    for name in ("trained on labels only", "distilled from resnet_nano"):
        network = student()
        head = MarginHead(128, classes, "arcface")
        wrapped = (RecognitionNet(network, head) if name.startswith("trained")
                   else Distiller(network, copy.deepcopy(teacher), head))
        config = TrainConfig(epochs=epochs, batch_size=min(128, len(train[1])), lr=3e-3,
                             seed=experiment.args.seed)
        Trainer(Augmented(wrapped), TensorDataset(*train), config, experiment.device).fit()
        network = network.cpu().eval()
        rows[name] = {"eer": error_rate(network, *test),
                      "parameters": count_parameters(network),
                      "cpu_ms_p50": torch_speed(network, "cpu", 1, 60)["p50_ms"]}
        experiment.say(name, rows[name])
    rows["teacher (resnet_nano)"] = {
        "eer": error_rate(copy.deepcopy(teacher).cpu().eval(), *test),
        "parameters": count_parameters(teacher),
        "cpu_ms_p50": torch_speed(teacher, "cpu", 1, 60)["p50_ms"],
    }
    experiment.save("distillation", {"student_epochs": epochs, "rows": rows})


def product_models(experiment, runs: int) -> None:
    """Latency only, for the two published models the app actually runs."""
    settings = Settings(data_dir=common.REPO / "data")
    detector_path = settings.model_dir / zoo.YUNET.filename
    embedder_path = settings.model_dir / zoo.SFACE.filename
    if not detector_path.exists() or not embedder_path.exists():
        experiment.say("skipping product models: run `python app.py download-models`")
        return
    import cv2
    import onnxruntime

    from smart_attendance.vision.detector import YuNetDetector

    rng = np.random.default_rng(0)
    cv2.setNumThreads(4)
    rows = {}
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    detector = YuNetDetector(detector_path)
    rows["YuNet detector, OpenCV CPU, 640x480"] = measure(lambda: detector.detect(frame), runs)
    crop = rng.integers(0, 255, (112, 112, 3), dtype=np.uint8)
    recogniser = cv2.FaceRecognizerSF.create(str(embedder_path), "")
    rows["SFace embedder, OpenCV CPU"] = measure(lambda: recogniser.feature(crop), runs)
    blob = cv2.dnn.blobFromImage(crop, swapRB=True)
    for label, providers in (("ONNX Runtime CPU", ["CPUExecutionProvider"]),
                             ("ONNX Runtime CoreML",
                              ["CoreMLExecutionProvider", "CPUExecutionProvider"])):
        if providers[0] not in onnxruntime.get_available_providers():
            continue
        try:
            session = onnx_session(embedder_path, providers=providers, threads=4)
            rows[f"SFace embedder, {label}"] = measure(lambda s=session: run_onnx(s, blob), runs)
        except Exception as error:  # an execution provider may not support a graph
            rows[f"SFace embedder, {label}"] = {"error": str(error).splitlines()[0][:200]}
    experiment.say("product models", rows)
    experiment.save("product_models", rows)


def main() -> None:
    args = common.arguments(__doc__.splitlines()[0]).parse_args()
    args.device = args.device if args.device != "auto" else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    experiment = common.Experiment("inference", args)
    weights = experiment.artifacts.parent / "recognition" / "resnet_nano.pt"
    if not weights.exists():
        raise SystemExit(f"Run scripts/train_recognition.py first; {weights} is missing.")
    model = build_backbone("resnet_nano")
    model.load_state_dict(torch.load(weights, weights_only=True)["model"])
    model.eval()

    quick = args.quick
    runs = 5 if quick else 100
    train = common.faces(16 if quick else 400, 6 if quick else 24, seed=args.seed)[:2]
    test = common.faces(8 if quick else 100, 4 if quick else 10, seed=args.seed + 1,
                        first_identity=100_000)[:2]
    shuffled = train[0][torch.randperm(len(train[0]),
                                       generator=torch.Generator().manual_seed(0))]
    runtimes(experiment, model, test, shuffled if len(shuffled) >= 208 else
             F.pad(shuffled, (0, 0, 0, 0, 0, 0, 0, 208 - len(shuffled))), runs)
    pruning(experiment, model, test)
    distillation(experiment, model, train, test, 1 if quick else 15)
    product_models(experiment, runs)


if __name__ == "__main__":
    main()
