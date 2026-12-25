"""Measure the features the app builds from the lab's models.

    python scripts/evaluate_app_features.py                 # everything
    python scripts/evaluate_app_features.py --only audit    # or gate, forecast, pipeline

All data is drawn or simulated, so these compare methods; they are not accuracy figures
for real people.
"""
from __future__ import annotations

import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import common  # noqa: I001
import numpy as np
import torch

from smart_attendance.datasets.synthetic_attendance import simulate_attendance
from smart_attendance.datasets.synthetic_faces import make_faces, to_tensor
from smart_attendance.generative import anomaly
from smart_attendance.insights import audit, forecast
from smart_attendance.mlops.evaluate import auc
from smart_attendance.mlops.registry import ModelRegistry
from smart_attendance.optimize import deploy
from smart_attendance.training import recognizer


# ------------------------------------------------------------------------------- audit
def lab_embeddings(experiment):
    """Galleries made from a face model's real outputs instead of the simulator's."""
    weights = experiment.artifacts.parent / "recognition" / "resnet_nano.pt"
    if not weights.exists():
        return None
    try:
        model, _ = deploy.load_checkpoint(weights)
    except ValueError:
        experiment.say(f"{weights.name} is from an older version; rerun train_recognition.py")
        return None
    images = make_faces(300, 6, 64, seed=11, first_identity=300_000)[0]
    with torch.inference_mode():
        vectors = common.in_batches(model, to_tensor(images), "cpu").numpy()
    vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).reshape(300, 6, -1)

    def source(rng):
        chosen = rng.choice(300, int(rng.integers(8, 30)), replace=False)
        counts = rng.integers(2, 7, len(chosen))
        gallery = np.concatenate([vectors[p, :c] for p, c in zip(chosen, counts)]).copy()
        truth = np.repeat(np.arange(len(chosen)), counts)
        owners = truth.copy()
        extra = len(chosen)
        for person in rng.permutation(len(chosen))[: int(rng.integers(0, 3))]:
            members = np.flatnonzero(owners == person)
            if len(members) >= 4:
                owners[members[len(members) // 2 :]] = extra
                extra += 1
        for _ in range(int(rng.integers(0, 3))):
            victim, donor = int(rng.integers(len(owners))), int(rng.integers(len(chosen)))
            if donor != truth[victim]:
                gallery[victim] = vectors[chosen[donor], 5]
                truth[victim] = donor
        similarity = gallery @ gallery.T
        threshold = np.quantile(similarity[truth[:, None] != truth[None, :]], 0.995)
        return gallery, owners, truth, float(threshold + rng.uniform(-0.03, 0.06))

    return source


def measure_audit(experiment) -> None:
    quick = experiment.args.quick
    galleries = 10 if quick else 500
    source = lab_embeddings(experiment)
    result = {}
    for method in audit.KINDS:
        model = None
        if method != "threshold":
            model = audit.train_link_predictor(method, steps=20 if quick else 2000,
                                               seed=experiment.args.seed)
        row = {"simulated": audit.evaluate_audit(model, galleries),
               "simulated, noisier": audit.evaluate_audit(model, galleries, noise=(0.8, 1.6))}
        if source:
            row["a face model's embeddings"] = audit.evaluate_audit(model, galleries,
                                                                    source=source)
        result[method] = row
        experiment.say(method, {k: (v["duplicates"]["f1"], v["suspects"]["f1"])
                                for k, v in row.items()})
    experiment.save("audit", {"galleries_per_test": galleries, "methods": result})


# ------------------------------------------------------------------------ quality gate
def measure_gate(experiment) -> None:
    quick = experiment.args.quick
    good = to_tensor(make_faces(40 if quick else 600, 16, anomaly.SIZE, 0)[0])
    test = to_tensor(make_faces(10 if quick else 100, 4, anomaly.SIZE, 1,
                                first_identity=100_000)[0])
    bad = anomaly.corruptions(test)

    def separation(measure):
        clean = measure(test)
        return {name: round(auc(np.r_[measure(images), clean],
                                np.r_[np.ones(len(images)), np.zeros(len(clean))]), 3)
                for name, images in bad.items()}

    result = {"classic sharpness check": {"auroc": separation(anomaly.sharpness_score)}}
    for kind in anomaly.KINDS:
        start = time.perf_counter()
        model = anomaly.QualityModel.train(kind, good, True, steps=5 if quick else 1500,
                                           device=experiment.device, seed=experiment.args.seed)
        seconds = time.perf_counter() - start
        model.score(test[:1])  # warm up
        timings = []
        for image in test[:30]:
            start = time.perf_counter()
            model.score(image[None])
            timings.append(time.perf_counter() - start)
        result[kind] = {
            "auroc": separation(model.score),
            "auroc_if_only_high_is_bad": separation(model.raw),
            "caught": {name: round(float((model.score(images) > model.threshold).mean()), 3)
                       for name, images in bad.items()},
            "good_faces_turned_away": round(float((model.score(test) > model.threshold).mean()),
                                            3),
            "cpu_ms_per_face": round(float(np.median(timings)) * 1000, 2),
            "train_seconds": round(seconds),
        }
        experiment.say(kind, result[kind]["auroc"])
    experiment.save("quality_gate", {"train_faces": len(good), "test_faces": len(test),
                                     "models": result})


# ---------------------------------------------------------------------------- forecast
def school(seed: int, students: int, days: int):
    """Simulated records in the shape the database returns them."""
    history = simulate_attendance(students=students, days=days, seed=seed)
    rng = np.random.default_rng(seed)
    day, dates = date(2026, 1, 5), []
    while len(dates) < days:
        dates.append(day)
        day = forecast.next_school_day(day)
    people = [{"name": f"S{i:03d}", "created_at": dates[0].isoformat()} for i in range(students)]
    rows = []
    for column, when in enumerate(dates):
        for student in np.flatnonzero(history.present[:, column]):
            arrived = datetime(when.year, when.month, when.day, 8) + timedelta(
                minutes=int(history.group[student]) * 2, seconds=int(rng.integers(90)))
            rows.append({"name": f"S{student:03d}", "attendance_date": when.isoformat(),
                         "attended_at": arrived.isoformat()})
    return people, rows, forecast.next_school_day(dates[-1])


def measure_forecast(experiment) -> None:
    quick = experiment.args.quick
    scores: dict[str, list[float]] = {}
    chosen = []
    for seed in range(1 if quick else 5):
        report = forecast.forecast(*school(seed, 24 if quick else 120, 50 if quick else 150),
                                   seed=experiment.args.seed, steps=5 if quick else 150)
        chosen.append(report["method"])
        for method, row in report["comparison"].items():
            scores.setdefault(method, []).append(row["log_loss"])
        experiment.say("school", seed, report["comparison"])
    experiment.save("absence_forecast", {
        "schools": len(chosen), "chosen_each_time": chosen,
        "log_loss": {m: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
                     for m, v in scores.items()},
    })


# ---------------------------------------------------------------------------- pipeline
def measure_pipeline(experiment) -> None:
    """finetune, then optimize with and without distillation, as the commands do it."""
    quick = experiment.args.quick
    config = recognizer.RecognizerConfig(epochs=1 if quick else 15, seed=experiment.args.seed)
    data = recognizer.synthetic_data(config, *((40, 8, 10) if quick else (400, 24, 100)))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        registry = ModelRegistry(root / "registry")
        start = time.perf_counter()
        trained = recognizer.finetune(data, config, root / "model.pt", registry)
        seconds = time.perf_counter() - start
        rows = {"trained (PyTorch)": {"eer": trained["eer"], "file_mb": round(
            (root / "model.pt").stat().st_size / 1e6, 2), "decision": trained["message"]}}
        for label, options in (("export", {}), ("distil, then export", {"distill": True})):
            report = deploy.optimize(root / "model.pt", data, root / label.split(",")[0],
                                     registry, distill_epochs=1 if quick else 15,
                                     latency_runs=5 if quick else 100, **options)
            for name, row in report["variants"].items():
                rows[f"{label}: {name}"] = {
                    "eer": row["eer"], "file_mb": row["file_mb"], "cpu_ms_p50": row["cpu_ms_p50"],
                    "decision": report["message"] if name == report["chosen"] else None,
                }
            if not report["chosen"]:
                rows[f"{label}: {name}"]["decision"] = report["message"]
            experiment.say(label, report["variants"], report["message"])
    experiment.save("pipeline", {"data": data.description, "train_seconds": round(seconds),
                                 "rows": rows})


SECTIONS = {"audit": measure_audit, "gate": measure_gate, "forecast": measure_forecast,
            "pipeline": measure_pipeline}


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--only", choices=tuple(SECTIONS))
    args = parser.parse_args()
    experiment = common.Experiment("app_features", args)
    for name, run in SECTIONS.items():
        if args.only in (None, name):
            run(experiment)


if __name__ == "__main__":
    main()
