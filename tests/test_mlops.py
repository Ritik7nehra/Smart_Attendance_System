import json
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from smart_attendance.datasets.synthetic_attendance import (
    FEATURES,
    co_attendance_edges,
    day_features,
    graph_batch,
    sequence_batch,
    simulate_attendance,
)
from smart_attendance.datasets.synthetic_faces import (
    ATTRIBUTE_NAMES,
    attribute_vector,
    caption,
    make_faces,
)
from smart_attendance.mlops.drift import ks_test, population_stability_index, score_drift
from smart_attendance.mlops.evaluate import (
    auc,
    equal_error_rate,
    tar_at_far,
    verification_report,
)
from smart_attendance.mlops.registry import ModelRegistry
from smart_attendance.mlops.tracking import Run


def test_metrics_on_known_cases():
    labels = [1, 1, 0, 0]
    assert auc([4, 3, 2, 1], labels) == 1.0
    assert auc([1, 2, 3, 4], labels) == 0.0
    assert auc([1, 1, 1, 1], labels) == 0.5
    assert equal_error_rate([4, 3, 2, 1], labels) == 0.0
    assert tar_at_far([4, 2, 3, 1], labels, 0.0) == 0.5
    with pytest.raises(ValueError):
        auc([1, 2], [1, 1])


def test_verification_report_on_clean_clusters():
    rng = np.random.default_rng(0)
    centres = np.eye(4) * 10
    embeddings = np.repeat(centres, 5, axis=0) + rng.normal(0, 0.1, (20, 4))
    report = verification_report(embeddings, np.repeat(range(4), 5))
    assert report["auc"] == 1.0 and report["tar@far=1e-3"] == 1.0
    assert report["genuine_pairs"] == 40 and report["pairs"] == 190


def test_registry_gate_and_checksum(tmp_path):
    registry = ModelRegistry(tmp_path / "registry")
    model = tmp_path / "m.bin"
    model.write_bytes(b"one")
    first = registry.register("face", model, {"eer": 0.10}, data="set-a")
    assert registry.promote("face", first, "eer", higher_is_better=False)[0]
    model.write_bytes(b"two")
    worse = registry.register("face", model, {"eer": 0.20}, data="set-a")
    assert not registry.promote("face", worse, "eer", higher_is_better=False)[0]
    other = registry.register("face", model, {"eer": 0.01}, data="set-b")
    assert "different data" in registry.promote("face", other, "eer", False)[1]
    better = registry.register("face", model, {"eer": 0.05}, data="set-a")
    assert registry.promote("face", better, "eer", higher_is_better=False)[0]
    assert registry.production("face")["version"] == better
    assert [v["stage"] for v in registry.versions("face")][0] == "archived"
    assert "| eer | 0.05 |" in registry.model_card("face", better)
    registry.path("face").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="checksum"):
        registry.path("face")
    with pytest.raises(ValueError):
        registry.register("../escape", model, {})


def test_drift_statistics():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.6, 0.05, 500), rng.normal(0.6, 0.05, 500)
    shifted = rng.normal(0.5, 0.05, 500)
    assert population_stability_index(a, b) < 0.1 < 0.25 < population_stability_index(a, shifted)
    assert ks_test(a, b)[1] > 0.01 > ks_test(a, shifted)[1]


def test_drift_over_the_attendance_log(db):
    rng = np.random.default_rng(0)
    today = date(2026, 6, 30)
    ids = [db.enroll(f"P{i}", "sface", [(np.ones(3), 1.0)]) for i in range(10)]
    for back in range(37):
        when = datetime.combine(today - timedelta(days=back), datetime.min.time())
        mean = 0.45 if back < 7 else 0.65
        for person in ids:
            db.mark_attendance(person, score=float(rng.normal(mean, 0.03)), when=when)
    assert score_drift(db, today=today)["status"] == "drifted"
    assert score_drift(db, today=date(2025, 1, 1))["status"] == "not enough data"


def test_run_writes_parameters_and_metrics(tmp_path):
    with Run("demo", {"lr": 0.1}, root=tmp_path) as run:
        run.log({"loss": 1.5}, step=1)
    assert json.loads((run.directory / "params.json").read_text())["lr"] == 0.1
    assert json.loads((run.directory / "metrics.jsonl").read_text())["loss"] == 1.5


# ---------------------------------------------------------------- synthetic data
def test_faces_are_reproducible_and_identities_disjoint():
    a, labels, attributes = make_faces(3, 2, 32, seed=1)
    b, _, _ = make_faces(3, 2, 32, seed=1)
    other, _, _ = make_faces(3, 2, 32, seed=1, first_identity=100)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (6, 32, 32, 3) and labels.tolist() == [0, 0, 1, 1, 2, 2]
    assert not np.array_equal(a, other)
    assert attribute_vector(attributes[0]).shape == (len(ATTRIBUTE_NAMES),)
    assert attributes[0]["hair"] in caption(attributes[0])


def test_attendance_features_never_use_the_future():
    history = simulate_attendance(students=24, days=60, seed=1)
    before = day_features(history, 40)
    history.present[:, 40:] = 0
    np.testing.assert_array_equal(day_features(history, 40), before)
    x, y = graph_batch(history, range(30, 35))
    assert x.shape == (5, 24, FEATURES) and y.shape == (5, 24)
    xs, ys = sequence_batch(history, range(30, 32), window=30)
    assert xs.shape == (48, 30, 11) and ys.shape == (48,)
    assert history.edge_index.max() < 24


def test_co_attendance_graph():
    rows = [
        {"name": name, "attendance_date": day, "attended_at": f"{day}T08:{minute}:00"}
        for day in ("2026-01-05", "2026-01-06", "2026-01-07")
        for name, minute in (("a", "00"), ("b", "01"), ("c", "30"))
    ]
    names, edges = co_attendance_edges(rows)
    assert names == ["a", "b", "c"]
    assert sorted(zip(*edges.tolist())) == [(0, 1), (1, 0)]
