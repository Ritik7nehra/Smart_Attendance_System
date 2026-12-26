"""The lab's models as the app uses them: retraining, export, audit, forecast, gate, search."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from smart_attendance import cli, factory
from smart_attendance.agent.assistant import answer
from smart_attendance.agent.tools import AttendanceTools
from smart_attendance.datasets.synthetic_faces import make_faces, to_tensor
from smart_attendance.generative import anomaly
from smart_attendance.insights import audit, forecast, search
from smart_attendance.insights.service import run_audit, run_forecast
from smart_attendance.mlops.registry import ModelRegistry
from smart_attendance.optimize import deploy
from smart_attendance.serving.api import create_app
from smart_attendance.training import recognizer
from smart_attendance.vision.detector import Face
from smart_attendance.vision.embedders import OnnxEmbedder, TorchEmbedder
from smart_attendance.vision.enrollment import EnrollmentSession
from smart_attendance.vision.pipeline import AttendancePipeline, load_gallery

from .conftest import FRONTAL, FakeDetector, FakeEmbedder, enroll, photo


# ------------------------------------------------------------------ retrain and export
@pytest.fixture(scope="module")
def tiny():
    config = recognizer.RecognizerConfig(epochs=1, batch_size=32)
    return config, recognizer.synthetic_data(config, identities=16, per_identity=8,
                                             test_identities=8)


def test_finetune_export_and_run_in_the_app(tmp_path, tiny, settings, monkeypatch):
    config, data = tiny
    monkeypatch.setattr(recognizer, "MAX_USABLE_EER", 1.0)  # two seconds of training is weak
    registry = ModelRegistry(settings.registry_dir)
    trained = recognizer.finetune(data, config, tmp_path / "model.pt", registry)
    assert trained["promoted"] and trained["version"] == 1

    assert deploy.default_checkpoint(registry) == registry.path("embedder", 1)
    report = deploy.optimize(tmp_path / "model.pt", data, tmp_path / "out", registry,
                             latency_runs=3, tolerance=0.05)
    assert report["onnx_parity"] < 1e-3
    assert report["variants"]["onnx-int8"]["file_mb"] < report["variants"]["onnx-fp32"]["file_mb"]
    assert report["chosen"] and report["promoted"], report["message"]

    face = Face((0, 0, 100, 100), FRONTAL.copy(), 0.99)
    frame = photo("asha")
    original = TorchEmbedder(tmp_path / "model.pt")
    live = factory.make_embedder(settings, "registry")  # the INT8 file, now in production
    assert isinstance(live, OnnxEmbedder) and live.name != original.name
    assert float(live.embed(frame, face) @ original.embed(frame, face)) > 0.95
    assert live.default_threshold == pytest.approx(
        report["variants"][report["chosen"]]["threshold"])


def test_a_model_exactly_at_the_allowed_loss_is_promoted(tmp_path, tiny, settings, monkeypatch):
    config, data = tiny
    monkeypatch.setattr(recognizer, "MAX_USABLE_EER", 1.0)
    registry = ModelRegistry(settings.registry_dir)
    recognizer.finetune(data, config, tmp_path / "model.pt", registry)
    current = registry.production("embedder")["metrics"]["eer"]
    errors = iter([current, current + 0.001, current + 0.01])  # original, fp32, int8
    monkeypatch.setattr(deploy, "evaluate", lambda *_: {
        "eer": next(errors), "tar@far=1e-3": 0.5, "threshold": 0.5})
    report = deploy.optimize(tmp_path / "model.pt", data, tmp_path / "out", registry,
                             latency_runs=1)
    assert report["chosen"] == "onnx-fp32" and report["promoted"], report["message"]


def test_a_weak_model_is_recorded_but_not_promoted(tmp_path, tiny, settings):
    config, data = tiny
    registry = ModelRegistry(settings.registry_dir)
    report = recognizer.finetune(data, config, tmp_path / "model.pt", registry)
    assert report["eer"] > recognizer.MAX_USABLE_EER and not report["promoted"]
    assert registry.versions("embedder") and registry.production("embedder") is None


def test_production_is_remeasured_when_the_data_changes(tmp_path, tiny, settings, monkeypatch):
    config, data = tiny
    monkeypatch.setattr(recognizer, "MAX_USABLE_EER", 1.0)
    registry = ModelRegistry(settings.registry_dir)
    recognizer.finetune(data, config, tmp_path / "model.pt", registry)
    other = recognizer.synthetic_data(recognizer.RecognizerConfig(seed=5), 16, 4, 8)
    assert recognizer.production_eer(registry, data) is None  # same data: stored score
    assert 0 <= recognizer.production_eer(registry, other) <= 1


def test_data_parallel_finetune_matches_the_shape_of_one_process(tiny):
    config, data = tiny
    two = recognizer.RecognizerConfig(epochs=1, batch_size=32, processes=2)
    backbone, loss = recognizer.train_backbone(data, two)
    assert np.isfinite(loss)
    with torch.inference_mode():
        assert backbone(torch.zeros(2, 3, 64, 64)).shape == (2, 128)


def test_folder_data_holds_out_whole_people(tmp_path):
    import cv2

    for person in range(8):
        folder = tmp_path / f"p{person}"
        folder.mkdir()
        for shot in range(3):
            cv2.imwrite(str(folder / f"{shot}.png"), photo("asha", seed=person * 10 + shot))
    data = recognizer.folder_data(tmp_path, FakeDetector(),
                                  recognizer.RecognizerConfig())
    assert len(np.unique(data.test_labels)) == 2 and data.train_labels.max() == 5
    assert data.test_images_112.shape[1:] == (112, 112, 3) and not data.synthetic


# ----------------------------------------------------------------------------- audit
def _gallery(seed: int = 0, people: int = 6, samples: int = 4):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(people, 64))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    vectors = np.repeat(centres, samples, axis=0) + 0.04 * rng.normal(size=(people * samples, 64))
    return vectors.astype(np.float32), np.repeat(np.arange(people), samples)


@pytest.fixture(scope="module")
def sage():
    return audit.train_link_predictor("sage", steps=300)


@pytest.mark.parametrize("use_network", [False, True])
def test_audit_finds_a_double_enrolment_and_a_borrowed_face(use_network, sage):
    vectors, owners = _gallery()
    owners[[2, 3]] = 99          # half of person 0 enrolled again under another name
    vectors[4] = vectors[9]      # person 2's face among person 1's samples
    found = audit.find_problems(vectors, owners, 0.5, sage if use_network else None)
    assert [(a, b) for a, b, _, _ in found["duplicates"]] == [(0, 99)]
    assert [(i, other) for i, other, _ in found["suspects"]] == [(4, 2)]


@pytest.mark.parametrize("kind", ["mlp", "gcn", "gat"])
def test_every_audit_network_trains(kind):
    model = audit.train_link_predictor(kind, steps=30)
    vectors, owners = _gallery()
    assert set(audit.find_problems(vectors, owners, 0.5, model)) == {"duplicates", "suspects"}


def test_audit_reports_names_and_caches_the_network(db, settings):
    enroll(db, "asha")
    enroll(db, "bilal")
    enroll(db, "asha", name="Impostor")
    report = run_audit(settings, "sage")
    assert [d["names"] for d in report["duplicates"]] == [["Asha", "Impostor"]]
    assert audit.load_or_train("sage", settings.model_dir) is not None
    assert list(settings.model_dir.glob("audit_sage_*.pt"))
    with pytest.raises(ValueError, match="Unknown audit method"):
        run_audit(settings, "magic")


def test_audit_of_an_empty_database(db, settings):
    assert run_audit(settings)["samples"] == 0


# -------------------------------------------------------------------------- forecast
def _history(db, people: int, days: int) -> None:
    """Person 0 is nearly always away, the rest nearly always present."""
    rng = np.random.default_rng(0)
    vector = [(np.array([1.0, 0, 0], np.float32), 1.0)]
    ids = [db.enroll(f"Person {i:02d}", "sface", vector) for i in range(people)]
    with db.connect() as conn:
        conn.execute("UPDATE people SET created_at = '2026-01-01T00:00:00'")
    day = date(2026, 1, 5)
    for _ in range(days):
        for i, person in enumerate(ids):
            if rng.random() < (0.1 if i == 0 else 0.93):
                db.mark_attendance(person, when=datetime(day.year, day.month, day.day, 8,
                                                         (i // 4) * 5))
        day = forecast.next_school_day(day)


def test_forecast_uses_recent_rates_when_history_is_short(db, settings):
    _history(db, 5, 12)
    report = run_forecast(settings, "2026-03-02")
    assert report["method"] == "rate" and "note" in report
    assert report["people"][0]["name"] == "Person 00" and report["people"][0]["risk"] > 0.6


def test_forecast_compares_graph_networks_with_enough_history(db, settings):
    _history(db, 24, 55)
    report = run_forecast(settings, "2026-05-04")
    assert set(report["comparison"]) == set(forecast.METHODS)
    assert report["method"] == min(report["comparison"],
                                   key=lambda m: report["comparison"][m]["log_loss"])
    assert report["friend_links"] > 0
    assert report["people"][0]["name"] == "Person 00"


def test_forecast_ignores_the_target_day_and_later(db, settings):
    _history(db, 5, 12)
    everything = run_forecast(settings, "2026-03-02")
    early = run_forecast(settings, "2026-01-12")
    assert early["history_days"] == 5 < everything["history_days"]
    assert run_forecast(settings, "2026-01-05")["people"] == []  # nothing before it


# ------------------------------------------------------------------ generative gate
FACES = to_tensor(make_faces(8, 4, 32, 0)[0])


@pytest.mark.parametrize("kind", anomaly.KINDS)
def test_quality_model_trains_saves_and_scores(kind, tmp_path):
    model = anomaly.QualityModel.train(kind, FACES, synthetic=True, steps=1)
    model.save(tmp_path / "gate.pt")
    again = anomaly.QualityModel.load(tmp_path / "gate.pt")
    assert np.allclose(model.score(FACES[:3]), again.score(FACES[:3]), atol=1e-5)
    # a picture's score must not depend on what else is in the batch
    assert np.allclose(again.score(FACES[:3])[:1], again.score(FACES[:1]), atol=1e-4)
    assert np.isfinite(again.threshold)


def test_unusually_low_measurements_are_flagged_too():
    model = anomaly.QualityModel("vae", {}, synthetic=True, centre=1.0, spread=0.1)
    assert model.distance(np.array([1.0, 1.5, 0.5])).tolist() == pytest.approx([0, 5, 5])


def test_a_gate_trained_on_drawings_is_refused(tmp_path):
    anomaly.QualityModel.train("vae", FACES, synthetic=True, steps=1).save(
        anomaly.model_path(tmp_path, "vae"))
    with pytest.raises(RuntimeError, match="drawn faces"):
        anomaly.load_gate(tmp_path, "vae")
    with pytest.raises(RuntimeError, match="No gan quality model"):
        anomaly.load_gate(tmp_path, "gan")
    with pytest.raises(ValueError, match="Unknown quality gate"):
        anomaly.load_gate(tmp_path, "magic")
    assert anomaly.load_gate(tmp_path, "") is None


class Blocked:
    """A gate that rejects the given frames."""

    def __init__(self, reject=lambda image: True):
        self.reject = reject

    def unusual(self, image, face):
        return self.reject(image)


def test_enrolment_refuses_what_the_gate_rejects(db):
    session = EnrollmentSession(db, FakeDetector(), FakeEmbedder(), "Asha", gate=Blocked())
    accepted, message = session.add(photo("asha"))
    assert not accepted and "quality model" in message and not session.samples


def test_unclear_frames_do_not_count_towards_attendance(db):
    enroll(db, "asha")
    embedder = FakeEmbedder()
    blocked = Blocked()
    pipeline = AttendancePipeline(db, FakeDetector(), embedder,
                                  load_gallery(db, embedder, 0.8, 0.0), gate=blocked)
    assert [pipeline.process(photo("asha", i))[0].status for i in range(4)] == ["unclear"] * 4
    assert db.attendance() == []
    blocked.reject = lambda image: False
    statuses = [pipeline.process(photo("asha", i))[0].status for i in range(3)]
    assert statuses[-1] == "marked"


def test_turned_heads_are_not_judged_by_the_gate(db):
    enroll(db, "asha")
    detector = FakeDetector()
    detector.landmarks[2, 0] += 25  # nose well to one side
    embedder = FakeEmbedder()
    pipeline = AttendancePipeline(db, detector, embedder,
                                  load_gallery(db, embedder, 0.8, 0.0), gate=Blocked())
    assert pipeline.process(photo("asha"))[0].status != "unclear"


# ---------------------------------------------------------------------------- search
@pytest.fixture(scope="module")
def search_model():
    images, captions = search.synthetic_pairs(12, 4)
    return search.PhotoSearch.train(images, captions, synthetic=True, epochs=1)


def test_photo_search_ranks_every_picture(search_model, tmp_path):
    search_model.save(tmp_path / "m.pt")
    model = search.PhotoSearch.load(tmp_path / "m.pt")
    pictures = [photo("asha"), photo("bilal"), photo("chen")]
    ranked = model.rank("a face with glasses", pictures)
    assert sorted(i for i, _ in ranked) == [0, 1, 2]
    assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)
    with pytest.raises(ValueError, match="Describe"):
        model.rank("   ", pictures)


def test_a_real_photo_search_model_looks_only_at_single_faces(search_model):
    model = search.PhotoSearch(search_model.model, search_model.tokenizer, synthetic=False)
    ranked = model.rank("glasses", [photo(None), photo("asha")], FakeDetector())
    assert [i for i, _ in ranked] == [1]
    with pytest.raises(ValueError, match="detector"):
        model.rank("glasses", [photo("asha")])


def test_captions_outside_the_folder_are_ignored(tmp_path):
    import cv2

    root = tmp_path / "photos"
    root.mkdir()
    cv2.imwrite(str(root / "a.png"), photo("asha"))
    cv2.imwrite(str(tmp_path / "outside.png"), photo("asha"))
    (root / "captions.tsv").write_text("a.png\tRed Hair\n../outside.png\tsecret\nbad line\n")
    images, captions = search.captioned_folder(root, FakeDetector())
    assert len(images) == 1 and captions == ["red hair"]


# ------------------------------------------------------------------- API, agent, CLI
def _client(settings) -> TestClient:
    app = create_app(settings, detector=FakeDetector(), embedder=FakeEmbedder())
    return TestClient(app, base_url="http://localhost", client=("127.0.0.1", 5000),
                      headers={"X-Requested-With": "test"})


def _png(person: str) -> bytes:
    import cv2

    return cv2.imencode(".png", photo(person))[1].tobytes()


def test_api_audit_forecast_models_and_search(db, settings, search_model):
    client = _client(settings)
    missing = client.post("/api/search", data={"query": "glasses"},
                          files=[("images", ("a.png", _png("asha"), "image/png"))])
    assert missing.status_code == 503 and "train-search" in missing.json()["detail"]

    enroll(db, "asha")
    enroll(db, "asha", name="Impostor")
    assert client.get("/api/audit").json()["duplicates"]
    assert client.get("/api/audit?method=magic").status_code == 400
    assert client.get("/api/forecast").json()["people"] == []
    assert client.get("/api/forecast?day=soon").status_code == 400
    info = client.get("/api/models").json()
    assert info["backend"] == "sface" and info["embedders"] == [] and not info["photo_search"]

    search_model.save(search.model_path(settings.model_dir))
    reply = client.post("/api/search", data={"query": "a smiling face"}, files=[
        ("images", (f"{n}.png", _png(n), "image/png")) for n in ("asha", "bilal")])
    assert reply.status_code == 200 and reply.json()["drawn_faces_only"]
    assert sorted(r["index"] for r in reply.json()["results"]) == [0, 1]


def test_new_endpoints_need_the_api_key(db, settings, monkeypatch):
    monkeypatch.setenv("SA_API_KEY", "secret")
    client = _client(settings)
    for path in ("/api/audit", "/api/forecast", "/api/models"):
        assert client.get(path).status_code == 401


def test_a_server_without_pytorch_says_what_is_missing(db, settings, monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named 'torch'", name="torch")

    monkeypatch.setattr(factory, "import_module", missing)
    client = _client(settings)
    for path in ("/api/audit", "/api/forecast"):
        reply = client.get(path)
        assert reply.status_code == 503 and "requirements-full.txt" in reply.json()["detail"]
    asked = client.post("/api/ask", json={"question": "any duplicate enrollments?"})
    assert asked.status_code == 503 and "torch" in asked.json()["detail"]
    assert client.get("/api/today").status_code == 200  # the rest still works


def test_the_assistant_reaches_the_audit_and_the_forecast(db, settings):
    enroll(db, "asha")
    enroll(db, "asha", name="Impostor")
    _history(db, 3, 6)
    audited = answer("Any duplicate enrollments?", settings)
    assert audited.tool_calls == ["enrolment_audit"] and "two names" in audited.text
    risk = answer("Who is likely to be absent tomorrow?", settings)
    assert risk.tool_calls == ["absence_risk"] and "Person 00" in risk.text


def test_tool_results_carry_a_caution(db, settings):
    enroll(db, "asha")
    tools = AttendanceTools(settings)
    assert "not proof" in tools.enrolment_audit()["caution"]
    assert "never evidence" in tools.absence_risk()["caution"]


def test_cli_demo_train_and_search(tmp_path, settings, capsys):
    assert cli.main(["demo-photos", "--out", str(tmp_path / "shots"), "--count", "6"]) == 0
    assert cli.main(["train-search", "--synthetic", "--quick", "--device", "cpu"]) == 0
    assert cli.main(["search", "red", "hair", "--photos", str(tmp_path / "shots")]) == 0
    assert "face_0" in capsys.readouterr().out
    # never write over a folder that already has something in it
    assert cli.main(["demo-photos", "--out", str(tmp_path / "shots")]) == 1


def test_cli_quality_audit_forecast_and_models(db, settings, capsys):
    assert cli.main(["train-quality", "--synthetic", "--quick", "--model", "vae",
                     "--device", "cpu"]) == 0
    assert "will refuse it" in capsys.readouterr().out
    enroll(db, "asha")
    assert cli.main(["audit", "--method", "threshold"]) == 0
    assert cli.main(["forecast"]) == 0
    assert cli.main(["models"]) == 0
    assert "No trained models" in capsys.readouterr().out
    assert cli.main(["enroll", "--name", "New", "--images", "x.png", "--consent",
                     "--quality-gate", "vae"]) == 1
    assert "drawn faces" in capsys.readouterr().err
