"""Things that must hold while data changes under a running program, and for people who
are corrected, added by hand or erased."""
import csv
import random
import sqlite3
from datetime import date, datetime, timedelta

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from smart_attendance import cli, factory
from smart_attendance.agent.assistant import ask_offline
from smart_attendance.agent.tools import AttendanceTools
from smart_attendance.db import Database, UnknownPerson
from smart_attendance.models.sequence import LSTMClassifier
from smart_attendance.serving.api import create_app
from smart_attendance.training.liveness import train_liveness
from smart_attendance.vision.enrollment import EnrollmentSession
from smart_attendance.vision.liveness import (
    FEATURE_DIM,
    SMOOTHING_FRAMES,
    LivenessChallenge,
    simulate,
)
from smart_attendance.vision.pipeline import AttendancePipeline, load_gallery

from .conftest import FakeDetector, FakeEmbedder, enroll, photo

WRITE = {"X-Requested-With": "test"}


def kiosk(db, **kwargs):
    """A camera loop that looks for database changes on every frame."""
    embedder = FakeEmbedder()
    kwargs.setdefault("refresh_seconds", 0)
    return AttendancePipeline(db, FakeDetector(), embedder,
                              load_gallery(db, embedder, 0.8, 0.05), **kwargs)


def show(pipeline, person, frames=5):
    return [pipeline.process(photo(person, seed))[0] for seed in range(frames)]


# ---------------------------------------------------------------- erasure while running
def test_erasing_someone_while_the_camera_runs_does_not_crash_it(db):
    enroll(db, "asha")
    pipeline = kiosk(db)
    pipeline.process(photo("asha", 0))
    db.delete_person("Asha")
    results = show(pipeline, "asha")
    assert {r.name for r in results} == {None} and db.attendance() == []


def test_an_erased_face_is_never_recorded_as_the_person_enrolled_next(db):
    first = enroll(db, "asha")
    pipeline = kiosk(db)
    db.delete_person("Asha")
    second = enroll(db, "chen")
    assert second != first  # an id is never handed out twice
    assert {r.name for r in show(pipeline, "asha")} == {None}
    assert db.attendance() == []
    assert show(pipeline, "chen")[-1].name == "Chen"
    assert [r["name"] for r in db.attendance()] == ["Chen"]


def test_a_stale_gallery_is_reloaded_before_anything_is_recorded(db):
    enroll(db, "asha")
    pipeline = kiosk(db, refresh_seconds=3600)  # no periodic look: only the one on recording
    pipeline.process(photo("asha", 0))
    db.delete_person("Asha")
    show(pipeline, "asha")
    assert db.attendance() == []


def test_someone_enrolled_while_the_camera_runs_is_recognised(db):
    enroll(db, "asha")
    pipeline = kiosk(db)
    pipeline.process(photo("asha", 0))
    enroll(db, "bilal")
    assert show(pipeline, "bilal")[-1].name == "Bilal"
    assert [r["name"] for r in db.attendance()] == ["Bilal"]


def test_recording_an_erased_person_is_an_error_not_a_silent_no(db):
    person = enroll(db, "asha")
    db.delete_person("Asha")
    with pytest.raises(UnknownPerson):
        db.mark_attendance(person)


# ---------------------------------------------------------------- consent
def test_no_face_data_is_stored_without_consent(db, settings, tmp_path, capsys):
    session = EnrollmentSession(db, FakeDetector(), FakeEmbedder(), "Asha")
    session.samples = [(FakeEmbedder().embed(photo("asha"), None), 1.0)]
    with pytest.raises(ValueError, match="consent"):
        session.commit()
    cv2.imwrite(str(tmp_path / "a.png"), photo("asha"))
    assert cli.main(["enroll", "--name", "Asha", "--images", str(tmp_path / "a.png")]) == 1
    assert "add-person" in capsys.readouterr().out
    assert db.people() == []


# ---------------------------------------------------------------- the manual route
def test_someone_without_face_data_can_be_marked_and_corrected(db, capsys):
    assert cli.main(["add-person", "--name", "Devi"]) == 0
    assert cli.main(["mark", "--name", "devi", "--reason", "signed the register"]) == 0
    assert cli.main(["mark", "--name", "Devi"]) == 0
    assert "already has a record" in capsys.readouterr().out
    [row] = db.attendance()
    assert (row["name"], row["source"], row["score"]) == ("Devi", "manual", None)
    assert cli.main(["list"]) == 0
    assert "marked by hand" in capsys.readouterr().out
    assert cli.main(["unmark", "--name", "Devi", "--reason", "wrong day"]) == 0
    assert db.attendance() == []
    assert cli.main(["unmark", "--name", "Devi"]) == 1
    assert [e["action"] for e in db.log_entries()] == ["unmark", "mark", "add"]
    assert "signed the register" in db.log_entries()[1]["detail"]


def test_manual_marking_refuses_the_future_strangers_and_essays(db, capsys):
    db.add_person("Devi")
    with pytest.raises(ValueError, match="not come"):
        db.mark_by_hand("Devi", datetime.now() + timedelta(days=1))
    with pytest.raises(ValueError, match="at most"):
        db.mark_by_hand("Devi", reason="x" * 201)
    assert cli.main(["mark", "--name", "Nobody"]) == 1
    assert "No person named" in capsys.readouterr().err
    assert cli.main(["mark", "--name", "Devi", "--date", "yesterday"]) == 1


def test_face_data_can_be_erased_while_keeping_the_record(db):
    enroll(db, "asha")
    db.mark_attendance(db.person_id("Asha"))
    pipeline = kiosk(db)
    assert cli.main(["remove-face", "--name", "Asha"]) == 0
    assert db.gallery("sface") == [] and db.people()[0]["consent_at"] is None
    assert len(db.attendance()) == 1
    assert {r.name for r in show(pipeline, "asha")} == {None}


def test_a_name_differing_only_in_case_is_the_same_person(db):
    enroll(db, "asha", "Jane Doe")
    with pytest.raises(ValueError, match="already enrolled"):
        enroll(db, "bilal", "jane doe")
    with pytest.raises(ValueError, match="already enrolled"):
        db.add_person("JANE  DOE")
    assert db.delete_person("jane doe") and db.people() == []


# ---------------------------------------------------------------- the audit log
def test_the_log_keeps_the_event_but_not_the_person_after_erasure(db, tmp_path):
    enroll(db, "asha")
    db.mark_by_hand("Asha", reason="Asha Rao came in late")
    db.export_csv(tmp_path / "a.csv")
    db.delete_person("Asha")
    entries = db.log_entries()
    assert [e["action"] for e in entries] == ["delete", "export", "mark", "enroll"]
    assert "Asha" not in repr(entries)
    with db.connect() as conn:
        assert "Asha" not in repr(conn.execute("SELECT * FROM audit_log").fetchall())


# ---------------------------------------------------------------- retention
def test_purge_removes_only_old_records(db, capsys):
    person = enroll(db, "asha")
    db.mark_attendance(person, when=datetime.now() - timedelta(days=40))
    db.mark_attendance(person)
    assert cli.main(["purge", "--older-than", "30", "--yes"]) == 0
    assert [r["attendance_date"] for r in db.attendance()] == [date.today().isoformat()]
    assert cli.main(["purge", "--older-than", "0", "--yes"]) == 1


# ---------------------------------------------------------------- backup and restore
def test_backup_and_restore_round_trip(db, tmp_path):
    enroll(db, "asha")
    db.mark_attendance(db.person_id("Asha"))
    copy = db.backup(tmp_path / "copy.db")
    assert oct(copy.stat().st_mode & 0o777) == "0o600"
    with pytest.raises(ValueError, match="already exists"):
        db.backup(copy)
    db.unmark("Asha", date.today())
    pipeline = kiosk(db)
    db.restore(copy)
    assert len(db.attendance()) == 1 and db.gallery("sface")
    assert db.before_restore_path.exists()
    assert show(pipeline, "asha")[-1].name == "Asha"


def test_restoring_an_old_backup_does_not_bring_back_erased_people(db, tmp_path):
    enroll(db, "asha")
    enroll(db, "bilal")
    enroll(db, "chen")
    copy = db.backup(tmp_path / "copy.db")
    db.delete_person("Asha")
    db.remove_face("Bilal")
    newest = db.add_person("Devi")
    assert db.restore(copy)["erased_again"] == 1
    assert [p["name"] for p in db.people()] == ["Bilal", "Chen"]
    assert {e.name for e in db.gallery("sface")} == {"Chen"}
    assert db.add_person("Esha") > newest  # ids used since the backup stay used
    # and the copy of what was there before the restore holds no erased person either
    db.delete_person("Chen")
    with sqlite3.connect(db.before_restore_path) as conn:
        assert "Chen" not in repr(conn.execute("SELECT name FROM people").fetchall())


def test_restore_refuses_files_that_are_not_backups(db, tmp_path, capsys):
    enroll(db, "asha")
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"not a database at all" * 100)
    other = tmp_path / "other.db"
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE t (x)")
    for path in (junk, other, tmp_path / "missing.db"):
        assert cli.main(["restore", str(path), "--yes"]) == 1
    assert [p["name"] for p in db.people()] == ["Asha"]


# ---------------------------------------------------------------- older databases
def test_a_version_2_database_is_migrated_and_stops_reusing_ids(tmp_path):
    path = tmp_path / "attendance.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                                created_at TEXT NOT NULL, consent_at TEXT);
           CREATE TABLE templates (id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL
                REFERENCES people(id) ON DELETE CASCADE, model TEXT NOT NULL,
                embedding BLOB NOT NULL, quality REAL, created_at TEXT NOT NULL);
           CREATE TABLE attendance (id INTEGER PRIMARY KEY, person_id INTEGER NOT NULL
                REFERENCES people(id) ON DELETE CASCADE, attended_at TEXT NOT NULL,
                attendance_date TEXT NOT NULL, score REAL, liveness REAL,
                source TEXT NOT NULL DEFAULT 'camera', UNIQUE(person_id, attendance_date));
           INSERT INTO people VALUES (7, 'Jane Doe', '2026-01-05T08:00:00', '2026-01-05T08:00:00');
           INSERT INTO templates VALUES (1, 7, 'sface', x'0000803f', 1.0, '2026-01-05T08:00:00');
           INSERT INTO attendance VALUES (1, 7, '2026-01-06T08:55:00', '2026-01-06', 0.7, NULL,
                                          'camera');
           PRAGMA user_version = 2;""")
    conn.commit()
    conn.close()
    db = Database(path)
    assert [p["name"] for p in db.people()] == ["Jane Doe"]
    assert len(db.gallery("sface")) == 1 and len(db.attendance()) == 1
    db.delete_person("Jane Doe")
    assert db.attendance() == []  # the cascade still works on the rebuilt table
    assert db.add_person("Next") > 7


def test_a_database_from_a_newer_version_is_left_alone(tmp_path):
    path = tmp_path / "attendance.db"
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="newer version"):
        Database(path)


# ---------------------------------------------------------------- exports
def test_export_still_neutralises_formulas_after_a_manual_mark(db, tmp_path):
    db.add_person("=cmd()")
    db.mark_by_hand("=cmd()")
    db.export_csv(tmp_path / "a.csv")
    with open(tmp_path / "a.csv", newline="") as handle:
        assert list(csv.reader(handle))[1][0] == "'=cmd()"


# ---------------------------------------------------------------- camera trouble
class _Camera:
    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def isOpened(self):
        return True

    def release(self):
        pass


def test_a_dead_camera_is_retried_and_then_reported_as_a_failure(db, monkeypatch, caplog):
    enroll(db, "asha")
    opened = []

    def open_camera(index):
        opened.append(index)
        return _Camera([])

    monkeypatch.setattr(cli, "_open_camera", open_camera)
    monkeypatch.setattr(cli, "CAMERA_PATIENCE_SECONDS", 0.01)
    monkeypatch.setattr(cli.factory, "make_detector", lambda settings: FakeDetector())
    monkeypatch.setattr(cli.factory, "make_embedder", lambda settings, backend: FakeEmbedder())
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    assert cli.main(["run"]) == 1
    assert len(opened) == 1 + cli.CAMERA_REOPENS
    assert "could not be reopened" in caplog.text


# ---------------------------------------------------------------- the web API
def web(settings, ip="127.0.0.1", host="localhost"):
    app = create_app(settings, detector=FakeDetector(), embedder=FakeEmbedder())
    return TestClient(app, base_url=f"http://{host}", client=(ip, 5000))


def test_the_api_offers_the_same_manual_route(settings, db):
    client = web(settings)
    assert client.post("/api/people", json={"name": "Devi"}, headers=WRITE).status_code == 201
    assert client.post("/api/people", json={"name": "devi"}, headers=WRITE).status_code == 400
    marked = client.post("/api/attendance", headers=WRITE,
                         json={"name": "Devi", "at": "09:05", "reason": "register"})
    assert marked.json()["marked"] and db.attendance()[0]["attended_at"][11:16] == "09:05"
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    refused = client.post("/api/attendance", json={"name": "Devi", "day": tomorrow},
                          headers=WRITE)
    assert refused.status_code == 400
    missing = client.post("/api/attendance", json={"name": "Nobody"}, headers=WRITE)
    assert missing.status_code == 404
    removed = client.post("/api/attendance/remove", json={"name": "Devi"}, headers=WRITE)
    assert removed.json()["removed"] and db.attendance() == []
    actions = [e["action"] for e in client.get("/api/history").json()]
    assert actions == ["unmark", "mark", "add"]
    assert client.delete("/api/people/Devi/face", headers=WRITE).status_code == 200
    assert client.post("/api/attendance", json={"name": "Devi"}).status_code == 403  # CSRF


def test_photo_check_in_is_off_unless_switched_on(settings, db, monkeypatch):
    monkeypatch.delenv("SA_ALLOW_CHECKIN", raising=False)
    enroll(db, "asha")
    frames = [("images", (f"{i}.png", cv2.imencode(".png", photo("asha", i))[1].tobytes(),
                          "image/png")) for i in range(3)]
    reply = web(settings).post("/api/checkin", files=frames, headers=WRITE)
    assert reply.status_code == 403 and "SA_ALLOW_CHECKIN" in reply.json()["detail"]
    assert db.attendance() == []


def test_wrong_keys_are_slowed_down_and_documentation_is_hidden(settings, monkeypatch):
    open_client = web(settings)
    assert open_client.get("/docs").status_code == 200
    monkeypatch.setenv("SA_API_KEY", "right")
    client = web(settings)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
    for _ in range(20):  # asking without a key is not guessing
        assert client.get("/api/people").status_code == 401
    assert client.get("/api/people", headers={"X-API-Key": "right"}).status_code == 200
    guesses = [client.get("/api/people", headers={"X-API-Key": f"guess{i}"}).status_code
               for i in range(12)]
    assert guesses == [401] * 10 + [429] * 2
    assert client.get("/api/people", headers={"X-API-Key": "right"}).status_code == 429
    elsewhere = web(settings, ip="10.0.0.9")
    assert elsewhere.get("/api/people", headers={"X-API-Key": "right"}).status_code == 200


# ---------------------------------------------------------------- the head-turn check
class Fails:
    score = 0.0

    def update(self, _):
        return "failed"


def test_failed_head_turns_lock_the_person_out_for_a_while(db):
    enroll(db, "asha")
    clock = [0.0]
    pipeline = kiosk(db, liveness=True, challenge_factory=Fails, max_failures=3,
                     lockout_seconds=300, timer=lambda: clock[0])
    seen = []
    for _ in range(6):  # the photo leaves and comes back: a new track each time
        seen.append(show(pipeline, "asha", 3)[-1].status)
        for _ in range(60):
            pipeline.process(photo(None))
    assert seen == ["failed_liveness", "failed_liveness", "locked", "locked", "locked", "locked"]
    assert [e["action"] for e in db.log_entries()].count("liveness-lock") == 1
    clock[0] = 301.0
    assert show(pipeline, "asha", 3)[-1].status == "failed_liveness"  # one try is back
    assert db.attendance() == []


@pytest.mark.parametrize("seed", [0, 1])
def test_the_learned_liveness_model_runs_on_a_single_clip(seed):
    """It crashed on Apple silicon: an LSTM given a batch of one."""
    torch.manual_seed(seed)
    challenge = LivenessChallenge(model=LSTMClassifier(FEATURE_DIM).eval(),
                                  rng=random.Random(seed), timeout_frames=200,
                                  min_yaw_change=0.08)  # low, so the model is surely asked
    sign = 1 if challenge.directions[0] == "left" else -1
    for landmarks in simulate(np.random.default_rng(seed), True, length=64,
                              turn_radians=sign * 0.5):
        challenge.update(landmarks)
    assert challenge.score > 0.0  # the model was asked, and answered


def test_steadier_turn_detection_stops_more_turned_prints():
    def passes(live, smoothing, trials=300):
        rng, passed = np.random.default_rng(11), 0
        for i in range(trials):
            challenge = LivenessChallenge(rng=random.Random(i), timeout_frames=10_000,
                                          smoothing=smoothing)
            sign = 1 if challenge.directions[0] == "left" else -1
            clip = simulate(rng, live, length=64, noise_px=3.0,
                            turn_radians=sign * rng.uniform(0.38, 0.6))
            for landmarks in clip:
                challenge.update(landmarks)
            passed += challenge.status == "passed"
        return passed / trials

    assert passes(False, 1) > 0.10  # deciding on one frame, noisy landmarks fool it
    assert passes(False, SMOOTHING_FRAMES) < 0.06
    assert passes(True, SMOOTHING_FRAMES) > 0.70


# ---------------------------------------------------------------- settings
@pytest.mark.parametrize("name, value", [
    ("SA_MATCH_THRESHOLD", "high"), ("SA_MATCH_THRESHOLD", "nan"), ("SA_MATCH_THRESHOLD", "36"),
    ("SA_MATCH_MARGIN", "-0.1"), ("SA_DETECTOR_SCORE", "2"),
])
def test_a_bad_setting_is_named_not_obeyed(monkeypatch, capsys, name, value):
    monkeypatch.setenv(name, value)
    assert cli.main(["list"]) == 1
    assert name in capsys.readouterr().err


def test_a_face_added_under_another_capitalisation_joins_the_same_person(db):
    person = db.add_person("Asha")
    assert enroll(db, "asha") == person
    assert [p["name"] for p in db.people()] == ["Asha"]
    with pytest.raises(ValueError, match="already enrolled"):
        enroll(db, "asha", name="ASHA")


def test_removing_a_face_keeps_the_record_in_the_safety_copy(db, tmp_path):
    enroll(db, "asha")
    db.mark_attendance(db.person_id("Asha"))
    db.restore(db.backup(tmp_path / "first.db"))  # leaves a copy of what was there
    db.remove_face("Asha")
    copy = sqlite3.connect(db.before_restore_path)
    try:
        assert copy.execute("SELECT COUNT(*) FROM templates").fetchone()[0] == 0
        assert copy.execute("SELECT COUNT(*) FROM attendance").fetchone()[0] == 1
    finally:
        copy.close()


def test_late_arrivals_say_which_times_were_typed_by_hand(db, settings):
    enroll(db, "asha")
    day = datetime.now().replace(hour=11, minute=30) - timedelta(days=1)
    db.mark_by_hand("Asha", day, "forgot to sign")
    reply = ask_offline("who was late yesterday?", AttendanceTools(settings))
    assert "Asha" in reply.text and "(by hand)" in reply.text


# ---------------------------------------------------------------- the paths people actually run
def test_a_trained_liveness_model_loads_and_judges_a_head_turn(settings):
    """The load path had no test, which is how a crash in it went unnoticed."""
    train_liveness(factory.liveness_model_path(settings), epochs=1, train_size=200,
                   test_size=100)
    model = factory.load_liveness_model(settings)
    challenge = LivenessChallenge(model=model, rng=random.Random(0), min_yaw_change=0.08)
    sign = 1 if challenge.directions[0] == "left" else -1
    for landmarks in simulate(np.random.default_rng(0), True, length=64,
                              turn_radians=sign * 0.5):
        challenge.update(landmarks)
    assert challenge.score > 0.0


class Camera:
    """Gives the frames it was built with; None is a frame that fails to arrive."""

    def __init__(self, frames):
        self.frames = list(frames)

    def read(self):
        frame = self.frames.pop(0) if self.frames else None
        return frame is not None, frame

    def release(self):
        pass


def test_the_camera_loop_marks_attendance_and_survives_a_gap(db, settings, monkeypatch, capsys):
    enroll(db, "asha")
    frames = [photo("asha", 0)] + [None] * 3 + [photo("asha", i) for i in range(1, 6)]
    camera = Camera(frames)
    monkeypatch.setattr(factory, "make_detector", lambda s: FakeDetector())
    monkeypatch.setattr(factory, "make_embedder", lambda s, b=None: FakeEmbedder())
    monkeypatch.setattr(factory, "settings_threshold", lambda s, b=None: 0.8)
    monkeypatch.setattr(cli, "_open_camera", lambda index: camera)
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: ord("q") if not camera.frames else -1)
    assert cli.main(["run"]) == 0
    assert "Attendance marked: Asha" in capsys.readouterr().out
    assert [r["name"] for r in db.attendance()] == ["Asha"]


def test_destructive_commands_do_nothing_without_a_yes(db, tmp_path, monkeypatch, capsys):
    enroll(db, "asha")
    db.mark_by_hand("Asha", datetime.now() - timedelta(days=40))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["backup"]) == 0  # a dated name in the current folder
    saved = next(tmp_path.glob("attendance-backup-*.db"))
    for answer in ("", "n", EOFError):
        def reply(prompt, answer=answer):
            if answer is EOFError:
                raise EOFError
            return answer

        monkeypatch.setattr("builtins.input", reply)
        assert cli.main(["purge", "--older-than", "30"]) == 1
        assert cli.main(["delete", "--name", "Asha"]) == 1
        assert cli.main(["restore", str(saved)]) == 1
    assert len(db.attendance()) == 1 and [p["name"] for p in db.people()] == ["Asha"]

    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert cli.main(["purge", "--older-than", "30"]) == 0 and db.attendance() == []
    assert cli.main(["restore", str(saved)]) == 0 and len(db.attendance()) == 1
    assert cli.main(["remove-face", "--name", "asha"]) == 0
    assert cli.main(["remove-face", "--name", "nobody"]) == 1
    assert cli.main(["delete", "--name", "Asha"]) == 0 and db.people() == []
    capsys.readouterr()
    assert cli.main(["history"]) == 0
    shown = capsys.readouterr().out
    assert "delete" in shown and "Asha" not in shown
    assert cli.main(["purge", "--older-than", "0"]) == 1
