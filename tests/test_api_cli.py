import cv2
from fastapi.testclient import TestClient

from smart_attendance.cli import main
from smart_attendance.serving.api import create_app
from smart_attendance.serving.results import lab_results

from .conftest import FakeDetector, FakeEmbedder, enroll, photo

WRITE = {"X-Requested-With": "test"}


def client_for(settings, ip="127.0.0.1", host="localhost"):
    app = create_app(settings, detector=FakeDetector(), embedder=FakeEmbedder())
    return TestClient(app, base_url=f"http://{host}", client=(ip, 5000))


def files(person, count=1, field="images"):
    return [(field, (f"{i}.png", cv2.imencode(".png", photo(person, i))[1].tobytes(),
                     "image/png")) for i in range(count)]


def test_enroll_identify_checkin_and_report(settings, monkeypatch):
    monkeypatch.setenv("SA_ALLOW_CHECKIN", "1")
    client = client_for(settings)
    form = {"name": "Asha", "consent": "true"}
    enrolled = client.post("/api/enroll", data=form, files=files("asha", 3), headers=WRITE)
    assert enrolled.status_code == 200 and enrolled.json()["samples"] == 3

    faces = client.post("/api/identify", files=files("asha", field="image"), headers=WRITE)
    assert faces.json()["faces"][0]["name"] == "Asha"
    stranger = client.post("/api/identify", files=files("bilal", field="image"), headers=WRITE)
    assert stranger.json()["faces"][0]["name"] is None

    assert client.post("/api/checkin", files=files("asha", 2), headers=WRITE).status_code == 400
    mixed = files("asha", 2) + files("bilal", 1)
    assert client.post("/api/checkin", files=mixed, headers=WRITE).json()["marked"] is False
    assert client.post("/api/checkin", files=files("asha", 3), headers=WRITE).json()["marked"]

    assert client.get("/api/today").json()["present_count"] == 1
    assert client.get("/api/attendance").json()[0]["source"] == "api"
    assert "Asha" in client.get("/api/export.csv").text
    assert client.get("/api/summary").json()["people"][0]["rate"] == 1.0
    answered = client.post("/api/ask", json={"question": "who is here today"}, headers=WRITE)
    assert "Asha" in answered.json()["answer"]
    assert client.delete("/api/people/Asha", headers=WRITE).status_code == 200
    assert client.get("/api/people").json() == []


def test_enrollment_needs_consent_and_real_images(settings):
    client = client_for(settings)
    refused = client.post("/api/enroll", data={"name": "Asha"}, files=files("asha"),
                          headers=WRITE)
    assert refused.status_code == 400
    junk = [("image", ("x.png", b"not an image", "image/png"))]
    assert client.post("/api/identify", files=junk, headers=WRITE).status_code == 415
    empty = client.post("/api/enroll", data={"name": "Nobody", "consent": "true"},
                        files=files(None), headers=WRITE)
    assert empty.status_code == 422


def test_without_a_key_only_this_machine_is_served(settings):
    assert client_for(settings).get("/api/people").status_code == 200
    assert client_for(settings, ip="10.0.0.9").get("/api/people").status_code == 403


def test_cross_site_writes_and_rebinding_are_blocked(settings, db):
    enroll(db, "asha")
    client = client_for(settings)
    assert client.delete("/api/people/Asha").status_code == 403  # no custom header
    assert client_for(settings, host="evil.example").get("/api/people").status_code == 400
    assert client.get("/api/people").json()[0]["name"] == "Asha"


def test_api_key_is_enforced(settings, monkeypatch):
    monkeypatch.setenv("SA_API_KEY", "secret")
    client = client_for(settings, ip="10.0.0.9")
    assert client.get("/api/people").status_code == 401
    assert client.get("/api/people", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/people", headers={"X-API-Key": "secret"}).status_code == 200


def test_public_endpoints(settings):
    client = client_for(settings)
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert "Smart Attendance" in page.text and "Content-Security-Policy" in page.headers
    # Names come from the database, so the page must only ever add them as text.
    assert "innerHTML" not in page.text and "insertAdjacentHTML" not in page.text


def test_lab_results_come_from_the_result_files(settings, tmp_path):
    charts = client_for(settings).get("/api/results").json()["charts"]
    assert len(charts) == 5 and all(chart["rows"] for chart in charts)
    assert lab_results(tmp_path) == {"charts": []}  # an install without the files


def test_cli_export_list_delete(settings, db, tmp_path, capsys):
    person = enroll(db, "asha")
    db.mark_attendance(person)
    assert main(["export", "--output", str(tmp_path / "a.csv")]) == 0
    assert "1 attendance record" in capsys.readouterr().out
    assert main(["list"]) == 0 and "Asha" in capsys.readouterr().out
    assert main(["ask", "who", "is", "here", "today"]) == 0
    assert "Asha" in capsys.readouterr().out
    assert main(["delete", "--name", "Asha", "--yes"]) == 0
    assert main(["delete", "--name", "Asha", "--yes"]) == 1


def test_cli_explains_missing_models(settings, capsys):
    assert main(["run"]) == 1
    assert "download-models" in capsys.readouterr().err
