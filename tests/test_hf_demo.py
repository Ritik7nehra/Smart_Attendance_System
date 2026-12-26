"""The public Hugging Face demo: open to read, closed to change."""
import base64
import sys
from pathlib import Path

import pytest
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient

from smart_attendance.config import Settings
from smart_attendance.db import Database

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "huggingface"))
import demo  # noqa: E402


async def _rest_of_the_server(scope, receive, send):
    await PlainTextResponse("passed on")(scope, receive, send)


@pytest.fixture(scope="module")
def visitor(tmp_path_factory):
    settings = Settings(data_dir=tmp_path_factory.mktemp("demo"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SPACE_HOST", "someone-demo.hf.space")
        patch.setenv("SA_AGENT", "claude")  # the demo must override this
        patch.delenv("SA_ALLOWED_HOSTS", raising=False)
        patch.delenv("SA_MODEL_DIR", raising=False)
        app = demo.PublicDashboard(_rest_of_the_server, settings=settings)
        # A client on another machine, coming through the Space's own host name.
        client = TestClient(app, base_url="http://someone-demo.hf.space",
                            client=("203.0.113.9", 5000))
        yield client, settings


def test_a_stranger_can_read_the_made_up_term(visitor):
    client, _ = visitor
    today = client.get("/api/today").json()
    assert today["school_day"] and today["present_count"] > 20
    assert client.get("/api/summary").json()["people_count"] == len(demo.NAMES)
    forecast = client.get("/api/forecast", params={"day": "1999-01-01"}).json()
    assert forecast["target_date"] > today["date"]  # the date in the query is ignored
    assert len(forecast["people"]) == len(demo.NAMES) and forecast["comparison"]
    reply = client.post("/api/ask", json={"question": "Who was late this week?"},
                        headers={"X-Requested-With": "test"}).json()
    assert reply["mode"].startswith("offline")


def test_the_audit_finds_what_was_planted(visitor):
    client, _ = visitor
    report = client.get("/api/audit").json()
    assert sorted((demo.NAMES[0], demo.NAMES[-1])) in [d["names"] for d in report["duplicates"]]
    assert demo.NAMES[1] in {s["name"] for s in report["suspect_samples"]}
    # Another method would have to be trained inside the server, so it cannot be asked for.
    assert client.get("/api/audit", params={"method": "gcn"}).json()["method"] == report["method"]


def test_the_forecast_can_be_fitted_in_another_process(visitor):
    _, settings = visitor
    report = demo.stored_forecast(settings)
    assert report["comparison"] and len(report["people"]) == len(demo.NAMES)
    assert demo.stored_forecast(settings, day="1999-01-01") == report  # read back, not refitted


@pytest.mark.parametrize("method, path", [
    ("post", "/api/enroll"), ("post", "/api/checkin"), ("post", "/api/identify"),
    ("delete", f"/api/people/{demo.NAMES[0]}"),
    ("delete", f"/api/people/{demo.NAMES[0]}/face"), ("post", "/api/people"),
    ("post", "/api/attendance"), ("post", "/api/attendance/remove"),
])
def test_nothing_can_be_changed(visitor, method, path):
    client, settings = visitor
    reply = getattr(client, method)(path, headers={"X-Requested-With": "test"})
    assert reply.status_code == 403
    assert len(Database(settings.db_path).people()) == len(demo.NAMES)


def test_the_page_says_it_is_a_demo_and_brings_its_own_faces(visitor):
    client, _ = visitor
    page = client.get("/").text
    assert "Public demo" in page and "drawn for this demo" in page
    # The demo's settings have to be in place before the app's own script reads them.
    assert page.index("window.saDemo = {") < page.index('<script id="app">')
    button = "Retrain photo search on a GPU"
    assert button not in page and button in demo.render_page(gpu_training=True)
    assert len(client.get("/demo/faces").json()["faces"]) == demo.FACES


def test_the_lab_results_page_has_its_charts(visitor):
    client, _ = visitor
    charts = client.get("/api/results").json()["charts"]
    assert len(charts) == 5 and all(chart["rows"] for chart in charts)


def test_search_ranks_only_the_drawn_faces(visitor):
    client, settings = visitor
    demo.train_search(settings, people=20, per_person=4, epochs=1)
    reply = client.post("/demo/search", json={"query": "a face with glasses"})
    assert reply.status_code == 200 and len(reply.json()["results"]) == demo.FACES
    for bad in (b"not json", b'{"query": 5}', b"[]", b'{"query": ""}'):
        assert client.post("/demo/search", content=bad).status_code == 400
    assert client.post("/demo/search", content=b"x" * 5000).status_code == 413


def test_nobody_can_send_the_demo_a_picture(visitor):
    client, _ = visitor
    face = base64.b64decode(client.get("/demo/faces").json()["faces"][0])
    reply = client.post("/api/search", data={"query": "a face"},
                        files=[("images", ("a.png", face, "image/png"))],
                        headers={"X-Requested-With": "test"})
    assert reply.status_code == 403


def test_the_history_shows_a_correction_made_by_hand(visitor):
    client, _ = visitor
    entries = client.get("/api/history", params={"limit": 1000}).json()
    assert [e["action"] for e in entries].count("enroll") == len(demo.NAMES)
    assert entries[0]["action"] == "mark" and "paper register" in entries[0]["detail"]


def test_other_paths_go_to_the_rest_of_the_server(visitor):
    client, _ = visitor
    assert client.get("/gradio_api/info").text == "passed on"
    assert client.get("/api/today", headers={"Host": "elsewhere.example"}).status_code == 400
