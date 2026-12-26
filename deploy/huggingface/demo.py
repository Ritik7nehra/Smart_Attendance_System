"""A public, read-only view of the dashboard, filled with made-up attendance.

Nothing here is about a real person: the names, arrival times, face embeddings and photos
are all generated. Visitors reach the routes that only read; anything that changes data or
accepts a picture is refused. Photo search ranks only the drawn faces made here.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
from datetime import date, datetime, time, timedelta

import cv2
import numpy as np
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.requests import Request

from smart_attendance.config import Settings
from smart_attendance.db import Database
from smart_attendance.serving import api

REPOSITORY = "https://github.com/Ritik7nehra/Smart_Attendance_System"
CLIENT = "https://cdn.jsdelivr.net/npm/@gradio/client@2.9.0/dist/index.min.js"

READ_ROUTES = {"/health", "/api/people", "/api/today", "/api/summary", "/api/attendance",
               "/api/export.csv", "/api/forecast", "/api/audit", "/api/models", "/api/results",
               "/api/history"}
ASK_ROUTES = {"/api/ask"}  # POST, but nothing it receives is stored
MAX_QUESTION_BYTES = 2048

# Invented. The last one is the first person enrolled a second time, for the audit to find.
NAMES = [
    "Aarav K.", "Bella M.", "Carlos D.", "Divya P.", "Ethan W.", "Farah A.", "Gabriel S.",
    "Hana Y.", "Ishaan R.", "Jade L.", "Kofi B.", "Lena H.", "Mateo G.", "Nadia F.",
    "Omar Z.", "Priya V.", "Quinn O.", "Rohan J.", "Sofia C.", "Tariq N.", "Uma E.",
    "Victor I.", "Wen X.", "Ximena Q.", "Yusuf U.", "Zara T.", "Anika D.", "Bruno K.",
    "Chloe R.", "Dev M.", "Elif S.", "Felix A.", "Gia P.", "Hugo N.", "Ira L.", "A. Kay",
]
SCHOOL_DAYS = 70
FACES = 24


def _school_days(today: date, count: int) -> list[date]:
    """The ``count`` weekdays before ``today``, oldest first."""
    days, day = [], today
    while len(days) < count:
        day -= timedelta(days=1)
        if day.weekday() < 5:
            days.append(day)
    return days[::-1]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def _embeddings(rng: np.random.Generator, people: int, samples: int = 5) -> list[np.ndarray]:
    """Stand-ins for face templates, with one duplicate person and one wrong sample."""
    size = 128
    centres = _unit(rng.normal(size=(people, size)))

    def around(centre: np.ndarray, count: int) -> np.ndarray:
        return _unit(centre + 0.6 * rng.normal(size=(count, size)) / np.sqrt(size))

    found = [around(centre, samples) for centre in centres]
    found[-1] = around(centres[0], samples)  # the same face under a second name
    found[1][-1] = around(centres[2], 1)[0]  # a friend's face among someone's samples
    return found


def seed(settings: Settings, today: date | None = None) -> None:
    """Replace whatever is stored with a made-up term that ends today."""
    from smart_attendance.datasets.synthetic_attendance import simulate_attendance

    today = today or date.today()
    database = Database(settings.db_path)
    with database.connect() as conn:
        conn.execute("DELETE FROM people")  # templates and attendance go with them
        conn.execute("DELETE FROM audit_log")
    rng = np.random.default_rng(7)
    ids = [database.enroll(name, "sface", [(v, None) for v in vectors], consent=True,
                           actor="demo")
           for name, vectors in zip(NAMES, _embeddings(rng, len(NAMES)))]

    days = [*_school_days(today, SCHOOL_DAYS), today]
    history = simulate_attendance(students=len(ids), days=len(days), group_size=4, seed=7)
    rows = []
    for column, day in enumerate(days):
        # Friends arrive together, which is what gives the forecast's graph its links.
        minutes = rng.integers(10, 65, size=len(ids) // 4 + 1)
        for row, person in enumerate(ids):
            if history.present[row, column]:
                arrived = datetime.combine(day, time(8)) + timedelta(
                    minutes=int(minutes[row // 4]), seconds=int(rng.integers(0, 90)))
                rows.append((person, arrived.isoformat(timespec="seconds"), day.isoformat(),
                             round(float(rng.uniform(0.55, 0.85)), 3), "demo"))
    started = datetime.combine(days[0], time(7)).isoformat(timespec="seconds")
    with database.connect() as conn:
        conn.executemany(
            "INSERT INTO attendance(person_id, attended_at, attendance_date, score, source)"
            " VALUES (?, ?, ?, ?, ?)", rows)
        conn.execute("UPDATE people SET created_at = ?, consent_at = ?", (started, started))
    # One correction by hand, so the history page has something to show.
    last_day = datetime.combine(days[-2], time(9, 12))
    for name in NAMES:
        if database.mark_by_hand(name, last_day, "signed the paper register", actor="demo"):
            break


def train_search(settings: Settings, people: int = 250, per_person: int = 10,
                 epochs: int = 14, device: str = "cpu") -> None:
    """Fit the photo-search model on drawn faces, replacing any earlier one in one step."""
    from smart_attendance.insights import search

    images, captions = search.synthetic_pairs(people, per_person)
    model = search.PhotoSearch.train(images, captions, synthetic=True, epochs=epochs,
                                     device=device)
    path = search.model_path(settings.model_dir)
    partial = path.with_suffix(".part")
    model.save(partial)
    os.replace(partial, path)


def warm_up(settings: Settings) -> None:
    """Train the small networks before the first visitor has to wait for them."""
    from smart_attendance.insights import audit, search

    audit.load_or_train(audit.DEFAULT_KIND, settings.model_dir)
    if not search.model_path(settings.model_dir).exists():
        train_search(settings)


# The server process must never train a network: ZeroGPU forks it for each GPU call, and
# PyTorch cannot train in a fork of a process that already has. Training goes elsewhere.
def in_new_process(settings: Settings, step: str) -> None:
    """Run ``warm_up`` or ``store_forecast`` in a fresh Python process."""
    code = ("import demo; from smart_attendance.config import Settings; "
            f"demo.{step}(Settings())")
    env = {**os.environ, "SA_DATA_DIR": str(settings.data_dir),
           "PYTHONPATH": os.pathsep.join(sys.path)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def _forecast_file(settings: Settings):
    return settings.data_dir / f"forecast-{date.today()}.json"


def store_forecast(settings: Settings) -> None:
    from smart_attendance.insights.service import run_forecast

    _forecast_file(settings).write_text(json.dumps(run_forecast(settings)), encoding="utf-8")


def stored_forecast(settings: Settings, day: str | None = None, database=None) -> dict:
    """Stands in for ``run_forecast`` in the server: today's forecast, fitted elsewhere."""
    path = _forecast_file(settings)
    if not path.exists():
        in_new_process(settings, "store_forecast")
    return json.loads(path.read_text(encoding="utf-8"))


def drawn_faces() -> list[str]:
    """Base64 PNGs of faces the search model was not trained on."""
    from smart_attendance.datasets.synthetic_faces import make_faces

    images = make_faces(FACES, 1, 64, seed=1, first_identity=200_000)[0]
    encoded = []
    for image in images:
        png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))[1]
        encoded.append(base64.b64encode(png.tobytes()).decode("ascii"))
    return encoded


_NOTICE_SLOT = '<div id="notice" hidden></div>'
_APP_SCRIPT = '<script id="app">'

_NOTICE = f"""<div id="notice"><p><b>Public demo.</b> Every name, arrival and face here is made
up, and nothing can be changed. Two enrollment problems are planted for the
<a href="#/audit">enrollment check</a> to find.
<a href="{REPOSITORY}" target="_blank" rel="noopener">Source code</a></p></div>"""

_SEARCH_NOTE = (f"Searches {FACES} faces drawn for this demo, so no photo of a real person is "
                "needed.")

# Read by the dashboard's script: where the sample faces are and what to say about them.
_SETTINGS = f"""<script>
window.saDemo = {{ faces: "demo/faces", search: "demo/search", readOnly: true,
                   searchNote: {json.dumps(_SEARCH_NOTE)} }};
</script>
"""

# Only on Hugging Face: a ZeroGPU call has to go through Gradio's own browser client.
_TRAIN_SCRIPT = """<script>
(() => {
  let training = null;  // one run at a time, remembered while the visitor changes pages
  const run = async () => {
    const library = await import("CLIENT_URL");
    const connect = library.Client ? (url) => library.Client.connect(url) : library.client;
    const app = await connect(window.location.origin);
    return (await app.predict("/train_search", [])).data[0];
  };
  window.saDemo.searchExtra = (box) => {
    const row = document.createElement("div");
    const button = document.createElement("button");
    const note = document.createElement("span");
    row.className = "row";
    button.type = "button";
    button.textContent = "Retrain photo search on a GPU";
    note.className = "muted";
    row.append(button, note);
    box.append(row);
    const follow = async () => {
      button.disabled = true;
      note.textContent = "Training a larger model. This takes about a minute...";
      try {
        note.textContent = await training;
      } catch (error) {
        note.textContent = `The GPU run did not happen: ${error.message || error}`;
      }
      training = null;
      button.disabled = false;
    };
    button.addEventListener("click", () => {
      training = training || run();
      follow();
    });
    if (training) follow();
  };
})();
</script>
""".replace("CLIENT_URL", CLIENT)


def render_page(gpu_training: bool = False) -> str:
    """The app's own dashboard with a notice, drawn sample faces and the GPU button."""
    page = api._PAGE.read_text(encoding="utf-8")
    for marker in (_NOTICE_SLOT, _APP_SCRIPT):
        if marker not in page:
            raise RuntimeError(f"The dashboard changed: {marker!r} is no longer in it.")
    scripts = _SETTINGS + (_TRAIN_SCRIPT if gpu_training else "")
    return page.replace(_NOTICE_SLOT, _NOTICE).replace(_APP_SCRIPT, scripts + _APP_SCRIPT)


class PublicDashboard:
    """ASGI middleware: serves the demo dashboard and passes every other path on."""

    def __init__(self, app, settings: Settings, gpu_training: bool = False):
        host = os.environ.get("SPACE_HOST")
        if host:
            os.environ.setdefault("SA_ALLOWED_HOSTS", host)
        os.environ["SA_AGENT"] = "offline"  # visitors must never spend an API key
        self.app = app
        self.settings = settings
        self.dashboard = api.create_app(settings)
        self.dashboard.state.api_key = None  # open to all: there is nothing private here
        self.page = render_page(gpu_training)
        self.faces = drawn_faces()
        self.pictures = [cv2.imdecode(np.frombuffer(base64.b64decode(face), np.uint8),
                                      cv2.IMREAD_COLOR) for face in self.faces]
        self.search_lock = threading.Lock()
        self.seeded: date | None = None
        self.lock = threading.Lock()
        self._refresh()

    def _refresh(self) -> None:
        with self.lock:
            if self.seeded != date.today():  # keep "today" filled after midnight
                seed(self.settings)
                self.seeded = date.today()

    def _demo_page(self) -> HTMLResponse:
        return HTMLResponse(self.page, headers={
            "Content-Security-Policy":
                "default-src 'self'; script-src 'unsafe-inline' https://cdn.jsdelivr.net; "
                "style-src 'unsafe-inline'; img-src 'self' blob:; "
                "connect-src 'self' https://huggingface.co",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })

    def _rank(self, query: str) -> dict:
        from smart_attendance.insights import search

        with self.search_lock:
            model = search.PhotoSearch.load(search.model_path(self.settings.model_dir))
            ranked = model.rank(query, self.pictures)
        return {"drawn_faces_only": model.synthetic,
                "results": [{"index": i, "score": round(s, 4)} for i, s in ranked]}

    async def _search(self, scope, receive, send):
        """Rank the drawn faces against a description. No picture is ever accepted."""
        body = b""
        async for chunk in Request(scope, receive).stream():
            body += chunk
            if len(body) > MAX_QUESTION_BYTES:
                return await JSONResponse({"detail": "Request is too large."}, 413)(
                    scope, receive, send)
        try:
            query = json.loads(body)["query"]
            if not isinstance(query, str):
                raise TypeError
            reply = JSONResponse(await run_in_threadpool(self._rank, query))
        except (ValueError, KeyError, TypeError):
            reply = JSONResponse({"detail": "Send a description of at most 200 characters."},
                                 400)
        except RuntimeError as exc:
            reply = JSONResponse({"detail": str(exc)}, 503)
        await reply(scope, receive, send)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope["path"], scope["method"]
        reading = method in ("GET", "HEAD")
        if path == "/" and reading:
            return await self._demo_page()(scope, receive, send)
        if path == "/demo/faces" and reading:
            return await JSONResponse({"faces": self.faces})(scope, receive, send)
        if path == "/demo/search" and method == "POST":
            return await self._search(scope, receive, send)
        if path != "/health" and not path.startswith("/api/"):
            return await self.app(scope, receive, send)
        if not ((reading and path in READ_ROUTES) or (method == "POST" and path in ASK_ROUTES)):
            refusal = JSONResponse({"detail": "This public demo is read-only."}, 403)
            return await refusal(scope, receive, send)
        self._refresh()
        # The app lets only this machine in without a key; these routes are safe for anyone.
        scope = {**scope, "client": ("127.0.0.1", 0)}
        if path in ("/api/forecast", "/api/audit"):
            scope["query_string"] = b""  # no other date or method, so no fitting on request
        await self.dashboard(scope, receive, send)
