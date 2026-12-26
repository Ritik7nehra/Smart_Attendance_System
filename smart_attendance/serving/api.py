"""FastAPI service.

Access rules:
* With ``SA_API_KEY`` set, every ``/api`` call needs it in the ``X-API-Key`` header.
* Without a key, only clients on this machine are served.
* The ``Host`` header must be expected (blocks DNS rebinding).
* Writes need a custom header, which a cross-site web page cannot add (blocks CSRF).
* Repeated wrong keys from one address are refused for a minute, and the interactive
  API documentation is off when a key is set.
* ``/api/checkin`` is off unless ``SA_ALLOW_CHECKIN=1``: it has no liveness check.

Put TLS in front of this before exposing it to a network.
"""
from __future__ import annotations

import csv
import hmac
import io
import logging
import os
import threading
import time
from datetime import date, datetime
from datetime import time as clock_time
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .. import __version__, factory, zoo
from ..agent.assistant import answer
from ..agent.tools import AttendanceTools
from ..config import Settings
from ..db import MAX_NAME_LENGTH, MAX_REASON_LENGTH, Database, UnknownPerson, csv_safe
from ..insights.service import run_audit, run_forecast
from ..mlops.registry import ModelRegistry
from ..vision.enrollment import EnrollmentSession
from ..vision.pipeline import load_gallery
from .results import lab_results

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_IMAGES = 10
MIN_CHECKIN_FRAMES = 3
MAX_SEARCH_IMAGES = 50
MAX_KEY_FAILURES = 10
KEY_FAILURE_WINDOW_SECONDS = 60
log = logging.getLogger(__name__)
_LOOPBACK = {"127.0.0.1", "::1"}
_PAGE = Path(__file__).with_name("dashboard.html")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class NewPerson(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)


class Correction(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)
    day: date | None = None  # default: today
    at: clock_time | None = None  # default: now
    reason: str = Field(default="", max_length=MAX_REASON_LENGTH)


def _decode(upload: UploadFile) -> np.ndarray:
    data = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 8 MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:  # reads the header only
            width, height = probe.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(415, "Not a readable image.") from None
    if width * height > MAX_PIXELS:
        raise HTTPException(413, "Image dimensions are too large.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(415, "Not a readable image.")
    return image


class _Vision:
    """Loads the face models on first use. OpenCV networks are not thread-safe."""

    def __init__(self, settings: Settings, detector=None, embedder=None):
        self.settings = settings
        self.lock = threading.Lock()
        self._detector, self._embedder = detector, embedder
        self._gate = None

    def get(self):
        if self._embedder is None:
            self._embedder = factory.make_embedder(self.settings)
        return self.detector(), self._embedder

    def detector(self):
        if self._detector is None:
            self._detector = factory.make_detector(self.settings)
        return self._detector

    def gate(self):
        """The optional quality model; None when SA_QUALITY_GATE is unset."""
        if self._gate is None and self.settings.quality_gate:
            self._gate = factory.load_quality_gate(self.settings)
        return self._gate


def create_app(settings: Settings | None = None, detector=None, embedder=None) -> FastAPI:
    settings = settings or Settings()
    keyed = bool(os.environ.get("SA_API_KEY"))
    app = FastAPI(title="Smart Attendance", version=__version__,
                  docs_url=None if keyed else "/docs", redoc_url=None if keyed else "/redoc",
                  openapi_url=None if keyed else "/openapi.json")
    app.state.api_key = os.environ.get("SA_API_KEY") or None
    failures: dict[str, list[float]] = {}  # address -> times of wrong keys
    failures_lock = threading.Lock()
    hosts = {"localhost", "127.0.0.1", "[::1]"}
    hosts.update(h.strip().lower() for h in os.environ.get("SA_ALLOWED_HOSTS", "").split(",")
                 if h.strip())
    vision = _Vision(settings, detector, embedder)
    database = Database(settings.db_path)  # creates or migrates once, at start-up

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "").lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        if name not in hosts:
            return JSONResponse({"detail": "Unexpected Host header."}, status_code=400)
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_IMAGES * MAX_UPLOAD_BYTES:
            return JSONResponse({"detail": "Request is too large."}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    def authorize(request: Request) -> None:
        key = app.state.api_key
        if key:
            check_key(request, key)
        elif request.client is None or request.client.host not in _LOOPBACK:
            raise HTTPException(403, "Set SA_API_KEY to allow access from other machines.")
        elif request.method not in ("GET", "HEAD") and "x-requested-with" not in request.headers:
            raise HTTPException(403, "Add an X-Requested-With header.")

    def check_key(request: Request, key: str) -> None:
        offered = request.headers.get("x-api-key", "")
        address = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with failures_lock:
            recent = [t for t in failures.get(address, [])
                      if now - t < KEY_FAILURE_WINDOW_SECONDS]
            if len(recent) >= MAX_KEY_FAILURES:
                raise HTTPException(429, "Too many wrong API keys. Try again in a minute.",
                                    headers={"Retry-After": str(KEY_FAILURE_WINDOW_SECONDS)})
            if hmac.compare_digest(offered.encode(), key.encode()):
                return
            if offered:  # the dashboard asks without a key first; that is not a guess
                if len(failures) > 10_000:
                    failures.clear()
                failures[address] = [*recent, now]
                log.warning("Wrong API key from %s", address)
        raise HTTPException(401, "Missing or wrong API key.")

    secured = [Depends(authorize)]

    def tools() -> AttendanceTools:
        return AttendanceTools(settings)

    def bad_request(call):
        try:
            return call()
        except UnknownPerson as exc:
            raise HTTPException(404, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return HTMLResponse(
            _PAGE.read_text(encoding="utf-8"),
            headers={"Content-Security-Policy":
                     "default-src 'self'; script-src 'unsafe-inline'; "
                     "style-src 'unsafe-inline'; img-src 'self' blob:"},
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)  # none; say so rather than 404 in the console

    @app.get("/health")
    def health():
        ready = all(zoo.model_path(m, settings).exists() for m in zoo.ALL_MODELS)
        return {"status": "ok", "version": __version__, "face_models_downloaded": ready}

    @app.get("/api/people", dependencies=secured)
    def people():
        return database.people()

    @app.post("/api/people", dependencies=secured, status_code=201)
    def add_person(body: NewPerson):
        """Register someone who does not want to be recognised by face."""
        person_id = bad_request(lambda: database.add_person(body.name, actor="api"))
        return {"id": person_id, "name": body.name}

    @app.delete("/api/people/{name}", dependencies=secured)
    def delete(name: str):
        if not database.delete_person(name, actor="api"):
            raise HTTPException(404, "No such person.")
        return {"deleted": name}

    @app.delete("/api/people/{name}/face", dependencies=secured)
    def remove_face(name: str):
        if not database.remove_face(name, actor="api"):
            raise HTTPException(404, "No such person.")
        return {"face_data_erased": name}

    @app.post("/api/attendance", dependencies=secured)
    def mark(body: Correction):
        """Record someone by hand."""
        now = datetime.now()
        when = datetime.combine(body.day or now.date(), body.at or now.time())
        added = bad_request(lambda: database.mark_by_hand(body.name, when, body.reason,
                                                          actor="api"))
        return {"marked": added, "name": body.name, "day": when.date().isoformat()}

    @app.post("/api/attendance/remove", dependencies=secured)
    def unmark(body: Correction):
        day = body.day or date.today()
        removed = bad_request(lambda: database.unmark(body.name, day, body.reason,
                                                      actor="api"))
        return {"removed": removed, "name": body.name, "day": day.isoformat()}

    @app.get("/api/history", dependencies=secured)
    def history(limit: int = 100):
        return database.log_entries(max(1, min(limit, 1000)))

    @app.get("/api/today", dependencies=secured)
    def today(day: str | None = None):
        return bad_request(lambda: tools().attendance_on(day))

    @app.get("/api/summary", dependencies=secured)
    def summary(start: str | None = None, end: str | None = None):
        return bad_request(lambda: tools().attendance_summary(start, end))

    @app.get("/api/attendance", dependencies=secured)
    def attendance(start: str | None = None, end: str | None = None,
                   name: str | None = None, limit: int = 1000):
        return database.attendance(start, end, name, limit=max(1, min(limit, 10_000)))

    @app.get("/api/export.csv", dependencies=secured)
    def export():
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["name", "attended_at", "attendance_date"])
        rows = database.attendance()
        for row in rows:
            writer.writerow([csv_safe(row["name"]), row["attended_at"], row["attendance_date"]])
        database.log("api", "export", f"{len(rows)} record(s)")
        return Response(buffer.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=attendance.csv"})

    @app.post("/api/identify", dependencies=secured)
    def identify(image: UploadFile = File(...)):
        frame = _decode(image)

        def run():
            with vision.lock:
                detector_, embedder_ = vision.get()
                gallery = load_gallery(database, embedder_, _threshold(embedder_),
                                       settings.match_margin)
                faces, gate = [], vision.gate()
                for face in detector_.detect(frame):
                    match = gallery.match(embedder_.embed(frame, face))
                    found = {"box": [round(v, 1) for v in face.box], "name": match.name,
                             "score": round(match.score, 4) if len(gallery) else None}
                    if gate is not None:
                        found["clear"] = not gate.unusual(frame, face)
                    faces.append(found)
                return {"faces": faces}

        return bad_request(run)

    @app.post("/api/checkin", dependencies=secured)
    def checkin(images: list[UploadFile] = File(...)):
        """Mark attendance when several frames all match one person. No liveness check."""
        if os.environ.get("SA_ALLOW_CHECKIN") != "1":
            raise HTTPException(403, "Photo check-in is off: it cannot tell a person from a "
                                     "picture of them. Set SA_ALLOW_CHECKIN=1 to allow it.")
        if not MIN_CHECKIN_FRAMES <= len(images) <= MAX_IMAGES:
            raise HTTPException(400, f"Send {MIN_CHECKIN_FRAMES} to {MAX_IMAGES} frames.")
        frames = [_decode(i) for i in images]

        def run():
            with vision.lock:
                detector_, embedder_ = vision.get()
                gallery = load_gallery(database, embedder_, _threshold(embedder_),
                                       settings.match_margin)
                matches, gate = [], vision.gate()
                for frame in frames:
                    faces = detector_.detect(frame)
                    if len(faces) != 1:
                        return {"marked": False, "reason": "Each frame needs exactly one face."}
                    if gate is not None and gate.unusual(frame, faces[0]):
                        return {"marked": False, "reason": "A frame did not show a clear face."}
                    matches.append(gallery.match(embedder_.embed(frame, faces[0])))
            if any(not m.known for m in matches) or len({m.person_id for m in matches}) != 1:
                return {"marked": False, "reason": "The frames did not agree on one person."}
            added = database.mark_attendance(
                matches[0].person_id, min(m.score for m in matches), None, source="api")
            return {"marked": added, "name": matches[0].name,
                    "reason": None if added else "Already marked today."}

        return bad_request(run)

    @app.post("/api/enroll", dependencies=secured)
    def enroll(name: str = Form(...), consent: bool = Form(False),
               images: list[UploadFile] = File(...)):
        if not consent:
            raise HTTPException(400, "Enrollment needs consent=true from the person enrolled.")
        if len(images) > MAX_IMAGES:
            raise HTTPException(400, f"At most {MAX_IMAGES} images.")
        frames = [_decode(i) for i in images]

        def run():
            with vision.lock:
                detector_, embedder_ = vision.get()
                session = EnrollmentSession(database, detector_, embedder_, name,
                                            threshold=_threshold(embedder_), gate=vision.gate())
                messages = [session.add(frame)[1] for frame in frames]
            if not session.samples:
                raise HTTPException(422, {"message": "No usable samples.", "frames": messages})
            session.commit(consent=True, actor="api")
            return {"name": session.name, "samples": len(session.samples), "frames": messages}

        return bad_request(run)

    @app.post("/api/ask", dependencies=secured)
    def ask(body: Question):
        offline = os.environ.get("SA_AGENT", "offline").lower() != "claude"
        reply = bad_request(lambda: answer(body.question, settings, offline=offline))
        return {"answer": reply.text, "mode": reply.mode, "tools": reply.tool_calls}

    insights_lock = threading.Lock()  # both fit small networks: one at a time
    forecasts: dict[str, dict] = {}

    @app.get("/api/audit", dependencies=secured)
    def audit(method: str | None = None):
        def run():
            with insights_lock:
                return run_audit(settings, method, database=database)

        return bad_request(run)

    @app.get("/api/forecast", dependencies=secured)
    def forecast(day: str | None = None):
        def run():
            with insights_lock:
                key = (day, date.today(), len(database.attendance()), len(database.people()),
                       database.log_entries(1))
                key = repr(key)
                if key not in forecasts:
                    forecasts.clear()
                    forecasts[key] = run_forecast(settings, day, database=database)
                return forecasts[key]

        return bad_request(run)

    @app.get("/api/results", dependencies=secured)
    def results():
        return lab_results()

    @app.get("/api/models", dependencies=secured)
    def models():
        def run():
            registry = ModelRegistry(settings.registry_dir)
            gates = sorted(p.stem.removeprefix("quality_")
                           for p in settings.model_dir.glob("quality_*.pt"))
            return {
                "backend": settings.backend,
                "quality_gate": settings.quality_gate or None,
                "trained_quality_models": gates,
                "photo_search": (settings.model_dir / "photo_search.pt").exists(),
                "embedders": [
                    {k: v[k] for k in ("version", "stage", "metrics", "data", "created_at")}
                    for v in registry.versions("embedder")
                ],
            }

        return bad_request(run)

    @app.post("/api/search", dependencies=secured)
    def search_photos(query: str = Form(..., min_length=1, max_length=200),
                      images: list[UploadFile] = File(...)):
        """Rank the uploaded photos against a description. Nothing is stored."""
        if len(images) > MAX_SEARCH_IMAGES:
            raise HTTPException(400, f"At most {MAX_SEARCH_IMAGES} photos.")
        pictures = [_decode(i) for i in images]

        def run():
            search = factory.lab_module("insights.search")
            with vision.lock:
                model = search.PhotoSearch.load(search.model_path(settings.model_dir))
                detector_ = vision.detector() if model.crops_faces else None
                ranked = model.rank(query, pictures, detector_)
            return {"drawn_faces_only": model.synthetic,
                    "results": [{"index": i, "score": round(s, 4)} for i, s in ranked]}

        return bad_request(run)

    def _threshold(embedder_) -> float | None:
        return settings.match_threshold if embedder_.name == "sface" else None

    return app
