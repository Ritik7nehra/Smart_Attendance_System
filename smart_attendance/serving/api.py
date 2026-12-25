"""FastAPI service.

Access rules:
* With ``SA_API_KEY`` set, every ``/api`` call needs it in the ``X-API-Key`` header.
* Without a key, only clients on this machine are served.
* The ``Host`` header must be expected (blocks DNS rebinding).
* Writes need a custom header, which a cross-site web page cannot add (blocks CSRF).

Put TLS in front of this before exposing it to a network.
"""
from __future__ import annotations

import csv
import hmac
import io
import os
import threading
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
from ..db import Database, csv_safe
from ..vision.enrollment import EnrollmentSession
from ..vision.pipeline import load_gallery

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
MAX_IMAGES = 10
MIN_CHECKIN_FRAMES = 3
_LOOPBACK = {"127.0.0.1", "::1"}
_PAGE = Path(__file__).with_name("dashboard.html")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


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

    def get(self):
        if self._detector is None:
            self._detector = factory.make_detector(self.settings)
        if self._embedder is None:
            self._embedder = factory.make_embedder(self.settings)
        return self._detector, self._embedder


def create_app(settings: Settings | None = None, detector=None, embedder=None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Smart Attendance", version=__version__)
    app.state.api_key = os.environ.get("SA_API_KEY") or None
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
            offered = request.headers.get("x-api-key", "")
            if not hmac.compare_digest(offered.encode(), key.encode()):
                raise HTTPException(401, "Missing or wrong API key.")
        elif request.client is None or request.client.host not in _LOOPBACK:
            raise HTTPException(403, "Set SA_API_KEY to allow access from other machines.")
        elif request.method not in ("GET", "HEAD") and "x-requested-with" not in request.headers:
            raise HTTPException(403, "Add an X-Requested-With header.")

    secured = [Depends(authorize)]

    def tools() -> AttendanceTools:
        return AttendanceTools(settings)

    def bad_request(call):
        try:
            return call()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from None

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return HTMLResponse(
            _PAGE.read_text(encoding="utf-8"),
            headers={"Content-Security-Policy":
                     "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"},
        )

    @app.get("/health")
    def health():
        ready = all(zoo.model_path(m, settings).exists() for m in zoo.ALL_MODELS)
        return {"status": "ok", "version": __version__, "face_models_downloaded": ready}

    @app.get("/api/people", dependencies=secured)
    def people():
        return database.people()

    @app.delete("/api/people/{name}", dependencies=secured)
    def delete(name: str):
        if not database.delete_person(name):
            raise HTTPException(404, "No such person.")
        return {"deleted": name}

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
        for row in database.attendance():
            writer.writerow([csv_safe(row["name"]), row["attended_at"], row["attendance_date"]])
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
                faces = []
                for face in detector_.detect(frame):
                    match = gallery.match(embedder_.embed(frame, face))
                    faces.append({"box": [round(v, 1) for v in face.box], "name": match.name,
                                  "score": round(match.score, 4) if len(gallery) else None})
                return {"faces": faces}

        return bad_request(run)

    @app.post("/api/checkin", dependencies=secured)
    def checkin(images: list[UploadFile] = File(...)):
        """Mark attendance when several frames all match one person. No liveness check."""
        if not MIN_CHECKIN_FRAMES <= len(images) <= MAX_IMAGES:
            raise HTTPException(400, f"Send {MIN_CHECKIN_FRAMES} to {MAX_IMAGES} frames.")
        frames = [_decode(i) for i in images]

        def run():
            with vision.lock:
                detector_, embedder_ = vision.get()
                gallery = load_gallery(database, embedder_, _threshold(embedder_),
                                       settings.match_margin)
                matches = []
                for frame in frames:
                    faces = detector_.detect(frame)
                    if len(faces) != 1:
                        return {"marked": False, "reason": "Each frame needs exactly one face."}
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
                                            threshold=_threshold(embedder_))
                messages = [session.add(frame)[1] for frame in frames]
            if not session.samples:
                raise HTTPException(422, {"message": "No usable samples.", "frames": messages})
            session.commit(consent=True)
            return {"name": session.name, "samples": len(session.samples), "frames": messages}

        return bad_request(run)

    @app.post("/api/ask", dependencies=secured)
    def ask(body: Question):
        offline = os.environ.get("SA_AGENT", "offline").lower() != "claude"
        reply = bad_request(lambda: answer(body.question, settings, offline=offline))
        return {"answer": reply.text, "mode": reply.mode, "tools": reply.tool_calls}

    def _threshold(embedder_) -> float | None:
        return settings.match_threshold if embedder_.name == "sface" else None

    return app
