"""Command line interface. ``python app.py --help`` lists the commands."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from . import factory, zoo
from .config import Settings
from .db import Database

CONSENT_NOTICE = (
    "Only enroll people who have explicitly agreed to biometric processing, "
    "and offer them a non-biometric alternative."
)
_STATUS_TEXT = {
    "unknown": "Unknown",
    "verifying": "Checking...",
    "look_ahead": "{name}: look at the camera",
    "turn_left": "{name}: turn your head LEFT",
    "turn_right": "{name}: turn your head RIGHT",
    "confirm": "{name}: now face the camera",
    "marked": "{name}: present",
    "already_present": "{name}: already present",
    "failed_liveness": "{name}: liveness check failed",
}


def _database(settings: Settings) -> Database:
    return Database(settings.db_path)


def _open_camera(index: int):
    import cv2

    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Check camera permissions or --camera.")
    return camera


def cmd_download_models(args, settings: Settings) -> int:
    for model in zoo.ALL_MODELS:
        print(f"{model.name}: {model.size / 1e6:.1f} MB, {model.license}")
        print(f"  saved to {zoo.download(model, settings)} (checksum verified)")
    return 0


def cmd_enroll(args, settings: Settings) -> int:
    import cv2

    from .vision.enrollment import EnrollmentSession

    db = _database(settings)
    session = EnrollmentSession(
        db,
        factory.make_detector(settings),
        factory.make_embedder(settings, args.backend),
        args.name,
        threshold=factory.settings_threshold(settings, args.backend),
        allow_duplicate=args.allow_duplicate,
    )
    wanted = args.samples or settings.enroll_samples
    print(CONSENT_NOTICE)

    if args.images:
        for path in args.images:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"{path}: could not read image")
                continue
            print(f"{path}: {session.add(frame)[1]}")
        if not session.samples:
            print("No usable samples; nothing was saved.")
            return 1
    else:
        camera = _open_camera(args.camera)
        message = f"SPACE: capture {wanted} samples | ESC: cancel"
        print("Look at the camera. " + message)
        try:
            while len(session.samples) < wanted:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Could not read a frame from the webcam.")
                view = frame.copy()
                cv2.putText(view, message, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 0), 2)
                cv2.imshow("Enroll face", view)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    print("Enrollment cancelled.")
                    return 1
                if key == 32:
                    _, message = session.add(frame)
                    print(message)
        finally:
            camera.release()
            cv2.destroyAllWindows()

    session.commit(consent=args.consent)
    print(
        f"Enrolled {session.name!r} with {len(session.samples)} sample(s). "
        f"Face data is stored locally in {settings.db_path}."
    )
    return 0


def cmd_run(args, settings: Settings) -> int:
    import cv2

    from .vision.pipeline import AttendancePipeline, load_gallery

    db = _database(settings)
    embedder = factory.make_embedder(settings, args.backend)
    gallery = load_gallery(
        db, embedder, factory.settings_threshold(settings, args.backend), settings.match_margin
    )
    if not len(gallery):
        hint = 'No faces enrolled for this model. Run: python app.py enroll --name "Full Name"'
        if any("dlib" in p["models"] for p in db.people()) and args.backend != "dlib":
            hint += "\nOld enrollments exist; use them with --backend dlib, or re-enroll."
        print(hint)
        return 1
    pipeline = AttendancePipeline(
        db,
        factory.make_detector(settings),
        embedder,
        gallery,
        liveness=args.liveness,
        liveness_model=factory.load_liveness_model(settings) if args.liveness else None,
    )
    camera = _open_camera(args.camera)
    print("Attendance is running. Press Q to quit.")
    announced: set[tuple[int, str]] = set()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Warning: failed to read a webcam frame.")
                break
            for result in pipeline.process(frame):
                x, y, w, h = (int(v) for v in result.box)
                good = result.status in ("marked", "already_present")
                bad = result.status in ("unknown", "failed_liveness")
                color = (0, 180, 0) if good else (0, 0, 220) if bad else (0, 180, 220)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = _STATUS_TEXT[result.status].format(name=result.name)
                cv2.putText(frame, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2)
                if result.status == "marked" and (result.track_id, result.name) not in announced:
                    announced.add((result.track_id, result.name))
                    print(f"Attendance marked: {result.name}")
            cv2.imshow("Smart Attendance - press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return 0


def cmd_export(args, settings: Settings) -> int:
    destination = Path(args.output).expanduser().resolve()
    count = _database(settings).export_csv(destination)
    print(f"Exported {count} attendance record(s) to {destination}")
    return 0


def cmd_list(args, settings: Settings) -> int:
    people = _database(settings).people()
    if not people:
        print("Nobody is enrolled.")
    for person in people:
        models = ", ".join(person["models"]) or "no templates"
        consent = "consent recorded" if person["consent_at"] else "consent not recorded"
        print(f"{person['name']}  [{models}]  {consent}")
    return 0


def cmd_delete(args, settings: Settings) -> int:
    if not args.yes:
        try:
            question = f"Permanently erase {args.name!r}, their face data and attendance? [y/N] "
            answer = input(question)
        except EOFError:  # no terminal to ask: keep the data
            answer = ""
        if answer.strip().lower() != "y":
            print("Nothing was deleted.")
            return 1
    if not _database(settings).delete_person(args.name):
        print(f"No person named {args.name!r}.")
        return 1
    print(f"Erased {args.name!r}.")
    return 0


def cmd_calibrate(args, settings: Settings) -> int:
    """Suggest a threshold from the enrolled templates."""
    embedder = factory.make_embedder(settings, args.backend)
    entries = _database(settings).gallery(embedder.name)
    genuine, impostor = [], []
    for a, b in combinations(entries, 2):
        if embedder.metric == "cosine":
            score = float(np.dot(a.embedding, b.embedding))
        else:
            score = -float(np.linalg.norm(a.embedding - b.embedding))
        (genuine if a.person_id == b.person_id else impostor).append(score)
    if len(genuine) < 10 or len(impostor) < 10:
        print("Not enough data: enroll at least 3 people with 3+ samples each.")
        return 1
    low, high = float(np.percentile(genuine, 1)), float(np.percentile(impostor, 99.9))
    print(f"same-person pairs:      {len(genuine):6d}, 1st percentile score    {low:.3f}")
    print(f"different-person pairs: {len(impostor):6d}, 99.9th percentile score {high:.3f}")
    if low <= high:
        print("The two overlap. Re-enroll with better lighting before changing the threshold.")
        return 1
    suggestion = (low + high) / 2
    if embedder.metric == "euclidean":
        suggestion = -suggestion
    print(f"Suggested threshold: {suggestion:.3f}  (set SA_MATCH_THRESHOLD to apply)")
    print("Samples taken in one sitting vary less than real days do; keep a safety margin.")
    return 0


def cmd_drift(args, settings: Settings) -> int:
    from .mlops.drift import score_drift

    for key, value in score_drift(
        _database(settings), args.recent_days, args.reference_days
    ).items():
        print(f"{key}: {value}")
    return 0


def cmd_train_liveness(args, settings: Settings) -> int:
    from .training.liveness import train_liveness

    report = train_liveness(factory.liveness_model_path(settings), epochs=args.epochs)
    for key, value in report.items():
        print(f"{key}: {value}")
    return 0


def cmd_serve(args, settings: Settings) -> int:
    import uvicorn

    from .serving.api import create_app

    local = args.host in ("127.0.0.1", "localhost", "::1")
    app = create_app(settings)
    if not local and not app.state.api_key:
        raise ValueError("Set SA_API_KEY before listening on a non-local address.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def cmd_mcp(args, settings: Settings) -> int:
    from .agent.mcp_server import build_server

    build_server(settings).run()
    return 0


def cmd_ask(args, settings: Settings) -> int:
    from .agent.assistant import answer

    reply = answer(" ".join(args.question), settings, offline=not args.claude)
    print(reply.text)
    print(f"[{reply.mode}]", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local face-recognition attendance")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name, handler, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    def add_backend(sub):
        sub.add_argument("--backend", default="sface",
                         help="sface (default), dlib, or torch:<checkpoint.pt>")

    add("download-models", cmd_download_models, "Fetch the pretrained face models")

    sub = add("enroll", cmd_enroll, "Enroll one person")
    sub.add_argument("--name", required=True, help="Person's full name")
    sub.add_argument("--camera", type=int, default=0, help="Webcam device index")
    sub.add_argument("--samples", type=int, help="Samples to capture (default 5)")
    sub.add_argument("--images", nargs="+", type=Path, help="Enroll from image files instead")
    sub.add_argument("--consent", action="store_true", help="Record that consent was given")
    sub.add_argument("--allow-duplicate", action="store_true",
                     help="Allow a face that resembles another enrolled person (twins)")
    add_backend(sub)

    sub = add("run", cmd_run, "Recognize people and mark attendance")
    sub.add_argument("--camera", type=int, default=0, help="Webcam device index")
    sub.add_argument("--liveness", action="store_true",
                     help="Require a head-turn challenge before marking")
    add_backend(sub)

    sub = add("export", cmd_export, "Export attendance to CSV")
    sub.add_argument("--output", default="attendance.csv", help="Output CSV path")

    add("list", cmd_list, "List enrolled people")

    sub = add("delete", cmd_delete, "Erase a person and all their data")
    sub.add_argument("--name", required=True)
    sub.add_argument("--yes", action="store_true", help="Do not ask for confirmation")

    sub = add("calibrate", cmd_calibrate, "Suggest a match threshold from enrolled faces")
    add_backend(sub)

    sub = add("drift", cmd_drift, "Check whether recent match scores have shifted")
    sub.add_argument("--recent-days", type=int, default=7)
    sub.add_argument("--reference-days", type=int, default=30)

    sub = add("train-liveness", cmd_train_liveness, "Train the temporal liveness model")
    sub.add_argument("--epochs", type=int, default=30)

    sub = add("serve", cmd_serve, "Run the HTTP API and dashboard")
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, default=8000)

    add("mcp", cmd_mcp, "Run the read-only MCP server for AI assistants")

    sub = add("ask", cmd_ask, "Ask a question about attendance")
    sub.add_argument("question", nargs="+")
    sub.add_argument("--claude", action="store_true",
                     help="Answer with Claude; sends the question, names and dates to the API")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args, Settings())
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        if (exc.name or "").startswith("smart_attendance"):
            raise  # a bug in this project, not a missing dependency
        print(f"Error: this command needs the package '{exc.name}'. "
              "Run: pip install -r requirements-full.txt", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, sqlite3.Error, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
