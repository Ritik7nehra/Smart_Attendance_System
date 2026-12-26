"""Command line interface. ``python app.py --help`` lists the commands."""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
import time
from datetime import date, datetime, timedelta
from itertools import combinations
from pathlib import Path

import numpy as np

from . import factory, zoo
from .config import Settings
from .db import Database, UnknownPerson

log = logging.getLogger("smart_attendance")
# How long a camera may give no frames before it is reopened, and how often to try that.
CAMERA_PATIENCE_SECONDS = 2.0
CAMERA_REOPENS = 3

CONSENT_NOTICE = (
    "Only enroll people who have explicitly agreed to biometric processing, "
    "and offer them a non-biometric alternative."
)
_STATUS_TEXT = {
    "unknown": "Unknown",
    "unclear": "Face not clear",
    "verifying": "Checking...",
    "look_ahead": "{name}: look at the camera",
    "turn_left": "{name}: turn your head LEFT",
    "turn_right": "{name}: turn your head RIGHT",
    "confirm": "{name}: now face the camera",
    "marked": "{name}: present",
    "already_present": "{name}: already present",
    "failed_liveness": "{name}: liveness check failed",
    "locked": "{name}: too many tries, ask to be marked by hand",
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


def _face_data(args, settings: Settings, config):
    from .training import recognizer

    if args.synthetic:
        size = (120, 12, 40) if args.quick else (400, 24, 100)
        return recognizer.synthetic_data(config, *size)
    return recognizer.folder_data(args.data, factory.make_detector(settings), config)


def _registry(settings: Settings):
    from .mlops.registry import ModelRegistry

    return ModelRegistry(settings.registry_dir)


def cmd_finetune(args, settings: Settings) -> int:
    """Train an embedder on your own consented photos and register it."""
    from .training import recognizer

    config = recognizer.RecognizerConfig(
        backbone=args.backbone, epochs=args.epochs, processes=args.processes,
        batch_size=args.batch_size, image_size=args.image_size, seed=args.seed,
    )
    data = _face_data(args, settings, config)
    print(f"Training {config.backbone} on {len(data.train_labels)} images of "
          f"{data.train_labels.max() + 1} people with {config.processes} process(es)...")
    report = recognizer.finetune(data, config, settings.model_dir / "finetuned.pt",
                                 _registry(settings), args.init)
    print(f"held-out people: error rate {report['eer']:.2%}, "
          f"accepted at 1-in-1000 false accepts {report['tar@far=1e-3']:.1%}")
    sface = zoo.model_path(zoo.SFACE, settings)
    if sface.exists():
        baseline = recognizer.sface_baseline(sface, data)
        if baseline:
            better = "yours is better" if report["eer"] < baseline["eer"] else "keep SFace"
            print(f"SFace on the same faces: error rate {baseline['eer']:.2%} ({better})")
    print(f"registry version {report['version']}: {report['message']}")
    if data.synthetic:
        print("Trained on drawn faces: this exercises the pipeline and will not recognise people.")
    elif report["promoted"]:
        print("To use it: re-enroll people with --backend registry, then run with the same.")
    return 0


def cmd_optimize(args, settings: Settings) -> int:
    """Export the production embedder to ONNX / INT8 and register the small version."""
    from .optimize import deploy
    from .training import recognizer

    registry = _registry(settings)
    checkpoint = args.checkpoint or deploy.default_checkpoint(registry)
    if not checkpoint.exists():
        raise ValueError(f"No checkpoint at {checkpoint}.")
    print(f"Optimising {checkpoint}")
    _, saved = deploy.load_checkpoint(checkpoint)
    config = recognizer.RecognizerConfig(image_size=saved["image_size"], seed=args.seed)
    data = _face_data(args, settings, config)
    report = deploy.optimize(checkpoint, data, settings.model_dir / "optimized",
                             registry, prune=args.prune, distill=args.distill,
                             int8=not args.no_int8, distill_epochs=2 if args.quick else 15,
                             tolerance=args.max_loss / 100)
    print(f"original error rate {report['original_eer']:.2%}; steps: "
          f"{', '.join(report['steps']) or 'export only'}")
    for name, row in report["variants"].items():
        print(f"  {name:10s} {row['file_mb']:6.2f} MB  {row['cpu_ms_p50']:7.2f} ms  "
              f"error rate {row['eer']:.2%}")
    print(report["message"])
    return 0


def cmd_models(args, settings: Settings) -> int:
    from .training.recognizer import REGISTRY_NAME

    versions = _registry(settings).versions(REGISTRY_NAME)
    if not versions:
        print("No trained models yet. SFace is used. Try: python app.py finetune --synthetic")
    for entry in versions:
        metrics = ", ".join(f"{k} {v}" for k, v in entry["metrics"].items())
        print(f"v{entry['version']} [{entry['stage']}] {Path(entry['file']).name}: {metrics}")
        print(f"    {entry['data']}")
    return 0


def cmd_train_quality(args, settings: Settings) -> int:
    """Teach a generative model what good face crops look like, and report what it catches."""
    import numpy as np

    from .generative import anomaly
    from .mlops.evaluate import auc
    from .training import distributed

    if args.synthetic:
        from .datasets.synthetic_faces import make_faces, to_tensor

        people = 80 if args.quick else 600
        images = to_tensor(make_faces(people, 16, anomaly.SIZE, args.seed)[0])
        held = to_tensor(make_faces(100, 4, anomaly.SIZE, args.seed + 1,
                                    first_identity=100_000)[0])
    else:
        from .datasets.folder import load_face_folder

        crops, _, _, skipped = load_face_folder(args.data, factory.make_detector(settings))
        if len(crops) < anomaly.MIN_IMAGES:
            raise ValueError(f"Found {len(crops)} usable faces ({skipped} skipped); a quality "
                             f"model needs at least {anomaly.MIN_IMAGES}.")
        everything = anomaly.to_input(crops)
        order = np.random.default_rng(args.seed).permutation(len(everything))
        cut = len(everything) // 8
        held, images = everything[order[:cut]], everything[order[cut:]]

    device = distributed.pick_device(distributed.Context(), args.device)
    print(f"Training {args.model} on {len(images)} face crops ({device.type})...")
    model = anomaly.QualityModel.train(args.model, images, args.synthetic,
                                       steps=200 if args.quick else args.steps,
                                       device=device, seed=args.seed)
    path = anomaly.model_path(settings.model_dir, args.model)
    model.save(path)

    good = model.score(held)
    print(f"good crops it would turn away: {(good > model.threshold).mean():.1%}")
    for name, bad in anomaly.corruptions(held).items():
        score = model.score(bad)
        separation = auc(np.r_[score, good], np.r_[np.ones(len(score)), np.zeros(len(good))])
        caught = (score > model.threshold).mean()
        print(f"  {name:28s} caught {caught:6.1%}   AUROC {separation:.2f}")
    print(f"Saved to {path}")
    if args.synthetic:
        print("Trained on drawn faces, so enroll and run will refuse it. Use --data for real use.")
    else:
        print(f"To use it: add --quality-gate {args.model} to enroll or run.")
    return 0


def cmd_audit(args, settings: Settings) -> int:
    from .insights.service import run_audit

    report = run_audit(settings, args.method, args.backend)
    print(f"Checked {report['samples']} face sample(s) of {report['people']} people "
          f"with the {report['method']} method.")
    for item in report["duplicates"]:
        print(f"  Possibly one person under two names: {' and '.join(item['names'])} "
              f"(confidence {item['confidence']:.0%})")
    for item in report["suspect_samples"]:
        print(f"  {item['name']}, sample {item['sample']}, looks like {item['looks_like']}")
    for item in report["unclear_samples"]:
        print(f"  Worth a look: {item['name']}, sample {item['sample']}, is unlike the others")
    if not (report["duplicates"] or report["suspect_samples"] or report["unclear_samples"]):
        print("  Nothing stands out.")
    else:
        print("These are leads to check with the people concerned, not proof. "
              "Nothing was changed.")
    return 0


def cmd_forecast(args, settings: Settings) -> int:
    from .insights.service import run_forecast

    report = run_forecast(settings, args.date)
    if not report["people"]:
        print(report.get("note", "Nobody is enrolled."))
        return 0
    print(f"Chance of absence on {report['target_date']}, method: {report['method']}, "
          f"from {report['history_days']} school day(s)")
    if "note" in report:
        print(report["note"])
    for name, scores in report.get("comparison", {}).items():
        print(f"  on recent days, {name:5s} log loss {scores['log_loss']:.4f}")
    for person in report["people"][: args.top]:
        print(f"  {person['risk']:5.0%}  {person['name']}")
    return 0


def cmd_train_search(args, settings: Settings) -> int:
    from .insights import search
    from .training import distributed

    if args.synthetic:
        images, captions = search.synthetic_pairs(*((60, 8) if args.quick else (500, 16)))
    else:
        images, captions = search.captioned_folder(args.data, factory.make_detector(settings))
    device = distributed.pick_device(distributed.Context(), args.device)
    print(f"Training image-text embeddings on {len(captions)} pairs ({device.type})...")
    model = search.PhotoSearch.train(images, captions, args.synthetic,
                                     epochs=2 if args.quick else args.epochs, device=device,
                                     seed=args.seed)
    model.save(search.model_path(settings.model_dir))
    print(f"Saved to {search.model_path(settings.model_dir)}")
    return 0


def cmd_search(args, settings: Settings) -> int:
    import cv2

    from .insights import search

    model = search.PhotoSearch.load(search.model_path(settings.model_dir))
    paths = search.photos_in(args.photos)
    images = [(path, cv2.imread(str(path))) for path in paths]
    images = [(path, image) for path, image in images if image is not None]
    detector = factory.make_detector(settings) if model.crops_faces else None
    ranked = model.rank(" ".join(args.query), [image for _, image in images], detector)
    if model.synthetic:
        print("This model learned from drawn faces; on real photographs it guesses.",
              file=sys.stderr)
    if not ranked:
        print("No usable photos found.")
        return 1
    for index, score in ranked[: args.top]:
        print(f"{score:5.2f}  {images[index][0]}")
    return 0


def cmd_demo_photos(args, settings: Settings) -> int:
    from .insights.search import write_demo_photos

    count = write_demo_photos(args.out, args.count)
    print(f"Wrote {count} drawn faces and captions.tsv to {args.out}")
    return 0


def cmd_download_models(args, settings: Settings) -> int:
    for model in zoo.ALL_MODELS:
        print(f"{model.name}: {model.size / 1e6:.1f} MB, {model.license}")
        print(f"  saved to {zoo.download(model, settings)} (checksum verified)")
    return 0


def cmd_enroll(args, settings: Settings) -> int:
    import cv2

    from .vision.enrollment import EnrollmentSession

    if not args.consent:  # before anything is read or a camera is opened
        print(CONSENT_NOTICE)
        print("Nothing was saved. Ask them, then run this again with --consent. To record "
              'someone who says no: python app.py add-person --name "Full Name"')
        return 1
    db = _database(settings)
    gate = factory.load_quality_gate(settings, args.quality_gate)  # fail before the camera
    session = EnrollmentSession(
        db,
        factory.make_detector(settings),
        factory.make_embedder(settings, args.backend),
        args.name,
        threshold=factory.settings_threshold(settings, args.backend),
        allow_duplicate=args.allow_duplicate,
        gate=gate,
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

    session.commit(consent=args.consent, actor="cli")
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
        uses_dlib = (args.backend or settings.backend) == "dlib"
        if any("dlib" in p["models"] for p in db.people()) and not uses_dlib:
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
        gate=factory.load_quality_gate(settings, args.quality_gate),
    )
    camera = _open_camera(args.camera)
    print("Attendance is running. Press Q to quit.")
    announced: set[tuple[int, str]] = set()
    silent_since = None  # when frames stopped arriving
    reopens = 0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                silent_since = silent_since or time.monotonic()
                if time.monotonic() - silent_since < CAMERA_PATIENCE_SECONDS:
                    time.sleep(0.05)
                    continue
                if reopens == CAMERA_REOPENS:
                    log.error("The webcam stopped and could not be reopened.")
                    return 1
                reopens += 1
                log.warning("No frames from the webcam; reopening it (%d of %d).", reopens,
                            CAMERA_REOPENS)
                camera.release()
                time.sleep(CAMERA_PATIENCE_SECONDS)
                try:
                    camera = _open_camera(args.camera)
                except RuntimeError as exc:
                    log.warning("%s", exc)
                silent_since = time.monotonic()
                continue
            silent_since, reopens = None, 0
            try:
                results = pipeline.process(frame)
            except sqlite3.OperationalError as exc:  # e.g. locked by a long backup
                log.warning("Database busy, frame skipped: %s", exc)
                continue
            for result in results:
                x, y, w, h = (int(v) for v in result.box)
                good = result.status in ("marked", "already_present")
                bad = result.status in ("unknown", "failed_liveness", "locked")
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
    count = _database(settings).export_csv(destination, actor="cli")
    print(f"Exported {count} attendance record(s) to {destination}")
    return 0


def cmd_list(args, settings: Settings) -> int:
    people = _database(settings).people()
    if not people:
        print("Nobody is enrolled.")
    for person in people:
        models = ", ".join(person["models"]) or "no face data"
        consent = ("consent recorded" if person["consent_at"]
                   else "consent not recorded" if person["models"] else "marked by hand")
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
    if not _database(settings).delete_person(args.name, actor="cli"):
        print(f"No person named {args.name!r}.")
        return 1
    print(f"Erased {args.name!r}.")
    return 0


def cmd_add_person(args, settings: Settings) -> int:
    _database(settings).add_person(args.name, actor="cli")
    print(f"Added {args.name!r} without face data. Record them with: "
          f"python app.py mark --name {args.name!r}")
    return 0


def cmd_remove_face(args, settings: Settings) -> int:
    if not _database(settings).remove_face(args.name, actor="cli"):
        print(f"No person named {args.name!r}.")
        return 1
    print(f"Erased the face data of {args.name!r}. Their attendance is kept; mark it by hand.")
    return 0


def _moment(args) -> datetime:
    """--date and --time, each defaulting to now."""
    now = datetime.now()
    try:
        day = date.fromisoformat(args.date) if args.date else now.date()
        clock = datetime.strptime(args.time, "%H:%M").time() if args.time else now.time()
    except ValueError:
        raise ValueError("Use --date YYYY-MM-DD and --time HH:MM.") from None
    return datetime.combine(day, clock)


def cmd_mark(args, settings: Settings) -> int:
    when = _moment(args)
    added = _database(settings).mark_by_hand(args.name, when, args.reason, actor="cli")
    print(f"Marked {args.name!r} present on {when.date()}." if added
          else f"{args.name!r} already has a record on {when.date()}.")
    return 0


def cmd_unmark(args, settings: Settings) -> int:
    day = _moment(args).date()
    if not _database(settings).unmark(args.name, day, args.reason, actor="cli"):
        print(f"{args.name!r} has no record on {day}.")
        return 1
    print(f"Removed the record of {args.name!r} on {day}.")
    return 0


def cmd_history(args, settings: Settings) -> int:
    for entry in _database(settings).log_entries(args.limit):
        who = entry["name"] or (f"#{entry['person_id']}" if entry["person_id"] else "")
        print(f"{entry['at']}  {entry['actor']:4s} {entry['action']:11s} {who}  "
              f"{entry['detail'] or ''}".rstrip())
    return 0


def cmd_backup(args, settings: Settings) -> int:
    destination = args.output or f"attendance-backup-{datetime.now():%Y%m%d-%H%M%S}.db"
    path = _database(settings).backup(Path(destination), actor="cli")
    print(f"Backed up to {path}")
    print("It holds names and face data: keep it as safe as the original, and delete it when "
          "no longer needed.")
    return 0


def cmd_restore(args, settings: Settings) -> int:
    if not args.yes:
        try:
            answer = input(f"Replace the current database with {args.backup}? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            print("Nothing was changed.")
            return 1
    report = _database(settings).restore(args.backup, actor="cli")
    print(f"Restored. The database as it was is at {report['previous']}")
    if report["erased_again"]:
        print(f"{report['erased_again']} person(s) erased since that backup were erased again.")
    return 0


def cmd_purge(args, settings: Settings) -> int:
    if args.older_than < 1:
        raise ValueError("--older-than is a number of days, at least 1.")
    before = date.today() - timedelta(days=args.older_than)
    if not args.yes:
        try:
            answer = input(f"Permanently delete attendance from before {before}? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            print("Nothing was deleted.")
            return 1
    count = _database(settings).purge_attendance(before, actor="cli")
    print(f"Deleted {count} record(s) from before {before}.")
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


def cmd_evaluate(args, settings: Settings) -> int:
    """Measure false rejects and false accepts on a folder of consented photos."""
    from . import evaluation

    embedder = factory.make_embedder(settings, args.backend)
    threshold = factory.settings_threshold(settings, args.backend)
    threshold = embedder.default_threshold if threshold is None else threshold
    margin = settings.match_margin if embedder.metric == "cosine" else 0.0
    photos = evaluation.load_photos(args.data, factory.make_detector(settings), embedder,
                                    args.enroll or settings.enroll_samples)
    report = {"model": embedder.name,
              **evaluation.evaluate(photos, embedder.metric, threshold, margin)}
    print(f"model {embedder.name}")
    print(evaluation.format_report(report))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved counts (no names or photos) to {args.output}")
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
    settings.backend = args.backend or settings.backend
    if args.quality_gate:
        settings.quality_gate = args.quality_gate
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
        sub.add_argument("--backend", help=factory.BACKEND_HELP + "; also SA_BACKEND")

    def add_gate(sub):
        sub.add_argument("--quality-gate", metavar="MODEL",
                         help="Refuse unclear faces with a model from train-quality")

    def add_face_data(sub, layout="Folder of consented photos: <person>/<photo>.jpg"):
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--data", type=Path, help=layout)
        source.add_argument("--synthetic", action="store_true",
                            help="Use drawn faces, to try the pipeline without real data")
        sub.add_argument("--quick", action="store_true", help="Smaller drawn-face set")
        sub.add_argument("--seed", type=int, default=0)

    add("download-models", cmd_download_models, "Fetch the pretrained face models")

    sub = add("finetune", cmd_finetune, "Train a face embedder (data-parallel if asked)")
    add_face_data(sub)
    sub.add_argument("--backbone", default="resnet_nano",
                     help="resnet_nano, efficientnet_nano, convnext_nano, vit_nano, ...")
    sub.add_argument("--epochs", type=int, default=15)
    sub.add_argument("--batch-size", type=int, default=128, help="Across all processes")
    sub.add_argument("--processes", type=int, default=1,
                     help="DistributedDataParallel processes on this machine")
    sub.add_argument("--image-size", type=int, default=64)
    sub.add_argument("--init", type=Path, help="Start from an earlier checkpoint's backbone")

    sub = add("optimize", cmd_optimize, "Export a trained embedder to ONNX and INT8")
    add_face_data(sub)
    sub.add_argument("--checkpoint", type=Path, help="Default: the production checkpoint")
    sub.add_argument("--prune", type=float, default=0.0, help="Share of weights to zero, 0-1")
    sub.add_argument("--distill", action="store_true", help="Teach a smaller network first")
    sub.add_argument("--no-int8", action="store_true")
    sub.add_argument("--max-loss", type=float, default=0.1, metavar="POINTS",
                     help="Percentage points of error rate a smaller model may lose "
                          "(default 0.1)")

    add("models", cmd_models, "List trained embedders and which one is in production")

    sub = add("train-quality", cmd_train_quality, "Train a generative face-quality gate")
    add_face_data(sub)
    sub.add_argument("--model", default="realnvp",
                     help="vae, gan, diffusion, latent_diffusion, flow_matching, "
                          "realnvp (default) or vqvae")
    sub.add_argument("--steps", type=int, default=1500)
    sub.add_argument("--device", default="auto")

    sub = add("train-search", cmd_train_search, "Train image-text search on captioned photos")
    add_face_data(sub, "Folder of consented photos and a captions.tsv: <path><TAB><description>")
    sub.add_argument("--epochs", type=int, default=14)
    sub.add_argument("--device", default="auto")

    sub = add("search", cmd_search, "Rank a folder of photos against a description")
    sub.add_argument("query", nargs="+", help='e.g. "a face with glasses and red hair"')
    sub.add_argument("--photos", type=Path, required=True, help="Folder to search")
    sub.add_argument("--top", type=int, default=5)

    sub = add("demo-photos", cmd_demo_photos, "Write drawn faces to try the search on")
    sub.add_argument("--out", type=Path, required=True)
    sub.add_argument("--count", type=int, default=40)

    sub = add("audit", cmd_audit, "Look for duplicate enrollments and wrong face samples")
    sub.add_argument("--method", help="threshold, mlp, gcn, sage (default) or gat")
    add_backend(sub)

    sub = add("forecast", cmd_forecast, "Who is likely to be absent next school day")
    sub.add_argument("--date", help="YYYY-MM-DD; default: the next weekday")
    sub.add_argument("--top", type=int, default=10)

    sub = add("enroll", cmd_enroll, "Enroll one person")
    sub.add_argument("--name", required=True, help="Person's full name")
    sub.add_argument("--camera", type=int, default=0, help="Webcam device index")
    sub.add_argument("--samples", type=int, help="Samples to capture (default 5)")
    sub.add_argument("--images", nargs="+", type=Path, help="Enroll from image files instead")
    sub.add_argument("--consent", action="store_true", help="Record that consent was given")
    sub.add_argument("--allow-duplicate", action="store_true",
                     help="Allow a face that resembles another enrolled person (twins)")
    add_backend(sub)
    add_gate(sub)

    sub = add("run", cmd_run, "Recognize people and mark attendance")
    sub.add_argument("--camera", type=int, default=0, help="Webcam device index")
    sub.add_argument("--liveness", action="store_true",
                     help="Require a head-turn challenge before marking")
    add_backend(sub)
    add_gate(sub)

    sub = add("export", cmd_export, "Export attendance to CSV")
    sub.add_argument("--output", default="attendance.csv", help="Output CSV path")

    add("list", cmd_list, "List enrolled people")

    sub = add("delete", cmd_delete, "Erase a person and all their data")
    sub.add_argument("--name", required=True)
    sub.add_argument("--yes", action="store_true", help="Do not ask for confirmation")

    sub = add("add-person", cmd_add_person, "Register someone without face data")
    sub.add_argument("--name", required=True, help="Person's full name")

    sub = add("remove-face", cmd_remove_face, "Erase someone's face data, keep their record")
    sub.add_argument("--name", required=True)

    for name, handler, help_text in (("mark", cmd_mark, "Record attendance by hand"),
                                     ("unmark", cmd_unmark, "Remove a wrong record")):
        sub = add(name, handler, help_text)
        sub.add_argument("--name", required=True)
        sub.add_argument("--date", help="YYYY-MM-DD; default: today")
        sub.add_argument("--time", help="HH:MM; default: now")
        sub.add_argument("--reason", default="", help="Kept in the history")

    sub = add("history", cmd_history, "Show who was added, erased or marked by hand")
    sub.add_argument("--limit", type=int, default=50)

    sub = add("backup", cmd_backup, "Copy the database safely, even while it is in use")
    sub.add_argument("--output", help="Default: attendance-backup-<time>.db")

    sub = add("restore", cmd_restore, "Replace the database with a backup")
    sub.add_argument("backup", type=Path)
    sub.add_argument("--yes", action="store_true", help="Do not ask for confirmation")

    sub = add("purge", cmd_purge, "Delete old attendance, for a retention limit")
    sub.add_argument("--older-than", type=int, required=True, metavar="DAYS")
    sub.add_argument("--yes", action="store_true", help="Do not ask for confirmation")

    sub = add("calibrate", cmd_calibrate, "Suggest a match threshold from enrolled faces")
    add_backend(sub)

    sub = add("evaluate", cmd_evaluate, "Measure false accepts and rejects on consented photos")
    sub.add_argument("--data", type=Path, required=True,
                     help="<person>/<photo>, plus <person>/<condition>/<photo> to compare")
    sub.add_argument("--enroll", type=int, help="Photos per person used to enroll (default 5)")
    sub.add_argument("--output", type=Path, help="Also save the counts as JSON")
    add_backend(sub)

    sub = add("drift", cmd_drift, "Check whether recent match scores have shifted")
    sub.add_argument("--recent-days", type=int, default=7)
    sub.add_argument("--reference-days", type=int, default=30)

    sub = add("train-liveness", cmd_train_liveness, "Train the temporal liveness model")
    sub.add_argument("--epochs", type=int, default=30)

    sub = add("serve", cmd_serve, "Run the HTTP API and dashboard")
    sub.add_argument("--host", default="127.0.0.1")
    sub.add_argument("--port", type=int, default=8000)
    add_backend(sub)
    add_gate(sub)

    add("mcp", cmd_mcp, "Run the read-only MCP server for AI assistants")

    sub = add("ask", cmd_ask, "Ask a question about attendance")
    sub.add_argument("question", nargs="+")
    sub.add_argument("--claude", action="store_true",
                     help="Answer with Claude; sends the question, names and dates to the API")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    try:
        return args.handler(args, Settings())
    except UnknownPerson as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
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
