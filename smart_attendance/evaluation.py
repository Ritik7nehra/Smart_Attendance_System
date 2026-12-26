"""How often the recognizer is wrong, measured on photos you have permission to use.

Folder layout::

    <person>/<photo>              the first few by name enroll, the rest are tested
    <person>/enroll/<photo>       if this folder exists, these enroll instead
    <person>/<condition>/<photo>  tested, and reported under that condition

Each tested photo is judged the way the app decides (best template, threshold, margin):

* **enrolled**: the person is in the gallery. The answer can be right, no name, or the
  wrong name.
* **stranger**: the same photo with that person taken out of the gallery. Any name given
  is a false accept.

The report holds counts only: no names, file paths or face data.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import cv2
import numpy as np

from .datasets.folder import EXTENSIONS
from .db import GalleryEntry
from .vision.matcher import Gallery
from .vision.quality import assess

SWEEP = (-0.10, -0.05, 0.0, 0.05, 0.10)
FEW_PEOPLE = 30


@dataclass
class Probe:
    person: int
    condition: str
    vector: np.ndarray


@dataclass
class Photos:
    templates: list[GalleryEntry]
    probes: list[Probe]
    unusable_templates: int  # enrollment photos the app would have refused
    no_face: dict[str, int]  # tested photos without exactly one face, by condition
    conditions: dict[str, int]  # tested photos in all, by condition


def _images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def _face(path: Path, detector):
    image = cv2.imread(str(path))
    faces = [] if image is None else detector.detect(image)
    return (image, faces[0]) if len(faces) == 1 else (None, None)


def load_photos(root: Path, detector, embedder, enroll: int = 5) -> Photos:
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"No folder at {root}")
    if enroll < 1:
        raise ValueError("Enrollment needs at least one photo per person.")
    found = Photos([], [], 0, {}, {})
    enrolled = 0
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        loose = _images(directory)
        reference = directory / "enroll"
        if reference.is_dir():
            templates, tests = _images(reference), [("default", p) for p in loose]
        else:
            templates, tests = loose[:enroll], [("default", p) for p in loose[enroll:]]
        for folder in sorted(p for p in directory.iterdir() if p.is_dir() and p != reference):
            tests += [(folder.name, p) for p in _images(folder)]

        vectors = []
        for path in templates:
            image, face = _face(path, detector)
            if face is None or not assess(image, face).ok:  # as strict as enrollment
                found.unusable_templates += 1
                continue
            vectors.append(embedder.embed(image, face))
        if not vectors:
            continue  # nobody to test against
        found.templates += [GalleryEntry(enrolled, str(enrolled), v) for v in vectors]
        for condition, path in tests:
            found.conditions[condition] = found.conditions.get(condition, 0) + 1
            image, face = _face(path, detector)
            if face is None:
                found.no_face[condition] = found.no_face.get(condition, 0) + 1
                continue
            found.probes.append(Probe(enrolled, condition, embedder.embed(image, face)))
        enrolled += 1
    if enrolled < 2:
        raise ValueError("Needs at least two people with usable enrollment photos.")
    if not found.probes:
        raise ValueError("No photos left to test. Add more per person than are used to enroll.")
    return found


def wilson(errors: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """95% interval for an error rate. Unlike the plain one, it stays sensible at zero."""
    if not trials:
        return 0.0, 1.0
    p = errors / trials
    scale = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / scale
    half = z * sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(outcomes: list[tuple[int, bool]]) -> dict:
    """From (person, was it an error) pairs."""
    errors = sum(wrong for _, wrong in outcomes)
    low, high = wilson(errors, len(outcomes))
    return {
        "errors": errors,
        "trials": len(outcomes),
        "rate": errors / len(outcomes) if outcomes else None,
        "low": low,
        "high": high,
        "people_with_errors": len({person for person, wrong in outcomes if wrong}),
    }


def _judge(photos: Photos, metric: str, threshold: float, margin: float):
    """For every probe: (probe, matched id when enrolled, matched id as a stranger)."""
    def gallery(entries):
        return Gallery(entries, metric=metric, threshold=threshold, margin=margin)

    everyone = gallery(photos.templates)
    without = {person: gallery([t for t in photos.templates if t.person_id != person])
               for person in {p.person for p in photos.probes}}
    return [(probe, everyone.match(probe.vector).person_id,
             without[probe.person].match(probe.vector).person_id) for probe in photos.probes]


def _group(judged) -> dict:
    return {
        "no_name": _rate([(p.person, known is None) for p, known, _ in judged]),
        "wrong_name": _rate([(p.person, known not in (None, p.person))
                             for p, known, _ in judged]),
        "stranger_accepted": _rate([(p.person, other is not None) for p, _, other in judged]),
    }


def evaluate(photos: Photos, metric: str, threshold: float, margin: float) -> dict:
    judged = _judge(photos, metric, threshold, margin)
    by_condition = {}
    for condition in sorted(photos.conditions):
        group = _group([j for j in judged if j[0].condition == condition])
        group["photos"] = photos.conditions[condition]
        group["no_face"] = photos.no_face.get(condition, 0)
        by_condition[condition] = group
    sweep = []
    for step in SWEEP:
        other = _group(_judge(photos, metric, threshold + step, margin))
        sweep.append({"threshold": round(threshold + step, 4), **other})
    return {
        "threshold": threshold,
        "margin": margin,
        "people": len({t.person_id for t in photos.templates}),
        "enrollment_photos": len(photos.templates),
        "enrollment_photos_refused": photos.unusable_templates,
        "tested_photos": sum(photos.conditions.values()),
        "no_face": sum(photos.no_face.values()),
        "all": _group(judged),
        "conditions": by_condition,
        "sweep": sweep,
    }


def _cell(rate: dict) -> str:
    if rate["rate"] is None:
        return "-"
    return (f"{rate['errors']}/{rate['trials']} = {rate['rate']:.1%} "
            f"({rate['low']:.1%} to {rate['high']:.1%})")


def format_report(report: dict) -> str:
    lines = [
        f"threshold {report['threshold']:.3f}, margin {report['margin']:.3f}",
        f"{report['people']} people, {report['enrollment_photos']} enrollment photos "
        f"({report['enrollment_photos_refused']} refused), {report['tested_photos']} tested "
        f"({report['no_face']} without exactly one face)",
        "",
        "Errors, with 95% intervals:",
    ]
    for label, group in [("all", report["all"]), *report["conditions"].items()]:
        lines += [
            f"  {label}",
            f"    enrolled, no name     {_cell(group['no_name'])}",
            f"    enrolled, wrong name  {_cell(group['wrong_name'])}",
            f"    stranger given a name {_cell(group['stranger_accepted'])}",
        ]
    lines += ["", "At other thresholds (no name / stranger given a name):"]
    for row in report["sweep"]:
        lines.append(f"  {row['threshold']:.3f}   {row['no_name']['rate']:6.1%}   "
                     f"{row['stranger_accepted']['rate']:6.1%}")
    lines += [
        "",
        "The intervals treat photos as independent; several of one person are not, so the "
        "real uncertainty is wider.",
        "A threshold picked from this table needs checking on photos it was not picked on.",
    ]
    if report["people"] < FEW_PEOPLE:
        lines.append(f"With {report['people']} people these figures say little about how it "
                     "will do for anyone else.")
    return "\n".join(lines)
