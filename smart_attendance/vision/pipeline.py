"""Frame-by-frame attendance: detect, track, recognise, check liveness, record."""
from __future__ import annotations

import logging
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from ..db import Database, UnknownPerson
from .detector import Face
from .embedders import Embedder
from .liveness import LivenessChallenge
from .matcher import Gallery, Match
from .quality import yaw_proxy
from .tracker import IoUTracker

LOOK_AHEAD_YAW = 0.15
log = logging.getLogger(__name__)


@dataclass
class FaceResult:
    box: tuple[float, float, float, float]
    name: str | None
    score: float
    # unknown | verifying | unclear | look_ahead | turn_left | turn_right | confirm |
    # marked | already_present | failed_liveness | locked
    status: str
    track_id: int


@dataclass
class _Track:
    votes: deque = field(default_factory=lambda: deque(maxlen=5))
    person_id: int | None = None  # locked once enough frames agree
    name: str | None = None
    challenge: LivenessChallenge | None = None
    status: str = "verifying"
    done: bool = False
    failed_frames: int = 0
    embedding: np.ndarray | None = None  # of the last frame that was used
    odd_frames: int = 0  # in a row, unlike that one


def load_gallery(
    db: Database, embedder: Embedder, threshold: float | None, margin: float
) -> Gallery:
    revision = db.revision()  # read first: a change made meanwhile shows up as newer
    gallery = Gallery(
        db.gallery(embedder.name),
        metric=embedder.metric,
        threshold=embedder.default_threshold if threshold is None else threshold,
        margin=margin if embedder.metric == "cosine" else 0.0,
    )
    gallery.revision = revision
    return gallery


class AttendancePipeline:
    """An identity must win ``min_votes`` of the last five frames before it counts.

    With liveness on, attendance is recorded only after the head-turn challenge *and*
    a fresh frontal match to the same person afterwards. A frame whose face does not
    resemble the previous one is ignored, and two in a row start the track over, so nobody
    can begin with someone's photo, do the head turn themselves and swap the photo back.

    The gallery is loaded again when faces or names change in the database, so someone
    erased while the camera is running stops being recognised.
    """

    def __init__(
        self,
        db: Database,
        detector,
        embedder: Embedder,
        gallery: Gallery,
        liveness: bool = False,
        liveness_model=None,
        min_votes: int = 3,
        source: str = "camera",
        clock: Callable[[], datetime] = datetime.now,
        challenge_factory: Callable[[], LivenessChallenge] | None = None,
        gate=None,
        refresh_seconds: float = 1.0,
        max_failures: int = 3,
        lockout_seconds: float = 300.0,
        timer: Callable[[], float] = time.monotonic,
    ):
        self.gate = gate  # an optional generative QualityModel
        self.db = db
        self.detector = detector
        self.embedder = embedder
        self.gallery = gallery
        self.liveness = liveness
        self.min_votes = min_votes
        self.source = source
        self.clock = clock
        self._challenge_factory = challenge_factory or (
            lambda: LivenessChallenge(model=liveness_model)
        )
        self._tracker = IoUTracker()
        self._tracks: dict[int, _Track] = {}
        self.refresh_seconds = refresh_seconds
        self._next_refresh = 0.0
        # Failed head-turn checks by person, not by track: taking a photo out of view and
        # putting it back must not buy more tries.
        self.max_failures = max_failures
        self.lockout_seconds = lockout_seconds
        self._timer = timer
        self._failures: dict[int, list[float]] = {}

    def _locked(self, person_id: int) -> bool:
        since = self._timer() - self.lockout_seconds
        recent = [t for t in self._failures.get(person_id, []) if t > since]
        self._failures[person_id] = recent
        return len(recent) >= self.max_failures

    def _failed(self, track: _Track) -> None:
        track.status = "failed_liveness"
        self._failures.setdefault(track.person_id, []).append(self._timer())
        if self._locked(track.person_id):
            track.status = "locked"
            log.warning("Liveness failed %d times for person #%d; no more tries for %.0f s.",
                        self.max_failures, track.person_id, self.lockout_seconds)
            self.db.log(self.source, "liveness-lock", person_id=track.person_id)

    def refresh(self) -> bool:
        """Reload the gallery if the stored faces changed. True if it did; every face in
        view is then recognised from scratch."""
        self._next_refresh = time.monotonic() + self.refresh_seconds
        if self.db.revision() == self.gallery.revision:
            return False
        old = self.gallery
        threshold = old.min_score if old.metric == "cosine" else -old.min_score
        self.gallery = load_gallery(self.db, self.embedder, threshold, old.margin)
        for track in self._tracks.values():
            self._reset(track)
            track.votes.clear()
            track.embedding = None
            track.odd_frames = 0
        log.info("Reloaded the gallery: %d people", len(self.gallery))
        return True

    def process(self, frame: np.ndarray) -> list[FaceResult]:
        if time.monotonic() >= self._next_refresh:
            self.refresh()
        faces = self.detector.detect(frame)
        ids = self._tracker.update([f.box for f in faces])
        self._tracks = {k: v for k, v in self._tracks.items() if k in self._tracker.active}
        results = []
        for face, track_id in zip(faces, ids):
            track = self._tracks.setdefault(track_id, _Track())
            if self._unclear(frame, face):  # no vote and no progress from this frame
                status = track.status if track.done else "unclear"
                results.append(FaceResult(face.box, track.name, float("nan"), status, track_id))
                continue
            embedding = self.embedder.embed(frame, face)
            match = self.gallery.match(embedding)
            odd = track.embedding is not None and not self.gallery.similar(track.embedding,
                                                                           embedding)
            track.odd_frames = track.odd_frames + 1 if odd else 0
            if track.odd_frames != 1:  # a single odd frame (blur, a hand) counts for nothing
                if odd:
                    self._reset(track)
                    track.votes.clear()
                    track.odd_frames = 0
                track.embedding = embedding
                self._advance(track, face, match)
            results.append(
                FaceResult(face.box, track.name, match.score, track.status, track_id)
            )
        return results

    def _unclear(self, frame: np.ndarray, face: Face) -> bool:
        """Only frontal faces are judged: the gate has not learned turned heads, and the
        liveness challenge needs them."""
        if self.gate is None or abs(yaw_proxy(face.landmarks)) > LOOK_AHEAD_YAW:
            return False
        return self.gate.unusual(frame, face)

    def _advance(self, track: _Track, face: Face, match: Match) -> None:
        track.votes.append(match.person_id)
        leader, count = Counter(track.votes).most_common(1)[0]

        # A confident, repeated match to someone else means the face changed: start over.
        if track.person_id is not None and leader not in (None, track.person_id) \
                and count >= self.min_votes:
            self._reset(track)

        if track.person_id is None:
            if leader is None or count < self.min_votes:
                track.status = "unknown" if len(track.votes) >= self.min_votes else "verifying"
                return
            track.person_id = leader
            track.name = self.gallery.names[self.gallery.ids.index(leader)]

        if track.done:
            track.status = "already_present"
            return

        if not self.liveness:
            self._record(track, match.score, None)
            return

        if self._locked(track.person_id):
            track.status = "locked"
            return
        if track.status == "locked":  # the lockout has ended
            self._reset(track)
            return
        if track.status == "failed_liveness":
            track.failed_frames += 1
            if track.failed_frames > 60:
                self._reset(track)
            return
        if track.challenge is None:
            track.challenge = self._challenge_factory()
        state = track.challenge.update(face.landmarks)
        if state == "failed":
            self._failed(track)
        elif state == "passed":
            frontal = abs(yaw_proxy(face.landmarks)) <= LOOK_AHEAD_YAW
            if frontal and match.person_id == track.person_id:
                self._record(track, match.score, track.challenge.score)
            else:
                track.status = "confirm"
        else:
            track.status = state

    def _record(self, track: _Track, score: float, liveness: float | None) -> None:
        if self.refresh():  # never record from a gallery that is out of date
            return
        try:
            added = self.db.mark_attendance(
                track.person_id, score, liveness, self.source, self.clock()
            )
        except UnknownPerson:  # erased in the instant since the check above
            self._reset(track)
            return
        self._failures.pop(track.person_id, None)
        track.done = True
        track.status = "marked" if added else "already_present"

    def _reset(self, track: _Track) -> None:
        track.person_id = None
        track.name = None
        track.challenge = None
        track.done = False
        track.failed_frames = 0
        track.status = "verifying"
