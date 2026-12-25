import random

import numpy as np
import pytest

from smart_attendance import zoo
from smart_attendance.config import PROJECT_DIR
from smart_attendance.db import GalleryEntry
from smart_attendance.vision.alignment import ARCFACE_TEMPLATE, similarity_transform
from smart_attendance.vision.enrollment import EnrollmentSession
from smart_attendance.vision.liveness import (
    FEATURE_DIM,
    LivenessChallenge,
    features,
    geometric_score,
    simulate,
    simulate_dataset,
)
from smart_attendance.vision.matcher import Gallery
from smart_attendance.vision.pipeline import AttendancePipeline, load_gallery
from smart_attendance.vision.quality import assess, yaw_proxy
from smart_attendance.vision.tracker import IoUTracker

from .conftest import FRONTAL, FakeDetector, FakeEmbedder, enroll, photo


def entry(person_id, vector):
    return GalleryEntry(person_id, f"p{person_id}", np.asarray(vector, np.float32))


def test_gallery_uses_best_template_threshold_and_margin():
    entries = [entry(1, [1, 0, 0]), entry(1, [0, 1, 0]), entry(2, [0, 0, 1])]
    gallery = Gallery(entries, threshold=0.6, margin=0.1)
    assert gallery.match([0.1, 1, 0]).person_id == 1
    assert gallery.match([1, 1, 1]).person_id is None  # below threshold
    assert gallery.match([0, 1, 0.99]).person_id is None  # two people too close
    assert not Gallery([], threshold=0.6).match([1, 0, 0]).known


def test_euclidean_gallery_treats_threshold_as_a_distance():
    gallery = Gallery([entry(1, [0.0, 0.0])], metric="euclidean", threshold=0.5)
    assert gallery.match([0.3, 0.0]).known
    assert not gallery.match([0.9, 0.0]).known


def test_tracker_keeps_ids_and_expires_lost_tracks():
    tracker = IoUTracker(max_missed=1)
    a, b = (0, 0, 10, 10), (100, 100, 10, 10)
    assert tracker.update([a, b]) == [0, 1]
    assert tracker.update([(101, 100, 10, 10), (1, 0, 10, 10)]) == [1, 0]
    tracker.update([]), tracker.update([])
    assert tracker.update([a]) == [2]


def test_similarity_transform_recovers_rotation_scale_and_shift():
    angle, scale, shift = 0.4, 2.5, np.array([30.0, -12.0])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = scale * ARCFACE_TEMPLATE @ rotation.T + shift
    matrix = similarity_transform(moved, ARCFACE_TEMPLATE)
    restored = moved @ matrix[:, :2].T + matrix[:, 2]
    np.testing.assert_allclose(restored, ARCFACE_TEMPLATE, atol=1e-3)


def test_yaw_proxy_sign_follows_the_nose():
    turned = FRONTAL.copy()
    turned[2, 0] += 10
    assert abs(yaw_proxy(FRONTAL)) < 0.01
    assert yaw_proxy(turned) > 0.2


def test_quality_gate():
    face = FakeDetector().detect(photo("asha"))[0]
    assert assess(photo("asha"), face).ok
    flat = np.full((160, 160, 3), 128, np.uint8)
    assert any("blurry" in p for p in assess(flat, face).problems)
    dark = (photo("asha") // 8).astype(np.uint8)
    assert any("lighting" in p for p in assess(dark, face).problems)


def test_enrollment_rejects_mixed_people_and_duplicates(db):
    session = EnrollmentSession(db, FakeDetector(), FakeEmbedder(), "Asha")
    assert session.add(photo("asha", 1))[0]
    assert "earlier samples" in session.add(photo("bilal", 2))[1]
    session.commit(consent=True)
    other = EnrollmentSession(db, FakeDetector(), FakeEmbedder(), "Not Asha")
    accepted, message = other.add(photo("asha", 3))
    assert not accepted and "Asha" in message
    with pytest.raises(ValueError, match="already enrolled"):
        EnrollmentSession(db, FakeDetector(), FakeEmbedder(), "Asha")


# ---------------------------------------------------------------- liveness
def test_liveness_features_and_geometry_separate_live_from_photos():
    x, y, clips = simulate_dataset(200, seed=3)
    assert x.shape == (200, 32, FEATURE_DIM) and np.isfinite(x).all()
    np.testing.assert_allclose(features(clips[0])[0], 0, atol=1e-5)
    scores = np.array([geometric_score(c) for c in clips])
    assert np.median(scores[y == 1]) > 3 * np.median(scores[y == 0])


def run_challenge(live: bool, trials: int = 100) -> float:
    rng = np.random.default_rng(5)
    passed = 0
    for i in range(trials):
        challenge = LivenessChallenge(rng=random.Random(i), timeout_frames=10_000)
        sign = 1 if challenge.directions[0] == "left" else -1
        clip = simulate(rng, live, length=64, turn_radians=sign * rng.uniform(0.38, 0.6))
        for landmarks in clip:
            challenge.update(landmarks)
        passed += challenge.status == "passed"
    return passed / trials


def test_challenge_passes_real_heads_and_stops_turned_photos():
    assert run_challenge(live=True) > 0.85
    assert run_challenge(live=False) < 0.05


def test_swapping_to_a_turned_photo_does_not_pass():
    challenge = LivenessChallenge(rng=random.Random(0), min_yaw_change=0.1)
    turned = FRONTAL.copy()
    turned[2, 0] += 16 if challenge.directions[0] == "left" else -16
    for _ in range(5):
        challenge.update(FRONTAL)
    for _ in range(10):
        challenge.update(turned)  # an instant jump, not a turn
    assert challenge.status != "passed"


def test_challenge_times_out():
    challenge = LivenessChallenge(timeout_frames=5)
    for _ in range(5):
        challenge.update(FRONTAL)
    assert challenge.status == "failed"


# ---------------------------------------------------------------- pipeline
class ScriptedChallenge:
    """Stands in for the real challenge; passes after ``frames`` updates."""

    def __init__(self, frames=2):
        self.left, self.score = frames, 0.9

    def update(self, _):
        self.left -= 1
        return "passed" if self.left <= 0 else "turn_left"


def make_pipeline(db, **kwargs):
    embedder = FakeEmbedder()
    gallery = load_gallery(db, embedder, 0.8, 0.05)
    return AttendancePipeline(db, FakeDetector(), embedder, gallery, **kwargs)


def statuses(pipeline, people):
    return [pipeline.process(photo(p, i))[0].status for i, p in enumerate(people)]


def test_needs_several_agreeing_frames(db):
    enroll(db, "asha")
    pipeline = make_pipeline(db)
    assert statuses(pipeline, ["asha"] * 4) == ["verifying", "verifying", "marked",
                                                "already_present"]
    assert len(db.attendance()) == 1
    assert pipeline.process(photo(None)) == []


def test_stranger_is_never_marked(db):
    enroll(db, "asha")
    assert statuses(make_pipeline(db), ["bilal"] * 6)[-1] == "unknown"
    assert db.attendance() == []


def test_liveness_must_pass_before_marking(db):
    enroll(db, "asha")
    pipeline = make_pipeline(db, liveness=True,
                             challenge_factory=lambda: ScriptedChallenge(3))
    assert statuses(pipeline, ["asha"] * 6)[2:] == ["turn_left", "turn_left", "marked",
                                                    "already_present"]
    assert db.attendance()[0]["liveness"] == pytest.approx(0.9)


def test_another_face_cannot_finish_someone_elses_challenge(db):
    enroll(db, "asha")
    enroll(db, "bilal")
    pipeline = make_pipeline(db, liveness=True,
                             challenge_factory=lambda: ScriptedChallenge(4))
    statuses(pipeline, ["asha"] * 4)  # Asha locked in, challenge under way
    statuses(pipeline, ["bilal", "bilal"])  # Bilal steps in and the challenge "passes"
    assert db.attendance() == []


def test_swapping_faces_mid_challenge_starts_over(db):
    """Photo of Asha, then a stranger's live head turn, then the photo again."""
    enroll(db, "asha")
    pipeline = make_pipeline(db, liveness=True,
                             challenge_factory=lambda: ScriptedChallenge(3))
    statuses(pipeline, ["asha"] * 4)   # the photo locks the identity
    statuses(pipeline, ["chen"] * 2)   # the stranger completes the movement
    statuses(pipeline, ["asha"] * 1)   # the photo comes back for the final check
    assert db.attendance() == []


def test_one_odd_frame_does_not_restart_the_challenge(db):
    enroll(db, "asha")
    pipeline = make_pipeline(db, liveness=True,
                             challenge_factory=lambda: ScriptedChallenge(3))
    statuses(pipeline, ["asha"] * 3 + ["chen"] + ["asha"] * 3)
    assert [r["name"] for r in db.attendance()] == ["Asha"]


# ---------------------------------------------------------------- real models
MODELS = PROJECT_DIR / "data" / "models"
have_models = all((MODELS / m.filename).exists() for m in zoo.ALL_MODELS)


@pytest.mark.skipif(not have_models, reason="run `python app.py download-models` first")
def test_real_models_on_a_public_domain_photo():
    skimage = pytest.importorskip("skimage.data")
    import cv2

    from smart_attendance.vision.detector import YuNetDetector
    from smart_attendance.vision.embedders import SFaceEmbedder

    image = cv2.cvtColor(skimage.astronaut(), cv2.COLOR_RGB2BGR)
    detector = YuNetDetector(MODELS / zoo.YUNET.filename)
    embedder = SFaceEmbedder(MODELS / zoo.SFACE.filename)
    (face,) = detector.detect(image)
    original = embedder.embed(image, face)
    changed = cv2.convertScaleAbs(cv2.flip(image, 1), alpha=0.85, beta=10)
    mirrored = embedder.embed(changed, detector.detect(changed)[0])
    assert original.shape == (128,)
    assert float(original @ mirrored) > 0.6
    assert detector.detect(np.zeros_like(image)) == []
