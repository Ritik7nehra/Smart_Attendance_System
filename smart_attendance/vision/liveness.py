"""Liveness from head motion: a real face has depth, a printed or on-screen photo does not.

Fit the plane-to-plane mapping (homography) from the four eye and mouth points of the
first frame to each later frame, and see where it says the nose should be. On a flat
photo the nose lands there; on a real head the nose sticks out and drifts away
(parallax). A random "turn your head" challenge adds a second hurdle for video replay.

This raises the cost of spoofing; it does not stop 3D masks, deepfake video fed to the
camera, or a replay that happens to turn the requested way. The learned models are
trained only on simulated geometry (below), so test with your own camera before relying
on them.
"""
from __future__ import annotations

import random
from collections import deque

import cv2
import numpy as np

from .quality import yaw_proxy

SEQUENCE_LENGTH = 32
FEATURE_DIM = 8
PARALLAX_THRESHOLD = 0.08
# One frame's landmarks jitter enough to pass for a turn, or for depth. The middle value of
# the last few frames does much less.
SMOOTHING_FRAMES = 5
_PLANE = [0, 1, 3, 4]  # eyes and mouth corners
_NOSE = 2


def _size(points: np.ndarray) -> float:
    return float(np.sqrt(((points - points.mean(0)) ** 2).sum(1).mean())) + 1e-6


def _pitch_proxy(points: np.ndarray) -> float:
    eyes = (points[0] + points[1]) / 2.0
    mouth = (points[3] + points[4]) / 2.0
    axis = mouth - eyes
    span = float(axis @ axis) + 1e-9
    return float((points[_NOSE] - (eyes + mouth) / 2.0) @ axis / span)


def parallax_residual(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Nose position minus where a flat object would put it, in face-size units."""
    matrix = cv2.getPerspectiveTransform(
        reference[_PLANE].astype(np.float32), current[_PLANE].astype(np.float32)
    )
    predicted = cv2.perspectiveTransform(
        reference[_NOSE].reshape(1, 1, 2).astype(np.float32), matrix
    ).reshape(2)
    return (current[_NOSE] - predicted) / _size(current)


def features(sequence: np.ndarray) -> np.ndarray:
    """(T, 5, 2) landmarks -> (T, FEATURE_DIM) motion features relative to frame 0."""
    sequence = np.asarray(sequence, dtype=np.float64)
    reference = sequence[0]
    reference_size = _size(reference)
    out = np.zeros((len(sequence), FEATURE_DIM), dtype=np.float32)
    for t, current in enumerate(sequence):
        residual = np.nan_to_num(parallax_residual(reference, current))
        shift = (current.mean(0) - reference.mean(0)) / reference_size
        eye_ratio = np.linalg.norm(current[1] - current[0]) / (
            np.linalg.norm(current[4] - current[3]) + 1e-6
        )
        base_ratio = np.linalg.norm(reference[1] - reference[0]) / (
            np.linalg.norm(reference[4] - reference[3]) + 1e-6
        )
        out[t] = (
            *np.clip(residual * 5.0, -5, 5),
            (yaw_proxy(current) - yaw_proxy(reference)) * 3.0,
            (_pitch_proxy(current) - _pitch_proxy(reference)) * 3.0,
            *np.clip(shift, -5, 5),
            np.log(_size(current) / reference_size),
            np.clip(eye_ratio - base_ratio, -2, 2),
        )
    return out


def geometric_score(sequence: np.ndarray) -> float:
    """Training-free liveness evidence: the 90th-percentile parallax over the clip."""
    sequence = np.asarray(sequence, dtype=np.float64)
    norms = [
        float(np.linalg.norm(np.nan_to_num(parallax_residual(sequence[0], frame))))
        for frame in sequence[1:]
    ]
    return float(np.percentile(norms, 90)) if norms else 0.0


# ------------------------------------------------------------------ simulation
# A coarse 3D face in millimetres: x right, y down, z away from the camera.
_FACE_3D = np.array(
    [[-32, -32, 0], [32, -32, 0], [0, 6, -28], [-24, 38, -4], [24, 38, -4]], dtype=np.float64
)


def _rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = (
        np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    )
    turn = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])  # +yaw: nose moves image-right
    nod = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    tilt = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return tilt @ nod @ turn


def _smooth_walk(rng: np.random.Generator, length: int, scale: float) -> np.ndarray:
    steps = rng.normal(0.0, scale, size=length)
    walk = np.cumsum(np.convolve(steps, np.ones(5) / 5.0, mode="same"))
    return walk - walk[0]


def simulate(
    rng: np.random.Generator,
    live: bool,
    length: int = SEQUENCE_LENGTH,
    noise_px: float = 0.8,
    turn_radians: float | None = None,
) -> np.ndarray:
    """One (length, 5, 2) landmark clip of a live head, or of a hand-held photo.

    ``turn_radians`` fixes how far the head (or print) turns; positive is to the
    person's left. By default direction and amount are random.
    """
    face = _FACE_3D * rng.uniform(0.88, 1.12, size=3) + rng.normal(0, 1.5, size=(5, 3))
    t = np.linspace(0, 1, length)
    if turn_radians is None:
        turn_radians = rng.choice([-1, 1]) * rng.uniform(0.0, 0.55)
    turn = turn_radians * np.clip(t * rng.uniform(1.0, 2.0), 0, 1)
    yaw = turn + _smooth_walk(rng, length, 0.02)
    pitch = _smooth_walk(rng, length, 0.012)
    roll = _smooth_walk(rng, length, 0.012)
    shift = np.stack(
        [_smooth_walk(rng, length, 3.0), _smooth_walk(rng, length, 3.0),
         _smooth_walk(rng, length, 5.0)],
        axis=1,
    )
    distance = rng.uniform(380.0, 700.0)
    focal = rng.uniform(550.0, 900.0)

    if live:
        points = face
        # Talking and smiling move the mouth corners without any head motion.
        mouth = np.stack([_smooth_walk(rng, length, 0.5), _smooth_walk(rng, length, 0.5)], 1)
    else:
        shot = _rotation(rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
        points = face @ shot.T
        points[:, 2] = 0.0  # printed flat ...
        bend = rng.uniform(-0.002, 0.002) if rng.random() < 0.3 else 0.0
        points[:, 2] = bend * points[:, 0] ** 2  # ... though a hand-held print can curl
        mouth = np.zeros((length, 2))

    clip = np.zeros((length, 5, 2))
    for i in range(length):
        current = points.copy()
        current[3, 0] -= mouth[i, 0]
        current[4, 0] += mouth[i, 0]
        current[[3, 4], 1] += mouth[i, 1]
        camera = current @ _rotation(yaw[i], pitch[i], roll[i]).T
        camera += shift[i] + np.array([0.0, 0.0, distance])
        clip[i] = focal * camera[:, :2] / camera[:, 2:3] + np.array([320.0, 240.0])
    return clip + rng.normal(0.0, noise_px, size=clip.shape)


def simulate_dataset(count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balanced features (N, T, F), labels (1 = live) and raw clips."""
    rng = np.random.default_rng(seed)
    labels = np.arange(count) % 2
    clips = np.stack([simulate(rng, bool(label)) for label in labels])
    return np.stack([features(c) for c in clips]), labels.astype(np.float32), clips


# ------------------------------------------------------------------ runtime
class LivenessChallenge:
    """Watch one tracked face until it completes the requested head turns, or give up.

    Status is ``look_ahead``, ``turn_left``, ``turn_right``, ``passed`` or ``failed``.
    Each step first needs a roughly frontal pose as its reference. A sudden jump in
    head pose (for example one photo swapped for another) restarts the step.
    """

    def __init__(
        self,
        steps: int = 1,
        min_yaw_change: float = 0.15,
        max_step: float = 0.15,
        frontal_yaw: float = 0.12,
        timeout_frames: int = 150,
        threshold: float = PARALLAX_THRESHOLD,
        model=None,
        rng: random.Random | None = None,
        smoothing: int = SMOOTHING_FRAMES,
    ):
        rng = rng or random.SystemRandom()
        self.directions = [rng.choice(("left", "right")) for _ in range(steps)]
        self.min_yaw_change = min_yaw_change
        self.max_step = max_step
        self.frontal_yaw = frontal_yaw
        self.timeout_frames = timeout_frames
        self.threshold = threshold
        self.model = model
        self.smoothing = max(1, smoothing)
        self._raw: deque[np.ndarray] = deque(maxlen=self.smoothing)
        self.score = 0.0
        self.frames = 0
        self._step = 0
        self._reference: np.ndarray | None = None
        self._recent: deque[np.ndarray] = deque(maxlen=SEQUENCE_LENGTH * 2)
        self._previous_yaw: float | None = None
        self._result: str | None = None

    @property
    def status(self) -> str:
        if self._result:
            return self._result
        if self._reference is None:
            return "look_ahead"
        return f"turn_{self.directions[self._step]}"

    def _restart(self) -> None:
        self._reference = None
        self._recent.clear()
        self._raw.clear()

    def _liveness_score(self) -> tuple[float, bool]:
        clip = np.stack([self._reference, *self._recent])
        # Resample to the length the temporal models were trained on.
        picks = np.linspace(0, len(clip) - 1, SEQUENCE_LENGTH).round().astype(int)
        clip = clip[picks]
        parallax = geometric_score(clip)
        if self.model is None:
            return parallax, parallax >= self.threshold
        import torch

        # Scored twice over: on Apple silicon, torch 2.16 fails to run an LSTM on a batch of
        # one ("could not create a primitive"); two copies work.
        batch = torch.from_numpy(features(clip)).unsqueeze(0).repeat(2, 1, 1)
        with torch.inference_mode():
            probability = torch.sigmoid(self.model(batch))[0].item()
        # Both the geometry and the learned model must agree.
        return probability, probability >= 0.5 and parallax >= self.threshold

    def update(self, landmarks: np.ndarray) -> str:
        if self._result:
            return self._result
        self.frames += 1
        landmarks = np.asarray(landmarks, dtype=np.float64)
        yaw = yaw_proxy(landmarks)
        jumped = self._previous_yaw is not None and abs(yaw - self._previous_yaw) > self.max_step
        self._previous_yaw = yaw
        if jumped:
            self._restart()

        if self._reference is None:
            if abs(yaw) <= self.frontal_yaw and not jumped:
                self._reference = landmarks
                self._raw.append(landmarks)
        else:
            self._raw.append(landmarks)
            steady = np.median(np.stack(self._raw), axis=0)
            self._recent.append(steady)
            change = yaw_proxy(steady) - yaw_proxy(self._reference)
            if self.directions[self._step] == "right":
                change = -change
            enough = len(self._recent) >= max(4, self.smoothing)
            if enough and change >= self.min_yaw_change:
                self.score, live = self._liveness_score()
                if live:
                    if self._step + 1 == len(self.directions):
                        self._result = "passed"
                    else:
                        self._step += 1
                        self._restart()
        if not self._result and self.frames >= self.timeout_frames:
            self._result = "failed"
        return self.status
