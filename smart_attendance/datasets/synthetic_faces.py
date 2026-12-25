"""Procedurally drawn cartoon faces with stable identities and random nuisances.

They exist so that every training script runs offline without anybody's biometric
data. They are far easier than real faces: scores on them show that the code learns,
never how accurate a model would be on people.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

HAIR = {"black": (30, 25, 22), "brown": (110, 70, 40), "blond": (225, 195, 110),
        "red": (170, 70, 35), "grey": (165, 165, 165)}
BACKGROUNDS = {"blue": (90, 130, 200), "green": (100, 165, 110), "red": (190, 90, 90),
               "grey": (150, 150, 155), "yellow": (215, 200, 100)}
ATTRIBUTE_NAMES = (
    *(f"hair_{c}" for c in HAIR), "glasses", "beard", "hat", "smiling",
    *(f"background_{c}" for c in BACKGROUNDS),
)
_CANVAS = 128


@dataclass(frozen=True)
class Identity:
    skin: tuple[int, int, int]
    face_width: float
    face_height: float
    eye_gap: float
    eye_y: float
    eye_size: float
    eye_color: tuple[int, int, int]
    brow_thickness: int
    brow_tilt: float
    nose_length: float
    nose_width: float
    mouth_width: float
    mouth_y: float
    lip: tuple[int, int, int]
    hair: str
    hair_style: int
    hair_height: float
    glasses: bool
    beard: bool


def sample_identity(rng: np.random.Generator) -> Identity:
    tone = rng.uniform()
    light, dark = np.array([245, 213, 185]), np.array([105, 70, 48])
    skin = tuple(int(v) for v in light + (dark - light) * tone + rng.normal(0, 6, 3))
    eye = [(70, 45, 30), (45, 85, 140), (55, 110, 70), (40, 30, 25)][rng.integers(4)]
    return Identity(
        skin=skin,
        face_width=rng.uniform(30, 44),
        face_height=rng.uniform(40, 54),
        eye_gap=rng.uniform(11, 20),
        eye_y=rng.uniform(-12, -4),
        eye_size=rng.uniform(3.0, 6.5),
        eye_color=eye,
        brow_thickness=int(rng.integers(1, 5)),
        brow_tilt=rng.uniform(-4, 4),
        nose_length=rng.uniform(9, 19),
        nose_width=rng.uniform(3, 9),
        mouth_width=rng.uniform(9, 21),
        mouth_y=rng.uniform(19, 29),
        lip=(int(rng.integers(130, 200)), int(rng.integers(50, 100)), int(rng.integers(55, 110))),
        hair=list(HAIR)[rng.integers(len(HAIR))],
        hair_style=int(rng.integers(4)),
        hair_height=rng.uniform(10, 22),
        glasses=bool(rng.random() < 0.3),
        beard=bool(rng.random() < 0.25),
    )


def _p(x: float, y: float) -> tuple[int, int]:
    return int(round(x)), int(round(y))


def render(
    identity: Identity, rng: np.random.Generator, size: int = 64, nuisance: float = 1.0
) -> tuple[np.ndarray, dict]:
    """Return an RGB uint8 image and its attributes. ``nuisance`` scales the variation."""
    i = identity
    background = list(BACKGROUNDS)[rng.integers(len(BACKGROUNDS))]
    base = np.clip(np.array(BACKGROUNDS[background]) + rng.normal(0, 10, 3), 0, 255)
    img = np.empty((_CANVAS, _CANVAS, 3), dtype=np.uint8)
    img[:] = base.astype(np.uint8)
    smile = rng.uniform(-0.3, 1.0)
    hat = bool(rng.random() < 0.15 * nuisance)
    turn = rng.uniform(-6, 6) * nuisance  # sideways pose: inner features shift together
    cx, cy = _CANVAS / 2, _CANVAS / 2 + 4
    aa, hair = cv2.LINE_AA, HAIR[i.hair]

    if i.hair_style == 1:  # long hair behind the head
        cv2.ellipse(img, _p(cx, cy + 6), _p(i.face_width + 11, i.face_height + 12), 0, 0, 360,
                    hair, -1, aa)
    for side in (-1, 1):
        cv2.ellipse(img, _p(cx + side * i.face_width, cy - 4), (5, 9), 0, 0, 360, i.skin, -1, aa)
    cv2.ellipse(img, _p(cx, cy), _p(i.face_width, i.face_height), 0, 0, 360, i.skin, -1, aa)
    top = cy - i.face_height
    if i.hair_style in (0, 1):
        cv2.ellipse(img, _p(cx, top + i.hair_height), _p(i.face_width + 2, i.hair_height + 3),
                    0, 180, 360, hair, -1, aa)
    elif i.hair_style == 3:
        for k in np.linspace(-1, 1, 6):
            tip = _p(cx + k * i.face_width, top - 7)
            left = _p(cx + k * i.face_width - 9, top + i.hair_height)
            right = _p(cx + k * i.face_width + 9, top + i.hair_height)
            cv2.fillConvexPoly(img, np.array([tip, left, right]), hair, aa)
    else:  # receding: tufts at the sides only
        for side in (-1, 1):
            cv2.ellipse(img, _p(cx + side * (i.face_width - 3), top + 22), (7, 14), 0, 0, 360,
                        hair, -1, aa)

    if i.beard:
        cv2.ellipse(img, _p(cx + turn * 0.6, cy + i.mouth_y - 2),
                    _p(i.face_width * 0.78, i.face_height - i.mouth_y + 1), 0, 0, 180, hair, -1, aa)

    fx = cx + turn
    for side in (-1, 1):
        ex, ey = fx + side * i.eye_gap, cy + i.eye_y
        cv2.ellipse(img, _p(ex, ey), _p(i.eye_size * 1.45, i.eye_size), 0, 0, 360,
                    (245, 245, 245), -1, aa)
        cv2.circle(img, _p(ex + turn * 0.15, ey), max(1, int(i.eye_size * 0.65)), i.eye_color,
                   -1, aa)
        cv2.line(img, _p(ex - 8, ey - i.eye_size - 4 + side * i.brow_tilt / 2),
                 _p(ex + 8, ey - i.eye_size - 4 - side * i.brow_tilt / 2), hair,
                 i.brow_thickness, aa)
        if i.glasses:
            cv2.circle(img, _p(ex, ey), int(i.eye_size * 1.45) + 4, (25, 25, 30), 2, aa)
    if i.glasses:
        cv2.line(img, _p(fx - i.eye_gap + i.eye_size, cy + i.eye_y),
                 _p(fx + i.eye_gap - i.eye_size, cy + i.eye_y), (25, 25, 30), 2, aa)

    shade = tuple(max(0, c - 40) for c in i.skin)
    nose_top = cy + i.eye_y + 5
    cv2.polylines(img, [np.array([_p(fx, nose_top), _p(fx + turn * 0.5 - i.nose_width,
                  nose_top + i.nose_length), _p(fx + turn * 0.5 + i.nose_width,
                  nose_top + i.nose_length)])], False, shade, 2, aa)
    mouth = cy + i.mouth_y
    curve = np.array(
        [_p(fx + u * i.mouth_width, mouth + smile * 5 * (1 - u * u) - smile * 2.5)
         for u in np.linspace(-1, 1, 12)]
    )
    cv2.polylines(img, [curve], False, i.lip, 3, aa)

    if hat:
        colour = tuple(int(v) for v in rng.integers(20, 235, 3))
        cv2.rectangle(img, _p(cx - i.face_width + 4, top - 18), _p(cx + i.face_width - 4,
                      top + 8), colour, -1, aa)
        cv2.rectangle(img, _p(cx - i.face_width - 8, top + 5), _p(cx + i.face_width + 8,
                      top + 11), colour, -1, aa)

    # Camera nuisances: in-plane motion, lighting, blur and sensor noise.
    matrix = cv2.getRotationMatrix2D((cx, cy), rng.uniform(-10, 10) * nuisance,
                                     1.0 + rng.uniform(-0.12, 0.08) * nuisance)
    matrix[:, 2] += rng.uniform(-6, 6, 2) * nuisance
    img = cv2.warpAffine(img, matrix, (_CANVAS, _CANVAS), borderMode=cv2.BORDER_REPLICATE)
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[-1:1:_CANVAS * 1j, -1:1:_CANVAS * 1j]
    light = 1.0 + nuisance * (
        rng.uniform(-0.25, 0.25) + 0.3 * rng.uniform() * (xx * np.cos(angle) + yy * np.sin(angle))
    )
    out = img.astype(np.float32) * light[..., None]
    if rng.random() < 0.3 * nuisance:
        out = cv2.GaussianBlur(out, (5, 5), rng.uniform(0.6, 1.6))
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    out += rng.normal(0, 5 * nuisance, out.shape)

    attributes = {"hair": i.hair, "glasses": i.glasses, "beard": i.beard, "hat": hat,
                  "smiling": bool(smile > 0.35), "background": background}
    return np.clip(out, 0, 255).astype(np.uint8), attributes


def make_faces(
    identities: int,
    per_identity: int,
    size: int = 64,
    seed: int = 0,
    first_identity: int = 0,
    nuisance: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Images (N, size, size, 3), identity labels and attributes.

    Identity ``k`` looks the same for any ``seed``; disjoint ``first_identity`` ranges
    give disjoint people, which is how open-set evaluation is done.
    """
    images, labels, attributes = [], [], []
    for label in range(identities):
        who = sample_identity(np.random.default_rng(1_000_003 + first_identity + label))
        rng = np.random.default_rng((seed, first_identity + label))
        for _ in range(per_identity):
            image, attribute = render(who, rng, size, nuisance)
            images.append(image)
            labels.append(label)
            attributes.append(attribute)
    return np.stack(images), np.array(labels, dtype=np.int64), attributes


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float in [-1, 1]."""
    return torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def to_images(tensor: torch.Tensor) -> np.ndarray:
    scaled = (tensor.detach().cpu().clamp(-1, 1) + 1) * 127.5
    return scaled.permute(0, 2, 3, 1).round().numpy().astype(np.uint8)


def attribute_vector(attributes: dict) -> np.ndarray:
    on = {f"hair_{attributes['hair']}", f"background_{attributes['background']}"}
    on.update(k for k in ("glasses", "beard", "hat", "smiling") if attributes[k])
    return np.array([name in on for name in ATTRIBUTE_NAMES], dtype=np.float32)


def caption(attributes: dict, rng: np.random.Generator | None = None) -> str:
    mood = "smiling" if attributes["smiling"] else "serious"
    extras = [name for key, name in (("glasses", "glasses"), ("beard", "a beard"),
                                     ("hat", "a hat")) if attributes[key]]
    details = f"{attributes['hair']} hair" + "".join(f" and {e}" for e in extras)
    if rng is not None and rng.random() < 0.5:
        return f"{attributes['background']} background, a {mood} person with {details}"
    return f"a {mood} face with {details} on a {attributes['background']} background"


def save_grid(images: np.ndarray, path, columns: int = 8, scale: int = 2) -> None:
    """Write a PNG contact sheet of RGB images."""
    count, height, width = images.shape[:3]
    rows = int(np.ceil(count / columns))
    sheet = np.full((rows * (height + 2), columns * (width + 2), 3), 255, np.uint8)
    for index, image in enumerate(images):
        r, c = divmod(index, columns)
        sheet[r * (height + 2) : r * (height + 2) + height,
              c * (width + 2) : c * (width + 2) + width] = image
    sheet = cv2.resize(sheet, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
