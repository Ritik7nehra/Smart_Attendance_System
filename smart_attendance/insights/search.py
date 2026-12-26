"""Find the photo that matches a description, with the CLIP-style dual encoder.

It searches only the pictures you hand to it. Attendance data stores no pictures, and
nothing here looks people up in it: searching enrolled people by how they look would be a
privacy problem.

The model knows the words and the kind of picture it was trained on. The quick-start one
learns drawn faces, so its ranking of real photographs means nothing; train it on your
own captioned photos for that.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import TensorDataset

from ..datasets.folder import EXTENSIONS
from ..models.multimodal import DualEncoder, encode_captions
from ..models.tokenizer import BPETokenizer
from ..training.engine import TrainConfig, Trainer
from ..vision.alignment import align_face

SIZE = 64
CONTEXT = 28
MAX_PHOTOS = 5000
CAPTION_FILE = "captions.tsv"


def model_path(directory: Path) -> Path:
    return Path(directory) / "photo_search.pt"


def _tensor(images_rgb: list[np.ndarray]) -> torch.Tensor:
    stacked = np.stack([cv2.resize(i, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                        if i.shape[:2] != (SIZE, SIZE) else i for i in images_rgb])
    return torch.from_numpy(stacked).permute(0, 3, 1, 2).float() / 127.5 - 1.0


class PhotoSearch:
    def __init__(self, model: DualEncoder, tokenizer: BPETokenizer, synthetic: bool):
        self.model, self.tokenizer, self.synthetic = model.eval(), tokenizer, synthetic

    @property
    def crops_faces(self) -> bool:
        """Trained on real photos, it looks at the aligned face; on drawings, at it all."""
        return not self.synthetic

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, images_rgb: list[np.ndarray], captions: list[str], synthetic: bool,
              epochs: int = 14, device: str | torch.device = "cpu",
              seed: int = 0) -> PhotoSearch:
        if len(images_rgb) != len(captions) or len(captions) < 16:
            raise ValueError("Training needs at least 16 photos, each with a description.")
        tokenizer = BPETokenizer.train(captions, 400)
        ids = encode_captions(tokenizer, captions, CONTEXT)
        torch.manual_seed(seed)
        model = DualEncoder(tokenizer.vocab_size, context=CONTEXT)
        config = TrainConfig(epochs=epochs, batch_size=min(128, len(captions)), lr=2e-3,
                             seed=seed)
        Trainer(model, TensorDataset(_tensor(images_rgb), ids), config, device).fit()
        return cls(model.cpu(), tokenizer, synthetic)

    # ------------------------------------------------------------------ search
    def _prepare(self, image_bgr: np.ndarray, detector) -> np.ndarray | None:
        if self.crops_faces:
            faces = detector.detect(image_bgr)
            if len(faces) != 1:
                return None
            image_bgr = align_face(image_bgr, faces[0].landmarks, SIZE)
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    @torch.inference_mode()
    def rank(self, query: str, images_bgr: list[np.ndarray],
             detector=None) -> list[tuple[int, float]]:
        """(index into ``images_bgr``, cosine similarity), best first. Pictures without
        exactly one face are left out when the model looks at faces."""
        query = " ".join(query.split())
        if not query or len(query) > 200:
            raise ValueError("Describe what to look for in at most 200 characters.")
        if self.crops_faces and detector is None:
            raise ValueError("This search model needs the face detector.")
        prepared = [(i, p) for i, image in enumerate(images_bgr)
                    if (p := self._prepare(image, detector)) is not None]
        if not prepared:
            return []
        indices, pictures = zip(*prepared)
        image_vectors = torch.cat([self.model.encode_image(_tensor(list(pictures[i : i + 128])))
                                   for i in range(0, len(pictures), 128)])
        text = self.model.encode_text(encode_captions(self.tokenizer, [query.lower()], CONTEXT))
        scores = (image_vectors @ text[0]).tolist()
        return sorted(zip(indices, scores), key=lambda item: -item[1])

    # ------------------------------------------------------------------ storage
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "merges": self.tokenizer.merges,
                    "synthetic": self.synthetic}, path)

    @classmethod
    def load(cls, path: Path) -> PhotoSearch:
        if not Path(path).exists():
            raise RuntimeError("No photo-search model yet. Run: python app.py train-search "
                               "--synthetic (or --data <folder>)")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        tokenizer = BPETokenizer(saved["merges"])
        model = DualEncoder(tokenizer.vocab_size, context=CONTEXT)
        model.load_state_dict(saved["model"])
        return cls(model, tokenizer, saved["synthetic"])


# ------------------------------------------------------------------ data
def synthetic_pairs(people: int = 500, per_person: int = 16,
                    seed: int = 0) -> tuple[list[np.ndarray], list[str]]:
    from ..datasets.synthetic_faces import caption, make_faces

    images, _, attributes = make_faces(people, per_person, SIZE, seed)
    rng = np.random.default_rng(seed)
    return list(images), [caption(a, rng) for a in attributes]


def captioned_folder(root: Path, detector) -> tuple[list[np.ndarray], list[str]]:
    """Read ``root/captions.tsv`` (``relative/path<TAB>description``) and crop the faces."""
    root = Path(root).resolve()
    listing = root / CAPTION_FILE
    if not listing.exists():
        raise ValueError(f"{listing} is missing: one line per photo, path<TAB>description.")
    images, captions = [], []
    for line in listing.read_text(encoding="utf-8").splitlines():
        name, separator, text = line.partition("\t")
        path = (root / name).resolve()
        if not separator or not text.strip() or not path.is_relative_to(root):
            continue
        image = cv2.imread(str(path))
        faces = [] if image is None else detector.detect(image)
        if len(faces) == 1:
            crop = align_face(image, faces[0].landmarks, SIZE)
            images.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            captions.append(text.strip().lower())
    return images, captions


def photos_in(root: Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"{root} is not a folder.")
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if len(paths) > MAX_PHOTOS:
        raise ValueError(f"Search handles up to {MAX_PHOTOS} photos at a time.")
    return paths


def write_demo_photos(directory: Path, count: int = 40, seed: int = 1) -> int:
    """Drawn faces and their captions, to try search without real photographs."""
    from ..datasets.synthetic_faces import caption, make_faces

    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"{directory} is not empty. Choose a new folder, so no photos or "
                         "captions of yours are overwritten.")
    directory.mkdir(parents=True, exist_ok=True)
    images, _, attributes = make_faces(count, 1, SIZE, seed, first_identity=200_000)
    lines = []
    for index, (image, described) in enumerate(zip(images, attributes)):
        name = f"face_{index:03d}.png"
        cv2.imwrite(str(directory / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        lines.append(f"{name}\t{caption(described)}")
    (directory / CAPTION_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return count
