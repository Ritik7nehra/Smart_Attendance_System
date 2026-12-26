"""Runtime settings, overridable through ``SA_*`` environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def _env_float(name: str, default: float, lowest: float, highest: float) -> float:
    value = os.environ.get(name)
    if not value:
        return default
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, not {value!r}.") from None
    if not lowest <= number <= highest:  # also refuses "nan"
        raise ValueError(f"{name} must be between {lowest} and {highest}, not {value}.")
    return number


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: _env_path("SA_DATA_DIR", PROJECT_DIR / "data"))
    # Cosine-similarity threshold. 0.363 is the value OpenCV publishes for SFace on LFW;
    # calibrate on your own camera with `python app.py calibrate`.
    match_threshold: float = field(
        default_factory=lambda: _env_float("SA_MATCH_THRESHOLD", 0.363, -1.0, 1.0))
    # The best person must beat the runner-up by this much, or the face stays "Unknown".
    match_margin: float = field(
        default_factory=lambda: _env_float("SA_MATCH_MARGIN", 0.04, 0.0, 1.0))
    detector_score: float = field(
        default_factory=lambda: _env_float("SA_DETECTOR_SCORE", 0.8, 0.0, 1.0))
    enroll_samples: int = 5
    # Which face embedding model to use; see factory.BACKEND_HELP.
    backend: str = field(default_factory=lambda: os.environ.get("SA_BACKEND") or "sface")
    # Optional generative face-quality gate: vae, gan, diffusion, ... (empty = off).
    quality_gate: str = field(default_factory=lambda: os.environ.get("SA_QUALITY_GATE", ""))
    # Also give outside models (Claude, MCP clients) the enrollment check and the absence
    # forecast, which are guesses about individuals.
    assistant_insights: bool = field(
        default_factory=lambda: os.environ.get("SA_ASSISTANT_INSIGHTS") == "1")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "attendance.db"

    @property
    def model_dir(self) -> Path:
        return _env_path("SA_MODEL_DIR", self.data_dir / "models")

    @property
    def registry_dir(self) -> Path:
        return self.data_dir / "registry"
