"""Generative models as a face-quality gate: "does this look like the faces I learned?"

Each model learns only good face crops and then measures a new one:

==================  =========================================================
kind                raw measurement
==================  =========================================================
vae                 error after squeezing through one small latent vector
gan                 how fake the discriminator finds it
diffusion           error after partly noising and denoising it (DDPM + DDIM)
latent_diffusion    the same, in a VAE's latent space
flow_matching       error after sending it part of the way back to noise
realnvp             exact negative log-likelihood of its VAE latent
vqvae               the Transformer's surprise at its sequence of image codes
==================  =========================================================

The gate does not simply reject a *high* measurement. Blurred and dark crops are easy to
reconstruct and look likely to these models, so they score *better* than real faces (the
known failure of likelihood-based out-of-distribution detection). The score used here is
the distance from what good faces typically measure, in either direction.

A gate only knows what it was trained on. One trained on the drawn faces is refused by
the app: it would turn every real person away.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from ..training.engine import TrainConfig, Trainer
from ..vision.alignment import align_face
from ..vision.detector import Face
from .autoregressive import VQVAE, TokenPrior
from .diffusion import FlowMatching, GaussianDiffusion, UNet
from .flow import RealNVP
from .gan import Discriminator, train_gan
from .vae import ConvVAE, VectorVAE

KINDS = ("vae", "gan", "diffusion", "latent_diffusion", "flow_matching", "realnvp", "vqvae")
SIZE = 32
_QUANTILE = 0.98  # about 2 % of good faces are turned away
MIN_IMAGES = 200


def build_networks(kind: str) -> dict[str, nn.Module]:
    if kind == "vae":
        return {"vae": VectorVAE()}
    if kind == "gan":
        return {"discriminator": Discriminator()}
    if kind == "diffusion":
        return {"diffusion": GaussianDiffusion(UNet())}
    if kind == "latent_diffusion":
        return {"vae": ConvVAE(), "diffusion": GaussianDiffusion(UNet(channels=4))}
    if kind == "flow_matching":
        return {"flow": FlowMatching(UNet())}
    if kind == "realnvp":
        return {"vae": ConvVAE(), "flow": RealNVP(4 * 8 * 8)}
    if kind == "vqvae":
        return {"vqvae": VQVAE(), "prior": TokenPrior()}
    raise ValueError(f"Unknown quality model {kind!r}; choose from {KINDS}")


def to_input(crops_rgb: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 RGB of any size -> (N, 3, 32, 32) in [-1, 1]."""
    small = np.stack([cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                      if c.shape[0] != SIZE else c for c in crops_rgb])
    return torch.from_numpy(small).permute(0, 3, 1, 2).float() / 127.5 - 1.0


def _fit(model: nn.Module, data: torch.Tensor, steps: int, lr: float, device, seed: int,
         ema: float = 0.999) -> nn.Module:
    batch = min(64, len(data))
    epochs = max(1, math.ceil(steps / max(1, len(data) // batch)))
    torch.manual_seed(seed)
    trainer = Trainer(
        model, TensorDataset(data),
        TrainConfig(epochs=epochs, batch_size=batch, lr=lr, weight_decay=0.01,
                    warmup_fraction=0.05, seed=seed,
                    ema_decay=ema if steps >= 500 else 0.0),
        device,
    )
    trainer.fit()
    return trainer.best_weights.cpu().eval()


class QualityModel:
    def __init__(self, kind: str, networks: dict[str, nn.Module], synthetic: bool,
                 threshold: float = math.inf, latent_scale: float = 1.0,
                 latent_limit: float = 1.0, centre: float = 0.0, spread: float = 1.0):
        self.kind, self.networks, self.synthetic = kind, networks, synthetic
        self.threshold = threshold
        self.latent_scale, self.latent_limit = latent_scale, latent_limit
        self.centre, self.spread = centre, spread  # of good faces' raw measurements

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, kind: str, images: torch.Tensor, synthetic: bool, steps: int = 2000,
              device: str | torch.device = "cpu", seed: int = 0) -> QualityModel:
        """``images``: (N, 3, 32, 32) in [-1, 1]. 15 % are kept back to set the threshold."""
        build_networks(kind)  # fail on a bad name before doing any work
        if len(images) < 20:
            raise ValueError("A quality model needs far more than 20 face crops.")
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
        cut = max(4, int(len(images) * 0.15))
        held, data = images[order[:cut]], images[order[cut:]]
        torch.manual_seed(seed)
        networks = build_networks(kind)
        self = cls(kind, networks, synthetic)

        def fit(name, inputs, lr=1e-3, **options):
            networks[name] = _fit(networks[name], inputs, steps, lr, device, seed, **options)

        if kind == "vae":
            fit("vae", data, 2e-3)
        elif kind == "gan":
            _, _, discriminator = train_gan(data, steps, min(64, len(data)), device, seed,
                                            return_discriminator=True)
            networks["discriminator"] = discriminator.cpu().eval()
        elif kind == "diffusion":
            fit("diffusion", data)
        elif kind == "flow_matching":
            fit("flow", data)
        elif kind == "vqvae":
            fit("vqvae", data, 2e-3, ema=0.0)
            with torch.no_grad():
                tokens = networks["vqvae"].tokenize(data)
            fit("prior", tokens, 2e-3, ema=0.0)
        else:  # the two that work on VAE latents
            fit("vae", data, 2e-3, ema=0.0)
            with torch.no_grad():
                latents = networks["vae"].encode(data)[0]
            self.latent_scale = float(latents.std())
            latents = latents / self.latent_scale
            self.latent_limit = float(latents.abs().max())
            if kind == "latent_diffusion":
                fit("diffusion", latents)
            else:
                flat = latents.flatten(1)
                networks["flow"].fit_normalizer(flat)
                fit("flow", flat, 5e-4, ema=0.0)
        self.calibrate(held)
        return self

    def calibrate(self, good: torch.Tensor) -> None:
        """Set what is typical, and how far from typical is too far, from good crops."""
        raw = self.raw(good)
        self.centre = float(np.median(raw))
        deviation = 1.4826 * np.median(np.abs(raw - self.centre))  # robust to odd crops
        self.spread = float(deviation or raw.std() or 1.0)
        self.threshold = float(np.quantile(self.distance(raw), _QUANTILE))

    def distance(self, raw: np.ndarray) -> np.ndarray:
        return np.abs(raw - self.centre) / self.spread

    # ------------------------------------------------------------------ scoring
    def score(self, images: torch.Tensor) -> np.ndarray:
        """How untypical each crop is; compare with ``threshold``."""
        return self.distance(self.raw(images))

    @torch.inference_mode()
    def raw(self, images: torch.Tensor, batch: int = 256) -> np.ndarray:
        return np.concatenate(
            [self._raw(images[i : i + batch]).numpy() for i in range(0, len(images), batch)])

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        nets, noise = self.networks, torch.Generator().manual_seed(0)

        def error(output):
            return (output - x).pow(2).flatten(1).mean(1)

        def latent():
            return nets["vae"].encode(x)[0] / self.latent_scale

        if self.kind == "vae":
            return error(nets["vae"].decode(nets["vae"].encode(x)[0]))
        if self.kind == "gan":
            return -nets["discriminator"](x)
        if self.kind == "diffusion":
            return error(nets["diffusion"].reconstruct(x, generator=noise))
        if self.kind == "latent_diffusion":
            cleaned = nets["diffusion"].reconstruct(latent(), clip=self.latent_limit,
                                                    generator=noise)
            return error(nets["vae"].decode(cleaned * self.latent_scale))
        if self.kind == "flow_matching":
            return error(nets["flow"].reconstruct(x, generator=noise))
        if self.kind == "realnvp":
            flat = latent().flatten(1)
            return -nets["flow"].log_prob(flat) / flat.shape[1]
        vqvae, prior = nets["vqvae"], nets["prior"]
        tokens = vqvae.tokenize(x)
        start = tokens.new_full((len(tokens), 1), prior.bos)
        logits = prior.gpt(torch.cat((start, tokens[:, :-1]), dim=1))
        surprise = nn.functional.cross_entropy(logits.flatten(0, 1), tokens.flatten(),
                                               reduction="none")
        return surprise.view(len(x), -1).mean(1)

    def score_face(self, image_bgr: np.ndarray, face: Face) -> float:
        crop = align_face(image_bgr, face.landmarks, 112)
        return float(self.score(to_input(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)[None]))[0])

    def unusual(self, image_bgr: np.ndarray, face: Face) -> bool:
        return self.score_face(image_bgr, face) > self.threshold

    # ------------------------------------------------------------------ storage
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"kind": self.kind, "synthetic": self.synthetic, "threshold": self.threshold,
             "centre": self.centre, "spread": self.spread,
             "latent_scale": self.latent_scale, "latent_limit": self.latent_limit,
             "networks": {k: v.state_dict() for k, v in self.networks.items()}},
            path,
        )

    @classmethod
    def load(cls, path: Path) -> QualityModel:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        networks = build_networks(saved["kind"])
        for name, network in networks.items():
            network.load_state_dict(saved["networks"][name])
            network.eval()
        return cls(saved["kind"], networks, saved["synthetic"], saved["threshold"],
                   saved["latent_scale"], saved["latent_limit"], saved["centre"],
                   saved["spread"])


def model_path(directory: Path, kind: str) -> Path:
    return Path(directory) / f"quality_{kind}.pt"


def load_gate(directory: Path, kind: str) -> QualityModel | None:
    """The gate the app should apply, or None when it is switched off."""
    if not kind:
        return None
    if kind not in KINDS:
        raise ValueError(f"Unknown quality gate {kind!r}; choose from {KINDS}")
    path = model_path(directory, kind)
    if not path.exists():
        raise RuntimeError(f"No {kind} quality model yet. Train one on your own face photos: "
                           f"python app.py train-quality --model {kind} --data <folder>")
    gate = QualityModel.load(path)
    if gate.synthetic:
        raise RuntimeError(f"The {kind} quality model was trained on drawn faces and would "
                           "reject real people. Retrain it with --data <folder>.")
    return gate


# ------------------------------------------------------------------------ evaluation
def corruptions(images: torch.Tensor, seed: int = 0) -> dict[str, torch.Tensor]:
    """The ways a camera crop goes wrong, applied to good crops."""
    generator = torch.Generator().manual_seed(seed)
    rgb = ((images + 1) * 127.5).round().clamp(0, 255).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    blurred = to_input(np.stack([cv2.GaussianBlur(c, (0, 0), 1.5) for c in rgb]))
    covered = images.clone()
    covered[:, :, SIZE // 2 :, :] = -0.2  # something held over the lower half
    noisy = (images + 0.3 * torch.randn(images.shape, generator=generator)).clamp(-1, 1)
    dark = (images + 1) * 0.35 - 1
    tiles = images.unfold(2, 8, 8).unfold(3, 8, 8).reshape(len(images), 3, 16, 8, 8)
    shuffled = tiles[:, :, torch.randperm(16, generator=generator)]
    shuffled = shuffled.reshape(len(images), 3, 4, 4, 8, 8).permute(0, 1, 2, 4, 3, 5)
    return {"blurred": blurred, "half covered": covered, "noisy": noisy, "too dark": dark,
            "not a face (shuffled tiles)": shuffled.reshape_as(images)}


def sharpness_score(images: torch.Tensor) -> np.ndarray:
    """The classic check, for comparison: low Laplacian variance is suspicious."""
    grey = ((images.mean(1) + 1) * 127.5).numpy().astype(np.float32)
    return -np.array([cv2.Laplacian(g, cv2.CV_32F).var() for g in grey])
