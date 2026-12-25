"""Train six kinds of image generator on 32 px synthetic faces and compare them.

VAE, GAN, diffusion (DDPM / DDIM with classifier-free guidance), latent diffusion, flow
matching, a RealNVP flow on VAE latents and an autoregressive VQ-VAE + Transformer.

The Frechet distance here uses features from a small network trained on the same
synthetic data. It ranks these models against each other; it is NOT FID (which needs an
ImageNet Inception network) and cannot be compared with published numbers.

    python scripts/train_generative.py          # about a quarter of an hour on an M-series GPU
"""
from __future__ import annotations

import math
import time

import common  # noqa: I001
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from smart_attendance.datasets.synthetic_faces import save_grid, to_images
from smart_attendance.generative.autoregressive import VQVAE, TokenPrior
from smart_attendance.generative.diffusion import FlowMatching, GaussianDiffusion, UNet
from smart_attendance.generative.flow import RealNVP
from smart_attendance.generative.gan import train_gan
from smart_attendance.generative.metrics import frechet_distance, precision_recall
from smart_attendance.generative.vae import ConvVAE, VectorVAE
from smart_attendance.training.engine import TrainConfig, Trainer

SIZE = 32
ATTRIBUTES = 14


def fit(experiment, model: nn.Module, data: tuple, steps: int, lr: float, batch: int = 64,
        ema: float = 0.0) -> tuple[nn.Module, float, float]:
    """Train for roughly ``steps`` updates; returns (model to sample, loss, seconds)."""
    batch = min(batch, len(data[0]))
    per_epoch = max(1, len(data[0]) // batch)
    config = TrainConfig(epochs=max(1, math.ceil(steps / per_epoch)), batch_size=batch, lr=lr,
                         weight_decay=0.01, warmup_fraction=0.05, ema_decay=ema,
                         seed=experiment.args.seed)
    torch.manual_seed(experiment.args.seed)
    trainer = Trainer(model, TensorDataset(*data), config, experiment.device)
    start = time.perf_counter()
    history = trainer.fit()
    return trainer.best_weights.eval(), history[-1], time.perf_counter() - start


def batched(sample, total: int, batch: int = 250) -> tuple[torch.Tensor, float]:
    """Call ``sample(count, offset)`` until ``total`` images exist; also ms per image."""
    start = time.perf_counter()
    out = []
    for offset in range(0, total, batch):
        out.append(sample(min(batch, total - offset), offset).cpu())
    return torch.cat(out), (time.perf_counter() - start) * 1000 / total


class Judge:
    """Scores samples against held-out real images in attribute-classifier features."""

    def __init__(self, experiment, net: common.AttributeNet, reference: torch.Tensor):
        self.experiment, self.net = experiment, net.to(experiment.device).eval()
        self.real = self.features(reference)

    def features(self, images: torch.Tensor) -> np.ndarray:
        return common.in_batches(self.net.features, images, self.experiment.device).numpy()

    def score(self, images: torch.Tensor) -> dict:
        fake = self.features(images)
        real = self.real[: len(fake)]
        precision, recall = precision_recall(real, fake)
        return {
            "samples": len(fake),
            "frechet_distance": round(frechet_distance(real, fake), 3),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
        }

    def agreement(self, images: torch.Tensor, conditions: torch.Tensor) -> dict:
        logits = common.in_batches(self.net.logits, images, self.experiment.device)
        return common.attribute_accuracy(logits, conditions)


def grid(experiment, images: torch.Tensor, name: str) -> None:
    save_grid(to_images(images[:32]), experiment.assets / f"gen_{name}.png", columns=8, scale=3)


def main() -> None:
    parser = common.arguments(__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("latent_diffusion",),
                        help="redo one model and keep the other saved results")
    args = parser.parse_args()
    experiment = common.Experiment("generative", args)
    device = experiment.device
    quick = args.quick
    total = 64 if quick else 2000  # samples per model for the metrics
    steps = (lambda n: 2) if quick else (lambda n: n)

    images, _, attributes, _ = common.faces(16 if quick else 500, 8 if quick else 20,
                                            seed=args.seed, size=SIZE)
    held_out, _, held_attributes, _ = common.faces(
        16 if quick else 400, 8 if quick else 10, seed=args.seed + 1,
        first_identity=100_000, size=SIZE)
    shuffle = torch.randperm(len(held_out), generator=torch.Generator().manual_seed(0))
    held_out, held_attributes = held_out[shuffle], held_attributes[shuffle]
    reference, second_real = held_out[:total], held_out[total : 2 * total]
    grid(experiment, reference, "real")

    net = common.train_attribute_net(common.AttributeNet(), images, attributes,
                                     1 if quick else 8, device, seed=args.seed)
    judge = Judge(experiment, net, reference)
    net.to(device)
    test_accuracy = judge.agreement(reference, held_attributes[:total])
    experiment.say("judge accuracy on real held-out images", test_accuracy)
    noise = torch.rand(total, 3, SIZE, SIZE) * 2 - 1
    experiment.save("reference", {
        "train_images": len(images), "image_size": SIZE,
        "judge_accuracy_on_real": test_accuracy,
        "real_vs_real": judge.score(second_real) if len(second_real) == total else None,
        "uniform_noise": judge.score(noise),
    })

    def report(name: str, sample, ms: float, loss: float | None, seconds: float,
               model: nn.Module | None, extra: dict | None = None) -> None:
        row = judge.score(sample)
        row.update(sampling_ms_per_image=round(ms, 3), train_seconds=round(seconds, 1),
                   **(extra or {}))
        if loss is not None:
            row["final_train_loss"] = round(loss, 4)
        if model is not None:
            row["parameters"] = sum(p.numel() for p in model.parameters())
        grid(experiment, sample, name)
        experiment.save(name, row)
        experiment.say(f"{name:18s} Frechet {row['frechet_distance']:8.2f}  precision "
                       f"{row['precision']:.3f}  recall {row['recall']:.3f}  "
                       f"{ms:.2f} ms/image")

    generator = torch.Generator()

    def seeded(offset):
        return generator.manual_seed(args.seed + offset)

    # ---------------------------------------------------------------- VAEs
    def autoencode(name, model):
        """Train, then report samples drawn straight from the prior."""
        model, loss, seconds = fit(experiment, model, (images,), steps(2000), 2e-3)
        with torch.no_grad():
            reconstruction = model.decode(model.encode(reference[:256].to(device))[0]).cpu()
        mse = float((reconstruction - reference[:256]).pow(2).mean())
        sample, ms = batched(lambda n, o: model.sample(n, SIZE, seeded(o)), total)
        report(name, sample, ms, loss, seconds, model, {"reconstruction_mse": round(mse, 4)})
        return model, reconstruction

    conditions = held_attributes[: (32 if quick else 1000)]
    shape = (SIZE, SIZE)

    def latent_stage(vae):
        """Diffusion on the autoencoder's latents; returns (scaled latents, their scale)."""
        latents = common.in_batches(lambda x: vae.encode(x)[0], images, device)
        scale = float(latents.std())
        scaled = latents / scale
        # The predicted clean latent must be bounded: at the first step it is the network's
        # error divided by almost zero.
        limit = float(scaled.abs().max())
        latent, loss, seconds = fit(
            experiment,
            GaussianDiffusion(UNet(channels=4, multipliers=(1, 2), condition_dim=ATTRIBUTES),
                              20 if quick else 1000),
            (scaled, attributes), steps(3000), 1e-3, ema=0.999 if not quick else 0.0)

        @torch.no_grad()
        def decode_latent(n, o, condition=None, guidance=1.0):
            z = latent.sample_ddim((n, *scaled.shape[1:]), 4 if quick else 50, condition,
                                   guidance, clip=limit, generator=seeded(o))
            return vae.decode(z * scale)

        sample, ms = batched(decode_latent, total)
        guided, _ = batched(lambda n, o: decode_latent(
            n, o, conditions[o : o + n].to(device), 3.0), len(conditions))
        report("latent_diffusion", sample, ms, loss, seconds, latent,
               {"attribute_agreement_guidance_3": judge.agreement(guided, conditions),
                "latent_clip": round(limit, 2),
                "vae_parameters": sum(p.numel() for p in vae.parameters())})
        return scaled, scale

    if args.only == "latent_diffusion":
        latent_stage(autoencode("autoencoder_from_prior", ConvVAE())[0])
        return

    _, blurry = autoencode("vae", VectorVAE())
    # A spatial latent with a weak prior: the first stage for latent diffusion and RealNVP.
    vae, sharp = autoencode("autoencoder_from_prior", ConvVAE())
    grid(experiment, torch.cat((reference[:8], blurry[:8], sharp[:8])), "vae_reconstructions")

    # ---------------------------------------------------------------- GAN
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    gan, history = train_gan(images, steps(3000), min(64, len(images)), device, args.seed)
    seconds = time.perf_counter() - start
    sample, ms = batched(lambda n, o: gan.sample(n, seeded(o)), total)
    d_loss, g_loss = np.mean(history[-100:], axis=0)
    report("gan", sample, ms, None, seconds, gan,
           {"final_d_loss": round(float(d_loss), 3), "final_g_loss": round(float(g_loss), 3)})

    # ---------------------------------------------------------------- pixel diffusion
    diffusion, loss, seconds = fit(
        experiment, GaussianDiffusion(UNet(condition_dim=ATTRIBUTES), 20 if quick else 1000),
        (images, attributes), steps(3000), 1e-3, ema=0.999 if not quick else 0.0)
    sample, ms = batched(lambda n, o: diffusion.sample_ddim(
        (n, 3, *shape), 4 if quick else 50, generator=seeded(o)), total)
    report("diffusion_ddim50", sample, ms, loss, seconds, diffusion)

    samplers = {}
    few = 64 if quick else 500  # DDPM is slow, so compare the samplers on fewer images
    for label, call in (
        ("ddpm_1000_steps", lambda n, o: diffusion.sample_ddpm((n, 3, *shape),
                                                              generator=seeded(o))),
        ("ddim_50_steps", lambda n, o: diffusion.sample_ddim((n, 3, *shape), 4 if quick else 50,
                                                            generator=seeded(o))),
        ("ddim_10_steps", lambda n, o: diffusion.sample_ddim((n, 3, *shape), 2 if quick else 10,
                                                            generator=seeded(o))),
    ):
        sample, ms = batched(call, few)
        samplers[label] = {**judge.score(sample), "sampling_ms_per_image": round(ms, 2)}
        experiment.say(label, samplers[label])
    experiment.save("samplers", samplers)

    guidance_rows = {}
    for guidance in (1.0, 3.0):
        sample, _ = batched(lambda n, o, g=guidance: diffusion.sample_ddim(
            (n, 3, *shape), 4 if quick else 50,
            conditions[o : o + n].to(device), g, generator=seeded(o)), len(conditions))
        guidance_rows[str(guidance)] = {
            "attribute_agreement": judge.agreement(sample, conditions),
            **judge.score(sample),
        }
        grid(experiment, sample, f"diffusion_guidance_{int(guidance)}")
        experiment.say(f"guidance {guidance}", guidance_rows[str(guidance)])
    experiment.save("classifier_free_guidance", guidance_rows)

    # ---------------------------------------------------------------- flow matching
    flow_matching, loss, seconds = fit(experiment, FlowMatching(UNet()), (images,),
                                       steps(3000), 1e-3, ema=0.999 if not quick else 0.0)
    sample, ms = batched(lambda n, o: flow_matching.sample(
        (n, 3, *shape), 4 if quick else 50, seeded(o)), total)
    report("flow_matching", sample, ms, loss, seconds, flow_matching)

    scaled, scale = latent_stage(vae)
    shape_latent = scaled.shape[1:]

    # ---------------------------------------------------------------- normalizing flow
    flat = scaled.flatten(1)
    realnvp = RealNVP(flat.shape[1])
    realnvp.fit_normalizer(flat)
    realnvp, loss, seconds = fit(experiment, realnvp, (flat,), steps(2000), 5e-4, batch=256)

    @torch.no_grad()
    def decode_flow(n, o):
        z = realnvp.sample(n, temperature=0.8, generator=seeded(o))
        return vae.decode(z.view(n, *shape_latent) * scale)

    sample, ms = batched(decode_flow, total)
    report("realnvp_on_latents", sample, ms, None, seconds, realnvp,
           {"negative_log_likelihood_nats_per_dim": round(loss, 4), "temperature": 0.8})

    # ---------------------------------------------------------------- autoregressive
    vqvae, loss, seconds = fit(experiment, VQVAE(), (images,), steps(2000), 2e-3)
    with torch.no_grad():
        reconstruction = vqvae.detokenize(vqvae.tokenize(reference[:256].to(device))).cpu()
    mse = float((reconstruction - reference[:256]).pow(2).mean())
    tokens = common.in_batches(vqvae.tokenize, images, device)
    used = int(tokens.unique().numel())
    prior, loss, prior_seconds = fit(experiment, TokenPrior(), (tokens,), steps(3000), 2e-3)
    sample, ms = batched(lambda n, o: vqvae.detokenize(prior.sample(n, generator=seeded(o))),
                         total)
    report("vqvae_transformer", sample, ms, loss, seconds + prior_seconds, prior,
           {"reconstruction_mse": round(mse, 4), "codes_used": used, "codebook_size": 128})

    if experiment.context.is_main:
        torch.save({"vae": vae.state_dict(), "diffusion": diffusion.state_dict()},
                   experiment.artifacts / "generators.pt")


if __name__ == "__main__":
    main()
