import numpy as np
import pytest
import torch

from smart_attendance.generative.autoregressive import VQVAE, TokenPrior
from smart_attendance.generative.diffusion import (
    FlowMatching,
    GaussianDiffusion,
    UNet,
    cosine_alpha_bar,
)
from smart_attendance.generative.flow import RealNVP
from smart_attendance.generative.gan import Discriminator, train_gan
from smart_attendance.generative.metrics import frechet_distance, precision_recall
from smart_attendance.generative.vae import ConvVAE, VectorVAE

IMAGES = torch.rand(4, 3, 32, 32) * 2 - 1


def trains(model, *batch):
    loss = model(*batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_vae():
    model = ConvVAE()
    trains(model, IMAGES)
    assert model.encode(IMAGES)[0].shape == (4, 4, 8, 8)
    assert model.sample(2).shape == (2, 3, 32, 32)
    assert model.terms(IMAGES)[1] >= 0


def test_vector_vae_has_one_latent_per_image():
    model = VectorVAE(latent_dim=16)
    trains(model, IMAGES)
    assert model.encode(IMAGES)[0].shape == (4, 16)
    assert model.decode(model.encode(IMAGES)[0]).shape == IMAGES.shape
    assert model.sample(2).shape == (2, 3, 32, 32)
    assert model.terms(IMAGES)[1] >= 0


def test_gan_runs_and_samples():
    generator, history = train_gan(IMAGES, steps=2, batch_size=4)
    assert generator.sample(3).shape == (3, 3, 32, 32)
    assert np.isfinite(history).all()
    assert Discriminator()(IMAGES).shape == (4,)


def test_noise_schedule_is_monotonic():
    alpha_bar = cosine_alpha_bar(1000)
    assert alpha_bar[0] > 0.999 and alpha_bar[-1] < 1e-4
    assert (alpha_bar.diff() <= 0).all()


def test_diffusion_trains_and_samples_with_guidance():
    model = GaussianDiffusion(UNet(base=16, condition_dim=5), steps=20)
    condition = torch.zeros(4, 5)
    condition[:, 0] = 1
    trains(model, IMAGES, condition)
    for sample in (
        model.sample_ddim((2, 3, 32, 32), 4, condition[:2], guidance=3.0),
        model.sample_ddpm((2, 3, 32, 32), condition[:2]),
        model.sample_ddim((2, 3, 32, 32), 4),
    ):
        assert sample.shape == (2, 3, 32, 32) and torch.isfinite(sample).all()


def test_latent_diffusion_shapes():
    model = GaussianDiffusion(UNet(channels=4, base=16, multipliers=(1, 2)), steps=10)
    trains(model, torch.randn(4, 4, 8, 8))
    assert model.sample_ddim((2, 4, 8, 8), 3, clip=None).shape == (2, 4, 8, 8)


def test_flow_matching():
    model = FlowMatching(UNet(base=16))
    trains(model, IMAGES)
    assert model.sample((2, 3, 32, 32), 3).shape == (2, 3, 32, 32)


def test_realnvp_is_invertible_with_exact_log_determinant():
    torch.manual_seed(0)
    flow = RealNVP(6, layers=4, hidden=16).double()
    with torch.no_grad():
        for coupling in flow.couplings:
            coupling.net[-1].weight.normal_(0, 0.3)
    x = torch.randn(3, 6, dtype=torch.float64)
    z, log_determinant = flow.to_latent(x)
    torch.testing.assert_close(flow.from_latent(z), x)
    jacobian = torch.autograd.functional.jacobian(lambda v: flow.to_latent(v[None])[0][0], x[0])
    torch.testing.assert_close(log_determinant[0], torch.linalg.slogdet(jacobian)[1])


def test_vqvae_tokens_and_autoregressive_prior():
    torch.manual_seed(0)
    vqvae = VQVAE(codes=16)
    trains(vqvae, IMAGES)
    vqvae.eval()
    tokens = vqvae.tokenize(IMAGES)
    assert tokens.shape == (4, 64) and tokens.max() < 16
    assert vqvae.detokenize(tokens).shape == IMAGES.shape
    prior = TokenPrior(codes=16, dim=32, layers=1)
    trains(prior, tokens)
    prior.eval()
    cached = prior.sample(2, temperature=0)
    torch.testing.assert_close(cached, prior.sample(2, temperature=0, use_cache=False))
    assert cached.shape == (2, 64) and cached.max() < 16


def test_frechet_distance_and_precision_recall():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(300, 5))
    assert frechet_distance(real, real) == pytest.approx(0, abs=1e-6)
    shifted = real + np.array([2.0, 0, 0, 0, 0])
    assert frechet_distance(real, shifted) == pytest.approx(4.0, rel=1e-6)
    assert precision_recall(real, real) == (1.0, 1.0)
    precision, recall = precision_recall(real, real + 50)
    assert precision == 0 and recall == 0
    collapsed = np.repeat(real[:1], 300, axis=0)  # mode collapse: sharp but no coverage
    precision, recall = precision_recall(real, collapsed)
    assert precision == 1.0 and recall < 0.05
