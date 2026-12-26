import pytest
import torch
from torch import nn
from torch.nn import functional as F

from smart_attendance.models.attention import MultiHeadSelfAttention
from smart_attendance.models.backbones import build_backbone, trunk_parameters
from smart_attendance.models.graph import (
    GATLayer,
    GCNLayer,
    NodeClassifier,
    SAGELayer,
    add_self_loops,
)
from smart_attendance.models.heads import MarginHead, RecognitionNet
from smart_attendance.models.multimodal import DualEncoder, encode_captions
from smart_attendance.models.norms import KINDS, make_norm
from smart_attendance.models.receptive_field import measure, theoretical_receptive_field
from smart_attendance.models.sequence import (
    LSTMClassifier,
    TinyGPT,
    TransformerClassifier,
    sliding_windows,
)
from smart_attendance.models.tokenizer import BPETokenizer
from smart_attendance.models.transfer import TransferBackbone

NANO = ["resnet_nano", "efficientnet_nano", "convnext_nano", "vit_nano"]


# ---------------------------------------------------------------- vision
@pytest.mark.parametrize("name", ["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny"])
def test_full_size_trunks_match_torchvision(name):
    from torchvision import models

    reference = getattr(models, name)()
    trunk = reference.features if hasattr(reference, "features") else reference
    expected = sum(p.numel() for p in trunk.parameters())
    if name.startswith("resnet"):
        expected -= sum(p.numel() for p in reference.fc.parameters())
    assert trunk_parameters(build_backbone(name)) == expected


@pytest.mark.parametrize("name", NANO)
def test_nano_backbones_train(name):
    model = build_backbone(name, embedding_dim=16)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 16)
    out.sum().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_vit_accepts_other_resolutions():
    model = build_backbone("vit_nano", embedding_dim=8)
    assert model(torch.randn(1, 3, 96, 96)).shape == (1, 8)


@pytest.mark.parametrize("kind", KINDS)
def test_norm_layers(kind):
    assert make_norm(kind, 12)(torch.randn(2, 12, 5, 5)).shape == (2, 12, 5, 5)


def test_receptive_field_theory_matches_gradients():
    layers = [(3, 1), (3, 2), (3, 1)]
    assert theoretical_receptive_field(layers) == (9, 2)
    net = nn.Sequential(*(nn.Conv2d(3 if i == 0 else 4, 4, k, s, k // 2)
                          for i, (k, s) in enumerate(layers)))
    result = measure(net, 32)
    assert result["support"] == 9
    assert result["effective_95"] <= result["support"]


def test_group_norm_makes_the_receptive_field_global():
    net = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.GroupNorm(2, 4))
    assert measure(net, 24)["support"] == 24


def test_arcface_margin_makes_the_target_harder():
    embeddings, labels = torch.randn(6, 8), torch.arange(6) % 3
    head = MarginHead(8, 3, "arcface")
    plain = head.scale * F.normalize(embeddings) @ F.normalize(head.weight).T
    with_margin = head(embeddings, labels)
    target = F.one_hot(labels, 3).bool()
    assert (with_margin[target] < plain[target]).all()
    torch.testing.assert_close(with_margin[~target], plain[~target])
    loss = RecognitionNet(nn.Linear(4, 8), head)(torch.randn(6, 4), labels)
    assert torch.isfinite(loss)


def test_transfer_freeze_keeps_trunk_fixed():
    model = TransferBackbone("resnet18", embedding_dim=8, pretrained=False)
    model.freeze_trunk()
    model.train()
    assert not model.trunk.training
    assert all(not p.requires_grad for p in model.trunk.parameters())
    assert all(p.requires_grad for p in model.project.parameters())


# ---------------------------------------------------------------- attention and sequences
def test_attention_matches_pytorch_reference():
    torch.manual_seed(0)
    layer = MultiHeadSelfAttention(16, 4, causal=True)
    x = torch.randn(2, 5, 16)
    q, k, v = layer.qkv(x).view(2, 5, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
    expected = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(layer(x), layer.proj(expected.transpose(1, 2).reshape(2, 5, 16)))


@pytest.mark.parametrize("rope", [False, True])
def test_kv_cache_equals_full_forward(rope):
    torch.manual_seed(0)
    layer = MultiHeadSelfAttention(16, 4, causal=True, rope=rope)
    x = torch.randn(1, 6, 16)
    full = layer(x)
    first, cache = layer(x[:, :3], use_cache=True)
    steps = [first]
    for t in range(3, 6):
        out, cache = layer(x[:, t : t + 1], cache=cache, use_cache=True)
        steps.append(out)
    torch.testing.assert_close(torch.cat(steps, dim=1), full)


def test_generation_is_identical_with_and_without_cache():
    torch.manual_seed(1)
    model = TinyGPT(20, dim=32, heads=4, layers=2, context=12).eval()
    prompt = torch.tensor([[1, 2, 3]])
    cached = model.generate(prompt, 15, use_cache=True)  # runs past the context window
    plain = model.generate(prompt, 15, use_cache=False)
    assert torch.equal(cached, plain) and cached.shape == (1, 18)


def test_lstm_streaming_matches_batch():
    torch.manual_seed(0)
    model = LSTMClassifier(3).eval()
    x = torch.randn(2, 7, 3)
    state = None
    for t in range(7):
        logit, state = model.step(x[:, t], state)
    torch.testing.assert_close(logit, model(x))


def test_transformer_classifier_truncates_to_its_context():
    model = TransformerClassifier(3, context=8).eval()
    x = torch.randn(2, 20, 3)
    torch.testing.assert_close(model(x), model(x[:, -8:]))


def test_sliding_windows_cover_everything():
    windows = sliding_windows(torch.arange(10), 4, 3)
    assert windows.tolist() == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    assert sliding_windows(torch.arange(1, 3), 4, 2).tolist() == [[0, 0, 1, 2]]
    assert sliding_windows(torch.arange(11), 4, 3)[-1].tolist() == [7, 8, 9, 10]


def test_bpe_round_trip_and_compression(tmp_path):
    corpus = ["who was absent today", "who was late this week"] * 20
    tokenizer = BPETokenizer.train(corpus, vocab_size=300)
    for text in (*corpus[:2], "Zoë ✓ 出席", "   spaced\n\nout  "):
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.encode(corpus[0])) < len(corpus[0].encode()) / 2
    assert max(tokenizer.encode(corpus[1])) < tokenizer.vocab_size
    tokenizer.save(tmp_path / "bpe.json")
    assert BPETokenizer.load(tmp_path / "bpe.json").encode(corpus[0]) == tokenizer.encode(corpus[0])


# ---------------------------------------------------------------- graphs
EDGES = torch.tensor([[0, 1, 1, 2, 3, 0], [1, 0, 2, 1, 0, 3]])


def test_gcn_matches_the_dense_formula():
    torch.manual_seed(0)
    layer = GCNLayer(3, 5)
    x = torch.randn(4, 3)
    adjacency = torch.eye(4)
    for s, t in add_self_loops(EDGES, 4).T[: EDGES.shape[1]]:
        adjacency[t, s] = 1
    inverse_root = adjacency.sum(1).rsqrt()
    dense = (inverse_root[:, None] * adjacency * inverse_root[None, :]) @ layer.linear(x)
    torch.testing.assert_close(layer(x, EDGES), dense)


def test_sage_averages_neighbours_and_batches_over_days():
    layer = SAGELayer(2, 2)
    with torch.no_grad():
        layer.own.weight.zero_(), layer.own.bias.zero_()
        layer.neighbour.weight.copy_(torch.eye(2))
    x = torch.arange(8.0).reshape(4, 2)
    out = layer(x, EDGES)
    torch.testing.assert_close(out[1], (x[0] + x[2]) / 2)
    batched = layer(torch.stack([x, x * 2]), EDGES)
    torch.testing.assert_close(batched[1], out * 2)


def test_gat_attention_sums_to_one_per_node():
    layer = GATLayer(3, 4, heads=2)
    weights, _, target, nodes = layer.attention(torch.randn(4, 3), EDGES)
    for node in range(nodes):
        torch.testing.assert_close(weights[target == node].sum(0), torch.ones(2))


@pytest.mark.parametrize("kind", ["mlp", "gcn", "sage", "gat"])
def test_node_classifier(kind):
    out = NodeClassifier(kind, 3)(torch.randn(2, 4, 3), EDGES)
    assert out.shape == (2, 4)


# ---------------------------------------------------------------- multimodal
def test_dual_encoder_learns_to_pair_images_with_captions():
    torch.manual_seed(0)
    captions = ["red", "green", "blue", "red"]
    tokenizer = BPETokenizer.train(captions, 260)
    model = DualEncoder(tokenizer.vocab_size, dim=16, context=8)
    images = torch.stack([torch.ones(3, 16, 16) * torch.tensor(c).view(3, 1, 1)
                          for c in ([1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1], [1.0, -1, -1])])
    ids = encode_captions(tokenizer, captions, 8)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(40):
        optimizer.zero_grad()
        loss = model(images, ids)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        similarity = model.encode_image(images) @ model.encode_text(ids).T
    assert similarity.argmax(1)[:3].tolist() in ([0, 1, 2], [3, 1, 2])


def test_lab_checkpoint_loads_as_an_app_recognizer(tmp_path):
    import numpy as np

    from smart_attendance.vision.detector import Face
    from smart_attendance.vision.embedders import TorchEmbedder, save_torch_checkpoint

    backbone = build_backbone("resnet_nano").eval()
    path = tmp_path / "model.pt"
    save_torch_checkpoint(path, backbone, "resnet_nano", backbone.embedding_dim, 64)
    embedder = TorchEmbedder(path)
    face = Face((20.0, 20.0, 80.0, 80.0),
                np.array([[40, 50], [80, 50], [60, 70], [45, 85], [75, 85]], np.float32), 0.99)
    vector = embedder.embed(np.full((120, 120, 3), 128, np.uint8), face)
    assert embedder.name.startswith("torch:resnet_nano:")
    assert vector.shape == (backbone.embedding_dim,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)

    torch.save(backbone.state_dict(), path)  # weights alone do not say what they are
    with pytest.raises(ValueError, match="not a recognizer checkpoint"):
        TorchEmbedder(path)
