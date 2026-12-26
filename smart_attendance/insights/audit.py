"""Check stored enrollments for two frauds an attendance system invites.

* **One face under two names**, so one person can mark attendance twice.
* **Someone else's face inside a person's samples**, so a friend can mark it for them.

Templates form a k-nearest-neighbour graph; a graph network passes messages over it and
decides, per pair, "same person or not". Its inputs are only similarities and
neighbourhood overlap, never the embedding values, so it is indifferent to which face
model made them and can be trained on simulated galleries. ``threshold`` (plain cosine
similarity) is the baseline it has to beat; see docs/RESULTS.md for how they compare.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..db import GalleryEntry
from ..models.graph import LAYERS

KINDS = ("threshold", "mlp", *LAYERS)
NEIGHBOURS = 6
# A graph network by default. The same network without message passing does about as well
# (docs/RESULTS.md), so the gain over the plain threshold comes from learning, not the graph.
DEFAULT_KIND = "sage"
MAX_TEMPLATES = 5000
_VERSION = 1
_EDGE_FEATURES = 3


# ----------------------------------------------------------------------------- graph
def neighbour_lists(similarity: np.ndarray, k: int = NEIGHBOURS) -> list[np.ndarray]:
    ranked = similarity.copy()
    np.fill_diagonal(ranked, -np.inf)
    k = min(k, len(ranked) - 1)
    return [np.argsort(-row, kind="stable")[:k] for row in ranked]


def graph_inputs(vectors: np.ndarray, pairs: np.ndarray, threshold: float):
    """(node features, directed edge index, per-pair features) for one gallery."""
    similarity = vectors @ vectors.T
    near = neighbour_lists(similarity)
    nodes = len(vectors)
    features = np.full((nodes, NEIGHBOURS + 1), -1.0, dtype=np.float32)
    for i, chosen in enumerate(near):
        values = similarity[i, chosen] - threshold
        features[i, : len(values)] = values
        features[i, -1] = float((values > 0).sum()) / NEIGHBOURS
    directed = {(int(j), i) for i, chosen in enumerate(near) for j in chosen}
    directed |= {(b, a) for a, b in directed}
    edges = np.array(sorted(directed), dtype=np.int64).T.reshape(2, -1)

    sets = [set(chosen.tolist()) | {i} for i, chosen in enumerate(near)]
    described = np.array(
        [
            (similarity[a, b] - threshold,
             len(sets[a] & sets[b]) / len(sets[a] | sets[b]),
             float(b in sets[a] and a in sets[b]))
            for a, b in pairs.tolist()
        ],
        dtype=np.float32,
    ).reshape(-1, _EDGE_FEATURES)
    return torch.from_numpy(features), torch.from_numpy(edges), torch.from_numpy(described)


def candidate_pairs(vectors: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Every pair inside a person, plus each template's nearest neighbours."""
    pairs = set()
    for i, chosen in enumerate(neighbour_lists(vectors @ vectors.T)):
        pairs.update(tuple(sorted((i, int(j)))) for j in chosen)
    members = defaultdict(list)
    for index, owner in enumerate(owners):
        members[int(owner)].append(index)
    for group in members.values():
        pairs.update(combinations(group, 2))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


class LinkPredictor(nn.Module):
    """logit = slope * (cosine - threshold) + a correction learned from the graph."""

    def __init__(self, kind: str, hidden: int = 32):
        super().__init__()
        if kind != "mlp" and kind not in LAYERS:
            raise ValueError(f"kind must be one of {KINDS}")
        self.kind = kind
        sizes = (NEIGHBOURS + 1, hidden, hidden)
        self.layers = nn.ModuleList(
            nn.Linear(a, b) if kind == "mlp" else LAYERS[kind](a, b)
            for a, b in zip(sizes, sizes[1:])
        )
        self.correction = nn.Sequential(
            nn.Linear(2 * hidden + _EDGE_FEATURES, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.slope = nn.Parameter(torch.tensor(12.0))

    def forward(self, nodes, edges, pairs, described):
        h = nodes
        for layer in self.layers:
            h = F.silu(layer(h) if self.kind == "mlp" else layer(h, edges))
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        both = torch.cat((a * b, (a - b).abs(), described), dim=1)
        return self.slope * described[:, 0] + self.correction(both).squeeze(1)


# ------------------------------------------------------------------------ simulation
def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def simulate_gallery(rng: np.random.Generator, faults: bool = True,
                     noise: tuple[float, float] = (0.4, 1.3)):
    """(unit vectors, stored owner of each, true identity of each, calibrated threshold).

    Embeddings share a random common direction, so strangers are not all orthogonal, and
    identities differ in how much their photos vary.
    """
    dim = int(rng.choice((64, 128)))
    people = int(rng.integers(6, 30))
    shared = _unit(rng.normal(size=dim))
    pull = rng.uniform(0.0, 0.8)
    centres = _unit(_unit(rng.normal(size=(people, dim))) + pull * shared)
    vectors, truth, owners = [], [], []
    for person, centre in enumerate(centres):
        count = int(rng.integers(2, 7))
        spread = rng.uniform(*noise)
        samples = _unit(centre + spread * rng.normal(size=(count, dim)) / np.sqrt(dim))
        vectors.extend(samples)
        truth.extend([person] * count)
        owners.extend([person] * count)
    vectors, truth, owners = np.array(vectors, np.float32), np.array(truth), np.array(owners)

    if faults:
        next_name = people
        for person in rng.permutation(people)[: int(rng.integers(0, 3))]:
            members = np.flatnonzero(owners == person)
            if len(members) >= 4:  # the second half is enrolled again under a new name
                owners[members[len(members) // 2 :]] = next_name
                next_name += 1
        for _ in range(int(rng.integers(0, 3))):  # a stranger's face filed under someone
            victim = int(rng.integers(len(owners)))
            donor = int(rng.integers(people))
            if donor != truth[victim]:
                spread = rng.uniform(*noise)
                vectors[victim] = _unit(centres[donor] + spread * rng.normal(size=dim)
                                        / np.sqrt(dim))
                truth[victim] = donor

    similarity = vectors @ vectors.T
    different = similarity[truth[:, None] != truth[None, :]]
    threshold = float(np.quantile(different, 0.995) + rng.uniform(-0.03, 0.06))
    return vectors, owners, truth, threshold


def train_link_predictor(kind: str, steps: int = 2000, seed: int = 0) -> LinkPredictor:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LinkPredictor(kind)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        vectors, owners, truth, threshold = simulate_gallery(rng)
        pairs = candidate_pairs(vectors, owners)
        target = torch.from_numpy((truth[pairs[:, 0]] == truth[pairs[:, 1]]).astype(np.float32))
        nodes, edges, described = graph_inputs(vectors, pairs, threshold)
        logits = model(nodes, edges, torch.from_numpy(pairs), described)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def load_or_train(kind: str, directory: Path) -> LinkPredictor:
    """The small network is trained on first use (a few seconds on a CPU) and cached."""
    path = Path(directory) / f"audit_{kind}_v{_VERSION}.pt"
    if path.exists():
        model = LinkPredictor(kind)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.eval()
    model = train_link_predictor(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


# ----------------------------------------------------------------------------- audit
def same_person_probability(vectors: np.ndarray, pairs: np.ndarray, threshold: float,
                            model: LinkPredictor | None) -> np.ndarray:
    if model is None:  # the baseline: similar enough, or not
        cosine = np.einsum("ij,ij->i", vectors[pairs[:, 0]], vectors[pairs[:, 1]])
        return (cosine >= threshold).astype(np.float32)
    nodes, edges, described = graph_inputs(vectors, pairs, threshold)
    with torch.inference_mode():
        return torch.sigmoid(model(nodes, edges, torch.from_numpy(pairs), described)).numpy()


def find_problems(vectors: np.ndarray, owners: np.ndarray, threshold: float,
                  model: LinkPredictor | None = None) -> dict:
    """``duplicates``: [(owner a, owner b, confidence, mean cosine)].
    ``suspects``: [(template index, owner it resembles or None, confidence)]; only those
    that resemble someone else are strong evidence."""
    empty = {"duplicates": [], "suspects": []}
    if len(vectors) < 2:
        return empty
    vectors = _unit(np.asarray(vectors, dtype=np.float32))
    owners = np.asarray(owners)
    members = {int(o): np.flatnonzero(owners == o) for o in np.unique(owners)}

    pairs = candidate_pairs(vectors, owners)
    first = same_person_probability(vectors, pairs, threshold, model)
    linked = {tuple(sorted((int(owners[a]), int(owners[b]))))
              for (a, b), p in zip(pairs.tolist(), first) if p >= 0.5 and owners[a] != owners[b]}
    # Score every pair between two people who have at least one convincing link.
    extra = {tuple(sorted((int(i), int(j))))
             for a, b in linked for i in members[a] for j in members[b]}
    pairs = np.array(sorted(extra | set(map(tuple, pairs.tolist()))), dtype=np.int64)
    probability = same_person_probability(vectors, pairs, threshold, model)
    table = dict(zip(map(tuple, pairs.tolist()), probability.tolist()))

    def between(i: int, others) -> list[float]:
        return [table[key] for j in others
                if j != i and (key := tuple(sorted((i, int(j))))) in table]

    duplicates = []
    for a, b in sorted(linked):
        scores = [p for i in members[a] for p in between(int(i), members[b])]
        if scores and np.mean(scores) >= 0.5:
            cosine = float((vectors[members[a]] @ vectors[members[b]].T).mean())
            duplicates.append((a, b, float(np.mean(scores)), cosine))
    doubled = {o for a, b, _, _ in duplicates for o in (a, b)}

    suspects = []
    for owner, group in members.items():
        if len(group) < 2:
            continue
        for i in group:
            own = between(int(i), group)
            if np.mean(own) >= 0.5:
                continue
            resembles, confidence = None, float(1 - np.mean(own))
            for other, others in members.items():
                if other == owner:
                    continue
                scores = between(int(i), others)
                if scores and max(scores) >= 0.5 and not (owner in doubled and other in doubled):
                    resembles, confidence = other, float(max(scores))
                    break
            # With two samples that disagree, neither is "the wrong one" without a match.
            suspects.append((int(i), resembles, confidence))
    return {"duplicates": duplicates, "suspects": suspects}


def audit_gallery(entries: Sequence[GalleryEntry], threshold: float,
                  model: LinkPredictor | None = None) -> dict:
    """The findings for stored templates, by name. Nothing is changed or deleted."""
    if len(entries) > MAX_TEMPLATES:
        raise ValueError(f"The audit handles up to {MAX_TEMPLATES} face samples.")
    names = {e.person_id: e.name for e in entries}
    result = {"people": len(names), "samples": len(entries), "duplicates": [],
              "suspect_samples": [], "unclear_samples": []}
    if len(entries) < 2:
        return result
    owners = np.array([e.person_id for e in entries])
    found = find_problems(np.stack([e.embedding for e in entries]), owners, threshold, model)
    for a, b, confidence, cosine in found["duplicates"]:
        result["duplicates"].append(
            {"names": sorted((names[a], names[b])), "confidence": round(confidence, 3),
             "mean_similarity": round(cosine, 3)})
    position = defaultdict(int)
    number = []
    for e in entries:
        position[e.person_id] += 1
        number.append(position[e.person_id])
    for index, resembles, confidence in found["suspects"]:
        item = {"name": names[entries[index].person_id], "sample": number[index],
                "confidence": round(confidence, 3)}
        if resembles is None:  # unlike its neighbours but matches nobody: often a bad photo
            result["unclear_samples"].append(item)
        else:
            result["suspect_samples"].append({**item, "looks_like": names[resembles]})
    return result


# ------------------------------------------------------------------------ evaluation
def evaluate_audit(model: LinkPredictor | None, galleries: int = 200, seed: int = 10_000,
                   noise: tuple[float, float] = (0.4, 1.3), source=None) -> dict:
    """Precision and recall on galleries with faults planted in them.

    ``source(rng)`` may replace the simulator with (vectors, owners, truth, threshold).
    """
    rng = np.random.default_rng(seed)
    counts = {kind: [0, 0, 0] for kind in ("duplicates", "suspects")}  # hit, false, missed
    for _ in range(galleries):
        vectors, owners, truth, threshold = (
            source(rng) if source else simulate_gallery(rng, noise=noise))
        found = find_problems(vectors, owners, threshold, model)

        majority = {int(o): int(np.bincount(truth[owners == o]).argmax())
                    for o in np.unique(owners)}
        planted = {tuple(sorted((a, b))) for a, b in combinations(majority, 2)
                   if majority[a] == majority[b]}
        reported = {(a, b) for a, b, _, _ in found["duplicates"]}
        wrong = {i for i in range(len(truth)) if truth[i] != majority[int(owners[i])]
                 and (owners == owners[i]).sum() > 1}
        flagged = {i for i, resembles, _ in found["suspects"] if resembles is not None}
        for kind, actual, said in (("duplicates", planted, reported),
                                   ("suspects", wrong, flagged)):
            counts[kind][0] += len(actual & said)
            counts[kind][1] += len(said - actual)
            counts[kind][2] += len(actual - said)

    report = {}
    for kind, (hit, false, missed) in counts.items():
        precision, recall = hit / max(1, hit + false), hit / max(1, hit + missed)
        report[kind] = {"precision": round(precision, 3), "recall": round(recall, 3),
                        "f1": round(2 * precision * recall / max(1e-9, precision + recall), 3),
                        "planted": hit + missed}
    return report
