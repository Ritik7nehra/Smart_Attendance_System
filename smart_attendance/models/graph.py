"""Graph neural networks as explicit message passing.

``edge_index`` is (2, E): row 0 sends, row 1 receives. Node features are (..., N, F), so
a whole batch of days can share one friendship graph.

* GCN averages neighbours with fixed degree-based weights (transductive in the paper).
* GraphSAGE keeps the node's own transform separate and works on unseen nodes.
* GAT learns how much to listen to each neighbour.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def add_self_loops(edge_index: torch.Tensor, nodes: int) -> torch.Tensor:
    loops = torch.arange(nodes, device=edge_index.device).repeat(2, 1)
    return torch.cat((edge_index, loops), dim=1)


def aggregate(messages: torch.Tensor, targets: torch.Tensor, nodes: int) -> torch.Tensor:
    """Sum (..., E, F) messages into (..., nodes, F) by receiving node."""
    shape = (*messages.shape[:-2], nodes, messages.shape[-1])
    return messages.new_zeros(shape).index_add_(-2, targets, messages)


def degrees(targets: torch.Tensor, nodes: int) -> torch.Tensor:
    return torch.zeros(nodes, device=targets.device).index_add_(
        0, targets, torch.ones(len(targets), device=targets.device)
    )


class GCNLayer(nn.Module):
    """H' = D^-1/2 (A + I) D^-1/2 H W  (Kipf & Welling, 2017)."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        nodes = x.shape[-2]
        source, target = add_self_loops(edge_index, nodes)
        degree = degrees(target, nodes)
        weight = (degree[source] * degree[target]).clamp_min(1.0).rsqrt()
        messages = self.linear(x).index_select(-2, source) * weight[:, None]
        return aggregate(messages, target, nodes)


class SAGELayer(nn.Module):
    """h' = W_self h + W_neigh mean(neighbours)  (Hamilton et al., 2017)."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.own = nn.Linear(inputs, outputs)
        self.neighbour = nn.Linear(inputs, outputs, bias=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        nodes = x.shape[-2]
        source, target = edge_index
        total = aggregate(x.index_select(-2, source), target, nodes)
        mean = total / degrees(target, nodes).clamp_min(1.0)[:, None]
        return self.own(x) + self.neighbour(mean)


class GATLayer(nn.Module):
    """Attention over neighbours (Velickovic et al., 2018). Heads are averaged."""

    def __init__(self, inputs: int, outputs: int, heads: int = 4):
        super().__init__()
        self.heads, self.outputs = heads, outputs
        self.linear = nn.Linear(inputs, outputs * heads, bias=False)
        self.attend_source = nn.Parameter(torch.empty(heads, outputs))
        self.attend_target = nn.Parameter(torch.empty(heads, outputs))
        self.bias = nn.Parameter(torch.zeros(outputs))
        nn.init.xavier_uniform_(self.attend_source)
        nn.init.xavier_uniform_(self.attend_target)

    def attention(self, x: torch.Tensor, edge_index: torch.Tensor):
        """Returns per-edge weights (..., E, heads), messages, targets and node count."""
        nodes = x.shape[-2]
        source, target = add_self_loops(edge_index, nodes)
        h = self.linear(x).reshape(*x.shape[:-1], self.heads, self.outputs)
        from_source = h.index_select(-3, source)
        to_target = h.index_select(-3, target)
        score = F.leaky_relu(
            (from_source * self.attend_source).sum(-1)
            + (to_target * self.attend_target).sum(-1),
            0.2,
        )
        # Softmax over each node's incoming edges; subtracting the maximum is stable.
        score = (score - score.amax(dim=-2, keepdim=True)).exp()
        total = aggregate(score, target, nodes)
        weights = score / total.index_select(-2, target).clamp_min(1e-12)
        return weights, from_source, target, nodes

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        weights, messages, target, nodes = self.attention(x, edge_index)
        weighted = (messages * weights[..., None]).mean(dim=-2)
        return aggregate(weighted, target, nodes) + self.bias


LAYERS = {"gcn": GCNLayer, "sage": SAGELayer, "gat": GATLayer}


class NodeClassifier(nn.Module):
    """Stacked graph layers (or a plain MLP for ``kind="mlp"``) giving one logit per node."""

    def __init__(self, kind: str, inputs: int, hidden: int = 32, layers: int = 2):
        super().__init__()
        if kind != "mlp" and kind not in LAYERS:
            raise ValueError(f"kind must be mlp or one of {tuple(LAYERS)}")
        self.kind = kind
        sizes = [inputs] + [hidden] * layers
        self.layers = nn.ModuleList(
            nn.Linear(a, b) if kind == "mlp" else LAYERS[kind](a, b)
            for a, b in zip(sizes, sizes[1:])
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = F.relu(layer(x) if self.kind == "mlp" else layer(x, edge_index))
        return self.head(x).squeeze(-1)
