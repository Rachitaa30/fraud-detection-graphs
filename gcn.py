"""Pure-PyTorch Graph Convolutional Network (GCN) with symmetric normalization and skip connections.

Requires no external PyG/DGL C++ extensions — runs seamlessly on CPU or CUDA.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_normalized_adjacency(edge_index: torch.Tensor, num_nodes: int, undirected: bool = True) -> torch.Tensor:
    """Build sparse symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2}."""
    device = edge_index.device
    src, dst = edge_index[0], edge_index[1]
    if undirected:
        src_all = torch.cat([src, dst])
        dst_all = torch.cat([dst, src])
    else:
        src_all, dst_all = src, dst

    self_loops = torch.arange(num_nodes, device=device, dtype=torch.long)
    src_all = torch.cat([src_all, self_loops])
    dst_all = torch.cat([dst_all, self_loops])

    # Remove duplicate edges
    edge_key = dst_all * num_nodes + src_all
    unique_key = torch.unique(edge_key)
    u_dst = unique_key // num_nodes
    u_src = unique_key % num_nodes

    deg = torch.zeros(num_nodes, device=device, dtype=torch.float32)
    deg.scatter_add_(0, u_dst, torch.ones(u_dst.shape[0], device=device))
    deg_inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
    weights = deg_inv_sqrt[u_dst] * deg_inv_sqrt[u_src]

    indices = torch.stack([u_dst, u_src], dim=0)
    adj = torch.sparse_coo_tensor(indices, weights, size=(num_nodes, num_nodes), device=device).coalesce()
    return adj


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.lin(x)
        return torch.sparse.mm(adj, h)


class FraudGCN(nn.Module):
    """Two-layer GCN with LayerNorm, residual projection, and binary fraud logit head."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_features, hidden_dim)
        self.conv1 = GCNLayer(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h0 = F.relu(self.input_proj(x))
        h1 = self.conv1(self.dropout(h0), adj)
        h1 = F.relu(self.norm1(h1 + h0))
        h2 = self.conv2(self.dropout(h1), adj)
        h2 = F.relu(self.norm2(h2 + h1))
        return self.head(self.dropout(h2)).squeeze(-1)
