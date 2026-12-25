"""Pure-PyTorch multi-head Graph Attention Network (GAT) for fraud detection.

Implements Velickovic et al. (2018) masked edge attention with numerically stable
per-destination softmax, multi-head aggregation, residual connections, and LayerNorm.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_gat_edges(edge_index: torch.Tensor, num_nodes: int, undirected: bool = True) -> torch.Tensor:
    """Add self-loops, optionally symmetrize, and deduplicate edges."""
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

    edge_key = dst_all * num_nodes + src_all
    unique_key = torch.unique(edge_key)
    return torch.stack([unique_key % num_nodes, unique_key // num_nodes], dim=0)


def scatter_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Numerically stable softmax grouped by destination node (supports 2D [E, H])."""
    num_heads = scores.shape[1]
    # Shift by per-destination maximum for numerical stability
    max_vals = torch.full((num_nodes, num_heads), -1e9, device=scores.device, dtype=scores.dtype)
    idx = dst.unsqueeze(1).expand(-1, num_heads)
    max_vals.scatter_reduce_(0, idx, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_vals[dst])

    denom = torch.zeros((num_nodes, num_heads), device=scores.device, dtype=scores.dtype)
    denom.scatter_add_(0, idx, exp_scores)
    return exp_scores / (denom[dst] + 1e-12)


class GATLayer(nn.Module):
    """Multi-head Graph Attention layer."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        concat: bool = True,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.concat = concat

        self.lin = nn.Linear(in_dim, out_dim * num_heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, num_heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(1, num_heads, out_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.shape[0]
        src, dst = edge_index[0], edge_index[1]

        # [N, H, D]
        h = self.lin(x).view(num_nodes, self.num_heads, self.out_dim)
        # Decomposed additive attention: a_src^T h_i + a_dst^T h_j
        alpha_src = (h * self.att_src).sum(dim=-1)  # [N, H]
        alpha_dst = (h * self.att_dst).sum(dim=-1)  # [N, H]

        edge_scores = self.leaky_relu(alpha_src[src] + alpha_dst[dst])  # [E, H]
        attn = self.dropout(scatter_softmax(edge_scores, dst, num_nodes))  # [E, H]

        # Weighted message passing
        messages = h[src] * attn.unsqueeze(-1)  # [E, H, D]
        out = torch.zeros((num_nodes, self.num_heads, self.out_dim), device=x.device, dtype=x.dtype)
        out.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, self.num_heads, self.out_dim), messages)

        if self.concat:
            return out.reshape(num_nodes, self.num_heads * self.out_dim)
        return out.mean(dim=1)


class FraudGAT(nn.Module):
    """Two-layer multi-head GAT with residual connections and binary fraud logit head."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 16,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        total_hidden = hidden_dim * num_heads
        self.input_proj = nn.Linear(in_features, total_hidden)
        self.gat1 = GATLayer(total_hidden, hidden_dim, num_heads=num_heads, concat=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(total_hidden)
        self.gat2 = GATLayer(total_hidden, total_hidden, num_heads=2, concat=False, dropout=dropout)
        self.norm2 = nn.LayerNorm(total_hidden)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(total_hidden, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h0 = F.elu(self.input_proj(x))
        h1 = self.gat1(self.dropout(h0), edge_index)
        h1 = F.elu(self.norm1(h1 + h0))
        h2 = self.gat2(self.dropout(h1), edge_index)
        h2 = F.elu(self.norm2(h2 + h1))
        return self.head(self.dropout(h2)).squeeze(-1)
