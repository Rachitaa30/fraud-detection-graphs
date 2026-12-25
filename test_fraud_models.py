"""Unit tests for Project 2: Fraud Detection with Graphs."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import generate_synthetic_elliptic
from src.models.gat import FraudGAT, prepare_gat_edges
from src.models.gcn import FraudGCN, build_normalized_adjacency
from src.train_gnn import train_and_eval_gnn
from src.train_xgboost import train_and_eval_xgboost


def test_temporal_split_has_no_overlap() -> None:
    data = generate_synthetic_elliptic(num_nodes=800, seed=7)
    assert (data.train_mask & data.val_mask).sum() == 0
    assert (data.train_mask & data.test_mask).sum() == 0
    assert (data.val_mask & data.test_mask).sum() == 0
    assert data.timesteps[data.train_mask].max() < data.timesteps[data.val_mask].min()
    assert data.timesteps[data.val_mask].max() < data.timesteps[data.test_mask].min()


def test_gcn_and_gat_forward_shapes() -> None:
    data = generate_synthetic_elliptic(num_nodes=200, num_features=16, seed=1)
    x = torch.from_numpy(data.x)
    ei = torch.from_numpy(data.edge_index).long()

    gcn = FraudGCN(in_features=16, hidden_dim=16)
    adj = build_normalized_adjacency(ei, x.shape[0])
    out_gcn = gcn(x, adj)
    assert out_gcn.shape == (200,)

    gat = FraudGAT(in_features=16, hidden_dim=8, num_heads=2)
    ei_gat = prepare_gat_edges(ei, x.shape[0])
    out_gat = gat(x, ei_gat)
    assert out_gat.shape == (200,)


def test_quick_train_all_models() -> None:
    data = generate_synthetic_elliptic(num_nodes=1200, seed=123)
    xgb = train_and_eval_xgboost(data, use_graph_features=False, seed=123)
    gcn = train_and_eval_gnn(data, arch="gcn", epochs=30, seed=123)
    gat = train_and_eval_gnn(data, arch="gat", epochs=30, seed=123)
    for res in (xgb, gcn, gat):
        assert 0.0 <= res["test_metrics"]["pr_auc"] <= 1.0
        assert 0.0 <= res["test_metrics"]["precision"] <= 1.0
        assert 0.0 <= res["test_metrics"]["recall"] <= 1.0
