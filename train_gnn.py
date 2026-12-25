"""Unified training loop for GCN and GAT fraud detection models."""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .data_loader import TransactionGraphData
from .metrics import evaluate_binary_predictions, find_best_f1_threshold
from .models.gat import FraudGAT, prepare_gat_edges
from .models.gcn import FraudGCN, build_normalized_adjacency


def train_and_eval_gnn(
    data: TransactionGraphData,
    arch: str = "gat",
    epochs: int = 160,
    lr: float = 4e-3,
    weight_decay: float = 5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.from_numpy(data.x).to(device)
    y = torch.from_numpy(data.y.astype(np.float32)).to(device)
    edge_index_raw = torch.from_numpy(data.edge_index).long().to(device)

    train_mask = torch.from_numpy(data.train_mask).to(device)
    val_mask = torch.from_numpy(data.val_mask).to(device)
    test_mask = torch.from_numpy(data.test_mask).to(device)

    if arch == "gcn":
        model: nn.Module = FraudGCN(in_features=data.num_features, hidden_dim=64, dropout=0.25).to(device)
        graph_arg: torch.Tensor = build_normalized_adjacency(edge_index_raw, x.shape[0], undirected=True)
        display_name = "GCN"
    elif arch == "gat":
        model = FraudGAT(in_features=data.num_features, hidden_dim=16, num_heads=4, dropout=0.25).to(device)
        graph_arg = prepare_gat_edges(edge_index_raw, x.shape[0], undirected=True)
        display_name = "GAT (4-head)"
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    pos_count = float((y[train_mask] == 1).sum().item())
    neg_count = float((y[train_mask] == 0).sum().item())
    pos_weight = torch.tensor([min(12.0, neg_count / max(1.0, pos_count))], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_pr_auc = -1.0
    best_state = None
    best_epoch = 0
    patience = 35
    y_val_np = data.y[data.val_mask]
    y_test_np = data.y[data.test_mask]

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, graph_arg)
        loss = criterion(logits[train_mask], y[train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        if epoch % 2 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(x, graph_arg)[val_mask]).cpu().numpy()
            val_metrics = evaluate_binary_predictions(y_val_np, val_probs, threshold=0.5)
            if val_metrics["pr_auc"] > best_val_pr_auc:
                best_val_pr_auc = val_metrics["pr_auc"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
            elif epoch - best_epoch >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        all_probs = torch.sigmoid(model(x, graph_arg)).cpu().numpy()

    val_probs_best = all_probs[data.val_mask]
    best_thr = find_best_f1_threshold(y_val_np, val_probs_best)
    test_probs = all_probs[data.test_mask]
    test_metrics = evaluate_binary_predictions(y_test_np, test_probs, threshold=best_thr)
    train_time_s = time.perf_counter() - t0

    return {
        "model": display_name,
        "train_time_s": round(train_time_s, 3),
        "best_epoch": best_epoch,
        "val_pr_auc": round(best_val_pr_auc, 4),
        "test_metrics": test_metrics,
        "y_test": y_test_np,
        "y_prob": test_probs,
    }
