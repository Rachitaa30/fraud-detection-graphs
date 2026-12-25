"""Compare XGBoost (tabular), XGBoost (+ graph features), GCN, and GAT on fraud detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from .data_loader import load_transaction_graph
from .train_gnn import train_and_eval_gnn
from .train_xgboost import train_and_eval_xgboost

ROOT = Path(__file__).resolve().parent.parent


def run_benchmark(num_nodes: int = 4000, seed: int = 42, save_outputs: bool = True) -> dict[str, Any]:
    raw_dir = ROOT / "data" / "raw"
    data = load_transaction_graph(raw_dir=raw_dir, seed=seed, num_nodes=num_nodes)

    results = [
        train_and_eval_xgboost(data, use_graph_features=False, seed=seed),
        train_and_eval_xgboost(data, use_graph_features=True, seed=seed),
        train_and_eval_gnn(data, arch="gcn", epochs=160, seed=seed),
        train_and_eval_gnn(data, arch="gat", epochs=160, seed=seed),
    ]

    summary = {
        "dataset_source": data.source,
        "num_nodes": int(data.x.shape[0]),
        "num_edges": int(data.edge_index.shape[1]),
        "num_features": int(data.num_features),
        "train_labeled": int(data.train_mask.sum()),
        "train_illicit_rate": round(float(data.y[data.train_mask].mean()), 4),
        "val_labeled": int(data.val_mask.sum()),
        "val_illicit_rate": round(float(data.y[data.val_mask].mean()), 4),
        "test_labeled": int(data.test_mask.sum()),
        "test_illicit_rate": round(float(data.y[data.test_mask].mean()), 4),
        "models": [
            {
                "model": r["model"],
                "train_time_s": r["train_time_s"],
                "val_pr_auc": r["val_pr_auc"],
                **r["test_metrics"],
            }
            for r in results
        ],
    }

    if save_outputs:
        results_dir = ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (results_dir / "report.md").write_text(_render_markdown(summary), encoding="utf-8")
        _plot_pr_curves(results, results_dir / "pr_curves.png")
        _plot_metric_bars(summary["models"], results_dir / "metric_comparison.png")

    return summary


def _plot_pr_curves(results: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    colors = ["#64748b", "#0ea5e9", "#8b5cf6", "#10b981"]
    for res, color in zip(results, colors):
        precision, recall, _ = precision_recall_curve(res["y_test"], res["y_prob"])
        ap = res["test_metrics"]["pr_auc"]
        ax.plot(recall, precision, label=f"{res['model']} (PR-AUC = {ap:.3f})", linewidth=2.2, color=color)

    base_rate = float(results[0]["y_test"].mean())
    ax.axhline(base_rate, linestyle="--", color="#ef4444", linewidth=1.2, label=f"Random baseline ({base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Temporal Test Split (Rare-Class Fraud)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_metric_bars(models: list[dict[str, Any]], out_path: Path) -> None:
    names = [m["model"] for m in models]
    metrics_keys = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("pr_auc", "PR-AUC")]
    x = np.arange(len(names))
    width = 0.19
    colors = ["#3b82f6", "#f59e0b", "#8b5cf6", "#10b981"]

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    for i, ((key, label), color) in enumerate(zip(metrics_keys, colors)):
        vals = [m[key] for m in models]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=10, ha="right")
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Fraud Detection Model Comparison (Temporal Test Set)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="upper center", frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Fraud Detection with Graphs — Benchmark Report",
        "",
        f"- **Dataset**: `{summary['dataset_source']}` ({summary['num_nodes']:,} nodes, {summary['num_edges']:,} directed edges, {summary['num_features']} features)",
        f"- **Temporal Split (labeled nodes)**: Train `{summary['train_labeled']}` ({summary['train_illicit_rate']*100:.2f}% illicit) | Val `{summary['val_labeled']}` ({summary['val_illicit_rate']*100:.2f}% illicit) | Test `{summary['test_labeled']}` ({summary['test_illicit_rate']*100:.2f}% illicit)",
        "",
        "## Test-Set Comparison (Thresholds Tuned on Validation F1)",
        "",
        "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Precision@50 | Train Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["models"]:
        lines.append(
            f"| **{m['model']}** | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | **{m['pr_auc']:.4f}** | {m['roc_auc']:.4f} | {m['precision_at_50']:.4f} | {m['train_time_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Why PR-AUC Matters Here",
            "",
            "Because illicit transactions make up only a small fraction of all payments, a naive model predicting `licit` everywhere still achieves ~95%+ accuracy while catching zero fraud. **PR-AUC**, **Precision**, **Recall**, and **Precision@50** directly measure how effectively each model separates rare illicit rings from normal payment flow for fraud review queues.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    summary = run_benchmark()
    print(_render_markdown(summary))
