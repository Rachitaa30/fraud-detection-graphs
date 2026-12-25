![Fraud Detection with Graphs Banner](assets/banner.jpg)

# Fraud Detection with Graphs (XGBoost vs. GCN vs. GAT)

Detects rare illicit transactions in a payment transaction graph modeled after the **Elliptic Bitcoin dataset**, comparing tabular ML against graph neural networks using **Precision, Recall, F1, PR-AUC, ROC-AUC, and Precision@50**.

Why **PR-AUC** instead of accuracy? When only ~3–6% of transactions are illicit, predicting "licit" everywhere scores ~95%+ accuracy while catching zero fraud. **PR-AUC**, **Precision**, **Recall**, and **Precision@50** measure real fraud-queue quality.

---

## Key Features

- **Automatic Elliptic CSV Support**: Drop the official Elliptic files (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`) into `data/raw/` and the loader ingests them automatically.
- **Zero-Download Fallback**: Includes a reproducible Elliptic-schema synthetic graph generator (`src/data_loader.py`) with 49 timesteps, ~25% unlabeled nodes, rare illicit transactions, temporal drift, and multi-hop layering rings.
- **Strict Temporal Split**: Train on timesteps `1–30`, validate on `31–38`, test on `39–49` — zero future-label or scaler leakage.
- **Pure-PyTorch GNNs** (no brittle PyG/DGL C++ build required):
  - **GCN** (`src/models/gcn.py`): Symmetric normalized adjacency, LayerNorm, residual skip connections, Dropout.
  - **GAT** (`src/models/gat.py`): Multi-head additive edge attention with numerically stable scatter softmax, residual skip connections, LayerNorm.
- **Rare-Class Handling**: Class-weighted `scale_pos_weight` / `BCEWithLogitsLoss(pos_weight=...)`, early stopping on **validation PR-AUC**, and F1-optimal decision threshold tuned strictly on validation.

---

## Verified Benchmark Results (`results/report.md`)

Dataset: `elliptic_synthetic` — **4,000 nodes**, **7,838 directed edges**, **32 features**  
Temporal Split (labeled): Train `1,833` (6.22% illicit) | Val `484` (7.64% illicit) | Test `682` (3.08% illicit)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Precision@50 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Tabular)** | 0.1266 | 0.4762 | 0.2000 | **0.2882** | 0.7379 | 0.1800 | 0.22 |
| **XGBoost + Graph Feats** | 0.3333 | 0.6667 | 0.4444 | **0.5854** | 0.9553 | 0.3000 | 1.10 |
| **GCN** | 0.6250 | 0.7143 | 0.6667 | **0.7533** | 0.9632 | 0.3400 | 25.71 |
| **GAT (4-head)** | 0.6000 | 0.4286 | 0.5000 | **0.6536** | **0.9751** | **0.3600** | 77.38 |

### Engineering Takeaway

Adding just 1-hop unsupervised structural features doubles XGBoost's PR-AUC (`0.2882` → `0.5854`). Message-passing GNNs push further: **GCN** achieves the strongest overall **PR-AUC (`0.7533`) and F1 (`0.6667`)**, while **4-head GAT** achieves the highest **ROC-AUC (`0.9751`)** and **Precision@50 (`0.3600`)** — critical when fraud investigators can only review the top-ranked alerts.

### Saved Visualizations

![Precision-Recall Curves](results/pr_curves.png)
![Model Comparison](results/metric_comparison.png)
![Confusion Matrices](results/confusion_matrices.png)

---

## Run & Test

```bash
cd 02-fraud-detection-graphs
python -m src.compare_models    # Runs XGBoost, XGBoost+Graph, GCN, GAT & saves plots/report
pytest -v                       # Runs unit & smoke tests
```

---

## Author & License

Built by **[Rachita Yadav](https://github.com/Rachitaa30)** · Released under the [MIT License](LICENSE).
