# Fraud Detection with Graphs — Benchmark Report

- **Dataset**: `elliptic_synthetic` (4,000 nodes, 7,838 directed edges, 32 features)
- **Temporal Split (labeled nodes)**: Train `1833` (6.22% illicit) | Val `484` (7.64% illicit) | Test `682` (3.08% illicit)

## Test-Set Comparison (Thresholds Tuned on Validation F1)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Precision@50 | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Tabular)** | 0.1266 | 0.4762 | 0.2000 | **0.2882** | 0.7379 | 0.1800 | 0.22 |
| **XGBoost + Graph Feats** | 0.3333 | 0.6667 | 0.4444 | **0.5854** | 0.9553 | 0.3000 | 1.10 |
| **GCN** | 0.6250 | 0.7143 | 0.6667 | **0.7533** | 0.9632 | 0.3400 | 25.71 |
| **GAT (4-head)** | 0.6000 | 0.4286 | 0.5000 | **0.6536** | 0.9751 | 0.3600 | 77.38 |

## Why PR-AUC Matters Here

Because illicit transactions make up only a small fraction of all payments, a naive model predicting `licit` everywhere still achieves ~95%+ accuracy while catching zero fraud. **PR-AUC**, **Precision**, **Recall**, and **Precision@50** directly measure how effectively each model separates rare illicit rings from normal payment flow for fraud review queues.
