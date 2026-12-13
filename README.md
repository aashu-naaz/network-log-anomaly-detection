# network-log-anomaly-detection
Unsupervised network log anomaly detection using Isolation Forest, Local Outlier Factor (LOF), PCA/t-SNE visualizations, and feature-level anomaly explanations.
# Unsupervised Anomaly Detection System for Network Logs

An end-to-end unsupervised machine learning pipeline for detecting network intrusions, brute-force attempts, and traffic spikes in unlabeled network logs, built for **Machine Learning (M.Sc CS I)**.

---

## Implementation Overview

1. **Behavioral Feature Engineering (`engineer_features`):**
   - Derives traffic intensity features (`byte_rate`, `packet_rate`, `send_recv_ratio`) and 60-second rolling time-window aggregations (`reqs_last_60s`, `bytes_last_60s`) per source IP.

2. **Dual Unsupervised Detection Models (`detect_anomalies`):**
   - **Isolation Forest:** Isolates global outliers via recursive random feature partitioning.
   - **Local Outlier Factor (LOF):** Identifies local density-based anomalies relative to neighboring traffic clusters.

3. **Explainable Anomaly Ranking (`get_ranked_anomalies_with_explanations`):**
   - Ranks the top anomalous log records by normalized consensus anomaly score and lists the top contributing features (in standard deviations from baseline) explaining why each record was flagged.

4. **Dimensionality Reduction Visualizations (`visualize_clusters`):**
   - Projects high-dimensional standardized network features into 2D using **PCA** and **t-SNE** to visually validate cluster separation between normal traffic and anomalies.

---

## How to Run

```bash
pip install -r requirements.txt
python anomaly_detector.py
