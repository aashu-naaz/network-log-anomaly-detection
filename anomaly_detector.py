import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------------------------------------------------
# 1. Generate Realistic Raw Network Traffic Logs
# ---------------------------------------------------------
def generate_network_logs(n_normal=480, n_anomalies=20, seed=42) -> pd.DataFrame:
    """
    Simulates raw network traffic logs containing normal enterprise activity
    and injected intrusion/failure anomalies (port scans, DDoS bursts, data exfiltration).
    """
    rng = np.random.default_rng(seed)
    base_time = pd.Timestamp("2026-12-01 09:00:00")

    # Normal traffic records
    normal_timestamps = [base_time + pd.Timedelta(seconds=int(i * 5 + rng.integers(0, 4))) for i in range(n_normal)]
    normal_df = pd.DataFrame({
        "timestamp": normal_timestamps,
        "src_ip": rng.choice(["10.0.1.12", "10.0.1.15", "10.0.1.22", "10.0.2.8"], size=n_normal),
        "dst_port": rng.choice([80, 443, 53, 22], size=n_normal, p=[0.35, 0.45, 0.15, 0.05]),
        "bytes_sent": rng.normal(1800, 450, size=n_normal).clip(200, 5000),
        "bytes_received": rng.normal(6400, 1800, size=n_normal).clip(300, 15000),
        "duration_sec": rng.normal(1.2, 0.4, size=n_normal).clip(0.1, 4.0),
        "packets": rng.integers(8, 35, size=n_normal),
        "failed_logins": rng.choice([0, 1], size=n_normal, p=[0.96, 0.04]),
    })

    # Anomalous traffic records (exfiltration bursts, brute force, port sweeps)
    anom_timestamps = [base_time + pd.Timedelta(seconds=int(rng.integers(50, 2300))) for _ in range(n_anomalies)]
    anom_df = pd.DataFrame({
        "timestamp": anom_timestamps,
        "src_ip": rng.choice(["192.168.99.77", "10.0.1.15"], size=n_anomalies),
        "dst_port": rng.choice([4444, 3389, 23, 8080], size=n_anomalies),
        "bytes_sent": rng.uniform(45000, 140000, size=n_anomalies),       # Data exfiltration spike
        "bytes_received": rng.uniform(100, 900, size=n_anomalies),
        "duration_sec": rng.uniform(0.05, 0.25, size=n_anomalies),
        "packets": rng.integers(250, 900, size=n_anomalies),              # High packet burst
        "failed_logins": rng.integers(4, 15, size=n_anomalies),           # Brute-force indicator
    })

    logs = pd.concat([normal_df, anom_df], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return logs


# ---------------------------------------------------------
# 2. Feature Engineering (Rates & Time-Based Aggregations)
# ---------------------------------------------------------
def engineer_features(logs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts behavioral features from raw network logs:
    - Request rates (packets/sec)
    - Byte rates (bytes_sent/sec) & send/receive ratio
    - 1-minute rolling window aggregations per source IP
    """
    df = logs_df.copy().sort_values("timestamp").reset_index(drop=True)

    df["byte_rate"] = df["bytes_sent"] / df["duration_sec"]
    df["packet_rate"] = df["packets"] / df["duration_sec"]
    df["send_recv_ratio"] = df["bytes_sent"] / (df["bytes_received"] + 1.0)

    # Time-based 60-second window aggregation per source IP
    df_indexed = df.set_index("timestamp")
    df["reqs_last_60s"] = (
        df_indexed.groupby("src_ip")["packets"]
        .rolling("60s")
        .count()
        .reset_index(level=0, drop=True)
        .values
    )
    df["bytes_last_60s"] = (
        df_indexed.groupby("src_ip")["bytes_sent"]
        .rolling("60s")
        .sum()
        .reset_index(level=0, drop=True)
        .values
    )

    feature_cols = [
        "bytes_sent",
        "bytes_received",
        "packets",
        "failed_logins",
        "byte_rate",
        "packet_rate",
        "send_recv_ratio",
        "reqs_last_60s",
        "bytes_last_60s",
    ]
    return df, feature_cols


# ---------------------------------------------------------
# 3. Unsupervised Anomaly Detection (Isolation Forest + LOF)
# ---------------------------------------------------------
def detect_anomalies(df: pd.DataFrame, feature_cols: list, contamination: float = 0.04):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[feature_cols])

    # Model 1: Isolation Forest
    iso_forest = IsolationForest(n_estimators=150, contamination=contamination, random_state=42)
    iso_preds = iso_forest.fit_predict(X_scaled)          # -1 = anomaly, 1 = normal
    iso_scores = -iso_forest.decision_function(X_scaled)  # Higher score = more anomalous

    # Model 2: Local Outlier Factor (LOF)
    lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
    lof_preds = lof.fit_predict(X_scaled)
    lof_scores = -lof.negative_outlier_factor_            # Higher score = more anomalous

    results = df.copy()
    results["iso_anomaly"] = (iso_preds == -1).astype(int)
    results["lof_anomaly"] = (lof_preds == -1).astype(int)
    results["iso_score"] = iso_scores
    results["lof_score"] = lof_scores

    # Normalized combined anomaly score for ranking
    iso_norm = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min() + 1e-8)
    lof_norm = (lof_scores - lof_scores.min()) / (lof_scores.max() - lof_scores.min() + 1e-8)
    results["combined_anomaly_score"] = 0.5 * iso_norm + 0.5 * lof_norm

    return results, X_scaled


# ---------------------------------------------------------
# 4. Ranked Anomaly Report with Feature Explanations
# ---------------------------------------------------------
def get_ranked_anomalies_with_explanations(
    results_df: pd.DataFrame, X_scaled: np.ndarray, feature_cols: list, top_k: int = 10
) -> pd.DataFrame:
    """
    Returns the top-K most anomalous log records along with human-readable
    explanations identifying which features deviated furthest from normal traffic.
    """
    z_df = pd.DataFrame(X_scaled, columns=feature_cols, index=results_df.index)
    flagged = results_df[(results_df["iso_anomaly"] == 1) | (results_df["lof_anomaly"] == 1)].copy()
    flagged = flagged.sort_values("combined_anomaly_score", ascending=False).head(top_k)

    explanations = []
    for idx in flagged.index:
        row_z = z_df.loc[idx].abs().sort_values(ascending=False)
        top_feats = row_z.head(3)
        reasons = [
            f"{feat}={results_df.loc[idx, feat]:.1f} ({z_df.loc[idx, feat]:+.1f} std)"
            for feat in top_feats.index
        ]
        explanations.append("; ".join(reasons))

    flagged["contributing_features_explanation"] = explanations
    return flagged[
        [
            "timestamp",
            "src_ip",
            "dst_port",
            "combined_anomaly_score",
            "iso_anomaly",
            "lof_anomaly",
            "contributing_features_explanation",
        ]
    ]


# ---------------------------------------------------------
# 5. Dimensionality Reduction Visualization (PCA & t-SNE)
# ---------------------------------------------------------
def visualize_clusters(X_scaled: np.ndarray, results_df: pd.DataFrame, save_path="anomaly_clusters.png"):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X_scaled)

    is_anom = (results_df["iso_anomaly"] == 1) | (results_df["lof_anomaly"] == 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # PCA Plot
    axes[0].scatter(X_pca[~is_anom, 0], X_pca[~is_anom, 1], c="steelblue", alpha=0.6, label="Normal Traffic")
    axes[0].scatter(X_pca[is_anom, 0], X_pca[is_anom, 1], c="crimson", edgecolors="black", s=70, label="Detected Anomaly")
    axes[0].set_title(f"PCA Projection (Explained Var: {pca.explained_variance_ratio_.sum():.1%})")
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")
    axes[0].legend()

    # t-SNE Plot
    axes[1].scatter(X_tsne[~is_anom, 0], X_tsne[~is_anom, 1], c="steelblue", alpha=0.6, label="Normal Traffic")
    axes[1].scatter(X_tsne[is_anom, 0], X_tsne[is_anom, 1], c="crimson", edgecolors="black", s=70, label="Detected Anomaly")
    axes[1].set_title("t-SNE Non-Linear Cluster Separation")
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\n[VISUALIZATION] Saved PCA & t-SNE cluster separation plot to '{save_path}'.")


if __name__ == "__main__":
    raw_logs = generate_network_logs()
    featured_df, features = engineer_features(raw_logs)
    results, X_scaled = detect_anomalies(featured_df, features, contamination=0.04)

    print("=== MODEL COMPARISON SUMMARY ===")
    print(f"Total Network Log Records Analyzed : {len(results)}")
    print(f"Isolation Forest Flagged Anomalies : {results['iso_anomaly'].sum()}")
    print(f"Local Outlier Factor Flagged       : {results['lof_anomaly'].sum()}")
    print(f"Consensus Anomalies (Both Models)  : {((results['iso_anomaly'] == 1) & (results['lof_anomaly'] == 1)).sum()}")

    top_anomalies = get_ranked_anomalies_with_explanations(results, X_scaled, features, top_k=10)
    print("\n=== TOP 10 RANKED ANOMALOUS RECORDS & FEATURE EXPLANATIONS ===")
    for _, row in top_anomalies.iterrows():
        print(
            f"[{row['timestamp']}] Src: {row['src_ip']:<14} | Port: {row['dst_port']:<4} | "
            f"Score: {row['combined_anomaly_score']:.3f} | Why: {row['contributing_features_explanation']}"
        )

    visualize_clusters(X_scaled, results)
