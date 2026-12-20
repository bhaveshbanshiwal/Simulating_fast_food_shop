import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# 1. Load SQLite orders_data
conn = sqlite3.connect("fastfood_advanced.db")
df = pd.read_sql("SELECT * FROM orders_data", conn)
conn.close()

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour
df["is_peak_hour"] = df["hour"].isin([12, 13, 19, 20, 21]).astype(int)

# 2. EDA summary
print("Summary Stats:\n", df[["quantity", "total_amt", "wait_time", "rating"]].describe().round(2))
print("\nWait time by category:\n", df.groupby("category")["wait_time"].agg(["mean", "median", "std"]).round(2))
print("\nWait time by peak hour:\n", df.groupby("is_peak_hour")["wait_time"].agg(["mean", "median", "std"]).round(2))
print("\nWait time by staff:\n", df.groupby("staff")["wait_time"].agg(["mean", "median", "std"]).round(2))

# 3. K-Means clustering on hourly + staff operational regimes
staff_hour = df.groupby(["hour", "staff"]).agg(
    order_count=("order_id", "count"),
    avg_wait=("wait_time", "mean"),
    avg_qty=("quantity", "mean"),
).reset_index()

cluster_features = ["order_count", "avg_wait", "avg_qty"]
X_cluster = StandardScaler().fit_transform(staff_hour[cluster_features])

ks = list(range(2, 7))
inertias = []
silhouettes = []
print("\nK-Means sweep (k = 2..6):")
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_cluster)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_cluster, labels))
    print(f"  k={k}: inertia={km.inertia_:.2f}, silhouette={silhouettes[-1]:.3f}")

best_k = ks[int(np.argmax(silhouettes))]
print(f"\nSelected k={best_k} (highest Silhouette score: {max(silhouettes):.3f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.plot(ks, inertias, marker="o")
ax1.set_title("Elbow Curve (WCSS / Inertia)")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia")
ax1.set_xticks(ks)
ax1.grid(alpha=0.3)

ax2.plot(ks, silhouettes, marker="s", color="teal")
ax2.axvline(best_k, color="gray", linestyle="--", alpha=0.7, label=f"Best k={best_k}")
ax2.set_title("Silhouette Score")
ax2.set_xlabel("Number of clusters (k)")
ax2.set_ylabel("Mean Silhouette Score")
ax2.set_xticks(ks)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("ml_elbow_silhouette.png", dpi=150)
plt.close()

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
staff_hour["load_cluster"] = kmeans.fit_predict(X_cluster)

print(f"\nK-Means Cluster Summary (k={best_k}):")
summary = staff_hour.groupby("load_cluster")[cluster_features].agg(["count", "mean"]).round(2)
print(summary)
for cid, grp in staff_hour.groupby("load_cluster"):
    print(f"  Cluster {cid} hours: {sorted(grp['hour'].unique().tolist())}")

plt.figure(figsize=(7, 5))
for cid, grp in staff_hour.groupby("load_cluster"):
    plt.scatter(
        grp["order_count"],
        grp["avg_wait"],
        label=f"Cluster {cid} (n={len(grp)}, wait={grp['avg_wait'].mean():.1f}m)",
        alpha=0.85,
        s=45,
    )
plt.xlabel("Orders per (Hour, Staff)")
plt.ylabel("Avg Wait Time (mins)")
plt.title(f"K-Means Operational Load Clusters (k={best_k})")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("ml_kmeans_clusters.png", dpi=150)
plt.close()
