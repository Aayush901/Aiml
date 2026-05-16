# EM Algorithm and K-Means using CSV File

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Read dataset from CSV file
data = pd.read_csv("prac10.csv")

# Select features
X = data[['Age', 'Income', 'SpendingScore']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means Clustering
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

k_labels = kmeans.fit_predict(X_scaled)

# EM Algorithm using Gaussian Mixture Model
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

g_labels = gmm.fit_predict(X_scaled)

# Silhouette Scores
k_score = silhouette_score(X_scaled, k_labels)
g_score = silhouette_score(X_scaled, g_labels)

# Output
print("Dataset:")
print(data.to_string(index=False))
print()
print("K-Means Clusters:")
print(k_labels.tolist())
print()
print("EM Clusters:")
print(g_labels.tolist())
print()
print("K-Means Score:", k_score)
print("EM Score:", g_score)
print()
# Comparison
if g_score > k_score:
    print("EM is better")
else:
    print("K-Means is better")