import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("Muril_surprisal_features.csv")

df_numeric = df.drop(columns=["Sentence ID"])

corr_matrix = df_numeric.corr()

plt.figure(figsize=(10,8))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Matrix of Surprisal Features")
plt.tight_layout()
plt.show()


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("Muril_surprisal_features.csv")

X = df.drop(columns=["Sentence ID"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_

print("Explained variance ratio per component:")
for i, var in enumerate(explained_variance):
    print(f"PC{i+1}: {var:.4f}")

plt.figure(figsize=(8,5))
plt.plot(range(1, len(explained_variance)+1), explained_variance, marker='o')
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot")
plt.xticks(range(1, len(explained_variance)+1))
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.plot(range(1, len(explained_variance)+1), explained_variance.cumsum(), marker='o')
plt.xlabel("Principal Component")
plt.ylabel("Cumulative Explained Variance")
plt.title("Cumulative Variance Explained by PCA")
plt.xticks(range(1, len(explained_variance)+1))
plt.grid(True)
plt.show()


import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv("Muril_surprisal_features.csv")

X = df.drop(columns=["Sentence ID"])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=3)
pca.fit(X_scaled)

loadings = pd.DataFrame(
    pca.components_.T,
    columns=["PC1", "PC2", "PC3"],
    index=X.columns
)

print("PCA Loadings:")
print(loadings)

importance = loadings.abs().sum(axis=1).sort_values(ascending=False)

print("\nFeature Importance Ranking:")
print(importance)
