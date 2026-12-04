import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

KBEST = 3       # clusters, chosen from the elbow in B4

os.makedirs("results", exist_ok=True)

# B1
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target          # set aside until B6

# print(wine.DESCR)
# print(X.describe().T[["mean", "std", "min", "max"]].round(3))

# B2 - PCA centres each column by itself but does not rescale
pcaRaw = PCA()
pcaRaw.fit(X)

loadRaw = pd.Series(pcaRaw.components_[0], index=X.columns)

# print(f"Raw PC1 explains {pcaRaw.explained_variance_ratio_[0]:.6f}")
# print(loadRaw.sort_values(key=abs, ascending=False).round(5))

# B3
scaler = StandardScaler()
Z = scaler.fit_transform(X)     # keep the scaler, B5 inverts it

pca = PCA()
pca.fit(Z)

ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)

varTable = pd.DataFrame({"PC": np.arange(1, len(ratio) + 1), "ratio": ratio, "cumulative": cum})
# print(varTable.round(4).to_string(index=False))
# print(f"Components for 90%: {int(np.argmax(cum >= 0.9) + 1)}")
# print(f"PC1-PC2 plane keeps {cum[1]:.4f}")

fig1, scree = plt.subplots(figsize=(7, 4))

scree.bar(varTable["PC"], ratio, color="blue", label="individual")
scree.plot(varTable["PC"], cum, "o-", color="green", label="cumulative")
scree.axhline(0.9, linestyle="--", color="red", label="0.9")
scree.set(title="Scree plot of the scaled wines", xlabel="component",
          ylabel="explained variance ratio")
scree.legend()

fig1.tight_layout()
fig1.savefig("results/B3_scree.png")

loadings = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
# print(loadings["PC1"].sort_values().round(4))
# print(loadings["PC2"].sort_values().round(4))

scores = pca.transform(Z)

fig2, plane = plt.subplots(figsize=(5, 5))

plane.scatter(scores[:, 0], scores[:, 1], s=14, color="blue")
plane.set(title="Wines on the PC1-PC2 plane", xlabel="PC1", ylabel="PC2")
plane.grid(True, linestyle=":", alpha=0.3)

fig2.tight_layout()
fig2.savefig("results/B3_plane.png")

# B4a - one run per start, and K-Means only goes downhill, so the start picks the valley
for rs in range(8):
    oneStart = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    oneStart.fit(Z)
    # print(f"random_state {rs}: inertia {oneStart.inertia_:.3f}")

# B4b - inertia always falls with k, so the elbow decides, not the minimum
inertias = []
for k in range(1, 11):
    sweepKm = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    sweepKm.fit(Z)
    inertias.append(sweepKm.inertia_)

# print(f"Inertia k = 1..10: {np.round(inertias, 2)}")

fig3, elbow = plt.subplots(figsize=(6, 4))

elbow.plot(range(1, 11), inertias, "o-", color="blue")
elbow.axvline(KBEST, linestyle="--", color="red", label=f"chosen k = {KBEST}")
elbow.set(title="K-Means elbow curve", xlabel="k", ylabel="inertia")
elbow.grid(True, linestyle=":", alpha=0.3)
elbow.legend()

fig3.tight_layout()
fig3.savefig("results/B4_elbow.png")

# B5
km = KMeans(n_clusters=KBEST, init="k-means++", n_init=10, max_iter=300, random_state=0)
km.fit(Z)

# print(f"Cluster sizes: {np.bincount(km.labels_)}")

centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
# print(centres.round(2).T.to_string())

fig4, clusters = plt.subplots(figsize=(5, 5))

clusters.scatter(scores[:, 0], scores[:, 1], s=14, c=km.labels_, cmap="viridis")
clusters.set(title="Clusters on the PC1-PC2 plane", xlabel="PC1", ylabel="PC2")
clusters.grid(True, linestyle=":", alpha=0.3)

fig4.tight_layout()
fig4.savefig("results/B5_clusters.png")

# B6 - cluster numbers are arbitrary, so each cluster is scored by its commonest cultivar
kmRaw = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
kmPlane = KMeans(n_clusters=3, n_init=10, random_state=0).fit(scores[:, :2])

agreeRows = []
for label, labels in [("scaled", km.labels_), ("raw", kmRaw.labels_), ("PC1-PC2", kmPlane.labels_)]:
    table = pd.crosstab(cultivar, labels)
    # print(f"Crosstab, {label}:")
    # print(table.to_string())
    agreeRows.append({"version": label, "agreement": table.max(axis=0).sum() / len(cultivar)})

agreeTable = pd.DataFrame(agreeRows)
# print(agreeTable.round(4).to_string(index=False))
agreeTable.to_csv("results/B_agreement.csv", index=False)

# Bonus - inside a pipeline the scaler and the PCA are fitted on the training rows only
w_train, w_test, cw_train, cw_test = train_test_split(
    X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)

plainKnn = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
plainKnn.fit(w_train, cw_train)

pcaKnn = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5))
pcaKnn.fit(w_train, cw_train)

print(f"KNN:              {plainKnn.score(w_test, cw_test):.4f}")
print(f"KNN after PCA(2): {pcaKnn.score(w_test, cw_test):.4f}")
