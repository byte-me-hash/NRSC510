import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from preprocess import *

mat = periflight_kde[20].T
pca = PCA()
scores = pca.fit_transform(mat)

plt.figure(figsize=(6, 6))
plt.plot(
    scores[:, 0],
    scores[:, 1],
    scores[:, 2],
    lw=1,
    alpha=0.8,
)

plt.xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
plt.ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
plt.title("Neural Population Trajectory")
plt.tight_layout()

explained = pca.explained_variance_ratio_
cum_explained = np.cumsum(explained)

plt.figure(figsize=(6, 4))
plt.plot(
    np.arange(1, len(cum_explained) + 1),
    cum_explained,
    "o-"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.title("Cumulative Scree Plot")
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)

# Optional: 90% and 95% thresholds
plt.axhline(0.90, color="r", ls="--", alpha=0.5)
plt.axhline(0.95, color="g", ls="--", alpha=0.5)

plt.show()
