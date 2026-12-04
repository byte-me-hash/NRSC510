"""
quick 2-D view of the shared PCA on concatenated flights, plus a cumulative scree plot

it repeats the PCA of pca_2.py, but draws only the first two PCs, as one long line
that runs through all 28 flights one after another. A "scree plot" shows how quickly
the explained variance adds up as more PCs are included.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

# star import: runs setup.py and preprocess.py, so their variables exist here
from preprocess import *

# same shared PCA as pca_2.py, shown in 2-D: (flights * time, units)
mat = periflight_kde_ctr_cct.T
pca = PCA()
scores = pca.fit_transform(mat)  # (flights * time, PCs): the activity in PC coordinates

# all flights drawn as one continuous line in PC1-PC2
plt.figure(figsize=(6, 6))
plt.plot(
    scores[:, 0],   # PC1 value at every time point
    scores[:, 1],   # PC2 value at every time point
    lw=1,
    alpha=0.8,  # slightly transparent so overlapping loops stay visible
)

# axis labels show how much variance each PC explains
plt.xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
plt.ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
plt.title(f"Population trajectory, {num_t} flights concatenated")
plt.tight_layout()

# cumulative scree plot
explained = pca.explained_variance_ratio_    # fraction of variance per PC
cum_explained = np.cumsum(explained)         # fraction explained by the first n PCs

# x = number of PCs, y = cumulative fraction of variance explained
plt.figure(figsize=(6, 4))
plt.plot(
    np.arange(1, len(cum_explained) + 1),
    cum_explained,
    "o-"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance Ratio")
plt.title("Cumulative scree plot, flights concatenated")
plt.ylim(0, 1.05)
plt.grid(alpha=0.3)

# Optional: 90% and 95% thresholds
plt.axhline(0.90, color="r", ls="--", alpha=0.5, label="90%")
plt.axhline(0.95, color="g", ls="--", alpha=0.5, label="95%")
plt.legend(loc="lower right")

plt.show()  # opens both figures; in ipython --matplotlib they also appear without it
