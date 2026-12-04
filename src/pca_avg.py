"""
PCA on the flight-averaged population activity: the "typical" flight's trajectory
through population state space, and how many dimensions it needs

PCA in plain words
    At every 1 ms the population is described by 80 numbers (one firing rate per unit),
    i.e. a point in an 80-dimensional "state space". Over a flight that point moves,
    tracing a trajectory. PCA finds new axes (principal components, PCs) for this space,
    ordered so that PC1 captures the most variation in activity, PC2 the most of what is
    left, and so on. If a few PCs capture most of the variation, the population activity is
    "low-dimensional": the 80 units mostly co-vary in a few shared patterns.
    - loading:            how much each unit contributes to a PC (one number per unit per PC)
    - explained variance: the fraction of all variation that a PC captures
    - participation ratio: a single number estimating how many PCs the activity really uses

Averaging across flights first removes flight-to-flight variability, so this shows the
part of the activity that is the same on every flight. It typically needs fewer
dimensions (participation ratio about 2.5) than the single flights (about 12.8 in pca_2.py).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA

# star import: runs setup.py and preprocess.py, so their variables exist here
from preprocess import *

# flight-averaged activity, (units, time)
tsr = periflight_kde_avg
pca = PCA()

# samples = time bins, features = units; n is the trajectory in PC space (time, PCs)
n = pca.fit_transform(tsr.T) 
v = pca.explained_variance_ratio_   # fraction of all variation captured by each PC
m = np.cumsum(v)                    # running total over PCs, for the scree plot
# participation ratio of the averaged activity
p = v.sum() ** 2 / np.sum(v ** 2)

# left: 3-D trajectory coloured by time; right: cumulative explained variance
fig = plt.figure(figsize=(12, 5))
gs = GridSpec(1, 2, width_ratios=[2, 1])  # 3-D panel twice as wide as the scree plot
# fig, ax = plt.subplots(figsize=(12,5), subplot_kw={"projection": "3d"})
ax = fig.add_subplot(gs[0], projection="3d")
# each point is one 1 ms time bin of the average flight, coloured by time
sc = ax.scatter(n[:, 0], n[:, 1], n[:, 2], c=np.arange(n.shape[0]), cmap="viridis", s=10)
fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label="Time from entering arena centre (ms)")
ax.plot(n[:, 0], n[:, 1], n[:, 2], color="lightgrey")  # line joining consecutive bins
# axis labels show how much variance each PC explains
ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
ax.set_zlabel(f"PC3 ({100 * pca.explained_variance_ratio_[2]:.1f}%)")
ax.set_title(f"Flight-averaged population trajectory ({num_t} flights, {num_n} units)")
# right panel: cumulative explained variance, with a 90% reference line
ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(np.linspace(1, m.size, m.size), m, "o-", ms=3)
ax2.axhline(0.90, color="r", ls="--", alpha=0.5, label="90%")
ax2.set_xlabel("Number of PCs")
ax2.set_ylabel("Cumulative explained variance")
ax2.set_ylim(0, 1.05)
ax2.set_title(f"Cumulative variance explained (participation ratio {p:.1f})")
ax2.legend(loc="lower right")
plt.subplots_adjust(left=0.05, right=0.98, bottom=0.1, top=0.9, wspace=0.25)
