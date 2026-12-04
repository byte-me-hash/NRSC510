"""
PCA fitted on all flights concatenated ("shared PC space"), then every flight is
projected into it: do flights follow a common path through population state space?

figures: "Trial overlaid" 3-D plot (layers chosen by the show_* switches below)
and the cumulative explained variance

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

Why one shared PCA? If each flight had its own PCs (as in PCA.py), PC1 of one flight
need not mean the same thing as PC1 of another, so their trajectories could not be
drawn on the same axes. Fitting one PCA on all flights together gives a single set of
axes, so every flight can be plotted in the same space and compared directly.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA

# star import: runs setup.py and preprocess.py, so their variables exist here
from preprocess import *

# centred activity with all flights concatenated, (units, flights * time)
tsr = periflight_kde_ctr_cct
# the same activity flight by flight, (flights, units, time), for projecting each flight
pfk = periflight_kde_ctr
pca = PCA()
# one PCA for all flights together, so every flight lives in the same PC space
fit = pca.fit(tsr.T)  # .T: one row per time point, one column per unit
var = pca.explained_variance_                     # variance captured by each PC
vre = np.cumsum(pca.explained_variance_ratio_)    # running total: fraction captured by the first 1, 2, 3, ... PCs
# participation ratio: roughly how many dimensions the activity uses (about 12.8 here)
ptr = var.sum() ** 2 / np.sum(var ** 2)
# loadings, (units, PCs)
lod = pca.components_.T

print(f'participation ratio:{ptr}')

## "Trial overlaid": every flight projected into the shared PC space
## switch each layer on or off; with all three off only the axes are drawn
# set each to True or False and re-run the script to change what is drawn
show_trajectory = True   # full trajectory of each flight, coloured by time
show_endpoints  = True   # window start (red) and end (blue) of each flight
show_midpoint   = False  # 200 ms point of each flight (yellow)

# project each flight onto the shared PCs (the PCA is not refitted, so all flights share axes)
proj = [pca.transform(pfk[i].T) for i in range(num_t)]  # each flight: time x PCs

fig = plt.figure(figsize=(9, 7))
# computed_zorder=False: draw by zorder (lines 1, points 2, markers 3) so markers stay on top
ax = fig.add_subplot(projection='3d', computed_zorder=False)
if show_trajectory:
    # grey line per flight, so the order of points along each trajectory is visible
    for n in proj:
        ax.plot(n[:,0],
                n[:,1],
                n[:,2],
                color='lightgrey',
                lw=0.8,
                zorder=1)
    # points coloured by time (dark = entering the arena centre, yellow = 400 ms later)
    for n in proj:
        sc = ax.scatter(n[:,0],
                        n[:,1],
                        n[:,2],
                        c=np.arange(n.shape[0]),
                        cmap='plasma',
                        s=3,
                        zorder=2)
# markers after all trajectories; label once so the legend has one entry per layer
for i, n in enumerate(proj):
    first = i == 0
    # index 199 = 200 ms into the window
    if show_midpoint:
        ax.scatter(n[:,0][199],
                   n[:,1][199],
                   n[:,2][199],
                   c='y',
                   s=35,
                   edgecolors='k',
                   zorder=3,
                   label='midpoint (200 ms)' if first else None)
    # first (0 ms) and last (400 ms) point of each flight's window
    if show_endpoints:
        ax.scatter(n[:,0][0],
                   n[:,1][0],
                   n[:,2][0],
                   c='r',
                   s=40,
                   edgecolors='k',
                   zorder=3,
                   label='window start (entering arena centre, 0 ms)' if first else None)
        ax.scatter(n[:,0][-1],
                   n[:,1][-1],
                   n[:,2][-1],
                   c='b',
                   s=40,
                   edgecolors='k',
                   zorder=3,
                   label='window end (400 ms)' if first else None)

# colour bar only when time-coloured points are drawn, legend only when markers are
if show_trajectory:
    fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.1, label="Time from entering arena centre (ms)")
if show_endpoints or show_midpoint:
    ax.legend(loc="upper left")
# axis labels show how much variance each PC explains
ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
ax.set_zlabel(f"PC3 ({100*pca.explained_variance_ratio_[2]:.1f}%)")
ax.set_title(f"Trial overlaid: {num_t} flights in the shared PC space")

# cumulative explained variance of the shared PCA
hig, ax2 = plt.subplots()
ax2.plot(np.linspace(1, vre.size, vre.size), vre, "o-", ms=3)
# dashed line: how many PCs are needed to explain 90% of the variance
ax2.axhline(0.90, color="r", ls="--", alpha=0.5, label="90%")
ax2.set_xlabel("Number of PCs")
ax2.set_ylabel("Cumulative explained variance")
ax2.set_ylim(0, 1.05)
ax2.set_title(f"Cumulative variance, flights concatenated (participation ratio {ptr:.1f})")
ax2.legend(loc="lower right")
plt.subplots_adjust(left=0.05,
                    right=0.98,
                    bottom=0.1,
                    top=0.9,
                    wspace=0.25)
