"""
PCA fitted separately on each flight, to ask whether the low-dimensional structure
is the same from flight to flight

figures: |PC3| loadings across flights, principal angles between flights' PC1 axes,
unit loadings of flight 0; set graph = True for per-flight trajectory plots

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
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA

# star import: runs setup.py and preprocess.py, so their variables (periflight_kde, num_t, ...) exist here
from preprocess import *

# graph = True draws a 3-D trajectory + scree plot for every flight (28 extra figures)
graph = False
tsr = periflight_kde  # smoothed activity per flight, (flights, units, time)
# the same PCA object is refitted on each flight below
pca = PCA()

# filled with one entry per flight in the loop below
pca_list = []   # the fitted PCA (see Known issues in the README)
var_list = []   # explained-variance ratio of each PC
trf_list = []   # the flight's activity re-expressed on its PCs (its trajectory)
lod_list = []   # loadings: how much each unit contributes to each PC
ptr_list = []   # participation ratio

# PCA fitted separately on each flight: samples = 400 time bins, features = 80 units
for n in range(num_t):
    # tsr[n] is (units, time); .T flips it to (time, units) because PCA expects one row per sample
    pca_list.append(pca.fit(tsr[n].T))          # fit: find this flight's PCs
    trf_list.append(pca.transform(tsr[n].T))    # transform: express the activity in PC coordinates
    var_list.append(pca.explained_variance_ratio_)
    lod_list.append(pca.components_.T)          # (units, PCs) after the flip
    var = pca.explained_variance_               # variance captured by each PC (not as a fraction)
    # participation ratio (sum of eigenvalues)^2 / sum of squared eigenvalues:
    # roughly how many dimensions the activity really uses
    ptr_list.append(var.sum() ** 2 / np.sum(var**2))

# per-flight results stacked over flights
# trf_tsr: projections (flights, time, PCs); var_mat: explained-variance ratios (flights, PCs)
# lod_tsr: loadings (flights, units, PCs); ptr_arr: participation ratio per flight
# note: pca_list holds 28 references to the same, last-fitted PCA object (see README, Known issues)
trf_tsr = np.array(trf_list)
pca_tsr = np.array(pca_list)
var_mat = np.array(var_list)
lod_tsr = np.array(lod_list)
ptr_arr = np.array(ptr_list)


# angle between the first-k-PC subspaces of every pair of flights
# 0 deg = same axes, 90 deg = orthogonal; with k = 1 this is the angle between PC1 axes
k = 1 

A = np.zeros((num_t, num_t))  # 28 x 28 table, filled below: A[i, j] = angle between flights i and j

# visit every pair of flights once (j starts at i, so each pair is computed only once)
for i in range(num_t):
    for j in range(i, num_t):

        # subspace_angles returns the principal angles (radians) between the two sets of axes
        theta = np.degrees(
            subspace_angles(
                lod_tsr[i][:, :k],   # flight i's first k PCs (each is a direction in 80-unit space)
                lod_tsr[j][:, :k]    # flight j's first k PCs
            )
        )

        A[i, j] = A[j, i] = theta.mean()  # symmetric: angle(i, j) = angle(j, i)

# which flight, and how many PCs, to show in the last figure
trial = 0
k = 5

W_trial = lod_tsr[trial, :, :k]  # loadings of one flight on its first k PCs

plt_list = []
if graph:
    # one figure per flight: its own PC trajectory (left) and scree plot (right)
    for i in range(num_t):
        n = trf_tsr[i]                 # this flight projected onto its own PCs, (time, PCs)
        m = np.cumsum(var_mat[i])      # cumulative explained variance
        fig = plt.figure(figsize=(12,5))
        gs = GridSpec(1,2, width_ratios=[2,1])
        #fig, ax = plt.subplots(figsize=(12,5), subplot_kw={"projection": "3d"})
        ax = fig.add_subplot(gs[0], projection='3d')
        # trajectory coloured by time, with a grey line joining consecutive points
        ax.scatter(n[:,0],
                   n[:,1],
                   n[:,2],
                   c=np.arange(n.shape[0]),
                   cmap='plasma',
                   s=10)
        ax.plot(n[:,0],
                n[:,1],
                n[:,2],
                color='lightgrey')
        ax.set_xlabel(f"PC1 ({100*var_mat[i][0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100*var_mat[i][1]:.1f}%)")
        ax.set_zlabel(f"PC3 ({100*var_mat[i][2]:.1f}%)")
        ax.set_title(f"Flight {i}")
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(np.linspace(1, m.size, m.size), m, "o-")
        ax2.set_xlabel("Number of PCs")
        ax2.set_ylabel("Cumulative explained variance")
        ax2.set_title(f"Flight {i}: cumulative variance explained")
        plt.subplots_adjust(left=0.05,
                        right=0.98,
                        bottom=0.1,
                        top=0.9,
                        wspace=0.25)
        plt_pair = [fig, ax, ax2]  # keep handles so figures can be adjusted later
        plt_list.append(plt_pair)

# heatmap of |loading| on one PC (index 2 = PC3) for every unit and flight:
# do the same units dominate this component on every flight?
pc = 2

W = np.abs(lod_tsr[:, :, pc])  # (flights, units); sign is arbitrary in PCA, so use magnitude

# ---- figure 1: |loading| of every unit on one PC, flight by flight
plt.figure(figsize=(10,8))
# units on the y-axis, flights on the x-axis
plt.imshow(
    W.T,
    aspect='auto',
    cmap='viridis',
    origin='lower'
)
plt.colorbar(label='|loading|')
plt.xlabel('Flight')
plt.ylabel('Unit')
plt.title(f'Absolute PC{pc + 1} loadings of each unit, PCA fitted per flight')


# ---- figure 2: principal-angle matrix A from above
# if flights shared the same PC1, this would be dark (near 0 deg) everywhere
plt.figure(figsize=(7,6))
plt.imshow(A, cmap='viridis', origin='lower')
plt.colorbar(label='Principal angle (deg)')
plt.xlabel('Flight')
plt.ylabel('Flight')
plt.title('Angle between PC1 axes, all flight pairs')

# ---- figure 3: signed loadings of each unit on the first k PCs of one flight
plt.figure(figsize=(6,8))
plt.imshow(
    W_trial,
    aspect='auto',
    cmap='RdBu_r',
    # symmetric colour limits so zero is white: red = positive, blue = negative loading
    vmin=-np.max(np.abs(W_trial)),
    vmax=np.max(np.abs(W_trial)),
    origin='lower'
)
plt.colorbar(label='Loading')
plt.xticks(range(k), [f'PC{c + 1}' for c in range(k)])  # label columns PC1..PCk
plt.xlabel('Principal component')
plt.ylabel('Unit')
plt.title(f'Flight {trial}: unit loadings on the first {k} PCs')
