import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA

from preprocess import *

graph = False
tsr = periflight_kde
pca = PCA()

pca_list = []
var_list = []
trf_list = []
lod_list = []
ptr_list = []

for n in range(num_t):
    pca_list.append(pca.fit(tsr[n].T))
    trf_list.append(pca.transform(tsr[n].T))
    var_list.append(pca.explained_variance_ratio_)
    lod_list.append(pca.components_.T)
    var = pca.explained_variance_
    ptr_list.append(var.sum() ** 2 / np.sum(var**2))

trf_tsr = np.array(trf_list)
pca_tsr = np.array(pca_list)
var_mat = np.array(var_list)
lod_tsr = np.array(lod_list)
ptr_arr = np.array(ptr_list)


k = 1 

A = np.zeros((num_t, num_t))

for i in range(num_t):
    for j in range(i, num_t):

        theta = np.degrees(
            subspace_angles(
                lod_tsr[i][:, :k],
                lod_tsr[j][:, :k]
            )
        )

        A[i, j] = A[j, i] = theta.mean()

trial = 0
k = 5

W = lod_tsr[trial, :, :k]

plt_list = []
if graph:
    for i in range(num_t):
        n = trf_tsr[i]
        m = np.cumsum(var_mat[i])
        fig = plt.figure(figsize=(12,5))
        gs = GridSpec(1,2, width_ratios=[2,1])
        #fig, ax = plt.subplots(figsize=(12,5), subplot_kw={"projection": "3d"})
        ax = fig.add_subplot(gs[0], projection='3d')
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
        ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
        ax.set_zlabel(f"PC3 ({100*pca.explained_variance_ratio_[3]:.1f}%)")
        ax.set_title(f"Trial {i}")
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(np.linspace(1, m.size, m.size), m, "o-")
        ax2.set_title(f"Trail {i} cumlative sum of variance explained by PCs") 
        plt.subplots_adjust(left=0.05,
                        right=0.98,
                        bottom=0.1,
                        top=0.9,
                        wspace=0.25)
        plt_pair = [fig, ax, ax2]
        plt_list.append(plt_pair)

pc = 2

W = np.abs(lod_tsr[:, :, pc])

plt.figure(figsize=(10,8))
plt.imshow(
    W.T,
    aspect='auto',
    cmap='viridis',
    origin='lower'
)
plt.colorbar(label='|loading|')
plt.xlabel('Trial')
plt.ylabel('Neuron')
plt.title(f'Absolute PC{pc + 1} loadings across trials')


plt.figure()
plt.imshow(A, cmap='viridis')
plt.colorbar(label='Mean Principal angle(deg)')
plt.xlabel('trial')
plt.ylabel('trial')

plt.figure(figsize=(6,8))
plt.imshow(
    W,
    aspect='auto',
    cmap='RdBu_r',
    vmin=-np.max(np.abs(W)),
    vmax=np.max(np.abs(W))
)
plt.colorbar(label='Loading')
plt.xlabel('PC')
plt.ylabel('Neuron')
plt.title(f'Trial {trial}')
