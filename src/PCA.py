import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA

from preprocess import *

tsr = periflight_kde
pca = PCA()

pca_list = []
var_list = []
for n in range(num_t):
    pca_list.append(pca.fit_transform(tsr[n].T))
    var_list.append(np.cumsum(pca.explained_variance_ratio_))

pca_tsr = np.array(pca_list)
var_mat = np.array(var_list)

for i in range(num_t):
    n = pca_tsr[i]
    m = var_mat[i]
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
