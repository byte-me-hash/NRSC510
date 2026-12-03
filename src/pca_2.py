import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from sklearn.decomposition import PCA

from preprocess import *

tsr = periflight_kde_ctr_cct
pfk = periflight_kde_ctr
pca = PCA()
fit = pca.fit(tsr.T)
var = pca.explained_variance_
vre = np.cumsum(pca.explained_variance_ratio_)
ptr = var.sum() ** 2 / np.sum(var ** 2)
lod = pca.components_.T

print(f'participation ratio:{ptr}')

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
for i in range(num_t):
    n = pfk[i].T
    #m = var[i]
    gs = GridSpec(1,2, width_ratios=[2,1])
    n = pca.transform(n)
    #fig, ax = plt.subplots(figsize=(12,5), subplot_kw={"projection": "3d"})
    '''
    ax.scatter(n[:,0],
               n[:,1],
               n[:,2],
               c=np.arange(n.shape[0]),
               cmap='plasma',
               s=5)
    '''
    ax.scatter(n[:,0][-1],
               n[:,1][-1],
               n[:,2][-1],
               c='b',
               s=20)
    '''
    ax.scatter(n[:,0][199],
               n[:,1][199],
               n[:,2][199],
               c='y',
               s=5)
    '''
    ax.scatter(n[:,0][0],
               n[:,1][0],
               n[:,2][0],
               c='r',
               s=20
               )
    '''
    ax.plot(n[:,0],
            n[:,1],
            n[:,2],
            color='lightgrey')
    '''
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({100*pca.explained_variance_ratio_[3]:.1f}%)")
    ax.set_title("Trial overlaid")

ax.legend()

hig, ax2 = plt.subplots()
ax2.plot(np.linspace(1, vre.size, vre.size), vre, "o-")
ax2.set_title("cumlative sum of variance explained by PCs") 
plt.subplots_adjust(left=0.05,
                    right=0.98,
                    bottom=0.1,
                    top=0.9,
                    wspace=0.25)
