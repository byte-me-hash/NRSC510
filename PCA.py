import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from utils import *


ks_dir = pick_path(isdir = True)
print(ks_dir)
st_file = ks_dir / 'spike_times.npy'
cluid_file = ks_dir / 'spike_clusters.npy' 
cluinfo_file = ks_dir / 'cluster_info.tsv'

st, cluid = good_unit_only(st_file, cluid_file, cluinfo_file)

ts_mat = make_time_neuron_matrix(st, cluid, st_bin=10)

st_mat = ts_mat.T.astype(np.uint)

pca = PCA()

scores = pca.fit_transform(st_mat)

plt.figure(figsize=(6, 6))

plt.plot(
    scores[:, 0],
    scores[:, 1],
    lw=1,
    alpha=0.8,
)

plt.xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)")
plt.ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)")
plt.title("Neural Population Trajectory")
plt.tight_layout()
plt.show()
