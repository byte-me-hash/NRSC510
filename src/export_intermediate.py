'''
save the intermediate outputs of the pipeline to disk
these are the files in intermediate/ on Dataverse; a re-run should reproduce them exactly

usage (from src/):
    uv run python export_intermediate.py              # writes to intermediate/ next to NRSC510/
    uv run python export_intermediate.py <out_dir>    # or anywhere else

the default follows the Dataverse layout, where intermediate/ sits beside NRSC510/ and flightlab/
(this overwrites a downloaded intermediate/; pass <out_dir> to keep it for comparison)
'''
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no windows; setup.py imports plotting code
# ("Agg" draws figures in memory only, so this also runs on machines without a screen)

import numpy as np
from sklearn.decomposition import PCA

from setup import spk_tensor_inflight_0ms, cluinfo_g, trj_0ms  # runs setup.py
from preprocess import periflight_kde, periflight_kde_ctr_cct, periflight_kde_avg

# output folder: first command-line argument, otherwise intermediate/ next to the repository
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent.parent / "intermediate"
out.mkdir(parents=True, exist_ok=True)

# binary spike tensor (flights x units x 1 ms bins), stored compactly as uint8
np.save(out / "spk_tensor_inflight_0ms.npy", spk_tensor_inflight_0ms.astype(np.uint8))
# KDE-smoothed tensors from preprocess.py
np.save(out / "periflight_kde.npy", periflight_kde)
np.save(out / "periflight_kde_ctr_cct.npy", periflight_kde_ctr_cct)
np.save(out / "periflight_kde_avg.npy", periflight_kde_avg)
# Kilosort IDs of the good units, in the row order of the tensors above
np.save(out / "good_cluster_ids.npy", cluinfo_g)
# start/stop time (s) of each detected flight, relative to the OptiTrack take
np.savetxt(out / "flights_0ms.csv", trj_0ms, delimiter=",",
           header="start_sec,stop_sec", comments="", fmt="%.3f")

# summary numbers, to compare against the "Checking your results" table in the README
var = PCA().fit(periflight_kde_ctr_cct.T).explained_variance_  # same shared PCA as pca_2.py
print(f"saved to {out}")
print(f"spike tensor {spk_tensor_inflight_0ms.shape}, {int(spk_tensor_inflight_0ms.sum())} spikes")
print(f"smoothed tensor {periflight_kde.shape}, sum {periflight_kde.sum():.2f}")
print(f"{len(cluinfo_g)} good units, {len(trj_0ms)} flights")
print(f"participation ratio {var.sum() ** 2 / np.sum(var ** 2):.2f}")
