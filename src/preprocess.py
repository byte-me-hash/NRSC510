"""
now we have our spike times by trials tensors,
we performed some statistical preprocessing here

stage 2 of the pipeline: smooth the binary spike tensor from setup.py into firing-rate curves
with a Gaussian kernel density estimate (KDE), then trim, centre and average it for the PCA scripts

main outputs (flights=28, units=80, 1 ms bins)
    periflight_kde           (28, 80, 400)  per flight, padding trimmed
    periflight_kde_ctr       (28, 80, 400)  each unit mean-centred within each flight
    periflight_kde_ctr_cct   (80, 11200)    centred, flights concatenated along time (input to pca_2 / pca_test)
    periflight_kde_avg       (80, 400)      averaged across flights (input to pca_avg)
    pooled_kde               (80, 500)      KDE of the spike train pooled across flights
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
import scipy.stats as ss

# the binary spike tensor from setup.py: 28 flights (trials) x 80 units x 500 one-millisecond bins
from setup import spk_tensor_inflight_0ms as tensor
from utils import get_all_spikes, gkde, center_mat

# Why smooth? A binary spike train (0s and 1s per ms) is too sparse to compare across units
# or trials directly. Smoothing turns each train into a continuous firing-rate estimate,
# like a PSTH but per trial and without hard bin edges. Here every spike is replaced by a
# small Gaussian bump (standard deviation 20 ms) and the bumps are summed.
kde_bw = 20                       # KDE bandwidth in 1 ms bins (= 20 ms)
num_p = tensor.shape[-1] - 100    # bins left after removing the 2 x 50 ms padding
num_t = tensor.shape[0]           # number of flights (trials)
num_n = tensor.shape[1]           # number of units
which_n = 10
points = np.linspace(0, num_p - 1, num_p)
across_trials_avg = np.average(tensor, axis=0)  # mean spike train across flights (units x bins), unsmoothed

"""
different approaches:
1. pooled spike train -> kde (automatic or fixed bw)
2. periflight kde, same bw -> averaged kde
3. same as above, automatic bw
4. trial-avged spike train  --> kde
"""

# pooled spike train -> kde
# add up all flights per unit, smooth once, then scale by the mean spike count per flight
pooled = tensor.sum(axis=0)  # spikes per unit per bin, summed over all 28 flights

pooled_spk_count = pooled.sum(axis=1) / num_t  # average number of spikes per flight, per unit
pooled_kde = np.stack([gkde(row, bw=kde_bw) for row in pooled], axis=0)

# rescale so the curve reflects one average flight rather than all flights added together
pooled_kde = pooled_kde * pooled_spk_count[:, None]

# periflight kde,
# smooth every unit on every flight separately (gkde's default bandwidth is also 20 bins)
# result is in spikes per 1 ms bin; multiply by 1000 for spikes/s if needed.
# The 50 ms on either side were only there so smoothing near the window edges has data to use.
periflight_kde = np.apply_along_axis(gkde, axis=-1, arr=tensor)[:,:,50:-50]  # drop the 50 ms padding on each side
# summary statistics (kept for exploration, not used further below)
mu_prflt_kde_t = periflight_kde.mean(axis=(1, 2), keepdims=True)  # global trial avg
sd_prflt_kde = periflight_kde.std(axis=(1, 2), keepdims=True)
mu_prflt_kde_n = periflight_kde.mean(axis=-1, keepdims=True)  # neuron avg within trial

# subtract each unit's mean within each flight, so PCA describes changes over the flight, not baseline rate.
# Without this, the first PC would mostly separate high-rate from low-rate units.
periflight_kde_ctr = np.apply_along_axis(center_mat, axis=-1, arr=periflight_kde)
# (flights, units, time) -> (units, flights * time): one long recording made of the flights back to back.
# This is the format PCA needs: one row per unit, one column per moment in time (11,200 = 28 x 400).
periflight_kde_ctr_cct = periflight_kde_ctr.transpose(1,0,2).reshape(num_n, -1)
# average flight, per unit: the smoothed equivalent of a PSTH for each unit (80 units x 400 ms)
periflight_kde_avg = periflight_kde.mean(axis=0)
