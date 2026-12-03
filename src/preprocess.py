"""
now we have our spike times by trails tensors,
we performed some statisical preprocessing here
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
import scipy.stats as ss

from setup import spk_tensor_inflight_0ms as tensor
from utils import get_all_spikes, gkde, center_mat

kde_bw = 20
num_p = tensor.shape[-1] - 100
num_t = tensor.shape[0]
num_n = tensor.shape[1]
which_n = 10
points = np.linspace(0, num_p - 1, num_p)
across_trials_avg = np.average(tensor, axis=0)

"""
different approaches:
1. pooled spike train -> kde (automatic or fixed bw)
2. periflight kde, same bw -> averaged kde
3. same as above, automatic bw
4. trial-avged spike train  --> kde
"""

# pooled spike train -> kde
pooled = tensor.sum(axis=0)

pooled_spk_count = pooled.sum(axis=1) / num_t
pooled_kde = np.stack([gkde(row, bw=kde_bw) for row in pooled], axis=0)

pooled_kde = pooled_kde * pooled_spk_count[:, None]

# periflight kde,
periflight_kde = np.apply_along_axis(gkde, axis=-1, arr=tensor)[:,:,50:450]
mu_prflt_kde_t = periflight_kde.mean(axis=(1, 2), keepdims=True)  # global trial avg
sd_prflt_kde = periflight_kde.std(axis=(1, 2), keepdims=True)
mu_prflt_kde_n = periflight_kde.mean(axis=-1, keepdims=True)  # neuron avg within trial

periflight_kde_ctr = np.apply_along_axis(center_mat, axis=-1, arr=periflight_kde)
periflight_kde_ctr_cct = periflight_kde_ctr.transpose(1,0,2).reshape(80, -1)
periflight_kde_avg = periflight_kde.mean(axis=0)
