'''
dealing with opticktrack dat
right now just position data
'''

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sgl

from setup import *
from utils import *

trj_0ms = find_trajectory(z_0ms, time_0ms, roi_min = -0.4, roi_max = 0.4)
win = np.round(np.min(np.diff(trj_time)), decimals = 2)

## histogram for z position
hist, bin_edges = np.histogram(z_0ms, bins=200)
bin_edges = bin_edges[1:]
peaks, _ = sgl.find_peaks(hist, height=100,  )

plt.plot(bin_edges, hist)
plt.plot(bin_edges[peaks], hist[peaks], "x")

#plt.show()
