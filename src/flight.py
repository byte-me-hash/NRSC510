'''
dealing with opticktrack dat
right now just position data
'''

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sgl

from setup import *
from utils import *

trj_idx = find_trajectory(z, time, roi_min = -0.4, roi_max = 0.4)
## histogram for z position
hist, bin_edges = np.histogram(z, bins=200)
bin_edges = bin_edges[1:]
peaks, _ = sgl.find_peaks(hist, height=100,  )

plt.plot(bin_edges, hist)
plt.plot(bin_edges[peaks], hist[peaks], "x")

plt.show()
