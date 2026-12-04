'''
dealing with OptiTrack data
right now just position data

an exploratory check of the behaviour data: a histogram of where the bird is along the
arena's long axis (z). Most frames pile up at the two ends, where the bird spends its
time between flights; the stretch in between is crossed quickly during flights. The region used to define a
flight (-0.4 m < z < 0.4 m) should sit inside that quickly crossed stretch.
'''

import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as sgl

from setup import *               # runs setup.py: loads the position data (z_0ms, time_0ms, ...)
from utils import *

# same flight detection as setup.py: complete passes through -0.4 m < z < 0.4 m
trj_0ms = find_trajectory(z_0ms, time_0ms, roi_min = -0.4, roi_max = 0.4)
win = np.round(np.min(np.diff(trj_0ms)), decimals = 2)  # shortest flight duration (s)

# where does the bird spend its time along the arena's long axis?
# peaks = the two ends of the arena; the shaded band is the flight detection region
## histogram for z position
hist, bin_edges = np.histogram(z_0ms, bins=200)  # number of 50 Hz frames in each of 200 z bins
bin_edges = bin_edges[1:]                        # right edge of each bin, to pair with hist
peaks, _ = sgl.find_peaks(hist, height=100,  )  # bins with > 100 frames that stand out from their neighbours

plt.figure(figsize=(8, 4))
plt.plot(bin_edges, hist, label="OptiTrack frames")
plt.plot(bin_edges[peaks], hist[peaks], "x", label="peaks (ends of the arena)")
# shade the region used by find_trajectory to define a flight
plt.axvspan(-0.4, 0.4, color="grey", alpha=0.15, label="flight detection region")
plt.xlabel("z position (m)")
plt.ylabel("Number of frames (50 Hz)")
plt.title(f"Where the bird spends time along the arena, 0 m/s block ({len(trj_0ms)} flights)")
plt.legend()
plt.tight_layout()

#plt.show()
