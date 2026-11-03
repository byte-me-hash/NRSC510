'''
initalzing some variables for the downstream analysis
might even save some value to disk
'''
import numpy as np
import polars as pl
import pandas as pd

from plot import *
from utils import *

data_dir = Path("../../flightlab/data")
#ks_dir = pick_path(isdir = True)
ks_dir = Path("../../flightlab/data/neuropixel/2025.06.18.inflight.adjusted.TG894/tg894_2025.06.18_flight_adj_2025.08.15_kilosort")
print(ks_dir)
fname_st = ks_dir / 'spike_times.npy'
fname_cluid = ks_dir / 'spike_clusters.npy'
fname_cluinfo = ks_dir / 'cluster_info.tsv'

fname_ttl = ks_dir.parent / "2025.06.18_flight_g0_t0.exported.imec0.ap.csv"
#fname_ttl = pick_path()
print(fname_ttl)

optk_data = data_dir / "optitrack" / "tg894" / "2025.06.18_0ms_007.csv"
optk_df = pl.read_csv(optk_data, skip_rows=6)

pos_df = optk_df.select(pl.col("^Time.*$"), pl.col("^.*duplicated.*$"))
pos_df.columns = ['sec', 'x', 'y', 'z']



pos_ar = pos_df.to_numpy().T

time = pos_df[0]
x = pos_ar[1]; y = pos_ar[2]; z = pos_ar[3]
ttl_pulses = np.loadtxt(fname_ttl).astype('L')
last_frame = ttl_pulses.shape[0]
events = find_events(ttl_pulses)
events = np.insert(events, 0, 0)
##TODO: you know you want to slice the raw spike_times array and not the 
##      finalized csc matrix. For perfomance of course. 
##      Because if we want to use the most precise TTl pulse rising edge
##      sample to index the array, we would also want the spike_times to be
##      in the same sampling rate. But a binarized spk matrix at sample rate 
##      is just too sparse and too big to work with.
##      Make it happen. Later, of course. just used the hack rn.
st = np.load(fname_st)
cluid = np.load(fname_cluid)

st_g, cluid_g, cluinfo_g = good_unit_only(fname_st, fname_cluid, fname_cluinfo)

spks = make_time_neuron_matrix(st_g, 
                               cluid_g, 
                               hz = 1,
                               st_bin = 1,
                               stay_sparse = True,
                               )

del ttl_pulses # because it is >180 MB of just square waves sampled at 30000 hz

intervals = list(zip(events[:-1], events[1:])) 
slices = [spks[:, s:e] for s, e in intervals] 

mat_0ms = slices[-1].todense()

## find dupplicated spikes, just to see
cluster_dup, frames_dup = np.where(mat_0ms > 1) 

## get rid of them
mat_0ms = np.where(mat_0ms > 1, 1, mat_0ms)


#plot_raster_ks(st_g/30000, cluid_g, ttl_times=events/30000)

#plot_spike_matrix(mat_01)
#plt.show()
