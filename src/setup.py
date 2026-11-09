'''
initalzing some variables for the downstream analysis
might even save some value to disk
'''
import numpy as np
import polars as pl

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

optk_data_0ms = data_dir / "optitrack" / "tg894" / "2025.06.18_0ms_007.csv"
optk_df_0ms = pl.read_csv(optk_data_0ms, skip_rows=6)

pos_df_0ms = optk_df_0ms.select(pl.col("^Time.*$"), pl.col("^.*duplicated.*$"))
pos_df_0ms.columns = ['sec', 'x', 'y', 'z']



pos_ar_0ms = pos_df_0ms.to_numpy().T

time_0ms = pos_ar_0ms[0]
x_0ms = pos_ar_0ms[1]; y_0ms = pos_ar_0ms[2]; z_0ms = pos_ar_0ms[3]

trj_0ms = find_trajectory(z_0ms, time_0ms, roi_min = -0.4, roi_max = 0.4)
win = np.round(np.min(np.diff(trj_time)), decimals = 2)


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

## bin them to 1ms

#plot_raster_ks(st_g/30000, cluid_g, ttl_times=events/30000)

#plot_spike_matrix(mat_01)
#plt.show()
