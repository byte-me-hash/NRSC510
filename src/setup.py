'''
initalzing some variables for the downstream analysis
might even save some value to disk
'''
import numpy as np
import polars as pl

from plot import *
from utils import *

np.set_printoptions(suppress=True)
file_dir = Path(__file__)
HZ = 30000

data_dir = file_dir.parent.parent.parent/ 'flightlab' / 'data'
#ks_dir = pick_path(isdir = True)
ks_dir = data_dir /'neuropixel'/'2025.06.18.inflight.adjusted.TG894' /'tg894_2025.06.18_flight_adj_2025.08.15_kilosort'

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
win = np.round(np.min(np.diff(trj_0ms)), decimals = 2)

ttl_pulses = np.loadtxt(fname_ttl).astype('L')
last_frame = ttl_pulses.shape[0]
events = find_events(ttl_pulses)
#events = np.insert(events, 0, 0)
##TODO: use np.searchsorted() to slice the conditions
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
cluhz_0ms_dup, frames_0ms_dup = np.where(mat_0ms > 1) 

## get rid of them[[1, 2], [3, 4]]
mat_0ms = np.where(mat_0ms > 1, 1, mat_0ms)

## slice them with each trajectory
takeoff_0ms = trj_0ms[:,0]
frame_0ms, cluhz_0ms = np.where(mat_0ms.T == 1) 
#the tranposing is important, keep the spike_time array sorted 
st_0ms_sec = frame_0ms/HZ
takeoff_idx_0ms = np.searchsorted(st_0ms_sec, takeoff_0ms)

st_0ms_list = np.split(st_0ms_sec, takeoff_idx_0ms)[1:]
clu_0ms_list = np.split(cluhz_0ms, takeoff_idx_0ms)[1:]

st_0ms_tk_list = [s - takeoff_0ms[i] for i, s in enumerate(st_0ms_list)]
st_0ms_tk_mask_list = [s <= win for s in st_0ms_tk_list]
st_0ms_inflight_list = [s[st_0ms_tk_mask_list[i]] for i,s in enumerate(st_0ms_tk_list)]
clu_0ms_inflight_list = [s[st_0ms_tk_mask_list[i]] for i,s in enumerate(clu_0ms_list)]

##  stack them into a tensor(f, n, t), f is flight, n is neuron, t is time

mat_0ms_inflight_list = [make_time_neuron_matrix(s, 
                                                 clu_0ms_inflight_list[i], 
                                                 hz = 1, 
                                                 st_bin = 1000,
                                                 reorder_clu=False,
                                                 dtype='int') 
                        for i, s in enumerate(st_0ms_inflight_list)]
## if you want raw 1ms spikes, we need to make sure each milsec has the same bins
## since make_time_neuron_matrix does not pad
mat_0ms_shape_arr = np.array([s.shape for s in mat_0ms_inflight_list])
mat_0ms_pad_idx = np.where(mat_0ms_shape_arr[:,1] < mat_0ms_shape_arr.max())[0]
pad_zero = lambda mat: np.pad(mat, [[0,0], [0,1]], "constant")

for m in mat_0ms_pad_idx:
     mat_0ms_inflight_list[m] = pad_zero(mat_0ms_inflight_list[m])

spk_tensor_inflight_0ms = np.stack(mat_0ms_inflight_list)
spk_tensor_inflight_0ms = np.where(spk_tensor_inflight_0ms > 1, 1, spk_tensor_inflight_0ms)

#plot_raster_ks(st_g/30000, cluid_g, ttl_times=events/30000)

#plot_spike_matrix(mat_01)
#plt.show()
