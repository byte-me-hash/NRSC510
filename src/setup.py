"""
initialising some variables for the downstream analysis
might even save some value to disk

stage 1 of the pipeline: curated input files -> spike tensor of the 0 m/s block
    spk_tensor_inflight_0ms  (flights x good units x 1 ms bins) = (28, 80, 500)

the two data streams run on different clocks:
    neuropixels spikes and TTL  30 kHz sample indices
    optitrack position          seconds, 50 Hz
the TTL edges cut the recording into stimulus blocks, and optitrack seconds are used
as offsets into the last block (the take and the block have the same length, ~181 s)

reads only from ../../flightlab/data/, never writes anything
"""

import numpy as np
import polars as pl

from plot import *
from utils import *

np.set_printoptions(suppress=True)  # print numbers as plain decimals, not 1e-05 style
file_dir = Path(__file__)  # location of this script, used to find the data folder
HZ = 30000  # neuropixels AP-band sampling rate (samples per second)

# ---------------------------------------------------------------- file locations
# data sits in flightlab/data/ next to the repository folder (see README, step 3)
data_dir = file_dir.parent.parent.parent / "flightlab" / "data"
# ks_dir = pick_path(isdir = True)
ks_dir = (
    data_dir
    / "neuropixel"
    / "2025.06.18.inflight.adjusted.TG894"
    / "tg894_2025.06.18_flight_adj_2025.08.15_kilosort"
)

print(ks_dir)
fname_st = ks_dir / "spike_times.npy"         # spike times, in 30 kHz samples
fname_cluid = ks_dir / "spike_clusters.npy"   # unit ID of each spike
fname_cluinfo = ks_dir / "cluster_info.tsv"   # Phy table, 'group' column = curation label

# TTL sync channel: one 0/1 value per 30 kHz sample, pulses mark block starts/ends
fname_ttl = ks_dir.parent / "2025.06.18_flight_g0_t0.exported.imec0.ap.csv"
# fname_ttl = pick_path()
print(fname_ttl)

# ---------------------------------------------------------------- optitrack position
# Motive export: 6 metadata lines, then the header Frame, Time, rotation X Y Z W, position X Y Z
optk_data_0ms = data_dir / "optitrack" / "tg894" / "2025.06.18_0ms_007.csv"
optk_df_0ms = pl.read_csv(optk_data_0ms, skip_rows=6)  # a table: one row per camera frame (every 20 ms)

# polars renames the repeated X/Y/Z (position) columns to *_duplicated_0, so this keeps time + position
pos_df_0ms = optk_df_0ms.select(pl.col("^Time.*$"), pl.col("^.*duplicated.*$"))
pos_df_0ms.columns = ["sec", "x", "y", "z"]

# turn the table into a plain array with one row per column (time, x, y, z), so each can be pulled out below
pos_ar_0ms = pos_df_0ms.to_numpy().T

time_0ms = pos_ar_0ms[0]  # seconds from the start of the take
x_0ms = pos_ar_0ms[1]     # metres, global coordinates
y_0ms = pos_ar_0ms[2]
z_0ms = pos_ar_0ms[3]     # long axis of the arena; the bird flies back and forth along z

# a flight = one complete pass through the middle of the arena, -0.4 m < z < 0.4 m
# trj_0ms is (n_flights, 2): start and stop time (s) of each pass
trj_0ms = find_trajectory(z_0ms, time_0ms, roi_min=-0.4, roi_max=0.4)
win = np.round(np.min(np.diff(trj_0ms)), decimals=2)  # shortest flight (s), used as the window length

# ---------------------------------------------------------------- TTL -> stimulus blocks
# the sync channel is a square wave: 0 most of the time, 1 during each 20 ms pulse.
# The acquisition system sends a pulse when a stimulus block starts and when it ends,
# so the pulse onsets tell us where each block sits in the neural recording.
ttl_pulses = np.loadtxt(fname_ttl).astype("L")
last_frame = ttl_pulses.shape[0]
events = find_events(ttl_pulses)  # sample index of each rising edge (18 edges = start/end of 9 blocks)
# events = np.insert(events, 0, 0)
##TODO: use np.searchsorted() to slice the conditions

# ---------------------------------------------------------------- spikes
# spike sorting (Kilosort) gives two lists of equal length: when each spike happened
# (as a sample number at 30 kHz) and which unit it was assigned to
st = np.load(fname_st)
cluid = np.load(fname_cluid)

# keep only the units curated as "good" in Phy (80 of 542)
st_g, cluid_g, cluinfo_g = good_unit_only(fname_st, fname_cluid, fname_cluinfo)

# arrange spikes as a raster: one row per unit, one column per 30 kHz sample, 1 where the unit fired.
# Almost every entry is 0, so it is stored "sparse" (only the spikes are kept in memory);
# a full matrix would need 80 x 63 million entries.
# sparse (units x samples) matrix at the native 30 kHz: hz=1 and st_bin=1 keep one column per sample
spks = make_time_neuron_matrix(
    st_g,
    cluid_g,
    hz=1,
    st_bin=1,
    stay_sparse=True,
)

del ttl_pulses  # because it is >180 MB of just square waves sampled at 30000 hz

# cut the recording between consecutive TTL edges; the last interval is block 9 (0 m/s)
intervals = list(zip(events[:-1], events[1:]))      # (start, end) sample of each stretch between pulses
slices = [spks[:, s:e] for s, e in intervals]       # the raster cut into those stretches

mat_0ms = slices[-1].todense()  # last stretch = block 9 (0 m/s); now a full (not sparse) raster

## find duplicated spikes, just to see
# a value of 2 means a unit was given two spikes in the same 1/30000 s sample, which is physiologically
# impossible (refractory period); it is a spike-sorting artefact (4 cases in this block)
cluhz_0ms_dup, frames_0ms_dup = np.where(mat_0ms > 1)

## get rid of them
mat_0ms = np.where(mat_0ms > 1, 1, mat_0ms)

# ---------------------------------------------------------------- align spikes to each flight
## slice them with each trajectory, shift back 50 ms for padding
takeoff_0ms = trj_0ms[:, 0] - 0.05  # each flight's window starts 50 ms before the bird enters the arena centre
# go back from the raster to a list of spikes: for every 1 in the raster, which sample and which unit
# (sample, unit) of every spike in the block
frame_0ms, cluhz_0ms = np.where(mat_0ms.T == 1)
# the transposing is important, keep the spike_time array sorted
st_0ms_sec = frame_0ms / HZ  # samples -> seconds from the start of the block (= start of the take)
# for each flight start, find the position in the (time-sorted) spike list where that flight begins;
# like finding a trial onset in a list of spike timestamps
takeoff_idx_0ms = np.searchsorted(st_0ms_sec, takeoff_0ms)

# split the spikes at each flight start; [1:] drops the spikes before the first flight
st_0ms_list = np.split(st_0ms_sec, takeoff_idx_0ms)[1:]
clu_0ms_list = np.split(cluhz_0ms, takeoff_idx_0ms)[1:]

# spike times relative to each flight's (padded) start, i.e. peri-event times as in a PSTH
# (0 = 50 ms before entering the arena centre)
st_0ms_tk_list = [s - takeoff_0ms[i] for i, s in enumerate(st_0ms_list)]
#below win is padded 100 ms, so 50 ms before and after
# keep only spikes inside the window; every flight gets the same window length (shortest flight + 100 ms)
# so that all trials can be stacked and compared bin by bin
st_0ms_tk_mask_list = [s < win + 0.100 for s in st_0ms_tk_list]
st_0ms_inflight_list = [s[st_0ms_tk_mask_list[i]] for i, s in enumerate(st_0ms_tk_list)]
clu_0ms_inflight_list = [s[st_0ms_tk_mask_list[i]] for i, s in enumerate(clu_0ms_list)]

##  stack them into a tensor(f, n, t), f is flight, n is neuron, t is time

# bin each flight at 1 ms: times are in seconds, so hz=1 and st_bin=1000 gives 1000 bins per second
mat_0ms_inflight_list = [make_time_neuron_matrix(s,
                                                 clu_0ms_inflight_list[i],
                                                 hz=1,
                                                 st_bin=1000,
                                                 reorder_clu=False,
                                                 dtype="int")
                        for i, s in enumerate(st_0ms_inflight_list)]
## if you want raw 1ms spikes, we need to make sure each ms has the same bins
## since make_time_neuron_matrix does not pad
# a flight whose last spike falls early ends up one bin shorter; pad those with an empty (0) final bin
mat_0ms_shape_arr = np.array([s.shape for s in mat_0ms_inflight_list])
mat_0ms_pad_idx = np.where(mat_0ms_shape_arr[:, 1] < mat_0ms_shape_arr.max())[0]
pad_zero = lambda mat: np.pad(mat, [[0, 0], [0, 1]], "constant")

for m in mat_0ms_pad_idx:
    mat_0ms_inflight_list[m] = pad_zero(mat_0ms_inflight_list[m])

# stack the per-flight rasters into one 3-D array (a "tensor"): flights x units x 1 ms bins = (28, 80, 500).
# Think of it as 28 trials of an 80-unit raster, aligned to the same event.
# Bins are capped at 1 spike (a binary spike train), since two spikes within 1 ms are not
# expected given the refractory period.
# final tensor, capped at 1 spike per 1 ms bin
spk_tensor_inflight_0ms = np.stack(mat_0ms_inflight_list)
spk_tensor_inflight_0ms = np.where(
    spk_tensor_inflight_0ms > 1, 1, spk_tensor_inflight_0ms
)

# plot_raster_ks(st_g/30000, cluid_g, ttl_times=events/30000)

# plot_spike_matrix(mat_01)
# plt.show()
