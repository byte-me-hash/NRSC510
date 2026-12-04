'''
utils for loading data (e.g. choosing folder/files, make a matrix etc)

helper functions used by setup.py and preprocess.py:
    good_unit_only           keep spikes from Phy-curated "good" units
    make_time_neuron_matrix  spike times + unit IDs -> (units x time bins) matrix
    find_events              rising/falling edges of a 0/1 square wave (TTL, region of interest)
    find_trajectory          start/stop times of complete passes through a region (flights)
    get_all_spikes, gkde     Gaussian kernel density estimate of a binned spike train
    center_mat, soft_norm    simple normalisations
'''
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csc_array            # sparse matrix: stores only the non-zero entries (the spikes)
from sklearn.neighbors import KernelDensity   # Gaussian kernel density estimate, used for smoothing

def pick_path(isdir = False, data_name = 'data_name'):  # interactive file picker, not used by default
    '''
    it will give you a windows to choose your file
    returns a Path and gets out of your way
    tkinter is imported here so the rest of the module works without a display
    '''
    from tkinter import Tk, filedialog
    root = Tk()
    root.withdraw()  # hide the empty main window, show only the file dialog
    if isdir:
        path = filedialog.askdirectory(initialdir='../../data', title = data_name)
    else:
        path = filedialog.askopenfilename(initialdir='../../data', title = data_name)
    return Path(path) if path else None

def good_unit_only(fname_st, fname_cluid, fname_cluinfo):
    '''
    for already curated phy data
    returns the spike times and unit IDs of "good" units only, and the list of good unit IDs
    '''
    spike_time = np.load(fname_st)       # one entry per spike, in samples
    spike_cluid = np.load(fname_cluid)   # unit ID of each spike
    clu_info = pl.read_csv(fname_cluinfo, separator='\t')  # one row per unit

    # 'group' holds the manual Phy label: good / mua / noise
    good_clu = (clu_info.filter(pl.col("group") == "good").get_column("cluster_id").to_numpy())
    mask = np.isin(spike_cluid, good_clu)  # True for spikes that belong to a good unit

    return spike_time[mask], spike_cluid[mask], good_clu

def make_time_neuron_matrix(st,
            			    clu,
		            	    hz=30000,
			                st_bin=1000,
			                reorder_clu=True,
			                stay_sparse=False,
			                dtype="float32"):
    '''
    Taken from Rastermap from MouseLand HHMI, Stringer and Pachitariu
    makes Spike time matrix from Kilosort output, spike_time.npy and spike_cluster.npy
    we assume they have been loaded in memory and can be passed as np.array
    since sometimes we filter them (eg. good unit), we will assume they are already np array.
    st_bin determines how many bins per second, hz is sample rate

    each spike time is converted to a bin index, floor(st / hz * st_bin), and counted in
    row = unit, column = bin; e.g. hz=1, st_bin=1000 turns times in seconds into 1 ms bins
    '''
    # make sure both are flat 1-D arrays
    st = st.squeeze()
    clu = clu.squeeze()
    if reorder_clu:
        # renumber unit IDs as 0..n-1 so they can be used as row indices
        _, clu = np.unique(clu, return_inverse=True)
    if len(st) != len(clu):
        raise ValueError("spike times and clusters must have same length")
    # sparse matrix: one entry per spike at (unit, bin); repeated (unit, bin) pairs add up
    # csc_array((values, (rows, columns))) builds the matrix from a list of entries:
    # value 1 for every spike, row = its unit, column = its time bin
    spks = csc_array((np.ones(len(st), "uint8"),
                    (clu, np.floor(st / hz * st_bin).astype("int"))))
    # a dense copy is easier to work with but uses much more memory at 30 kHz
    if stay_sparse == False:
        spks = spks.todense().astype(dtype)
    return spks

def find_events(sqw, falling=False):
    '''
    find the rising or falling edges of a squarewave. the squarewave is either 0 and 1
    or true and false.
    if it is boolean it gives the index of edges but it does not differentiate it,
    thus we convert it into 0 and 1
    scenario:
    input:     TTL pulses of neuropixel recording that marks an event,
               it should be the in the same sampling rate
               as the voltage traces. this will be a 1D-array with 1 and 0 that represents a square wave
    output:    the index of each events in the original sample, or the rising edges of each square wave
    Rationale: In order to maximise the precision, this is to be used with an **unbinned** spike train
               also known as a binarized spike train, in its original sampling rate
    '''
    # example: sqw = 0 0 1 1 1 0 0  ->  np.diff = 0 1 0 0 -1 0  ->  rise at index 2, fall at index 5
    sqw = sqw + 0  # booleans -> 0/1 integers
    # a 0 -> 1 step gives diff = +1 (rising edge), 1 -> 0 gives -1 (falling edge);
    # +1 so the index points at the first sample after the change
    rise = np.where(np.diff(sqw)== 1)[0] + 1
    fall = np.where(np.diff(sqw)==-1)[0] + 1

    # by default only the rising edges (event onsets) are returned
    if falling:
        return rise, fall
    else:
        return rise

def find_trajectory(z, time, roi_min, roi_max):
    '''
    find trajectory based on if a bird passes through a region of interest fully
    return the timestamps with
    returns an (n, 2) array: time of entering and time of leaving the region, one row per pass
    '''
    if z.shape != time.shape:
        raise ValueError("find_trajectory: your data is wrong")

    # outside the region = below its lower bound or above its upper bound
    below = z < roi_min
    above = z > roi_max

    roi = ~np.logical_or(above, below)  # True while the bird is inside the region

    # i did not anticipate this function to be useful here
    # entering the region = rising edge of roi, leaving = falling edge
    ins, outs = find_events(roi, falling=True)
    i = np.searchsorted(ins, outs)  # for each exit, how many entries came before it

    # every entry must be followed by exactly one exit, in order
    if len(ins) != len(outs):
        raise ValueError("find_trajectory: you got different # of ins/outs")
    if np.any(i[:-1] >= i[1:]):
        raise ValueError("find_trajectory: your ins/outs isn't sorted")
    if np.any(np.diff(i) != 1):
        raise ValueError("find_trajectory: your ins/outs isn't sorted")

    # convert frame indices to times (s)
    start = time[ins]
    stop  = time[outs]

    return np.column_stack((start, stop))

def get_takeoff_landing(traj, z, time):  # unfinished, not used yet
    '''
    find where abs(speed) is above 0, cross reference with trajectory
    unfinished: computes movement direction but does not use it yet, returns None
    '''
    # True where z is increasing (moving one way along the arena), False where decreasing
    s = np.pad(np.diff(z), [1,0] ,constant_values=0)
    s = np.where(s>=0, True, False)
    ins_p, outs_p = find_events(s, falling=True)
    ins_n, outs_n = find_events(~s, falling=True)
    #TODO: find ins/outs closes to in/outs of traj
    return None


def get_all_spikes(arr):
    '''
    given a pooled spike trains from multiple trials or neurons
    turns a binned spike train (spike count per bin) into a list of spike positions;
    a bin with 2 spikes appears twice, so the KDE weights it correctly
    '''
    # example: arr = [0, 1, 0, 2]  ->  spike positions [1, 3, 3]
    maxx = arr.max()
    arr_list = []
    for c in range(1, maxx + 1):
        arr_list.append(np.where(arr >= c)[0])  # bins with at least c spikes
    if maxx == 0:
    # some neuron had zero spikes in the trial window
        return np.array([])
    return np.sort(np.concatenate(arr_list))

def gkde(arr, bw=20, scale_to_size=True):
    '''
    input array: binary spike train or histogram where each index is a bin
    wrapper over the sklearn kde, it is only gaussian
    bw is the kernel width in bins (20 bins = 20 ms for 1 ms bins)
    with scale_to_size the density is multiplied by the number of spikes,
    so the curve is in spikes per bin and sums to roughly the spike count
    '''
    if arr.max() == 0:
        return arr  # no spikes: the smoothed curve is all zeros
    st = get_all_spikes(arr).reshape(-1, 1)  # spike positions as a column, the shape sklearn expects
    points = np.linspace(0,arr.size-1,arr.size).reshape(-1,1)  # evaluate at every bin
    kde = KernelDensity(bandwidth=bw).fit(st)  # Gaussian kernel by default
    scores = np.exp(kde.score_samples(points))  # score_samples returns log-density
    if scale_to_size:
        return scores*st.size
    return scores

def soft_norm(arr, pad=0.0125):  # not used in the current analysis
    # scale by the range, with a small pad so near-silent units are not blown up
    return arr / (np.ptp(arr) + pad)

def center_mat(mat):  # used by preprocess.py to mean-centre each unit within each flight
    # subtract the mean
    return mat - mat.mean()
